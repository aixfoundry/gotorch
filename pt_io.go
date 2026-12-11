// PyTorch .pt/.pth interop: read and write torch.save/torch.load files.
//
// Zip container format (torch >= 1.6, pinned against real torch 2.4.0
// fixtures; entries carry a directory prefix equal to the file basename —
// a fixed "arch/" prefix is accepted by torch.load):
//
//	arch/data.pkl    pickle protocol 2 object graph; tensors reference
//	                 storage via persistent id, a tuple emitted as
//	                 ('storage', GLOBAL torch.<Dtype>Storage, key, device,
//	                 numel) followed by BINPERSID
//	arch/data/<key>  raw little-endian storage bytes (the FULL underlying
//	                 storage; numel in the pid is the storage size, not the
//	                 tensor numel)
//	arch/byteorder   "little"
//	arch/version     "3\n"
//
// Tensors rebuild through torch._utils._rebuild_tensor_v2(storage, offset,
// size, stride, requires_grad, backward_hooks); views keep their sizes and
// strides so non-contiguous transposes/expands round-trip.
//
// Legacy format (torch < 1.6, read-only; pinned against the torch 2.4.0
// compat shim): two random-magic pickles, a sys-info dict pickle
// ({protocol_version, little_endian, type_sizes}), the main object pickle,
// a storage-key list pickle, then per storage (key-list order) an 8-byte
// little-endian element count followed by the raw bytes; the persistent id
// tuple has a trailing nil view-metadata element.
//
// HalfStorage/BFloat16Storage read as float32: f16→f32 (shift exponent and
// mantissa) and bf16→f32 (left-shift bits by 16) are both exact, lossless
// widenings. Writes support float32/float64/int64/bool and (since the f16/
// bf16 foundation batch) HalfStorage/BFloat16Storage: the raw uint16 bits
// are written little-endian, byte-identical to torch.save.
package gotorch

import (
	"archive/zip"
	"bytes"
	bin "encoding/binary"
	"errors"
	"fmt"
	"io"
	"maps"
	"math"
	"slices"
	"strconv"
	"strings"
	"unicode/utf8"
)

var (
	// ErrPTFormat is returned for malformed, truncated or inconsistent .pt
	// containers (bad magic, truncated pickle, size mismatches).
	ErrPTFormat = errors.New("gotorch: invalid pt file")
	// ErrPTUnsupported is returned for well-formed but unsupported .pt
	// features (unknown pickle opcode, storage dtype or global; big-endian
	// files; non-CPU storages).
	ErrPTUnsupported = errors.New("gotorch: unsupported pt feature")
)

// ptZipPrefix is the single directory level torch.load requires.
const ptZipPrefix = "arch/"

// ptStorage is one decoded tensor storage, shared by all tensors that
// reference the same persistent key (view semantics preserved).
type ptStorage struct {
	key   string
	dtype string // torch storage class name, e.g. "FloatStorage"
	elem  int    // element size in bytes
	numel int    // storage numel as written in the persistent id
	data  any    // []float32 | []float64 | []int64 | []bool
}

// ptElemSize maps a torch storage class name to its element size; the bool
// result reports whether the dtype is supported at all.
func ptElemSize(name string) (int, bool) {
	switch name {
	case "FloatStorage":
		return 4, true
	case "HalfStorage", "BFloat16Storage":
		return 2, true
	case "DoubleStorage", "LongStorage":
		return 8, true
	case "BoolStorage":
		return 1, true
	}
	return 0, false
}

// ptDecodeStorage decodes raw little-endian storage bytes. Half/bfloat16
// widen losslessly to float32 (see the file comment).
func ptDecodeStorage(name string, raw []byte) (any, error) {
	switch name {
	case "FloatStorage", "HalfStorage", "BFloat16Storage":
		n := len(raw) / 4
		if name != "FloatStorage" {
			n = len(raw) / 2
		}
		out := make([]float32, n)
		for i := range out {
			if name == "FloatStorage" {
				out[i] = math.Float32frombits(bin.LittleEndian.Uint32(raw[i*4:]))
			} else if name == "HalfStorage" {
				out[i] = f16ToFloat32(bin.LittleEndian.Uint16(raw[i*2:]))
			} else {
				out[i] = math.Float32frombits(uint32(bin.LittleEndian.Uint16(raw[i*2:])) << 16)
			}
		}
		return out, nil
	case "DoubleStorage":
		n := len(raw) / 8
		out := make([]float64, n)
		for i := range out {
			out[i] = math.Float64frombits(bin.LittleEndian.Uint64(raw[i*8:]))
		}
		return out, nil
	case "LongStorage":
		n := len(raw) / 8
		out := make([]int64, n)
		for i := range out {
			out[i] = int64(bin.LittleEndian.Uint64(raw[i*8:]))
		}
		return out, nil
	case "BoolStorage":
		out := make([]bool, len(raw))
		for i, b := range raw {
			out[i] = b != 0
		}
		return out, nil
	}
	return nil, fmt.Errorf("%w: storage dtype %s", ErrPTUnsupported, name)
}

// f16ToFloat32 converts IEEE half precision exactly (subnormals included).
func f16ToFloat32(h uint16) float32 {
	s := uint32(h&0x8000) << 16
	e := uint32(h>>10) & 0x1f
	m := uint32(h & 0x3ff)
	switch e {
	case 0:
		if m == 0 {
			return math.Float32frombits(s)
		}
		// Subnormal: normalize; each shift lowers the exponent so the
		// widening stays exact (value = (1+f)·2^(exp-127)).
		exp := uint32(113) // 127 - 14
		for m&0x400 == 0 {
			m <<= 1
			exp--
		}
		return math.Float32frombits(s | exp<<23 | (m&0x3ff)<<13)
	case 31: // Inf / NaN
		return math.Float32frombits(s | 0x7f800000 | m<<13)
	default:
		return math.Float32frombits(s | (e+112)<<23 | m<<13)
	}
}

// ptRebuildTensor implements torch._utils._rebuild_tensor_v2 /
// _rebuild_tensor semantics: storage + offset + size + stride.
func ptRebuildTensor(args []any) (any, error) {
	if len(args) < 4 || len(args) > 6 {
		return nil, fmt.Errorf("%w: rebuild wants 4-6 args, got %d", ErrPTFormat, len(args))
	}
	off, ok := args[1].(int64)
	if !ok {
		return nil, fmt.Errorf("%w: rebuild offset %T is not an int", ErrPTFormat, args[1])
	}
	sizes, err := ptToInts(args[2])
	if err != nil {
		return nil, err
	}
	strides, err := ptToInts(args[3])
	if err != nil {
		return nil, err
	}
	var rg bool
	if len(args) > 4 {
		rg, ok = args[4].(bool)
		if !ok {
			return nil, fmt.Errorf("%w: rebuild requires_grad %T", ErrPTFormat, args[4])
		}
	} // args[5] backward hooks: unused at rest
	switch st := args[0].(type) {
	case *ptStorage:
		switch d := st.data.(type) {
		case []float32:
			return ptBuildTensor(d, st, off, sizes, strides, rg)
		case []float64:
			return ptBuildTensor(d, st, off, sizes, strides, rg)
		case []int64:
			return ptBuildTensor(d, st, off, sizes, strides, rg)
		case []bool:
			return ptBuildTensor(d, st, off, sizes, strides, rg)
		}
		// Undecoded legacy storage: defer until bytes are mapped.
		return &ptPendingTensor{st: st, offset: off, sizes: sizes, strides: strides, requiresGrad: rg}, nil
	}
	return nil, fmt.Errorf("%w: rebuild storage %T", ErrPTFormat, args[0])
}

// ptToInts converts a pickled tuple/list of integers to []int.
func ptToInts(v any) ([]int, error) {
	l, ok := v.([]any)
	if !ok {
		return nil, fmt.Errorf("%w: rebuild dims %T is not a tuple", ErrPTFormat, v)
	}
	out := make([]int, len(l))
	for i, e := range l {
		n, ok := e.(int64)
		if !ok {
			return nil, fmt.Errorf("%w: dim %d is %T", ErrPTFormat, i, e)
		}
		if n > math.MaxInt || n < -math.MaxInt {
			return nil, fmt.Errorf("%w: dim %d overflows int", ErrPTFormat, i)
		}
		out[i] = int(n)
	}
	return out, nil
}

// ptBuildTensor constructs a tensor over the shared storage data.
func ptBuildTensor[T DType](data []T, st *ptStorage, off int64, sizes, strides []int, rg bool) (any, error) {
	if off < 0 || off > int64(math.MaxInt) {
		return nil, fmt.Errorf("%w: bad storage offset %d", ErrPTFormat, off)
	}
	numel := 1
	for _, s := range sizes {
		if s != 0 && numel > math.MaxInt/s {
			return nil, fmt.Errorf("%w: numel overflows int", ErrPTFormat)
		}
		numel *= s
	}
	if len(strides) != len(sizes) {
		return nil, fmt.Errorf("%w: %d strides for %d dims", ErrPTFormat, len(strides), len(sizes))
	}
	impl := &TensorImpl[T]{Data: data, Offset: int(off)}
	if err := impl.SetSizesAndStrides(sizes, strides); err != nil {
		return nil, fmt.Errorf("%w: bad rebuild shape: %v", ErrPTFormat, err)
	}
	if impl.StorageLen() > len(data) {
		return nil, fmt.Errorf("%w: storage %s too small (%d elems) for shape %v stride %v", ErrPTFormat, st.key, len(data), sizes, strides)
	}
	t := &Tensor[T]{Impl: impl}
	t.Impl.RequiresGrad = rg
	return t, nil
}

// ptPersistentZip resolves a zip-format persistent id tuple
// ('storage', GLOBAL dtype, key, device, numel) and decodes the storage.
func ptPersistentZip(zr *zip.Reader, prefix string, pid any, memo map[string]*ptStorage) (any, error) {
	st, err := ptParsePid(pid)
	if err != nil {
		return nil, err
	}
	if got, ok := memo[st.key]; ok {
		return got, nil
	}
	data, err := ptZipEntry(zr, prefix+"data/"+st.key)
	if err != nil {
		return nil, err
	}
	if len(data) != st.numel*st.elem {
		return nil, fmt.Errorf("%w: storage %s is %d bytes, want %d", ErrPTFormat, st.key, len(data), st.numel*st.elem)
	}
	st.data, err = ptDecodeStorage(st.dtype, data)
	if err != nil {
		return nil, err
	}
	memo[st.key] = st
	return st, nil
}

// ptParsePid validates and unpacks a persistent id tuple.
func ptParsePid(pid any) (*ptStorage, error) {
	items, ok := pid.([]any)
	if !ok || len(items) < 5 || len(items) > 6 {
		return nil, fmt.Errorf("%w: persistent id of %T is not a storage tuple", ErrPTFormat, pid)
	}
	if tag, ok := items[0].(string); !ok || tag != "storage" {
		return nil, fmt.Errorf("%w: persistent id tag %v is not \"storage\"", ErrPTUnsupported, items[0])
	}
	g, ok := items[1].(ptGlobal)
	if !ok {
		return nil, fmt.Errorf("%w: persistent id dtype %T", ErrPTFormat, items[1])
	}
	key, ok := items[2].(string)
	if !ok {
		return nil, fmt.Errorf("%w: persistent id key %T", ErrPTFormat, items[2])
	}
	if dev, ok := items[3].(string); !ok || dev != "cpu" {
		return nil, fmt.Errorf("%w: storage device %v is not \"cpu\"", ErrPTUnsupported, items[3])
	}
	numel, ok := items[4].(int64)
	if !ok || numel < 0 || numel > math.MaxInt {
		return nil, fmt.Errorf("%w: persistent id numel %v", ErrPTFormat, items[4])
	}
	elem, ok := ptElemSize(g.Name)
	if !ok {
		return nil, fmt.Errorf("%w: storage dtype %s", ErrPTUnsupported, g.Name)
	}
	return &ptStorage{key: key, dtype: g.Name, elem: elem, numel: int(numel)}, nil
}

// ptZipEntry reads one zip record.
func ptZipEntry(zr *zip.Reader, name string) ([]byte, error) {
	f, err := zr.Open(name)
	if err != nil {
		return nil, fmt.Errorf("%w: zip entry %s: %v", ErrPTFormat, name, err)
	}
	defer f.Close()
	return io.ReadAll(f)
}

// LoadPT reads a torch.save file (zip format, torch >= 1.6; legacy
// pre-1.6 format read-only) into name → value. Values are
// *Tensor[float32|float64|int64|bool], string, int64, float64, bool, nil,
// []any or map[string]any; tuples decode as lists and OrderedDicts as maps.
// The whole stream is buffered (archive/zip requires ReaderAt).
func LoadPT(r io.Reader) (map[string]any, error) {
	b, err := io.ReadAll(r)
	if err != nil {
		return nil, err
	}
	if len(b) >= 4 && bytes.Equal(b[:4], []byte("PK\x03\x04")) {
		return ptLoadZip(b)
	}
	if len(b) >= 2 && b[0] == 0x80 {
		return ptLoadLegacy(b)
	}
	if len(b) == 0 {
		return nil, fmt.Errorf("%w: empty file", ErrPTFormat)
	}
	return nil, fmt.Errorf("%w: bad magic %#x, neither zip nor pickle", ErrPTFormat, b[:min(4, len(b))])
}

// ptLoadZip reads a zip-container .pt file.
func ptLoadZip(b []byte) (map[string]any, error) {
	zr, err := zip.NewReader(bytes.NewReader(b), int64(len(b)))
	if err != nil {
		return nil, fmt.Errorf("%w: zip container: %v", ErrPTFormat, err)
	}
	var pklName string
	for _, f := range zr.File {
		if strings.HasSuffix(f.Name, "data.pkl") {
			pklName = f.Name
			break
		}
	}
	if pklName == "" {
		return nil, fmt.Errorf("%w: no data.pkl entry", ErrPTFormat)
	}
	prefix := pklName[:len(pklName)-len("data.pkl")]
	if bo, err := ptZipEntry(zr, prefix+"byteorder"); err == nil {
		if bo = []byte(strings.TrimSpace(string(bo))); !bytes.Equal(bo, []byte("little")) {
			return nil, fmt.Errorf("%w: byteorder %q", ErrPTUnsupported, bo)
		}
	}
	pkl, err := ptZipEntry(zr, pklName)
	if err != nil {
		return nil, err
	}
	memo := map[string]*ptStorage{}
	u := &ptUnpickler{buf: pkl, pers: func(pid any) (any, error) {
		return ptPersistentZip(zr, prefix, pid, memo)
	}}
	v, err := u.run()
	if err != nil {
		return nil, err
	}
	m, ok := v.(map[string]any)
	if !ok {
		return nil, fmt.Errorf("%w: top-level object is %T, want a dict", ErrPTFormat, v)
	}
	return m, nil
}

// ptLoadLegacy reads a pre-1.6 (non-zip) .pt file: random-magic pickles, a
// sys-info dict pickle, the object pickle, a storage-key list pickle, then
// raw storage bytes in key-list order.
func ptLoadLegacy(b []byte) (map[string]any, error) {
	// Skip the leading magic id pickles (torch writes two; values unused).
	pos := 0
	var sysinfo map[string]any
	for pos < len(b) {
		u := &ptUnpickler{buf: b, pos: pos}
		v, err := u.run()
		if err != nil {
			return nil, err
		}
		pos = u.pos
		if m, ok := v.(map[string]any); ok {
			if _, has := m["little_endian"]; has {
				sysinfo = m
				break
			}
		}
	}
	if sysinfo == nil {
		return nil, fmt.Errorf("%w: legacy sys-info pickle not found", ErrPTFormat)
	}
	if le, ok := sysinfo["little_endian"].(bool); !ok || !le {
		return nil, fmt.Errorf("%w: legacy file is not little-endian", ErrPTUnsupported)
	}
	// Main object: storages arrive as undecoded pending placeholders.
	memo := map[string]*ptStorage{}
	obj := &ptUnpickler{buf: b, pos: pos, pers: func(pid any) (any, error) {
		st, err := ptParsePid(pid)
		if err != nil {
			return nil, err
		}
		if got, ok := memo[st.key]; ok {
			return got, nil
		}
		memo[st.key] = st
		return st, nil
	}}
	v, err := obj.run()
	if err != nil {
		return nil, err
	}
	keys := &ptUnpickler{buf: b, pos: obj.pos}
	kv, err := keys.run()
	if err != nil {
		return nil, err
	}
	kl, ok := kv.([]any)
	if !ok {
		return nil, fmt.Errorf("%w: legacy storage-key list is %T", ErrPTFormat, kv)
	}
	// Decode storages sequentially in key-list order; each record is an
	// 8-byte little-endian element count followed by the raw data.
	cur := keys.pos
	for _, k := range kl {
		name, ok := k.(string)
		if !ok {
			return nil, fmt.Errorf("%w: legacy storage key %T", ErrPTFormat, k)
		}
		st, ok := memo[name]
		if !ok {
			return nil, fmt.Errorf("%w: legacy storage key %q has no persistent id", ErrPTFormat, name)
		}
		if cur+8 > len(b) {
			return nil, fmt.Errorf("%w: truncated legacy storage %s", ErrPTFormat, name)
		}
		if n := int64(bin.LittleEndian.Uint64(b[cur:])); n != int64(st.numel) {
			return nil, fmt.Errorf("%w: legacy storage %s record prefix %d, want numel %d", ErrPTFormat, name, n, st.numel)
		}
		cur += 8
		need := st.numel * st.elem
		if cur+need > len(b) {
			return nil, fmt.Errorf("%w: truncated legacy storage %s", ErrPTFormat, name)
		}
		if st.data, err = ptDecodeStorage(st.dtype, b[cur:cur+need]); err != nil {
			return nil, err
		}
		cur += need
	}
	// Materialize pending tensors now that storages hold data.
	v, err = ptResolvePending(v)
	if err != nil {
		return nil, err
	}
	m, ok := v.(map[string]any)
	if !ok {
		return nil, fmt.Errorf("%w: top-level object is %T, want a dict", ErrPTFormat, v)
	}
	return m, nil
}

// ptResolvePending walks a decoded value tree and builds tensors whose
// storages have been filled by ptLoadLegacy.
func ptResolvePending(v any) (any, error) {
	switch x := v.(type) {
	case *ptPendingTensor:
		switch d := x.st.data.(type) {
		case []float32:
			return ptBuildTensor(d, x.st, x.offset, x.sizes, x.strides, x.requiresGrad)
		case []float64:
			return ptBuildTensor(d, x.st, x.offset, x.sizes, x.strides, x.requiresGrad)
		case []int64:
			return ptBuildTensor(d, x.st, x.offset, x.sizes, x.strides, x.requiresGrad)
		case []bool:
			return ptBuildTensor(d, x.st, x.offset, x.sizes, x.strides, x.requiresGrad)
		}
		return nil, fmt.Errorf("%w: storage %s never decoded", ErrPTFormat, x.st.key)
	case []any:
		for i, e := range x {
			r, err := ptResolvePending(e)
			if err != nil {
				return nil, err
			}
			x[i] = r
		}
		return x, nil
	case map[string]any:
		for k, e := range x {
			r, err := ptResolvePending(e)
			if err != nil {
				return nil, err
			}
			x[k] = r
		}
		return x, nil
	}
	return v, nil
}

// ptPickler writes a pickle protocol 2 stream. It carries no memo (streams
// are valid without BINPUT/BINGET) and its persistent-id protocol assigns
// sequential storage keys like torch.save.
type ptPickler struct {
	buf      bytes.Buffer
	storages []ptStorage
	keys     map[string][]byte
}

func (p *ptPickler) u32(v uint32) {
	var b [4]byte
	bin.LittleEndian.PutUint32(b[:], v)
	p.buf.Write(b[:])
}

// putStr writes a unicode string (SHORT_BINUNICODE when it fits).
func (p *ptPickler) putStr(s string) {
	if len(s) < 256 && utf8.ValidString(s) {
		p.buf.WriteByte(0x8c)
		p.buf.WriteByte(byte(len(s)))
	} else {
		p.buf.WriteByte(0x58)
		p.u32(uint32(len(s)))
	}
	p.buf.WriteString(s)
}

// putInt writes an integer in the smallest protocol 2 form.
func (p *ptPickler) putInt(v int64) {
	switch {
	case v >= 0 && v <= 0xff:
		p.buf.WriteByte(0x4b)
		p.buf.WriteByte(byte(v))
	case v >= 0 && v <= 0xffff:
		p.buf.WriteByte(0x4d)
		var b [2]byte
		bin.LittleEndian.PutUint16(b[:], uint16(v))
		p.buf.Write(b[:])
	case v >= math.MinInt32 && v <= math.MaxInt32:
		p.buf.WriteByte(0x4a)
		p.u32(uint32(int32(v)))
	default:
		p.buf.WriteByte(0x8a)
		p.buf.WriteByte(8)
		var b [8]byte
		bin.LittleEndian.PutUint64(b[:], uint64(v))
		p.buf.Write(b[:])
	}
}

// putFloat writes BINFLOAT (big-endian float64).
func (p *ptPickler) putFloat(f float64) {
	p.buf.WriteByte(0x47)
	var b [8]byte
	bin.BigEndian.PutUint64(b[:], math.Float64bits(f))
	p.buf.Write(b[:])
}

// tupleClose terminates a marked tuple (EMPTY_TUPLE/TUPLE/TUPLE1-3).
func (p *ptPickler) tupleClose(n int) {
	switch n {
	case 0:
		p.buf.WriteByte(0x29)
	case 1:
		p.buf.WriteByte(0x85)
	case 2:
		p.buf.WriteByte(0x86)
	case 3:
		p.buf.WriteByte(0x87)
	default:
		p.buf.WriteByte(0x74)
	}
}

// putGlobal writes GLOBAL (two '\n'-terminated lines).
func (p *ptPickler) putGlobal(module, name string) {
	p.buf.WriteByte(0x63)
	p.buf.WriteString(module)
	p.buf.WriteByte('\n')
	p.buf.WriteString(name)
	p.buf.WriteByte('\n')
}

// putStorage registers the tensor's full underlying storage and emits its
// persistent id ('storage', dtype global, key, 'cpu', numel) + BINPERSID.
func (p *ptPickler) putStorage(data []byte, dtype string) (string, error) {
	key := strconv.Itoa(len(p.storages))
	if p.keys == nil {
		p.keys = map[string][]byte{}
	}
	p.keys[key] = data
	p.storages = append(p.storages, ptStorage{key: key, dtype: dtype})
	p.buf.WriteByte(0x28) // MARK
	p.putStr("storage")
	p.putGlobal("torch", dtype)
	p.putStr(key)
	p.putStr("cpu")
	elem, _ := ptElemSize(dtype)
	p.putInt(int64(len(data)) / int64(elem)) // numel
	p.buf.WriteByte(0x74)                    // TUPLE
	p.buf.WriteByte(0x51)                    // BINPERSID
	return key, nil
}

// ptEncodeStorage serializes full underlying storage bytes little-endian.
func ptEncodeStorage[T DType](data []T) ([]byte, error) {
	var raw []byte
	switch d := any(data).(type) {
	case []float32:
		raw = make([]byte, len(d)*4)
		for i, v := range d {
			bin.LittleEndian.PutUint32(raw[i*4:], math.Float32bits(v))
		}
	case []float64:
		raw = make([]byte, len(d)*8)
		for i, v := range d {
			bin.LittleEndian.PutUint64(raw[i*8:], math.Float64bits(v))
		}
	case []int64:
		raw = make([]byte, len(d)*8)
		for i, v := range d {
			bin.LittleEndian.PutUint64(raw[i*8:], uint64(v))
		}
	case []bool:
		raw = make([]byte, len(d))
		for i, v := range d {
			if v {
				raw[i] = 1
			}
		}
	case []Float16:
		raw = make([]byte, len(d)*2)
		for i, v := range d {
			bin.LittleEndian.PutUint16(raw[i*2:], v.bits)
		}
	case []BFloat16:
		raw = make([]byte, len(d)*2)
		for i, v := range d {
			bin.LittleEndian.PutUint16(raw[i*2:], v.bits)
		}
	default:
		return nil, fmt.Errorf("%w: storage of dtype %T", ErrPTUnsupported, data)
	}
	return raw, nil
}

// ptWriteTensor emits a tensor as a _rebuild_tensor_v2 REDUCE; the view
// sizes/strides/offset are written verbatim so views round-trip.
func ptWriteTensor[T DType](p *ptPickler, t *Tensor[T]) error {
	if t == nil || t.Impl == nil {
		return fmt.Errorf("%w: nil tensor entry", ErrPTFormat)
	}
	sizes, strides := t.Impl.Sizes, t.Impl.Strides
	for _, s := range sizes {
		if s < 0 {
			return fmt.Errorf("%w: negative size %d", ErrPTFormat, s)
		}
	}
	if len(strides) != len(sizes) {
		return fmt.Errorf("%w: %d strides for %d dims", ErrPTFormat, len(strides), len(sizes))
	}
	if t.Impl.Offset < 0 || t.Impl.StorageLen() > len(t.Impl.Data) {
		return fmt.Errorf("%w: tensor offset %d exceeds storage", ErrPTFormat, t.Impl.Offset)
	}
	var name string
	switch any(zeroTyped[T]()).(type) {
	case float32:
		name = "FloatStorage"
	case float64:
		name = "DoubleStorage"
	case int64:
		name = "LongStorage"
	case Float16:
		name = "HalfStorage"
	case BFloat16:
		name = "BFloat16Storage"
	default:
		name = "BoolStorage"
	}
	raw, err := ptEncodeStorage(t.Impl.Data)
	if err != nil {
		return err
	}
	p.putGlobal("torch._utils", "_rebuild_tensor_v2")
	p.buf.WriteByte(0x28) // MARK (rebuild args)
	if _, err := p.putStorage(raw, name); err != nil {
		return err
	}
	p.putInt(int64(t.Impl.Offset))
	// TUPLE1/2/3 take no MARK; only TUPLE (>=4 items) opens one.
	if len(sizes) > 3 {
		p.buf.WriteByte(0x28) // MARK
	}
	for _, s := range sizes {
		p.putInt(int64(s))
	}
	p.tupleClose(len(sizes))
	if len(strides) > 3 {
		p.buf.WriteByte(0x28) // MARK
	}
	for _, s := range strides {
		p.putInt(int64(s))
	}
	p.tupleClose(len(strides))
	if t.Impl.RequiresGrad {
		p.buf.WriteByte(0x88) // NEWTRUE
	} else {
		p.buf.WriteByte(0x89) // NEWFALSE
	}
	p.putGlobal("collections", "OrderedDict")
	p.buf.WriteByte(0x29) // EMPTY_TUPLE
	p.buf.WriteByte(0x52) // REDUCE
	p.buf.WriteByte(0x74) // TUPLE (close rebuild args)
	p.buf.WriteByte(0x52) // REDUCE
	return nil
}

// ptWriteValue serializes one value: *Tensor of the writeable dtypes
// (float32/float64/int64/bool/float16/bfloat16),
// or string/int/int64/float64/bool/nil/list/map scalars nested arbitrarily.
func ptWriteValue(p *ptPickler, v any) error {
	switch x := v.(type) {
	case *Tensor[float32]:
		return ptWriteTensor(p, x)
	case *Tensor[float64]:
		return ptWriteTensor(p, x)
	case *Tensor[int64]:
		return ptWriteTensor(p, x)
	case *Tensor[bool]:
		return ptWriteTensor(p, x)
	case *Tensor[Float16]:
		return ptWriteTensor(p, x)
	case *Tensor[BFloat16]:
		return ptWriteTensor(p, x)
	case string:
		if !utf8.ValidString(x) {
			return fmt.Errorf("%w: string value is not valid UTF-8", ErrPTFormat)
		}
		p.putStr(x)
	case int:
		p.putInt(int64(x))
	case int64:
		p.putInt(x)
	case float64:
		p.putFloat(x)
	case bool:
		if x {
			p.buf.WriteByte(0x88)
		} else {
			p.buf.WriteByte(0x89)
		}
	case nil:
		p.buf.WriteByte(0x4e)
	case []any:
		p.buf.WriteByte(0x5d) // EMPTY_LIST
		for _, e := range x {
			if err := ptWriteValue(p, e); err != nil {
				return err
			}
			p.buf.WriteByte(0x61) // APPEND
		}
	case map[string]any:
		p.buf.WriteByte(0x7d) // EMPTY_DICT
		for _, k := range slices.Sorted(maps.Keys(x)) {
			if !utf8.ValidString(k) {
				return fmt.Errorf("%w: dict key %q is not valid UTF-8", ErrPTFormat, k)
			}
			p.putStr(k)
			if err := ptWriteValue(p, x[k]); err != nil {
				return err
			}
			p.buf.WriteByte(0x73) // SETITEM
		}
	default:
		return fmt.Errorf("%w: value of type %T", ErrPTUnsupported, v)
	}
	return nil
}

// SavePT writes entries as a torch.load-readable .pt file. Tensors may be
// non-contiguous (sizes/strides/offset are preserved as a view over the
// full underlying storage); scalar values support the same basic types as
// LoadPT. Entries are serialized in sorted name order so equal maps produce
// equal bytes. Half/BFloat16 storages write their raw uint16 bits so
// torch.load reads them back as native half/bfloat16 tensors.
func SavePT(w io.Writer, entries map[string]any) error {
	names := slices.Sorted(maps.Keys(entries))
	p := &ptPickler{}
	p.buf.WriteByte(0x80) // PROTO
	p.buf.WriteByte(2)
	p.buf.WriteByte(0x7d) // EMPTY_DICT
	p.buf.WriteByte(0x28) // MARK
	for _, name := range names {
		if !utf8.ValidString(name) {
			return fmt.Errorf("%w: entry name %q is not valid UTF-8", ErrPTFormat, name)
		}
		p.putStr(name)
		if err := ptWriteValue(p, entries[name]); err != nil {
			return fmt.Errorf("gotorch: entry %q: %w", name, err)
		}
	}
	p.buf.WriteByte(0x75) // SETITEMS
	p.buf.WriteByte(0x2e) // STOP

	zw := zip.NewWriter(w)
	put := func(name string, body []byte) error {
		f, err := zw.CreateHeader(&zip.FileHeader{Name: ptZipPrefix + name, Method: zip.Store})
		if err != nil {
			return err
		}
		_, err = f.Write(body)
		return err
	}
	if err := put("data.pkl", p.buf.Bytes()); err != nil {
		return err
	}
	for _, st := range p.storages {
		if err := put("data/"+st.key, p.keys[st.key]); err != nil {
			return err
		}
	}
	if err := put("byteorder", []byte("little")); err != nil {
		return err
	}
	if err := put("version", []byte("3\n")); err != nil {
		return err
	}
	return zw.Close()
}
