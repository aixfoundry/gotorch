// GTCH tensor file format (version 1). All fixed-width integers are
// little-endian; sizes use the Uvarint encoding of encoding/binary.
//
//	magic    [4]byte  "GTCH"
//	version  uint16   format version (1)
//	count    uint32   number of entries
//	entry    count times:
//	  nameLen uint16
//	  name    nameLen bytes of UTF-8
//	  dtype   uint8    1=float32, 2=float64, 3=int64, 4=bool,
//	                   5=float16, 6=bfloat16 (raw 2-byte little-endian bits)
//	  ndim    uint8
//	  sizes   ndim uvarints (0 allowed, row-major order)
//	  data    numel*elemSize bytes, contiguous row-major, little-endian
//
// A one-entry container (WriteTensor/ReadTensor) is the single-tensor file;
// entries may mix dtypes, so one container carries a whole model's state.
package gotorch

import (
	bin "encoding/binary"
	"errors"
	"fmt"
	"io"
	"maps"
	"math"
	"os"
	"reflect"
	"slices"
	"unicode/utf8"
)

// ErrFormat is returned for malformed, inconsistent or truncated serialized
// tensor data (bad magic, unsupported version, truncation, duplicate names).
var ErrFormat = errors.New("gotorch: invalid tensor file")

// ErrDTypeMismatch is returned when the requested element type differs from
// the dtype code stored in the file.
var ErrDTypeMismatch = errors.New("gotorch: dtype mismatch")

// File header constants (see the package comment in this file).
const (
	magic         = "GTCH"
	formatVersion = 1
)

// Dtype codes of the GTCH format.
const (
	dtypeFloat32  uint8 = 1
	dtypeFloat64  uint8 = 2
	dtypeInt64    uint8 = 3
	dtypeBool     uint8 = 4
	dtypeFloat16  uint8 = 5 // IEEE binary16, raw bits little-endian
	dtypeBFloat16 uint8 = 6 // truncated f32 bits little-endian
)

// dtypeSize returns the element size in bytes, or 0 for an unknown code.
func dtypeSize(code uint8) int {
	switch code {
	case dtypeFloat32:
		return 4
	case dtypeFloat64, dtypeInt64:
		return 8
	case dtypeBool:
		return 1
	case dtypeFloat16, dtypeBFloat16:
		return 2
	}
	return 0
}

// dtypeName returns the code's name for error messages.
func dtypeName(code uint8) string {
	switch code {
	case dtypeFloat32:
		return "float32"
	case dtypeFloat64:
		return "float64"
	case dtypeInt64:
		return "int64"
	case dtypeBool:
		return "bool"
	case dtypeFloat16:
		return "float16"
	case dtypeBFloat16:
		return "bfloat16"
	}
	return fmt.Sprintf("dtype(%d)", code)
}

// dtypeCode maps a dtype type parameter to its file code. Named types other
// than the two half flavors are rejected: the file stores no Go type name, so
// reading could only produce a predefined type or one of the wrapper dtypes.
func dtypeCode[T DType]() (uint8, error) {
	switch any(zeroTyped[T]()).(type) {
	case Float16:
		return dtypeFloat16, nil
	case BFloat16:
		return dtypeBFloat16, nil
	}
	rt := reflect.TypeFor[T]()
	if rt.PkgPath() != "" {
		return 0, fmt.Errorf("gotorch: named dtype %v is not serializable", rt)
	}
	switch rt.Kind() {
	case reflect.Float32:
		return dtypeFloat32, nil
	case reflect.Float64:
		return dtypeFloat64, nil
	case reflect.Int64:
		return dtypeInt64, nil
	default:
		return dtypeBool, nil
	}
}

// contiguousData returns the logical elements in row-major order, copying a
// non-contiguous tensor (view or expand) into fresh contiguous storage.
func (t *Tensor[T]) contiguousData() []T {
	if t.Impl.Contig {
		return t.Impl.Data[t.Impl.Offset : t.Impl.Offset+t.Impl.Numel]
	}
	return t.CloneImpl().Data
}

// writer is a counting, sticky-error writer shared by the serialization paths.
type writer struct {
	w   io.Writer
	n   int64
	err error
}

func (w *writer) write(p []byte) {
	if w.err != nil {
		return
	}
	n, err := w.w.Write(p)
	w.n += int64(n)
	if err == nil && n != len(p) {
		err = io.ErrShortWrite
	}
	w.err = err
}

// writeHeader writes the magic, version and entry count.
func writeHeader(w *writer, count uint32) {
	var hdr [10]byte
	copy(hdr[:4], magic)
	bin.LittleEndian.PutUint16(hdr[4:], formatVersion)
	bin.LittleEndian.PutUint32(hdr[6:], count)
	w.write(hdr[:])
}

// writeEntry writes one named tensor entry; the tensor is contiguous on disk.
func writeEntry[T DType](w *writer, name string, t *Tensor[T]) error {
	if t == nil {
		return fmt.Errorf("gotorch: entry %q is a nil tensor", name)
	}
	code, err := dtypeCode[T]()
	if err != nil {
		return err
	}
	if len(name) > math.MaxUint16 {
		return fmt.Errorf("gotorch: entry name too long (%d bytes)", len(name))
	}
	if !utf8.ValidString(name) {
		return fmt.Errorf("gotorch: entry name %q is not valid UTF-8", name)
	}
	sizes := t.Impl.Sizes
	if len(sizes) > math.MaxUint8 {
		return fmt.Errorf("gotorch: entry %q has %d dims", name, len(sizes))
	}
	var head [4]byte
	bin.LittleEndian.PutUint16(head[:2], uint16(len(name)))
	head[2] = code
	head[3] = uint8(len(sizes))
	w.write(head[:])
	w.write([]byte(name))
	var enc []byte
	for _, s := range sizes {
		enc = bin.AppendUvarint(enc, uint64(s))
	}
	w.write(enc)

	data := t.contiguousData()
	raw := make([]byte, len(data)*dtypeSize(code))
	// The dtype switch runs once: data is always []T for one concrete T.
	switch d := any(data).(type) {
	case []float32:
		for i, v := range d {
			bin.LittleEndian.PutUint32(raw[i*4:], math.Float32bits(v))
		}
	case []float64:
		for i, v := range d {
			bin.LittleEndian.PutUint64(raw[i*8:], math.Float64bits(v))
		}
	case []int64:
		for i, v := range d {
			bin.LittleEndian.PutUint64(raw[i*8:], uint64(v))
		}
	case []bool:
		for i, v := range d {
			if v {
				raw[i] = 1
			}
		}
	case []Float16:
		for i, v := range d {
			bin.LittleEndian.PutUint16(raw[i*2:], v.bits)
		}
	case []BFloat16:
		for i, v := range d {
			bin.LittleEndian.PutUint16(raw[i*2:], v.bits)
		}
	default:
		return fmt.Errorf("gotorch: unsupported dtype for entry %q", name)
	}
	w.write(raw)
	return nil
}

// WriteTensor writes t as a one-entry GTCH container and returns the number of
// bytes written. Non-contiguous tensors are contiguous-copied first.
func WriteTensor[T DType](w io.Writer, t *Tensor[T]) (int64, error) {
	wr := &writer{w: w}
	writeHeader(wr, 1)
	if err := writeEntry(wr, "", t); err != nil {
		return wr.n, err
	}
	return wr.n, wr.err
}

// SaveTensors writes a GTCH container holding entries, which must hold
// *Tensor values of a DType (float32/float64/int64/bool/float16/bfloat16,
// possibly mixed).
// Entries are written in sorted name order so equal maps produce equal bytes.
func SaveTensors(w io.Writer, entries map[string]any) error {
	names := slices.Sorted(maps.Keys(entries))
	wr := &writer{w: w}
	writeHeader(wr, uint32(len(names)))
	for _, name := range names {
		switch t := entries[name].(type) {
		case *Tensor[float32]:
			if err := writeEntry(wr, name, t); err != nil {
				return err
			}
		case *Tensor[float64]:
			if err := writeEntry(wr, name, t); err != nil {
				return err
			}
		case *Tensor[int64]:
			if err := writeEntry(wr, name, t); err != nil {
				return err
			}
		case *Tensor[bool]:
			if err := writeEntry(wr, name, t); err != nil {
				return err
			}
		case *Tensor[Float16]:
			if err := writeEntry(wr, name, t); err != nil {
				return err
			}
		case *Tensor[BFloat16]:
			if err := writeEntry(wr, name, t); err != nil {
				return err
			}
		default:
			return fmt.Errorf("gotorch: entry %q has unsupported type %T", name, entries[name])
		}
	}
	return wr.err
}

// reader is a counting reader; its ReadByte feeds bin.ReadUvarint.
type reader struct {
	r io.Reader
	n int64
}

// Read reads up to len(p) bytes and accumulates the byte count (io.Reader).
func (r *reader) Read(p []byte) (int, error) {
	n, err := r.r.Read(p)
	r.n += int64(n)
	return n, err
}

// ReadByte returns the next byte (io.ByteReader; feeds bin.ReadUvarint).
func (r *reader) ReadByte() (byte, error) {
	var b [1]byte
	if err := r.full(b[:]); err != nil {
		return 0, err
	}
	return b[0], nil
}

// full fills p or reports a truncated (ErrFormat) file.
func (r *reader) full(p []byte) error {
	if _, err := io.ReadFull(r, p); err != nil {
		return fmt.Errorf("%w: truncated: %v", ErrFormat, err)
	}
	return nil
}

// readHeader validates the magic and version and returns the entry count.
func readHeader(r *reader) (uint32, error) {
	var hdr [10]byte
	if err := r.full(hdr[:]); err != nil {
		return 0, err
	}
	if string(hdr[:4]) != magic {
		return 0, fmt.Errorf("%w: bad magic %q", ErrFormat, hdr[:4])
	}
	if v := bin.LittleEndian.Uint16(hdr[4:]); v != formatVersion {
		return 0, fmt.Errorf("%w: unsupported version %d", ErrFormat, v)
	}
	return bin.LittleEndian.Uint32(hdr[6:]), nil
}

// readEntry reads one entry and returns its name, dtype code and value
// (*Tensor[float32|float64|int64|bool]).
func readEntry(r *reader) (string, uint8, any, error) {
	var head [4]byte
	if err := r.full(head[:]); err != nil {
		return "", 0, nil, err
	}
	nameBytes := make([]byte, bin.LittleEndian.Uint16(head[:2]))
	if err := r.full(nameBytes); err != nil {
		return "", 0, nil, err
	}
	if !utf8.Valid(nameBytes) {
		return "", 0, nil, fmt.Errorf("%w: entry name is not valid UTF-8", ErrFormat)
	}
	name := string(nameBytes)
	code := head[2]
	elem := dtypeSize(code)
	if elem == 0 {
		return "", 0, nil, fmt.Errorf("%w: unknown dtype code %d", ErrFormat, code)
	}
	ndim := int(head[3])
	sizes := make([]int, ndim)
	numel := 1
	for i := range ndim {
		u, err := bin.ReadUvarint(r)
		if err != nil {
			return "", 0, nil, fmt.Errorf("%w: bad size %d: %v", ErrFormat, i, err)
		}
		if u > math.MaxInt {
			return "", 0, nil, fmt.Errorf("%w: size %d overflows int", ErrFormat, u)
		}
		s := int(u)
		if s != 0 && numel > math.MaxInt/s {
			return "", 0, nil, fmt.Errorf("%w: entry %q numel overflows int", ErrFormat, name)
		}
		numel *= s
		sizes[i] = s
	}
	if numel > math.MaxInt/elem {
		return "", 0, nil, fmt.Errorf("%w: entry %q is too large", ErrFormat, name)
	}
	raw := make([]byte, numel*elem)
	if err := r.full(raw); err != nil {
		return "", 0, nil, err
	}

	switch code {
	case dtypeFloat32:
		data := make([]float32, numel)
		for i := range data {
			data[i] = math.Float32frombits(bin.LittleEndian.Uint32(raw[i*4:]))
		}
		t, err := New(data, sizes...)
		return name, code, t, err
	case dtypeFloat64:
		data := make([]float64, numel)
		for i := range data {
			data[i] = math.Float64frombits(bin.LittleEndian.Uint64(raw[i*8:]))
		}
		t, err := New(data, sizes...)
		return name, code, t, err
	case dtypeInt64:
		data := make([]int64, numel)
		for i := range data {
			data[i] = int64(bin.LittleEndian.Uint64(raw[i*8:]))
		}
		t, err := New(data, sizes...)
		return name, code, t, err
	case dtypeFloat16:
		data := make([]Float16, numel)
		for i := range data {
			data[i] = Float16{bin.LittleEndian.Uint16(raw[i*2:])}
		}
		t, err := New(data, sizes...)
		return name, code, t, err
	case dtypeBFloat16:
		data := make([]BFloat16, numel)
		for i := range data {
			data[i] = BFloat16{bin.LittleEndian.Uint16(raw[i*2:])}
		}
		t, err := New(data, sizes...)
		return name, code, t, err
	default: // dtypeBool
		data := make([]bool, numel)
		for i, b := range raw {
			if b > 1 {
				return "", 0, nil, fmt.Errorf("%w: bool byte %d in entry %q", ErrFormat, b, name)
			}
			data[i] = b == 1
		}
		t, err := New(data, sizes...)
		return name, code, t, err
	}
}

// ReadTensor reads a one-entry GTCH container and returns the tensor plus the
// number of bytes consumed. It errors with ErrDTypeMismatch when the stored
// dtype is not T, and with ErrFormat when the container has a different entry
// count.
func ReadTensor[T DType](r io.Reader) (*Tensor[T], int64, error) {
	want, err := dtypeCode[T]()
	if err != nil {
		return nil, 0, err
	}
	rr := &reader{r: r}
	count, err := readHeader(rr)
	if err != nil {
		return nil, rr.n, err
	}
	if count != 1 {
		return nil, rr.n, fmt.Errorf("%w: %d entries, want exactly 1", ErrFormat, count)
	}
	name, code, v, err := readEntry(rr)
	if err != nil {
		return nil, rr.n, err
	}
	if code != want {
		return nil, rr.n, fmt.Errorf("%w: entry %q is %s, want %s", ErrDTypeMismatch, name, dtypeName(code), dtypeName(want))
	}
	return v.(*Tensor[T]), rr.n, nil
}

// LoadTensors reads a GTCH container into name → tensor. Values are
// *Tensor[float32], *Tensor[float64], *Tensor[int64] or *Tensor[bool].
func LoadTensors(r io.Reader) (map[string]any, error) {
	rr := &reader{r: r}
	count, err := readHeader(rr)
	if err != nil {
		return nil, err
	}
	out := make(map[string]any, min(int(count), 1<<16))
	for range int(count) {
		name, _, v, err := readEntry(rr)
		if err != nil {
			return nil, err
		}
		if _, dup := out[name]; dup {
			return nil, fmt.Errorf("%w: duplicate entry %q", ErrFormat, name)
		}
		out[name] = v
	}
	return out, nil
}

// LoadTensorsAs reads a GTCH container requiring every entry to have dtype T
// (ErrDTypeMismatch otherwise).
func LoadTensorsAs[T DType](r io.Reader) (map[string]*Tensor[T], error) {
	if _, err := dtypeCode[T](); err != nil {
		return nil, err
	}
	all, err := LoadTensors(r)
	if err != nil {
		return nil, err
	}
	out := make(map[string]*Tensor[T], len(all))
	for name, v := range all {
		t, ok := v.(*Tensor[T])
		if !ok {
			return nil, fmt.Errorf("%w: entry %q has type %T, want %T", ErrDTypeMismatch, name, v, (*Tensor[T])(nil))
		}
		out[name] = t
	}
	return out, nil
}

// FromFile reads a little-endian binary file of the given dtype into a 1-D
// tensor (aten::from_file). Supported dtypes: float64, float32, int64, bool.
func FromFile[T DType](filename string) (*Tensor[T], error) {
	raw, err := os.ReadFile(filename)
	if err != nil {
		return nil, fmt.Errorf("from_file: %w", err)
	}
	switch any(zeroTyped[T]()).(type) {
	case float64:
		out := make([]T, len(raw)/8)
		for i := range out {
			out[i] = any(math.Float64frombits(bin.LittleEndian.Uint64(raw[i*8:]))).(T)
		}
		return tensorFrom(out, []int{len(out)})
	case float32:
		out := make([]T, len(raw)/4)
		for i := range out {
			out[i] = any(math.Float32frombits(bin.LittleEndian.Uint32(raw[i*4:]))).(T)
		}
		return tensorFrom(out, []int{len(out)})
	case int64:
		out := make([]T, len(raw)/8)
		for i := range out {
			out[i] = any(int64(bin.LittleEndian.Uint64(raw[i*8:]))).(T)
		}
		return tensorFrom(out, []int{len(out)})
	case bool:
		out := make([]T, len(raw))
		for i, v := range raw {
			out[i] = any(v != 0).(T)
		}
		return tensorFrom(out, []int{len(out)})
	default:
		return nil, fmt.Errorf("from_file: unsupported dtype")
	}
}
