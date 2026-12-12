// HuggingFace safetensors format interop (format spec, verified against
// safetensors 0.8.0 + torch 2.4.0 probe files):
//
//	8 bytes   LE uint64 N, JSON header length (padded by writers to a
//	          multiple of 8 with trailing spaces; N > 100 MiB rejected,
//	          which also rejects byte-swapped big-endian length fields)
//	N bytes   UTF-8 JSON header: {name: {"dtype": ..., "shape": [...],
//	          "data_offsets": [begin, end]}, ..., "__metadata__": {...}}
//	rest      raw tensor bytes, little-endian, row-major, exactly covered
//	          by the header offsets (no holes, no overlap, no trailing)
//
// data_offsets are data-section offsets; readers must accept any header key
// order (probed: python load_file accepts tensors listed out of offset
// order) but the offset chain must start at 0 and tile the data section
// exactly. begin == end is legal only for zero-element tensors. __metadata__
// values must be strings; the key is reserved (a tensor may not be named
// "__metadata__"). There is no endianness field: data is defined LE.
//
// Read dtypes: F32/F64 map to float32/float64, F16/BF16 widen losslessly to
// float32 (same semantics as LoadPT half/bfloat16 storages), I64 to int64,
// BOOL to bool. Write dtypes: *Tensor of float32/float64/Float16/BFloat16/
// int64/bool (half/bfloat16 write their raw uint16 bits). All other dtype
// names (I32/U8/F8_*, ...) are rejected with the offending name. Non-
// contiguous tensors are packed via contiguousData (safetensors stores
// row-major dense bytes only; python save_file refuses non-contiguous).
//
// SaveST optionally takes entries["__metadata__"] = map[string]string
// (written first, like python save_file's metadata argument). LoadST
// returns tensors only and skips metadata, matching
// safetensors.torch.load_file (metadata is a safe_open-only feature).
package gotorch

import (
	"bytes"
	bin "encoding/binary"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"math"
	"slices"
	"strconv"
	"unicode/utf8"
)

var (
	// ErrSTFormat is returned for malformed, truncated or inconsistent
	// safetensors files (bad header length, invalid JSON, offset chain
	// violations).
	ErrSTFormat = errors.New("gotorch: invalid safetensors file")
	// ErrSTUnsupported is returned for well-formed but unsupported
	// safetensors content (unknown dtype names, non-string metadata,
	// unwritable entry values).
	ErrSTUnsupported = errors.New("gotorch: unsupported safetensors feature")
)

// stMaxHeader mirrors the rust reader MAX_HEADER_SIZE; any larger header
// length field is bogus (a byte-swapped big-endian length lands here too).
const stMaxHeader = 100 << 20

// stInfo is one parsed tensor entry of the JSON header.
type stInfo struct {
	name  string
	dtype string
	shape []int64
	numel int64
	begin int64
	end   int64
}

// stElemSize maps a safetensors dtype name to its byte size; the bool
// reports whether gotorch decodes the dtype at all.
func stElemSize(dtype string) (int64, bool) {
	switch dtype {
	case "F32":
		return 4, true
	case "F64", "I64":
		return 8, true
	case "F16", "BF16":
		return 2, true
	case "BOOL":
		return 1, true
	}
	return 0, false
}

// stJSONValue marshals v without HTML escaping (Encoder appends '\n').
func stJSONValue(v any) []byte {
	var buf bytes.Buffer
	enc := json.NewEncoder(&buf)
	enc.SetEscapeHTML(false)
	if err := enc.Encode(v); err != nil {
		panic("gotorch: stJSONValue: " + err.Error()) // unreachable for strings/maps of strings
	}
	return buf.Bytes()[:buf.Len()-1]
}

// stReadHeader reads a safetensors stream and returns (bytes, header JSON):
// length-prefixed header with size/UTF-8 sanity (the rust reader preamble).
func stReadHeader(r io.Reader) ([]byte, []byte, error) {
	b, err := io.ReadAll(r)
	if err != nil {
		return nil, nil, err
	}
	if len(b) < 8 {
		return nil, nil, fmt.Errorf("%w: header too small (%d bytes)", ErrSTFormat, len(b))
	}
	n := bin.LittleEndian.Uint64(b[:8])
	if n > stMaxHeader {
		return nil, nil, fmt.Errorf("%w: header length %d exceeds %d (big-endian length field?)", ErrSTFormat, n, stMaxHeader)
	}
	if n > uint64(len(b)-8) {
		return nil, nil, fmt.Errorf("%w: header length %d exceeds remaining %d bytes", ErrSTFormat, n, len(b)-8)
	}
	hdr := b[8 : 8+n]
	if !utf8.Valid(hdr) {
		return nil, nil, fmt.Errorf("%w: header is not valid UTF-8", ErrSTFormat)
	}
	return b, hdr, nil
}

// LoadSTMeta returns the "__metadata__" header entry of a safetensors file
// (HF safe_open(...).metadata() 对齐)：键值字符串映射；无元数据返回 nil
// （safe_open.metadata() 无 metadata 时为 None）。仅解析头部，不解码
// 张量数据（dtype/offset 校验属 LoadST）。
func LoadSTMeta(r io.Reader) (map[string]string, error) {
	_, hdr, err := stReadHeader(r)
	if err != nil {
		return nil, err
	}
	dec := json.NewDecoder(bytes.NewReader(hdr))
	if tok, err := dec.Token(); err != nil {
		return nil, fmt.Errorf("%w: header JSON: %v", ErrSTFormat, err)
	} else if d, ok := tok.(json.Delim); !ok || d != '{' {
		return nil, fmt.Errorf("%w: header JSON: not an object", ErrSTFormat)
	}
	for dec.More() {
		keyTok, err := dec.Token()
		if err != nil {
			return nil, fmt.Errorf("%w: header JSON: %v", ErrSTFormat, err)
		}
		k, ok := keyTok.(string)
		if !ok {
			return nil, fmt.Errorf("%w: header JSON: non-string key", ErrSTFormat)
		}
		var v json.RawMessage
		if err := dec.Decode(&v); err != nil {
			return nil, fmt.Errorf("%w: header JSON: %v", ErrSTFormat, err)
		}
		if k == "__metadata__" {
			var meta map[string]string
			if err := json.Unmarshal(v, &meta); err != nil {
				return nil, fmt.Errorf("%w: __metadata__: %v", ErrSTFormat, err)
			}
			return meta, nil
		}
	}
	return nil, nil
}

// LoadST reads a safetensors file into name → tensor. Values are
// *Tensor[float32|float64|int64|bool]; F16/BF16 widen losslessly to
// float32 (see the file comment). The "__metadata__" header entry is
// validated but not returned, matching safetensors.torch.load_file.
func LoadST(r io.Reader) (map[string]any, error) {
	b, hdr, err := stReadHeader(r)
	if err != nil {
		return nil, err
	}
	data := b[8+len(hdr):]

	infos, err := stParseHeader(hdr)
	if err != nil {
		return nil, err
	}
	// Offset chain must tile [0, len(data)) exactly, independent of the
	// The offsets are int64 in [0, len(data)] so the delta sort cannot
	// overflow. infos already carry header order (zero-width tensors keep
	// their header position among equal begin offsets, matching the rust
	// reader's stable sort); the sort is kept as a no-op guard.
	ord := slices.Clone(infos)
	slices.SortStableFunc(ord, func(a, b stInfo) int { return int(a.begin - b.begin) })
	var cursor int64
	for _, in := range ord {
		if in.begin != cursor || in.end < in.begin {
			return nil, fmt.Errorf("%w: invalid offset for tensor %q", ErrSTFormat, in.name)
		}
		cursor = in.end
	}
	if cursor != int64(len(data)) {
		return nil, fmt.Errorf("%w: file not fully covered (%d of %d bytes)", ErrSTFormat, cursor, len(data))
	}

	out := make(map[string]any, len(infos))
	for _, in := range infos {
		v, err := stDecode(in, data[in.begin:in.end])
		if err != nil {
			return nil, err
		}
		out[in.name] = v
	}
	return out, nil
}

// stParseHeader decodes the JSON header into tensor infos with dtype,
// shape and offset-span sanity applied (mirrors the rust deserializer).
func stParseHeader(hdr []byte) ([]stInfo, error) {
	// Parse the header with a token decoder so tensor entries keep their
	// header order: Go maps randomize iteration, and the offset-chain check
	// below relies on file order for zero-width tensors that share a begin
	// offset (a map-derived order would flake the validation).
	infos := make([]stInfo, 0, 16)
	dec := json.NewDecoder(bytes.NewReader(hdr))
	if tok, err := dec.Token(); err != nil {
		return nil, fmt.Errorf("%w: header JSON: %v", ErrSTFormat, err)
	} else if d, ok := tok.(json.Delim); !ok || d != '{' {
		return nil, fmt.Errorf("%w: header JSON: not an object", ErrSTFormat)
	}
	for dec.More() {
		keyTok, err := dec.Token()
		if err != nil {
			return nil, fmt.Errorf("%w: header JSON: %v", ErrSTFormat, err)
		}
		k, ok := keyTok.(string)
		if !ok {
			return nil, fmt.Errorf("%w: header JSON: non-string key", ErrSTFormat)
		}
		var v json.RawMessage
		if err := dec.Decode(&v); err != nil {
			return nil, fmt.Errorf("%w: header JSON: %v", ErrSTFormat, err)
		}
		if k == "__metadata__" {
			var meta map[string]string
			if err := json.Unmarshal(v, &meta); err != nil {
				return nil, fmt.Errorf("%w: __metadata__: %v", ErrSTFormat, err)
			}
			continue // load_file semantics: metadata is not returned
		}
		var obj struct {
			Dtype   *string         `json:"dtype"`
			Shape   *[]json.Number  `json:"shape"`
			Offsets *[2]json.Number `json:"data_offsets"`
		}
		if err := json.Unmarshal(v, &obj); err != nil {
			return nil, fmt.Errorf("%w: tensor %q: %v", ErrSTFormat, k, err)
		}
		switch {
		case obj.Dtype == nil:
			return nil, fmt.Errorf("%w: tensor %q missing dtype", ErrSTFormat, k)
		case obj.Shape == nil:
			return nil, fmt.Errorf("%w: tensor %q missing shape", ErrSTFormat, k)
		case obj.Offsets == nil:
			return nil, fmt.Errorf("%w: tensor %q missing data_offsets", ErrSTFormat, k)
		}
		in := stInfo{name: k, dtype: *obj.Dtype, numel: 1}
		elem, ok := stElemSize(in.dtype)
		if !ok {
			return nil, fmt.Errorf("%w: dtype %q", ErrSTUnsupported, in.dtype)
		}
		for i, s := range *obj.Shape {
			d, err := s.Int64()
			if err != nil || d < 0 {
				return nil, fmt.Errorf("%w: tensor %q dim %d is %q", ErrSTFormat, k, i, s.String())
			}
			if d != 0 && in.numel > math.MaxInt64/d {
				return nil, fmt.Errorf("%w: tensor %q numel overflows", ErrSTFormat, k)
			}
			in.numel *= d
			in.shape = append(in.shape, d)
		}
		begin, err1 := (*obj.Offsets)[0].Int64()
		end, err2 := (*obj.Offsets)[1].Int64()
		if err1 != nil || err2 != nil || begin < 0 || end < begin {
			return nil, fmt.Errorf("%w: tensor %q bad data_offsets %v", ErrSTFormat, k, *obj.Offsets)
		}
		if end-begin != in.numel*elem {
			return nil, fmt.Errorf("%w: tensor %q invalid shape, data type, or offset", ErrSTFormat, k)
		}
		in.begin, in.end = begin, end
		infos = append(infos, in)
	}
	return infos, nil
}

// stDecode materializes one tensor from its raw little-endian bytes.
func stDecode(in stInfo, raw []byte) (any, error) {
	switch in.dtype {
	case "F32", "F16", "BF16":
		out := make([]float32, in.numel)
		for i := range out {
			if in.dtype == "F32" {
				out[i] = math.Float32frombits(bin.LittleEndian.Uint32(raw[i*4:]))
			} else if in.dtype == "F16" {
				out[i] = Float16{bits: bin.LittleEndian.Uint16(raw[i*2:])}.Float32()
			} else {
				out[i] = math.Float32frombits(uint32(bin.LittleEndian.Uint16(raw[i*2:])) << 16)
			}
		}
		return stBuildTensor(out, in)
	case "F64":
		out := make([]float64, in.numel)
		for i := range out {
			out[i] = math.Float64frombits(bin.LittleEndian.Uint64(raw[i*8:]))
		}
		return stBuildTensor(out, in)
	case "I64":
		out := make([]int64, in.numel)
		for i := range out {
			out[i] = int64(bin.LittleEndian.Uint64(raw[i*8:]))
		}
		return stBuildTensor(out, in)
	case "BOOL":
		out := make([]bool, in.numel)
		for i := range out {
			out[i] = raw[i] != 0
		}
		return stBuildTensor(out, in)
	}
	return nil, fmt.Errorf("%w: dtype %q", ErrSTUnsupported, in.dtype)
}

// stBuildTensor wraps decoded data as a contiguous tensor of the file shape.
func stBuildTensor[T DType](data []T, in stInfo) (any, error) {
	sizes := make([]int, len(in.shape))
	for i, s := range in.shape {
		if s > math.MaxInt {
			return nil, fmt.Errorf("%w: tensor %q dim %d overflows int", ErrSTFormat, in.name, i)
		}
		sizes[i] = int(s)
	}
	impl := &TensorImpl[T]{Data: data}
	if err := impl.SetSizesAndStrides(sizes, nil); err != nil {
		return nil, fmt.Errorf("%w: tensor %q shape: %v", ErrSTFormat, in.name, err)
	}
	return &Tensor[T]{Impl: impl}, nil
}

// stEntry buffers one tensor's safetensors payload until the data section.
type stEntry struct {
	name, dtype string
	shape       []byte // JSON literal
	raw         []byte
}

// stEntryOf encodes one tensor: raw little-endian row-major bytes (via
// ptEncodeStorage, which shares the half/bfloat16 bit semantics), the
// safetensors dtype name and the shape literal. Non-contiguous tensors are
// packed by contiguousData.
func stEntryOf[T DType](name string, t *Tensor[T]) (stEntry, error) {
	e := stEntry{name: name}
	if t == nil || t.Impl == nil {
		return e, fmt.Errorf("%w: nil tensor entry", ErrSTFormat)
	}
	for _, s := range t.Impl.Sizes {
		if s < 0 {
			return e, fmt.Errorf("%w: tensor %q has negative size %d", ErrSTFormat, name, s)
		}
	}
	switch any(zeroTyped[T]()).(type) {
	case float32:
		e.dtype = "F32"
	case float64:
		e.dtype = "F64"
	case Float16:
		e.dtype = "F16"
	case BFloat16:
		e.dtype = "BF16"
	case int64:
		e.dtype = "I64"
	case bool:
		e.dtype = "BOOL"
	default: // complex64/complex128
		return e, fmt.Errorf("%w: entry %q of complex dtype", ErrSTUnsupported, name)
	}
	shape := []byte{'['}
	for i, s := range t.Impl.Sizes {
		if i > 0 {
			shape = append(shape, ',')
		}
		shape = strconv.AppendInt(shape, int64(s), 10)
	}
	e.shape = append(shape, ']')
	raw, err := ptEncodeStorage(t.contiguousData())
	if err != nil {
		return e, err // unreachable: the dtype switch above gates the slice type
	}
	e.raw = raw
	return e, nil
}

// SaveST writes entries as a safetensors file readable by
// safetensors.torch.load_file. Entries map names to *Tensor of the
// writeable dtypes (float32/float64/Float16/BFloat16/int64/bool); the
// reserved name "__metadata__" maps to a map[string]string written to the
// header's __metadata__ entry. Tensors are serialized in sorted name order
// with consecutive offsets, so the offset chain is ordered by construction.
func SaveST(w io.Writer, entries map[string]any) error {
	var meta map[string]string
	names := make([]string, 0, len(entries))
	for k, v := range entries {
		if k == "__metadata__" {
			m, ok := v.(map[string]string)
			if !ok {
				return fmt.Errorf("%w: __metadata__ of type %T, want map[string]string", ErrSTUnsupported, v)
			}
			meta = m
			continue
		}
		if !utf8.ValidString(k) {
			return fmt.Errorf("%w: entry name %q is not valid UTF-8", ErrSTFormat, k)
		}
		names = append(names, k)
	}
	slices.Sort(names)

	ents := make([]stEntry, 0, len(names))
	for _, name := range names {
		var e stEntry
		var err error
		switch t := entries[name].(type) {
		case *Tensor[float32]:
			e, err = stEntryOf(name, t)
		case *Tensor[float64]:
			e, err = stEntryOf(name, t)
		case *Tensor[Float16]:
			e, err = stEntryOf(name, t)
		case *Tensor[BFloat16]:
			e, err = stEntryOf(name, t)
		case *Tensor[int64]:
			e, err = stEntryOf(name, t)
		case *Tensor[bool]:
			e, err = stEntryOf(name, t)
		default:
			err = fmt.Errorf("%w: entry %q of type %T", ErrSTUnsupported, name, entries[name])
		}
		if err != nil {
			return err
		}
		ents = append(ents, e)
	}

	// Header: __metadata__ first (python save_file order), then tensors in
	// name order with consecutive offsets; pad to 8-byte alignment.
	var h bytes.Buffer
	h.WriteByte('{')
	if meta != nil {
		h.WriteString(`"__metadata__":`)
		h.Write(stJSONValue(meta))
	}
	var cursor int64
	for i, e := range ents {
		if i > 0 || meta != nil {
			h.WriteByte(',')
		}
		h.Write(stJSONValue(e.name))
		h.WriteString(`:{"dtype":"`)
		h.WriteString(e.dtype)
		h.WriteString(`","shape":`)
		h.Write(e.shape)
		fmt.Fprintf(&h, `,"data_offsets":[%d,%d]}`, cursor, cursor+int64(len(e.raw)))
		cursor += int64(len(e.raw))
	}
	h.WriteByte('}')
	for h.Len()%8 != 0 {
		h.WriteByte(' ')
	}
	if h.Len() > stMaxHeader {
		return fmt.Errorf("%w: header of %d bytes exceeds %d", ErrSTFormat, h.Len(), stMaxHeader)
	}

	var prefix [8]byte
	bin.LittleEndian.PutUint64(prefix[:], uint64(h.Len()))
	for _, p := range [][]byte{prefix[:], h.Bytes()} {
		if _, err := w.Write(p); err != nil {
			return err
		}
	}
	for _, e := range ents {
		if _, err := w.Write(e.raw); err != nil {
			return err
		}
	}
	return nil
}
