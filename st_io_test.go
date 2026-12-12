package gotorch

import (
	"bytes"
	bin "encoding/binary"
	"encoding/json"
	"errors"
	"fmt"
	"math"
	"os"
	"strings"
	"testing"
)

// Expectations in the fixture test below are pinned from real
// safetensors.torch.save_file 0.8.0 / torch 2.4.0 output (wrapper
// /home/pana/.local/share/gotorch-pylibs/gotorch-py3, generator recorded in
// testdata/st_interop/fixture_gen.py); float expectations are raw IEEE bit
// patterns, half/bfloat16 are raw 16-bit patterns.

// stInfoOf returns the file header bytes of a saved stream split as
// (length-prefixed JSON, data section).
func stSplit(t *testing.T, b []byte) ([]byte, []byte) {
	t.Helper()
	n := bin.LittleEndian.Uint64(b[:8])
	if 8+int(n) > len(b) {
		t.Fatalf("bad header length %d in %d bytes", n, len(b))
	}
	return b[8 : 8+n], b[8+n:]
}

func TestLoadSTFixture(t *testing.T) {
	b, err := os.ReadFile("testdata/st_mixed.safetensors")
	if err != nil {
		t.Skipf("fixture missing: %v", err)
	}
	m, err := LoadST(bytes.NewReader(b))
	if err != nil {
		t.Fatalf("LoadST: %v", err)
	}
	if len(m) != 8 {
		t.Fatalf("loaded %d entries, want 8", len(m))
	}
	if _, ok := m["__metadata__"]; ok {
		t.Fatal("metadata must not leak into the entry map")
	}
	// f32 [[1.5, -2.25], [nan, inf]]
	f32t, ok := m["f32"].(*Tensor[float32])
	if !ok {
		t.Fatalf("f32 is %T", m["f32"])
	}
	if fmt.Sprint(f32t.Shape()) != "[2 2]" {
		t.Fatalf("f32 shape %v", f32t.Shape())
	}
	wantF32 := []uint32{0x3fc00000, 0xc0100000, 0x7fc00000, 0x7f800000}
	if got := bits32(f32t.contiguousData()); fmt.Sprint(got) != fmt.Sprint(wantF32) {
		t.Fatalf("f32 bits %v want %v", got, wantF32)
	}
	// f64 [pi, -0.0, 1e-300]
	f64t := m["f64"].(*Tensor[float64])
	wantF64 := []uint64{0x400921fb54442d18, 0x8000000000000000, 0x01a56e1fc2f8f359}
	var gotF64 []uint64
	for _, v := range f64t.contiguousData() {
		gotF64 = append(gotF64, math.Float64bits(v))
	}
	if fmt.Sprint(gotF64) != fmt.Sprint(wantF64) {
		t.Fatalf("f64 bits %v want %v", gotF64, wantF64)
	}
	// f16 [1.5, -2.25, 65504, -inf] widens exactly to f32
	f16t := m["f16"].(*Tensor[float32])
	wantF16F32 := []uint32{0x3fc00000, 0xc0100000, 0x477fe000, 0xff800000}
	if got := bits32(f16t.contiguousData()); fmt.Sprint(got) != fmt.Sprint(wantF16F32) {
		t.Fatalf("f16 widened bits %v want %v", got, wantF16F32)
	}
	// bf16 [1.5, -2.25, 1e-40 subnormal] widens exactly to f32
	bf16t := m["bf16"].(*Tensor[float32])
	wantBF16F32 := []uint32{0x3fc00000, 0xc0100000, 0x00010000}
	if got := bits32(bf16t.contiguousData()); fmt.Sprint(got) != fmt.Sprint(wantBF16F32) {
		t.Fatalf("bf16 widened bits %v want %v", got, wantBF16F32)
	}
	// i64 [1, -2, 2^62]
	i64t := m["i64"].(*Tensor[int64])
	if got, want := i64t.contiguousData(), []int64{1, -2, 4611686018427387904}; fmt.Sprint(got) != fmt.Sprint(want) {
		t.Fatalf("i64 %v want %v", got, want)
	}
	// b [1,0,1,1]
	bt := m["b"].(*Tensor[bool])
	if got, want := bt.contiguousData(), []bool{true, false, true, true}; fmt.Sprint(got) != fmt.Sprint(want) {
		t.Fatalf("bool %v want %v", got, want)
	}
	// empty [0] and 0-dim z
	if e := m["empty"].(*Tensor[float32]); len(e.contiguousData()) != 0 || fmt.Sprint(e.Shape()) != "[0]" {
		t.Fatalf("empty: shape %v data %v", e.Shape(), e.contiguousData())
	}
	if z := m["z"].(*Tensor[float32]); len(z.Shape()) != 0 || z.contiguousData()[0] != 3.5 {
		t.Fatalf("z: shape %v data %v", z.Shape(), z.contiguousData())
	}
}

func TestSTSaveLoadRoundtrip(t *testing.T) {
	f16s := []Float16{F16(1.5), F16(-2.25), F16(65504), HalfFromBits(0xfc00)}
	bf16s := []BFloat16{BF16(1.5), BF16(-2.25), BFloat16FromBits(0x0001)}
	entries := map[string]any{
		"f32":          stFillST(t, 0, []float32{1.5, -2.25, float32(math.NaN()), float32(math.Inf(1))}, 2, 2),
		"f64":          stFillST(t, math.Pi, []float64{math.Pi, math.Copysign(0, -1), 1e-300}, 3),
		"f16":          stFillST(t, Float16{}, f16s, 4),
		"bf16":         stFillST(t, BFloat16{}, bf16s, 3),
		"i64":          stFillST(t, int64(0), []int64{1, -2, math.MaxInt64}, 3),
		"b":            stFillST(t, false, []bool{true, false, true, true}, 4),
		"z":            stFillST(t, 3.5, []float32{3.5}),
		"__metadata__": map[string]string{"format": "pt", "source": "gotorch"},
	}
	var buf bytes.Buffer
	if err := SaveST(&buf, entries); err != nil {
		t.Fatalf("SaveST: %v", err)
	}
	// Writers pad the header to 8-byte alignment (python save_file parity).
	if n := bin.LittleEndian.Uint64(buf.Bytes()[:8]); n%8 != 0 {
		t.Fatalf("header length %d is not 8-aligned", n)
	}
	m, err := LoadST(bytes.NewReader(buf.Bytes()))
	if err != nil {
		t.Fatalf("LoadST: %v", err)
	}
	if len(m) != 7 {
		t.Fatalf("loaded %d entries, want 7 (metadata skipped)", len(m))
	}
	if got := bits32(m["f32"].(*Tensor[float32]).contiguousData()); fmt.Sprint(got) != fmt.Sprint([]uint32{
		0x3fc00000, 0xc0100000, 0x7fc00000, 0x7f800000}) {
		t.Fatalf("f32 bits %v", got)
	}
	if got := m["i64"].(*Tensor[int64]).contiguousData(); fmt.Sprint(got) != fmt.Sprint([]int64{1, -2, math.MaxInt64}) {
		t.Fatalf("i64 %v", got)
	}
	if got := m["b"].(*Tensor[bool]).contiguousData(); fmt.Sprint(got) != fmt.Sprint([]bool{true, false, true, true}) {
		t.Fatalf("bool %v", got)
	}
	// F16/BF16 widen back to the same f32 values; the file keeps raw bits.
	widen := func(vs []Float16) []uint32 {
		out := make([]uint32, len(vs))
		for i, v := range vs {
			out[i] = math.Float32bits(v.Float32())
		}
		return out
	}
	widenB := func(vs []BFloat16) []uint32 {
		out := make([]uint32, len(vs))
		for i, v := range vs {
			out[i] = math.Float32bits(v.Float32())
		}
		return out
	}
	if got := bits32(m["f16"].(*Tensor[float32]).contiguousData()); fmt.Sprint(got) != fmt.Sprint(widen(f16s)) {
		t.Fatalf("f16 widened %v want %v", got, widen(f16s))
	}
	if got := bits32(m["bf16"].(*Tensor[float32]).contiguousData()); fmt.Sprint(got) != fmt.Sprint(widenB(bf16s)) {
		t.Fatalf("bf16 widened %v want %v", got, widenB(bf16s))
	}
	// Raw file bytes carry the uint16 bit patterns little-endian.
	hdr, data := stSplit(t, buf.Bytes())
	var infos map[string]struct {
		Dtype       string `json:"dtype"`
		DataOffsets []int  `json:"data_offsets"`
	}
	if err := json.Unmarshal(hdr, &infos); err != nil {
		t.Fatal(err)
	}
	raw16 := func(name string) []uint16 {
		off := infos[name].DataOffsets
		out := make([]uint16, (off[1]-off[0])/2)
		for i := range out {
			out[i] = bin.LittleEndian.Uint16(data[off[0]+i*2:])
		}
		return out
	}
	if got, want := raw16("f16"), []uint16{0x3e00, 0xc080, 0x7bff, 0xfc00}; fmt.Sprint(got) != fmt.Sprint(want) {
		t.Fatalf("f16 file bits %v want %v", got, want)
	}
	if got, want := raw16("bf16"), []uint16{0x3fc0, 0xc010, 0x0001}; fmt.Sprint(got) != fmt.Sprint(want) {
		t.Fatalf("bf16 file bits %v want %v", got, want)
	}
	// Metadata is stored under the reserved header key.
	var meta struct {
		Metadata map[string]string `json:"__metadata__"`
	}
	if err := json.Unmarshal(hdr, &meta); err != nil {
		t.Fatal(err)
	}
	if got, want := meta.Metadata, (map[string]string{"format": "pt", "source": "gotorch"}); fmt.Sprint(got) != fmt.Sprint(want) {
		t.Fatalf("metadata %v want %v", got, want)
	}
	// Equal maps produce equal bytes (sorted names, deterministic layout).
	var again bytes.Buffer
	if err := SaveST(&again, entries); err != nil {
		t.Fatal(err)
	}
	if !bytes.Equal(buf.Bytes(), again.Bytes()) {
		t.Fatal("SaveST is not deterministic")
	}
}

// stFillST builds a tensor of value/slice + sizes for roundtrip tests.
func stFillST[T DType](t *testing.T, fill T, vs []T, sizes ...int) *Tensor[T] {
	t.Helper()
	tv, err := Full(fill, sizes...)
	if err != nil {
		t.Fatal(err)
	}
	copy(tv.Impl.Data, vs)
	return tv
}

func TestSTSaveNonContiguous(t *testing.T) {
	x := stFillST(t, 0, []float32{0, 1, 2, 3, 4, 5}, 2, 3)
	xt, err := Transpose(x, 0, 1)
	if err != nil {
		t.Fatal(err)
	}
	ex, err := Expand(x, 3, 2, 3)
	if err != nil {
		t.Fatal(err)
	}
	// Contiguous-but-offset slice over the shared storage.
	impl := &TensorImpl[float32]{Data: x.Impl.Data, Offset: 3}
	if err := impl.SetSizesAndStrides([]int{1, 3}, []int{3, 1}); err != nil {
		t.Fatal(err)
	}
	sl := &Tensor[float32]{Impl: impl}

	var buf bytes.Buffer
	if err := SaveST(&buf, map[string]any{"xt": xt, "ex": ex, "sl": sl}); err != nil {
		t.Fatalf("SaveST non-contiguous: %v", err)
	}
	m, err := LoadST(bytes.NewReader(buf.Bytes()))
	if err != nil {
		t.Fatal(err)
	}
	if got, want := m["xt"].(*Tensor[float32]).contiguousData(), []float32{0, 3, 1, 4, 2, 5}; fmt.Sprint(got) != fmt.Sprint(want) {
		t.Fatalf("transpose packed %v want %v", got, want)
	}
	if got := m["ex"].(*Tensor[float32]); fmt.Sprint(got.Shape()) != "[3 2 3]" || fmt.Sprint(got.contiguousData()[:6]) != fmt.Sprint([]float32{0, 1, 2, 3, 4, 5}) {
		t.Fatalf("expand packed shape %v data %v", got.Shape(), got.contiguousData()[:6])
	}
	if got, want := m["sl"].(*Tensor[float32]).contiguousData(), []float32{3, 4, 5}; fmt.Sprint(got) != fmt.Sprint(want) {
		t.Fatalf("slice packed %v want %v", got, want)
	}
}

func TestSTEmptyAndMetaOnly(t *testing.T) {
	var buf bytes.Buffer
	if err := SaveST(&buf, map[string]any{}); err != nil {
		t.Fatal(err)
	}
	m, err := LoadST(bytes.NewReader(buf.Bytes()))
	if err != nil || len(m) != 0 {
		t.Fatalf("empty entries: %v %v", m, err)
	}
	metaOnly := map[string]any{"__metadata__": map[string]string{"format": "pt"}}
	buf.Reset()
	if err := SaveST(&buf, metaOnly); err != nil {
		t.Fatal(err)
	}
	if m, err = LoadST(bytes.NewReader(buf.Bytes())); err != nil || len(m) != 0 {
		t.Fatalf("metadata-only: %v %v", m, err)
	}
	if hdr, _ := stSplit(t, buf.Bytes()); !strings.Contains(string(hdr), `"__metadata__":{"format":"pt"}`) {
		t.Fatalf("metadata missing from header: %s", hdr)
	}
}

func TestSTLoadErrors(t *testing.T) {
	cases := []struct {
		name string
		file []byte
		want error
	}{
		{"short file", []byte{1, 2}, ErrSTFormat},
		{"empty file", nil, ErrSTFormat},
		{"big-endian length", append([]byte{0, 0, 0, 0, 0, 0, 0, 4}, []byte(`{"a":{"dtype":"F32","shape":[1],"data_offsets":[0,4]}}`)...), ErrSTFormat},
		{"length exceeds file", craftSTRaw(t, `{"a":{"dtype":"F32","shape":[1],"data_offsets":[0,4]}}`, 0), ErrSTFormat},
		{"invalid JSON", craftSTRaw(t, `{bad`, 4), ErrSTFormat},
	}
	errCases := []struct {
		name    string
		hdr     string
		datalen int
		want    error
	}{
		{"unknown dtype I32", `{"a":{"dtype":"I32","shape":[1],"data_offsets":[0,4]}}`, 4, ErrSTUnsupported},
		{"unknown dtype F8", `{"a":{"dtype":"F8_E4M3","shape":[1],"data_offsets":[0,1]}}`, 4, ErrSTUnsupported},
		{"missing dtype", `{"a":{"shape":[1],"data_offsets":[0,4]}}`, 4, ErrSTFormat},
		{"missing shape", `{"a":{"dtype":"F32","data_offsets":[0,4]}}`, 4, ErrSTFormat},
		{"missing offsets", `{"a":{"dtype":"F32","shape":[1]}}`, 4, ErrSTFormat},
		{"negative dim", `{"a":{"dtype":"F32","shape":[-1],"data_offsets":[0,0]}}`, 4, ErrSTFormat},
		{"float offsets", `{"a":{"dtype":"F32","shape":[1],"data_offsets":[0.0,4.0]}}`, 4, ErrSTFormat},
		{"dtype-size mismatch", `{"a":{"dtype":"F32","shape":[2],"data_offsets":[0,4]}}`, 8, ErrSTFormat},
		{"first begin not 0", `{"a":{"dtype":"F32","shape":[1],"data_offsets":[4,8]}}`, 8, ErrSTFormat},
		{"middle hole", `{"x":{"dtype":"F32","shape":[1],"data_offsets":[0,4]},"y":{"dtype":"F32","shape":[1],"data_offsets":[8,12]}}`, 4, ErrSTFormat},
		{"overlap", `{"x":{"dtype":"F32","shape":[1],"data_offsets":[0,4]},"y":{"dtype":"F32","shape":[1],"data_offsets":[2,6]}}`, 4, ErrSTFormat},
		{"begin after end", `{"a":{"dtype":"F32","shape":[1],"data_offsets":[4,0]}}`, 4, ErrSTFormat},
		{"end beyond data", `{"a":{"dtype":"F32","shape":[2],"data_offsets":[0,8]}}`, 4, ErrSTFormat},
		{"trailing bytes", `{"a":{"dtype":"F32","shape":[1],"data_offsets":[0,4]}}`, 8, ErrSTFormat},
		{"metadata int value", `{"a":{"dtype":"F32","shape":[1],"data_offsets":[0,4]},"__metadata__":{"n":3}}`, 4, ErrSTFormat},
		{"tensor named __metadata__", `{"__metadata__":{"dtype":"F32","shape":[1],"data_offsets":[0,4]}}`, 4, ErrSTFormat},
		{"non-UTF8 header", "\xff\xfe\xfd\xfc", 0, ErrSTFormat},
	}
	for _, c := range cases {
		t.Run(c.name, func(t *testing.T) {
			_, err := LoadST(bytes.NewReader(c.file))
			if !errors.Is(err, c.want) {
				t.Fatalf("err %v, want %v", err, c.want)
			}
		})
	}
	for _, c := range errCases {
		t.Run(c.name, func(t *testing.T) {
			_, err := LoadST(bytes.NewReader(craftSTRaw(t, c.hdr, c.datalen)))
			if !errors.Is(err, c.want) {
				t.Fatalf("err %v, want %v", err, c.want)
			}
		})
	}
}

func TestSTSaveErrors(t *testing.T) {
	cases := []struct {
		name    string
		entries func(t *testing.T) map[string]any
		want    error
	}{
		{"bad value type", func(t *testing.T) map[string]any {
			return map[string]any{"x": "tensor"}
		}, ErrSTUnsupported},
		{"nil tensor", func(t *testing.T) map[string]any {
			return map[string]any{"x": (*Tensor[float32])(nil)}
		}, ErrSTFormat},
		{"negative size", func(t *testing.T) map[string]any {
			return map[string]any{"x": &Tensor[float32]{Impl: &TensorImpl[float32]{Data: []float32{1}, Numel: 1, Contig: true, Sizes: []int{-1}, Strides: []int{1}}}}
		}, ErrSTFormat},
		{"bad metadata type", func(t *testing.T) map[string]any {
			return map[string]any{"__metadata__": 3}
		}, ErrSTUnsupported},
		{"non-UTF8 name", func(t *testing.T) map[string]any {
			return map[string]any{"w\xC0iffe": stFillST(t, 0, []float32{1})}
		}, ErrSTFormat},
	}
	for _, c := range cases {
		t.Run(c.name, func(t *testing.T) {
			var buf bytes.Buffer
			err := SaveST(&buf, c.entries(t))
			if !errors.Is(err, c.want) {
				t.Fatalf("err %v, want %v", err, c.want)
			}
		})
	}
	// Complex tensors are a DType member but not a safetensors dtype.
	cx, err := Full(complex64(1+2i), 2)
	if err != nil {
		t.Fatal(err)
	}
	var buf bytes.Buffer
	if err := SaveST(&buf, map[string]any{"c": cx}); !errors.Is(err, ErrSTUnsupported) {
		t.Fatalf("complex err %v, want %v", err, ErrSTUnsupported)
	}
}

// TestSTHeaderOrderIndependence: readers must accept tensors listed out of
// offset order (python load_file accepts this, probed).
func TestSTHeaderOrderIndependence(t *testing.T) {
	b := craftSTRaw(t, `{"y":{"dtype":"F32","shape":[1],"data_offsets":[4,8]},"x":{"dtype":"F32","shape":[1],"data_offsets":[0,4]}}`, 8)
	m, err := LoadST(bytes.NewReader(b))
	if err != nil {
		t.Fatalf("out-of-order header rejected: %v", err)
	}
	if len(m) != 2 {
		t.Fatalf("loaded %d entries", len(m))
	}
}

// craftSTRaw builds a file from a raw JSON header + zero-filled data.
func craftSTRaw(t *testing.T, hdr string, datalen int) []byte {
	t.Helper()
	for len(hdr)%8 != 0 {
		hdr += " "
	}
	var buf bytes.Buffer
	var n [8]byte
	bin.LittleEndian.PutUint64(n[:], uint64(len(hdr)))
	buf.Write(n[:])
	buf.WriteString(hdr)
	buf.Write(bytes.Repeat([]byte{0xa5}, datalen))
	return buf.Bytes()
}

// TestLoadSTMeta：__metadata__ 头条目独立读取（HF safe_open.metadata()
// 对齐）。探针 p11（2026-12）：python save_file(metadata=…) → safe_open
// metadata() 读回 {'format':'pt', …,'note':'héllo'}，gotorch LoadSTMeta
// 对同文件逐键一致；无 metadata 文件 safe_open 返回 None ↔ gotorch nil。
func TestLoadSTMeta(t *testing.T) {
	meta := map[string]string{"format": "pt", "source": "gotorch", "note": "héllo"}
	w, err := New([]float32{1, 2, 3, 4, 5, 6}, 2, 3)
	if err != nil {
		t.Fatal(err)
	}
	entries := map[string]any{"w": w, "__metadata__": meta}
	var buf bytes.Buffer
	if err := SaveST(&buf, entries); err != nil {
		t.Fatal(err)
	}
	got, err := LoadSTMeta(&buf)
	if err != nil {
		t.Fatal(err)
	}
	if len(got) != len(meta) {
		t.Fatalf("metadata %v, want %v", got, meta)
	}
	for k, v := range meta {
		if got[k] != v {
			t.Fatalf("metadata[%q]=%q, want %q", k, got[k], v)
		}
	}
	// 无 metadata → nil（safe_open None 对齐）。
	var plain bytes.Buffer
	if err := SaveST(&plain, map[string]any{"w": w}); err != nil {
		t.Fatal(err)
	}
	none, err := LoadSTMeta(&plain)
	if err != nil {
		t.Fatal(err)
	}
	if none != nil {
		t.Fatalf("no-metadata file: got %v, want nil", none)
	}
	// 坏头 → ErrSTFormat。
	if _, err := LoadSTMeta(bytes.NewReader([]byte{1, 2, 3})); !errors.Is(err, ErrSTFormat) {
		t.Fatalf("short header: want ErrSTFormat, got %v", err)
	}
}
