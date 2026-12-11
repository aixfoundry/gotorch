package gotorch

import (
	"archive/zip"
	"bytes"
	bin "encoding/binary"
	"fmt"
	"math"
	"os"
	"testing"
)

// Expected values below are pinned from real torch 2.4.0 output
// (wrapper /home/pana/.local/share/gotorch-pylibs/gotorch-py3), fixture
// generator recorded in the pt-interop batch report; float expectations
// are raw IEEE bit patterns.

// bits32 reinterprets float32s as their bit patterns for exact comparison.
func bits32(vs []float32) []uint32 {
	out := make([]uint32, len(vs))
	for i, v := range vs {
		out[i] = math.Float32bits(v)
	}
	return out
}

// f32bitsHex builds a float32 slice from hexadecimal bit patterns.
func f32BitsHex(hexes []int64) []float32 {
	out := make([]float32, len(hexes))
	for i, h := range hexes {
		out[i] = math.Float32frombits(uint32(h))
	}
	return out
}

// wantTensorF32 asserts shape/strides/offset and bit-exact values.
func wantTensorF32(t *testing.T, name string, v any, sizes, strides []int, offset int, want []float32) {
	t.Helper()
	f, ok := v.(*Tensor[float32])
	if !ok {
		t.Fatalf("entry %q is %T, want *Tensor[float32]", name, v)
	}
	if fmt.Sprint(f.Shape()) != fmt.Sprint(sizes) || fmt.Sprint(f.Strides()) != fmt.Sprint(strides) || f.Impl.Offset != offset {
		t.Fatalf("entry %q meta: shape %v strides %v offset %d, want %v %v %d", name, f.Shape(), f.Strides(), f.Impl.Offset, sizes, strides, offset)
	}
	got := bits32(f.contiguousData())
	if fmt.Sprint(got) != fmt.Sprint(bits32(want)) {
		t.Fatalf("entry %q bits: %v, want %v", name, got, bits32(want))
	}
}

// craftPT builds an in-memory zip container with the given extra entries.
func craftPT(t *testing.T, pkl []byte, extra map[string][]byte) []byte {
	t.Helper()
	var buf bytes.Buffer
	zw := zip.NewWriter(&buf)
	for _, name := range []string{"data.pkl"} {
		w, err := zw.Create(ptZipPrefix + name)
		if err != nil {
			t.Fatal(err)
		}
		if _, err := w.Write(pkl); err != nil {
			t.Fatal(err)
		}
	}
	for name, body := range extra {
		w, err := zw.Create(ptZipPrefix + name)
		if err != nil {
			t.Fatal(err)
		}
		if _, err := w.Write(body); err != nil {
			t.Fatal(err)
		}
	}
	if err := zw.Close(); err != nil {
		t.Fatal(err)
	}
	return buf.Bytes()
}

// craftPickle hand-assembles small pickle streams for error-path tests
// (bytes follow the protocol 2 spec verified against the fixtures).
type pickleBuf struct{ bytes.Buffer }

func (b *pickleBuf) byteStr(s string) {
	b.WriteByte(0x8c)
	b.WriteByte(byte(len(s)))
	b.WriteString(s)
}
func (b *pickleBuf) global(mod, name string) {
	b.WriteByte(0x63)
	b.WriteString(mod + "\n" + name + "\n")
}
func (b *pickleBuf) int1(v byte) { b.WriteByte(0x4b); b.WriteByte(v) }
func (b *pickleBuf) tuple1()     { b.WriteByte(0x85) }
func (b *pickleBuf) tuple2()     { b.WriteByte(0x86) }

// craftStoragePid emits ('storage', GLOBAL dtype, key, 'cpu', numel) + BINPERSID.
func craftStoragePid(b *pickleBuf, dtype, key string, numel byte) {
	b.WriteByte(0x28) // MARK
	b.byteStr("storage")
	b.global("torch", dtype)
	b.byteStr(key)
	b.byteStr("cpu")
	b.int1(numel)
	b.WriteByte(0x74) // TUPLE
	b.WriteByte(0x51) // BINPERSID
}

func TestLoadPTFixtures(t *testing.T) {
	tests := []struct {
		file  string
		n     int
		check func(t *testing.T, m map[string]any)
	}{
		{"testdata/pt_f32.pt", 1, func(t *testing.T, m map[string]any) {
			wantTensorF32(t, "x", m["x"], []int{2, 2}, []int{2, 1}, 0,
				f32BitsHex([]int64{0x3fc00000, 0xc0100000, 0x40400000, 0x40900000}))
		}},
		{"testdata/pt_mixed.pt", 4, func(t *testing.T, m map[string]any) {
			wantTensorF32(t, "f32", m["f32"], []int{3}, []int{1}, 0,
				f32BitsHex([]int64{0x3f800000, 0xbf000000, 0x40500000}))
			f64, ok := m["f64"].(*Tensor[float64])
			if !ok || fmt.Sprint(f64.contiguousData()) != "[2.5 -7]" {
				t.Fatalf("f64 = %T %v", m["f64"], f64)
			}
			i64, ok := m["i64"].(*Tensor[int64])
			if !ok || fmt.Sprint(i64.contiguousData()) != "[-1 2 1099511627776]" {
				t.Fatalf("i64 = %T %v", m["i64"], i64)
			}
			bo, ok := m["bo"].(*Tensor[bool])
			if !ok || fmt.Sprint(bo.contiguousData()) != "[true false true]" {
				t.Fatalf("bo = %T %v", m["bo"], bo)
			}
		}},
		{"testdata/pt_state.pt", 3, func(t *testing.T, m map[string]any) {
			// torch 2.4.0 torch.manual_seed(0) randn, bit-exact.
			wantTensorF32(t, "weight", m["weight"], []int{2, 3}, []int{3, 1}, 0,
				f32BitsHex([]int64{0x3fc53f5c, -0x4169c3b0, -0x3ff48eb7, 0x3f1184b6, -0x40752e5f, -0x404cfad3}))
			wantTensorF32(t, "bias", m["bias"], []int{2}, []int{1}, 0,
				f32BitsHex([]int64{0x3ece837a, 0x3f5688e5}))
			if v, ok := m["epoch"].(int64); !ok || v != 5 {
				t.Fatalf("epoch = %T %v, want int64 5", m["epoch"], m["epoch"])
			}
		}},
		{"testdata/pt_nested.pt", 2, func(t *testing.T, m map[string]any) {
			cfg, ok := m["cfg"].(map[string]any)
			if !ok || cfg["name"] != "net" || cfg["lr"] != 0.001 {
				t.Fatalf("cfg = %#v", m["cfg"])
			}
			flags, ok := cfg["flags"].([]any)
			if !ok || flags[0] != true || flags[1] != false {
				t.Fatalf("flags = %#v", cfg["flags"])
			}
			groups, ok := m["groups"].([]any)
			if !ok || fmt.Sprint(groups[0]) != "[1 2]" || groups[2].([]any)[1] != nil {
				t.Fatalf("groups = %#v", m["groups"])
			}
		}},
		{"testdata/pt_f16.pt", 1, func(t *testing.T, m map[string]any) {
			// HalfStorage reads as float32 (exact widening).
			wantTensorF32(t, "h", m["h"], []int{3}, []int{1}, 0,
				f32BitsHex([]int64{0x3f800000, 0x40200000, -0x40c00000}))
		}},
		{"testdata/pt_bf16.pt", 1, func(t *testing.T, m map[string]any) {
			// BFloat16Storage reads as float32 (bit shift, exact).
			wantTensorF32(t, "bf", m["bf"], []int{2}, []int{1}, 0,
				f32BitsHex([]int64{0x3dcd0000, -0x3fa00000}))
		}},
		{"testdata/pt_views.pt", 3, func(t *testing.T, m map[string]any) {
			// transpose view: 3x2 stride (1,3) over the 2x3 base storage.
			wantTensorF32(t, "tr", m["tr"], []int{3, 2}, []int{1, 3}, 0,
				f32BitsHex([]int64{0x3f800000, 0x40800000, 0x40000000, 0x40a00000, 0x40400000, 0x40c00000}))
			// slice view: offset 1.
			wantTensorF32(t, "sl", m["sl"], []int{4}, []int{1}, 1,
				f32BitsHex([]int64{0x40000000, 0x40400000, 0x40800000, 0x40a00000}))
			// expand view: stride (0,1) over 2-element storage.
			wantTensorF32(t, "ex", m["ex"], []int{4, 2}, []int{0, 1}, 0,
				f32BitsHex([]int64{0x40e00000, 0x41000000, 0x40e00000, 0x41000000, 0x40e00000, 0x41000000, 0x40e00000, 0x41000000}))
		}},
		{"testdata/pt_scalars.pt", 8, func(t *testing.T, m map[string]any) {
			z, ok := m["z"].(*Tensor[float64])
			if !ok || len(z.Shape()) != 0 || z.contiguousData()[0] != 3.14 {
				t.Fatalf("z = %T %v", m["z"], m["z"])
			}
			e, ok := m["e"].(*Tensor[float32])
			if !ok || len(e.Shape()) != 1 || e.Shape()[0] != 0 {
				t.Fatalf("e = %T %v", m["e"], m["e"])
			}
			if m["big"] != int64(1<<40) || m["neg"] != int64(-3) || m["f"] != 2.5 ||
				m["s"] != "hello" || m["n"] != nil || m["bo"] != true {
				t.Fatalf("scalars = %#v", m)
			}
		}},
		{"testdata/pt_proto5.pt", 2, func(t *testing.T, m map[string]any) {
			// protocol 5 pickles: FRAME/MEMOIZE/SHORT_BINUNICODE must parse.
			wantTensorF32(t, "x", m["x"], []int{2}, []int{1}, 0,
				f32BitsHex([]int64{0x3f800000, 0x40000000}))
			if m["y"] != "-meta" {
				t.Fatalf("y = %#v", m["y"])
			}
		}},
		{"testdata/pt_legacy.pt", 2, func(t *testing.T, m map[string]any) {
			// pre-1.6 non-zip format, read-only.
			wantTensorF32(t, "x", m["x"], []int{2}, []int{1}, 0,
				f32BitsHex([]int64{1069547520, 1075838976}))
			y, ok := m["y"].(*Tensor[int64])
			if !ok || y.Impl.Offset != 2 || fmt.Sprint(y.contiguousData()) != "[2 3]" {
				t.Fatalf("y = %T %v", m["y"], m["y"])
			}
		}},
	}
	for _, tc := range tests {
		t.Run(tc.file, func(t *testing.T) {
			f, err := os.Open(tc.file)
			if err != nil {
				t.Fatal(err)
			}
			defer f.Close()
			m, err := LoadPT(f)
			if err != nil {
				t.Fatalf("LoadPT: %v", err)
			}
			if len(m) != tc.n {
				t.Fatalf("got %d entries, want %d", len(m), tc.n)
			}
			tc.check(t, m)
		})
	}
}

// ptCompareValues deep-compares LoadPT output against expected values,
// bit-exact for tensors.
func ptCompareValues(t *testing.T, got map[string]any, want map[string]any) {
	t.Helper()
	if len(got) != len(want) {
		t.Fatalf("entry count %d, want %d", len(got), len(want))
	}
	for k, wv := range want {
		gv, ok := got[k]
		if !ok {
			t.Fatalf("missing entry %q", k)
		}
		switch w := wv.(type) {
		case *Tensor[float32]:
			g, ok := gv.(*Tensor[float32])
			if !ok || !ptTensorEqualF64(g, w) {
				t.Fatalf("entry %q tensor mismatch", k)
			}
		case string, nil, bool:
			if gv != wv {
				t.Fatalf("entry %q = %#v, want %#v", k, gv, wv)
			}
		case int:
			if gv != int64(w) {
				t.Fatalf("entry %q = %#v, want %d", k, gv, w)
			}
		case int64:
			if gv != w {
				t.Fatalf("entry %q = %#v, want %d", k, gv, w)
			}
		case float64:
			if math.Float64bits(gv.(float64)) != math.Float64bits(w) {
				t.Fatalf("entry %q = %v, want %v", k, gv, w)
			}
		case []any:
			g, ok := gv.([]any)
			if !ok || fmt.Sprint(g) != fmt.Sprint(w) {
				t.Fatalf("entry %q list = %#v, want %#v", k, gv, w)
			}
		case map[string]any:
			g, ok := gv.(map[string]any)
			if !ok {
				t.Fatalf("entry %q map is %T", k, gv)
			}
			for mk, mv := range w {
				if fmt.Sprint(g[mk]) != fmt.Sprint(mv) {
					t.Fatalf("entry %q map[%q] = %#v, want %#v", k, mk, g[mk], mv)
				}
			}
		}
	}
}

// ptTensorEqualF64 compares tensors bit-exactly via float64 re-encoding of
// the logical values plus shape/stride/offset.
func ptTensorEqualF64(got, want any) bool {
	g, ok1 := got.(*Tensor[float32])
	w, ok2 := want.(*Tensor[float32])
	if ok1 != ok2 {
		return false
	}
	if ok1 {
		if fmt.Sprint(g.Shape()) != fmt.Sprint(w.Shape()) || fmt.Sprint(g.Strides()) != fmt.Sprint(w.Strides()) || g.Impl.Offset != w.Impl.Offset {
			return false
		}
		gd, wd := g.contiguousData(), w.contiguousData()
		for i := range gd {
			if math.Float32bits(gd[i]) != math.Float32bits(wd[i]) {
				return false
			}
		}
		return true
	}
	// int64/bool handled through fmt of logical values
	return fmt.Sprint(got) == fmt.Sprint(want)
}

func TestPTRoundTrip(t *testing.T) {
	base, _ := New([]float32{1, 2, 3, 4, 5, 6}, 2, 3)
	tr, _ := base.AsStrided([]int{3, 2}, []int{1, 3}, 0) // transpose view
	ex, _ := base.AsStrided([]int{4, 3}, []int{0, 1}, 0) // expand view
	i64, _ := New([]int64{-5, 1 << 40}, 2)
	bo, _ := New([]bool{true, false, true}, 3)
	f64t, _ := New([]float64{math.Pi, -0.0, math.Inf(1), 1e-300}, 4)
	scal, _ := Zeros[float64]() // 0-dim
	if err := scal.Impl.SetSizesAndStrides(nil, nil); err != nil {
		t.Fatal(err)
	}
	empt, _ := Zeros[float32](0)
	rg, _ := New([]float32{9}, 1)
	rg.Impl.RequiresGrad = true
	entries := map[string]any{
		"z":    tr,
		"ex":   ex,
		"i64":  i64,
		"bo":   bo,
		"f64":  f64t,
		"dim0": scal,
		"empt": empt,
		"rg":   rg,
		"s":    "héllo",
		"big":  int64(1) << 62,
		"neg":  -7,
		"pi":   math.Pi,
		"t":    true,
		"n":    nil,
		"list": []any{int64(1), "two", 3.0, []any{int64(4)}},
		"map":  map[string]any{"deep": true, "lr": 0.001},
	}
	var buf bytes.Buffer
	if err := SavePT(&buf, entries); err != nil {
		t.Fatalf("SavePT: %v", err)
	}
	got, err := LoadPT(bytes.NewReader(buf.Bytes()))
	if err != nil {
		t.Fatalf("LoadPT: %v", err)
	}
	ptCompareValues(t, got, entries)
	// Stride/offset semantics preserved for views.
	if got := got["z"].(*Tensor[float32]); fmt.Sprint(got.Strides()) != "[1 3]" || got.Impl.Offset != 0 {
		t.Fatalf("view strides/offset: %v %d", got.Strides(), got.Impl.Offset)
	}
	if got := got["ex"].(*Tensor[float32]); fmt.Sprint(got.Strides()) != "[0 1]" {
		t.Fatalf("expand strides: %v", got.Strides())
	}
	if !got["rg"].(*Tensor[float32]).Impl.RequiresGrad {
		t.Fatal("requires_grad lost in round trip")
	}
	// element access through loaded non-contiguous view
	if v, err := got["z"].(*Tensor[float32]).Index(2, 1); err != nil || v != 6 {
		t.Fatalf("Index(2,1) = %v, %v; want 6", v, err)
	}
}

func TestPTSaveDeterministic(t *testing.T) {
	tn, _ := New([]float32{1, 2}, 2)
	entries := map[string]any{"a": tn, "b": "x", "m": map[string]any{"k": 1.5, "a": false}}
	var b1, b2 bytes.Buffer
	if err := SavePT(&b1, entries); err != nil {
		t.Fatal(err)
	}
	if err := SavePT(&b2, entries); err != nil {
		t.Fatal(err)
	}
	if !bytes.Equal(b1.Bytes(), b2.Bytes()) {
		t.Fatal("SavePT output is not deterministic")
	}
}

func TestPTErrorPaths(t *testing.T) {
	t.Run("bad magic", func(t *testing.T) {
		if _, err := LoadPT(bytes.NewReader([]byte("GTCH junk"))); err == nil {
			t.Fatal("want error for non-pt bytes")
		}
		if _, err := LoadPT(bytes.NewReader(nil)); err == nil {
			t.Fatal("want error for empty file")
		}
	})
	t.Run("truncated zip", func(t *testing.T) {
		tn, _ := New([]float32{1, 2, 3}, 3)
		var buf bytes.Buffer
		if err := SavePT(&buf, map[string]any{"x": tn}); err != nil {
			t.Fatal(err)
		}
		full := buf.Bytes()
		for _, cut := range []int{10, 200, len(full) / 2} {
			if _, err := LoadPT(bytes.NewReader(full[:cut])); err == nil {
				t.Fatalf("want error for truncation at %d", cut)
			}
		}
	})
	t.Run("truncated legacy", func(t *testing.T) {
		raw, err := os.ReadFile("testdata/pt_legacy.pt")
		if err != nil {
			t.Fatal(err)
		}
		if _, err := LoadPT(bytes.NewReader(raw[:len(raw)-8])); err == nil {
			t.Fatal("want error for truncated legacy file")
		}
	})
	t.Run("unsupported opcode", func(t *testing.T) {
		// ASCII LIST opcode 'l' (proto 0) is outside the supported table.
		var b pickleBuf
		b.WriteByte(0x80)
		b.WriteByte(2)
		b.WriteByte(0x6c)
		if _, err := LoadPT(bytes.NewReader(b.Bytes())); err == nil {
			t.Fatal("want ErrPTUnsupported for opcode 0x6c")
		} else if !isErrPT(err, ErrPTUnsupported) {
			t.Fatalf("want ErrPTUnsupported, got %v", err)
		}
	})
	t.Run("unsupported storage dtype", func(t *testing.T) {
		var b pickleBuf
		b.WriteByte(0x80)
		b.WriteByte(2)
		b.WriteByte(0x7d) // EMPTY_DICT
		b.WriteByte(0x28)
		b.byteStr("x")
		b.global("torch._utils", "_rebuild_tensor_v2")
		b.WriteByte(0x28)
		craftStoragePid(&b, "Uint8Storage", "0", 1)
		b.int1(0)         // offset
		b.WriteByte(0x29) // size ()
		b.WriteByte(0x29) // stride ()
		b.WriteByte(0x89) // NEWFALSE
		b.global("collections", "OrderedDict")
		b.WriteByte(0x29)
		b.WriteByte(0x52) // REDUCE (OrderedDict)
		b.WriteByte(0x74) // TUPLE args
		b.WriteByte(0x52) // REDUCE rebuild
		b.WriteByte(0x75) // SETITEMS
		b.WriteByte(0x2e) // STOP
		pkl := craftPT(t, b.Bytes(), map[string][]byte{
			"byteorder": []byte("little"), "data/0": {1}, "version": []byte("3\n")})
		if _, err := LoadPT(bytes.NewReader(pkl)); !isErrPT(err, ErrPTUnsupported) {
			t.Fatalf("want ErrPTUnsupported, got %v", err)
		}
	})
	t.Run("bad rebuild stride arity", func(t *testing.T) {
		var b pickleBuf
		b.WriteByte(0x80)
		b.WriteByte(2)
		b.WriteByte(0x7d)
		b.WriteByte(0x28)
		b.byteStr("x")
		b.global("torch._utils", "_rebuild_tensor_v2")
		b.WriteByte(0x28)
		craftStoragePid(&b, "FloatStorage", "0", 1)
		b.int1(0)         // offset
		b.WriteByte(0x29) // size ()
		b.WriteByte(0x28) // stride (1,): 0 strides for 0 dims -> error
		b.int1(1)
		b.tuple1()
		b.WriteByte(0x89)
		b.global("collections", "OrderedDict")
		b.WriteByte(0x29)
		b.WriteByte(0x52)
		b.WriteByte(0x74)
		b.WriteByte(0x52)
		b.WriteByte(0x75)
		b.WriteByte(0x2e)
		pkl := craftPT(t, b.Bytes(), map[string][]byte{
			"byteorder": []byte("little"), "data/0": f32le(1), "version": []byte("3\n")})
		if _, err := LoadPT(bytes.NewReader(pkl)); !isErrPT(err, ErrPTFormat) {
			t.Fatalf("want ErrPTFormat, got %v", err)
		}
	})
	t.Run("storage too small", func(t *testing.T) {
		var b pickleBuf
		b.WriteByte(0x80)
		b.WriteByte(2)
		b.WriteByte(0x7d)
		b.WriteByte(0x28)
		b.byteStr("x")
		b.global("torch._utils", "_rebuild_tensor_v2")
		b.WriteByte(0x28)
		craftStoragePid(&b, "FloatStorage", "0", 1)
		b.int1(0)         // offset
		b.WriteByte(0x28) // size (4,)
		b.int1(4)
		b.tuple1()
		b.WriteByte(0x28) // stride (1,)
		b.int1(1)
		b.tuple1()
		b.WriteByte(0x89)
		b.global("collections", "OrderedDict")
		b.WriteByte(0x29)
		b.WriteByte(0x52)
		b.WriteByte(0x74)
		b.WriteByte(0x52)
		b.WriteByte(0x75)
		b.WriteByte(0x2e)
		pkl := craftPT(t, b.Bytes(), map[string][]byte{
			"byteorder": []byte("little"), "data/0": f32le(1), "version": []byte("3\n")})
		if _, err := LoadPT(bytes.NewReader(pkl)); !isErrPT(err, ErrPTFormat) {
			t.Fatalf("want ErrPTFormat, got %v", err)
		}
	})
	t.Run("unsupported save value", func(t *testing.T) {
		c, _ := New([]complex64{1}, 1)
		if err := SavePT(&bytes.Buffer{}, map[string]any{"x": c}); !isErrPT(err, ErrPTUnsupported) {
			t.Fatalf("want ErrPTUnsupported, got %v", err)
		}
	})
}

// isErrPT reports whether err wraps target.
func isErrPT(err, target error) bool {
	for e := err; e != nil; {
		if e == target {
			return true
		}
		type unwrapper interface{ Unwrap() error }
		u, ok := e.(unwrapper)
		if !ok {
			return false
		}
		e = u.Unwrap()
	}
	return false
}

// f32le encodes one little-endian float32 value.
func f32le(v float32) []byte {
	b := make([]byte, 4)
	bin.LittleEndian.PutUint32(b, math.Float32bits(v))
	return b
}

func TestF16ToFloat32(t *testing.T) {
	tests := []struct {
		in   uint16
		bits uint32
	}{
		{0x0000, 0x00000000}, // +0
		{0x8000, 0x80000000}, // -0
		{0x3c00, 0x3f800000}, // 1
		{0xbc00, 0xbf800000}, // -1
		{0x0400, 0x38800000}, // smallest normal 6.1e-5
		{0x0001, 0x33800000}, // smallest subnormal 2^-24
		{0x03ff, 0x387fc000}, // largest subnormal
		{0x7bff, 0x477fe000}, // max finite
		{0x7c00, 0x7f800000}, // +Inf
		{0xfc00, 0xff800000}, // -Inf
		{0x7e00, 0x7fc00000}, // NaN: mantissa shifted like finite values
	}
	for _, tc := range tests {
		if got := math.Float32bits(f16ToFloat32(tc.in)); got != tc.bits {
			t.Fatalf("f16 %#x → %#x, want %#x", tc.in, got, tc.bits)
		}
	}
}
