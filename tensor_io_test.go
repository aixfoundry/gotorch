package gotorch

import (
	"bytes"
	bin "encoding/binary"
	"errors"
	"math"
	"slices"
	"testing"
)

// sameBits compares element-wise by bit pattern (roundtrip must be exact).
func sameBits[T DType](a, b []T) bool {
	if len(a) != len(b) {
		return false
	}
	for i := range a {
		switch x := any(a[i]).(type) {
		case float32:
			if math.Float32bits(x) != math.Float32bits(any(b[i]).(float32)) {
				return false
			}
		case float64:
			if math.Float64bits(x) != math.Float64bits(any(b[i]).(float64)) {
				return false
			}
		default:
			if any(a[i]) != any(b[i]) {
				return false
			}
		}
	}
	return true
}

// checkTensorRoundTrip writes and reads one tensor, requiring exact shapes,
// bits and byte counts.
func checkTensorRoundTrip[T DType](t *testing.T, data []T, sizes []int) {
	t.Helper()
	src, err := New(data, sizes...)
	if err != nil {
		t.Fatalf("New: %v", err)
	}
	var buf bytes.Buffer
	n, err := WriteTensor(&buf, src)
	if err != nil {
		t.Fatalf("WriteTensor: %v", err)
	}
	size := int64(buf.Len())
	if n != size {
		t.Fatalf("wrote %d bytes, buffer has %d", n, size)
	}
	got, m, err := ReadTensor[T](&buf)
	if err != nil {
		t.Fatalf("ReadTensor: %v", err)
	}
	if m != size {
		t.Fatalf("read %d bytes, want %d", m, size)
	}
	if !slices.Equal(got.Shape(), sizes) {
		t.Fatalf("shape %v want %v", got.Shape(), sizes)
	}
	if !sameBits(got.Data(), src.Data()) {
		t.Fatalf("data %v want %v", got.Data(), src.Data())
	}
}

func TestTensorRoundTrip(t *testing.T) {
	t.Run("float32", func(t *testing.T) {
		cases := []struct {
			name  string
			data  []float32
			sizes []int
		}{
			{"1d", []float32{1, -2.5, 3.25}, []int{3}},
			{"bits", []float32{math.Float32frombits(0x80000000), math.SmallestNonzeroFloat32, 0.1}, []int{3}},
			{"2d", []float32{1, 2, 3, 4, 5, 6}, []int{2, 3}},
			{"0dim", []float32{3.5}, nil},
			{"empty", []float32{}, []int{0, 3}},
		}
		for _, tc := range cases {
			t.Run(tc.name, func(t *testing.T) { checkTensorRoundTrip(t, tc.data, tc.sizes) })
		}
	})
	t.Run("float64", func(t *testing.T) {
		checkTensorRoundTrip(t, []float64{0.1, -1e-300, math.NaN()}, []int{3})
	})
	t.Run("int64", func(t *testing.T) {
		checkTensorRoundTrip(t, []int64{math.MinInt64, -1, 0, math.MaxInt64}, []int{4})
	})
	t.Run("bool", func(t *testing.T) {
		checkTensorRoundTrip(t, []bool{true, false, true}, []int{3})
	})
}

// TestWriteTensorNonContiguous checks that a transposed view is stored in
// row-major logical order and reads back contiguous.
func TestWriteTensorNonContiguous(t *testing.T) {
	src, err := New([]float32{1, 2, 3, 4, 5, 6}, 2, 3)
	if err != nil {
		t.Fatal(err)
	}
	tr, err := src.Transpose(0, 1)
	if err != nil {
		t.Fatal(err)
	}
	if tr.IsContiguous() {
		t.Fatal("precondition: transposed view must be non-contiguous")
	}
	var buf bytes.Buffer
	if _, err := WriteTensor(&buf, tr); err != nil {
		t.Fatalf("WriteTensor: %v", err)
	}
	got, _, err := ReadTensor[float32](&buf)
	if err != nil {
		t.Fatalf("ReadTensor: %v", err)
	}
	if !got.IsContiguous() {
		t.Error("read tensor must be contiguous")
	}
	if !slices.Equal(got.Shape(), []int{3, 2}) {
		t.Fatalf("shape %v want [3 2]", got.Shape())
	}
	want := []float32{1, 4, 2, 5, 3, 6}
	if !slices.Equal(got.Data(), want) {
		t.Fatalf("data %v want %v", got.Data(), want)
	}
}

// TestSaveTensorsMixed covers one container with mixed dtypes, UTF-8 names,
// deterministic byte output and name fidelity.
func TestSaveTensorsMixed(t *testing.T) {
	f32, _ := New([]float32{1, 2, 3, 4}, 2, 2)
	f64, _ := New([]float64{0.5, -1.5}, 2)
	i64, _ := New([]int64{7, -8, 9}, 3)
	bl, _ := New([]bool{true, false, true}, 3)
	entries := map[string]any{
		"model/weight": f32,
		"model/bias":   f64,
		"step":         i64,
		"mask":         bl,
		"层.权重":         f32,
	}
	var first, second bytes.Buffer
	if err := SaveTensors(&first, entries); err != nil {
		t.Fatalf("SaveTensors: %v", err)
	}
	if err := SaveTensors(&second, entries); err != nil {
		t.Fatalf("SaveTensors: %v", err)
	}
	if !bytes.Equal(first.Bytes(), second.Bytes()) {
		t.Fatal("equal maps must serialize to equal bytes (sorted names)")
	}

	got, err := LoadTensors(bytes.NewReader(first.Bytes()))
	if err != nil {
		t.Fatalf("LoadTensors: %v", err)
	}
	if len(got) != len(entries) {
		t.Fatalf("got %d entries, want %d", len(got), len(entries))
	}
	if g := got["model/weight"].(*Tensor[float32]); !sameBits(g.Data(), f32.Data()) {
		t.Errorf("model/weight %v want %v", g.Data(), f32.Data())
	}
	if g := got["model/bias"].(*Tensor[float64]); !sameBits(g.Data(), f64.Data()) {
		t.Errorf("model/bias %v want %v", g.Data(), f64.Data())
	}
	if g := got["step"].(*Tensor[int64]); !sameBits(g.Data(), i64.Data()) {
		t.Errorf("step %v want %v", g.Data(), i64.Data())
	}
	if g := got["mask"].(*Tensor[bool]); !slices.Equal(g.Data(), bl.Data()) {
		t.Errorf("mask %v want %v", g.Data(), bl.Data())
	}
	if _, ok := got["层.权重"]; !ok {
		t.Error("UTF-8 entry name was not preserved")
	}

	typed, err := LoadTensorsAs[float32](bytes.NewReader(first.Bytes()))
	if !errors.Is(err, ErrDTypeMismatch) {
		t.Fatalf("LoadTensorsAs over mixed dtypes = %v, want ErrDTypeMismatch", err)
	}
	if typed != nil {
		t.Error("typed load must return nil on dtype mismatch")
	}
}

// oneTensorFile returns a valid single-entry container.
func oneTensorFile(t *testing.T) []byte {
	t.Helper()
	x, err := New([]float32{1, 2, 3}, 3)
	if err != nil {
		t.Fatal(err)
	}
	var buf bytes.Buffer
	if _, err := WriteTensor(&buf, x); err != nil {
		t.Fatal(err)
	}
	return buf.Bytes()
}

// TestReadTensorErrors feeds corrupt containers to ReadTensor; every case must
// return an error (no panic).
func TestReadTensorErrors(t *testing.T) {
	valid := oneTensorFile(t)
	corrupt := func(f func([]byte)) []byte {
		b := append([]byte(nil), valid...)
		f(b)
		return b
	}
	twoEntries := func() []byte {
		var buf bytes.Buffer
		if err := SaveTensors(&buf, map[string]any{
			"a": mustNew(t, []float32{1}),
			"b": mustNew(t, []float32{2}),
		}); err != nil {
			t.Fatal(err)
		}
		return buf.Bytes()
	}()

	cases := []struct {
		name string
		buf  []byte
		want error
	}{
		{"bad magic", corrupt(func(b []byte) { b[0] = 'X' }), ErrFormat},
		{"unsupported version", corrupt(func(b []byte) { bin.LittleEndian.PutUint16(b[4:], 2) }), ErrFormat},
		{"count claims two", corrupt(func(b []byte) { bin.LittleEndian.PutUint32(b[6:], 2) }), ErrFormat},
		{"two entries", twoEntries, ErrFormat},
		{"truncated header", valid[:6], ErrFormat},
		{"truncated data", valid[:len(valid)-1], ErrFormat},
		{"unknown dtype code", corrupt(func(b []byte) { b[12] = 9 }), ErrFormat},
		{"empty container", []byte(magic + "\x01\x00\x00\x00\x00\x00"), ErrFormat},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			got, n, err := ReadTensor[float32](bytes.NewReader(tc.buf))
			if err == nil {
				t.Fatalf("ReadTensor succeeded with %v", got)
			}
			if !errors.Is(err, tc.want) {
				t.Fatalf("error %v, want %v", err, tc.want)
			}
			if n < 0 {
				t.Fatalf("byte count %d", n)
			}
		})
	}

	t.Run("dtype mismatch", func(t *testing.T) {
		var buf bytes.Buffer
		if _, err := WriteTensor(&buf, mustNew(t, []float64{1, 2}, 2)); err != nil {
			t.Fatal(err)
		}
		_, _, err := ReadTensor[float32](&buf)
		if !errors.Is(err, ErrDTypeMismatch) {
			t.Fatalf("error %v, want ErrDTypeMismatch", err)
		}
	})

	t.Run("bool byte not 0 or 1", func(t *testing.T) {
		var buf bytes.Buffer
		if _, err := WriteTensor(&buf, mustNew(t, []bool{true})); err != nil {
			t.Fatal(err)
		}
		b := buf.Bytes()
		b[len(b)-1] = 2
		if _, _, err := ReadTensor[bool](bytes.NewReader(b)); !errors.Is(err, ErrFormat) {
			t.Fatalf("error %v, want ErrFormat", err)
		}
	})

	t.Run("duplicate names", func(t *testing.T) {
		// Header count=2 followed by the same entry twice.
		b := append([]byte(nil), valid...)
		bin.LittleEndian.PutUint32(b[6:], 2)
		b = append(b, valid[10:]...)
		if _, err := LoadTensors(bytes.NewReader(b)); !errors.Is(err, ErrFormat) {
			t.Fatalf("error %v, want ErrFormat", err)
		}
	})
}

// TestWriteTensorRejects checks unsupported entry values.
func TestWriteTensorRejects(t *testing.T) {
	t.Run("named dtype", func(t *testing.T) {
		type myFloat float32
		x, err := New([]myFloat{1}, 1)
		if err != nil {
			t.Fatal(err)
		}
		if _, err := WriteTensor(&bytes.Buffer{}, x); err == nil {
			t.Fatal("named dtype must not serialize")
		}
	})
	t.Run("unsupported container value", func(t *testing.T) {
		if err := SaveTensors(&bytes.Buffer{}, map[string]any{"x": 1}); err == nil {
			t.Fatal("int entry must not serialize")
		}
	})
	t.Run("nil tensor", func(t *testing.T) {
		var x *Tensor[float32]
		if err := SaveTensors(&bytes.Buffer{}, map[string]any{"x": x}); err == nil {
			t.Fatal("nil tensor must not serialize")
		}
	})
}

// mustNew is New without error handling, for literal test fixtures.
func mustNew[T DType](t *testing.T, data []T, sizes ...int) *Tensor[T] {
	t.Helper()
	x, err := New(data, sizes...)
	if err != nil {
		t.Fatalf("New: %v", err)
	}
	return x
}
