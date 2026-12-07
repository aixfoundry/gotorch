package gotorch

import (
	"slices"
	"testing"
)

// approx reports |a-b| <= tol for float tensors.
func approxF[T float32 | float64](a, b []T, tol float64) bool {
	if len(a) != len(b) {
		return false
	}
	for i := range a {
		d := float64(a[i]) - float64(b[i])
		if d < 0 {
			d = -d
		}
		if d > tol {
			return false
		}
	}
	return true
}

func TestNewShapeMismatch(t *testing.T) {
	tests := []struct {
		name  string
		data  []float32
		sizes []int
	}{
		{"too few", []float32{1, 2}, []int{3}},
		{"too many", []float32{1, 2, 3}, []int{2, 2}},
		{"empty mismatch", []float32{1}, []int{0}},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			if _, err := New(tt.data, tt.sizes...); err == nil {
				t.Fatal("expected error")
			}
		})
	}
}

func TestConstructors(t *testing.T) {
	t.Run("f32 zeros ones full", func(t *testing.T) {
		z, _ := Zeros[float32](2, 3)
		if got := z.Shape(); got[0] != 2 || got[1] != 3 {
			t.Fatalf("shape %v", got)
		}
		o, _ := Ones[float32](2)
		if v := o.Data()[0]; v != 1 {
			t.Fatalf("ones item %v", v)
		}
		f, _ := Full[float32](7, 2, 2)
		if v, _ := f.Index(1, 0); v != 7 {
			t.Fatalf("full elem %v", v)
		}
	})
	t.Run("f64 zeros ones full", func(t *testing.T) {
		z, _ := Zeros[float64](4)
		if v, _ := z.Item(); v != 0 {
			t.Fatalf("zeros item %v", v)
		}
		o, _ := Ones[float64]()
		if v, _ := o.Item(); v != 1 {
			t.Fatalf("0-dim ones %v", v)
		}
	})
	t.Run("i64", func(t *testing.T) {
		n, _ := New([]int64{1, 2, 3, 4}, 2, 2)
		if v, _ := n.Index(0, 0); v != 1 {
			t.Fatalf("index %v", v)
		}
		if got := n.Numel(); got != 4 {
			t.Fatalf("numel %d", got)
		}
	})
	t.Run("data shares backing array", func(t *testing.T) {
		raw := []float32{1, 2, 3}
		x, _ := New(raw, 3)
		d := x.Data()
		d[0] = 99
		if raw[0] != 99 {
			t.Fatal("Data must share backing array")
		}
	})
}

func TestZeroDimAndEmpty(t *testing.T) {
	tests := []struct {
		name  string
		sizes []int
		numel int
	}{
		{"0-dim", []int{}, 1},
		{"empty", []int{0}, 0},
		{"empty 2d", []int{2, 0}, 0},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			z, err := Zeros[float32](tt.sizes...)
			if err != nil {
				t.Fatal(err)
			}
			if z.Numel() != tt.numel {
				t.Fatalf("numel %d want %d", z.Numel(), tt.numel)
			}
			if !z.IsContiguous() {
				t.Fatal("numel==0 must be contiguous")
			}
		})
	}
	one, _ := Ones[float64]()
	if v, _ := one.Item(); v != 1 {
		t.Fatalf("0-dim item %v", v)
	}
	if _, err := one.Add(one); err != nil {
		t.Fatal(err)
	}
	big, _ := Ones[float64](2)
	if _, err := big.Item(); err == nil {
		t.Fatal("Item on numel>1 must error")
	}
}

func TestIndexAndDim(t *testing.T) {
	x, _ := New([]float32{0, 1, 2, 3, 4, 5}, 2, 3)
	tests := []struct {
		idx  []int
		want float32
	}{
		{[]int{0, 0}, 0}, {[]int{1, 2}, 5}, {[]int{0, 2}, 2},
	}
	for _, tt := range tests {
		got, err := x.Index(tt.idx...)
		if err != nil || got != tt.want {
			t.Fatalf("Index(%v)=%v err=%v want %v", tt.idx, got, err, tt.want)
		}
	}
	if d, _ := x.Dim(-1); d != 3 {
		t.Fatalf("Dim(-1)=%d", d)
	}
	if _, err := x.Dim(2); err == nil {
		t.Fatal("Dim(2) must error")
	}
}

func TestDataOverlappingView(t *testing.T) {
	// Data() on a numel > storage strided view (Unfold/Expand) must not panic.
	x, _ := New([]float64{1, 2, 3, 4, 5}, 5)
	uf, err := x.Unfold(0, 2, 1)
	if err != nil {
		t.Fatal(err)
	}
	_ = uf.Data() // clamped slice, no panic
	want := []float64{1, 2, 2, 3, 3, 4, 4, 5}
	if got := uf.Contiguous().Data(); !slices.Equal(got, want) {
		t.Fatalf("contiguous unfold data = %v want %v", got, want)
	}
	e, _ := Ones[float64](1, 3)
	exp, err := e.Expand(2, 3)
	if err != nil {
		t.Fatal(err)
	}
	_ = exp.Data() // numel 6 > storage 3
}
