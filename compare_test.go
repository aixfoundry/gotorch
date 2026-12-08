package gotorch

import (
	"math"
	"slices"
	"testing"
)

func TestComparisons(t *testing.T) {
	a, _ := New([]float64{1, 2, 3, 4, 5, 6}, 2, 3)
	b, _ := New([]float64{2, 2, 2}, 3)
	tests := []struct {
		name string
		got  func() (*Tensor[bool], error)
		want []bool
	}{
		{"eq", func() (*Tensor[bool], error) { return a.Eq(b) }, []bool{false, true, false, false, false, false}},
		{"ne", func() (*Tensor[bool], error) { return a.Ne(b) }, []bool{true, false, true, true, true, true}},
		{"lt", func() (*Tensor[bool], error) { return a.Lt(b) }, []bool{true, false, false, false, false, false}},
		{"le", func() (*Tensor[bool], error) { return a.Le(b) }, []bool{true, true, false, false, false, false}},
		{"gt", func() (*Tensor[bool], error) { return a.Gt(b) }, []bool{false, false, true, true, true, true}},
		{"ge", func() (*Tensor[bool], error) { return a.Ge(b) }, []bool{false, true, true, true, true, true}},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			got, err := tt.got()
			if err != nil {
				t.Fatal(err)
			}
			if !slices.Equal(got.Data(), tt.want) || !slices.Equal(got.Shape(), []int{2, 3}) {
				t.Fatalf("%s got %v shape %v", tt.name, got.Data(), got.Shape())
			}
		})
	}
	t.Run("no graph even for grad input", func(t *testing.T) {
		x := leafF64(t, []float64{1, 2, 3}, 3)
		out, err := x.Gt(x)
		if err != nil {
			t.Fatal(err)
		}
		if out.impl.gradFn != nil || out.impl.requiresGrad {
			t.Fatal("comparison must not build a graph")
		}
	})
	t.Run("int64", func(t *testing.T) {
		x, _ := New([]int64{1, 5}, 2)
		y, _ := New([]int64{3, 3}, 2)
		lt, _ := x.Lt(y)
		if !slices.Equal(lt.Data(), []bool{true, false}) {
			t.Fatalf("int lt %v", lt.Data())
		}
	})
	t.Run("broadcast error", func(t *testing.T) {
		x, _ := New([]float64{1, 2, 3}, 3)
		y, _ := New([]float64{1, 2}, 2)
		if _, err := x.Eq(y); err == nil {
			t.Fatal("incompatible shapes must error")
		}
	})
}

// TestBatch10SpecialValues the NaN/Inf comparison family.
func TestBatch10SpecialValues(t *testing.T) {
	x := f64T(t, []float64{1, math.NaN(), math.Inf(1), math.Inf(-1), 0, -2}, 6)
	t.Run("isnan isinf isfinite", func(t *testing.T) {
		n, _ := x.IsNaN()
		if !slices.Equal(n.Data(), []bool{false, true, false, false, false, false}) {
			t.Fatalf("isnan %v", n.Data())
		}
		i, _ := x.IsInf()
		if !slices.Equal(i.Data(), []bool{false, false, true, true, false, false}) {
			t.Fatalf("isinf %v", i.Data())
		}
		f, _ := x.IsFinite()
		if !slices.Equal(f.Data(), []bool{true, false, false, false, true, true}) {
			t.Fatalf("isfinite %v", f.Data())
		}
	})
	t.Run("isclose", func(t *testing.T) {
		y := f64T(t, []float64{1.00004, 2, math.NaN(), math.Inf(1), 1, 0}, 6)
		c, err := x.IsClose(y, 0, 1e-4, false)
		if err != nil {
			t.Fatal(err)
		}
		// a=(1,NaN,+Inf,-Inf,0,-2) b=(1.00004,2,NaN,+Inf,1,0)
		want := []bool{true, false, false, false, false, false}
		if !slices.Equal(c.Data(), want) {
			t.Fatalf("isclose %v want %v", c.Data(), want)
		}
	})
	t.Run("isclose rtol", func(t *testing.T) {
		a := f64T(t, []float64{100, 1}, 2)
		b := f64T(t, []float64{100.001, 2}, 2)
		c, err := a.IsClose(b, 1e-4, 0, false)
		if err != nil {
			t.Fatal(err)
		}
		// |100-100.001|=0.001 <= 1e-4*100.001=0.0100001 → true; |1-2|=1 > 2e-4 → false
		if !slices.Equal(c.Data(), []bool{true, false}) {
			t.Fatalf("isclose rtol %v", c.Data())
		}
	})
	t.Run("isclose equalNaN", func(t *testing.T) {
		a := f64T(t, []float64{math.NaN(), math.NaN(), 1}, 3)
		b := f64T(t, []float64{math.NaN(), 5, 1}, 3)
		c, err := a.IsClose(b, 0, 0, true)
		if err != nil {
			t.Fatal(err)
		}
		// NaN==NaN close (equalNaN)，NaN vs 5 不 close。
		if !slices.Equal(c.Data(), []bool{true, false, true}) {
			t.Fatalf("isclose equalNaN %v", c.Data())
		}
	})
	t.Run("isclose broadcast", func(t *testing.T) {
		a := f64T(t, []float64{1, 2, 3, 4}, 2, 2)
		b := f64T(t, []float64{1, 2.1}, 2)
		c, err := a.IsClose(b, 0, 0.2, false)
		if err != nil {
			t.Fatal(err)
		}
		// a=[[1,2],[3,4]] b=[1,2.1]：第 1 行 |2−2.1|=0.1≤0.2，第 2 行 |4−2.1|=1.9。
		if !slices.Equal(c.Shape(), []int{2, 2}) || !slices.Equal(c.Data(), []bool{true, true, false, false}) {
			t.Fatalf("isclose bcast %v shape %v", c.Data(), c.Shape())
		}
	})
	t.Run("isclose inf opposite sign", func(t *testing.T) {
		a := f64T(t, []float64{math.Inf(1), math.Inf(-1), math.Inf(1)}, 3)
		b := f64T(t, []float64{math.Inf(-1), math.Inf(-1), 1}, 3)
		c, _ := a.IsClose(b, 1, 1, false)
		if !slices.Equal(c.Data(), []bool{false, true, false}) {
			t.Fatalf("isclose inf %v", c.Data())
		}
	})
	t.Run("no graph", func(t *testing.T) {
		l := fdLeafT([]float64{1, math.NaN()}, 2)
		out, err := l.IsNaN()
		if err != nil {
			t.Fatal(err)
		}
		if out.impl.gradFn != nil || out.impl.requiresGrad {
			t.Fatal("isnan must not build a graph")
		}
	})
}
