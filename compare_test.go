package gotorch

import (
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
