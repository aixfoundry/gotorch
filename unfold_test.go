package gotorch

import (
	"slices"
	"testing"
)

// TestUnfold forward shape/values and overlapping-window backward.
func TestUnfold(t *testing.T) {
	t.Run("forward", func(t *testing.T) {
		x := f64T(t, []float64{1, 2, 3, 4, 5}, 1, 5)
		out, err := x.Unfold(1, 3, 1)
		if err != nil {
			t.Fatal(err)
		}
		// shape [1,3,3]，窗口 [1,2,3] [2,3,4] [3,4,5]
		if !slices.Equal(out.Shape(), []int{1, 3, 3}) {
			t.Fatalf("unfold shape %v", out.Shape())
		}
		want := []float64{1, 2, 3, 2, 3, 4, 3, 4, 5}
		// strided view 逐逻辑元素拷贝读值（Data() 暴露整个共享存储）。
		c := out.Clone()
		if !approxF(c.Data(), want, 0) {
			t.Fatalf("unfold %v", c.Data())
		}
	})
	t.Run("step2", func(t *testing.T) {
		x := f64T(t, []float64{1, 2, 3, 4, 5}, 5)
		out, err := x.Unfold(0, 2, 2)
		if err != nil {
			t.Fatal(err)
		}
		if !slices.Equal(out.Shape(), []int{2, 2}) {
			t.Fatalf("unfold step2 shape %v", out.Shape())
		}
		c := out.Clone()
		if !slices.Equal(c.Shape(), []int{2, 2}) || !approxF(c.Data(), []float64{1, 2, 3, 4}, 0) {
			t.Fatalf("unfold step2 %v %v", c.Shape(), c.Data())
		}
	})
	t.Run("backwardOverlap", func(t *testing.T) {
		a := fdLeafT([]float64{1, 2, 3, 4, 5}, 5)
		out, _ := a.Unfold(0, 3, 1)
		s, _ := out.Sum()
		if err := s.Backward(nil); err != nil {
			t.Fatal(err)
		}
		// step<size 重叠：窗口 [1,2,3][2,3,4][3,4,5]，x[1..3] 各落 2-3 个窗口。
		if !approxF(a.Grad().Data(), []float64{1, 2, 3, 2, 1}, 0) {
			t.Fatalf("unfold grad %v", a.Grad().Data())
		}
	})
	t.Run("errors", func(t *testing.T) {
		x := f64T(t, []float64{1, 2, 3}, 3)
		if _, err := x.Unfold(0, 4, 1); err == nil {
			t.Fatal("window > dim must error")
		}
		if _, err := x.Unfold(0, 2, 0); err == nil {
			t.Fatal("step 0 must error")
		}
		if _, err := x.Unfold(5, 1, 1); err == nil {
			t.Fatal("bad dim must error")
		}
	})
}

// TestFDUnfold FD over overlapping windows (step < size).
func TestFDUnfold(t *testing.T) {
	a := fdLeafT([]float64{0.3, -1.1, 2.2, 0.8, 1.5}, 5)
	runFDAll(t, "unfoldOverlap", []*Tensor[float64]{a}, func(ls []*Tensor[float64]) (*Tensor[float64], error) {
		return ls[0].Unfold(0, 3, 1)
	})
}
