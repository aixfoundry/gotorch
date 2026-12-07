package gotorch

import (
	"slices"
	"testing"
)

func int64T(t *testing.T, data []int64, size ...int) *Tensor[int64] {
	t.Helper()
	x, err := New(data, size...)
	if err != nil {
		t.Fatal(err)
	}
	return x
}

func TestIndexSelectForwardBackward(t *testing.T) {
	x, _ := New([]float64{1, 2, 3, 4, 5, 6}, 2, 3)
	t.Run("dim0", func(t *testing.T) {
		idx := int64T(t, []int64{1, 0, 1}, 3)
		out, err := IndexSelect(x, 0, idx)
		if err != nil {
			t.Fatal(err)
		}
		if !slices.Equal(out.Shape(), []int{3, 3}) || !approxF(out.Data(), []float64{4, 5, 6, 1, 2, 3, 4, 5, 6}, 0) {
			t.Fatalf("index_select dim0 %v shape %v", out.Data(), out.Shape())
		}
	})
	t.Run("dim1negative", func(t *testing.T) {
		idx := int64T(t, []int64{2, 0}, 2)
		out, err := IndexSelect(x, -1, idx)
		if err != nil {
			t.Fatal(err)
		}
		if !slices.Equal(out.Shape(), []int{2, 2}) || !approxF(out.Data(), []float64{3, 1, 6, 4}, 0) {
			t.Fatalf("index_select dim-1 %v shape %v", out.Data(), out.Shape())
		}
	})
	t.Run("backwardAggregates", func(t *testing.T) {
		a := fdLeafT([]float64{1, 2, 3, 4}, 2, 2)
		idx := int64T(t, []int64{0, 0, 1}, 3)
		out, _ := IndexSelect(a, 0, idx)
		s, _ := out.Sum()
		if err := s.Backward(nil); err != nil {
			t.Fatal(err)
		}
		if !approxF(a.Grad().Data(), []float64{2, 2, 1, 1}, 0) {
			t.Fatalf("index_select grad %v", a.Grad().Data())
		}
	})
	t.Run("errors", func(t *testing.T) {
		if _, err := IndexSelect(x, 2, int64T(t, []int64{0}, 1)); err == nil {
			t.Fatal("bad dim must error")
		}
		if _, err := IndexSelect(x, -3, int64T(t, []int64{0}, 1)); err == nil {
			t.Fatal("negative out-of-range dim must error")
		}
		if _, err := IndexSelect(x, 0, int64T(t, []int64{0, 1}, 1, 2)); err == nil {
			t.Fatal("non 1-D indices must error")
		}
		if _, err := IndexSelect(x, 0, int64T(t, []int64{5}, 1)); err == nil {
			t.Fatal("out-of-range index must error")
		}
	})
}

func TestGatherForwardBackward(t *testing.T) {
	x, _ := New([]float64{1, 2, 3, 4, 5, 6}, 2, 3)
	t.Run("dim1", func(t *testing.T) {
		idx := int64T(t, []int64{0, 2, 1, 0}, 2, 2)
		out, err := Gather(x, 1, idx)
		if err != nil {
			t.Fatal(err)
		}
		if !slices.Equal(out.Shape(), []int{2, 2}) || !approxF(out.Data(), []float64{1, 3, 5, 4}, 0) {
			t.Fatalf("gather dim1 %v shape %v", out.Data(), out.Shape())
		}
	})
	t.Run("backwardAggregates", func(t *testing.T) {
		a := fdLeafT([]float64{1, 2, 3, 4, 5, 6}, 2, 3)
		idx := int64T(t, []int64{0, 0, 0, 0}, 2, 2)
		out, _ := Gather(a, 1, idx)
		s, _ := out.Sum()
		if err := s.Backward(nil); err != nil {
			t.Fatal(err)
		}
		if !approxF(a.Grad().Data(), []float64{2, 0, 0, 2, 0, 0}, 0) {
			t.Fatalf("gather grad %v", a.Grad().Data())
		}
	})
	t.Run("errors", func(t *testing.T) {
		if _, err := Gather(x, 0, int64T(t, []int64{0, 0, 0}, 3)); err == nil {
			t.Fatal("rank mismatch must error")
		}
		if _, err := Gather(x, 1, int64T(t, []int64{0, 5}, 1, 2)); err == nil {
			t.Fatal("out-of-range index must error")
		}
		big, _ := New(make([]int64, 16), 4, 4)
		if _, err := Gather(x, 0, big); err == nil {
			t.Fatal("index dim larger than x must error")
		}
	})
}

func TestFDIndexOps(t *testing.T) {
	data := []float64{0.3, -1.1, 2.2, 0.8, 1.5, 0.6}
	t.Run("indexSelectDim0", func(t *testing.T) {
		a := fdLeafT(data, 2, 3)
		idx := int64T(t, []int64{1, 0}, 2)
		runFDAll(t, "indexSelect", []*Tensor[float64]{a}, func(ls []*Tensor[float64]) (*Tensor[float64], error) {
			return IndexSelect(ls[0], 0, idx)
		})
	})
	t.Run("indexSelectDim1", func(t *testing.T) {
		a := fdLeafT(data, 2, 3)
		idx := int64T(t, []int64{2, 0}, 2)
		runFDAll(t, "indexSelect1", []*Tensor[float64]{a}, func(ls []*Tensor[float64]) (*Tensor[float64], error) {
			return IndexSelect(ls[0], 1, idx)
		})
	})
	t.Run("gatherDim0", func(t *testing.T) {
		a := fdLeafT(data, 2, 3)
		idx := int64T(t, []int64{1, 0, 1, 0, 1, 0}, 2, 3)
		runFDAll(t, "gather0", []*Tensor[float64]{a}, func(ls []*Tensor[float64]) (*Tensor[float64], error) {
			return Gather(ls[0], 0, idx)
		})
	})
	t.Run("gatherDim1WithRepeat", func(t *testing.T) {
		a := fdLeafT(data, 2, 3)
		idx := int64T(t, []int64{0, 0, 2, 2}, 2, 2)
		runFDAll(t, "gather1", []*Tensor[float64]{a}, func(ls []*Tensor[float64]) (*Tensor[float64], error) {
			return Gather(ls[0], 1, idx)
		})
	})
}
