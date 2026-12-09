package gotorch

import (
	"slices"
	"testing"
)

func TestFDArgsortKthValue(t *testing.T) {
	// KthValue picks a single element: FD over the selected coordinate.
	data := []float64{0.3, 1.1, -0.2, 0.8, 1.5, 0.6}
	t.Run("kthDim1", func(t *testing.T) {
		a := fdLeafT(data, 2, 3)
		runFDAll(t, "kthDim1", []*Tensor[float64]{a}, func(ls []*Tensor[float64]) (*Tensor[float64], error) {
			v, _, err := ls[0].KthValue(2, 1)
			return v, err
		})
	})
	t.Run("kthDim0", func(t *testing.T) {
		a := fdLeafT(data, 3, 2)
		runFDAll(t, "kthDim0", []*Tensor[float64]{a}, func(ls []*Tensor[float64]) (*Tensor[float64], error) {
			v, _, err := ls[0].KthValue(3, 0)
			return v, err
		})
	})
	t.Run("msort", func(t *testing.T) {
		a := fdLeafT(data, 2, 3)
		runFDAll(t, "msort", []*Tensor[float64]{a}, func(ls []*Tensor[float64]) (*Tensor[float64], error) {
			return ls[0].Msort()
		})
	})
}

func TestTopKForward(t *testing.T) {
	x, _ := New([]float64{1, 4, 2, 3, 8, 5, 7, 6}, 2, 4)
	vals, idx, err := x.TopK(2, 1)
	if err != nil {
		t.Fatal(err)
	}
	if !slices.Equal(vals.Shape(), []int{2, 2}) || !approxF(vals.Data(), []float64{4, 3, 8, 7}, 0) {
		t.Fatalf("topk values %v shape %v", vals.Data(), vals.Shape())
	}
	if !slices.Equal(idx.Data(), []int64{1, 3, 0, 2}) {
		t.Fatalf("topk indices %v", idx.Data())
	}
	// dim=0
	y, _ := New([]float64{1, 6, 3, 5, 2, 4}, 3, 2)
	v0, i0, err := y.TopK(2, 0)
	if err != nil {
		t.Fatal(err)
	}
	if !approxF(v0.Data(), []float64{3, 6, 2, 5}, 0) {
		t.Fatalf("topk dim0 values %v", v0.Data())
	}
	if !slices.Equal(i0.Data(), []int64{1, 0, 2, 1}) {
		t.Fatalf("topk dim0 indices %v", i0.Data())
	}
}

func TestSortForward(t *testing.T) {
	x, _ := New([]float64{3, 1, 2, 6, 4, 5}, 2, 3)
	vals, idx, err := x.Sort(1, false)
	if err != nil {
		t.Fatal(err)
	}
	if !approxF(vals.Data(), []float64{1, 2, 3, 4, 5, 6}, 0) {
		t.Fatalf("sort values %v", vals.Data())
	}
	if !slices.Equal(idx.Data(), []int64{1, 2, 0, 1, 2, 0}) {
		t.Fatalf("sort indices %v", idx.Data())
	}
	desc, _, _ := x.Sort(1, true)
	if !approxF(desc.Data(), []float64{3, 2, 1, 6, 5, 4}, 0) {
		t.Fatalf("sort desc values %v", desc.Data())
	}
}

func TestFDSortTopK(t *testing.T) {
	data := []float64{0.3, 1.1, -0.2, 0.8, 1.5, 0.6, -0.9, 0.4}
	t.Run("topkDim1", func(t *testing.T) {
		a := fdLeafT(data, 2, 4)
		runFDAll(t, "topk", []*Tensor[float64]{a}, func(ls []*Tensor[float64]) (*Tensor[float64], error) {
			v, _, err := ls[0].TopK(2, 1)
			return v, err
		})
	})
	t.Run("topkDim0", func(t *testing.T) {
		a := fdLeafT(data, 4, 2)
		runFDAll(t, "topkDim0", []*Tensor[float64]{a}, func(ls []*Tensor[float64]) (*Tensor[float64], error) {
			v, _, err := ls[0].TopK(2, 0)
			return v, err
		})
	})
	t.Run("sortAsc", func(t *testing.T) {
		a := fdLeafT(data, 2, 4)
		runFDAll(t, "sortAsc", []*Tensor[float64]{a}, func(ls []*Tensor[float64]) (*Tensor[float64], error) {
			v, _, err := ls[0].Sort(1, false)
			return v, err
		})
	})
	t.Run("sortDesc", func(t *testing.T) {
		a := fdLeafT(data, 2, 4)
		runFDAll(t, "sortDesc", []*Tensor[float64]{a}, func(ls []*Tensor[float64]) (*Tensor[float64], error) {
			v, _, err := ls[0].Sort(-1, true)
			return v, err
		})
	})
}

func TestSortTopKErrors(t *testing.T) {
	x, _ := New([]float64{1, 2, 3, 4}, 2, 2)
	if _, _, err := x.TopK(3, 1); err == nil {
		t.Fatal("topk k>dim must error")
	}
	if _, _, err := x.TopK(-1, 1); err == nil {
		t.Fatal("topk negative k must error")
	}
	if _, _, err := x.TopK(1, 2); err == nil {
		t.Fatal("topk bad dim must error")
	}
	if _, _, err := x.Sort(2, false); err == nil {
		t.Fatal("sort bad dim must error")
	}
}
