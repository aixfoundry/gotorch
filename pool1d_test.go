package gotorch

import (
	"testing"
)

// MaxPool1d / MaxPool1dWithIndices: torch 2.12.1 pinned values
// (F.max_pool1d_with_indices) via the shared 2D path squeeze, index
// convention (per-plane flat, first-seen ties), and FD backward.
// 来源：/home/pana/.local/share/gotorch-pylibs/gotorch-py3。

func TestMaxPool1dWithIndices(t *testing.T) {
	t.Run("pinnedK3S2", func(t *testing.T) {
		// torch: F.max_pool1d_with_indices([[[1.5,-0.7,2.2,0.8,3.3,-2.4,1.1,0.5]]], 3, 2)
		// out [2.2,3.3,3.3], idx [2,4,4]
		x, _ := New([]float64{1.5, -0.7, 2.2, 0.8, 3.3, -2.4, 1.1, 0.5}, 1, 1, 8)
		o, i, err := MaxPool1dWithIndices(x, []int{3}, []int{2}, 0, 0)
		if err != nil {
			t.Fatal(err)
		}
		if !approxF64(o.Data(), []float64{2.2, 3.3, 3.3}, 1e-12) || o.Shape()[2] != 3 {
			t.Fatalf("out %v", o.Data())
		}
		if got := i.Data(); !eqInt64(got, []int64{2, 4, 4}) {
			t.Fatalf("idx %v want [2 4 4]", got)
		}
	})
	t.Run("pinnedPad1", func(t *testing.T) {
		// torch: F.max_pool1d_with_indices(x, 2, 2, padding=1) with x=[1.5,-0.7,2.2,0.8,3.3,-2.4,1.1,0.5]
		// out [1.5,2.2,3.3,1.1,0.5], idx [0,2,4,6,7]
		x, _ := New([]float64{1.5, -0.7, 2.2, 0.8, 3.3, -2.4, 1.1, 0.5}, 1, 1, 8)
		o, i, err := MaxPool1dWithIndices(x, []int{2}, []int{2}, 1, 1)
		if err != nil {
			t.Fatal(err)
		}
		if !approxF64(o.Data(), []float64{1.5, 2.2, 3.3, 1.1, 0.5}, 1e-12) {
			t.Fatalf("out %v", o.Data())
		}
		if got := i.Data(); !eqInt64(got, []int64{0, 2, 4, 6, 7}) {
			t.Fatalf("idx %v want [0 2 4 6 7]", got)
		}
	})
	t.Run("batchPerPlane", func(t *testing.T) {
		// torch: N=2 arange(12) kernel 3 stride 2 → idx [2,4] per plane
		// (indices are flat within each [n,c] plane)
		x, _ := New([]float64{0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11}, 2, 1, 6)
		o, i, err := MaxPool1dWithIndices(x, []int{3}, []int{2}, 0, 0)
		if err != nil {
			t.Fatal(err)
		}
		if !approxF64(o.Data(), []float64{2, 4, 8, 10}, 1e-12) {
			t.Fatalf("out %v want [2 4 8 10]", o.Data())
		}
		if got := i.Data(); !eqInt64(got, []int64{2, 4, 2, 4}) {
			t.Fatalf("idx %v want [2 4 2 4]", got)
		}
	})
	t.Run("strideDefaultsKernel", func(t *testing.T) {
		// torch: F.max_pool1d(arange(6).view(1,1,6), 2) → [1,3,5]
		x, _ := New([]float64{0, 1, 2, 3, 4, 5}, 1, 1, 6)
		o, err := MaxPool1d(x, []int{2}, nil, 0, 0)
		if err != nil {
			t.Fatal(err)
		}
		if !approxF64(o.Data(), []float64{1, 3, 5}, 1e-12) {
			t.Fatalf("out %v", o.Data())
		}
	})
	t.Run("rankError", func(t *testing.T) {
		x, _ := New([]float64{0, 1, 2, 3}, 1, 1, 2, 2)
		if _, _, err := MaxPool1dWithIndices(x, []int{2}, nil, 0, 0); err == nil {
			t.Fatal("rank-4 input to MaxPool1dWithIndices must error")
		}
	})
	t.Run("fd", func(t *testing.T) {
		runFD(t, "maxPool1dFD", []*Tensor[float64]{fdLeaf64([]float64{0.3, -1.1, 2.2, 0.8, 1.5, 0.6}, 1, 1, 6)},
			func(ls []*Tensor[float64]) (*Tensor[float64], error) {
				return MaxPool1d(ls[0], []int{2}, []int{1}, 0, 0)
			})
	})
	t.Run("dualForm", func(t *testing.T) {
		da, _ := New([]float64{1.5, -0.7, 2.2, 0.8, 3.3, -2.4}, 1, 1, 6)
		dualCheck(t, "MaxPool1d", func() (*Tensor[float64], error) { return MaxPool1d(da, []int{3}, []int{1}, 0, 0) })
		m, errM := da.MaxPool1d([]int{3}, []int{1}, 0, 0)
		f, errF := MaxPool1d(da, []int{3}, []int{1}, 0, 0)
		assertSameF64(t, "MaxPool1d bitwise", m, f, errM, errF)
	})
	t.Run("unpoolRoundtrip", func(t *testing.T) {
		// pairs with the preexisting MaxUnpool1d
		x, _ := New([]float64{1.5, -0.7, 2.2, 0.8, 3.3}, 1, 1, 5)
		o, i, err := MaxPool1dWithIndices(x, []int{2}, []int{2}, 0, 0)
		if err != nil {
			t.Fatal(err)
		}
		u, err := MaxUnpool1d(o, i, []int{5})
		if err != nil {
			t.Fatal(err)
		}
		// torch 钉值: out [1.5,2.2], idx [0,2] → unpool 1.5→0, 2.2→2
		want := []float64{1.5, 0, 2.2, 0, 0}
		if !approxF64(u.Data(), want, 1e-12) {
			t.Fatalf("unpool %v want %v", u.Data(), want)
		}
	})
}

func eqInt64(a, b []int64) bool {
	if len(a) != len(b) {
		return false
	}
	for i := range a {
		if a[i] != b[i] {
			return false
		}
	}
	return true
}
