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

// Pool1d / dropout / Selu / Softmin families: torch 2.12.1 pinned values
// (F.avg_pool1d, F.adaptive_avg_pool1d, F.adaptive_max_pool1d,
// F.feature_dropout, F.alpha_dropout, F.feature_alpha_dropout, F.selu,
// F.softmin) unless hand-computed inline. FD checks the differentiable
// backwards. 来源：/home/pana/.local/share/gotorch-pylibs/gotorch-py3。

func TestAvgPool1d(t *testing.T) {
	// torch: F.avg_pool1d([[[1.5,-0.7,2.2,0.8,3.3,-2.4,1.1,0.5]]], 3, 2)
	// = [1.0, 2.1, 2/3]（末窗仅 2 个有效位，noCIP 与 CIP 相同）
	x8, _ := New([]float64{1.5, -0.7, 2.2, 0.8, 3.3, -2.4, 1.1, 0.5}, 1, 1, 8)
	t.Run("pinnedK3S2", func(t *testing.T) {
		o, err := AvgPool1d(x8, []int{3}, []int{2}, 0, true, false)
		if err != nil {
			t.Fatal(err)
		}
		if !approxF64(o.Data(), []float64{1.0, 2.1, 2.0 / 3.0}, 1e-12) {
			t.Fatalf("out %v", o.Data())
		}
	})
	t.Run("pinnedPad1CIP", func(t *testing.T) {
		// torch: F.avg_pool1d(x, 3, 2, 1) = [0.266..., 0.766..., 0.566..., -0.266...]
		//（CIP 除以完整 k=3，pad 计 0）
		o, err := AvgPool1d(x8, []int{3}, []int{2}, 1, true, false)
		if err != nil {
			t.Fatal(err)
		}
		want := []float64{0.8 / 3.0, 2.3 / 3.0, 1.7 / 3.0, -0.8 / 3.0}
		if !approxF64(o.Data(), want, 1e-12) {
			t.Fatalf("out %v want %v", o.Data(), want)
		}
	})
	t.Run("pinnedPad1NoCIP", func(t *testing.T) {
		// torch: F.avg_pool1d(x, 3, 2, 1, count_include_pad=False)
		// = [0.4, 0.766..., 0.566..., -0.266...]（末窗 2 位，首窗 2 位）
		o, err := AvgPool1d(x8, []int{3}, []int{2}, 1, false, false)
		if err != nil {
			t.Fatal(err)
		}
		want := []float64{0.4, 2.3 / 3.0, 1.7 / 3.0, -0.8 / 3.0}
		if !approxF64(o.Data(), want, 1e-12) {
			t.Fatalf("out %v want %v", o.Data(), want)
		}
	})
	t.Run("ceilModeTailWindow", func(t *testing.T) {
		// torch: F.avg_pool1d(arange(1,8).view(1,1,7), 2, 2, ceil_mode=True)
		// = [1.5, 3.5, 5.5, 7.0] — 末窗裁剪后仅 1 位（CIP 除数也按裁剪窗长 1）。
		x7, _ := New([]float64{1, 2, 3, 4, 5, 6, 7}, 1, 1, 7)
		o, err := AvgPool1d(x7, []int{2}, []int{2}, 0, true, true)
		if err != nil {
			t.Fatal(err)
		}
		if !approxF64(o.Data(), []float64{1.5, 3.5, 5.5, 7.0}, 1e-12) {
			t.Fatalf("ceil out %v", o.Data())
		}
	})
	t.Run("ceilModePadCountDivisor", func(t *testing.T) {
		// torch: F.avg_pool1d(x7, 2, 2, 1, ceil_mode=True) CIP = [0.5, 2.5, 4.5, 6.5]
		//（每窗 /2，末窗仍在 L+pad 内）；noCIP = [1.0, 2.5, 4.5, 6.5]（首窗 1 位 /1）。
		x7, _ := New([]float64{1, 2, 3, 4, 5, 6, 7}, 1, 1, 7)
		o, err := AvgPool1d(x7, []int{2}, []int{2}, 1, true, true)
		if err != nil {
			t.Fatal(err)
		}
		if !approxF64(o.Data(), []float64{0.5, 2.5, 4.5, 6.5}, 1e-12) {
			t.Fatalf("ceil CIP out %v", o.Data())
		}
		o, err = AvgPool1d(x7, []int{2}, []int{2}, 1, false, true)
		if err != nil {
			t.Fatal(err)
		}
		if !approxF64(o.Data(), []float64{1.0, 2.5, 4.5, 6.5}, 1e-12) {
			t.Fatalf("ceil noCIP out %v", o.Data())
		}
	})
	t.Run("strideDefaultsKernel", func(t *testing.T) {
		// torch: F.avg_pool1d(arange(6).view(1,1,6), 2) = [0.5, 2.5, 4.5]
		x6, _ := New([]float64{0, 1, 2, 3, 4, 5}, 1, 1, 6)
		o, err := AvgPool1d(x6, []int{2}, nil, 0, true, false)
		if err != nil {
			t.Fatal(err)
		}
		if !approxF64(o.Data(), []float64{0.5, 2.5, 4.5}, 1e-12) {
			t.Fatalf("out %v", o.Data())
		}
	})
	t.Run("rankError", func(t *testing.T) {
		x2, _ := New([]float64{1, 2, 3, 4}, 2, 2)
		if _, err := AvgPool1d(x2, []int{1}, nil, 0, true, false); err == nil {
			t.Fatal("rank-2 input to AvgPool1d must error")
		}
	})
	t.Run("fd", func(t *testing.T) {
		runFD(t, "avgPool1dFD", []*Tensor[float64]{fdLeaf64([]float64{0.3, -1.1, 2.2, 0.8, 1.5, 0.6}, 1, 1, 6)},
			func(ls []*Tensor[float64]) (*Tensor[float64], error) {
				return AvgPool1d(ls[0], []int{2}, []int{1}, 1, false, false)
			})
	})
	t.Run("dualForm", func(t *testing.T) {
		dualCheck(t, "AvgPool1d", func() (*Tensor[float64], error) {
			return AvgPool1d(x8, []int{3}, []int{2}, 0, true, false)
		})
		m, errM := x8.AvgPool1d([]int{3}, []int{2}, 0, true, false)
		f, errF := AvgPool1d(x8, []int{3}, []int{2}, 0, true, false)
		assertSameF64(t, "AvgPool1d bitwise", m, f, errM, errF)
	})
}

func TestAdaptivePool1d(t *testing.T) {
	x12, _ := New([]float64{0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11}, 1, 1, 12)
	t.Run("avgPinned12to5", func(t *testing.T) {
		// torch: F.adaptive_avg_pool1d(arange(12).view(1,1,12), 5)
		// = [1, 3, 5.5, 8, 10]
		o, err := AdaptiveAvgPool1d(x12, 5)
		if err != nil {
			t.Fatal(err)
		}
		if !approxF64(o.Data(), []float64{1, 3, 5.5, 8, 10}, 1e-12) {
			t.Fatalf("out %v", o.Data())
		}
	})
	t.Run("avgPinnedIdentity", func(t *testing.T) {
		// torch: F.adaptive_avg_pool1d(x, 12) = identity（每窗 1 位）
		o, err := AdaptiveAvgPool1d(x12, 12)
		if err != nil {
			t.Fatal(err)
		}
		if !approxF64(o.Data(), x12.Data(), 1e-12) {
			t.Fatalf("out %v", o.Data())
		}
	})
	t.Run("avgPinned6to4", func(t *testing.T) {
		// torch: F.adaptive_avg_pool1d(arange(1,7).view(1,1,6), 4)
		// = [1.5, 2.5, 4.5, 5.5]
		x6, _ := New([]float64{1, 2, 3, 4, 5, 6}, 1, 1, 6)
		o, err := AdaptiveAvgPool1d(x6, 4)
		if err != nil {
			t.Fatal(err)
		}
		if !approxF64(o.Data(), []float64{1.5, 2.5, 4.5, 5.5}, 1e-12) {
			t.Fatalf("out %v", o.Data())
		}
	})
	t.Run("globalAvg", func(t *testing.T) {
		// torch: F.adaptive_avg_pool1d(arange(1,7).view(1,1,6), 1) = [3.5]
		x6, _ := New([]float64{1, 2, 3, 4, 5, 6}, 1, 1, 6)
		o, err := AdaptiveAvgPool1d(x6, 1)
		if err != nil {
			t.Fatal(err)
		}
		if !approxF64(o.Data(), []float64{3.5}, 1e-12) {
			t.Fatalf("out %v", o.Data())
		}
	})
	t.Run("maxPinned12to5", func(t *testing.T) {
		// torch: F.adaptive_max_pool1d(arange(12).view(1,1,12), 5)
		// = [2, 4, 7, 9, 11], idx [2, 4, 7, 9, 11]
		o, i, err := AdaptiveMaxPool1dWithIndices(x12, 5)
		if err != nil {
			t.Fatal(err)
		}
		if !approxF64(o.Data(), []float64{2, 4, 7, 9, 11}, 1e-12) {
			t.Fatalf("out %v", o.Data())
		}
		if got := i.Data(); !eqInt64(got, []int64{2, 4, 7, 9, 11}) {
			t.Fatalf("idx %v want [2 4 7 9 11]", got)
		}
	})
	t.Run("maxPinned12to3", func(t *testing.T) {
		// torch: F.adaptive_max_pool1d(arange(12).view(1,1,12), 3)
		// = [3, 7, 11], idx [3, 7, 11]
		o, i, err := AdaptiveMaxPool1dWithIndices(x12, 3)
		if err != nil {
			t.Fatal(err)
		}
		if !approxF64(o.Data(), []float64{3, 7, 11}, 1e-12) {
			t.Fatalf("out %v", o.Data())
		}
		if got := i.Data(); !eqInt64(got, []int64{3, 7, 11}) {
			t.Fatalf("idx %v want [3 7 11]", got)
		}
	})
	t.Run("avgFD", func(t *testing.T) {
		runFD(t, "adaptiveAvgPool1dFD", []*Tensor[float64]{fdLeaf64([]float64{0.3, -1.1, 2.2, 0.8, 1.5, 0.6}, 1, 1, 6)},
			func(ls []*Tensor[float64]) (*Tensor[float64], error) {
				return AdaptiveAvgPool1d(ls[0], 4)
			})
	})
	t.Run("maxFD", func(t *testing.T) {
		runFD(t, "adaptiveMaxPool1dFD", []*Tensor[float64]{fdLeaf64([]float64{0.3, -1.1, 2.2, 0.8, 1.5, 0.6}, 1, 1, 6)},
			func(ls []*Tensor[float64]) (*Tensor[float64], error) {
				return AdaptiveMaxPool1d(ls[0], 4)
			})
	})
	t.Run("outputError", func(t *testing.T) {
		if _, err := AdaptiveAvgPool1d(x12, 0); err == nil {
			t.Fatal("adaptive output 0 must error")
		}
	})
	t.Run("dualForm", func(t *testing.T) {
		dualCheck(t, "AdaptiveAvgPool1d", func() (*Tensor[float64], error) { return AdaptiveAvgPool1d(x12, 5) })
		m, errM := x12.AdaptiveMaxPool1d(3)
		f, errF := AdaptiveMaxPool1d(x12, 3)
		assertSameF64(t, "AdaptiveMaxPool1d bitwise", m, f, errM, errF)
	})
	t.Run("viewShapeMismatch", func(t *testing.T) {
		if _, err := x12.View(3, 4); err != nil {
			t.Fatal(err)
		}
		x2, _ := New([]float64{1, 2, 3, 4}, 2, 2)
		if _, err := AdaptiveAvgPool1d(x2, 1); err == nil {
			t.Fatal("rank-2 input to AdaptiveAvgPool1d must error")
		}
	})
}
