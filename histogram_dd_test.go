package gotorch

import (
	"math"
	"slices"
	"testing"
)

// histogram_dd_test.go：histogramdd 族 + MedianDim / UniqueDim 统计变体
// （W70）。torch 钉值来自真 torch 2.12.1 CPU 探针（gotorch-py3 wrapper，
// 2026-12 W70 会话钉死）；torch CPU 未实现 histogramdd 反向，weight 梯度
// 用闭式公式的 FD 验证（plain → 每样本 1；density → 1/(sumW·w) −
// S_b/(sumW²·w)）。梯度/中间 pin 全部写死。

// histdd3 builds the canonical [[0,0],[1,1],[2,2],[3,3],[4,4]] fixture.
func histdd3(t *testing.T) *Tensor[float64] {
	t.Helper()
	x, err := New([]float64{0, 0, 1, 1, 2, 2, 3, 3, 4, 4}, 5, 2)
	if err != nil {
		t.Fatal(err)
	}
	return x
}

func edgesT(t *testing.T, v []float64) *Tensor[float64] {
	t.Helper()
	e, err := New(v, len(v))
	if err != nil {
		t.Fatal(err)
	}
	return e
}

func TestHistogramddIntBinsPinned(t *testing.T) {
	x := histdd3(t)
	t.Run("plain 3x3", func(t *testing.T) {
		// torch: bins=(3,3) auto range → [[2,0,0],[0,1,0],[0,0,2]]
		h, err := NoGradV(func() (*Tensor[float64], error) {
			return Histogramdd(x, []any{3, 3}, nil, nil, false)
		})
		if err != nil {
			t.Fatal(err)
		}
		checkF64(t, "hist", h.Data(), []float64{2, 0, 0, 0, 1, 0, 0, 0, 2}, 1e-12)
		if !slices.Equal(h.Shape(), []int{3, 3}) {
			t.Fatalf("shape %v want [3,3]", h.Shape())
		}
	})
	t.Run("weighted", func(t *testing.T) {
		w := statsT(t, []float64{1, 2, 3, 4, 5}, 5)
		// torch: [[3,0,0],[0,3,0],[0,0,9]]
		h, err := NoGradV(func() (*Tensor[float64], error) {
			return Histogramdd(x, []any{3, 3}, nil, w, false)
		})
		if err != nil {
			t.Fatal(err)
		}
		checkF64(t, "hist", h.Data(), []float64{3, 0, 0, 0, 3, 0, 0, 0, 9}, 1e-12)
	})
	t.Run("density", func(t *testing.T) {
		// torch 钉值：density = hist/(sumW·∏_d 该箱宽)。sumW=15，宽 4/3。
		// [[0.1125,0,0],[0,0.1125,0],[0,0,0.3375]]
		h, err := NoGradV(func() (*Tensor[float64], error) {
			return Histogramdd(x, []any{3, 3}, nil, nil, true)
		})
		if err != nil {
			t.Fatal(err)
		}
		checkF64(t, "hist", h.Data(), []float64{0.225, 0, 0, 0, 0.1125, 0, 0, 0, 0.225}, 1e-12)
	})
	t.Run("density weighted non-uniform widths", func(t *testing.T) {
		// torch 钉值：tensor 边 [0,1.5,4]×[0,2,4]，w=[1..5]，
		// hist [[3,0],[0,12]]，density [[3/(15·1.5·2),0],[0,12/(15·2.5·2)]]
		// = [[0.0667,0],[0,0.16]]（每箱按该箱宽乘积归一）。
		w := statsT(t, []float64{1, 2, 3, 4, 5}, 5)
		e0 := edgesT(t, []float64{0, 1.5, 4})
		e1 := edgesT(t, []float64{0, 2, 4})
		h, err := NoGradV(func() (*Tensor[float64], error) {
			return Histogramdd(x, []any{e0, e1}, nil, w, true)
		})
		if err != nil {
			t.Fatal(err)
		}
		checkF64(t, "hist", h.Data(), []float64{0.06666666666666667, 0, 0, 0.16}, 1e-12)
	})
	t.Run("range flat 2D", func(t *testing.T) {
		// torch: bins=(2,3) range (-1,5,-1,5) → [[1,1,0],[0,1,2]]
		h, err := NoGradV(func() (*Tensor[float64], error) {
			return Histogramdd(x, []any{2, 3}, [][]float64{{-1, 5}, {-1, 5}}, nil, false)
		})
		if err != nil {
			t.Fatal(err)
		}
		checkF64(t, "hist", h.Data(), []float64{1, 1, 0, 0, 1, 2}, 1e-12)
	})
	t.Run("edge membership right-closed tail", func(t *testing.T) {
		// torch: x=[0,2,4,-1,5] bins=4 range (0,4) → [1,0,1,1]
		x1 := statsT(t, []float64{0, 2, 4, -1, 5}, 5, 1)
		h, err := NoGradV(func() (*Tensor[float64], error) {
			return Histogramdd(x1, []any{4}, [][]float64{{0, 4}}, nil, false)
		})
		if err != nil {
			t.Fatal(err)
		}
		checkF64(t, "hist", h.Data(), []float64{1, 0, 1, 1}, 1e-12)
	})
	t.Run("errors", func(t *testing.T) {
		// bins 数不匹配 D。
		if _, err := NoGradV(func() (*Tensor[float64], error) {
			return Histogramdd(x, []any{2}, nil, nil, false)
		}); err == nil {
			t.Fatal("bins size 1 for D=2 should error")
		}
		// bins=0。
		if _, err := NoGradV(func() (*Tensor[float64], error) {
			return Histogramdd(x, []any{0, 2}, nil, nil, false)
		}); err == nil {
			t.Fatal("bins=0 should error")
		}
		// range 越界（max < min）。
		if _, err := NoGradV(func() (*Tensor[float64], error) {
			return Histogramdd(x, []any{2, 2}, [][]float64{{4, 0}, {0, 4}}, nil, false)
		}); err == nil {
			t.Fatal("max<min range should error")
		}
		// 边界乱序。
		bad := edgesT(t, []float64{2, 0, 4})
		if _, err := NoGradV(func() (*Tensor[float64], error) {
			return Histogramdd(x, []any{bad, bad}, nil, nil, false)
		}); err == nil {
			t.Fatal("decreasing edges should error")
		}
		// 非 [N,D] 输入。
		v := statsT(t, []float64{1, 2, 3}, 3)
		if _, err := NoGradV(func() (*Tensor[float64], error) {
			return Histogramdd(v, []any{2}, nil, nil, false)
		}); err == nil {
			t.Fatal("1-D input should error")
		}
	})
	t.Run("dual form", func(t *testing.T) {
		w := statsT(t, []float64{1, 2, 3, 4, 5}, 5)
		hm, errM := NoGradV(func() (*Tensor[float64], error) {
			return x.Histogramdd([]any{3, 3}, nil, w, false)
		})
		hf, errF := NoGradV(func() (*Tensor[float64], error) {
			return Histogramdd(x, []any{3, 3}, nil, w, false)
		})
		if errM != nil || errF != nil || !slices.Equal(hm.Impl.Data, hf.Impl.Data) {
			t.Fatal("Histogramdd dual form mismatch")
		}
	})
}

func TestHistogramddGradFD(t *testing.T) {
	x := histdd3(t)
	t.Run("weight plain FD", func(t *testing.T) {
		w := statsT(t, []float64{1, 2, 3, 4, 5}, 5)
		if err := w.SetRequiresGrad(true); err != nil {
			t.Fatal(err)
		}
		h, err := Histogramdd(x, []any{3, 3}, nil, w, false)
		if err != nil {
			t.Fatal(err)
		}
		s, _ := h.Sum()
		if err := s.Backward(nil); err != nil {
			t.Fatal(err)
		}
		// plain：每样本贡献 1（每个样本都落箱）→ grad 全 1（torch CPU 无
		// autograd，闭式公式 FD 钉值）。
		checkF64(t, "wgrad", w.Grad().Data(), []float64{1, 1, 1, 1, 1}, 1e-12)
	})
	t.Run("weight density FD", func(t *testing.T) {
		w := statsT(t, []float64{1, 2, 3, 4, 5}, 5)
		if err := w.SetRequiresGrad(true); err != nil {
			t.Fatal(err)
		}
		h, err := Histogramdd(x, []any{3, 3}, nil, w, true)
		if err != nil {
			t.Fatal(err)
		}
		s, _ := h.Sum()
		if err := s.Backward(nil); err != nil {
			t.Fatal(err)
		}
		// FD 钉值（torch f64 数值微分）：sum-density 梯度全 0
		//（Σ density = 1/width 为常数）。
		checkF64(t, "wgrad", w.Grad().Data(), []float64{0, 0, 0, 0, 0}, 1e-9)
	})
	t.Run("per-bin FD", func(t *testing.T) {
		// 单箱 loss FD 交叉验证（torch FD bin00 w1 → 0.03）：mask 求和取
		// bin (0,0)。
		w := statsT(t, []float64{1, 2, 3, 4, 5}, 5)
		if err := w.SetRequiresGrad(true); err != nil {
			t.Fatal(err)
		}
		mask, err := New([]float64{1, 0, 0, 0, 0, 0, 0, 0, 0}, 3, 3)
		if err != nil {
			t.Fatal(err)
		}
		h, err := Histogramdd(x, []any{3, 3}, nil, w, true)
		if err != nil {
			t.Fatal(err)
		}
		loss, err := h.Mul(mask)
		if err != nil {
			t.Fatal(err)
		}
		s, err := loss.Sum()
		if err != nil {
			t.Fatal(err)
		}
		if err := s.Backward(nil); err != nil {
			t.Fatal(err)
		}
		sumW, pw := 15.0, (4.0/3.0)*(4.0/3.0)
		want := 1/(sumW*pw) - 3/(sumW*sumW*pw) // i∈bin00
		out_ := -3 / (sumW * sumW * pw)        // i∉bin00
		checkF64(t, "wgrad", w.Grad().Data(), []float64{want, want, out_, out_, out_}, 1e-9)
		lossFn := func() (float64, error) {
			h2, err := Histogramdd(x, []any{3, 3}, nil, w, true)
			if err != nil {
				return 0, err
			}
			l2, err := h2.Mul(mask)
			if err != nil {
				return 0, err
			}
			s2, err := l2.Sum()
			if err != nil {
				return 0, err
			}
			return s2.Item()
		}
		checkGrad(t, "histogramdd density FD", lossFn, w)
	})
	t.Run("x non-differentiable", func(t *testing.T) {
		xg := histdd3(t)
		if err := xg.SetRequiresGrad(true); err != nil {
			t.Fatal(err)
		}
		h, err := Histogramdd(xg, []any{3, 3}, nil, nil, false)
		if err != nil {
			t.Fatal(err)
		}
		if h.Impl.GradFn != nil {
			t.Fatal("x-only histogramdd should have no grad_fn (torch: non-differentiable)")
		}
	})
}

func TestHistogramddHelpersPinned(t *testing.T) {
	x := histdd3(t)
	t.Run("bin_edges int", func(t *testing.T) {
		// torch _histogramdd_bin_edges(x, (3,3)) → [[0,1.3333,2.6667,4]]×2
		es, err := x.HistogramddBinEdges([]any{3, 3}, nil)
		if err != nil {
			t.Fatal(err)
		}
		if len(es) != 2 {
			t.Fatalf("edges len %d", len(es))
		}
		want := []float64{0, 4.0 / 3.0, 8.0 / 3.0, 4}
		for _, e := range es {
			checkF64(t, "edges", e.Data(), want, 1e-12)
		}
	})
	t.Run("bin_edges range", func(t *testing.T) {
		// torch: (2,3) range (-1,5,-1,5) → [[-1,2,5],[-1,1,3,5]]
		es, _ := x.HistogramddBinEdges([]any{2, 3}, [][]float64{{-1, 5}, {-1, 5}})
		checkF64(t, "edges0", es[0].Data(), []float64{-1, 2, 5}, 1e-12)
		checkF64(t, "edges1", es[1].Data(), []float64{-1, 1, 3, 5}, 1e-12)
	})
	t.Run("from_bin_cts equals histogramdd", func(t *testing.T) {
		// torch 钉值：_histogramdd_from_bin_cts(x,(3,3),range) 与
		// histogramdd 逐位一致。
		h1, err1 := NoGradV(func() (*Tensor[float64], error) {
			return HistogramddFromBinCts(x, []any{3, 3}, [][]float64{{0, 4}, {0, 4}})
		})
		h2, err2 := NoGradV(func() (*Tensor[float64], error) {
			return Histogramdd(x, []any{3, 3}, [][]float64{{0, 4}, {0, 4}}, nil, false)
		})
		if err1 != nil || err2 != nil || !slices.Equal(h1.Impl.Data, h2.Impl.Data) {
			t.Fatal("from_bin_cts mismatch")
		}
	})
	t.Run("from_bin_tensors weighted", func(t *testing.T) {
		// torch 钉值：tensor 边 [0,1.5,4]×[0,2,4]，w=[1..5] → [[3,0],[0,12]]；
		// 越界样本跳过。
		w := statsT(t, []float64{1, 2, 3, 4, 5}, 5)
		e0 := edgesT(t, []float64{0, 1.5, 4})
		e1 := edgesT(t, []float64{0, 2, 4})
		h, err := NoGradV(func() (*Tensor[float64], error) {
			return HistogramddFromBinTensors(x, []*Tensor[float64]{e0, e1}, w, false)
		})
		if err != nil {
			t.Fatal(err)
		}
		checkF64(t, "hist", h.Data(), []float64{3, 0, 0, 12}, 1e-12)
		// 越界样本。
		xy := statsT(t, []float64{9, 9, -1, -1, 0.5, 0.5}, 3, 2)
		h2, err := NoGradV(func() (*Tensor[float64], error) {
			return HistogramddFromBinTensors(xy, []*Tensor[float64]{e0, e1}, nil, false)
		})
		if err != nil {
			t.Fatal(err)
		}
		checkF64(t, "oob", h2.Data(), []float64{1, 0, 0, 0}, 1e-12)
	})
}

func TestHistogramBinsPinned(t *testing.T) {
	t.Run("int bins range", func(t *testing.T) {
		// torch: [1,2,2,3,4,4,4,6] bins=3 range (0,6) → [1,3,4] edges [0,2,4,6]
		x := statsT(t, []float64{1, 2, 2, 3, 4, 4, 4, 6}, 8)
		h, e, err := x.HistogramBins(3, 0, 6)
		if err != nil {
			t.Fatal(err)
		}
		checkF64(t, "hist", h.Data(), []float64{1, 3, 4}, 1e-12)
		checkF64(t, "edges", e.Data(), []float64{0, 2, 4, 6}, 1e-12)
	})
	t.Run("edge membership", func(t *testing.T) {
		// torch: [0,2,2,4,6,7,-1] bins=3 range (0,6) → [1,2,2]
		// （内边右开：2→b1；末边右闭：6→b2；7/-1 越界跳过）。
		x := statsT(t, []float64{0, 2, 2, 4, 6, 7, -1}, 7)
		h, _, err := HistogramBins(x, 3, 0, 6)
		if err != nil {
			t.Fatal(err)
		}
		checkF64(t, "hist", h.Data(), []float64{1, 2, 2}, 1e-12)
	})
	t.Run("tensor bins", func(t *testing.T) {
		// torch: bins 张量即边界数组 → [1,3] edges 回显 [0,2,4]。
		x := statsT(t, []float64{1, 2, 2, 3}, 4)
		bins := edgesT(t, []float64{0, 2, 4})
		h, e, err := HistogramBinsTensor(x, bins)
		if err != nil {
			t.Fatal(err)
		}
		checkF64(t, "hist", h.Data(), []float64{1, 3}, 1e-12)
		checkF64(t, "edges", e.Data(), []float64{0, 2, 4}, 1e-12)
	})
	t.Run("errors", func(t *testing.T) {
		x := statsT(t, []float64{1, 2}, 2)
		if _, _, err := HistogramBins(x, 0, 0, 1); err == nil {
			t.Fatal("bins=0 should error")
		}
		x2d := statsT(t, []float64{1, 2, 3, 4}, 2, 2)
		if _, _, err := HistogramBins(x2d, 2, 0, 1); err == nil {
			t.Fatal("2-D input should error")
		}
		if _, _, err := HistogramBinsTensor(x, edgesT(t, []float64{0})); err == nil {
			t.Fatal("single edge should error")
		}
		if _, _, err := HistogramBinsTensor(x, edgesT(t, []float64{2, 0, 4})); err == nil {
			t.Fatal("decreasing edges should error")
		}
	})
	t.Run("dual form", func(t *testing.T) {
		x := statsT(t, []float64{1, 2, 2, 3}, 4)
		bins := edgesT(t, []float64{0, 2, 4})
		hm, em, errM := x.HistogramBinsTensor(bins)
		hf, ef, errF := HistogramBinsTensor(x, bins)
		if errM != nil || errF != nil || !slices.Equal(hm.Impl.Data, hf.Impl.Data) ||
			!slices.Equal(em.Impl.Data, ef.Impl.Data) {
			t.Fatal("HistogramBinsTensor dual form mismatch")
		}
	})
}

func TestMedianDimPinned(t *testing.T) {
	t.Run("d1 values+indices", func(t *testing.T) {
		// torch: [[1,2,3],[4,2,1],[3,3,9]] median dim1 → values [2,2,3] idx [1,1,1]
		x := statsT(t, []float64{1, 2, 3, 4, 2, 1, 3, 3, 9}, 3, 3)
		v, ix, err := NoGrad2(func() (*Tensor[float64], *Tensor[int64], error) { return x.MedianDim(1, false) })
		if err != nil {
			t.Fatal(err)
		}
		checkF64(t, "values", v.Data(), []float64{2, 2, 3}, 1e-12)
		if !slices.Equal(ix.Data(), []int64{1, 1, 1}) {
			t.Fatalf("indices %v want [1 1 1]", ix.Data())
		}
	})
	t.Run("even lower median", func(t *testing.T) {
		// torch: [4,1,3,2] → 2 @ idx 3（下中位）。
		x := statsT(t, []float64{4, 1, 3, 2}, 1, 4)
		v, ix, _ := NoGrad2(func() (*Tensor[float64], *Tensor[int64], error) { return x.MedianDim(1, false) })
		if got, _ := v.Item(); got != 2 {
			t.Fatalf("value %v want 2", got)
		}
		if got, _ := ix.Item(); got != 3 {
			t.Fatalf("idx %v want 3", got)
		}
	})
	t.Run("tie smaller first", func(t *testing.T) {
		// torch: [5,1,5] → 5@0（并列取值=选中位、稳定序首见位）；
		// [3,3,3] → 3@1。
		x := statsT(t, []float64{5, 1, 5, 3, 3, 3}, 2, 3)
		v, ix, _ := NoGrad2(func() (*Tensor[float64], *Tensor[int64], error) { return x.MedianDim(1, false) })
		checkF64(t, "values", v.Data(), []float64{5, 3}, 1e-12)
		if !slices.Equal(ix.Data(), []int64{0, 1}) {
			t.Fatalf("indices %v want [0 1]", ix.Data())
		}
	})
	t.Run("keepdim", func(t *testing.T) {
		// torch keepdim: values [3,1]，indices [3,1]。
		x := statsT(t, []float64{1, 2, 3, 4, 2, 1, 3, 3, 9}, 3, 3)
		v, ix, err := NoGrad2(func() (*Tensor[float64], *Tensor[int64], error) { return x.MedianDim(1, true) })
		if err != nil {
			t.Fatal(err)
		}
		if !slices.Equal(v.Shape(), []int{3, 1}) || !slices.Equal(ix.Shape(), []int{3, 1}) {
			t.Fatalf("shapes %v/%v want [3,1]", v.Shape(), ix.Shape())
		}
		checkF64(t, "values", v.Data(), []float64{2, 2, 3}, 1e-12)
	})
	t.Run("rank-3 dim2", func(t *testing.T) {
		// torch: arange(24).reshape(2,3,4) median dim2 → values
		// [1,5,9,13,17,21,…] idx 全 1；shape [2,3]。
		data := make([]float64, 24)
		for i := range data {
			data[i] = float64(i)
		}
		x := statsT(t, data, 2, 3, 4)
		v, ix, err := NoGrad2(func() (*Tensor[float64], *Tensor[int64], error) { return x.MedianDim(2, false) })
		if err != nil {
			t.Fatal(err)
		}
		if !slices.Equal(v.Shape(), []int{2, 3}) || !slices.Equal(ix.Shape(), []int{2, 3}) {
			t.Fatalf("shapes %v/%v want [2,3]", v.Shape(), ix.Shape())
		}
		checkF64(t, "row0", v.Data()[:3], []float64{1, 5, 9}, 1e-12)
		if !slices.Equal(ix.Data()[:3], []int64{1, 1, 1}) {
			t.Fatalf("row0 idx %v want [1 1 1]", ix.Data()[:3])
		}
	})
	t.Run("negative dim", func(t *testing.T) {
		x := statsT(t, []float64{1, 2, 3, 4, 2, 1}, 2, 3)
		v, _, _ := NoGrad2(func() (*Tensor[float64], *Tensor[int64], error) { return x.MedianDim(-1, false) })
		checkF64(t, "values", v.Data(), []float64{2, 2}, 1e-12)
	})
	t.Run("dim errors", func(t *testing.T) {
		x := statsT(t, []float64{1, 2, 3, 4}, 2, 2)
		if _, _, err := x.MedianDim(5, false); err == nil {
			t.Fatal("dim 5 should error")
		}
		empty := statsT(t, nil, 0, 2)
		if _, _, err := empty.MedianDim(0, false); err == nil {
			t.Fatal("empty lane should error")
		}
	})
	t.Run("values-only form", func(t *testing.T) {
		x := statsT(t, []float64{1, 2, 3, 4, 2, 1}, 2, 3)
		v1, err1 := NoGradV(func() (*Tensor[float64], error) { return x.MedianDimValues(1, false) })
		v2, _, err2 := NoGrad2(func() (*Tensor[float64], *Tensor[int64], error) { return x.MedianDim(1, false) })
		if err1 != nil || err2 != nil || !slices.Equal(v1.Impl.Data, v2.Impl.Data) {
			t.Fatal("MedianDimValues mismatch")
		}
	})
	t.Run("dual form", func(t *testing.T) {
		x := statsT(t, []float64{1, 2, 3, 4, 2, 1}, 2, 3)
		vm, im, errM := x.MedianDim(1, false)
		vf, if_, errF := MedianDim(x, 1, false)
		if errM != nil || errF != nil || !slices.Equal(vm.Impl.Data, vf.Impl.Data) ||
			!slices.Equal(im.Impl.Data, if_.Impl.Data) {
			t.Fatal("MedianDim dual form mismatch")
		}
	})
}

func TestMedianDimGradPinned(t *testing.T) {
	t.Run("grad at picked index", func(t *testing.T) {
		// torch 钉值：梯度落在 index 位置。
		x := statsT(t, []float64{1, 2, 3, 4, 2, 1}, 2, 3)
		if err := x.SetRequiresGrad(true); err != nil {
			t.Fatal(err)
		}
		v, _, err := x.MedianDim(1, false)
		if err != nil {
			t.Fatal(err)
		}
		s, _ := v.Sum()
		if err := s.Backward(nil); err != nil {
			t.Fatal(err)
		}
		checkF64(t, "grad", x.Grad().Data(), []float64{0, 1, 0, 0, 1, 0}, 1e-12)
	})
	t.Run("tie grad at stable-first position", func(t *testing.T) {
		// torch: [5,1,5] med 5@0 → grad [1,0,0]；[3,3,3] med 3@1 → [0,1,0]。
		x := statsT(t, []float64{5, 1, 5, 3, 3, 3}, 2, 3)
		if err := x.SetRequiresGrad(true); err != nil {
			t.Fatal(err)
		}
		v, ix, err := x.MedianDim(1, false)
		if err != nil {
			t.Fatal(err)
		}
		if !slices.Equal(ix.Data(), []int64{0, 1}) {
			t.Fatalf("indices %v want [0 1]", ix.Data())
		}
		s, _ := v.Sum()
		if err := s.Backward(nil); err != nil {
			t.Fatal(err)
		}
		checkF64(t, "grad", x.Grad().Data(), []float64{1, 0, 0, 0, 1, 0}, 1e-12)
	})
	t.Run("FD", func(t *testing.T) {
		x := statsT(t, []float64{2.5, 1.5, 3.5, 4.5, 2.5, 1.5}, 2, 3)
		if err := x.SetRequiresGrad(true); err != nil {
			t.Fatal(err)
		}
		v, _, err := x.MedianDim(1, false)
		if err != nil {
			t.Fatal(err)
		}
		s, _ := v.Sum()
		if err := s.Backward(nil); err != nil {
			t.Fatal(err)
		}
		loss := func() (float64, error) {
			v2, err := x.MedianDimValues(1, false)
			if err != nil {
				return 0, err
			}
			s2, _ := v2.Sum()
			return s2.Item()
		}
		checkGrad(t, "median dim FD", loss, x)
	})
}

func TestUniqueDimPinned(t *testing.T) {
	t.Run("d0 rows", func(t *testing.T) {
		// torch: [[1,2],[1,2],[3,4]] dim0 → [[1,2],[3,4]] inverse [0,0,1]
		// counts [2,1]。
		x := statsT(t, []float64{1, 2, 1, 2, 3, 4}, 3, 2)
		v, ix, c, err := NoGrad3(func() (*Tensor[float64], *Tensor[int64], *Tensor[int64], error) {
			return UniqueDim(x, 0, true, true, true)
		})
		if err != nil {
			t.Fatal(err)
		}
		if !slices.Equal(v.Shape(), []int{2, 2}) {
			t.Fatalf("shape %v want [2,2]", v.Shape())
		}
		checkF64(t, "values", v.Data(), []float64{1, 2, 3, 4}, 1e-12)
		if !slices.Equal(ix.Data(), []int64{0, 0, 1}) {
			t.Fatalf("inverse %v want [0 0 1]", ix.Data())
		}
		if !slices.Equal(c.Data(), []int64{2, 1}) {
			t.Fatalf("counts %v want [2 1]", c.Data())
		}
	})
	t.Run("d1 columns", func(t *testing.T) {
		// torch: [[1,1,2],[3,3,4]] dim1 → [[1,2],[3,4]] inverse [0,0,1]
		// counts [2,1]。
		x := statsT(t, []float64{1, 1, 2, 3, 3, 4}, 2, 3)
		v, ix, c, err := UniqueDim(x, 1, true, true, true)
		if err != nil {
			t.Fatal(err)
		}
		if !slices.Equal(v.Shape(), []int{2, 2}) {
			t.Fatalf("shape %v want [2,2]", v.Shape())
		}
		checkF64(t, "values", v.Data(), []float64{1, 2, 3, 4}, 1e-12)
		if !slices.Equal(ix.Data(), []int64{0, 0, 1}) {
			t.Fatalf("inverse %v want [0 0 1]", ix.Data())
		}
		if !slices.Equal(c.Data(), []int64{2, 1}) {
			t.Fatalf("counts %v want [2 1]", c.Data())
		}
	})
	t.Run("sorted flag ignored (torch pin)", func(t *testing.T) {
		// torch CPU dim 变体恒升序：[[9,9],[1,1],[9,9],[5,5]] 两种标志同输出。
		x := statsT(t, []float64{9, 9, 1, 1, 9, 9, 5, 5}, 4, 2)
		v1, _, _, _ := UniqueDim(x, 0, true, false, false)
		v2, _, _, _ := UniqueDim(x, 0, false, false, false)
		checkF64(t, "sorted", v1.Data(), []float64{1, 1, 5, 5, 9, 9}, 1e-12)
		if !slices.Equal(v1.Impl.Data, v2.Impl.Data) {
			t.Fatal("sorted flag should be ignored on dim variant (torch pin)")
		}
	})
	t.Run("interleaved dup rows", func(t *testing.T) {
		// torch: [[3,1],[2,2],[3,1],[1,1]] dim0 → [[1,1],[2,2],[3,1]]
		// inverse [2,1,2,0] counts [1,1,2]。
		x := statsT(t, []float64{3, 1, 2, 2, 3, 1, 1, 1}, 4, 2)
		v, ix, c, err := UniqueDim(x, 0, true, true, true)
		if err != nil {
			t.Fatal(err)
		}
		checkF64(t, "values", v.Data(), []float64{1, 1, 2, 2, 3, 1}, 1e-12)
		if !slices.Equal(ix.Data(), []int64{2, 1, 2, 0}) {
			t.Fatalf("inverse %v want [2 1 2 0]", ix.Data())
		}
		if !slices.Equal(c.Data(), []int64{1, 1, 2}) {
			t.Fatalf("counts %v want [1 1 2]", c.Data())
		}
	})
	t.Run("rank-3 dim1 whole-slice dedup", func(t *testing.T) {
		// torch: [2,3,2] 张量 dim1 去重整片 [[1],[3]] 型列；
		// u[1,:,1,:]=u[1,:,0,:] → dim1 3→2，inverse [0,1,2]（dup 在位 1）。
		data := make([]float64, 24)
		for i := range data {
			data[i] = float64(i)
		}
		x := statsT(t, data, 2, 3, 2, 2)
		// 手工置整片 u[:,1,*,*] = u[:,0,*,*]：上半 flat 4..7、下半 16..19。
		for k := range 4 {
			x.Impl.Data[4+k] = x.Impl.Data[k]
			x.Impl.Data[16+k] = x.Impl.Data[12+k]
		}
		v, ix, c, err := UniqueDim(x, 1, true, true, true)
		if err != nil {
			t.Fatal(err)
		}
		if !slices.Equal(v.Shape(), []int{2, 2, 2, 2}) {
			t.Fatalf("shape %v want [2,2,2,2]", v.Shape())
		}
		// dim1 3→2（片 1 与片 0 相同）：inverse [0,0,1]，counts [2,1]。
		if !slices.Equal(ix.Data(), []int64{0, 0, 1}) {
			t.Fatalf("inverse %v want [0 0 1]", ix.Data())
		}
		if !slices.Equal(c.Data(), []int64{2, 1}) {
			t.Fatalf("counts %v want [2 1]", c.Data())
		}
		// 片 0（scatter 布局）：dim0 行主序 [0..3, 8..11]（片 1 在 [12..19]）。
		checkF64(t, "slice0", v.Data()[:8], []float64{0, 1, 2, 3, 8, 9, 10, 11}, 1e-12)
	})
	t.Run("NaN rows never merge (torch pin)", func(t *testing.T) {
		// torch: [[1,nan],[1,nan],[2,3]] dim0 → 三行全保留，counts [1,1,1]。
		x := statsT(t, []float64{1, math.NaN(), 1, math.NaN(), 2, 3}, 3, 2)
		v, ix, c, err := UniqueDim(x, 0, true, true, true)
		if err != nil {
			t.Fatal(err)
		}
		if !slices.Equal(v.Shape(), []int{3, 2}) {
			t.Fatalf("shape %v want [3,2]", v.Shape())
		}
		if !math.IsNaN(v.Data()[1]) || v.Data()[0] != 1 || v.Data()[4] != 2 {
			t.Fatalf("values %v", v.Data())
		}
		if !slices.Equal(ix.Data(), []int64{0, 1, 2}) {
			t.Fatalf("inverse %v want [0 1 2]", ix.Data())
		}
		if !slices.Equal(c.Data(), []int64{1, 1, 1}) {
			t.Fatalf("counts %v want [1 1 1]", c.Data())
		}
	})
	t.Run("1-D dim0 matches flat unique", func(t *testing.T) {
		// torch: [3,1,3,1] dim0 → [1,3] inverse [1,0,1,0] counts [2,2]。
		x := statsT(t, []float64{3, 1, 3, 1}, 4)
		v, ix, c, err := UniqueDim(x, 0, true, true, true)
		if err != nil {
			t.Fatal(err)
		}
		checkF64(t, "values", v.Data(), []float64{1, 3}, 1e-12)
		if !slices.Equal(ix.Data(), []int64{1, 0, 1, 0}) {
			t.Fatalf("inverse %v want [1 0 1 0]", ix.Data())
		}
		if !slices.Equal(c.Data(), []int64{2, 2}) {
			t.Fatalf("counts %v want [2 2]", c.Data())
		}
	})
	t.Run("errors", func(t *testing.T) {
		x := statsT(t, []float64{1, 2, 3, 4}, 2, 2)
		if _, _, _, err := UniqueDim(x, 5, true, false, false); err == nil {
			t.Fatal("dim 5 should error")
		}
		empty := statsT(t, nil, 0, 2)
		if _, _, _, err := UniqueDim(empty, 0, true, false, false); err == nil {
			t.Fatal("empty should error")
		}
	})
	t.Run("dual form", func(t *testing.T) {
		x := statsT(t, []float64{1, 2, 1, 2, 3, 4}, 3, 2)
		vm, im, cm, errM := x.UniqueDim(0, true, true, true)
		vf, if_, cf, errF := UniqueDim(x, 0, true, true, true)
		if errM != nil || errF != nil || !slices.Equal(vm.Impl.Data, vf.Impl.Data) ||
			!slices.Equal(im.Impl.Data, if_.Impl.Data) || !slices.Equal(cm.Impl.Data, cf.Impl.Data) {
			t.Fatal("UniqueDim dual form mismatch")
		}
	})
}

func TestUniqueDimConsecutivePinned(t *testing.T) {
	t.Run("d0 runs", func(t *testing.T) {
		// torch: [[1,1],[1,5],[2,2],[2,2],[1,1]] dim0 → 4 片，
		// inverse [0,1,2,2,3] counts [1,1,2,1]。
		x := statsT(t, []float64{1, 1, 1, 5, 2, 2, 2, 2, 1, 1}, 5, 2)
		v, ix, c, err := UniqueDimConsecutive(x, 0, true, true)
		if err != nil {
			t.Fatal(err)
		}
		if !slices.Equal(v.Shape(), []int{4, 2}) {
			t.Fatalf("shape %v want [4,2]", v.Shape())
		}
		checkF64(t, "values", v.Data(), []float64{1, 1, 1, 5, 2, 2, 1, 1}, 1e-12)
		if !slices.Equal(ix.Data(), []int64{0, 1, 2, 2, 3}) {
			t.Fatalf("inverse %v want [0 1 2 2 3]", ix.Data())
		}
		if !slices.Equal(c.Data(), []int64{1, 1, 2, 1}) {
			t.Fatalf("counts %v want [1 1 2 1]", c.Data())
		}
	})
	t.Run("d1 runs", func(t *testing.T) {
		// torch: [[1,1,2,1],[3,3,4,3]] dim1 → [[1,2,1],[3,4,3]]
		// inverse [0,0,1,2] counts [2,1,1]。
		x := statsT(t, []float64{1, 1, 2, 1, 3, 3, 4, 3}, 2, 4)
		v, ix, c, err := UniqueDimConsecutive(x, 1, true, true)
		if err != nil {
			t.Fatal(err)
		}
		if !slices.Equal(v.Shape(), []int{2, 3}) {
			t.Fatalf("shape %v want [2,3]", v.Shape())
		}
		checkF64(t, "values", v.Data(), []float64{1, 2, 1, 3, 4, 3}, 1e-12)
		if !slices.Equal(ix.Data(), []int64{0, 0, 1, 2}) {
			t.Fatalf("inverse %v want [0 0 1 2]", ix.Data())
		}
		if !slices.Equal(c.Data(), []int64{2, 1, 1}) {
			t.Fatalf("counts %v want [2 1 1]", c.Data())
		}
	})
	t.Run("NaN adjacent never merge", func(t *testing.T) {
		// torch: [[1,nan],[1,nan],[2,3]] → 三片全保留（uniqEq NaN 规则）。
		x := statsT(t, []float64{1, math.NaN(), 1, math.NaN(), 2, 3}, 3, 2)
		v, _, c, err := UniqueDimConsecutive(x, 0, false, true)
		if err != nil {
			t.Fatal(err)
		}
		if !slices.Equal(c.Data(), []int64{1, 1, 1}) {
			t.Fatalf("counts %v want [1 1 1]", c.Data())
		}
		if len(v.Data()) != 6 {
			t.Fatalf("values len %d want 6", len(v.Data()))
		}
	})
	t.Run("errors", func(t *testing.T) {
		x := statsT(t, []float64{1, 2, 3, 4}, 2, 2)
		if _, _, _, err := UniqueDimConsecutive(x, 5, false, false); err == nil {
			t.Fatal("dim 5 should error")
		}
		empty := statsT(t, nil, 0, 2)
		if _, _, _, err := UniqueDimConsecutive(empty, 0, false, false); err == nil {
			t.Fatal("empty should error")
		}
	})
	t.Run("dual form", func(t *testing.T) {
		x := statsT(t, []float64{1, 1, 1, 5, 2, 2}, 3, 2)
		vm, im, cm, errM := x.UniqueDimConsecutive(0, true, true)
		vf, if_, cf, errF := UniqueDimConsecutive(x, 0, true, true)
		if errM != nil || errF != nil || !slices.Equal(vm.Impl.Data, vf.Impl.Data) ||
			!slices.Equal(im.Impl.Data, if_.Impl.Data) || !slices.Equal(cm.Impl.Data, cf.Impl.Data) {
			t.Fatal("UniqueDimConsecutive dual form mismatch")
		}
	})
}
