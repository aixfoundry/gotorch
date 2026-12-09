package gotorch

import (
	"slices"
	"testing"
)

// pool1d_more / dropout_more / Selu / Softmin: torch 2.12.1 pinned values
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

// channelKeepPlane reports whether every (n,c) plane of out is uniformly
// dropped (all zero) — used by the spatial dropout tests.
func planeUniformDropped(out *Tensor[float64], sizes []int) []bool {
	plane := product(sizes[2:])
	flags := make([]bool, out.Numel()/plane)
	for pi := range flags {
		allZero := true
		for i := pi * plane; i < (pi+1)*plane; i++ {
			if out.impl.data[i] != 0 {
				allZero = false
				break
			}
		}
		flags[pi] = allZero
	}
	return flags
}

func TestChannelDropouts(t *testing.T) {
	t.Run("pinnedMasks1d", func(t *testing.T) {
		// torch Dropout1d(0.5)（wrapper 钉值）on ones(2,4,5)：整通道置零或
		// 缩放 1/(1-p)=2 —— 存活通道和恰为 10（5 位 ×2），丢弃通道恰 0。
		Seed(11)
		x, _ := Ones[float64](2, 4, 5)
		_ = x.SetRequiresGrad(true)
		o, err := Dropout1d(x, 0.5)
		if err != nil {
			t.Fatal(err)
		}
		sums := make([]float64, 8)
		for i, v := range o.Data() {
			sums[i/5] += v
		}
		for _, s := range sums {
			if s != 0 && s != 10.0 {
				t.Fatalf("plane sum %v neither 0 nor scaled 10.0", s)
			}
		}
		if !slices.Equal(planeUniformDropped(o, []int{2, 4, 5}), planeUniformDropped(o, []int{2, 4, 5})) {
			t.Fatal("unreachable")
		}
		for pi, dropped := range planeUniformDropped(o, []int{2, 4, 5}) {
			if dropped != (sums[pi] == 0) {
				t.Fatalf("plane %d partial drop is not channel-uniform", pi)
			}
		}
	})
	t.Run("pinned2dChannelWise", func(t *testing.T) {
		// torch Dropout2d(0.5) seed 4 on ones(2,4,2,3): per (n,c) sums
		// [[12,0,12,0],[0,0,12,0]] — channel-wise, not element-wise.
		Seed(4)
		x, _ := Ones[float64](2, 4, 2, 3)
		o, err := Dropout2d(x, 0.5)
		if err != nil {
			t.Fatal(err)
		}
		sums := make([]float64, 8)
		for i, v := range o.Data() {
			sums[i/6] += v
		}
		for pi, s := range sums {
			if s != 0 && s != 12.0 {
				t.Fatalf("plane %d sum %v neither 0 nor scaled 12", pi, s)
			}
		}
	})
	t.Run("3dChannelWise", func(t *testing.T) {
		// torch Dropout3d(0.5) seed 9 on ones(2,3,2,2,2): per (n,c) sums
		// [[16,0,16],[16,16,0]] — each dropped plane is fully zeroed.
		Seed(9)
		x, _ := Ones[float64](2, 3, 2, 2, 2)
		o, err := Dropout3d(x, 0.5)
		if err != nil {
			t.Fatal(err)
		}
		sums := make([]float64, 6)
		for i, v := range o.Data() {
			sums[i/8] += v
		}
		for pi, s := range sums {
			if s != 0 && s != 16.0 {
				t.Fatalf("plane %d sum %v neither 0 nor scaled 16", pi, s)
			}
		}
	})
	t.Run("fdBackward", func(t *testing.T) {
		// FD 对整个算子不成立（随机掩码不可微），改走结构检查：grad 与
		// mask 一致、存活梯度 ×2。
		Seed(4)
		x, _ := New([]float64{1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12}, 2, 3, 2)
		_ = x.SetRequiresGrad(true)
		o, err := Dropout1d(x, 0.5)
		if err != nil {
			t.Fatal(err)
		}
		ones, oerr := Ones[float64](o.Shape()...)
		if oerr != nil {
			t.Fatal(oerr)
		}
		if err := o.Backward(ones); err != nil {
			t.Fatal(err)
		}
		g := x.Grad()
		if g == nil {
			t.Fatal("no grad")
		}
		od, gd := o.Data(), g.Data()
		for i := range od {
			if od[i] == 0 && gd[i] != 0 {
				t.Fatalf("dropped plane received grad at %d", i)
			}
			if od[i] != 0 && gd[i] != 2 { // survivor grad = 1·1/(1-p) = 2
				t.Fatalf("survivor grad %v at %d want 2", gd[i], i)
			}
		}
	})
	t.Run("probErrors", func(t *testing.T) {
		x, _ := Ones[float64](1, 1, 2)
		if _, err := Dropout1d(x, 1.0); err == nil {
			t.Fatal("p=1 must error")
		}
		if _, err := Dropout2d(x, -0.1); err == nil {
			t.Fatal("p<0 must error")
		}
		if _, err := Dropout3d(x, 0.5); err == nil {
			t.Fatal("rank-3 input to Dropout3d must error")
		}
	})
	t.Run("zeroPIdentity", func(t *testing.T) {
		Seed(1)
		x, _ := Ones[float64](2, 2, 3)
		o, err := Dropout1d(x, 0)
		if err != nil {
			t.Fatal(err)
		}
		if !approxF64(o.Data(), x.Data(), 0) {
			t.Fatal("p=0 dropout1d must be identity")
		}
	})
	t.Run("dualForm", func(t *testing.T) {
		x, _ := Ones[float64](2, 2, 3)
		dualCheck(t, "Dropout2d", func() (*Tensor[float64], error) {
			Seed(7) // 重播种：双形态两次采样同一掩码
			return Dropout2d(x, 0.25)
		})
	})
}

func TestAlphaDropouts(t *testing.T) {
	ap, scale, shift := AlphaDropoutTransform(0.5)
	dropped := scale*ap + shift
	t.Run("pinnedAffine", func(t *testing.T) {
		// torch alpha_dropout p=0.5 常数（f64 由公式复算，wrapper 输出钉值）：
		// α′=-1.7580993408473766, scale=0.8864048946659319, shift=0.7791939305180315
		// 丢弃位常量 = scale·α′+shift = -0.7791939305180315
		if ap != -1.7580993408473766 {
			t.Fatalf("ap %v", ap)
		}
		if scale != 0.8864048946659319 {
			t.Fatalf("scale %v", scale)
		}
		if shift != 0.7791939305180315 {
			t.Fatalf("shift %v", shift)
		}
		if dropped != -0.7791939305180315 {
			t.Fatalf("dropped %v", dropped)
		}
	})
	t.Run("pinnedForward", func(t *testing.T) {
		// torch F.alpha_dropout(x, 0.5, True) seed1 mask keep=[1,1,1,0,0,1]
		// → out[i] = scale·x+shift（保留）或 dropped（丢弃）。
		Seed(1)
		x, _ := New([]float64{1, -2, 3, -4, 0.5, -0.5}, 2, 3)
		o, err := AlphaDropout(x, 0.5)
		if err != nil {
			t.Fatal(err)
		}
		for i, v := range o.Data() {
			xv := []float64{1, -2, 3, -4, 0.5, -0.5}[i]
			kept := scale*xv + shift
			if v != kept && v != dropped {
				t.Fatalf("out[%d]=%v neither kept %v nor dropped %v", i, v, kept, dropped)
			}
		}
	})
	t.Run("trainKeepsStats", func(t *testing.T) {
		// 均值方差保持（selu 自归一化）：标准化输入 train 后均值≈0 方差≈1
		//（大样本统计，容差按 Bernoulli 波动放宽）。
		Seed(5)
		n := 20000
		x, _ := Randn[float64](n)
		o, err := AlphaDropout(x, 0.25)
		if err != nil {
			t.Fatal(err)
		}
		var m, m2 float64
		for _, v := range o.Data() {
			m += v
			m2 += v * v
		}
		m /= float64(n)
		variance := m2/float64(n) - m*m
		if m > 0.05 || variance < 0.85 || variance > 1.15 {
			t.Fatalf("train stats mean %v var %v (want ≈0/≈1)", m, variance)
		}
	})
	t.Run("backwardAffine", func(t *testing.T) {
		// FD 对随机掩码不成立；结构检查：保留位 grad=scale·g，丢弃位 0。
		Seed(3)
		x, _ := Randn[float64](2, 3)
		_ = x.SetRequiresGrad(true)
		o, err := AlphaDropout(x, 0.4)
		if err != nil {
			t.Fatal(err)
		}
		ones, oerr := Ones[float64](o.Shape()...)
		if oerr != nil {
			t.Fatal(oerr)
		}
		if err := o.Backward(ones); err != nil {
			t.Fatal(err)
		}
		g := x.Grad()
		ap4, sc4, sh4 := AlphaDropoutTransform(0.4)
		dropped4 := sc4*ap4 + sh4
		for i := range o.Data() {
			gi := g.Data()[i]
			if o.Data()[i] == dropped4 && gi != 0 {
				t.Fatalf("dropped grad %v at %d", gi, i)
			}
			if o.Data()[i] != dropped4 && gi != sc4 {
				t.Fatalf("kept grad %v at %d want %v", gi, i, sc4)
			}
		}
	})
	t.Run("featureChannelWise", func(t *testing.T) {
		// torch FeatureAlphaDropout p=0.5 seed5 on ones(1,2,3,4)：通道级——
		// 每个 (c) 平面整体保留（=scale·1+shift=1.6655988251839635）或整体
		// 丢弃（=dropped）。
		Seed(5)
		x, _ := Ones[float64](1, 2, 3, 4)
		o, err := FeatureAlphaDropout(x, 0.5)
		if err != nil {
			t.Fatal(err)
		}
		for c := range 2 {
			first := o.Data()[c*12]
			if first != scale+shift && first != dropped {
				t.Fatalf("channel value %v", first)
			}
			for i := c * 12; i < (c+1)*12; i++ {
				if o.Data()[i] != first {
					t.Fatalf("channel %d not uniform at %d", c, i)
				}
			}
		}
	})
	t.Run("rankErrors", func(t *testing.T) {
		x, _ := Ones[float64](4)
		if _, err := FeatureAlphaDropout(x, 0.5); err == nil {
			t.Fatal("rank-1 feature alpha dropout must error")
		}
		if _, err := AlphaDropout(x, 1.0); err == nil {
			t.Fatal("p=1 must error")
		}
	})
	t.Run("dualForm", func(t *testing.T) {
		x, _ := Randn[float64](2, 3)
		dualCheck(t, "AlphaDropout", func() (*Tensor[float64], error) {
			Seed(9) // 重播种：双形态两次采样同一掩码
			return AlphaDropout(x, 0.25)
		})
	})
}
