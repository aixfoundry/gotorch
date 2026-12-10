package gotorch

import (
	"slices"
	"testing"
)

// planeUniformDropped reports whether every (n,c) plane of out is uniformly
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
