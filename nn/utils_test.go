package nn

import (
	"math"
	"slices"
	"strings"
	"testing"

	gotorch "github.com/aixfoundry/gotorch"
)

// utils_test.go：nn.utils 散件对 torch 2.4.0（wrapper
// /home/pana/.local/share/gotorch-pylibs/gotorch-py3）的探针钉值。f32 容差
// 1e-4（torch/gotorch matmul 归约序差异），f16 2e-2。closeF32 为仓内既有
// 比对助手（activation_test.go）。

// TestWeightNormLinearPin：torch 探针 probe1（Linear(3,4,bias=False)，
// v=arange(12)/10, g=[.5,1,1.5,2] shape [4,1]，x=[1,2,3]）。
func TestWeightNormLinearPin(t *testing.T) {
	l, err := NewLinear[float32](3, 4, false)
	if err != nil {
		t.Fatal(err)
	}
	if err := WeightNorm[float32](l, "weight", 0); err != nil {
		t.Fatal(err)
	}
	// torch state_dict 顺序（无 bias 时 ['weight_g','weight_v']）
	if got := slices.Clone(l.paramKeys); !slices.Equal(got, []string{"weight_g", "weight_v"}) {
		t.Fatalf("param keys %v", got)
	}
	g, v := l.params["weight_g"], l.params["weight_v"]
	if g == nil || v == nil {
		t.Fatal("weight_g/weight_v not registered")
	}
	copy(v.Data(), []float32{0, .1, .2, .3, .4, .5, .6, .7, .8, .9, 1.0, 1.1})
	copy(g.Data(), []float32{.5, 1, 1.5, 2})
	x, _ := gotorch.New([]float32{1, 2, 3}, 1, 3)
	out, err := l.Forward(x)
	if err != nil {
		t.Fatal(err)
	}
	// torch: out = [[1.78885424, 3.67695522, 5.40693092, 7.13539839]]
	if !closeF32(out.Data(),
		[]float32{1.78885424, 3.67695522, 5.40693092, 7.13539839}, 1e-4) {
		t.Fatalf("out %v", out.Data())
	}
	// backward（torch out.sum().backward()）
	loss, err := out.Sum()
	if err != nil {
		t.Fatal(err)
	}
	if err := loss.Backward(nil); err != nil {
		t.Fatal(err)
	}
	if !closeF32(g.Grad().Data(),
		[]float32{3.57770872, 3.67695522, 3.60462046, 3.56769943}, 1e-4) {
		t.Fatalf("g.grad %v", g.Grad().Data())
	}
	if !closeF32(v.Grad().Data(),
		[]float32{2.23606777, 0.89442742, -0.44721290, -0.79195970,
			-0.11313715, 0.56568527, -0.94843978, -0.08247302,
			0.78349340, -0.97557276, -0.06097364, 0.85362536}, 1e-4) {
		t.Fatalf("v.grad %v", v.Grad().Data())
	}
}

// TestWeightNormDim1Pin：torch 探针 dim=1 → g shape [1,3]，norm 走除 dim 1
// 外归约（探针 out = [[0.77045745, 2.29261923, 3.81478119, 5.33694267]]）。
func TestWeightNormDim1Pin(t *testing.T) {
	l, err := NewLinear[float32](3, 4, false)
	if err != nil {
		t.Fatal(err)
	}
	if err := WeightNorm[float32](l, "weight", 1); err != nil {
		t.Fatal(err)
	}
	copy(l.params["weight_v"].Data(), []float32{0, .1, .2, .3, .4, .5, .6, .7, .8, .9, 1.0, 1.1})
	copy(l.params["weight_g"].Data(), []float32{.5, 1, 1.5})
	x, _ := gotorch.New([]float32{1, 2, 3}, 1, 3)
	out, err := l.Forward(x)
	if err != nil {
		t.Fatal(err)
	}
	if !closeF32(out.Data(),
		[]float32{0.77045745, 2.29261923, 3.81478119, 5.33694267}, 1e-4) {
		t.Fatalf("out dim1 %v", out.Data())
	}
}

// TestWeightNormRemovePin：torch remove_weight_norm 探针——state_dict 回
// ['weight']，固化权重 forward 数值不变。
func TestWeightNormRemovePin(t *testing.T) {
	l, err := NewLinear[float32](3, 4, false)
	if err != nil {
		t.Fatal(err)
	}
	if err := WeightNorm[float32](l, "weight", 0); err != nil {
		t.Fatal(err)
	}
	copy(l.params["weight_v"].Data(), []float32{0, .1, .2, .3, .4, .5, .6, .7, .8, .9, 1.0, 1.1})
	copy(l.params["weight_g"].Data(), []float32{.5, 1, 1.5, 2})
	x, _ := gotorch.New([]float32{1, 2, 3}, 1, 3)
	if err := RemoveWeightNorm[float32](l, "weight"); err != nil {
		t.Fatal(err)
	}
	if got := slices.Clone(l.paramKeys); !slices.Equal(got, []string{"weight"}) {
		t.Fatalf("param keys after remove %v", got)
	}
	if l.wnRep != nil {
		t.Fatal("wnRep not cleared")
	}
	out, err := l.Forward(x)
	if err != nil {
		t.Fatal(err)
	}
	if !closeF32(out.Data(),
		[]float32{1.78885424, 3.67695522, 5.40693092, 7.13539839}, 1e-4) {
		t.Fatalf("removed out %v", out.Data())
	}
	// 固化后的 weight 数值（torch 探针 removed w）
	if !closeF32(l.weight.Data(),
		[]float32{0, 0.22360678, 0.44721356, 0.42426407, 0.56568545, 0.70710677,
			0.73730874, 0.86019349, 0.98307830, 1.03578353, 1.15087068, 1.26595783}, 1e-4) {
		t.Fatalf("removed w %v", l.weight.Data())
	}
	if err := RemoveWeightNorm[float32](l, "weight"); err == nil {
		t.Fatal("second remove should error")
	}
}

// TestWeightNormConv2dPin：torch 探针 probe4 Conv2d(1→2,k=2,bias=False)，
// v=arange(8)/10, g=[.5,2]（shape [2,1,1,1]），x=arange(4) [1,1,2,2]。
func TestWeightNormConv2dPin(t *testing.T) {
	c, err := NewConv2d[float32](1, 2, [2]int{2, 2}, [2]int{1, 1}, [2]int{0, 0}, [2]int{1, 1}, false, 1)
	if err != nil {
		t.Fatal(err)
	}
	if err := WeightNorm[float32](c, "weight", 0); err != nil {
		t.Fatal(err)
	}
	copy(c.params["weight_v"].Data(), []float32{0, .1, .2, .3, .4, .5, .6, .7})
	copy(c.params["weight_g"].Data(), []float32{.5, 2})
	x, _ := gotorch.New([]float32{0, 1, 2, 3}, 1, 1, 2, 2)
	out, err := c.Forward(x)
	if err != nil {
		t.Fatal(err)
	}
	// torch: conv wn out = [1.87082863, 6.77061844]
	if !closeF32(out.Data(), []float32{1.87082863, 6.77061844}, 1e-4) {
		t.Fatalf("conv wn out %v", out.Data())
	}
	if err := RemoveWeightNorm[float32](c, "weight"); err != nil {
		t.Fatal(err)
	}
	out2, err := c.Forward(x)
	if err != nil {
		t.Fatal(err)
	}
	if !closeF32(out2.Data(), []float32{1.87082863, 6.77061844}, 1e-4) {
		t.Fatalf("conv removed out %v", out2.Data())
	}
}

// TestWeightNormGuards：缺参数 / 重复 apply（torch "Cannot register two …"）。
func TestWeightNormGuards(t *testing.T) {
	l, err := NewLinear[float32](2, 2, true)
	if err != nil {
		t.Fatal(err)
	}
	if err := WeightNorm[float32](l, "nope", 0); err == nil {
		t.Fatal("missing param should error")
	}
	if err := WeightNorm[float32](l, "weight", 0); err != nil {
		t.Fatal(err)
	}
	if err := WeightNorm[float32](l, "weight", 0); err == nil {
		t.Fatal("double apply should error")
	}
	x, _ := gotorch.New([]float32{1, 2}, 1, 2)
	if _, err := l.Forward(x); err != nil {
		t.Fatal(err) // bias 参数仍在，forward 正常
	}
}

// TestSpectralNormLinearPin：torch 探针 probe2/probe4 完整序列——train fwd×2
// （幂迭代 u/v 演化）→ eval×2（冻结）→ 回 train → zero_grad → train fwd →
// backward（orig.grad 钉值）。
func TestSpectralNormLinearPin(t *testing.T) {
	l, err := NewLinear[float32](3, 4, false)
	if err != nil {
		t.Fatal(err)
	}
	if err := SpectralNorm[float32](l, "weight"); err != nil {
		t.Fatal(err)
	}
	if got := slices.Clone(l.paramKeys); !slices.Equal(got, []string{"weight_orig"}) {
		t.Fatalf("param keys %v", got)
	}
	if got := slices.Clone(l.bufKeys); !slices.Equal(got, []string{"weight_u", "weight_v"}) {
		t.Fatalf("buffer keys %v", got)
	}
	orig, u, v := l.params["weight_orig"], l.buffers["weight_u"], l.buffers["weight_v"]
	copy(orig.Data(), []float32{0, .1, .2, .3, .4, .5, .6, .7, .8, .9, 1.0, 1.1})
	copy(u.Data(), []float32{1, 0, 0, 0}) // torch 探针钉 u=e0
	copy(v.Data(), []float32{0, 0, 0})
	x, _ := gotorch.New([]float32{1, 2, 3}, 1, 3)
	l.Train(true)

	out1, err := l.Forward(x)
	if err != nil {
		t.Fatal(err)
	}
	// torch: train out1 = [[0.42471558, 1.38032556, 2.33593559, 3.29154563]]
	if !closeF32(out1.Data(),
		[]float32{0.42471558, 1.38032556, 2.33593559, 3.29154563}, 1e-4) {
		t.Fatalf("train out1 %v", out1.Data())
	}
	if !closeF32(u.Data(),
		[]float32{0.11871161, 0.33239251, 0.54607338, 0.75975430}, 1e-5) {
		t.Fatalf("u after fwd1 %v", u.Data())
	}
	if !closeF32(v.Data(),
		[]float32{0.0, 0.44721362, 0.89442724}, 1e-5) {
		t.Fatalf("v after fwd1 %v", v.Data())
	}

	if _, err := l.Forward(x); err != nil {
		t.Fatal(err)
	}
	if !closeF32(u.Data(),
		[]float32{0.08366811, 0.31373185, 0.54379559, 0.77385932}, 1e-5) {
		t.Fatalf("u after fwd2 %v", u.Data())
	}
	if !closeF32(v.Data(),
		[]float32{0.49545476, 0.57379591, 0.65213704}, 1e-5) {
		t.Fatalf("v after fwd2 %v", v.Data())
	}

	// eval：u/v 冻结，两次 forward 数值一致
	l.Train(false)
	outE1, err := l.Forward(x)
	if err != nil {
		t.Fatal(err)
	}
	outE2, err := l.Forward(x)
	if err != nil {
		t.Fatal(err)
	}
	if !slices.Equal(outE1.Data(), outE2.Data()) {
		t.Fatal("eval forwards differ")
	}
	if !closeF32(outE1.Data(),
		[]float32{0.35640046, 1.15830135, 1.96020246, 2.76210356}, 1e-4) {
		t.Fatalf("eval out %v", outE1.Data())
	}
	if !closeF32(u.Data(),
		[]float32{0.08366811, 0.31373185, 0.54379559, 0.77385932}, 1e-5) {
		t.Fatalf("eval u frozen %v", u.Data())
	}

	// 回 train 再 forward（继续迭代），然后 backward 钉 orig.grad
	l.Train(true)
	outT, err := l.Forward(x)
	if err != nil {
		t.Fatal(err)
	}
	if !closeF32(outT.Data(),
		[]float32{0.35639906, 1.15829682, 1.96019483, 2.76209259}, 1e-4) {
		t.Fatalf("back-to-train out %v", outT.Data())
	}
	l.ZeroGrad()
	out, err := l.Forward(x)
	if err != nil {
		t.Fatal(err)
	}
	loss, err := out.Sum()
	if err != nil {
		t.Fatal(err)
	}
	if err := loss.Backward(nil); err != nil {
		t.Fatal(err)
	}
	if !closeF32(orig.Grad().Data(),
		[]float32{0.33003175, 0.75780177, 1.18557191, 0.01186341,
			0.39078188, 0.76970053, -0.30630496, 0.02376205,
			0.35382921, -0.62447321, -0.34325784, -0.06204212}, 1e-4) {
		t.Fatalf("orig.grad %v", orig.Grad().Data())
	}
	if u.Grad() != nil || v.Grad() != nil {
		t.Fatal("buffers must not carry gradients")
	}
}

// TestSpectralNormRemovePin：torch 探针 probe2 D——train forward 一次后
// remove，固化 out = train out1。
func TestSpectralNormRemovePin(t *testing.T) {
	l, err := NewLinear[float32](3, 4, false)
	if err != nil {
		t.Fatal(err)
	}
	if err := SpectralNorm[float32](l, "weight"); err != nil {
		t.Fatal(err)
	}
	orig, u, v := l.params["weight_orig"], l.buffers["weight_u"], l.buffers["weight_v"]
	copy(orig.Data(), []float32{0, .1, .2, .3, .4, .5, .6, .7, .8, .9, 1.0, 1.1})
	copy(u.Data(), []float32{1, 0, 0, 0})
	copy(v.Data(), []float32{0, 0, 0})
	x, _ := gotorch.New([]float32{1, 2, 3}, 1, 3)
	l.Train(true)
	if _, err := l.Forward(x); err != nil {
		t.Fatal(err)
	}
	l.Train(false)
	if err := RemoveSpectralNorm[float32](l, "weight"); err != nil {
		t.Fatal(err)
	}
	if got := slices.Clone(l.paramKeys); !slices.Equal(got, []string{"weight"}) {
		t.Fatalf("param keys after remove %v", got)
	}
	if len(l.bufKeys) != 0 || l.wnRep != nil {
		t.Fatal("buffers/wnRep not cleared")
	}
	out, err := l.Forward(x)
	if err != nil {
		t.Fatal(err)
	}
	if !closeF32(out.Data(),
		[]float32{0.42471558, 1.38032556, 2.33593559, 3.29154563}, 1e-4) {
		t.Fatalf("removed out %v", out.Data())
	}
	if err := RemoveSpectralNorm[float32](l, "weight"); err == nil {
		t.Fatal("second remove should error")
	}
}

// TestSpectralNormTwoIterations：n=2 一次 forward 的 u/v = n=1 连跑两次
// （torch probe4：n=2 fwd1 的 u/v 与 n=1 fwd2 完全一致）。
func TestSpectralNormTwoIterations(t *testing.T) {
	mk := func(n int) (*gotorch.Tensor[float32], *gotorch.Tensor[float32], error) {
		t.Helper()
		l, err := NewLinear[float32](3, 4, false)
		if err != nil {
			t.Fatal(err)
		}
		if err := SpectralNormWith[float32](l, "weight", n, 0, 1e-12); err != nil {
			return nil, nil, err
		}
		copy(l.params["weight_orig"].Data(), []float32{0, .1, .2, .3, .4, .5, .6, .7, .8, .9, 1.0, 1.1})
		copy(l.buffers["weight_u"].Data(), []float32{1, 0, 0, 0})
		copy(l.buffers["weight_v"].Data(), []float32{0, 0, 0})
		l.Train(true)
		x, _ := gotorch.New([]float32{1, 2, 3}, 1, 3)
		if _, err := l.Forward(x); err != nil {
			t.Fatal(err)
		}
		return l.buffers["weight_u"], l.buffers["weight_v"], nil
	}
	u2, v2, err := mk(2)
	if err != nil {
		t.Fatal(err)
	}
	if !closeF32(u2.Data(),
		[]float32{0.08366811, 0.31373185, 0.54379559, 0.77385932}, 1e-5) {
		t.Fatalf("u n=2 %v", u2.Data())
	}
	if !closeF32(v2.Data(),
		[]float32{0.49545476, 0.57379591, 0.65213704}, 1e-5) {
		t.Fatalf("v n=2 %v", v2.Data())
	}
	if _, _, err := mk(0); err == nil {
		t.Fatal("n_power_iterations=0 should error")
	}
}

// TestSpectralNormConv2dPin：torch probe4 Conv2d(1→2,k=2) spectral——rank4
// weight 经 reshape [2,4]（探针 u 长度 2、v 长度 4、out [1.29351115, 3.51095867]）。
func TestSpectralNormConv2dPin(t *testing.T) {
	c, err := NewConv2d[float32](1, 2, [2]int{2, 2}, [2]int{1, 1}, [2]int{0, 0}, [2]int{1, 1}, false, 1)
	if err != nil {
		t.Fatal(err)
	}
	if err := SpectralNorm[float32](c, "weight"); err != nil {
		t.Fatal(err)
	}
	copy(c.params["weight_orig"].Data(), []float32{0, .1, .2, .3, .4, .5, .6, .7})
	copy(c.buffers["weight_u"].Data(), []float32{1, 0})
	copy(c.buffers["weight_v"].Data(), []float32{0, 0, 0, 0})
	c.Train(true)
	x, _ := gotorch.New([]float32{0, 1, 2, 3}, 1, 1, 2, 2)
	out, err := c.Forward(x)
	if err != nil {
		t.Fatal(err)
	}
	if !closeF32(out.Data(), []float32{1.29351115, 3.51095867}, 1e-4) {
		t.Fatalf("conv sn out %v", out.Data())
	}
	if !closeF32(c.buffers["weight_u"].Data(),
		[]float32{0.34570536, 0.93834305}, 1e-5) {
		t.Fatalf("conv sn u %v", c.buffers["weight_u"].Data())
	}
	if !closeF32(c.buffers["weight_v"].Data(),
		[]float32{0.0, 0.26726124, 0.53452247, 0.80178374}, 1e-5) {
		t.Fatalf("conv sn v %v", c.buffers["weight_v"].Data())
	}
}

// TestOneHotPin：torch F.one_hot 探针 probe3/probe4。
func TestOneHotPin(t *testing.T) {
	cases := []struct {
		name       string
		vals       []int64
		sizes      []int
		numClasses int
		want       []int64
		wantShape  []int
	}{
		{"classes4", []int64{0, 1, 3, 2}, []int{4}, 4,
			[]int64{1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 1, 0, 0, 1, 0}, []int{4, 4}},
		{"infer-1 2d", []int64{1, 2, 0, 3}, []int{2, 2}, -1,
			[]int64{0, 1, 0, 0, 0, 0, 1, 0, 1, 0, 0, 0, 0, 0, 0, 1}, []int{2, 2, 4}},
		{"scalar infer", []int64{2}, nil, -1,
			[]int64{0, 0, 1}, []int{3}},
		{"infer big", []int64{5}, []int{1}, -1,
			[]int64{0, 0, 0, 0, 0, 1}, []int{1, 6}},
		{"empty classes3", nil, []int{0}, 3, []int64{}, []int{0, 3}},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			x, err := gotorch.New(tc.vals, tc.sizes...)
			if err != nil {
				t.Fatal(err)
			}
			out, err := OneHot(x, tc.numClasses)
			if err != nil {
				t.Fatal(err)
			}
			if !slices.Equal(out.Shape(), tc.wantShape) {
				t.Fatalf("shape %v want %v", out.Shape(), tc.wantShape)
			}
			if !slices.Equal(out.Data(), tc.want) {
				t.Fatalf("data %v want %v", out.Data(), tc.want)
			}
		})
	}
	errCases := []struct {
		name string
		vals []int64
		nc   int
		msg  string
	}{
		{"too big", []int64{4}, 4, "Class values must be smaller than num_classes."},
		{"negative", []int64{-1}, 4, "Class values must be non-negative."},
		{"zero classes", []int64{1}, 0, "Class values must be smaller than num_classes."},
		{"empty infer", nil, -1, "Can not infer total number of classes from empty tensor."},
	}
	for _, tc := range errCases {
		t.Run(tc.name, func(t *testing.T) {
			x, _ := gotorch.New(tc.vals, len(tc.vals))
			_, err := OneHot(x, tc.nc)
			if err == nil || !strings.Contains(err.Error(), tc.msg) {
				t.Fatalf("err %v, want containing %q", err, tc.msg)
			}
		})
	}
}

// TestClipGradValuePin：逐元素钳制 + 负 clip（torch clamp min>max 时全落 max）
// + 无梯度参数跳过。
func TestClipGradValuePin(t *testing.T) {
	p, _ := gotorch.New([]float32{1, -2, 3, 0}, 2, 2)
	q, _ := gotorch.New([]float32{9, 9}, 2)
	if err := p.SetRequiresGrad(true); err != nil {
		t.Fatal(err)
	}
	p.Impl.Grad, _ = gotorch.New([]float32{1, -2, 3, 0}, 2, 2)
	if err := ClipGradValue[float32]([]*gotorch.Tensor[float32]{p, q}, 0.5); err != nil {
		t.Fatal(err)
	}
	if !closeF32(p.Impl.Grad.Data(), []float32{0.5, -0.5, 0.5, 0}, 0) {
		t.Fatalf("clipped %v", p.Impl.Grad.Data())
	}
	if q.Impl.Grad != nil {
		t.Fatal("nil-grad param must be skipped")
	}
	// torch 探针：clip=-1 → 全部落 -1
	p.Impl.Grad, _ = gotorch.New([]float32{1, 1, 1, 1}, 2, 2)
	if err := ClipGradValue[float32]([]*gotorch.Tensor[float32]{p}, -1.0); err != nil {
		t.Fatal(err)
	}
	if !closeF32(p.Impl.Grad.Data(), []float32{-1, -1, -1, -1}, 0) {
		t.Fatalf("neg clip %v", p.Impl.Grad.Data())
	}
}

// TestParametersVectorPin：p2v 展平值 + requires_grad/grad_fn + backward 每
// 参数 grad=1 + v2p 还原 + 长度不匹配报错（torch probe3/probe4）。
func TestParametersVectorPin(t *testing.T) {
	l, err := NewLinear[float32](2, 3, true)
	if err != nil {
		t.Fatal(err)
	}
	copy(l.weight.Data(), []float32{1, 2, 3, 4, 5, 6})
	copy(l.bias.Data(), []float32{0.1, 0.2, 0.3})
	params := []*gotorch.Tensor[float32]{l.weight, l.bias}
	vec, err := ParametersToVector[float32](params)
	if err != nil {
		t.Fatal(err)
	}
	if !slices.Equal(vec.Shape(), []int{9}) {
		t.Fatalf("vec shape %v", vec.Shape())
	}
	if !closeF32(vec.Data(),
		[]float32{1, 2, 3, 4, 5, 6, 0.1, 0.2, 0.3}, 1e-6) {
		t.Fatalf("vec %v", vec.Data())
	}
	if !vec.Impl.RequiresGrad || vec.Impl.GradFn == nil {
		t.Fatal("vec must carry grad (torch requires_grad/grad_fn)")
	}
	loss, err := vec.Sum()
	if err != nil {
		t.Fatal(err)
	}
	if err := loss.Backward(nil); err != nil {
		t.Fatal(err)
	}
	if !closeF32(l.weight.Grad().Data(), []float32{1, 1, 1, 1, 1, 1}, 0) {
		t.Fatalf("w.grad %v", l.weight.Grad().Data())
	}
	if !closeF32(l.bias.Grad().Data(), []float32{1, 1, 1}, 0) {
		t.Fatalf("b.grad %v", l.bias.Grad().Data())
	}
	// v2p：vec+1 → 参数整体 +1（torch probe3）
	shift, _ := gotorch.New([]float32{2, 3, 4, 5, 6, 7, 1.1, 1.2, 1.3}, 9)
	if err := VectorToParameters[float32](shift, params); err != nil {
		t.Fatal(err)
	}
	if !closeF32(l.weight.Data(), []float32{2, 3, 4, 5, 6, 7}, 1e-6) {
		t.Fatalf("w after v2p %v", l.weight.Data())
	}
	if !closeF32(l.bias.Data(), []float32{1.1, 1.2, 1.3}, 1e-6) {
		t.Fatalf("b after v2p %v", l.bias.Data())
	}
	short, _ := gotorch.New([]float32{1, 2, 3}, 3)
	if err := VectorToParameters[float32](short, params); err == nil {
		t.Fatal("size mismatch should error")
	}
	if _, err := ParametersToVector[float32](nil); err == nil {
		t.Fatal("empty params should error")
	}
}

// TestF16WeightNorm：Float16 实例化走 f32/f64 链（f16 顺带验证）——v/g 整数
// 钉值，参考值 f64 手算。
func TestF16WeightNorm(t *testing.T) {
	l, err := NewLinear[gotorch.Float16](2, 3, false)
	if err != nil {
		t.Fatal(err)
	}
	if err := WeightNorm[gotorch.Float16](l, "weight", 0); err != nil {
		t.Fatal(err)
	}
	g, v := l.params["weight_g"], l.params["weight_v"]
	for i, x := range []float32{1, 2, 3, 4, 5, 6} {
		v.Data()[i] = gotorch.F16(x)
	}
	for i, x := range []float32{1, 2, 3} {
		g.Data()[i] = gotorch.F16(x)
	}
	x, _ := gotorch.New([]gotorch.Float16{gotorch.F16(1), gotorch.F16(1)}, 1, 2)
	out, err := l.Forward(x)
	if err != nil {
		t.Fatal(err)
	}
	// f64 参考：w[i][j] = g[i]·v[i][j]/‖v[i]‖₂，out = Σⱼ w[i][j]
	want := make([]float64, 3)
	for i := range 3 {
		norm := math.Sqrt(float64((2*i+1)*(2*i+1) + (2*i+2)*(2*i+2)))
		for j := range 2 {
			want[i] += (float64(i) + 1) * float64(2*i+1+j) / norm
		}
	}
	for i := range 3 {
		got := float64(out.Data()[i].Float32())
		if math.Abs(got-want[i]) > 2e-2 {
			t.Fatalf("f16 out[%d]=%v want %v", i, got, want[i])
		}
	}
}
