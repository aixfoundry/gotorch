package gotorch

// backward_pool_test.go：W83 pool/conv/upsample backward 公式算子的 torch
// 逐位钉值对照。来源：/home/pana/.local/share/gotorch-pylibs/gotorch-py3
// （wrapper 声明 torch 2.12.1；本 worktree 实测解析 torch 2.4.0+cu121，
// aten CPU 内核同源，钉值逐位一致）。钉法：
//  1. 探针钉 aten 签名（torch.ops.aten.*._schemas）；
//  2. 期望值 = torch.autograd.grad / aten backward op 输出，写死在用例；
//  3. .grad_input 同核双行勾选：avg/max pool 的 *_backward 与前向图
//     Backward(seed) 双路对照（同核）。

import (
	"slices"
	"testing"
)

const poolBwdTol = 1e-9

// approxPool checks got vs want within tol.
func approxPool(t *testing.T, name string, got *Tensor[float64], want []float64) {
	t.Helper()
	if got == nil {
		t.Fatalf("%s: nil grad", name)
	}
	if !approxF64(got.Data(), want, poolBwdTol) {
		t.Fatalf("%s: got %v want %v", name, got.Data(), want)
	}
}

// approxConv checks conv grads within convTol (graph replay accumulates in
// a different order than aten's fused kernels).
func approxConv(t *testing.T, name string, got *Tensor[float64], want []float64) {
	t.Helper()
	if got == nil {
		t.Fatalf("%s: nil grad", name)
	}
	if !approxF64(got.Data(), want, convTol) {
		t.Fatalf("%s: got %v want %v", name, got.Data(), want)
	}
}

func seedFrom[T DType](t *testing.T, data []T, sizes ...int) *Tensor[T] {
	t.Helper()
	g, err := tensorFrom(data, sizes)
	if err != nil {
		t.Fatal(err)
	}
	return g
}

func TestAvgPool2dBackwardPins(t *testing.T) {
	self, _ := New([]float64{
		0, 1, 2, 3, 4, 5,
		6, 7, 8, 9, 10, 11,
		12, 13, 14, 15, 16, 17,
		18, 19, 20, 21, 22, 23,
	}, 1, 1, 4, 6)
	grad := seedFrom(t, []float64{0, 0.25, 0.5, 0.75, 1.0, 1.25}, 1, 1, 2, 3)

	t.Run("cip", func(t *testing.T) {
		// torch: aten::avg_pool2d_backward(g, x, (2,2), (2,2), (0,0), False, True, None)
		got, err := AvgPool2dBackward(grad, self, []int{2, 2}, []int{2, 2}, 0, 1, false, true, nil)
		if err != nil {
			t.Fatal(err)
		}
		approxPool(t, "cip", got, []float64{
			0, 0, 0.0625, 0.0625, 0.125, 0.125,
			0, 0, 0.0625, 0.0625, 0.125, 0.125,
			0.1875, 0.1875, 0.25, 0.25, 0.3125, 0.3125,
			0.1875, 0.1875, 0.25, 0.25, 0.3125, 0.3125,
		})
	})
	t.Run("nocip", func(t *testing.T) {
		got, err := AvgPool2dBackward(grad, self, []int{2, 2}, []int{2, 2}, 0, 1, false, false, nil)
		if err != nil {
			t.Fatal(err)
		}
		approxPool(t, "nocip", got, []float64{
			0, 0, 0.0625, 0.0625, 0.125, 0.125,
			0, 0, 0.0625, 0.0625, 0.125, 0.125,
			0.1875, 0.1875, 0.25, 0.25, 0.3125, 0.3125,
			0.1875, 0.1875, 0.25, 0.25, 0.3125, 0.3125,
		})
	})
	t.Run("divisorOverride", func(t *testing.T) {
		// torch: F.avg_pool2d(x, 2, 2, 0, False, True, 3).backward(g)
		ovr := seedFrom(t, []int64{3}, 1)
		got, err := AvgPool2dBackward(grad, self, []int{2, 2}, []int{2, 2}, 0, 1, false, true, ovr)
		if err != nil {
			t.Fatal(err)
		}
		approxPool(t, "div3", got, []float64{
			0, 0, 1.0 / 12, 1.0 / 12, 1.0 / 6, 1.0 / 6,
			0, 0, 1.0 / 12, 1.0 / 12, 1.0 / 6, 1.0 / 6,
			0.25, 0.25, 1.0 / 3, 1.0 / 3, 5.0 / 12, 5.0 / 12,
			0.25, 0.25, 1.0 / 3, 1.0 / 3, 5.0 / 12, 5.0 / 12,
		})
	})
	t.Run("ceilPad", func(t *testing.T) {
		// x [1,1,5,6] k2 s2 p(1,1) ceil: out 3x4; torch pin both count modes
		self5, _ := New([]float64{
			0, 1, 2, 3, 4, 5,
			6, 7, 8, 9, 10, 11,
			12, 13, 14, 15, 16, 17,
			18, 19, 20, 21, 22, 23,
			24, 25, 26, 27, 28, 29,
		}, 1, 1, 5, 6)
		g5 := seedFrom(t, []float64{0, 0.0625, 0.125, 0.1875, 0.25, 0.3125, 0.375, 0.4375, 0.5, 0.5625, 0.625, 0.6875}, 1, 1, 3, 4)
		got, err := AvgPool2dBackward(g5, self5, []int{2, 2}, []int{2, 2}, 1, 1, true, true, nil)
		if err != nil {
			t.Fatal(err)
		}
		approxPool(t, "ceilpad_cip", got, []float64{
			0.0, 0.015625, 0.015625, 0.03125,
			0.03125, 0.046875, 0.0625, 0.078125,
			0.078125, 0.09375, 0.09375, 0.109375,
			0.0625, 0.078125, 0.078125, 0.09375,
			0.09375, 0.109375, 0.125, 0.140625,
			0.140625, 0.15625, 0.15625, 0.171875,
			0.125, 0.140625, 0.140625, 0.15625,
			0.15625, 0.171875,
		})
		got2, err := AvgPool2dBackward(g5, self5, []int{2, 2}, []int{2, 2}, 1, 1, true, false, nil)
		if err != nil {
			t.Fatal(err)
		}
		approxPool(t, "ceilpad_nocip", got2, []float64{
			0.0, 0.03125, 0.03125, 0.0625,
			0.0625, 0.1875, 0.125, 0.078125,
			0.078125, 0.09375, 0.09375, 0.21875,
			0.125, 0.078125, 0.078125, 0.09375,
			0.09375, 0.21875, 0.25, 0.140625,
			0.140625, 0.15625, 0.15625, 0.34375,
			0.25, 0.140625, 0.140625, 0.15625,
			0.15625, 0.34375,
		})
	})
	t.Run("sameCoreAsGraph", func(t *testing.T) {
		// .grad_input 同核勾选：AvgPool2d 前向图 Backward 与公式算子逐位一致
		x, _ := New([]float64{
			0, 1, 2, 3, 4, 5,
			6, 7, 8, 9, 10, 11,
			12, 13, 14, 15, 16, 17,
			18, 19, 20, 21, 22, 23,
		}, 1, 1, 4, 6)
		if err := x.SetRequiresGrad(true); err != nil {
			t.Fatal(err)
		}
		y, err := x.AvgPool2d([]int{2, 2}, []int{2, 2}, 0, 1, true)
		if err != nil {
			t.Fatal(err)
		}
		grad := seedFrom(t, []float64{0, 0.25, 0.5, 0.75, 1.0, 1.25}, 1, 1, 2, 3)
		if err := y.Backward(grad); err != nil {
			t.Fatal(err)
		}
		got, err := AvgPool2dBackward(grad, x, []int{2, 2}, []int{2, 2}, 0, 1, false, true, nil)
		if err != nil {
			t.Fatal(err)
		}
		if !slices.Equal(x.Grad().Data(), got.Data()) {
			t.Fatalf("same-core mismatch: graph %v vs formula %v", x.Grad().Data(), got.Data())
		}
	})
}

func TestAvgPool3dBackwardPin(t *testing.T) {
	self, _ := New(func() []float64 {
		d := make([]float64, 24)
		for i := range d {
			d[i] = float64(i)
		}
		return d
	}(), 1, 1, 2, 3, 4)
	grad := seedFrom(t, []float64{0, 1.0 / 6}, 1, 1, 1, 1, 2)
	got, err := AvgPool3dBackward(grad, self, []int{2, 2, 2}, []int{2, 2, 2}, 0, 1, false, true, nil)
	if err != nil {
		t.Fatal(err)
	}
	// torch: aten::avg_pool3d_backward(g, x, (2,2,2), (2,2,2), (0,0,0), False, True, None)
	want := make([]float64, 24)
	for _, i := range []int{2, 3, 6, 7, 14, 15, 18, 19} {
		want[i] = 1.0 / 48
	}
	approxPool(t, "avg3d", got, want)
}

func TestMaxPool2dBackwardPins(t *testing.T) {
	self, _ := New([]float64{0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11}, 1, 1, 3, 4)

	t.Run("plain", func(t *testing.T) {
		// indices from torch F.max_pool2d_with_indices(x, 2, 2): [[5,7]]
		idx := seedFrom(t, []int64{5, 7}, 1, 1, 1, 2)
		grad := seedFrom(t, []float64{0, 1}, 1, 1, 1, 2)
		got, err := MaxPool2dBackward(grad, self, []int{2, 2}, []int{2, 2}, 0, 1, false, idx)
		if err != nil {
			t.Fatal(err)
		}
		approxPool(t, "maxpool2d", got, []float64{0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0})
	})
	t.Run("pad", func(t *testing.T) {
		// torch: F.max_pool2d_with_indices(x, 2, 2, (1,1)) idx [[0,2,3],[8,10,11]]
		idx := seedFrom(t, []int64{0, 2, 3, 8, 10, 11}, 1, 1, 2, 3)
		grad := seedFrom(t, []float64{1, 1, 1, 1, 1, 1}, 1, 1, 2, 3)
		got, err := MaxPool2dBackward(grad, self, []int{2, 2}, []int{2, 2}, 1, 1, false, idx)
		if err != nil {
			t.Fatal(err)
		}
		approxPool(t, "maxpool2d_pad", got, []float64{1, 0, 1, 1, 0, 0, 0, 0, 1, 0, 1, 1})
	})
	t.Run("sameCoreAsGraph", func(t *testing.T) {
		x, _ := New([]float64{0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11}, 1, 1, 3, 4)
		if err := x.SetRequiresGrad(true); err != nil {
			t.Fatal(err)
		}
		y, idx, err := x.MaxPool2dWithIndices([]int{2, 2}, []int{2, 2}, 0, 1)
		if err != nil {
			t.Fatal(err)
		}
		grad := seedFrom(t, []float64{0, 1}, 1, 1, 1, 2)
		if err := y.Backward(grad); err != nil {
			t.Fatal(err)
		}
		got, err := MaxPool2dBackward(grad, x, []int{2, 2}, []int{2, 2}, 0, 1, false, idx)
		if err != nil {
			t.Fatal(err)
		}
		if !slices.Equal(x.Grad().Data(), got.Data()) {
			t.Fatalf("same-core mismatch")
		}
	})
}

func TestMaxPool3dBackwardPin(t *testing.T) {
	self, _ := New([]float64{0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15}, 1, 1, 2, 2, 4)
	// torch F.max_pool3d_with_indices(x, (2,2,2), (2,2,2)) → idx [13, 15] (torch pin)
	idx := seedFrom(t, []int64{13, 15}, 1, 1, 1, 1, 2)
	grad := seedFrom(t, []float64{5, 7}, 1, 1, 1, 1, 2)
	got, err := MaxPool3dBackward(grad, self, []int{2, 2, 2}, []int{2, 2, 2}, 0, 1, false, idx)
	if err != nil {
		t.Fatal(err)
	}
	want := make([]float64, 16)
	want[13], want[15] = 5, 7
	approxPool(t, "maxpool3d", got, want)
}

func TestFractionalMaxPoolBackwardPins(t *testing.T) {
	t.Run("f2d", func(t *testing.T) {
		self, _ := New([]float64{0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11}, 1, 1, 3, 4)
		// torch: F.fractional_max_pool2d(x, 2, output_size=(1,2),
		// _random_samples=[[[0.2,0.7]]]) → idx [9, 11]
		idx := seedFrom(t, []int64{9, 11}, 1, 1, 1, 2)
		grad := seedFrom(t, []float64{3, 3}, 1, 1, 1, 2)
		got, err := FractionalMaxPool2dBackward(grad, self, []int{2, 2}, []int{1, 2}, idx)
		if err != nil {
			t.Fatal(err)
		}
		want := make([]float64, 12)
		want[9], want[11] = 3, 3
		approxPool(t, "fracpool2d", got, want)
	})
	t.Run("f2dOverlapAccum", func(t *testing.T) {
		self, _ := New([]float64{0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11}, 1, 1, 3, 4)
		// torch: samples [[0.05,0.05]] out (2,2) → idx [5,7,9,11]; overlapping
		// windows accumulate (torch pin [0,.25,0,.5,0,.75] pattern)
		idx := seedFrom(t, []int64{5, 7, 9, 11}, 1, 1, 2, 2)
		grad := seedFrom(t, []float64{0.25, 0.5, 0.75, 1.0}, 1, 1, 2, 2)
		got, err := FractionalMaxPool2dBackward(grad, self, []int{2, 2}, []int{2, 2}, idx)
		if err != nil {
			t.Fatal(err)
		}
		want := make([]float64, 12)
		want[5], want[7], want[9], want[11] = 0.25, 0.5, 0.75, 1.0
		approxPool(t, "fracpool2d_overlap", got, want)
	})
	t.Run("f3d", func(t *testing.T) {
		// torch 2.12.1: x [1,1,2,4,4] k(1,2,2) out (1,2,2) samples
		// [[[0.00426352, 0.10556936, 0.28584248]]] → idx [21,23,29,31]
		data := make([]float64, 32)
		for i := range data {
			data[i] = float64(i)
		}
		self, _ := New(data, 1, 1, 2, 4, 4)
		idx := seedFrom(t, []int64{21, 23, 29, 31}, 1, 1, 1, 2, 2)
		grad := seedFrom(t, []float64{3, 3, 3, 3}, 1, 1, 1, 2, 2)
		got, err := FractionalMaxPool3dBackward(grad, self, []int{1, 2, 2}, []int{1, 2, 2}, idx)
		if err != nil {
			t.Fatal(err)
		}
		want := make([]float64, 32)
		want[21], want[23], want[29], want[31] = 3, 3, 3, 3
		approxPool(t, "fracpool3d", got, want)
	})
}

func TestAdaptivePoolBackwardPins(t *testing.T) {
	t.Run("avg2d", func(t *testing.T) {
		self, _ := New([]float64{0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11}, 1, 1, 3, 4)
		grad := seedFrom(t, []float64{0, 0.125, 0.25, 0.375, 0.5, 0.625}, 1, 1, 2, 3)
		got, err := AdaptiveAvgPool2dBackward(grad, self)
		if err != nil {
			t.Fatal(err)
		}
		// torch: aten::_adaptive_avg_pool2d_backward
		approxPool(t, "adapt_avg2d", got, []float64{
			0, 0.03125, 0.09375, 0.0625,
			0.09375, 0.25, 0.375, 0.21875,
			0.09375, 0.21875, 0.28125, 0.15625,
		})
	})
	t.Run("avg2dUpsample", func(t *testing.T) {
		// torch: F.adaptive_avg_pool2d(arange(4).view(1,1,2,2), (3,3)).backward(g/9)
		self, _ := New([]float64{0, 1, 2, 3}, 1, 1, 2, 2)
		grad := seedFrom(t, []float64{0, 1.0 / 9, 2.0 / 9, 3.0 / 9, 4.0 / 9, 5.0 / 9, 6.0 / 9, 7.0 / 9, 8.0 / 9}, 1, 1, 3, 3)
		got, err := AdaptiveAvgPool2dBackward(grad, self)
		if err != nil {
			t.Fatal(err)
		}
		approxPool(t, "adapt_avg2d_up", got, []float64{1.0 / 3, 2.0 / 3, 4.0 / 3, 5.0 / 3})
	})
	t.Run("max2d", func(t *testing.T) {
		self, _ := New([]float64{0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11}, 1, 1, 3, 4)
		idx := seedFrom(t, []int64{5, 6, 7, 9, 10, 11}, 1, 1, 2, 3)
		grad := seedFrom(t, []float64{1, 1, 1, 1, 1, 1}, 1, 1, 2, 3)
		got, err := AdaptiveMaxPool2dBackward(grad, self, idx)
		if err != nil {
			t.Fatal(err)
		}
		approxPool(t, "adapt_max2d", got, []float64{0, 0, 0, 0, 0, 1, 1, 1, 0, 1, 1, 1})
	})
	t.Run("max2dUpsample", func(t *testing.T) {
		// torch: F.adaptive_max_pool2d_with_indices(arange(4).view(1,1,2,2),(3,3))
		// idx [[0,1,1],[2,3,3],[2,3,3]] (torch pin)
		self, _ := New([]float64{0, 1, 2, 3}, 1, 1, 2, 2)
		idx := seedFrom(t, []int64{0, 1, 1, 2, 3, 3, 2, 3, 3}, 1, 1, 3, 3)
		grad := seedFrom(t, []float64{1, 1, 1, 1, 1, 1, 1, 1, 1}, 1, 1, 3, 3)
		got, err := AdaptiveMaxPool2dBackward(grad, self, idx)
		if err != nil {
			t.Fatal(err)
		}
		approxPool(t, "adapt_max2d_up", got, []float64{1, 2, 2, 4})
	})
	t.Run("avg3d", func(t *testing.T) {
		data := make([]float64, 24)
		for i := range data {
			data[i] = float64(i)
		}
		self, _ := New(data, 1, 1, 2, 3, 4)
		grad := seedFrom(t, []float64{0, 0.125, 0.25, 0.375}, 1, 1, 1, 2, 2)
		got, err := AdaptiveAvgPool3dBackward(grad, self)
		if err != nil {
			t.Fatal(err)
		}
		// torch: aten::_adaptive_avg_pool3d_backward
		want := []float64{
			0, 0, 0.015625, 0.015625, 0.03125, 0.03125, 0.0625, 0.0625,
			0.03125, 0.03125, 0.046875, 0.046875,
			0, 0, 0.015625, 0.015625, 0.03125, 0.03125, 0.0625, 0.0625,
			0.03125, 0.03125, 0.046875, 0.046875,
		}
		approxPool(t, "adapt_avg3d", got, want)
	})
	t.Run("max3d", func(t *testing.T) {
		data := make([]float64, 24)
		for i := range data {
			data[i] = float64(i)
		}
		self, _ := New(data, 1, 1, 2, 3, 4)
		// torch: F.adaptive_max_pool3d_with_indices(x, (1,2,2)) idx [17,19,21,23]
		idx := seedFrom(t, []int64{17, 19, 21, 23}, 1, 1, 1, 2, 2)
		grad := seedFrom(t, []float64{1, 1, 1, 1}, 1, 1, 1, 2, 2)
		got, err := AdaptiveMaxPool3dBackward(grad, self, idx)
		if err != nil {
			t.Fatal(err)
		}
		want := make([]float64, 24)
		want[17], want[19], want[21], want[23] = 1, 1, 1, 1
		approxPool(t, "adapt_max3d", got, want)
	})
	t.Run("max2dSameCoreAsGraph", func(t *testing.T) {
		x, _ := New([]float64{0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11}, 1, 1, 3, 4)
		if err := x.SetRequiresGrad(true); err != nil {
			t.Fatal(err)
		}
		y, err := x.AdaptiveMaxPool2d(2, 3)
		if err != nil {
			t.Fatal(err)
		}
		grad := seedFrom(t, []float64{1, 1, 1, 1, 1, 1}, 1, 1, 2, 3)
		if err := y.Backward(grad); err != nil {
			t.Fatal(err)
		}
		idx := seedFrom(t, []int64{5, 6, 7, 9, 10, 11}, 1, 1, 2, 3)
		got, err := AdaptiveMaxPool2dBackward(grad, x, idx)
		if err != nil {
			t.Fatal(err)
		}
		if !slices.Equal(x.Grad().Data(), got.Data()) {
			t.Fatalf("same-core mismatch")
		}
	})
}

func TestConvolutionBackwardPins(t *testing.T) {
	t.Run("conv1d", func(t *testing.T) {
		// torch: aten::convolution_backward(g, x, w, [3], (2,), (1,), (1,), False, [0], 1, [T,T,T])
		self, _ := New([]float64{
			-1.605276295, 0.232485706, 2.239870066,
			0.847293822, 1.200644258, -0.401550326,
			-1.426019663, 0.903931721, 0.855715574,
			0.688880944, 0.884985699, 1.770643014,
		}, 1, 2, 6)
		weight, _ := New([]float64{
			0.139428761, -0.095753270, -0.046507917,
			0.176935536, 0.633320501, 0.248509756,
			-0.177995208, -1.270025306, 1.200779521,
			0.713147099, 0.583146407, -0.534567632,
			-0.857926070, -1.293641928, -0.230586538,
			-0.313900585, 2.517750984, 1.728121602,
		}, 3, 2, 3)
		grad := seedFrom(t, []float64{
			1.253498031, 0.513013273, -0.044010947,
			-0.085604826, -0.405359210, -1.436564936,
			0.159882508, 0.559039984, -0.785274655,
		}, 1, 3, 3)
		gx, gw, gb, err := ConvolutionBackward(grad, self, weight, []int{3}, []int{2}, []int{1}, []int{1}, false, []int{0}, 1, [3]bool{true, true, true})
		if err != nil {
			t.Fatal(err)
		}
		approxConv(t, "conv1_gx", gx, []float64{
			-0.218136955, -0.533891033, -0.257503805,
			0.283759571, 2.844552233, -1.541877134,
			1.146490197, 0.259771030, 1.496041525,
			0.524498745, -2.842726750, -0.600046128,
		})
		approxConv(t, "conv1_gw", gw, []float64{
			0.081978050, -0.915969092, 0.743765961,
			0.433410668, -1.387468451, 1.408554024,
			-1.311432817, -2.495336004, 0.213492865,
			-1.356039258, -1.496137448, -2.900268822,
			-0.535389558, 0.052685820, 0.826168816,
			-0.035626771, -0.444573220, -0.860806220,
		})
		approxConv(t, "conv1_gb", gb, []float64{1.722500357, -1.927528973, -0.066352163})
	})
	t.Run("conv2dMask", func(t *testing.T) {
		// torch pin: mask [F,F,T] returns only gb; masked slots nil
		self, _ := New([]float64{
			0.887036500, -1.551966420, 0.153940123, 1.515176978,
			-2.058569002, 1.265489132, -0.979254815, -0.903919059,
			0.714095385, 0.471552561, 0.307997070, -1.854498169,
			1.303761425, 0.036421892, -0.310818639, 1.426027689,
			-0.634202145, -1.546581254, -0.465110620, 0.713793022,
			0.700198654, -1.185667677, 0.514959552, 0.357788326,
			-0.794489087, 0.051466034, 0.970855048, 0.031561940,
			-0.167734459, 0.052039711, 0.781511868, 0.470998056,
		}, 1, 2, 4, 4)
		weight, _ := New([]float64{
			0.633320501, 0.248509756, -0.177995208, -1.270025306,
			1.200779521, 0.713147099, -0.213947970, -1.750971520,
			-0.857926070, -1.293641928, -0.230586538, -0.313900585,
			2.517750984, 1.728121602, 0.750770132, -0.402136679,
		}, 2, 2, 2, 2)
		grad := seedFrom(t, []float64{
			0.454477909, -0.481226093, -0.599479460,
			-1.083054634, 0.034582008, -0.508948768,
			-0.497283980, 0.379762454, 0.562745183,
			0.388634308, -0.303225385, -1.078979912,
			-0.929866326, 0.552536506, 0.371330772,
			-0.249428206, -0.531487684, 0.026332750,
		}, 1, 2, 3, 3)
		gx, gw, gb, err := ConvolutionBackward(grad, self, weight, []int{2}, []int{2}, []int{1}, []int{1}, false, []int{0, 0}, 1, [3]bool{false, false, true})
		if err != nil {
			t.Fatal(err)
		}
		if gx != nil || gw != nil {
			t.Fatal("masked slots must be nil")
		}
		approxConv(t, "k2_gb", gb, []float64{-1.738425382, -1.754153177})
	})
	t.Run("conv2dFull", func(t *testing.T) {
		// same case, mask [T,T,T]: check gx/gw against torch aten pin
		self, _ := New([]float64{
			0.887036500, -1.551966420, 0.153940123, 1.515176978,
			-2.058569002, 1.265489132, -0.979254815, -0.903919059,
			0.714095385, 0.471552561, 0.307997070, -1.854498169,
			1.303761425, 0.036421892, -0.310818639, 1.426027689,
			-0.634202145, -1.546581254, -0.465110620, 0.713793022,
			0.700198654, -1.185667677, 0.514959552, 0.357788326,
			-0.794489087, 0.051466034, 0.970855048, 0.031561940,
			-0.167734459, 0.052039711, 0.781511868, 0.470998056,
		}, 1, 2, 4, 4)
		weight, _ := New([]float64{
			0.633320501, 0.248509756, -0.177995208, -1.270025306,
			1.200779521, 0.713147099, -0.213947970, -1.750971520,
			-0.857926070, -1.293641928, -0.230586538, -0.313900585,
			2.517750984, 1.728121602, 0.750770132, -0.402136679,
		}, 2, 2, 2, 2)
		grad := seedFrom(t, []float64{
			0.454477909, -0.481226093, -0.599479460,
			-1.083054634, 0.034582008, -0.508948768,
			-0.497283980, 0.379762454, 0.562745183,
			0.388634308, -0.303225385, -1.078979912,
			-0.929866326, 0.552536506, 0.371330772,
			-0.249428206, -0.531487684, 0.026332750,
		}, 1, 2, 3, 3)
		gx, gw, gb, err := ConvolutionBackward(grad, self, weight, nil, []int{2}, []int{1}, []int{1}, false, []int{0, 0}, 1, [3]bool{true, true, true})
		if err != nil {
			t.Fatal(err)
		}
		if gb != nil {
			t.Fatal("bias_sizes nil → gb nil")
		}
		approxConv(t, "k2_gx", gx, []float64{
			-0.699190982, 0.155575630, 0.706351942, 0.355502713,
			0.933764424, -0.452133979, -0.706190425, -0.640902039,
			1.667392377, -0.133562912, -0.217361558, 0.004966565,
			0.199090865, 0.696488487, 0.781929427, 0.333806509,
			-0.952061984, -0.124695217, 0.964551232, -0.681808477,
			-2.379299356, 1.432674699, 0.979512330, 0.323783158,
			2.270331175, 0.407429155, -0.282747306, 0.387672608,
			-0.785678899, -0.882142662, -0.647648855, 0.742032198,
		})
		approxConv(t, "k2_gw", gw, []float64{
			1.320133527, 1.429301179, 0.798681053, -0.433694668,
			0.061715919, -0.360344537, 0.302067387, 0.829641706,
			0.381769425, 1.213121366, -1.592332138, -0.195779363,
			-0.537522652, -0.740083426, -0.261048854, 1.169762139,
		})
	})
	t.Run("convG2", func(t *testing.T) {
		// groups=2 torch pin
		self, _ := New([]float64{
			-1.264145934, 1.724322273, -0.554327178,
			-0.505507831, 0.763875760, 0.375661403,
			-0.941467376, 0.627126086, 1.636685510,
			1.230877420, -0.306285286, -0.305106747,
			0.053292259, -0.042801720, -0.097815090,
			-0.083427960, -1.795259595, -0.926697147,
		}, 1, 2, 3, 3)
		weight, _ := New([]float64{
			0.842747950, -0.604077553, -0.607320827, 1.232667634,
			0.194745022, -1.192220058, -0.069383445, 0.469751406,
		}, 2, 1, 2, 2)
		grad := seedFrom(t, []float64{
			-0.371950878, -1.418039766,
			-0.901082366, 0.831792670,
			-0.482846094, 0.059374371,
			0.138796534, -0.155923302,
		}, 1, 2, 2, 2)
		gx, gw, _, err := ConvolutionBackward(grad, self, weight, nil, []int{1}, []int{0}, []int{1}, false, []int{0, 0}, 2, [3]bool{true, true, false})
		if err != nil {
			t.Fatal(err)
		}
		approxConv(t, "kg_gx", gx, []float64{
			-0.313460840, -0.970362930, 0.856605992,
			-0.533491802, 1.648028473, -2.250439004,
			0.547246088, -1.615900080, 1.025323902,
			-0.094031873, 0.587221661, -0.070787316,
			0.060531459, -0.426778528, 0.213786082,
			-0.009630182, 0.076018363, -0.073245190,
		})
		approxConv(t, "kg_gw", gw, []float64{
			-0.884066913, -0.231147778, 0.474796410, -0.020536314,
			-0.598439284, 0.139084054, 0.240070008, -0.089823196,
		})
	})
	t.Run("convT2d", func(t *testing.T) {
		// transposed conv2d s2 p0 op0 torch pin
		self, _ := New([]float64{
			1.993563852, -0.265208176, 1.718216683,
			-1.293602817, -0.762404216, 0.445520748,
			-1.325486162, -1.110518243, -0.794054908,
		}, 1, 1, 3, 3)
		weight, _ := New([]float64{-0.089815192, 1.231987890, 0.975839396, -0.532577680}, 1, 1, 2, 2)
		grad := seedFrom(t, []float64{
			-1.086475813, -0.314370214, 0.392537816, 0.728291779,
			-0.185554795, -0.562514411, 1.098582416, -2.449983281,
			0.568681619, -1.100477975, -0.287366889, -1.867047561,
			-0.095634574, 2.187598882, 0.403362604, 0.216942301,
			-0.794490155, 0.483498398, -1.151290347, 0.136562833,
			-0.054099784, -1.924045261, 1.836588012, 0.023561979,
			0.608083989, 1.995147014, -0.886818490, -1.689962416,
			0.533883098, 0.147624647, 0.750139269, -0.076191821,
			-0.197170704, -0.841422570, 0.679802753, -0.880214908,
		}, 1, 1, 6, 6)
		gx, gw, _, err := ConvolutionBackward(grad, self, weight, nil, []int{2, 2}, []int{0, 0}, []int{1, 1}, true, []int{0, 0}, 1, [3]bool{true, true, false})
		if err != nil {
			t.Fatal(err)
		}
		approxConv(t, "kt_gx", gx, []float64{
			2.087128151, 2.003022727, 0.037578625,
			1.507479974, 1.202953059, 2.446687809,
			3.175975293, -1.746647517, 1.266082086,
		})
		approxConv(t, "kt_gw", gw, []float64{-3.371771830, -5.451288650, 2.579174731, -4.765249827})
	})
	t.Run("convT2dOpDil", func(t *testing.T) {
		// transposed s2 p1 op1 d2 torch pin
		self, _ := New([]float64{-0.822694415, -0.904887047, -2.595886313, -0.243629158}, 1, 1, 2, 2)
		weight, _ := New([]float64{0.238002099, -0.585087864, -0.525101901, 1.280599800}, 1, 1, 2, 2)
		grad := seedFrom(t, []float64{
			0.272857497, -0.521119930, 0.972925178, -1.053391034,
			-0.650112440, -0.672955081, -0.092425723, -1.526285492,
			-0.790402608, -0.509541003, 1.574306709, -0.477149768,
			0.561405038, -1.064844510, -0.842332347, 1.639769250,
		}, 1, 1, 4, 4)
		gx, gw, _, err := ConvolutionBackward(grad, self, weight, nil, []int{2, 2}, []int{1, 1}, []int{2, 2}, true, []int{1, 1}, 1, [3]bool{true, true, false})
		if err != nil {
			t.Fatal(err)
		}
		approxConv(t, "kt2_gx", gx, []float64{-0.861786142, -1.601190904, -0.969901816, 3.391886448})
		approxConv(t, "kt2_gw", gw, []float64{0.163951480, 2.118762533, 0.868375507, 4.299472044})
	})
	t.Run("conv3d", func(t *testing.T) {
		// conv3d p1 torch pin
		self, _ := New([]float64{
			0.887036500, -1.551966420, 0.153940123,
			1.515176978, -2.058569002, 1.265489132,
			-0.979254815, -0.903919059, 0.714095385,
			0.471552561, -0.105846650, 2.542304741,
			0.534305584, -0.046507917, 0.176935536,
			0.633320501, 0.248509756, -0.177995208,
			-0.053961049, -0.328241474, -1.035896382,
			0.583146407, -0.534567632, -0.857926070,
			-1.293641928, -0.230586538, 0.771624060,
		}, 1, 1, 3, 3, 3)
		weight, _ := New([]float64{
			-0.610042623, -0.150778678, 0.318427511, 0.771624060,
			-0.468910193, -0.107692207, 1.845390544, -2.277477871,
		}, 1, 1, 2, 2, 2)
		grad := seedFrom(t, []float64{
			-0.481226093, 0.092025001, 0.360470756, 0.033258878,
			-0.088916735, -1.904948686, -0.601760794, 0.701116453,
			-0.183142100, -1.585960782, 0.204218291, 1.147101662,
			-1.442697143, 0.380842148, 0.753037804, -0.137106752,
			0.886888800, -0.599479460, -1.083054634, 0.034582008,
			-0.508948768, -0.497283980, 0.379762454, 0.562745183,
			0.438349430, -0.303225385, -1.078979912, -0.929866326,
			0.552536506, 0.371330772, -0.249428206, -0.531487684,
			-0.122948996, -1.264145934, 1.724322273, -1.557721248,
			0.440381655, 2.502787719, -1.960010631, -1.829242125,
			-0.080840418, -0.979225882, 1.373152573, 1.388722611,
			0.438969431, -1.207691936, 1.145226044, -0.839575984,
			0.490252452, 0.907637246, -0.560039108, -0.554327178,
			-0.505507831, 0.763875760, 0.375661403, -0.941467376,
			1.065560926, -0.309450225, -1.550622956, -0.306285286,
			-0.305106747, 0.053292259, -0.042801720, -0.097815090,
		}, 1, 1, 4, 4, 4)
		gx, gw, _, err := ConvolutionBackward(grad, self, weight, nil, []int{1, 1, 1}, []int{1, 1, 1}, []int{1, 1, 1}, false, []int{0, 0, 0}, 1, [3]bool{true, true, false})
		if err != nil {
			t.Fatal(err)
		}
		approxConv(t, "k3_gx", gx, []float64{
			3.042186371, -0.021194310, -2.248802032,
			-2.981651595, 3.744184566, 3.306622835,
			-2.600981136, 3.113352440, 0.868119089,
			-4.928768596, -0.365929217, 4.471626592,
			2.082739139, 2.989017692, -2.423288908,
			-1.495159591, -2.058467426, 2.858734327,
			-2.996307393, 6.888327872, -5.823840909,
			3.964827209, -8.153808543, 0.699878923,
			-0.366748424, 3.642754187, -1.522137889,
		})
		approxConv(t, "k3_gw", gw, []float64{
			-3.224165745, -3.920065488, -0.937661731, 1.777294829,
			-1.466686028, 10.036681314, 7.610184071, 2.836431129,
		})
	})
	t.Run("convSameCoreAsGraph", func(t *testing.T) {
		// .grad_input 同核：Conv2d 图 Backward 与公式算子 gx/gw 逐位一致
		self, _ := New([]float64{
			1, 2, 3, 4,
			5, 6, 7, 8,
			9, 10, 11, 12,
			13, 14, 15, 16,
		}, 1, 1, 4, 4)
		weight, _ := New([]float64{1, 0, 0, 1}, 1, 1, 2, 2)
		x := self
		if err := x.SetRequiresGrad(true); err != nil {
			t.Fatal(err)
		}
		wl := weight.Clone()
		if err := wl.SetRequiresGrad(true); err != nil {
			t.Fatal(err)
		}
		y, err := x.Conv2d(wl, nil, []int{1}, []int{0}, []int{1}, 1)
		if err != nil {
			t.Fatal(err)
		}
		grad, _ := Ones[float64](y.Shape()...)
		if err := y.Backward(grad); err != nil {
			t.Fatal(err)
		}
		gx, gw, _, err := ConvolutionBackward(grad, self, weight, nil, []int{1}, []int{0}, []int{1}, false, []int{0, 0}, 1, [3]bool{true, true, false})
		if err != nil {
			t.Fatal(err)
		}
		if !approxF64(x.Grad().Data(), gx.Data(), 1e-12) || !approxF64(wl.Grad().Data(), gw.Data(), 1e-12) {
			t.Fatalf("same-core mismatch gx %v vs %v", x.Grad().Data(), gx.Data())
		}
	})
}

func TestConvTBCBackwardPin(t *testing.T) {
	// torch F.conv_tbc autograd (== aten::conv_tbc_backward op, verified): T=6 B=2 C=3,
	// w [3,3,3], pad=1, grad = arange(36)/36
	self, _ := New([]float64{
		0.887036500, -1.551966420, 0.153940123,
		1.515176978, -2.058569002, 1.265489132,
		-0.979254815, -0.903919059, -1.312013358,
		-1.023705793, 0.850295033, -0.105846650,
		2.542304741, 0.534305584, -0.046507917,
		0.176935536, 0.580892459, -0.563253919,
		0.227103982, -0.053961049, -0.328241474,
		-1.035896382, 0.583146407, -0.534567632,
		0.227103982, -0.053961049, -0.328241474,
		-1.035896382, 0.583146407, -0.534567632,
		1.509592133, 1.095878023, 1.434654790,
		0.884125775, -0.129843308, 0.560628244,
	}, 6, 2, 3)
	weight, _ := New([]float64{
		1.509592133, 1.095878023, 1.434654790,
		0.884125775, -0.129843308, 0.560628244,
		-0.829623049, -0.739745561, 1.237553027,
		-1.352471408, -0.123077743, 0.886888800,
		-0.599479460, -1.083054634, 0.034582008,
		-0.508948768, -0.497283980, 0.379762454,
		0.562745183, 0.438349430, -0.303225385,
		-1.078979912, -0.929866326, 0.552536506,
		0.371330772, -0.249428206, -0.531487684,
	}, 3, 3, 3)
	bias, _ := New([]float64{1.595388007, 0.108098930, 1.775311789}, 3)
	g := make([]float64, 36)
	for i := range g {
		g[i] = float64(i) / 36
	}
	grad := seedFrom(t, g, 6, 2, 3)
	gx, gw, gb, err := ConvTBCBackward(grad, self, weight, bias, 1)
	if err != nil {
		t.Fatal(err)
	}
	approxConv(t, "tb_gx", gx, []float64{
		0.829351032, 0.218527412, 0.000186331,
		1.116973081, 0.190773964, -0.079670825,
		1.399925649, 0.167887368, -0.195983636,
		1.745703468, 0.018774776, -0.309972886,
		2.091481286, -0.130337816, -0.423962136,
		2.437259105, -0.279450408, -0.537951385,
		2.783036923, -0.428563001, -0.651940635,
		3.128814742, -0.577675593, -0.765929884,
		3.474592561, -0.726788185, -0.879919134,
		3.820370379, -0.875900777, -0.993908384,
		0.015879152, -2.367463336, -0.824286508,
		0.024979891, -2.626151820, -0.910624459,
	})
	approxConv(t, "tb_gw", gw, []float64{
		-0.237801921, -0.196110023, -0.154418124,
		0.776655755, 0.735250458, 0.693845161,
		-1.874538596, -1.939366673, -2.004194751,
		1.580488759, 1.688672821, 1.796856884,
		1.819296190, 1.804725191, 1.790154191,
		0.223884753, 0.214481204, 0.205077655,
		1.205488548, 1.246944458, 1.288400369,
		1.476513699, 1.562235350, 1.647957001,
		0.411420163, 0.362588023, 0.313755884,
	})
	approxConv(t, "tb_gb", gb, []float64{5.5, 5.833333333, 6.166666667})
}

func TestUpsampleNearestBackwardPins(t *testing.T) {
	t.Run("n1d", func(t *testing.T) {
		self, _ := New([]float64{0, 1, 2, 3, 4, 5}, 1, 2, 3)
		grad := seedFrom(t, []float64{0, 1.0 / 12, 2.0 / 12, 3.0 / 12, 4.0 / 12, 5.0 / 12, 6.0 / 12, 7.0 / 12, 8.0 / 12, 9.0 / 12, 10.0 / 12, 11.0 / 12}, 1, 2, 6)
		got, err := UpsampleNearest1dBackward(grad, self, []int{6}, nil)
		if err != nil {
			t.Fatal(err)
		}
		// torch: aten::upsample_nearest1d_backward
		approxPool(t, "un1d", got, []float64{
			0.083333333, 0.416666667, 0.75,
			1.083333333, 1.416666667, 1.75,
		})
	})
	t.Run("n2d", func(t *testing.T) {
		self, _ := New([]float64{0, 1, 2, 3, 4, 5}, 1, 1, 2, 3)
		grad := seedFrom(t, func() []float64 {
			d := make([]float64, 24)
			for i := range d {
				d[i] = float64(i) / 24
			}
			return d
		}(), 1, 1, 4, 6)
		got, err := UpsampleNearest2dBackward(grad, self, []int{4, 6}, nil, nil)
		if err != nil {
			t.Fatal(err)
		}
		// torch: aten::upsample_nearest2d_backward
		approxPool(t, "un2d", got, []float64{
			0.583333333, 0.916666667, 1.25,
			2.583333333, 2.916666667, 3.25,
		})
	})
	t.Run("n3d", func(t *testing.T) {
		self, _ := New([]float64{0, 1, 2, 3, 4, 5, 6, 7}, 1, 1, 2, 2, 2)
		grad := seedFrom(t, func() []float64 {
			d := make([]float64, 16)
			for i := range d {
				d[i] = float64(i) / 16
			}
			return d
		}(), 1, 1, 2, 2, 4)
		got, err := UpsampleNearest3dBackward(grad, self, []int{2, 2, 4}, nil, nil, nil)
		if err != nil {
			t.Fatal(err)
		}
		// torch: aten::upsample_nearest3d_backward
		approxPool(t, "un3d", got, []float64{
			0.0625, 0.3125, 0.5625, 0.8125,
			1.0625, 1.3125, 1.5625, 1.8125,
		})
	})
	t.Run("exactNonInteger", func(t *testing.T) {
		// 非整数倍 nearest vs exact 索引分化（探针钉 exact 索引）：
		// torch F.interpolate nearest / nearest-exact 3x4 → 5x7 backward
		self, _ := New([]float64{0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11}, 1, 1, 3, 4)
		grad := seedFrom(t, func() []float64 {
			d := make([]float64, 35)
			for i := range d {
				d[i] = float64(i) / 35
			}
			return d
		}(), 1, 1, 5, 7)
		gn, err := UpsampleNearest2dBackward(grad, self, []int{5, 7}, nil, nil)
		if err != nil {
			t.Fatal(err)
		}
		approxPool(t, "nearest57", gn, []float64{
			0.457142857, 0.685714286, 0.914285714, 0.542857143,
			2.057142857, 2.285714286, 2.514285714, 1.342857143,
			1.628571429, 1.742857143, 1.857142857, 0.971428571,
		})
		ge, err := UpsampleNearestExact2dBackward(grad, self, []int{5, 7}, nil, nil)
		if err != nil {
			t.Fatal(err)
		}
		approxPool(t, "exact57", ge, []float64{
			0.457142857, 0.314285714, 0.8, 1.028571429,
			0.828571429, 0.457142857, 1.0, 1.114285714,
			2.857142857, 1.514285714, 3.2, 3.428571429,
		})
	})
	t.Run("exact1d", func(t *testing.T) {
		// torch: F.interpolate nearest-exact 1d 4→6 backward
		self, _ := New([]float64{0, 1, 2, 3}, 1, 1, 4)
		grad := seedFrom(t, []float64{0, 1.0 / 6, 2.0 / 6, 3.0 / 6, 4.0 / 6, 5.0 / 6}, 1, 1, 6)
		got, err := UpsampleNearestExact1dBackward(grad, self, []int{6}, nil)
		if err != nil {
			t.Fatal(err)
		}
		approxPool(t, "e1d46", got, []float64{0, 0.5, 0.5, 1.5})
	})
	t.Run("sameCoreAsGraph", func(t *testing.T) {
		x, _ := New([]float64{0, 1, 2, 3, 4, 5}, 1, 1, 2, 3)
		if err := x.SetRequiresGrad(true); err != nil {
			t.Fatal(err)
		}
		y, err := x.UpsampleNearest2d(4, 6)
		if err != nil {
			t.Fatal(err)
		}
		grad := seedFrom(t, func() []float64 {
			d := make([]float64, 24)
			for i := range d {
				d[i] = float64(i) / 24
			}
			return d
		}(), 1, 1, 4, 6)
		if err := y.Backward(grad); err != nil {
			t.Fatal(err)
		}
		got, err := UpsampleNearest2dBackward(grad, x, []int{4, 6}, nil, nil)
		if err != nil {
			t.Fatal(err)
		}
		if !slices.Equal(x.Grad().Data(), got.Data()) {
			t.Fatalf("same-core mismatch")
		}
	})
}

func TestUpsampleAABackwardPins(t *testing.T) {
	t.Run("bilAAUp", func(t *testing.T) {
		// torch: F.interpolate(x, (3,4), bilinear, antialias=True).backward(g)
		self, _ := New([]float64{0, 1, 2, 3, 4, 5}, 1, 1, 2, 3)
		grad := seedFrom(t, func() []float64 {
			d := make([]float64, 12)
			for i := range d {
				d[i] = float64(i) / 8
			}
			return d
		}(), 1, 1, 3, 4)
		got, err := UpsampleBilinear2dAABackward(grad, self, []int{3, 4}, false, nil, nil)
		if err != nil {
			t.Fatal(err)
		}
		approxPool(t, "aa_bil_up", got, []float64{0.4140625, 0.6640625, 1.046875, 1.7890625, 1.9140625, 2.421875})
	})
	t.Run("bilAADown", func(t *testing.T) {
		// torch: F.interpolate(x, (2,3), bilinear, antialias=True).backward(g)
		self, _ := New([]float64{0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11}, 1, 1, 3, 4)
		grad := seedFrom(t, []float64{0, 0.125, 0.25, 0.375, 0.5, 0.625}, 1, 1, 2, 3)
		got, err := UpsampleBilinear2dAABackward(grad, self, []int{2, 3}, false, nil, nil)
		if err != nil {
			t.Fatal(err)
		}
		approxPool(t, "aa_bil_down", got, []float64{
			0, 0.0390625, 0.0859375, 0.109375,
			0.0984375, 0.159375, 0.215625, 0.2296875,
			0.1640625, 0.2265625, 0.2734375, 0.2734375,
		})
	})
	t.Run("bicAAUp", func(t *testing.T) {
		// torch: F.interpolate(x, (3,4), bicubic, antialias=True).backward(g)
		// keys cubic a=-0.5, per-axis normalized ATen window tables
		self, _ := New([]float64{0, 1, 2, 3, 4, 5}, 1, 1, 2, 3)
		grad := seedFrom(t, func() []float64 {
			d := make([]float64, 12)
			for i := range d {
				d[i] = float64(i) / 8
			}
			return d
		}(), 1, 1, 3, 4)
		got, err := UpsampleBicubic2dAABackward(grad, self, []int{3, 4}, false, nil, nil)
		if err != nil {
			t.Fatal(err)
		}
		approxPool(t, "aa_bic_up", got, []float64{
			0.293339274, 0.600140782, 0.968362049,
			1.826997420, 2.059140280, 2.502020195,
		})
	})
	t.Run("interArea", func(t *testing.T) {
		// torch: F.interpolate(x, (2,3), mode="area").backward — == adaptive avg pool backward
		self, _ := New([]float64{0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11}, 1, 1, 3, 4)
		grad := seedFrom(t, []float64{0, 0.125, 0.25, 0.375, 0.5, 0.625}, 1, 1, 2, 3)
		got, err := UpsampleInterArea2dBackward(grad, self, 2, 3)
		if err != nil {
			t.Fatal(err)
		}
		approxPool(t, "interarea", got, []float64{
			0, 0.03125, 0.09375, 0.0625,
			0.09375, 0.25, 0.375, 0.21875,
			0.09375, 0.21875, 0.28125, 0.15625,
		})
	})
	t.Run("sameCoreBilAA", func(t *testing.T) {
		// .grad_input 同核：UpsampleBilinear2dAA 图 Backward 与公式算子一致
		x, _ := New([]float64{0, 1, 2, 3, 4, 5}, 1, 1, 2, 3)
		if err := x.SetRequiresGrad(true); err != nil {
			t.Fatal(err)
		}
		y, err := x.UpsampleBilinear2dAA(3, 4, false)
		if err != nil {
			t.Fatal(err)
		}
		grad := seedFrom(t, func() []float64 {
			d := make([]float64, 12)
			for i := range d {
				d[i] = float64(i) / 8
			}
			return d
		}(), 1, 1, 3, 4)
		if err := y.Backward(grad); err != nil {
			t.Fatal(err)
		}
		got, err := UpsampleBilinear2dAABackward(grad, x, []int{3, 4}, false, nil, nil)
		if err != nil {
			t.Fatal(err)
		}
		if !approxF64(x.Grad().Data(), got.Data(), 1e-12) {
			t.Fatalf("same-core mismatch: graph %v vs formula %v", x.Grad().Data(), got.Data())
		}
	})
}

func TestGridSamplerBackwardPins(t *testing.T) {
	t.Run("gs2", func(t *testing.T) {
		// torch: aten::grid_sampler_2d_backward(g, x, grid, 0, {0,1,2}, ac, [T,T])
		self, _ := New([]float64{1, 2, 3, 4, 5, 6, 7, 8, 9}, 1, 1, 3, 3)
		grid, _ := New([]float64{
			-0.8, -0.6, 0.4, 0.5,
			0.9, -0.2, 0.2, 0.8,
		}, 1, 2, 2, 2)
		grad := seedFrom(t, []float64{1, 2, 3, 4}, 1, 1, 2, 2)
		cases := []struct {
			pm int
			ac bool
			gx []float64
			gg []float64
		}{
			{0, false,
				[]float64{0.72, 0, 0.585, 0.08, 0.2, 1.665, 0, 2.84, 1.86},
				[]float64{1.95, 3.6, 3.0, 9.0, -22.95, 8.775, 4.8, -49.8}},
			{0, true,
				[]float64{0.48, 0.18, 0.54, 0.32, 1.56, 2.72, 0, 3.16, 1.04},
				[]float64{1.0, 3.0, 2.0, 6.0, 3.0, 9.0, 4.0, 12.0}},
			{1, false,
				[]float64{0.9, 0, 0.9, 0.1, 0.2, 2.4, 0, 3.4, 2.1},
				[]float64{0, 4.5, 3.0, 9.0, 0, 13.5, 6.0, 0}},
			{1, true,
				[]float64{0.48, 0.18, 0.54, 0.32, 1.56, 2.72, 0, 3.16, 1.04},
				[]float64{1.0, 3.0, 2.0, 6.0, 3.0, 9.0, 4.0, 12.0}},
			{2, false,
				[]float64{0.9, 0, 0.9, 0.1, 0.2, 2.4, 0, 3.4, 2.1},
				[]float64{0, 4.5, 3.0, 9.0, 0, 13.5, 6.0, 0}},
			{2, true,
				[]float64{0.48, 0.18, 0.54, 0.32, 1.56, 2.72, 0, 3.16, 1.04},
				[]float64{1.0, 3.0, 2.0, 6.0, 3.0, 9.0, 4.0, 12.0}},
		}
		for _, c := range cases {
			gx, gg, err := GridSampler2dBackward(grad, self, grid, 0, c.pm, c.ac, [2]bool{true, true})
			if err != nil {
				t.Fatal(err)
			}
			approxPool(t, "gs2_gx", gx, c.gx)
			approxPool(t, "gs2_gg", gg, c.gg)
		}
	})
	t.Run("gs2Mask", func(t *testing.T) {
		// torch: output_mask [False, True] → gx None
		self, _ := New([]float64{1, 2, 3, 4, 5, 6, 7, 8, 9}, 1, 1, 3, 3)
		grid, _ := New([]float64{-0.8, -0.6, 0.4, 0.5, 0.9, -0.2, 0.2, 0.8}, 1, 2, 2, 2)
		grad := seedFrom(t, []float64{1, 2, 3, 4}, 1, 1, 2, 2)
		gx, gg, err := GridSampler2dBackward(grad, self, grid, 0, 0, false, [2]bool{false, true})
		if err != nil {
			t.Fatal(err)
		}
		if gx != nil {
			t.Fatal("masked gx must be nil")
		}
		approxPool(t, "gs2_mask_gg", gg, []float64{1.95, 3.6, 3.0, 9.0, -22.95, 8.775, 4.8, -49.8})
	})
	t.Run("gs3", func(t *testing.T) {
		// torch: aten::grid_sampler_3d_backward(1, x, grid, 0, pm, ac, [T,T])
		self, _ := New([]float64{1, 2, 3, 4, 5, 6, 7, 8}, 1, 1, 2, 2, 2)
		grid, _ := New([]float64{0.5, -0.3, 0.2}, 1, 1, 1, 1, 3)
		grad := seedFrom(t, []float64{1}, 1, 1, 1, 1, 1)
		cases := []struct {
			pm int
			ac bool
			gx []float64
			gg []float64
		}{
			{0, false, []float64{0, 0.24, 0, 0.06, 0, 0.56, 0, 0.14}, []float64{-5.2, 2.0, 4.0}},
			{0, true, []float64{0.065, 0.195, 0.035, 0.105, 0.0975, 0.2925, 0.0525, 0.1575}, []float64{0.5, 1.0, 2.0}},
			{1, false, []float64{0, 0.24, 0, 0.06, 0, 0.56, 0, 0.14}, []float64{0, 2.0, 4.0}},
			{2, false, []float64{0, 0.24, 0, 0.06, 0, 0.56, 0, 0.14}, []float64{0, 2.0, 4.0}},
		}
		for _, c := range cases {
			gx, gg, err := GridSampler3dBackward(grad, self, grid, 0, c.pm, c.ac, [2]bool{true, true})
			if err != nil {
				t.Fatal(err)
			}
			approxPool(t, "gs3_gx", gx, c.gx)
			approxPool(t, "gs3_gg", gg, c.gg)
		}
	})
}

// ---------------------------------------------------------------------------
// 二、线性插值上采样 backward
// ---------------------------------------------------------------------------

// TestUpsampleLinearFamilyBackwardPins：torch aten upsample_*_backward 钉值
// （非 AA；AA 版在 backward_pool_test.go）。
func TestUpsampleLinearFamilyBackwardPins(t *testing.T) {
	t.Run("linear1d", func(t *testing.T) {
		self := bfLeaf(t, []float64{1, 2, 4}, 1, 1, 3)
		grad := bfLeaf(t, []float64{1.0, -2.0, 3.0, 0.25, -1.0, 0.5, -0.5, 2.0}, 1, 1, 8)
		o, err := UpsampleLinear1dBackward(grad, self, []int{8}, false, nil)
		if err != nil {
			t.Fatal(err)
		}
		// torch: aten::upsample_linear1d_backward align_corners=False
		bfCheck(t, "ul1d acF", o.Data(), []float64{0.859375, 0.765625, 1.625})
		g5 := bfLeaf(t, []float64{1.0, -2.0, 3.0, 0.25, -1.0}, 1, 1, 5)
		o, _ = UpsampleLinear1dBackward(g5, self, []int{5}, true, nil)
		bfCheck(t, "ul1d acT", o.Data(), []float64{0.0, 2.125, -0.875})
		gS := bfLeaf(t, []float64{1.0, -2.0, 3.0, 0.25, -1.0, 0.5, -0.5, 2.0}, 1, 1, 8)
		o, _ = UpsampleLinear1dBackward(gS, bfLeaf(t, []float64{1, 2, 3, 4}, 1, 1, 4), nil, false, []float64{2.0})
		// torch: F.interpolate(scale_factor=2, linear) autograd
		bfCheck(t, "ul1d scales", o.Data(), []float64{0.25, 1.6875, -0.4375, 1.75})
	})
	t.Run("bilinear2d", func(t *testing.T) {
		self := bfLeaf(t, iotaRange(30), 1, 1, 5, 6)
		grad := bfLeaf(t, iotaRange(12), 1, 1, 3, 4)
		o, err := UpsampleBilinear2dBackward(grad, self, []int{3, 4}, true, nil, nil)
		if err != nil {
			t.Fatal(err)
		}
		// torch: aten::upsample_bilinear2d_backward align_corners=True 5x6→3x4
		bfCheck(t, "ub2d acT", o.Data(), []float64{
			0.0, 0.33333333333333326, 0.6666666666666667, 1.333333333333333,
			0.666666666666667, 3.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
			4.0, 1.6666666666666663, 3.333333333333334, 3.999999999999999,
			2.000000000000001, 7.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
			8.0, 2.999999999999999, 6.000000000000001, 6.666666666666665,
			3.333333333333335, 11.0,
		})
		self2 := bfLeaf(t, []float64{1, 2, 3, 4}, 1, 1, 2, 2)
		grad2 := bfLeaf(t, iotaRange(30), 1, 1, 5, 6)
		o, _ = UpsampleBilinear2dBackward(grad2, self2, []int{5, 6}, false, nil, nil)
		// torch: 2x2→5x6 align_corners=False
		bfCheck(t, "ub2d acF", o.Data(), []float64{47.933333333333316, 68.76666666666665, 148.73333333333332, 169.5666666666667})
	})
	t.Run("trilinear3d", func(t *testing.T) {
		self := bfLeaf(t, []float64{1, 2, 3, 4}, 1, 1, 1, 2, 2)
		grad := bfLeaf(t, iotaRange(40), 1, 1, 2, 4, 5)
		o, err := UpsampleTrilinear3dBackward(grad, self, []int{2, 4, 5}, false, nil, nil, nil)
		if err != nil {
			t.Fatal(err)
		}
		// torch: aten::upsample_trilinear3d_backward 1x1x2x2→2x4x5
		bfCheck(t, "ut3d", o.Data(), []float64{140.05, 162.45, 227.54999999999998, 249.95})
	})
	t.Run("bicubic2d", func(t *testing.T) {
		self := bfLeaf(t, iotaRange(30), 1, 1, 5, 6)
		grad := bfLeaf(t, iotaRange(48), 1, 1, 6, 8)
		o, err := UpsampleBicubic2dBackward(grad, self, []int{6, 8}, false, nil, nil)
		if err != nil {
			t.Fatal(err)
		}
		// torch: aten::upsample_bicubic2d_backward 5x6→6x8 a=-0.75
		bfCheck(t, "ubc2d", o.Data(), []float64{
			0.9588758680555639, 3.2002427842882044, 5.336314731174056, 7.477618747287341,
			9.73577287462024, 11.75645277235245, 16.29952437789352, 18.806073224103013,
			20.793824937608516, 22.934098985460075, 25.338459721318, 27.091907642505795,
			31.601571542245367, 34.34802020037614, 36.16408906159576, 38.27964387116608,
			40.804960462782105, 42.269307454427064, 47.64211697048608, 50.69264729817706,
			52.37947308575662, 54.519747133608185, 57.22503379539204, 58.43450023509834,
			63.01353624131943, 66.33192274305554, 67.872196621365, 70.01350063747829,
			72.86745283338757, 73.8111131456163,
		})
	})
	t.Run("errPath", func(t *testing.T) {
		self := bfLeaf(t, []float64{1, 2, 3, 4, 5, 6}, 1, 2, 3)
		grad := bfLeaf(t, iotaRange(6), 1, 2, 3)
		if _, err := UpsampleLinear1dBackward(grad, self, nil, false, nil); err == nil {
			t.Fatal("no output_size/scales should error")
		}
	})
}

// iotaRange builds 0..n-1.
func iotaRange(n int) []float64 {
	d := make([]float64, n)
	for i := range d {
		d[i] = float64(i)
	}
	return d
}

// ---------------------------------------------------------------------------
// 五、LinearBackward（linear_backward 薄壳）
// ---------------------------------------------------------------------------

// TestLinearBackwardPins：2-D / ND / 1-D 与 outputMask 槽位（autograd 钉值）。
func TestLinearBackwardPins(t *testing.T) {
	t.Run("2d", func(t *testing.T) {
		x := bfLeaf(t, []float64{0, 1, 2, 3, 4, 5}, 2, 3)
		w := bfLeaf(t, iotaRange(12), 4, 3)
		g := bfLeaf(t, iotaRange(8), 2, 4)
		gx, gw, gb, err := LinearBackward(x, g, w, [3]bool{true, true, true})
		if err != nil {
			t.Fatal(err)
		}
		// torch: F.linear autograd
		bfCheck(t, "lin2 gx", gx.Data(), []float64{42.0, 48.0, 54.0, 114.0, 136.0, 158.0})
		bfCheck(t, "lin2 gw", gw.Data(), []float64{12.0, 16.0, 20.0, 15.0, 21.0, 27.0, 18.0, 26.0, 34.0, 21.0, 31.0, 41.0})
		if gb == nil || !approxF64(gb.Data(), []float64{4.0, 6.0, 8.0, 10.0}, bfTol) {
			t.Fatalf("lin2 gb got %v", gb)
		}
		gx, gw, gb, _ = LinearBackward(x, g, w, [3]bool{true, false, false})
		if gw != nil || gb != nil {
			t.Fatal("masked slots must be nil")
		}
		if gx == nil {
			t.Fatal("gx nil")
		}
	})
	t.Run("nd", func(t *testing.T) {
		x := bfLeaf(t, iotaRange(12), 2, 2, 3)
		w := bfLeaf(t, iotaRange(12), 4, 3)
		g := bfLeaf(t, iotaRange(16), 2, 2, 4)
		gx, gw, gb, err := LinearBackward(x, g, w, [3]bool{true, true, true})
		if err != nil {
			t.Fatal(err)
		}
		// torch: F.linear ND autograd
		bfCheck(t, "lin3 gx", gx.Data(), []float64{42.0, 48.0, 54.0, 114.0, 136.0, 158.0, 186.0, 224.0, 262.0, 258.0, 312.0, 366.0})
		bfCheck(t, "lin3 gw", gw.Data(), []float64{168.0, 192.0, 216.0, 186.0, 214.0, 242.0, 204.0, 236.0, 268.0, 222.0, 258.0, 294.0})
		bfCheck(t, "lin3 gb", gb.Data(), []float64{24.0, 28.0, 32.0, 36.0})
	})
	t.Run("1d", func(t *testing.T) {
		x := bfLeaf(t, []float64{0, 1, 2}, 3)
		w := bfLeaf(t, iotaRange(12), 4, 3)
		g := bfLeaf(t, iotaRange(4), 4)
		gx, gw, gb, err := LinearBackward(x, g, w, [3]bool{true, true, true})
		if err != nil {
			t.Fatal(err)
		}
		// torch: F.linear 1-D autograd
		bfCheck(t, "lin1 gx", gx.Data(), []float64{42.0, 48.0, 54.0})
		bfCheck(t, "lin1 gw", gw.Data(), []float64{0.0, 0.0, 0.0, 0.0, 1.0, 2.0, 0.0, 2.0, 4.0, 0.0, 3.0, 6.0})
		if gb == nil || !slicesEqF64(gb.Data(), []float64{0.0, 1.0, 2.0, 3.0}) {
			t.Fatalf("lin1 gb got %v", gb)
		}
	})
}

// slicesEqF64 exact float equality helper.
func slicesEqF64(a, b []float64) bool {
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
