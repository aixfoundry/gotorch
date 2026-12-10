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
