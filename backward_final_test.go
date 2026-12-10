package gotorch

import (
	"testing"
)

// backward_final_test.go：W86 残余 backward 公式的 torch 逐位钉值对照。钉法
// 同前批：探针钉 aten 签名（torch 2.4.0+cu121 wrapper gotorch-py3，aten CPU
// 内核同源 2.12.1），期望值 = torch.autograd.grad / aten backward op 输出
// 写死在用例；同一公式双路对照（op 值 + autograd 值一致处只写一份）。

const bfTol = 1e-12

// bfCheck asserts got ≈ want within bfTol.
func bfCheck(t *testing.T, name string, got, want []float64) {
	t.Helper()
	if !approxF64(got, want, bfTol) {
		t.Fatalf("%s\n got %v\nwant %v", name, got, want)
	}
}

// bfLeaf builds an f64 tensor (default size [len(data)]).
func bfLeaf(t *testing.T, data []float64, size ...int) *Tensor[float64] {
	t.Helper()
	if len(size) == 0 {
		size = []int{len(data)}
	}
	x, err := New(append([]float64{}, data...), size...)
	if err != nil {
		t.Fatal(err)
	}
	return x
}

// ---------------------------------------------------------------------------
// 一、逐元素激活 backward
// ---------------------------------------------------------------------------

// TestGeluBackwardPins：torch aten::gelu_backward 双近似（探针 x=[-1.5,0,.5,2]，
// g=[1,-2,3,.25]；autograd F.gelu 双路同值）。
func TestGeluBackwardPins(t *testing.T) {
	grad := bfLeaf(t, []float64{1.0, -2.0, 3.0, 0.25})
	self := bfLeaf(t, []float64{-1.5, 0.0, 0.5, 2.0})
	o, err := GeluBackward(grad, self, "none")
	if err != nil {
		t.Fatal(err)
	}
	bfCheck(t, "gelu none", o.Data(), []float64{-0.1274691922299796, -1.0, 2.602485373968489, 0.27130795026954924})
	o, err = GeluBackward(grad, self, "tanh")
	if err != nil {
		t.Fatal(err)
	}
	bfCheck(t, "gelu tanh", o.Data(), []float64{-0.12771079315143308, -1.0, 2.6021097106039273, 0.27152481415590457})
	// 非法 approximate 报 torch 同文案错。
	if _, err := GeluBackward(grad, self, "bogus"); err == nil {
		t.Fatal("bogus approximate should error")
	}
}

// TestHardshrinkBackwardPins：边界 |x|=lambd 不传（torch 钉 1.0/0.5 双钉）。
func TestHardshrinkBackwardPins(t *testing.T) {
	grad := bfLeaf(t, []float64{1.0, -2.0, 3.0, 0.25, -1.0, 2.0})
	self := bfLeaf(t, []float64{-2.0, -1.0, -0.5, 0.5, 1.0, 2.0})
	o, err := HardshrinkBackward(grad, self, 1.0)
	if err != nil {
		t.Fatal(err)
	}
	// torch: aten::hardshrink_backward lambd=1.0
	bfCheck(t, "hardshrink 1.0", o.Data(), []float64{1.0, 0.0, 0.0, 0.0, 0.0, 2.0})
	o, _ = HardshrinkBackward(grad, self, 0.5)
	bfCheck(t, "hardshrink 0.5", o.Data(), []float64{1.0, -2.0, 0.0, 0.0, -1.0, 2.0})
	if _, err := HardshrinkBackward(grad, self, -1.0); err == nil {
		t.Fatal("negative lambd should error")
	}
}

// TestHardsigmoidBackwardPins：|x|<3 → g/6（torch 钉含 f32 精度尾巴）。
func TestHardsigmoidBackwardPins(t *testing.T) {
	grad := bfLeaf(t, []float64{1.0, -2.0, 3.0, 0.25, -1.0, 2.0})
	self := bfLeaf(t, []float64{-2.0, -1.0, -0.5, 0.5, 1.0, 2.0})
	o, err := HardsigmoidBackward(grad, self)
	if err != nil {
		t.Fatal(err)
	}
	// torch: aten::hardsigmoid_backward（f64 探针 σ' = 1/6 带）
	bfCheck(t, "hsig", o.Data(), []float64{0.16666666666666666, -0.3333333333333333, 0.5, 0.041666666666666664, -0.16666666666666666, 0.3333333333333333})
}

// TestLeakyReluBackwardPins：x<0 → g·slope（selfIsResult 探针只换散射源
// 判定，公式同为 slope 分支——torch 钉双形态同值）。
func TestLeakyReluBackwardPins(t *testing.T) {
	grad := bfLeaf(t, []float64{1.0, -2.0, 3.0, 0.25, -1.0, 2.0})
	self := bfLeaf(t, []float64{-2.0, -1.0, -0.5, 0.5, 1.0, 2.0})
	o, err := LeakyReluBackward(grad, self, 0.2, false)
	if err != nil {
		t.Fatal(err)
	}
	// torch: aten::leaky_relu_backward slope=0.2
	bfCheck(t, "leaky 0.2", o.Data(), []float64{0.2, -0.4, 0.6, 0.25, -1.0, 2.0})
	o, _ = LeakyReluBackward(grad, self, 5.0, false)
	bfCheck(t, "leaky 5", o.Data(), []float64{5.0, -10.0, 15.0, 0.25, -1.0, 2.0})
	// self_is_result=true：self 传输出（x<0 支 out/slope，探针钉）
	out := bfLeaf(t, []float64{-0.4, -0.2, -0.1, 0.1, 0.2, 0.4})
	o, _ = LeakyReluBackward(grad, out, 0.2, true)
	bfCheck(t, "leaky isResult", o.Data(), []float64{5.0, -10.0, 15.0, 0.25, -1.0, 2.0})
	// x=0 落直传支（探针钉 slope 不乘）
	z, _ := LeakyReluBackward(bfLeaf(t, []float64{1.0}), bfLeaf(t, []float64{0.0}), 0.2, false)
	bfCheck(t, "leaky x=0", z.Data(), []float64{1.0})
}

// TestMishBackwardPins：闭式导数（torch 钉 x=0 → 0.6·g）。
func TestMishBackwardPins(t *testing.T) {
	grad := bfLeaf(t, []float64{1.0, -2.0, 3.0, 0.25, -1.0, 2.0})
	self := bfLeaf(t, []float64{-2.0, -1.0, -0.5, 0.5, 1.0, 2.0})
	o, err := MishBackward(grad, self)
	if err != nil {
		t.Fatal(err)
	}
	// torch: aten::mish_backward
	bfCheck(t, "mish", o.Data(), []float64{-0.1083550924203939, -0.11843351175479003, 0.8685320337405368, 0.2216060938394318, -1.0490362200997922, 2.1386358685589792})
	z, _ := MishBackward(bfLeaf(t, []float64{1.0}), bfLeaf(t, []float64{0.0}))
	bfCheck(t, "mish x=0", z.Data(), []float64{0.6})
}

// TestSigmoidBackwardPins：第二参数吃正向 OUTPUT（探针钉——喂 self 时
// torch 结果不同），g·out·(1−out)。
func TestSigmoidBackwardPins(t *testing.T) {
	grad := bfLeaf(t, []float64{1.0, -2.0, 3.0, 0.25, -1.0, 2.0})
	self := bfLeaf(t, []float64{-2.0, -1.0, -0.5, 0.5, 1.0, 2.0})
	out, err := Sigmoid(self)
	if err != nil {
		t.Fatal(err)
	}
	o, err := SigmoidBackward(grad, out)
	if err != nil {
		t.Fatal(err)
	}
	// torch: aten::sigmoid_backward(grad, sigmoid(x))
	bfCheck(t, "sigmoid", o.Data(), []float64{0.1049935854035065, -0.3932238664829637, 0.7050111366047835, 0.058750928050398624, -0.19661193324148185, 0.20998717080701323})
}

// TestSiluBackwardPins：g·σ(x)·(1+x·(1−σ(x))).
func TestSiluBackwardPins(t *testing.T) {
	grad := bfLeaf(t, []float64{1.0, -2.0, 3.0, 0.25, -1.0, 2.0})
	self := bfLeaf(t, []float64{-2.0, -1.0, -0.5, 0.5, 1.0, 2.0})
	o, err := SiluBackward(grad, self)
	if err != nil {
		t.Fatal(err)
	}
	// torch: aten::silu_backward
	bfCheck(t, "silu", o.Data(), []float64{-0.09078424878489547, -0.1446589762570265, 0.7801164380920445, 0.18499029682566298, -0.9276705118714869, 2.181568497569791})
}

// TestSoftplusBackwardPins：β·x > threshold → g，否则 g·σ(β·x)（边界钉
// β·x = threshold 落 σ 支）。
func TestSoftplusBackwardPins(t *testing.T) {
	grad := bfLeaf(t, []float64{1.0, -2.0, 3.0, 0.25, -1.0, 2.0})
	self := bfLeaf(t, []float64{-2.0, -1.0, -0.5, 0.5, 1.0, 2.0})
	o, err := SoftplusBackward(grad, self, 1.0, 20.0)
	if err != nil {
		t.Fatal(err)
	}
	// torch: aten::softplus_backward beta=1 threshold=20
	bfCheck(t, "sp default", o.Data(), []float64{0.11920292202211755, -0.5378828427399902, 1.1326220063944363, 0.15561483280046365, -0.7310585786300049, 1.7615941559557649})
	x2 := bfLeaf(t, []float64{-3.0, -0.5, 2.0, 4.9, 5.0, 5.1, 8.0})
	o, _ = SoftplusBackward(bfLeaf(t, []float64{1, 1, 1, 1, 1, 1, 1}), x2, 2.0, 5.0)
	// torch: β=2 threshold=5；边界 β·x=5（x=2.5→σ(5)）
	bfCheck(t, "sp b2t5", o.Data(), []float64{0.0024726231566347748, 0.2689414213699951, 0.9820137900379085, 1.0, 1.0, 1.0, 1.0})
	e, _ := SoftplusBackward(bfLeaf(t, []float64{1.0}), bfLeaf(t, []float64{2.5}), 2.0, 5.0)
	bfCheck(t, "sp boundary", e.Data(), []float64{0.9933071490757153})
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
// 三、index / scatter / select 族
// ---------------------------------------------------------------------------

// TestGatherBackwardPins：散射 + 越界报错（torch 钉 [1,2,3]x[4,5,6] 例）。
func TestGatherBackwardPins(t *testing.T) {
	self := bfLeaf(t, []float64{1, 2, 3, 4, 5, 6}, 2, 3)
	grad := bfLeaf(t, []float64{1.0, -2.0, 3.0, 0.25, -1.0, 2.0}, 2, 3)
	idxT, err := New([]int64{0, 0, 2, 1, 1, 1}, 2, 3)
	if err != nil {
		t.Fatal(err)
	}
	o, err := GatherBackward(grad, self, 1, idxT, false)
	if err != nil {
		t.Fatal(err)
	}
	// torch: aten::gather_backward
	bfCheck(t, "gather", o.Data(), []float64{-1.0, 0.0, 3.0, 0.0, 1.25, 0.0})
	bad, _ := New([]int64{0, 3, 2, 1, 1, 1}, 2, 3)
	if _, err := GatherBackward(grad, self, 1, bad, false); err == nil {
		t.Fatal("out-of-range index should error")
	}
}

// TestGatherBackwardSparsePins：sparse_grad=true → 行散射（torch COO→dense
// 探针同 dense 值）。
func TestGatherBackwardSparsePins(t *testing.T) {
	self := bfLeaf(t, []float64{1, 2, 3, 4, 5, 6}, 2, 3)
	grad := bfLeaf(t, []float64{1.0, -2.0, 3.0, 0.25, -1.0, 2.0}, 2, 3)
	idxT, _ := New([]int64{0, 0, 2, 1, 1, 1}, 2, 3)
	o, err := GatherBackward(grad, self, 1, idxT, true)
	if err != nil {
		t.Fatal(err)
	}
	// torch: gather_backward(sparse_grad=True).to_dense()
	bfCheck(t, "gather sparse", o.Data(), []float64{-1.0, 0.0, 3.0, 0.0, 1.25, 0.0})
}

// TestIndexSelectBackwardPins：重复 index 累加（torch 钉）。
func TestIndexSelectBackwardPins(t *testing.T) {
	grad := bfLeaf(t, []float64{1.0, -2.0, 3.0, 0.25, -1.0, 2.0}, 2, 3)
	idxT, _ := New([]int64{1, 1, 0}, 3)
	o, err := IndexSelectBackward(grad, []int{2, 3}, 1, idxT)
	if err != nil {
		t.Fatal(err)
	}
	// torch: aten::index_select_backward
	bfCheck(t, "idxsel", o.Data(), []float64{3.0, -1.0, 0.0, 2.0, -0.75, 0.0})
	badIdx, _ := New([]int64{5}, 1)
	if _, err := IndexSelectBackward(grad, []int{2, 3}, 1, badIdx); err == nil {
		t.Fatal("out-of-range index should error")
	}
}

// TestSelectSliceUnfoldDiagBackwardPins：select/slice/unfold/diagonal 四件套
// torch 钉值。
func TestSelectSliceUnfoldDiagBackwardPins(t *testing.T) {
	t.Run("select", func(t *testing.T) {
		g := bfLeaf(t, []float64{1.0, -4.0}, 2)
		o, err := SelectBackward(g, []int{2, 3}, 1, 2)
		if err != nil {
			t.Fatal(err)
		}
		// torch: aten::select_backward
		bfCheck(t, "select", o.Data(), []float64{0.0, 0.0, 1.0, 0.0, 0.0, -4.0})
		o, _ = SelectBackward(g, []int{2, 3}, 1, -1)
		bfCheck(t, "select neg", o.Data(), []float64{0.0, 0.0, 1.0, 0.0, 0.0, -4.0})
	})
	t.Run("slice", func(t *testing.T) {
		g := bfLeaf(t, []float64{1.0, -2.0, 3.0}, 3)
		o, err := SliceBackward(g, []int{8}, 0, 1, 7, 2)
		if err != nil {
			t.Fatal(err)
		}
		// torch: aten::slice_backward step=2
		bfCheck(t, "slice", o.Data(), []float64{0.0, 1.0, 0.0, -2.0, 0.0, 3.0, 0.0, 0.0})
		o, _ = SliceBackward(bfLeaf(t, []float64{1.0, -2.0, 3.0, 0.5}, 4), []int{8}, 0, -5, -1, 1)
		// torch: 负 start/end 折叠
		bfCheck(t, "slice neg", o.Data(), []float64{0.0, 0.0, 0.0, 1.0, -2.0, 3.0, 0.5, 0.0})
		empty, _ := SliceBackward(bfLeaf(t, nil, 0), []int{4}, 0, 3, 1, 1)
		bfCheck(t, "slice empty", empty.Data(), []float64{0.0, 0.0, 0.0, 0.0})
	})
	t.Run("unfold", func(t *testing.T) {
		g := bfLeaf(t, []float64{1.0, -2.0, 3.0, 0.25, -1.0, 2.0, -1.0, 0.5, -0.25}, 3, 3)
		o, err := UnfoldBackward(g, []int{5}, 0, 3, 1)
		if err != nil {
			t.Fatal(err)
		}
		// torch: aten::unfold_backward 重叠窗口累加
		bfCheck(t, "unfold", o.Data(), []float64{1.0, -1.75, 1.0, 2.5, -0.25})
	})
	t.Run("diagonal", func(t *testing.T) {
		g := bfLeaf(t, []float64{1.0, -2.0, 3.0}, 3)
		o, err := DiagonalBackward(g, []int{3, 4}, 1, 0, 1)
		if err != nil {
			t.Fatal(err)
		}
		// torch: aten::diagonal_backward offset=1
		bfCheck(t, "diag off1", o.Data(), []float64{0.0, 1.0, 0.0, 0.0, 0.0, 0.0, -2.0, 0.0, 0.0, 0.0, 0.0, 3.0})
		g2 := bfLeaf(t, []float64{5.0}, 1)
		o, _ = DiagonalBackward(g2, []int{3, 4}, -2, 0, 1)
		// torch: offset=-2 只落 (2,0)
		bfCheck(t, "diag off-2", o.Data(), []float64{0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 5.0, 0.0, 0.0, 0.0})
	})
}

// TestMaskedSelectBackwardPins：散射到选中位（torch 钉）。
func TestMaskedSelectBackwardPins(t *testing.T) {
	input := bfLeaf(t, []float64{0, 1, 2, 3, 4, 5}, 6)
	maskT, _ := New([]bool{true, false, true, false, true, false}, 6)
	grad := bfLeaf(t, []float64{1.0, -2.0, 3.0}, 3)
	o, err := MaskedSelectBackward(grad, input, maskT)
	if err != nil {
		t.Fatal(err)
	}
	// torch: aten::masked_select_backward
	bfCheck(t, "masksel", o.Data(), []float64{1.0, 0.0, -2.0, 0.0, 3.0, 0.0})
	short := bfLeaf(t, []float64{1.0, -2.0}, 2)
	if _, err := MaskedSelectBackward(short, input, maskT); err == nil {
		t.Fatal("grad length mismatch should error")
	}
}

// TestMaskedScatterBackwardPins：直传置零双钉（torch B/D 例）。
func TestMaskedScatterBackwardPins(t *testing.T) {
	maskT, _ := New([]bool{false, true, false, true, false, true}, 6)
	g6 := bfLeaf(t, []float64{1, 2, 3, 4, 5, 6}, 6)
	o6, err := MaskedScatterBackward(g6, maskT, []int{6})
	if err != nil {
		t.Fatal(err)
	}
	// torch: masked_scatter_backward(g=[1..6], m=[F,T,F,T,F,T], sizes=[6]) →
	// masked 位直传，其余零（探针 D 钉 [2,4,6,0,0,0]）。
	bfCheck(t, "masksca", o6.Data(), []float64{2.0, 4.0, 6.0, 0.0, 0.0, 0.0})
	m3, _ := New([]bool{false, true, false}, 3)
	g3 := bfLeaf(t, []float64{7.0, 8.0, 9.0}, 3)
	o3, err := MaskedScatterBackward(g3, m3, []int{3})
	if err != nil {
		t.Fatal(err)
	}
	// torch: 探针 B 钉 [8,0,0]
	bfCheck(t, "masksca B", o3.Data(), []float64{8.0, 0.0, 0.0})
	if _, err := MaskedScatterBackward(bfLeaf(t, []float64{1, 2}, 2), m3, []int{3}); err == nil {
		t.Fatal("numel mismatch should error")
	}
}

// TestEmbeddingBackwardMapPins：EmbeddingBackward == embedding_dense_backward
// （torch 钉 [0,2,2,1] 例）。
func TestEmbeddingBackwardMapPins(t *testing.T) {
	grad := bfLeaf(t, []float64{0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11}, 4, 3)
	idxT, _ := New([]int64{0, 2, 2, 1}, 4)
	o, err := EmbeddingBackward(grad, idxT, 3, -1)
	if err != nil {
		t.Fatal(err)
	}
	// torch: F.embedding autograd + aten::embedding_dense_backward 双钉
	bfCheck(t, "emb", o.Data(), []float64{0.0, 1.0, 2.0, 9.0, 10.0, 11.0, 9.0, 11.0, 13.0})
}

// ---------------------------------------------------------------------------
// 四、cum 族
// ---------------------------------------------------------------------------

// TestCumprodBackwardPins：无零 O(n) 恒等式与含零 O(n²) 余因子双路（torch 钉）。
func TestCumprodBackwardPins(t *testing.T) {
	t.Run("noZero", func(t *testing.T) {
		input := bfLeaf(t, []float64{1, 2, 3, 4}, 4)
		grad := bfLeaf(t, []float64{1.0, -2.0, 3.0, 0.5}, 4)
		out, err := CumProd(input, 0)
		if err != nil {
			t.Fatal(err)
		}
		o, err := CumprodBackward(grad, input, 0, out)
		if err != nil {
			t.Fatal(err)
		}
		// torch: aten::cumprod_backward
		bfCheck(t, "cumprod", o.Data(), []float64{27.0, 13.0, 10.0, 3.0})
	})
	t.Run("withZero", func(t *testing.T) {
		input := bfLeaf(t, []float64{1, 2, 0, 4, -1}, 5)
		grad := bfLeaf(t, []float64{1.0, -2.0, 3.0, 0.5, -1.0}, 5)
		out, err := CumProd(input, 0)
		if err != nil {
			t.Fatal(err)
		}
		o, err := CumprodBackward(grad, input, 0, out)
		if err != nil {
			t.Fatal(err)
		}
		// torch: 含零余因子路径
		bfCheck(t, "cumprod zero", o.Data(), []float64{-3.0, -2.0, 18.0, 0.0, 0.0})
	})
	t.Run("zeroAtZero", func(t *testing.T) {
		input := bfLeaf(t, []float64{0, 2, 3}, 3)
		grad := bfLeaf(t, []float64{1, 1, 1}, 3)
		out, err := CumProd(input, 0)
		if err != nil {
			t.Fatal(err)
		}
		o, err := CumprodBackward(grad, input, 0, out)
		if err != nil {
			t.Fatal(err)
		}
		// torch: x0=0 时 dx0 = prod(后缀)
		bfCheck(t, "cumprod zero@0", o.Data(), []float64{9.0, 0.0, 0.0})
	})
}

// TestCummaxminBackwardPins：cummax/cummin 双向同核（无并列输入隔离散射）。
func TestCummaxminBackwardPins(t *testing.T) {
	input := bfLeaf(t, []float64{1, 3, 2, 4, 0.5}, 5)
	grad := bfLeaf(t, []float64{1.0, -2.0, 3.0, 0.5, -1.0}, 5)
	_, idxMax, err := CumMax(input, 0)
	if err != nil {
		t.Fatal(err)
	}
	o, err := CummaxminBackward(grad, input, idxMax, 0)
	if err != nil {
		t.Fatal(err)
	}
	// torch: cummax autograd（indices=[0,1,1,3,3]，无并列；pos3 收 g3+g4）
	bfCheck(t, "cummax", o.Data(), []float64{1.0, 1.0, 0.0, -0.5, 0.0})
	_, idxMin, err := CumMin(input, 0)
	if err != nil {
		t.Fatal(err)
	}
	o, err = CummaxminBackward(grad, input, idxMin, 0)
	if err != nil {
		t.Fatal(err)
	}
	// torch: cummin autograd（indices=[0,0,0,0,4]；pos0 收 g0..g3=2.5）
	bfCheck(t, "cummin", o.Data(), []float64{2.5, 0.0, 0.0, 0.0, -1.0})
	if _, err := CummaxminBackward(grad, input, idxMax, 5); err == nil {
		t.Fatal("bad dim should error")
	}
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
