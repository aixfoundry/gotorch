package functional

import (
	"slices"
	"testing"

	"github.com/aixfoundry/gotorch"
)

// functional_test.go：委托正确性冒烟——每族抽代表函数，断言 F 调用与
// root 直调在同一输入下逐位一致（shape + data）。全量数值已由 root 测试
// 钉值覆盖，此处只验证委托等价。采样类算子（dropout/gumbel）两调用前
// 分别 Seed 复位。

// eq 断言 F 与 root 两次调用的输出张量 shape 与 data 逐位一致。
func eq[T gotorch.DType](t *testing.T, name string, fa *gotorch.Tensor[T], fe error, ga *gotorch.Tensor[T], ge error) {
	t.Helper()
	if fe != nil || ge != nil {
		t.Fatalf("%s: err %v / %v", name, fe, ge)
	}
	if !slices.Equal(fa.Shape(), ga.Shape()) {
		t.Fatalf("%s: shape %v vs %v", name, fa.Shape(), ga.Shape())
	}
	if !slices.Equal(fa.Data(), ga.Data()) {
		t.Fatalf("%s: data differ", name)
	}
}

// eqIdx 同 eq，用于 (*Tensor[T], *Tensor[int64]) 双返回的 WithIndices 族。
func eqIdx[T gotorch.DType](t *testing.T, name string,
	fv *gotorch.Tensor[T], fi *gotorch.Tensor[int64], fe error,
	gv *gotorch.Tensor[T], gi *gotorch.Tensor[int64], ge error) {
	t.Helper()
	if fe != nil || ge != nil {
		t.Fatalf("%s: err %v / %v", name, fe, ge)
	}
	eq(t, name+".value", fv, nil, gv, nil)
	eq(t, name+".indices", fi, nil, gi, nil)
}

func TestDelegateActivations(t *testing.T) {
	x, err := gotorch.Arange[float64](-8, 8, 1)
	if err != nil {
		t.Fatal(err)
	}
	x, _ = gotorch.ViewCopy(x, 4, 4)

	fa, fe := Relu(x)
	ga, ge := gotorch.Relu(x)
	eq(t, "Relu", fa, fe, ga, ge)

	fa, fe = Gelu(x)
	ga, ge = gotorch.GELU(x)
	eq(t, "Gelu", fa, fe, ga, ge)

	fa, fe = Glu(x, 1)
	ga, ge = gotorch.GLU(x, 1)
	eq(t, "Glu", fa, fe, ga, ge)

	fa, fe = LeakyRelu(x, 0.1)
	ga, ge = gotorch.LeakyReLU(x, 0.1)
	eq(t, "LeakyRelu", fa, fe, ga, ge)

	fa, fe = Softmax(x, 1)
	ga, ge = gotorch.Softmax(x, 1)
	eq(t, "Softmax", fa, fe, ga, ge)

	// 原地：两份同值输入分别走 F 与 root，结果与输入本身均需一致。
	x1, _ := gotorch.Arange[float64](-8, 8, 1)
	x1, _ = gotorch.ViewCopy(x1, 4, 4)
	x2, _ := gotorch.Arange[float64](-8, 8, 1)
	x2, _ = gotorch.ViewCopy(x2, 4, 4)
	fa, fe = ReluInplace(x1)
	ga, ge = gotorch.ReluInplace(x2)
	eq(t, "ReluInplace(ret)", fa, fe, ga, ge)
	eq(t, "ReluInplace(in)", x1, nil, x2, nil)
}

func TestDelegateConv(t *testing.T) {
	x, _ := gotorch.Arange[float64](0, 16, 1)
	x, _ = gotorch.ViewCopy(x, 1, 1, 4, 4)
	w, _ := gotorch.Arange[float64](0, 9, 1)
	w, _ = gotorch.ViewCopy(w, 1, 1, 3, 3)

	fa, fe := Conv2d(x, w, nil, []int{1, 1}, []int{0, 0}, []int{1, 1}, 1)
	ga, ge := gotorch.Conv2d(x, w, nil, []int{1, 1}, []int{0, 0}, []int{1, 1}, 1)
	eq(t, "Conv2d", fa, fe, ga, ge)

	xs, _ := gotorch.Arange[float64](0, 4, 1)
	xs, _ = gotorch.ViewCopy(xs, 1, 1, 2, 2)
	ws, _ := gotorch.Arange[float64](0, 4, 1)
	ws, _ = gotorch.ViewCopy(ws, 1, 1, 2, 2)
	fa, fe = ConvTranspose2d(xs, ws, nil, []int{1, 1}, []int{0, 0}, []int{0, 0}, []int{1, 1}, 1)
	ga, ge = gotorch.ConvTranspose2d(xs, ws, nil, []int{1, 1}, []int{0, 0}, []int{0, 0}, []int{1, 1}, 1)
	eq(t, "ConvTranspose2d", fa, fe, ga, ge)

	fa, fe = Im2col(x, []int{2, 2}, []int{1, 1}, []int{0, 0}, []int{1, 1})
	ga, ge = gotorch.Im2col(x, []int{2, 2}, []int{1, 1}, []int{0, 0}, []int{1, 1})
	eq(t, "Im2col", fa, fe, ga, ge)

	outSize := []int{4, 4}
	kernSize := []int{2, 2}
	stride := []int{1, 1}
	pad := []int{0, 0}
	dil := []int{1, 1}
	fa, fe = Fold(fa, outSize, kernSize, stride, pad, dil)
	ga, ge = gotorch.Fold(ga, outSize, kernSize, stride, pad, dil)
	eq(t, "Fold", fa, fe, ga, ge)
}

func TestDelegatePool(t *testing.T) {
	x, _ := gotorch.Arange[float64](0, 16, 1)
	x, _ = gotorch.ViewCopy(x, 1, 1, 4, 4)

	fa, fe := MaxPool2d(x, []int{2, 2}, []int{2, 2}, 0, 1)
	ga, ge := gotorch.MaxPool2d(x, []int{2, 2}, []int{2, 2}, 0, 1)
	eq(t, "MaxPool2d", fa, fe, ga, ge)

	fa, fe = AvgPool2d(x, []int{2, 2}, []int{2, 2}, 0, 1, true)
	ga, ge = gotorch.AvgPool2d(x, []int{2, 2}, []int{2, 2}, 0, 1, true)
	eq(t, "AvgPool2d", fa, fe, ga, ge)

	fa, fe = AdaptiveAvgPool2d(x, 2, 2)
	ga, ge = gotorch.AdaptiveAvgPool2d(x, 2, 2)
	eq(t, "AdaptiveAvgPool2d", fa, fe, ga, ge)

	fv, fi, fe := MaxPool2dWithIndices(x, []int{2, 2}, []int{2, 2}, 0, 1)
	gv, gi, ge := gotorch.MaxPool2dWithIndices(x, []int{2, 2}, []int{2, 2}, 0, 1)
	eqIdx(t, "MaxPool2dWithIndices", fv, fi, fe, gv, gi, ge)
}

func TestDelegatePadding(t *testing.T) {
	x, _ := gotorch.Arange[float64](0, 16, 1)
	x, _ = gotorch.ViewCopy(x, 4, 4)

	fa, fe := ConstantPadNd(x, []int{1, 1, 1, 1}, 9)
	ga, ge := gotorch.ConstantPadNd(x, []int{1, 1, 1, 1}, 9)
	eq(t, "ConstantPadNd", fa, fe, ga, ge)

	fa, fe = FPad(x, []int{1, 1, 1, 1}, "reflect", 0)
	ga, ge = gotorch.FPad(x, []int{1, 1, 1, 1}, "reflect", 0)
	eq(t, "FPad", fa, fe, ga, ge)

	fa, fe = ReplicationPad2d(x, []int{1, 1, 1, 1})
	ga, ge = gotorch.ReplicationPad2d(x, []int{1, 1, 1, 1})
	eq(t, "ReplicationPad2d", fa, fe, ga, ge)

	fa, fe = ReflectionPad2d(x, []int{1, 1, 1, 1})
	ga, ge = gotorch.ReflectionPad2d(x, []int{1, 1, 1, 1})
	eq(t, "ReflectionPad2d", fa, fe, ga, ge)
}

func TestDelegateNorm(t *testing.T) {
	x, _ := gotorch.Arange[float64](0, 8, 1)
	x, _ = gotorch.ViewCopy(x, 2, 4)
	w, _ := gotorch.Ones[float64](4)

	fa, fe := LayerNorm(x, []int{4}, w, w, 1e-5)
	ga, ge := gotorch.LayerNorm(x, []int{4}, w, w, 1e-5)
	eq(t, "LayerNorm", fa, fe, ga, ge)

	fa, fe = GroupNorm(x, 2, w, w, 1e-5)
	ga, ge = gotorch.GroupNorm(x, 2, w, w, 1e-5)
	eq(t, "GroupNorm", fa, fe, ga, ge)

	fa, fe = Normalize(x, 2.0, 1, 1e-12)
	ga, ge = gotorch.Normalize(x, 2.0, 1, 1e-12)
	eq(t, "Normalize", fa, fe, ga, ge)

	eps := 1e-5
	fa, fe = RmsNorm(x, []int{4}, w, &eps)
	ga, ge = gotorch.RmsNorm(x, []int{4}, w, &eps)
	eq(t, "RmsNorm", fa, fe, ga, ge)

	x4, _ := gotorch.Arange[float64](0, 36, 1)
	x4, _ = gotorch.ViewCopy(x4, 1, 4, 3, 3)
	fa, fe = LocalResponseNorm(x4, 2, 0.0001, 0.75, 1.0)
	ga, ge = gotorch.LocalResponseNorm(x4, 2, 0.0001, 0.75, 1.0)
	eq(t, "LocalResponseNorm", fa, fe, ga, ge)

	fa, fe = InstanceNorm(x4, nil, nil, nil, nil, 0.1, 1e-5)
	ga, ge = gotorch.InstanceNorm(x4, nil, nil, nil, nil, 0.1, 1e-5)
	eq(t, "InstanceNorm", fa, fe, ga, ge)
}

func TestDelegateDropout(t *testing.T) {
	x, _ := gotorch.Arange[float64](0, 30, 1)
	x, _ = gotorch.ViewCopy(x, 3, 10)

	// train=false：确定性恒等缩放路径，无需复位 RNG。
	fa, fe := Dropout(x, 0.5, false)
	ga, ge := gotorch.Dropout(x, 0.5, false)
	eq(t, "Dropout(eval)", fa, fe, ga, ge)

	// train=true：两次调用各自 Seed 复位到同一流。
	gotorch.Seed(7)
	fa, fe = Dropout(x, 0.5, true)
	gotorch.Seed(7)
	ga, ge = gotorch.Dropout(x, 0.5, true)
	eq(t, "Dropout(train)", fa, fe, ga, ge)

	x2, _ := gotorch.Arange[float64](0, 40, 1)
	x2, _ = gotorch.ViewCopy(x2, 2, 4, 5)
	gotorch.Seed(9)
	fa, fe = Dropout2d(x2, 0.5)
	gotorch.Seed(9)
	ga, ge = gotorch.Dropout2d(x2, 0.5)
	eq(t, "Dropout2d", fa, fe, ga, ge)
}

func TestDelegateLoss(t *testing.T) {
	input, _ := gotorch.Arange[float64](0, 6, 1)
	input, _ = gotorch.ViewCopy(input, 2, 3)
	target, _ := gotorch.Ones[float64](2, 3)

	fa, fe := SmoothL1Loss(input, target, 1.0, gotorch.ReduceMean)
	ga, ge := gotorch.SmoothL1Loss(input, target, 1.0, gotorch.ReduceMean)
	eq(t, "SmoothL1Loss", fa, fe, ga, ge)

	tf, _ := gotorch.Arange[float64](0, 2, 1)
	fa, fe = NllLossNd(input, tf, nil, -100, gotorch.ReduceMean)
	ga, ge = gotorch.NllLossNd(input, tf, nil, -100, gotorch.ReduceMean)
	eq(t, "NllLossNd", fa, fe, ga, ge)

	tm, _ := gotorch.Ones[float64](2, 3)
	fa, fe = MultilabelMarginLoss(input, tm, gotorch.ReduceMean)
	ga, ge = gotorch.MultilabelMarginLoss(input, tm, gotorch.ReduceMean)
	eq(t, "MultilabelMarginLoss", fa, fe, ga, ge)
}

func TestDelegateLinearEmbeddingDistance(t *testing.T) {
	x, _ := gotorch.Arange[float64](0, 8, 1)
	x, _ = gotorch.ViewCopy(x, 2, 4)
	w, _ := gotorch.Arange[float64](0, 12, 1)
	w, _ = gotorch.ViewCopy(w, 3, 4)

	fa, fe := Linear(x, w, nil)
	ga, ge := gotorch.Linear(x, w, nil)
	eq(t, "Linear", fa, fe, ga, ge)

	x2, _ := gotorch.Ones[float64](2, 4)
	wb, _ := gotorch.Arange[float64](0, 48, 1)
	wb, _ = gotorch.ViewCopy(wb, 3, 4, 4)
	fa, fe = Bilinear(x, x2, wb, nil)
	ga, ge = gotorch.Bilinear(x, x2, wb, nil)
	eq(t, "Bilinear", fa, fe, ga, ge)

	ew, _ := gotorch.Arange[float64](0, 24, 1)
	ew, _ = gotorch.ViewCopy(ew, 6, 4)
	idx, _ := gotorch.Arange[int64](0, 6, 1)
	idx, _ = gotorch.ViewCopy(idx, 2, 3)
	fa, fe = Embedding(ew, idx)
	ga, ge = gotorch.Embedding(ew, idx)
	eq(t, "Embedding", fa, fe, ga, ge)

	oi, _ := gotorch.Arange[int64](0, 4, 1)
	fh, he := OneHot(oi, 6)
	gh, he2 := gotorch.OneHot(oi, 6)
	eq(t, "OneHot", fh, he, gh, he2)

	fa, fe = Cdist(x, x2, 2.0)
	ga, ge = gotorch.Cdist(x, x2, 2.0)
	eq(t, "Cdist", fa, fe, ga, ge)

	x3, _ := gotorch.Ones[float64](3, 4)
	fa, fe = Pdist(x3, 2.0)
	ga, ge = gotorch.Pdist(x3, 2.0)
	eq(t, "Pdist", fa, fe, ga, ge)

	bagIn, _ := gotorch.Arange[int64](0, 4, 1)
	offs, _ := gotorch.Arange[int64](0, 2, 1)
	fa, fe = EmbeddingBag(ew, bagIn, offs, gotorch.EmbeddingBagSum, nil, -1)
	ga, ge = gotorch.EmbeddingBag(ew, bagIn, offs, gotorch.EmbeddingBagSum, nil, -1)
	eq(t, "EmbeddingBag", fa, fe, ga, ge)

	// EmbeddingRenorm_ 原地：两份权重各自走 F 与 root。
	w1, _ := gotorch.Arange[float64](0, 24, 1)
	w1, _ = gotorch.ViewCopy(w1, 6, 4)
	w2, _ := gotorch.Arange[float64](0, 24, 1)
	w2, _ = gotorch.ViewCopy(w2, 6, 4)
	ri, _ := gotorch.Arange[int64](0, 4, 1)
	fa, fe = EmbeddingRenorm_(w1, ri, 1.0, 2.0)
	ga, ge = gotorch.EmbeddingRenorm_(w2, ri, 1.0, 2.0)
	eq(t, "EmbeddingRenorm_(ret)", fa, fe, ga, ge)
	eq(t, "EmbeddingRenorm_(in)", w1, nil, w2, nil)
}

func TestDelegateUpsampleGeometric(t *testing.T) {
	x, _ := gotorch.Arange[float64](0, 4, 1)
	x, _ = gotorch.ViewCopy(x, 1, 1, 2, 2)

	fa, fe := Interpolate(x, "nearest", []int{4, 4}, nil, false, false)
	ga, ge := gotorch.Interpolate(x, "nearest", []int{4, 4}, nil, false, false)
	eq(t, "Interpolate", fa, fe, ga, ge)

	fa, fe = UpsampleNearest2d(x, 4, 4)
	ga, ge = gotorch.UpsampleNearest2d(x, 4, 4)
	eq(t, "UpsampleNearest2d", fa, fe, ga, ge)

	fa, fe = UpsampleBilinear2dVec(x, []float64{2, 2}, false)
	ga, ge = gotorch.UpsampleBilinear2dVec(x, []float64{2, 2}, false)
	eq(t, "UpsampleBilinear2dVec", fa, fe, ga, ge)

	theta, _ := gotorch.Arange[float64](0, 6, 1)
	theta, _ = gotorch.ViewCopy(theta, 1, 2, 3)
	fa, fe = AffineGrid(theta, []int{3, 3}, false)
	ga, ge = gotorch.AffineGrid(theta, []int{3, 3}, false)
	eq(t, "AffineGrid", fa, fe, ga, ge)

	x3, _ := gotorch.Arange[float64](0, 9, 1)
	x3, _ = gotorch.ViewCopy(x3, 1, 1, 3, 3)
	grid, _ := gotorch.Arange[float64](0, 8, 1)
	grid, _ = gotorch.ViewCopy(grid, 1, 2, 2, 2)
	grid, _ = grid.MulS(0.25)
	grid, _ = grid.SubS(0.875)
	fa, fe = GridSample(x3, grid, "zeros", false)
	ga, ge = gotorch.GridSample(x3, grid, "zeros", false)
	eq(t, "GridSample", fa, fe, ga, ge)

	cs, _ := gotorch.Arange[float64](0, 24, 1)
	cs, _ = gotorch.ViewCopy(cs, 1, 6, 2, 2)
	fa, fe = ChannelShuffle(cs, 3)
	ga, ge = gotorch.ChannelShuffle(cs, 3)
	eq(t, "ChannelShuffle", fa, fe, ga, ge)

	logits, _ := gotorch.Arange[float64](0, 8, 1)
	logits, _ = gotorch.ViewCopy(logits, 2, 4)
	gotorch.Seed(3)
	fa, fe = GumbelSoftmax(logits, 1.0, false, 1)
	gotorch.Seed(3)
	ga, ge = gotorch.GumbelSoftmax(logits, 1.0, false, 1)
	eq(t, "GumbelSoftmax", fa, fe, ga, ge)
}
