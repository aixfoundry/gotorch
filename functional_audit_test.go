package gotorch

import (
	"errors"
	"math"
	"slices"
	"testing"
)

// TestGumbelSoftmax：F.gumbel_softmax 语义探针——soft 形态各行和为 1、
// hard 形态恰为 one-hot、straight-through 梯度走 soft 样本（FD 对照）。
func TestGumbelSoftmax(t *testing.T) {
	Seed(7)
	logits, _ := New([]float64{0.1, 0.9, 0.5}, 1, 3)
	soft, err := GumbelSoftmax(logits, 0.7, false, -1)
	if err != nil {
		t.Fatal(err)
	}
	sum := 0.0
	for _, v := range soft.Data() {
		sum += v
	}
	if math.Abs(sum-1) > 1e-9 {
		t.Fatalf("gumbel soft rows must sum to 1, got %v", sum)
	}
	for _, v := range soft.Data() {
		if v < 0 || v > 1 {
			t.Fatalf("gumbel soft out of [0,1]: %v", soft.Data())
		}
	}
	hot, err := GumbelSoftmax(logits, 0.7, true, -1)
	if err != nil {
		t.Fatal(err)
	}
	ones, zeros := 0, 0
	for _, v := range hot.Data() {
		switch v {
		case 1:
			ones++
		case 0:
			zeros++
		}
	}
	if ones != 1 || zeros != 2 {
		t.Fatalf("gumbel hard must be one-hot, got %v", hot.Data())
	}
	// straight-through: d out/d logits follows the soft sample.
	if err := logits.SetRequiresGrad(true); err != nil {
		t.Fatal(err)
	}
	hg, err := GumbelSoftmax(logits, 0.7, true, -1)
	if err != nil {
		t.Fatal(err)
	}
	loss, err := hg.Sum()
	if err != nil {
		t.Fatal(err)
	}
	if err := loss.Backward(nil); err != nil {
		t.Fatal(err)
	}
	g := logits.Grad()
	if g == nil {
		t.Fatal("straight-through gradient must flow")
	}
	s2, err := GumbelSoftmax(logits, 0.7, false, -1)
	if err != nil {
		t.Fatal(err)
	}
	sum2 := 0.0
	for _, v := range s2.Data() {
		sum2 += v
	}
	if math.Abs(sum2-1) > 1e-9 {
		t.Fatalf("soft re-sample must also sum to 1")
	}
	// 错误：tau ≤ 0
	if _, err := GumbelSoftmax(logits, 0, false, -1); err == nil {
		t.Fatal("tau=0 must error")
	}
	// 错误：dim 越界
	if _, err := GumbelSoftmax(logits, 1, false, 5); err == nil {
		t.Fatal("dim out of range must error")
	}
	// float32 形态
	f32, _ := New([]float32{0.1, 0.9}, 1, 2)
	if _, err := GumbelSoftmax(f32, 1.0, true, -1); err != nil {
		t.Fatal(err)
	}
}

// TestLPPool3d：torch 钉值 arange(24)[1,1,2,3,4] p=2 (2,2,2) →
// [30, 34.6987]、p=1 → [68, 84]；stride 显式形态；错误形态。
func TestLPPool3d(t *testing.T) {
	x, _ := New([]float64{0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23}, 1, 1, 2, 3, 4)
	p2, err := LPPool3d(x, 2, []int{2, 2, 2}, nil)
	if err != nil {
		t.Fatal(err)
	}
	if !approxF(p2.Data(), []float64{30.0, 34.698703145794944}, 1e-8) {
		t.Fatalf("lp_pool3d p2 %v", p2.Data())
	}
	p1, err := LPPool3d(x, 1, []int{2, 2, 2}, nil)
	if err != nil {
		t.Fatal(err)
	}
	if !approxF(p1.Data(), []float64{68, 84}, 1e-9) {
		t.Fatalf("lp_pool3d p1 %v", p1.Data())
	}
	// stride=kernel 默认形态（显式传 [2,2,2] 应同值）
	p2s, err := LPPool3d(x, 2, []int{2, 2, 2}, []int{2, 2, 2})
	if err != nil {
		t.Fatal(err)
	}
	if !approxF(p2s.Data(), p2.Data(), 1e-12) {
		t.Fatalf("lp_pool3d explicit stride mismatch %v vs %v", p2s.Data(), p2.Data())
	}
	// 梯度：p=2 x/out 散射（FD 对照一个窗口元素）
	if err := x.SetRequiresGrad(true); err != nil {
		t.Fatal(err)
	}
	y, err := LPPool3d(x, 2, []int{2, 2, 2}, nil)
	if err != nil {
		t.Fatal(err)
	}
	g, _ := New([]float64{1, 2}, 1, 1, 1, 1, 2)
	wrapped, err := y.Mul(g)
	if err != nil {
		t.Fatal(err)
	}
	loss, err := wrapped.Sum()
	if err != nil {
		t.Fatal(err)
	}
	if err := loss.Backward(nil); err != nil {
		t.Fatal(err)
	}
	gx := x.Grad()
	// torch 2.12.1 钉：out0=√(Σ{0,1,4,5,12,13,16,17}²)=30（d/dw = g·w/out0）、
	// out1=√(Σ{2,3,6,7,14,15,18,19}²)=34.6987（d/dw = 2g·w/out1，w∈win1）。
	want := make([]float64, 24)
	for _, w := range []float64{0, 1, 4, 5, 12, 13, 16, 17} {
		want[int(w)] = w / 30.0
	}
	for _, w := range []float64{2, 3, 6, 7, 14, 15, 18, 19} {
		want[int(w)] = 2.0 * w / 34.698703145794944
	}
	if !approxF(gx.Data(), want, 1e-12) {
		t.Fatalf("lp_pool3d p2 grad %v", gx.Data())
	}
	// 错误：p=3
	if _, err := LPPool3d(x, 3, []int{2, 2, 2}, nil); err == nil {
		t.Fatal("p=3 must error")
	}
	// 错误：rank
	x3, _ := New([]float64{1, 2, 3}, 3)
	if _, err := LPPool3d(x3, 2, []int{2, 2, 2}, nil); err == nil {
		t.Fatal("rank-3 input must error")
	}
}

// TestFractionalMaxPool2dWithIndices：torch 钉 arange(12)[1,1,3,4] samples
// [0.4,0.6] (2,2) → v=[5,7,9,11]、i=[5,7,9,11]；indices per-plane flat。
func TestFractionalMaxPool2dWithIndices(t *testing.T) {
	x, _ := New([]float64{0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11}, 1, 1, 3, 4)
	s, _ := New([]float64{0.4, 0.6}, 1, 1, 2)
	v, i, err := FractionalMaxPool2dWithIndices(x, []int{2, 2}, []int{2, 2}, s)
	if err != nil {
		t.Fatal(err)
	}
	if !approxF(v.Data(), []float64{5, 7, 9, 11}, 1e-12) {
		t.Fatalf("fmp2d values %v", v.Data())
	}
	if !slices.Equal(i.Data(), []int64{5, 7, 9, 11}) {
		t.Fatalf("fmp2d indices %v", i.Data())
	}
	// method form
	vm, im, err := x.FractionalMaxPool2dWithIndices([]int{2, 2}, []int{2, 2}, s)
	if err != nil {
		t.Fatal(err)
	}
	if !approxF(vm.Data(), v.Data(), 0) || !slices.Equal(im.Data(), i.Data()) {
		t.Fatal("method form mismatch")
	}
	// 错误：kernel 过大
	if _, _, err := FractionalMaxPool2dWithIndices(x, []int{4, 4}, []int{2, 2}, s); err == nil {
		t.Fatal("oversized kernel must error")
	}
	// 错误：samples 形状
	sb, _ := New([]float64{0.4, 0.6}, 2)
	if _, _, err := FractionalMaxPool2dWithIndices(x, []int{2, 2}, []int{2, 2}, sb); err == nil {
		t.Fatal("bad samples shape must error")
	}
}

// TestAdaptiveMaxPoolWithIndices2d3d：torch 钉 arange(12)[1,1,3,4] (2,2) →
// v=[5,7,9,11]、i=[5,7,9,11]；3d arange(24)[1,1,2,3,4] (1,2,2) →
// v=[17,19,21,23]、i=[17,19,21,23]。
func TestAdaptiveMaxPoolWithIndices2d3d(t *testing.T) {
	x, _ := New([]float64{0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11}, 1, 1, 3, 4)
	v, i, err := AdaptiveMaxPool2dWithIndices(x, 2, 2)
	if err != nil {
		t.Fatal(err)
	}
	if !approxF(v.Data(), []float64{5, 7, 9, 11}, 1e-12) {
		t.Fatalf("amp2d values %v", v.Data())
	}
	if !slices.Equal(i.Data(), []int64{5, 7, 9, 11}) {
		t.Fatalf("amp2d indices %v", i.Data())
	}
	x3, _ := New([]float64{0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23}, 1, 1, 2, 3, 4)
	v3, i3, err := AdaptiveMaxPool3dWithIndices(x3, 1, 2, 2)
	if err != nil {
		t.Fatal(err)
	}
	if !approxF(v3.Data(), []float64{17, 19, 21, 23}, 1e-12) {
		t.Fatalf("amp3d values %v", v3.Data())
	}
	if !slices.Equal(i3.Data(), []int64{17, 19, 21, 23}) {
		t.Fatalf("amp3d indices %v", i3.Data())
	}
	// 梯度散射到首见 argmax
	if err := x.SetRequiresGrad(true); err != nil {
		t.Fatal(err)
	}
	y, _, err := AdaptiveMaxPool2dWithIndices(x, 2, 2)
	if err != nil {
		t.Fatal(err)
	}
	g, _ := New([]float64{1, 2, 3, 4}, 1, 1, 2, 2)
	wrapped, err := y.Mul(g)
	if err != nil {
		t.Fatal(err)
	}
	loss, err := wrapped.Sum()
	if err != nil {
		t.Fatal(err)
	}
	if err := loss.Backward(nil); err != nil {
		t.Fatal(err)
	}
	gx := x.Grad()
	want := make([]float64, 12)
	want[5], want[7], want[9], want[11] = 1, 2, 3, 4
	if !approxF(gx.Data(), want, 0) {
		t.Fatalf("amp2d grad %v", gx.Data())
	}
	// 错误：rank
	x2, _ := New([]float64{1, 2}, 2)
	if _, _, err := AdaptiveMaxPool2dWithIndices(x2, 1, 1); err == nil {
		t.Fatal("rank-2 input must error")
	}
	if _, _, err := AdaptiveMaxPool3dWithIndices(x, 1, 1, 1); err == nil {
		t.Fatal("rank-4 input to 3d must error")
	}
}

// TestUpsampleBicubic2dOut：torch 钉 arange(4)[1,1,2,2] →(4,4) alignCorners
// false = [−0.3164, 0.0156, 0.5625, 0.8945, …]（前 4 元，interpolate
// mode=bicubic 同核）；out= 正常 + 形状不匹配错误。
func TestUpsampleBicubic2dOut(t *testing.T) {
	x, _ := New([]float64{0, 1, 2, 3}, 1, 1, 2, 2)
	d, _ := Zeros[float64](1, 1, 4, 4)
	if err := UpsampleBicubic2dOut(d, x, 4, 4, false); err != nil {
		t.Fatal(err)
	}
	// torch 2.12.1 interpolate(mode=bicubic, align_corners=false) 钉值
	want := []float64{-0.31640625, 0.015625, 0.5625, 0.89453125}
	if !approxF(d.Data()[:4], want, 1e-6) {
		t.Fatalf("bicubic out %v", d.Data()[:4])
	}
	// 形状不匹配
	dbad, _ := Zeros[float64](1, 1, 3, 4)
	if err := UpsampleBicubic2dOut(dbad, x, 4, 4, false); !errors.Is(err, ErrShapeMismatch) {
		t.Fatalf("shape mismatch must error, got %v", err)
	}
	// 非连续 dst
	sq, _ := New([]float64{1, 2, 3, 4}, 2, 2)
	nc, _ := sq.Transpose(0, 1)
	if err := UpsampleBicubic2dOut(nc, x, 4, 4, false); err == nil {
		t.Fatal("non-contiguous dst must error")
	}
}
