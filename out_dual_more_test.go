package gotorch

import (
	"errors"
	"math"
	"testing"
)

// TestOutDualPoolingTopK：分数/自适应池、topk/mode/kthvalue/median/sort 双
// dst 钉值 + 各自形状不匹配。
func TestOutDualPoolingTopK(t *testing.T) {
	// torch: fmp3d arange(24)[1,1,2,3,4] samples [0.3,0.5,0.7] (1,1,2) →
	// v=[21,23] i=[21,23]
	x3, _ := New([]float64{0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23}, 1, 1, 2, 3, 4)
	s3, _ := New([]float64{0.3, 0.5, 0.7}, 1, 1, 3)
	dv, _ := Zeros[float64](1, 1, 1, 1, 2)
	di, _ := Zeros[int64](1, 1, 1, 1, 2)
	if err := FractionalMaxPool3dOut(dv, di, x3, []int{1, 1, 2}, []int{1, 1, 2}, s3); err != nil {
		t.Fatal(err)
	}
	if !approxF(dv.Data(), []float64{21, 23}, 1e-12) {
		t.Fatalf("fmp3d out values %v", dv.Data())
	}
	if di.Data()[0] != 21 || di.Data()[1] != 23 {
		t.Fatalf("fmp3d out indices %v", di.Data())
	}
	// torch: fmp2d arange(12)[1,1,3,4] samples [0.4,0.6] (2,2) → v=[5,7,9,11]
	x2, _ := New([]float64{0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11}, 1, 1, 3, 4)
	s2, _ := New([]float64{0.4, 0.6}, 1, 1, 2)
	dv2, _ := Zeros[float64](1, 1, 2, 2)
	di2, _ := Zeros[int64](1, 1, 2, 2)
	if err := FractionalMaxPool2dOut(dv2, di2, x2, []int{2, 2}, []int{2, 2}, s2); err != nil {
		t.Fatal(err)
	}
	if !approxF(dv2.Data(), []float64{5, 7, 9, 11}, 1e-12) {
		t.Fatalf("fmp2d out values %v", dv2.Data())
	}
	if di2.Data()[0] != 5 || di2.Data()[3] != 11 {
		t.Fatalf("fmp2d out indices %v", di2.Data())
	}
	// adaptive max pool with indices out（torch 钉同上）
	dva, _ := Zeros[float64](1, 1, 2, 2)
	dia, _ := Zeros[int64](1, 1, 2, 2)
	if err := AdaptiveMaxPool2dWithIndicesOut(dva, dia, x2, 2, 2); err != nil {
		t.Fatal(err)
	}
	if !approxF(dva.Data(), []float64{5, 7, 9, 11}, 1e-12) {
		t.Fatalf("amp2d out values %v", dva.Data())
	}
	x5, _ := New([]float64{0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23}, 1, 1, 2, 3, 4)
	dv3, _ := Zeros[float64](1, 1, 1, 2, 2)
	di3, _ := Zeros[int64](1, 1, 1, 2, 2)
	if err := AdaptiveMaxPool3dWithIndicesOut(dv3, di3, x5, 1, 2, 2); err != nil {
		t.Fatal(err)
	}
	if !approxF(dv3.Data(), []float64{17, 19, 21, 23}, 1e-12) {
		t.Fatalf("amp3d out values %v", dv3.Data())
	}
	// torch: topk k=2 dim=1 → v=[[3,2],[5,4]] i=[[1,2],[2,0]]
	tk, _ := New([]float64{1, 3, 2, 4, 1, 5}, 2, 3)
	dtv, _ := Zeros[float64](2, 2)
	dti, _ := Zeros[int64](2, 2)
	if err := TopKOut(dtv, dti, tk, 2, 1); err != nil {
		t.Fatal(err)
	}
	if !approxF(dtv.Data(), []float64{3, 2, 5, 4}, 1e-12) {
		t.Fatalf("topk out values %v", dtv.Data())
	}
	if dti.Data()[0] != 1 || dti.Data()[1] != 2 || dti.Data()[2] != 2 || dti.Data()[3] != 0 {
		t.Fatalf("topk out indices %v", dti.Data())
	}
	// torch: mode([[1,3,3,2],[4,4,1,5]],1) → v=[3,4] i=[2,1]
	md, _ := New([]float64{1, 3, 3, 2, 4, 4, 1, 5}, 2, 4)
	dmv, _ := Zeros[float64](2)
	dmi, _ := Zeros[int64](2)
	if err := ModeOut(dmv, dmi, md, 1); err != nil {
		t.Fatal(err)
	}
	if !approxF(dmv.Data(), []float64{3, 4}, 1e-12) {
		t.Fatalf("mode out values %v", dmv.Data())
	}
	if dmi.Data()[0] != 2 || dmi.Data()[1] != 1 {
		t.Fatalf("mode out indices %v", dmi.Data())
	}
	// torch: kthvalue k=2 dim=1 → v=[2,4] i=[2,0]
	kv, _ := New([]float64{1, 3, 2, 4, 1, 5}, 2, 3)
	dkv, _ := Zeros[float64](2)
	dki, _ := Zeros[int64](2)
	if err := KthValueOut(dkv, dki, kv, 2, 1); err != nil {
		t.Fatal(err)
	}
	if !approxF(dkv.Data(), []float64{2, 4}, 1e-12) {
		t.Fatalf("kthvalue out values %v", dkv.Data())
	}
	if dki.Data()[0] != 2 || dki.Data()[1] != 0 {
		t.Fatalf("kthvalue out indices %v", dki.Data())
	}
	// torch: median dim=1 → v=[2,4] i=[2,0]
	dmed, _ := Zeros[float64](2)
	dmedi, _ := Zeros[int64](2)
	if err := MedianDimOut(dmed, dmedi, kv, 1, false); err != nil {
		t.Fatal(err)
	}
	if !approxF(dmed.Data(), []float64{2, 4}, 1e-12) {
		t.Fatalf("median out values %v", dmed.Data())
	}
	// torch: sort dim=1 desc → v=[[3,2,1],[5,4,1]] i=[[1,2,0],[2,1,0]]
	dsv, _ := Zeros[float64](2, 3)
	dsi, _ := Zeros[int64](2, 3)
	if err := SortOut(dsv, dsi, kv, 1, true); err != nil {
		t.Fatal(err)
	}
	if !approxF(dsv.Data(), []float64{3, 2, 1, 5, 4, 1}, 1e-12) {
		t.Fatalf("sort out values %v", dsv.Data())
	}
	if dsi.Data()[0] != 1 || dsi.Data()[1] != 2 || dsi.Data()[2] != 0 || dsi.Data()[3] != 2 || dsi.Data()[4] != 0 || dsi.Data()[5] != 1 {
		t.Fatalf("sort out indices %v", dsi.Data())
	}
	// 双 dst 各自形状不匹配（代表）
	dvBad, _ := Zeros[float64](3)
	kvBad, _ := Zeros[float64](3)
	if err := FractionalMaxPool3dOut(dvBad, di, x3, []int{1, 1, 2}, []int{1, 1, 2}, s3); !errors.Is(err, ErrShapeMismatch) {
		t.Fatalf("fmp3d dstV mismatch: %v", err)
	}
	if err := TopKOut(dvBad, dti, tk, 2, 1); !errors.Is(err, ErrShapeMismatch) {
		t.Fatalf("topk dstV mismatch: %v", err)
	}
	tiBad, _ := Zeros[int64](3)
	if err := TopKOut(dtv, tiBad, tk, 2, 1); !errors.Is(err, ErrShapeMismatch) {
		t.Fatalf("topk dstI mismatch: %v", err)
	}
	if err := ModeOut(dmvBad(), dmi, md, 1); !errors.Is(err, ErrShapeMismatch) {
		t.Fatalf("mode dstV mismatch: %v", err)
	}
	if err := KthValueOut(kvBad, dki, kv, 2, 1); !errors.Is(err, ErrShapeMismatch) {
		t.Fatalf("kthvalue dstV mismatch: %v", err)
	}
	if err := MedianDimOut(kvBad, dmedi, kv, 1, false); !errors.Is(err, ErrShapeMismatch) {
		t.Fatalf("median dstV mismatch: %v", err)
	}
	if err := AdaptiveMaxPool2dWithIndicesOut(dvBad, dia, x2, 2, 2); !errors.Is(err, ErrShapeMismatch) {
		t.Fatalf("amp2d dstV mismatch: %v", err)
	}
	if err := AdaptiveMaxPool3dWithIndicesOut(dvBad, di3, x5, 1, 2, 2); !errors.Is(err, ErrShapeMismatch) {
		t.Fatalf("amp3d dstV mismatch: %v", err)
	}
}

// dvBad3 returns a float64 dst wrongly typed/shaped for an int64 slot.
func dvBad3() *Tensor[float64] {
	d, _ := Zeros[float64](2, 2)
	return d
}

// dmvBad returns a wrong-shape float dst for the squeezed mode slot.
func dmvBad() *Tensor[float64] {
	d, _ := Zeros[float64](3)
	return d
}

// TestOutDualConvTranspose：函数态 ConvTranspose2d/3d torch 钉值 + out 语义。
func TestOutDualConvTranspose(t *testing.T) {
	// torch: conv_transpose2d(x[1,2,2,2]/4, w[2,2,2,2]/7, b=[0.1,-0.2],
	// stride=[2,1] padding=[1,0] output_padding=[0,1] dilation=[1,2]) →
	// out[0,0,0,0]=1.5285714、shape=[1,2,2,5]
	xd, _ := New([]float64{0, 1, 2, 3, 4, 5, 6, 7}, 1, 2, 2, 2)
	xd2, _ := xd.MulS(0.25)
	wd, _ := New([]float64{0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15}, 2, 2, 2, 2)
	wd2, _ := wd.MulS(1.0 / 7.0)
	bd, _ := New([]float64{0.1, -0.2}, 2)
	y, err := ConvTranspose2d(xd2, wd2, bd, []int{2, 1}, []int{1, 0}, []int{0, 1}, []int{1, 2}, 1)
	if err != nil {
		t.Fatal(err)
	}
	if !shapeEq(y.impl.sizes, []int{1, 2, 2, 5}) {
		t.Fatalf("cvt2d shape %v", y.impl.sizes)
	}
	if math.Abs(float64(y.impl.data[0])-1.5285714864730835) > 1e-5 {
		t.Fatalf("cvt2d out[0]=%v want 1.5285714", y.impl.data[0])
	}
	// torch: conv_transpose3d(x[1,2,2,2,2]/16, w[2,1,2,2,2]/16, groups=2) →
	// out[0,0,2,2,2]=0.03515625、shape=[1,2,3,3,3]
	x3d, _ := New(make([]float64, 16), 1, 2, 2, 2, 2)
	for i := range 16 {
		x3d.impl.data[i] = float64(i) / 16
	}
	w3d, _ := New(make([]float64, 16), 2, 1, 2, 2, 2)
	for i := range 16 {
		w3d.impl.data[i] = float64(i) / 16
	}
	y3, err := ConvTranspose3d(x3d, w3d, nil, []int{1, 1, 1}, []int{0, 0, 0}, []int{0, 0, 0}, []int{1, 1, 1}, 2)
	if err != nil {
		t.Fatal(err)
	}
	if !shapeEq(y3.impl.sizes, []int{1, 2, 3, 3, 3}) {
		t.Fatalf("cvt3d shape %v", y3.impl.sizes)
	}
	if math.Abs(float64(y3.impl.data[26])-0.19140625) > 1e-9 {
		t.Fatalf("cvt3d out[26]=%v want 0.19140625", y3.impl.data[26])
	}
	// 梯度烟测：sum backward 三向齐
	if err := xd2.SetRequiresGrad(true); err != nil {
		t.Fatal(err)
	}
	y2, err := ConvTranspose2d(xd2, wd2, nil, []int{1, 1}, []int{0, 0}, []int{0, 0}, []int{1, 1}, 1)
	if err != nil {
		t.Fatal(err)
	}
	l2, err := y2.Sum()
	if err != nil {
		t.Fatal(err)
	}
	if err := l2.Backward(nil); err != nil {
		t.Fatal(err)
	}
	if xd2.Grad() == nil {
		t.Fatal("conv_transpose2d input gradient must flow")
	}
	// 错误：groups 不整除
	if _, err := ConvTranspose2d(xd2, wd2, nil, []int{1, 1}, []int{0, 0}, []int{0, 0}, []int{1, 1}, 3); err == nil {
		t.Fatal("groups=3 must error")
	}
	// 错误：bias 尺寸
	bbad, _ := New([]float64{0.1}, 1)
	if _, err := ConvTranspose2d(xd2, wd2, bbad, []int{1, 1}, []int{0, 0}, []int{0, 0}, []int{1, 1}, 1); err == nil {
		t.Fatal("bias [1] must error")
	}
	// 错误：rank
	xr, _ := New([]float64{1, 2, 3}, 3)
	if _, err := ConvTranspose2d(xr, wd2, nil, []int{1, 1}, []int{0, 0}, []int{0, 0}, []int{1, 1}, 1); err == nil {
		t.Fatal("rank-3 input must error")
	}
	if _, err := ConvTranspose3d(xd2, w3d, nil, []int{1, 1, 1}, []int{0, 0, 0}, []int{0, 0, 0}, []int{1, 1, 1}, 2); err == nil {
		t.Fatal("rank-4 input to 3d must error")
	}
}
