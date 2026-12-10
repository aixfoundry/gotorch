package gotorch

import (
	"errors"
	"math"
	"testing"
)

// TestOutDualAminmaxCummaxCummin：aminmax.out / cummax.out / cummin.out 钉值
// + 各自形状不匹配错误。
func TestOutDualAminmaxCummaxCummin(t *testing.T) {
	x, _ := New([]float64{1, 3, 2, 4, 1, 5}, 2, 3)
	// torch: aminmax([1,3,2],[4,1,5], dim=1) → min=[1,1] max=[3,5]
	dmn, _ := Zeros[float64](2)
	dmx, _ := Zeros[float64](2)
	if err := AminmaxOut(dmn, dmx, x, 1, false); err != nil {
		t.Fatal(err)
	}
	if !approxF(dmn.Data(), []float64{1, 1}, 1e-12) || !approxF(dmx.Data(), []float64{3, 5}, 1e-12) {
		t.Fatalf("aminmax out %v %v", dmn.Data(), dmx.Data())
	}
	// 全局归约（0-dim）
	gn, _ := Zeros[float64]()
	gx, _ := Zeros[float64]()
	if err := AminmaxOut(gn, gx, x, aminmaxNoDim, false); err != nil {
		t.Fatal(err)
	}
	if !approxF(gn.Data(), []float64{1}, 1e-12) || !approxF(gx.Data(), []float64{5}, 1e-12) {
		t.Fatalf("aminmax global %v %v", gn.Data(), gx.Data())
	}
	// torch: cummax dim=1 → v=[[1,3,3],[4,4,5]] i=[[0,1,1],[0,0,2]]
	dv, _ := Zeros[float64](2, 3)
	di, _ := Zeros[int64](2, 3)
	if err := CummaxOut(dv, di, x, 1); err != nil {
		t.Fatal(err)
	}
	if !approxF(dv.Data(), []float64{1, 3, 3, 4, 4, 5}, 1e-12) {
		t.Fatalf("cummax values %v", dv.Data())
	}
	if di.Data()[0] != 0 || di.Data()[1] != 1 || di.Data()[2] != 1 || di.Data()[3] != 0 || di.Data()[4] != 0 || di.Data()[5] != 2 {
		t.Fatalf("cummax indices %v", di.Data())
	}
	// torch: cummin dim=1 → v=[[1,1,1],[4,1,1]] i=[[0,0,0],[0,1,1]]
	dv2, _ := Zeros[float64](2, 3)
	di2, _ := Zeros[int64](2, 3)
	if err := CumminOut(dv2, di2, x, 1); err != nil {
		t.Fatal(err)
	}
	if !approxF(dv2.Data(), []float64{1, 1, 1, 4, 1, 1}, 1e-12) {
		t.Fatalf("cummin values %v", dv2.Data())
	}
	if di2.Data()[1] != 0 || di2.Data()[4] != 1 || di2.Data()[5] != 1 {
		t.Fatalf("cummin indices %v", di2.Data())
	}
	// 双 dst 各自形状不匹配
	bad1, _ := Zeros[float64](3)
	bad3, _ := Zeros[float64](3)
	if err := AminmaxOut(bad1, dmx, x, 1, false); !errors.Is(err, ErrShapeMismatch) {
		t.Fatalf("aminmax dstMin mismatch: %v", err)
	}
	if err := AminmaxOut(dmn, bad3, x, 1, false); !errors.Is(err, ErrShapeMismatch) {
		t.Fatalf("aminmax dstMax mismatch: %v", err)
	}
	if err := CummaxOut(bad1, di, x, 1); !errors.Is(err, ErrShapeMismatch) {
		t.Fatalf("cummax dstV mismatch: %v", err)
	}
	dibad, _ := Zeros[int64](3)
	if err := CummaxOut(dv, dibad, x, 1); !errors.Is(err, ErrShapeMismatch) {
		t.Fatalf("cummax dstI mismatch: %v", err)
	}
	if err := CumminOut(bad1, di2, x, 1); !errors.Is(err, ErrShapeMismatch) {
		t.Fatalf("cummin dstV mismatch: %v", err)
	}
	// nil dst 惰性
	if err := AminmaxOut(nil, nil, x, 1, false); err != nil {
		t.Fatalf("nil dst lazy: %v", err)
	}
}

// TestOutDualQrSvdSlogdetFrexp：linalg 双/三 dst 钉值 + 错误形态。
func TestOutDualQrSvdSlogdetFrexp(t *testing.T) {
	a, _ := New([]float64{1, 2, 3, 4, 5, 6, 7, 8, 10}, 3, 3)
	// torch: qr(a) q[0]=[-0.1231, 0.9045, 0.4082] r[0]=[-8.1240, -9.6011, -11.9399]
	dq, _ := Zeros[float64](3, 3)
	dr, _ := Zeros[float64](3, 3)
	if err := QrOut(dq, dr, a, false); err != nil {
		t.Fatal(err)
	}
	if !approxF(dq.Data()[:3], []float64{-0.12309149, 0.90453403, 0.40824829}, 1e-7) {
		t.Fatalf("qr q %v", dq.Data()[:3])
	}
	if !approxF(dr.Data()[:3], []float64{-8.12403840463596, -9.601136296387953, -11.939874624995275}, 1e-9) {
		t.Fatalf("qr r %v", dr.Data()[:3])
	}
	// torch: svd S=[17.4125, 0.8752, 0.1969]
	du, _ := Zeros[float64](3, 3)
	ds, _ := Zeros[float64](3)
	dvh, _ := Zeros[float64](3, 3)
	if err := SvdOut(du, ds, dvh, a, false); err != nil {
		t.Fatal(err)
	}
	// 重构校验 A = U·diag(S)·Vh
	diagS, _ := New([]float64{ds.Data()[0], 0, 0, 0, ds.Data()[1], 0, 0, 0, ds.Data()[2]}, 3, 3)
	us, err := MatMul(du, diagS)
	if err != nil {
		t.Fatal(err)
	}
	rec, err := MatMul(us, dvh)
	if err != nil {
		t.Fatal(err)
	}
	if !approxF(rec.Data(), a.Data(), 1e-9) {
		t.Fatalf("svd reconstruction %v", rec.Data())
	}
	// S 因子恒正钉 [17.4125, 0.8752, 0.1969]；U/Vh 符号约定随仓库
	// svdFixSigns（与 torch 可差全局列符号——S 与重构不变），测试按
	// U·S·Vh 重构校验而非逐符号钉。
	if !approxF(ds.Data(), []float64{17.412506103515625, 0.8751605153083801, 0.19686631858348846}, 1e-6) {
		t.Fatalf("svd S %v", ds.Data())
	}
	// torch: slogdet → sign=-1, logabs=1.0986
	dsign, _ := Zeros[float64]()
	dlog, _ := Zeros[float64]()
	if err := SlogdetOut(dsign, dlog, a); err != nil {
		t.Fatal(err)
	}
	if !approxF(dsign.Data(), []float64{-1}, 1e-12) || !approxF(dlog.Data(), []float64{1.0986122886681087}, 1e-9) {
		t.Fatalf("slogdet %v %v", dsign.Data(), dlog.Data())
	}
	// torch: frexp([1.5, -3.25, 7]) → m=[0.75, -0.8125, 0.875] e=[1,2,3]
	fx, _ := New([]float64{1.5, -3.25, 7.0}, 3)
	dm, _ := Zeros[float64](3)
	de, _ := Zeros[int64](3)
	if err := FrexpOut(dm, de, fx); err != nil {
		t.Fatal(err)
	}
	if !approxF(dm.Data(), []float64{0.75, -0.8125, 0.875}, 1e-12) {
		t.Fatalf("frexp m %v", dm.Data())
	}
	if de.Data()[0] != 1 || de.Data()[1] != 2 || de.Data()[2] != 3 {
		t.Fatalf("frexp e %v", de.Data())
	}
	// 双 dst 形状不匹配
	dbad, _ := Zeros[float64](4)
	if err := QrOut(dbad, dr, a, false); !errors.Is(err, ErrShapeMismatch) {
		t.Fatalf("qr dstQ mismatch: %v", err)
	}
	if err := SvdOut(dbad, ds, dvh, a, false); !errors.Is(err, ErrShapeMismatch) {
		t.Fatalf("svd dstU mismatch: %v", err)
	}
	if err := SvdOut(du, dbad, dvh, a, false); !errors.Is(err, ErrShapeMismatch) {
		t.Fatalf("svd dstS mismatch: %v", err)
	}
	if err := SlogdetOut(dbad, dlog, a); !errors.Is(err, ErrShapeMismatch) {
		t.Fatalf("slogdet dstSign mismatch: %v", err)
	}
	if err := FrexpOut(dbad, de, fx); !errors.Is(err, ErrShapeMismatch) {
		t.Fatalf("frexp dstM mismatch: %v", err)
	}
	// dstE 尺寸错误（int64 槽位 [2] ≠ [3]）
	deBad, _ := Zeros[int64](2)
	if err := FrexpOut(dm, deBad, fx); !errors.Is(err, ErrShapeMismatch) {
		t.Fatalf("frexp dstE mismatch: %v", err)
	}
}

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
	if !shapeEq(y.Impl.Sizes, []int{1, 2, 2, 5}) {
		t.Fatalf("cvt2d shape %v", y.Impl.Sizes)
	}
	if math.Abs(float64(y.Impl.Data[0])-1.5285714864730835) > 1e-5 {
		t.Fatalf("cvt2d out[0]=%v want 1.5285714", y.Impl.Data[0])
	}
	// torch: conv_transpose3d(x[1,2,2,2,2]/16, w[2,1,2,2,2]/16, groups=2) →
	// out[0,0,2,2,2]=0.03515625、shape=[1,2,3,3,3]
	x3d, _ := New(make([]float64, 16), 1, 2, 2, 2, 2)
	for i := range 16 {
		x3d.Impl.Data[i] = float64(i) / 16
	}
	w3d, _ := New(make([]float64, 16), 2, 1, 2, 2, 2)
	for i := range 16 {
		w3d.Impl.Data[i] = float64(i) / 16
	}
	y3, err := ConvTranspose3d(x3d, w3d, nil, []int{1, 1, 1}, []int{0, 0, 0}, []int{0, 0, 0}, []int{1, 1, 1}, 2)
	if err != nil {
		t.Fatal(err)
	}
	if !shapeEq(y3.Impl.Sizes, []int{1, 2, 3, 3, 3}) {
		t.Fatalf("cvt3d shape %v", y3.Impl.Sizes)
	}
	if math.Abs(float64(y3.Impl.Data[26])-0.19140625) > 1e-9 {
		t.Fatalf("cvt3d out[26]=%v want 0.19140625", y3.Impl.Data[26])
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
