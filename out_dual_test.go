package gotorch

import (
	"errors"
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
