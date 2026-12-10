// out_nn_test.go：out= 写入变体第 3 段（out_nn.go）的家族抽测。每家族
// ≥2 代表：写入断言（dst 数据被改写且形状/数据正确）+ 三类错误（非连续
// dst / 形状不一致 / 内核域错误）+ dst 复用。钉值来源（torch 2.12.1 f64
// 实测）：/home/pana/.local/share/gotorch-pylibs/gotorch-py3。
package gotorch

import (
	"errors"
	"math"
	"testing"
)

// TestOutUnaryActivations：激活/一元族代表 — SigmoidOut、SiluOut、RoundOut、
// RoundDecimalsOut、SqrtOut、SignbitOut（bool dst）。
func TestOutUnaryActivations(t *testing.T) {
	// torch sigmoid([0.5,-0.5]) = [0.6224593312018546, 0.3775406687981454]
	dst, _ := Zeros[float64](2)
	x, _ := New([]float64{0.5, -0.5}, 2)
	if err := SigmoidOut(dst, x); err != nil {
		t.Fatal(err)
	}
	if !approxF(dst.Data(), []float64{0.6224593312018546, 0.3775406687981454}, 1e-12) {
		t.Fatalf("sigmoid out %v", dst.Data())
	}
	// torch silu([1,-1]) = [0.7310585786300049, -0.2689414213699951]
	d2, _ := Zeros[float64](2)
	x2, _ := New([]float64{1, -1}, 2)
	if err := SiluOut(d2, x2); err != nil {
		t.Fatal(err)
	}
	if !approxF(d2.Data(), []float64{0.7310585786300049, -0.2689414213699951}, 1e-12) {
		t.Fatalf("silu out %v", d2.Data())
	}
	// torch round([0.5,1.5,2.5]) half-to-even → [0,2,2]
	d3, _ := Zeros[float64](3)
	x3, _ := New([]float64{0.5, 1.5, 2.5}, 3)
	if err := RoundOut(d3, x3); err != nil {
		t.Fatal(err)
	}
	if !approxF(d3.Data(), []float64{0, 2, 2}, 1e-12) {
		t.Fatalf("round out %v", d3.Data())
	}
	// torch round(1.234, decimals=2) → 1.23
	d3b, _ := Zeros[float64](1)
	x3b, _ := New([]float64{1.234}, 1)
	if err := RoundDecimalsOut(d3b, x3b, 2); err != nil {
		t.Fatal(err)
	}
	if !approxF(d3b.Data(), []float64{1.23}, 1e-12) {
		t.Fatalf("round.decimals out %v", d3b.Data())
	}
	// torch sqrt([4,9]) → [2,3]
	d4, _ := Zeros[float64](2)
	x4, _ := New([]float64{4, 9}, 2)
	if err := SqrtOut(d4, x4); err != nil {
		t.Fatal(err)
	}
	if !approxF(d4.Data(), []float64{2, 3}, 1e-12) {
		t.Fatalf("sqrt out %v", d4.Data())
	}
	// torch signbit([-1,2]) → [true,false]（bool dst）
	d5, _ := Zeros[bool](2)
	x5, _ := New([]float64{-1, 2}, 2)
	if err := SignbitOut(d5, x5); err != nil {
		t.Fatal(err)
	}
	if d5.Data()[0] != true || d5.Data()[1] != false {
		t.Fatalf("signbit out %v", d5.Data())
	}
	// dst 复用：同 buffer 两次写入覆盖
	if err := SigmoidOut(dst, x); err != nil {
		t.Fatal(err)
	}
	if !approxF(dst.Data(), []float64{0.6224593312018546, 0.3775406687981454}, 1e-12) {
		t.Fatalf("sigmoid reuse %v", dst.Data())
	}
	// 错误：形状不一致
	bad, _ := Zeros[float64](3)
	if err := SigmoidOut(bad, x); !errors.Is(err, ErrShapeMismatch) {
		t.Fatalf("shape mismatch must be ErrShapeMismatch, got %v", err)
	}
	// 错误：非连续 dst（转置视图）
	sq, _ := New([]float64{1, 2, 3, 4}, 2, 2)
	nc, _ := sq.Transpose(0, 1)
	if err := SigmoidOut(nc, mustTensor2(t, 2, 2)); err == nil || !errors.Is(err, ErrShapeMismatch) {
		t.Fatalf("non-contiguous dst must error, got %v", err)
	}
}

// mustTensor2 builds a [2,2] input for the non-contiguous dst probe.
func mustTensor2(t *testing.T, r, c int) *Tensor[float64] {
	t.Helper()
	data := make([]float64, r*c)
	for i := range data {
		data[i] = 0.1
	}
	x, err := New(data, r, c)
	if err != nil {
		t.Fatal(err)
	}
	return x
}

// TestOutConvFamily：conv/pad 族代表 — ThnnConv2dOut、SlowConv3dOut、
// ReflectionPad2dOut、ReplicationPad1dOut。
func TestOutConvFamily(t *testing.T) {
	// thnn_conv2d.out == conv2d（别名审计同核）：1×1 输入 1 通道恒等权重
	x, _ := New([]float64{1, 2, 3, 4}, 1, 1, 2, 2)
	w, _ := New([]float64{2}, 1, 1, 1, 1)
	dst, _ := Zeros[float64](1, 1, 2, 2)
	if err := ThnnConv2dOut(dst, x, w, nil, []int{1}, []int{0}, []int{1}, 1); err != nil {
		t.Fatal(err)
	}
	if !approxF(dst.Data(), []float64{2, 4, 6, 8}, 1e-12) {
		t.Fatalf("thnn_conv2d out %v", dst.Data())
	}
	// slow_conv3d.out == conv3d：[1,1,1,1,1] · 权重 3
	x3, _ := New([]float64{5}, 1, 1, 1, 1, 1)
	w3, _ := New([]float64{3}, 1, 1, 1, 1, 1)
	d3, _ := Zeros[float64](1, 1, 1, 1, 1)
	if err := SlowConv3dOut(d3, x3, w3, nil, []int{1}, []int{0}, []int{1}, 1); err != nil {
		t.Fatal(err)
	}
	if !approxF(d3.Data(), []float64{15}, 1e-12) {
		t.Fatalf("slow_conv3d out %v", d3.Data())
	}
	// torch pad([[1,2],[3,4]], (1,1,1,1), reflect) =
	// [4,3,4,3, 2,1,2,1, 4,3,4,3, 2,1,2,1]（f64 实测）
	xp, _ := New([]float64{1, 2, 3, 4}, 1, 1, 2, 2)
	dp, _ := Zeros[float64](1, 1, 4, 4)
	if err := ReflectionPad2dOut(dp, xp, []int{1, 1, 1, 1}); err != nil {
		t.Fatal(err)
	}
	want := []float64{4, 3, 4, 3, 2, 1, 2, 1, 4, 3, 4, 3, 2, 1, 2, 1}
	if !approxF(dp.Data(), want, 1e-12) {
		t.Fatalf("reflection_pad2d out %v", dp.Data())
	}
	// torch replication_pad1d([1,2,3], (1,0)) → [1,1,2,3]
	xr, _ := New([]float64{1, 2, 3}, 1, 1, 3)
	dr, _ := Zeros[float64](1, 1, 4)
	if err := ReplicationPad1dOut(dr, xr, 1, 0); err != nil {
		t.Fatal(err)
	}
	if !approxF(dr.Data(), []float64{1, 1, 2, 3}, 1e-12) {
		t.Fatalf("replication_pad1d out %v", dr.Data())
	}
	// 错误：conv 通道不一致（内核域错误；错误经 out= 原样上抛）
	wBad, _ := New([]float64{1, 1, 1, 1, 1, 1, 1, 1}, 2, 1, 2, 2)
	dstBad, _ := Zeros[float64](2, 1, 2, 2)
	if err := ThnnConv2dOut(dstBad, x, wBad, nil, []int{1}, []int{0}, []int{1}, 1); err == nil {
		t.Fatal("conv channel mismatch must error")
	}
	// 错误：形状不一致
	small, _ := Zeros[float64](1, 1, 2, 1)
	if err := ThnnConv2dOut(small, x, w, nil, []int{1}, []int{0}, []int{1}, 1); !errors.Is(err, ErrShapeMismatch) {
		t.Fatalf("conv out shape mismatch: %v", err)
	}
}

// TestOutReductionIndexFamily：归约/索引族代表 — QuantileScalarOut、StdOut、
// VarCorrectionOut、TakeOut、SearchSortedOut、ScatterValueOut、WhereOut。
func TestOutReductionIndexFamily(t *testing.T) {
	// torch quantile([1,2,3,4], q=0.5, dim=0) → 2.5
	x, _ := New([]float64{1, 2, 3, 4}, 4)
	dq, _ := Zeros[float64]()
	if err := QuantileScalarOut(dq, x, 0.5, 0); err != nil {
		t.Fatal(err)
	}
	if !approxF(dq.Data(), []float64{2.5}, 1e-12) {
		t.Fatalf("quantile out %v", dq.Data())
	}
	// torch std([1,2,3,4], unbiased=true) → 1.2909944487358056
	ds, _ := Zeros[float64]()
	if err := StdOut(ds, x, []int{0}, true); err != nil {
		t.Fatal(err)
	}
	if !approxF(ds.Data(), []float64{1.2909944487358056}, 1e-12) {
		t.Fatalf("std out %v", ds.Data())
	}
	// var.correction_out：unbiased=false → 1.25
	dv, _ := Zeros[float64]()
	if err := VarCorrectionOut(dv, x, []int{0}, false); err != nil {
		t.Fatal(err)
	}
	if !approxF(dv.Data(), []float64{1.25}, 1e-12) {
		t.Fatalf("var.correction out %v", dv.Data())
	}
	// torch take([1,2,3], [2,0]) → [3,1]
	x3, _ := New([]float64{1, 2, 3}, 3)
	dt, _ := Zeros[float64](2)
	idx, _ := New([]int64{2, 0}, 2)
	if err := TakeOut(dt, x3, idx); err != nil {
		t.Fatal(err)
	}
	if !approxF(dt.Data(), []float64{3, 1}, 1e-12) {
		t.Fatalf("take out %v", dt.Data())
	}
	// torch searchsorted([1,3,5], [2,4]) → [1,2]
	seq, _ := New([]float64{1, 3, 5}, 3)
	vals, _ := New([]float64{2, 4}, 2)
	dss, _ := Zeros[int64](2)
	if err := SearchSortedOut(dss, seq, vals, false, nil); err != nil {
		t.Fatal(err)
	}
	if dss.Data()[0] != 1 || dss.Data()[1] != 2 {
		t.Fatalf("searchsorted out %v", dss.Data())
	}
	// torch scatter(base 0, dim0 idx [1,0], value 7) → [7,7,0]
	xb, _ := Zeros[float64](3)
	ix, _ := New([]int64{1, 0}, 2)
	dsc, _ := Zeros[float64](3)
	if err := ScatterValueOut(dsc, xb, 0, ix, 7.0); err != nil {
		t.Fatal(err)
	}
	if !approxF(dsc.Data(), []float64{7, 7, 0}, 1e-12) {
		t.Fatalf("scatter.value out %v", dsc.Data())
	}
	// torch where([true,false],[1,2],[3,4]) → [1,4]
	cond, _ := New([]bool{true, false}, 2)
	xt, _ := New([]float64{1, 2}, 2)
	yt, _ := New([]float64{3, 4}, 2)
	dw, _ := Zeros[float64](2)
	if err := WhereOut(dw, cond, xt, yt); err != nil {
		t.Fatal(err)
	}
	if !approxF(dw.Data(), []float64{1, 4}, 1e-12) {
		t.Fatalf("where out %v", dw.Data())
	}
	// 错误：quantile q 越界（内核域错误）
	if err := QuantileScalarOut(nil, x, 1.5, 0); err == nil {
		t.Fatal("quantile q>1 must error")
	}
	// 错误：形状不一致（std 是 0-dim 输出）
	bad, _ := Zeros[float64](2)
	if err := StdOut(bad, x, []int{0}, true); !errors.Is(err, ErrShapeMismatch) {
		t.Fatalf("std out shape: %v", err)
	}
}

// TestOutNNFamily：nn 族代表 — SoftmaxOut、ThresholdOut、SoftshrinkOut、
// SmoothL1LossOut、UpsampleNearest1dOut、UpsampleBilinear2dOut。
func TestOutNNFamily(t *testing.T) {
	// torch softmax([1,2]) = [0.26894142136999516, 0.7310585786300049]
	x, _ := New([]float64{1, 2}, 2)
	dm, _ := Zeros[float64](2)
	if err := SoftmaxOut(dm, x, 0); err != nil {
		t.Fatal(err)
	}
	if !approxF(dm.Data(), []float64{0.26894142136999516, 0.7310585786300049}, 1e-12) {
		t.Fatalf("softmax out %v", dm.Data())
	}
	// torch threshold([-1,0.5,2], 0, -3) → [-3,0.5,2]
	xth, _ := New([]float64{-1, 0.5, 2}, 3)
	dth, _ := Zeros[float64](3)
	if err := ThresholdOut(dth, xth, 0, -3); err != nil {
		t.Fatal(err)
	}
	if !approxF(dth.Data(), []float64{-3, 0.5, 2}, 1e-12) {
		t.Fatalf("threshold out %v", dth.Data())
	}
	// torch softshrink([-2,-0.5,2], lambd=1) → [-1,-0,1]
	xss, _ := New([]float64{-2, -0.5, 2}, 3)
	dss, _ := Zeros[float64](3)
	if err := SoftshrinkOut(dss, xss, 1); err != nil {
		t.Fatal(err)
	}
	if !approxF(dss.Data(), []float64{-1, 0, 1}, 1e-12) {
		t.Fatalf("softshrink out %v", dss.Data())
	}
	// torch smooth_l1_loss([1,2],[1.5,2.5], beta=1) mean → 0.125
	xi, _ := New([]float64{1, 2}, 2)
	ti, _ := New([]float64{1.5, 2.5}, 2)
	dl, _ := Zeros[float64]()
	if err := SmoothL1LossOut(dl, xi, ti, 1, ReduceMean); err != nil {
		t.Fatal(err)
	}
	if !approxF(dl.Data(), []float64{0.125}, 1e-12) {
		t.Fatalf("smooth_l1 out %v", dl.Data())
	}
	// torch upsample_nearest1d([1,2,3] → 6) → [1,1,2,2,3,3]
	xu, _ := New([]float64{1, 2, 3}, 1, 1, 3)
	du, _ := Zeros[float64](1, 1, 6)
	if err := UpsampleNearest1dOut(du, xu, 6); err != nil {
		t.Fatal(err)
	}
	if !approxF(du.Data(), []float64{1, 1, 2, 2, 3, 3}, 1e-12) {
		t.Fatalf("upsample_nearest1d out %v", du.Data())
	}
	// torch upsample_bilinear2d 2×2→1×1 alignCorners=false = 2.5
	x2, _ := New([]float64{1, 2, 3, 4}, 1, 1, 2, 2)
	d2, _ := Zeros[float64](1, 1, 1, 1)
	if err := UpsampleBilinear2dOut(d2, x2, 1, 1, false); err != nil {
		t.Fatal(err)
	}
	if !approxF(d2.Data(), []float64{2.5}, 1e-12) {
		t.Fatalf("upsample_bilinear2d out %v", d2.Data())
	}
	// 错误：beta<0（内核域错误）
	if err := SmoothL1LossOut(nil, xi, ti, -1, ReduceMean); err == nil {
		t.Fatal("smooth_l1 beta<0 must error")
	}
	// 错误：非连续 dst
	sq, _ := New([]float64{1, 2, 3, 4}, 2, 2)
	nc, _ := sq.Transpose(0, 1)
	if err := SoftmaxOut(nc, x, 0); err == nil || !errors.Is(err, ErrShapeMismatch) {
		t.Fatalf("non-contiguous softmax dst: %v", err)
	}
}

// TestOutStackVdotTensordot：组合族代表 — StackOut、VStackOut、RowStackOut、
// VdotOut、TensordotOut、TrilOut、TriuOut。
func TestOutStackVdotTensordot(t *testing.T) {
	a, _ := New([]float64{1, 2}, 2)
	b, _ := New([]float64{3, 4}, 2)
	// torch stack([a,b], dim=0) → [[1,2],[3,4]]
	dst, _ := Zeros[float64](2, 2)
	if err := StackOut(dst, []*Tensor[float64]{a, b}, 0); err != nil {
		t.Fatal(err)
	}
	if !approxF(dst.Data(), []float64{1, 2, 3, 4}, 1e-12) {
		t.Fatalf("stack out %v", dst.Data())
	}
	// torch vstack([a,b]) 对 1-D 输入同 stack(dim=0)
	dv, _ := Zeros[float64](2, 2)
	if err := VStackOut(dv, []*Tensor[float64]{a, b}); err != nil {
		t.Fatal(err)
	}
	if !approxF(dv.Data(), []float64{1, 2, 3, 4}, 1e-12) {
		t.Fatalf("vstack out %v", dv.Data())
	}
	// row_stack.out 同核
	dr, _ := Zeros[float64](2, 2)
	if err := RowStackOut(dr, []*Tensor[float64]{a, b}); err != nil {
		t.Fatal(err)
	}
	if !approxF(dr.Data(), []float64{1, 2, 3, 4}, 1e-12) {
		t.Fatalf("row_stack out %v", dr.Data())
	}
	// torch vdot([1,2],[3,4]) = 11（实数无共轭）
	dvd, _ := Zeros[float64]()
	if err := VdotOut(dvd, a, b); err != nil {
		t.Fatal(err)
	}
	if !approxF(dvd.Data(), []float64{11}, 1e-12) {
		t.Fatalf("vdot out %v", dvd.Data())
	}
	// torch tensordot([[1,2]],[[3],[4]], dims=([1],[0])) = 11
	m1, _ := New([]float64{1, 2}, 1, 2)
	m2, _ := New([]float64{3, 4}, 2, 1)
	dtd, _ := Zeros[float64](1, 1)
	if err := TensordotOut(dtd, m1, m2, []int{1}, []int{0}); err != nil {
		t.Fatal(err)
	}
	if !approxF(dtd.Data(), []float64{11}, 1e-12) {
		t.Fatalf("tensordot out %v", dtd.Data())
	}
	// torch tril([[1,2],[3,4]], 0) → [[1,0],[3,4]]
	mt, _ := New([]float64{1, 2, 3, 4}, 2, 2)
	dtr, _ := Zeros[float64](2, 2)
	if err := TrilOut(dtr, mt, 0); err != nil {
		t.Fatal(err)
	}
	if !approxF(dtr.Data(), []float64{1, 0, 3, 4}, 1e-12) {
		t.Fatalf("tril out %v", dtr.Data())
	}
	// torch triu([[1,2],[3,4]], 0) → [[1,2],[0,4]]
	dtu, _ := Zeros[float64](2, 2)
	if err := TriuOut(dtu, mt, 0); err != nil {
		t.Fatal(err)
	}
	if !approxF(dtu.Data(), []float64{1, 2, 0, 4}, 1e-12) {
		t.Fatalf("triu out %v", dtu.Data())
	}
	// 错误：vdot 维度不一致（内核域错误）
	c, _ := New([]float64{1, 2, 3}, 3)
	if err := VdotOut(nil, a, c); err == nil {
		t.Fatal("vdot length mismatch must error")
	}
}

// TestOutRandomCreation：随机/创建族代表 — RandOut、RandintOut、
// RandintLowOut、RandPermOut、RangeOut、RangeOutInplace、ZerosOut、
// Rad2DegOut、RemainderOut、RenormOut、ReciprocalOut、RsqrtOut。
func TestOutRandomCreation(t *testing.T) {
	// rand.out：写入后元素 ∈ [0,1) 且 dst 改变
	dst, _ := Full(9.9, 4)
	if err := RandOut(dst); err != nil {
		t.Fatal(err)
	}
	for _, v := range dst.Data() {
		if v < 0 || v >= 1 || v == 9.9 {
			t.Fatalf("rand out value %v", v)
		}
	}
	// randint.out：[low, high) 域检查
	di, _ := Zeros[int64](5)
	if err := RandintOut(di, 10, 20); err != nil {
		t.Fatal(err)
	}
	for _, v := range di.Data() {
		if v < 10 || v >= 20 {
			t.Fatalf("randint out value %v", v)
		}
	}
	// randint.low_out：单边界
	dl, _ := Zeros[int64](3)
	if err := RandintLowOut(dl, 5); err != nil {
		t.Fatal(err)
	}
	for _, v := range dl.Data() {
		if v < 0 || v >= 5 {
			t.Fatalf("randint.low out value %v", v)
		}
	}
	// randperm.out：0..n-1 置换
	dp, _ := Zeros[int64](4)
	if err := RandPermOut(dp, 4); err != nil {
		t.Fatal(err)
	}
	seen := map[int64]bool{}
	for _, v := range dp.Data() {
		if v < 0 || v > 3 || seen[v] {
			t.Fatalf("randperm out %v", dp.Data())
		}
		seen[v] = true
	}
	// torch range(1,5,2) → [1,3,5]
	dr, _ := Zeros[float64](3)
	if err := RangeOut(dr, 1, 5, 2); err != nil {
		t.Fatal(err)
	}
	if !approxF(dr.Data(), []float64{1, 3, 5}, 1e-12) {
		t.Fatalf("range out %v", dr.Data())
	}
	// range.out_（resize 形态）同值
	dr2, _ := Zeros[float64](3)
	if err := RangeOutInplace(dr2, 1, 5, 2); err != nil {
		t.Fatal(err)
	}
	if !approxF(dr2.Data(), []float64{1, 3, 5}, 1e-12) {
		t.Fatalf("range.out_ %v", dr2.Data())
	}
	// zeros.out：清零非零 dst
	dz, _ := Full(3.0, 2, 2)
	if err := ZerosOut(dz); err != nil {
		t.Fatal(err)
	}
	if !approxF(dz.Data(), []float64{0, 0, 0, 0}, 1e-12) {
		t.Fatalf("zeros out %v", dz.Data())
	}
	// torch rad2deg(π/2) → 90
	xr, _ := New([]float64{math.Pi / 2}, 1)
	dd, _ := Zeros[float64](1)
	if err := Rad2DegOut(dd, xr); err != nil {
		t.Fatal(err)
	}
	if !approxF(dd.Data(), []float64{90}, 1e-9) {
		t.Fatalf("rad2deg out %v", dd.Data())
	}
	// torch remainder(7, 3) → 1
	xr2, _ := New([]float64{7}, 1)
	y2, _ := New([]float64{3}, 1)
	dm, _ := Zeros[float64](1)
	if err := RemainderOut(dm, xr2, y2); err != nil {
		t.Fatal(err)
	}
	if !approxF(dm.Data(), []float64{1}, 1e-12) {
		t.Fatalf("remainder out %v", dm.Data())
	}
	// torch renorm([[3,4]], p=2, dim=0, maxnorm=1) → [0.6,0.8]
	xrn, _ := New([]float64{3, 4}, 1, 2)
	drn, _ := Zeros[float64](1, 2)
	if err := RenormOut(drn, xrn, 2, 0, 1); err != nil {
		t.Fatal(err)
	}
	if !approxF(drn.Data(), []float64{0.6, 0.8}, 1e-6) {
		t.Fatalf("renorm out %v", drn.Data())
	}
	// torch reciprocal(4) → 0.25
	xrc, _ := New([]float64{4}, 1)
	drc, _ := Zeros[float64](1)
	if err := ReciprocalOut(drc, xrc); err != nil {
		t.Fatal(err)
	}
	if !approxF(drc.Data(), []float64{0.25}, 1e-12) {
		t.Fatalf("reciprocal out %v", drc.Data())
	}
	// torch rsqrt(4) → 0.5
	xrs, _ := New([]float64{4}, 1)
	drs, _ := Zeros[float64](1)
	if err := RsqrtOut(drs, xrs); err != nil {
		t.Fatal(err)
	}
	if !approxF(drs.Data(), []float64{0.5}, 1e-12) {
		t.Fatalf("rsqrt out %v", drs.Data())
	}
	// 错误：randint 空区间（内核域错误）
	derr, _ := Zeros[int64](2)
	if err := RandintOut(derr, 5, 5); err == nil {
		t.Fatal("randint low>=high must error")
	}
	// 错误：形状不一致（RangeOut 长度不符）
	dbad, _ := Zeros[float64](2)
	if err := RangeOut(dbad, 1, 5, 2); !errors.Is(err, ErrShapeMismatch) {
		t.Fatalf("range out shape: %v", err)
	}
}

// TestOutSpecialFamily：special 族代表 — SpecialErfOut、SpecialGammalnOut、
// SpecialDigammaOut、SpecialPsiOut（别名）、XlogyOut、XlogySSelfOut、
// SpecialMultigammalnOut、SpecialI0Out。
func TestOutSpecialFamily(t *testing.T) {
	// torch erf(0.5) = 0.5204998778130465
	x, _ := New([]float64{0.5}, 1)
	d1, _ := Zeros[float64](1)
	if err := SpecialErfOut(d1, x); err != nil {
		t.Fatal(err)
	}
	if !approxF(d1.Data(), []float64{0.5204998778130465}, 1e-12) {
		t.Fatalf("special_erf out %v", d1.Data())
	}
	// torch gammaln(5) = 3.1780538303479458
	x2, _ := New([]float64{5}, 1)
	d2, _ := Zeros[float64](1)
	if err := SpecialGammalnOut(d2, x2); err != nil {
		t.Fatal(err)
	}
	if !approxF(d2.Data(), []float64{3.1780538303479458}, 1e-12) {
		t.Fatalf("special_gammaln out %v", d2.Data())
	}
	// torch digamma(1) = −0.5772156649015328
	x3, _ := New([]float64{1}, 1)
	d3, _ := Zeros[float64](1)
	if err := SpecialDigammaOut(d3, x3); err != nil {
		t.Fatal(err)
	}
	// 仓库 digamma 内核为 A&S 近似，与 torch f64 差 ~2e-9：容差 1e-6
	if !approxF(d3.Data(), []float64{-0.5772156649015328}, 1e-6) {
		t.Fatalf("special_digamma out %v", d3.Data())
	}
	// special_psi.out == special_digamma（别名同核）
	d3b, _ := Zeros[float64](1)
	if err := SpecialPsiOut(d3b, x3); err != nil {
		t.Fatal(err)
	}
	if !approxF(d3b.Data(), d3.Data(), 1e-15) {
		t.Fatalf("psi vs digamma mismatch")
	}
	// torch xlogy(5, e) = 5·ln e = 5（f64 实测 4.9999995，容差 1e-6）
	y, _ := New([]float64{math.E}, 1)
	dx, _ := Zeros[float64](1)
	if _, err := XlogyOut(dx, x2, y); err != nil {
		t.Fatal(err)
	}
	if !approxF(dx.Data(), []float64{5}, 1e-6) {
		t.Fatalf("xlogy out %v", dx.Data())
	}
	// torch xlogy(3, 2) = 3·ln2 = 2.0794415416798357
	dx2, _ := Zeros[float64](1)
	two, _ := New([]float64{2}, 1)
	if err := XlogySSelfOut(dx2, 3.0, two); err != nil {
		t.Fatal(err)
	}
	if !approxF(dx2.Data(), []float64{2.0794415416798357}, 1e-12) {
		t.Fatalf("xlogy.self out %v", dx2.Data())
	}
	// torch multigammaln(4, 1) = lgamma(4) = 1.791759469228055
	x4, _ := New([]float64{4}, 1)
	dm, _ := Zeros[float64](1)
	if err := SpecialMultigammalnOut(dm, x4, 1); err != nil {
		t.Fatal(err)
	}
	if !approxF(dm.Data(), []float64{1.791759469228055}, 1e-12) {
		t.Fatalf("multigammaln out %v", dm.Data())
	}
	// torch i0(1) = 1.2660658777520082
	x5, _ := New([]float64{1}, 1)
	d5, _ := Zeros[float64](1)
	if err := SpecialI0Out(d5, x5); err != nil {
		t.Fatal(err)
	}
	// A&S 多项式近似，与 torch 差 ~3e-8：容差 1e-6
	if !approxF(d5.Data(), []float64{1.2660658777520082}, 1e-6) {
		t.Fatalf("special_i0 out %v", d5.Data())
	}
	// 错误：multigammaln p 越域（内核域错误）
	if err := SpecialMultigammalnOut(nil, x4, 6); err == nil {
		t.Fatal("multigammaln p=6 must error")
	}
	// 错误：形状不一致
	bad, _ := Zeros[float64](2)
	if err := SpecialErfOut(bad, x); !errors.Is(err, ErrShapeMismatch) {
		t.Fatalf("special erf out shape: %v", err)
	}
}

// TestOutStackReuse：复用语义集中断言 — 同一 dst 被两个不同算子先后写入；
// dst==nil 不 panic（torch out=None 合法形态）。
func TestOutStackReuse(t *testing.T) {
	dst, _ := Zeros[float64](2, 2)
	mt, _ := New([]float64{1, 2, 3, 4}, 2, 2)
	if err := TrilOut(dst, mt, 0); err != nil {
		t.Fatal(err)
	}
	if !approxF(dst.Data(), []float64{1, 0, 3, 4}, 1e-12) {
		t.Fatalf("tril into shared dst %v", dst.Data())
	}
	if err := TriuOut(dst, mt, 0); err != nil {
		t.Fatal(err)
	}
	if !approxF(dst.Data(), []float64{1, 2, 0, 4}, 1e-12) {
		t.Fatalf("triu over tril in shared dst %v", dst.Data())
	}
	if err := TanOut(nil, mt); err != nil {
		t.Fatal(err)
	}
}

// TestXlogyOutPins: 探针 xlogy([2,0],[4,1],out) → [2.772588722239781, 0]
// 写入并返回 dst；标量变体同核。
func TestXlogyOutPins(t *testing.T) {
	dst, _ := tensorFrom(make([]float64, 2), []int{2})
	x := mfF(t, []float64{2, 0}, 2)
	y := mfF(t, []float64{4, 1}, 2)
	ret, err := XlogyOut(dst, x, y)
	if err != nil || ret != dst {
		t.Fatalf("self=%v err=%v", ret == dst, err)
	}
	if !approxF(dst.Data(), []float64{2.772588722239781, 0}, 1e-12) {
		t.Fatalf("xlogy out %v", dst.Data())
	}
	// 方法形态（dst 收报者）。
	d2, _ := tensorFrom(make([]float64, 2), []int{2})
	if _, err := d2.XlogyOut(x, y); err != nil {
		t.Fatal(err)
	}
	if !approxF(d2.Data(), dst.Data(), 0) {
		t.Fatalf("xlogy out method %v", d2.Data())
	}
	// Self/Other 标量变体。
	ds, _ := tensorFrom(make([]float64, 2), []int{2})
	if _, err := XlogyOutSelf(ds, 2.0, y); err != nil {
		t.Fatal(err)
	}
	if !approxF(ds.Data(), []float64{2.772588722239781, 0}, 1e-12) {
		t.Fatalf("xlogy out self %v", ds.Data())
	}
	do, _ := tensorFrom(make([]float64, 2), []int{2})
	if _, err := XlogyOutOther(do, x, 4.0); err != nil {
		t.Fatal(err)
	}
	if !approxF(do.Data(), []float64{2.772588722239781, 0}, 1e-12) {
		t.Fatalf("xlogy out other %v", do.Data())
	}
	// dst 存储不足报错。
	small, _ := tensorFrom(make([]float64, 1), []int{1})
	if _, err := XlogyOut(small, x, y); err == nil {
		t.Fatal("dst storage too small must error")
	}
}

// TestOutFinalFused：融合/scatter/结构件（探针：_add_relu relu([−1,2]+
// [1,3]) = [0,5]；scatter_reduce zeros(2,2)、idx [[0,0],[1,0]]、src
// [[1,2],[3,4]]、sum include_self → [[1,6],[3,0]]）。
func TestOutFinalFused(t *testing.T) {
	// AddReluOut
	dst := outZeros(t, 2)
	if err := AddReluOut(dst, outF64(t, []float64{-1, 2}, 2), outF64(t, []float64{1, 3}, 2)); err != nil {
		t.Fatal(err)
	}
	outWant(t, dst.Data(), []float64{0, 5}, 1e-12, "_add_relu.out")
	// ScatterReduceOut
	idx, _ := New([]int64{0, 0, 1, 0}, 2, 2)
	src, _ := New([]float64{1, 2, 3, 4}, 2, 2)
	d2 := outZeros(t, 2, 2)
	if err := ScatterReduceOut(d2, outZeros(t, 2, 2), 0, idx, src, "sum", true); err != nil {
		t.Fatal(err)
	}
	outWant(t, d2.Data(), []float64{1, 6, 3, 0}, 1e-12, "scatter_reduce.two_out")
	// NonzeroStaticOut（探针 [0,1,0,2] size=2 → [[1],[3]]）
	dn, _ := Zeros[int64](2, 1)
	if err := NonzeroStaticOut(dn, outF64(t, []float64{0, 1, 0, 2}, 4), 2); err != nil {
		t.Fatal(err)
	}
	if got := dn.Data(); got[0] != 1 || got[1] != 3 {
		t.Fatalf("nonzero_static.out %v", got)
	}
	// RReluWithNoiseOut（eval 态 slope=(0.125+1/3)/2=0.229166…，噪声缓冲不动）
	x := outF64(t, []float64{-1, 2}, 2)
	noise, _ := Zeros[float64](2)
	dr := outZeros(t, 2)
	if err := RReluWithNoiseOut(dr, x, 0.125, 0.3333333333333333, false, noise); err != nil {
		t.Fatal(err)
	}
	outWant(t, dr.Data(), []float64{-0.22916666666666666, 2}, 1e-9, "rrelu eval")
	if noise.Data()[0] != 0 || noise.Data()[1] != 0 {
		t.Fatalf("eval noise must stay untouched: %v", noise.Data())
	}
	// train 态：noise 写 slope/1
	if err := RReluWithNoiseOut(dr, x, 0.25, 0.5, true, noise); err != nil {
		t.Fatal(err)
	}
	if noise.Data()[1] != 1 {
		t.Fatalf("train noise x>=0 must be 1: %v", noise.Data())
	}
	if noise.Data()[0] < 0.25 || noise.Data()[0] > 0.5 {
		t.Fatalf("train noise slope out of range: %v", noise.Data()[0])
	}
}

// TestOutFinalHistogram：直方图双 dst（探针 [0.5,0.7,1.2,5.5,3.3] bins=3
// range=(0,6) → hist [3,1,1]、edges [0,2,4,6]；tensor edges [0,1,3] →
// hist [1,2]）。
func TestOutFinalHistogram(t *testing.T) {
	x := outF64(t, []float64{0.5, 0.7, 1.2, 5.5, 3.3}, 5)
	dh, _ := Zeros[float64](3)
	de, _ := Zeros[float64](4)
	if err := HistogramBinsCtsOut(dh, de, x, 3, 0, 6); err != nil {
		t.Fatal(err)
	}
	outWant(t, dh.Data(), []float64{3, 1, 1}, 1e-12, "hist bin_ct")
	outWant(t, de.Data(), []float64{0, 2, 4, 6}, 1e-12, "edges bin_ct")
	// tensor edges
	edges, _ := New([]float64{0, 1, 3}, 3)
	x2 := outF64(t, []float64{0.5, 1.5, 2.5}, 3)
	dh2, _ := Zeros[float64](2)
	de2, _ := Zeros[float64](3)
	if err := HistogramBinsTensorOut(dh2, de2, x2, edges); err != nil {
		t.Fatal(err)
	}
	outWant(t, dh2.Data(), []float64{1, 2}, 1e-12, "hist bins_tensor")
	outWant(t, de2.Data(), []float64{0, 1, 3}, 1e-12, "edges bins_tensor")
	// 第二段 dst 形状不符要报错
	badEdges, _ := Zeros[float64](3)
	if err := HistogramBinsCtsOut(dh, badEdges, x, 3, 0, 6); err == nil {
		t.Fatal("edges shape mismatch must error")
	}
}

// TestOutFinalLinalg：ormqr（探针 geqrf([[1,2],[3,4]]) 后 ormqr(ones(2,2))
// = [[-1.2649,-1.2649],[-0.6325,-0.6325]]）与 ldl_factor_ex 三 dst（探针
// [[4,1],[1,3]] → LD [[4,0],[0.25,2.75]]、piv [1,2]、info 0；零矩阵 →
// info=1）。
func TestOutFinalLinalg(t *testing.T) {
	// ormqr 的 input 是 geqrf 的输出 A/tau（torch 探针 geqrf([[1,2],[3,4]])
	// 后 ormqr(ones(2,2)) = [[-1.2649,-1.2649],[-0.6325,-0.6325]]）。
	a0, _ := New([]float64{1, 2, 3, 4}, 2, 2)
	g, tau, err := Geqrf(a0)
	if err != nil {
		t.Fatal(err)
	}
	other, _ := New([]float64{1, 1, 1, 1}, 2, 2)
	do, _ := Zeros[float64](2, 2)
	if err := OrmqrOut(do, g, tau, other, true, false); err != nil {
		t.Fatal(err)
	}
	outWant(t, do.Data(), []float64{-1.2649110640673518, -1.2649110640673518, -0.6324555320336759, -0.6324555320336759}, 1e-9, "ormqr.out")
	// LdlFactorExOut（正常矩阵）
	b, _ := New([]float64{4, 1, 1, 3}, 2, 2)
	dld, _ := Zeros[float64](2, 2)
	dpiv, _ := Zeros[int64](2)
	dinfo, _ := Zeros[int64]()
	if err := LdlFactorExOut(dld, dpiv, dinfo, b); err != nil {
		t.Fatal(err)
	}
	outWant(t, dld.Data(), []float64{4, 0, 0.25, 2.75}, 1e-12, "ldl LD")
	if dpiv.Data()[0] != 1 || dpiv.Data()[1] != 2 {
		t.Fatalf("ldl piv %v", dpiv.Data())
	}
	if dinfo.Data()[0] != 0 {
		t.Fatalf("ldl info %v", dinfo.Data())
	}
	// 零主元 → info=1（check_errors=False 姿态，探针钉）
	z, _ := Zeros[float64](2, 2)
	dld2, _ := Zeros[float64](2, 2)
	dpiv2, _ := Zeros[int64](2)
	dinfo2, _ := Zeros[int64]()
	if err := LdlFactorExOut(dld2, dpiv2, dinfo2, z); err != nil {
		t.Fatal(err)
	}
	if dinfo2.Data()[0] != 1 {
		t.Fatalf("ldl zero pivot info %v, want 1", dinfo2.Data())
	}
	// 第三段 dst 形状不符要报错（batch info 形状）
	badInfo, _ := Zeros[int64](2)
	if err := LdlFactorExOut(dld, dpiv, badInfo, b); err == nil {
		t.Fatal("info shape mismatch must error")
	}
}

// TestOutFinalLogspaceMixed：logspace 混合边界（探针 logspace(0, tensor(2),
// 3) 与 logspace(tensor(0), 2, 3) 均 [1,10,100]）。
func TestOutFinalLogspaceMixed(t *testing.T) {
	// 0-D 张量端点（scalar0Of 拒 rank-N，沿 LinspaceST 约定）
	e0, _ := New([]float64{2})
	d1 := outZeros(t, 3)
	if err := LogspaceSTOut(d1, 0, e0, 3, 10); err != nil {
		t.Fatal(err)
	}
	outWant(t, d1.Data(), []float64{1, 10, 100}, 1e-9, "logspace ST")
	s0, _ := New([]float64{0})
	d2 := outZeros(t, 3)
	if err := LogspaceTSOut(d2, s0, 2, 3, 10); err != nil {
		t.Fatal(err)
	}
	outWant(t, d2.Data(), []float64{1, 10, 100}, 1e-9, "logspace TS")
	// 非 0-D 端点报错（scalar0Of 沿 LinspaceST 约定拒 rank-N）
	bad, _ := New([]float64{1, 2}, 2)
	if err := LogspaceSTOut(d1, 0, bad, 3, 10); err == nil {
		t.Fatal("non-0-D end must error")
	}
	// base<=0 报错沿基核
	if err := LogspaceTSOut(d2, s0, 2, 3, 0); err == nil {
		t.Fatal("base 0 must error")
	}
}

// TestOutFinalSpecialXS：special x_scalar_out 12 条（探针 x=0.5、
// n=[0,1,2,3]；shifted 变体走 2x−1=0 中心）。
func TestOutFinalSpecialXS(t *testing.T) {
	ns, _ := New([]int64{0, 1, 2, 3}, 4)
	cases := []struct {
		name string
		f    func(*Tensor[float64], float64, *Tensor[int64]) error
		want []float64
	}{
		{"chebT", SpecialChebyshevPolynomialTXSOut, []float64{1, 0.5, -0.5, -1}},
		{"chebU", SpecialChebyshevPolynomialUXSOut, []float64{1, 1, 0, -1}},
		{"chebV", SpecialChebyshevPolynomialVXSOut, []float64{1, 0, -1, -1}},
		{"chebW", SpecialChebyshevPolynomialWXSOut, []float64{1, 2, 1, -1}},
		{"hermH", SpecialHermitePolynomialHXSOut, []float64{1, 1, -1, -5}},
		{"hermHe", SpecialHermitePolynomialHeXSOut, []float64{1, 0.5, -0.75, -1.375}},
		{"lagL", SpecialLaguerrePolynomialLXSOut, []float64{1, 0.5, 0.125, -0.14583333333333334}},
		{"legP", SpecialLegendrePolynomialPXSOut, []float64{1, 0.5, -0.125, -0.4375}},
		{"shiftT", SpecialShiftedChebyshevPolynomialTXSOut, []float64{1, 0, -1, 0}},
		{"shiftU", SpecialShiftedChebyshevPolynomialUXSOut, []float64{1, 0, -1, 0}},
		{"shiftV", SpecialShiftedChebyshevPolynomialVXSOut, []float64{1, -1, -1, 1}},
		{"shiftW", SpecialShiftedChebyshevPolynomialWXSOut, []float64{1, 1, -1, -1}},
	}
	for _, c := range cases {
		d := outZeros(t, 4)
		if err := c.f(d, 0.5, ns); err != nil {
			t.Fatalf("%s: %v", c.name, err)
		}
		outWant(t, d.Data(), c.want, 1e-9, c.name)
	}
	// 负 n → 0（探针钉）
	neg, _ := New([]int64{-1}, 1)
	d := outZeros(t, 1)
	if err := SpecialChebyshevPolynomialTXSOut(d, 0.5, neg); err != nil {
		t.Fatal(err)
	}
	outWant(t, d.Data(), []float64{0}, 0, "negative n -> 0")
	// n 形状决定输出形状（探针标量广播）
	n1, _ := New([]int64{2}, 1)
	d1 := outZeros(t, 1)
	if err := SpecialChebyshevPolynomialTXSOut(d1, 0.5, n1); err != nil {
		t.Fatal(err)
	}
	if !shapeEq(d1.Impl.Sizes, []int{1}) {
		t.Fatalf("x_scalar shape %v", d1.Impl.Sizes)
	}
}

// TestOutFinalListOut：list 输出件（探针 arange12 reshape(3,4)：split 2
// dim0 → 两段；split_with_sizes [2,4] dim1；unbind dim0 → 三段 [4]；out
// 列表长度不符 → 报错）。
func TestOutFinalListOut(t *testing.T) {
	mk := func(vals []float64, sizes ...int) *Tensor[float64] {
		t.Helper()
		tt, err := New(vals, sizes...)
		if err != nil {
			t.Fatal(err)
		}
		return tt
	}
	x := mk([]float64{0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11}, 3, 4)
	// SplitCopyTensorOut：split_size=2 dim=0 → 段 [2,1]
	d1, _ := Zeros[float64](2, 4)
	d2, _ := Zeros[float64](1, 4)
	if err := SplitCopyTensorOut([]*Tensor[float64]{d1, d2}, x, 2, 0); err != nil {
		t.Fatal(err)
	}
	outWant(t, d1.Data(), []float64{0, 1, 2, 3, 4, 5, 6, 7}, 0, "split_copy seg0")
	outWant(t, d2.Data(), []float64{8, 9, 10, 11}, 0, "split_copy seg1")
	// SplitWithSizesCopyOut：[3,4] 沿 dim1 取 [2,2] → 段 [3,2] ×2
	wa, _ := Zeros[float64](3, 2)
	wb, _ := Zeros[float64](3, 2)
	if err := SplitWithSizesCopyOut([]*Tensor[float64]{wa, wb}, x, []int{2, 2}, 1); err != nil {
		t.Fatal(err)
	}
	outWant(t, wa.Data(), []float64{0, 1, 4, 5, 8, 9}, 0, "sws seg0")
	outWant(t, wb.Data(), []float64{2, 3, 6, 7, 10, 11}, 0, "sws seg1")
	// UnbindCopyIntOut：dim=0 → 三段 [4]
	u := make([]*Tensor[float64], 3)
	for i := range u {
		u[i], _ = Zeros[float64](4)
	}
	if err := UnbindCopyIntOut(u, x, 0); err != nil {
		t.Fatal(err)
	}
	outWant(t, u[0].Data(), []float64{0, 1, 2, 3}, 0, "unbind seg0")
	outWant(t, u[2].Data(), []float64{8, 9, 10, 11}, 0, "unbind seg2")
	// 段数不符报错（torch 探针 "expected an out= argument of size 3"）
	if err := SplitCopyTensorOut([]*Tensor[float64]{d1}, x, 2, 0); err == nil {
		t.Fatal("dst list too short must error")
	}
	// 段形状不符报错（unbind 段 5 元素）
	bad, _ := Zeros[float64](5)
	if err := UnbindCopyIntOut([]*Tensor[float64]{bad, bad, bad}, x, 0); err == nil {
		t.Fatal("unbind dst shape mismatch must error")
	}
	// 基础算子先失败（split sizes 不取尽）不写 dst
	if err := SplitWithSizesCopyOut([]*Tensor[float64]{wa, wb}, x, []int{2, 3}, 1); err == nil {
		t.Fatal("sizes not exhausting dim must error")
	}
}

// TestOutFinalUpsample：upsample 残尾（探针 nearest-exact 1d arange4 → 6 =
// [0,1,1,2,3,3]；area 2×2 → 4×4 四角 [0,0,1,1]；bilinear AA 2×2 → 4×4 首行
// [0,0.25,0.75,1]）。
func TestOutFinalUpsample(t *testing.T) {
	// UpsampleNearestExact1dOut
	x1 := outF64(t, []float64{0, 1, 2, 3}, 1, 1, 4)
	d1 := outZeros(t, 1, 1, 6)
	if err := UpsampleNearestExact1dOut(d1, x1, 6); err != nil {
		t.Fatal(err)
	}
	outWant(t, d1.Data(), []float64{0, 1, 1, 2, 3, 3}, 0, "nearest_exact1d")
	// UpsampleInterArea2dOut
	x2 := outF64(t, []float64{0, 1, 2, 3}, 1, 1, 2, 2)
	d2 := outZeros(t, 1, 1, 4, 4)
	if err := UpsampleInterArea2dOut(d2, x2, 4, 4); err != nil {
		t.Fatal(err)
	}
	outWant(t, d2.Data(), []float64{0, 0, 1, 1, 0, 0, 1, 1, 2, 2, 3, 3, 2, 2, 3, 3}, 0, "inter_area2d")
	// UpsampleBilinear2dAAOut
	d3 := outZeros(t, 1, 1, 4, 4)
	if err := UpsampleBilinear2dAAOut(d3, x2, 4, 4, false); err != nil {
		t.Fatal(err)
	}
	outWant(t, d3.Data()[:4], []float64{0, 0.25, 0.75, 1}, 1e-6, "bilinear AA row0")
	// UpsampleNearestExact2d/3dOut 烟雾
	d4 := outZeros(t, 1, 1, 4, 4)
	if err := UpsampleNearestExact2dOut(d4, x2, 4, 4); err != nil {
		t.Fatal(err)
	}
	if d4.Data()[0] != 0 || d4.Data()[15] != 3 {
		t.Fatalf("nearest_exact2d %v", d4.Data())
	}
	x3 := outF64(t, []float64{1, 2, 3, 4}, 1, 1, 1, 2, 2)
	d5 := outZeros(t, 1, 1, 2, 2, 4)
	if err := UpsampleNearestExact3dOut(d5, x3, 2, 2, 4); err != nil {
		t.Fatal(err)
	}
	if d5.Data()[0] != 1 || d5.Data()[15] != 4 {
		t.Fatalf("nearest_exact3d %v", d5.Data())
	}
	// 形状不符报错
	bad := outZeros(t, 1, 1, 5)
	if err := UpsampleNearestExact1dOut(bad, x1, 6); err == nil {
		t.Fatal("dst shape mismatch must error")
	}
}
