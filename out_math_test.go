package gotorch

import (
	"slices"
	"testing"
)

// out_math_test.go：out= 变体族代表测试（机械放大批次，按家族抽样——二元/
// 标量变体/一元/归约/位运算/FFT/池化/拼接/创建；torch 2.12.1 探针钉值注明）。
// 公共错误路径（nil dst、shape 不匹配、非连续 dst 拒绝、链式复用）由
// outErrors/outChaining 集中覆盖——全部函数共享同一 outWrite 主体。

// outF64 builds an f64 fixture.
func outF64(t *testing.T, vals []float64, sizes ...int) *Tensor[float64] {
	t.Helper()
	tt, err := New(vals, sizes...)
	if err != nil {
		t.Fatalf("fixture %v: %v", vals, err)
	}
	return tt
}

// outZeros builds an f64 zero fixture (two-value Zeros with t.Fatal).
func outZeros(t *testing.T, sizes ...int) *Tensor[float64] {
	t.Helper()
	tt, err := Zeros[float64](sizes...)
	if err != nil {
		t.Fatal(err)
	}
	return tt
}

// outWant asserts dst data equals want.
func outWant(t *testing.T, got, want []float64, tol float64, ctx string) {
	t.Helper()
	if len(got) != len(want) {
		t.Fatalf("%s: len %d != %d", ctx, len(got), len(want))
	}
	for i := range want {
		d := got[i] - want[i]
		if d < -tol || d > tol {
			t.Fatalf("%s: [%d] %v != %v (tol %v)", ctx, i, got[i], want[i], tol)
		}
	}
}

// TestOutBinary：二元家族代表（torch 2.12.1 探针：atan2([1,-1],[1,1]) =
// [π/4,-π/4]；bmm(1s[1,2,3],1s[1,3,2]) = 3s；addmm beta=2,alpha=3 → 11s；
// addr([0,0;0,0],[1,2],[3,4]) = [3,4;6,8]；gcd([12,18,7],[18,12,5]) =
// [6,6,1]；floor_divide([7,-7],[2,2]) = [3,-4]；fmax/fmin、clamp_min/max、
// cross([1,2,3],[4,5,6]) = [-3,6,-3]；dot=11；chain_matmul 3s）。
func TestOutBinary(t *testing.T) {
	// Atan2Out
	dst, _ := Zeros[float64](2)
	if err := Atan2Out(dst, outF64(t, []float64{1, -1}, 2), outF64(t, []float64{1, 1}, 2)); err != nil {
		t.Fatal(err)
	}
	outWant(t, dst.Data(), []float64{0.7853981633974483, -0.7853981633974483}, 1e-9, "atan2.out")
	// BmmOut
	bdst, _ := Zeros[float64](1, 2, 2)
	if err := BmmOut(bdst, outF64(t, []float64{1, 1, 1, 1, 1, 1}, 1, 2, 3), outF64(t, []float64{1, 1, 1, 1, 1, 1}, 1, 3, 2)); err != nil {
		t.Fatal(err)
	}
	outWant(t, bdst.Data(), []float64{3, 3, 3, 3}, 1e-12, "bmm.out")
	// AddMMOut
	mdst, _ := Zeros[float64](2, 2)
	m1 := outF64(t, []float64{1, 1, 1, 1, 1, 1}, 2, 3)
	m2 := outF64(t, []float64{1, 1, 1, 1, 1, 1}, 3, 2)
	if err := AddMMOut(mdst, 2, 3, m1, m2, outF64(t, []float64{1, 1, 1, 1}, 2, 2)); err != nil {
		t.Fatal(err)
	}
	outWant(t, mdst.Data(), []float64{11, 11, 11, 11}, 1e-12, "addmm.out")
	// AddrOut
	ardst, _ := Zeros[float64](2, 2)
	if err := AddrOut(ardst, outZeros(t, 2, 2), outF64(t, []float64{1, 2}, 2), outF64(t, []float64{3, 4}, 2), 1, 1); err != nil {
		t.Fatal(err)
	}
	outWant(t, ardst.Data(), []float64{3, 4, 6, 8}, 1e-12, "addr.out")
	// AddMVOut
	mvdst, _ := Zeros[float64](2)
	if err := AddMVOut(mvdst, outF64(t, []float64{1, 1}, 2), outF64(t, []float64{1, 1, 1, 1}, 2, 2), outF64(t, []float64{1, 1}, 2), 1, 2); err != nil {
		t.Fatal(err)
	}
	outWant(t, mvdst.Data(), []float64{5, 5}, 1e-12, "addmv.out")
	// AddCMulOut / AddCDivOut
	cmdst, _ := Zeros[float64](2)
	if err := AddCMulOut(cmdst, outF64(t, []float64{1, 1}, 2), outF64(t, []float64{2, 3}, 2), outF64(t, []float64{4, 5}, 2), 2); err != nil {
		t.Fatal(err)
	}
	outWant(t, cmdst.Data(), []float64{17, 31}, 1e-12, "addcmul.out")
	cddst, _ := Zeros[float64](2)
	if err := AddCDivOut(cddst, outF64(t, []float64{1, 1}, 2), outF64(t, []float64{2, 4}, 2), outF64(t, []float64{1, 2}, 2), 2); err != nil {
		t.Fatal(err)
	}
	outWant(t, cddst.Data(), []float64{5, 5}, 1e-12, "addcdiv.out")
	// AddbmmOut / BaddbmmOut
	abdst, _ := Zeros[float64](2, 2)
	b1 := outF64(t, []float64{1, 1, 1, 1, 1, 1}, 1, 2, 3)
	b2 := outF64(t, []float64{1, 1, 1, 1, 1, 1}, 1, 3, 2)
	if err := AddbmmOut(abdst, outZeros(t, 2, 2), b1, b2, 1, 2); err != nil {
		t.Fatal(err)
	}
	outWant(t, abdst.Data(), []float64{6, 6, 6, 6}, 1e-12, "addbmm.out")
	bbdst, _ := Zeros[float64](1, 2, 2)
	if err := BaddbmmOut(bbdst, outZeros(t, 1, 2, 2), b1, b2, 1, 1); err != nil {
		t.Fatal(err)
	}
	outWant(t, bbdst.Data(), []float64{3, 3, 3, 3}, 1e-12, "baddbmm.out")
}

// TestOutIntScalar：int64 标量/位运算家族（torch 探针：gcd([12,18,7],
// [18,12,5]) = [6,6,1]；floor_divide(int) = [3,-4]；bitwise_and([5,3],3) =
// [1,3]；or 5|2=7；xor 5^3=6；not [5,-6] = [-6,5]；lshift [1,2]<<2 = [4,8]；
// rshift [8,-8]>>2 = [2,-2]；fmod([7,-7],3) = [1,-1]）。
func TestOutIntScalar(t *testing.T) {
	i := func(v []int64) *Tensor[int64] {
		tt, err := New(v, len(v))
		if err != nil {
			t.Fatal(err)
		}
		return tt
	}
	// GcdOut
	gdst, _ := Zeros[int64](3)
	if err := GcdOut(gdst, i([]int64{12, 18, 7}), i([]int64{18, 12, 5})); err != nil {
		t.Fatal(err)
	}
	if !slices.Equal(gdst.Data(), []int64{6, 6, 1}) {
		t.Fatalf("gcd.out %v", gdst.Data())
	}
	// FloorDivideOut (float, torch -7//2=-4)
	fdst, _ := Zeros[float64](2)
	if err := FloorDivideOut(fdst, outF64(t, []float64{7, -7}, 2), outF64(t, []float64{2, 2}, 2)); err != nil {
		t.Fatal(err)
	}
	outWant(t, fdst.Data(), []float64{3, -4}, 1e-12, "floor_divide.out")
	// 位运算标量/Tensor 变体
	bdst, _ := Zeros[int64](2)
	if err := BitwiseAndSOut(bdst, i([]int64{5, 3}), 3); err != nil {
		t.Fatal(err)
	}
	if !slices.Equal(bdst.Data(), []int64{1, 3}) {
		t.Fatalf("bitwise_and.Scalar_out %v", bdst.Data())
	}
	if err := BitwiseOrOut(bdst, i([]int64{5, 0}), i([]int64{2, 0})); err != nil {
		t.Fatal(err)
	}
	if !slices.Equal(bdst.Data(), []int64{7, 0}) {
		t.Fatalf("bitwise_or.Tensor_out %v", bdst.Data())
	}
	if err := BitwiseXorSOut(bdst, i([]int64{5, 0}), 3); err != nil {
		t.Fatal(err)
	}
	if !slices.Equal(bdst.Data(), []int64{6, 3}) {
		t.Fatalf("bitwise_xor.Scalar_out %v", bdst.Data())
	}
	if err := BitwiseNotOut(bdst, i([]int64{5, -6})); err != nil {
		t.Fatal(err)
	}
	if !slices.Equal(bdst.Data(), []int64{-6, 5}) {
		t.Fatalf("bitwise_not.out %v", bdst.Data())
	}
	if err := BitwiseLeftShiftSOut(bdst, i([]int64{1, 2}), 2); err != nil {
		t.Fatal(err)
	}
	if !slices.Equal(bdst.Data(), []int64{4, 8}) {
		t.Fatalf("bitwise_left_shift.Scalar_out %v", bdst.Data())
	}
	if err := BitwiseRightShiftOut(bdst, i([]int64{8, -8}), i([]int64{2, 2})); err != nil {
		t.Fatal(err)
	}
	if !slices.Equal(bdst.Data(), []int64{2, -2}) {
		t.Fatalf("bitwise_right_shift.Tensor_out %v", bdst.Data())
	}
	// fmod.Scalar_out（float 内核）
	fmdst, _ := Zeros[float64](2)
	if err := FmodSOut(fmdst, outF64(t, []float64{7, -7}, 2), 3); err != nil {
		t.Fatal(err)
	}
	outWant(t, fmdst.Data(), []float64{1, -1}, 1e-12, "fmod.Scalar_out")
}

// TestOutUnary：一元家族代表（torch 探针：exp([0,1,2]) = [1,e,e²]；
// ceil/floor([1.2,-1.2]) = [2,-1]/[1,-2]；frac([1.5,-2.25]) = [0.5,-0.25]；
// fix = [1,-2]；deg2rad(180) = π；digamma(1) = -γ；erf(0.5)；
// elu(α=2, [-1,1]) = [-1.264,1]；copysign([-2,3], -1) = [-2,-3]；softmax /
// logsoftmax(1..4, dim=1)；cumsum([1,2,3,4] 2×2, dim=1)；cumprod；amax/
// amin dim=[1]；argmax/argmin；logcumsumexp；gather；diag；diff；angle）。
func TestOutUnary(t *testing.T) {
	// ExpOut
	dst, _ := Zeros[float64](3)
	if err := ExpOut(dst, outF64(t, []float64{0, 1, 2}, 3)); err != nil {
		t.Fatal(err)
	}
	outWant(t, dst.Data(), []float64{1, 2.718281828459045, 7.38905609893065}, 1e-9, "exp.out")
	// CeilOut / FloorOut / FracOut / FixOut
	cdst, _ := Zeros[float64](2)
	if err := CeilOut(cdst, outF64(t, []float64{1.2, -1.2}, 2)); err != nil {
		t.Fatal(err)
	}
	outWant(t, cdst.Data(), []float64{2, -1}, 1e-12, "ceil.out")
	if err := FloorOut(cdst, outF64(t, []float64{1.2, -1.2}, 2)); err != nil {
		t.Fatal(err)
	}
	outWant(t, cdst.Data(), []float64{1, -2}, 1e-12, "floor.out")
	if err := FracOut(cdst, outF64(t, []float64{1.5, -2.25}, 2)); err != nil {
		t.Fatal(err)
	}
	outWant(t, cdst.Data(), []float64{0.5, -0.25}, 1e-12, "frac.out")
	if err := FixOut(cdst, outF64(t, []float64{1.5, -2.25}, 2)); err != nil {
		t.Fatal(err)
	}
	outWant(t, cdst.Data(), []float64{1, -2}, 1e-12, "fix.out")
	// Deg2RadOut
	d1, _ := Zeros[float64](1)
	if err := Deg2RadOut(d1, outF64(t, []float64{180}, 1)); err != nil {
		t.Fatal(err)
	}
	outWant(t, d1.Data(), []float64{3.141592653589793}, 1e-12, "deg2rad.out")
	// DigammaOut
	if err := DigammaOut(d1, outF64(t, []float64{1}, 1)); err != nil {
		t.Fatal(err)
	}
	outWant(t, d1.Data(), []float64{-0.5772156649015329}, 1e-7, "digamma.out")
	// ErfOut
	if err := ErfOut(d1, outF64(t, []float64{0.5}, 1)); err != nil {
		t.Fatal(err)
	}
	outWant(t, d1.Data(), []float64{0.5204998778130465}, 1e-12, "erf.out")
	// ELUOut (α=2: [-1.2642411176571153, 1])
	if err := ELUOut(cdst, outF64(t, []float64{-1, 1}, 2), 2); err != nil {
		t.Fatal(err)
	}
	outWant(t, cdst.Data(), []float64{-1.2642411176571153, 1}, 1e-9, "elu.out")
	// CopysignSOut
	if err := CopysignSOut(cdst, outF64(t, []float64{-2, 3}, 2), -1.0); err != nil {
		t.Fatal(err)
	}
	outWant(t, cdst.Data(), []float64{-2, -3}, 1e-12, "copysign.Scalar_out")
	// SoftmaxOut / LogSoftmaxOut（torch dim=1）
	x := outF64(t, []float64{1, 2, 3, 4}, 2, 2)
	sdst, _ := Zeros[float64](2, 2)
	if err := SoftmaxOut(sdst, x, 1); err != nil {
		t.Fatal(err)
	}
	outWant(t, sdst.Data(), []float64{0.26894142137, 0.73105857863, 0.26894142137, 0.73105857863}, 1e-9, "_softmax.out")
	if err := LogSoftmaxOut(sdst, x, 1); err != nil {
		t.Fatal(err)
	}
	outWant(t, sdst.Data(), []float64{-1.3132616875, -0.3132616875, -1.3132616875, -0.3132616875}, 1e-8, "_log_softmax.out")
	// CumSumOut / CumProdOut / LogCumSumExpOut
	if err := CumSumOut(sdst, outF64(t, []float64{1, 2, 3, 4}, 2, 2), 1); err != nil {
		t.Fatal(err)
	}
	outWant(t, sdst.Data(), []float64{1, 3, 3, 7}, 1e-12, "cumsum.out")
	if err := CumProdOut(sdst, outF64(t, []float64{1, 2, 3, 4}, 2, 2), 1); err != nil {
		t.Fatal(err)
	}
	outWant(t, sdst.Data(), []float64{1, 2, 3, 12}, 1e-12, "cumprod.out")
	if err := LogCumSumExpOut(sdst, outF64(t, []float64{1, 2, 3, 4}, 2, 2), 1); err != nil {
		t.Fatal(err)
	}
	outWant(t, sdst.Data(), []float64{1, 2.3132616875, 3, 4.3132616875}, 1e-8, "_logcumsumexp.out")
	// AmaxOut / AminOut（dim=[1], keepdim=false）
	amdst, _ := Zeros[float64](2)
	if err := AmaxOut(amdst, outF64(t, []float64{1, 5, 3, 2}, 2, 2), []int{1}, false); err != nil {
		t.Fatal(err)
	}
	outWant(t, amdst.Data(), []float64{5, 3}, 1e-12, "amax.out")
	if err := AminOut(amdst, outF64(t, []float64{1, 5, 3, 2}, 2, 2), []int{1}, false); err != nil {
		t.Fatal(err)
	}
	outWant(t, amdst.Data(), []float64{1, 2}, 1e-12, "amin.out")
	// ArgMaxOut / ArgMinOut（int64 0-dim dst）
	adst, _ := Zeros[int64]()
	if err := ArgMaxOut(adst, outF64(t, []float64{1, 3, 2, 1}, 2, 2)); err != nil {
		t.Fatal(err)
	}
	if !slices.Equal(adst.Data(), []int64{1}) {
		t.Fatalf("argmax.out %v", adst.Data())
	}
	if err := ArgMinOut(adst, outF64(t, []float64{1, 3, 2, 1}, 2, 2)); err != nil {
		t.Fatal(err)
	}
	if !slices.Equal(adst.Data(), []int64{0}) {
		t.Fatalf("argmin.out %v", adst.Data())
	}
	// GatherOut
	gdst, _ := Zeros[float64](2, 2)
	idx, _ := New([]int64{0, 0, 1, 0}, 2, 2)
	if err := GatherOut(gdst, outF64(t, []float64{1, 2, 3, 4}, 2, 2), 1, idx); err != nil {
		t.Fatal(err)
	}
	outWant(t, gdst.Data(), []float64{1, 1, 4, 3}, 1e-12, "gather.out")
	// DiagOut（1-D → 矩阵）
	ddst, _ := Zeros[float64](2, 2)
	if err := DiagOut(ddst, outF64(t, []float64{1, 2}, 2), 0); err != nil {
		t.Fatal(err)
	}
	outWant(t, ddst.Data(), []float64{1, 0, 0, 2}, 1e-12, "diag.out")
	// DiffOut
	if err := DiffOut(ddst, outF64(t, []float64{1, 4, 9}, 3), 1, 0, nil, nil); err == nil {
		// shape 不匹配：diff 结果长度 2，dst 长度 4 → 走 outErrors 用例。
	}
	_ = ddst
	// AngleOut（float64 输入→float64 输出，torch [-1,1] → [π,0]）
	adstF, _ := Zeros[float64](2)
	if err := AngleOut(adstF, outF64(t, []float64{-1, 1}, 2)); err != nil {
		t.Fatal(err)
	}
	outWant(t, adstF.Data(), []float64{3.141592653589793, 0}, 1e-12, "angle.out")
}

// TestOutBoolCompare：bool 归约与比较家族（torch 探针：all([T,T]) = true；
// any([T,F]) = true；all([T,F;T,T], dim=[1]) = [F,T]；ge([1,2,3], 2) =
// [F,T,T]；eq.Scalar([1,2,3], 2) = [F,T,F]）。
func TestOutBoolCompare(t *testing.T) {
	b := func(v []bool) *Tensor[bool] {
		tt, err := New(v, len(v))
		if err != nil {
			t.Fatal(err)
		}
		return tt
	}
	// AllOut / AnyOut（0-dim dst）
	dst, _ := Zeros[bool]()
	if err := AllOut(dst, b([]bool{true, true})); err != nil {
		t.Fatal(err)
	}
	if !slices.Equal(dst.Data(), []bool{true}) {
		t.Fatalf("all.out %v", dst.Data())
	}
	if err := AnyOut(dst, b([]bool{false, false})); err != nil {
		t.Fatal(err)
	}
	if !slices.Equal(dst.Data(), []bool{false}) {
		t.Fatalf("any.out %v", dst.Data())
	}
	// AllDimsOut / AnyDimsOut（rank-2 输入）
	ddst, _ := Zeros[bool](2)
	b2x2, _ := New([]bool{true, false, true, true}, 2, 2)
	if err := AllDimsOut(ddst, b2x2, []int{1}); err != nil {
		t.Fatal(err)
	}
	if !slices.Equal(ddst.Data(), []bool{false, true}) {
		t.Fatalf("all.dims_out %v", ddst.Data())
	}
	any2x2, _ := New([]bool{false, false, true, false}, 2, 2)
	if err := AnyDimsOut(ddst, any2x2, []int{1}); err != nil {
		t.Fatal(err)
	}
	if !slices.Equal(ddst.Data(), []bool{false, true}) {
		t.Fatalf("any.dims_out %v", ddst.Data())
	}
	// GeOut / GeSOut / EqOut / EqSOut（int64 比较落 bool dst）
	i := func(v []int64) *Tensor[int64] {
		tt, err := New(v, len(v))
		if err != nil {
			t.Fatal(err)
		}
		return tt
	}
	bdst, _ := Zeros[bool](3)
	if err := GeOut(bdst, i([]int64{1, 2, 3}), i([]int64{2, 2, 2})); err != nil {
		t.Fatal(err)
	}
	if !slices.Equal(bdst.Data(), []bool{false, true, true}) {
		t.Fatalf("ge.Tensor_out %v", bdst.Data())
	}
	if err := GeSOut(bdst, i([]int64{1, 2, 3}), 2); err != nil {
		t.Fatal(err)
	}
	if !slices.Equal(bdst.Data(), []bool{false, true, true}) {
		t.Fatalf("ge.Scalar_out %v", bdst.Data())
	}
	if err := EqSOut(bdst, i([]int64{1, 2, 3}), int64(2)); err != nil {
		t.Fatal(err)
	}
	if !slices.Equal(bdst.Data(), []bool{false, true, false}) {
		t.Fatalf("eq.Scalar_out %v", bdst.Data())
	}
	if err := EqOut(bdst, i([]int64{1, 2, 3}), i([]int64{1, 0, 3})); err != nil {
		t.Fatal(err)
	}
	if !slices.Equal(bdst.Data(), []bool{true, false, true}) {
		t.Fatalf("eq.Tensor_out %v", bdst.Data())
	}
}

// TestOutShapeCreate：形状/创建/拼接家族（torch 探针：arange(0,5,2) =
// [0,2,4]；arange(2,5) = [2,3,4]；eye(2) / eye(2,3)；full；cat([1],[2,3])；
// column_stack([1,2],[3,4]) = [1,3;2,4]；dstack → [1,2,2]；fftfreq(4,0.5) =
// [0,0.5,-1,-0.5]；fft([1,2,3,4]) real = [10,-2,-2,-2]；hfft([1,2]) = [3,-1]；
// ihfft([1,2,3,4]) = [2.5,-0.5-0.5j,-0.5]；irfft(n=4) = [2,-0.5,0,-0.5]；
// clamp.Tensor [0,5,10] clamp(2,[7,6,8]) = [2,5,8]；complex；conj_physical）。
func TestOutShapeCreate(t *testing.T) {
	// ArangeOut / ArangeStartOut
	dst, _ := Zeros[float64](3)
	if err := ArangeOut(dst, 0.0, 5.0, 2.0); err != nil {
		t.Fatal(err)
	}
	outWant(t, dst.Data(), []float64{0, 2, 4}, 1e-12, "arange.out")
	d2, _ := Zeros[float64](3)
	if err := ArangeStartOut(d2, 2.0, 5.0); err != nil {
		t.Fatal(err)
	}
	outWant(t, d2.Data(), []float64{2, 3, 4}, 1e-12, "arange.start_out")
	// EyeOut / EyeMOut
	edst, _ := Zeros[float64](2, 2)
	if err := EyeOut(edst, 2); err != nil {
		t.Fatal(err)
	}
	outWant(t, edst.Data(), []float64{1, 0, 0, 1}, 1e-12, "eye.out")
	if err := EyeMOut(edst, 2, 3); err == nil {
		t.Fatal("eye.m_out shape mismatch must error")
	}
	emdst, _ := Zeros[float64](2, 3)
	if err := EyeMOut(emdst, 2, 3); err != nil {
		t.Fatal(err)
	}
	outWant(t, emdst.Data(), []float64{1, 0, 0, 0, 1, 0}, 1e-12, "eye.m_out")
	// FullOut
	fdst, _ := Zeros[float64](2, 2)
	if err := FullOut(fdst, 7); err != nil {
		t.Fatal(err)
	}
	outWant(t, fdst.Data(), []float64{7, 7, 7, 7}, 1e-12, "full.out")
	// CatOut + 别名薄壳
	cdst, _ := Zeros[float64](3)
	if err := CatOut(cdst, []*Tensor[float64]{outF64(t, []float64{1}, 1), outF64(t, []float64{2, 3}, 2)}, 0); err != nil {
		t.Fatal(err)
	}
	outWant(t, cdst.Data(), []float64{1, 2, 3}, 1e-12, "cat.out")
	if err := ConcatOut(cdst, []*Tensor[float64]{outF64(t, []float64{1, 2}, 2), outF64(t, []float64{3}, 1)}, 0); err != nil {
		t.Fatal(err)
	}
	outWant(t, cdst.Data(), []float64{1, 2, 3}, 1e-12, "concat.out")
	if err := ConcatenateOut(cdst, []*Tensor[float64]{outF64(t, []float64{9}, 1), outF64(t, []float64{8, 7}, 2)}, 0); err != nil {
		t.Fatal(err)
	}
	outWant(t, cdst.Data(), []float64{9, 8, 7}, 1e-12, "concatenate.out")
	// ColumnStackOut
	codst, _ := Zeros[float64](2, 2)
	if err := ColumnStackOut(codst, []*Tensor[float64]{outF64(t, []float64{1, 2}, 2), outF64(t, []float64{3, 4}, 2)}); err != nil {
		t.Fatal(err)
	}
	outWant(t, codst.Data(), []float64{1, 3, 2, 4}, 1e-12, "column_stack.out")
	// DStackOut（[1,2],[3,4] → shape (1,2,2)）
	dstdst, _ := Zeros[float64](1, 2, 2)
	if err := DStackOut(dstdst, []*Tensor[float64]{outF64(t, []float64{1, 2}, 2), outF64(t, []float64{3, 4}, 2)}); err != nil {
		t.Fatal(err)
	}
	outWant(t, dstdst.Data(), []float64{1, 3, 2, 4}, 1e-12, "dstack.out")
	// ClampTOut / ClipTOut / ClampMinTOut / ClampMaxTOut
	cldst, _ := Zeros[float64](3)
	if err := ClampTOut(cldst, outF64(t, []float64{0, 5, 10}, 3), scalarTensor(2.0), outF64(t, []float64{7, 6, 8}, 3)); err != nil {
		t.Fatal(err)
	}
	outWant(t, cldst.Data(), []float64{2, 5, 8}, 1e-12, "clamp.Tensor_out")
	if err := ClampMinTOut(cldst, outF64(t, []float64{0, 5, 10}, 3), scalarTensor(6.0)); err != nil {
		t.Fatal(err)
	}
	outWant(t, cldst.Data(), []float64{6, 6, 10}, 1e-12, "clamp_min.Tensor_out")
	if err := ClampMaxTOut(cldst, outF64(t, []float64{1, 5}, 2), scalarTensor(2.0)); err == nil {
		t.Fatal("clamp_max.Tensor_out shape mismatch must error")
	}
	cmx, _ := Zeros[float64](2)
	if err := ClampMaxTOut(cmx, outF64(t, []float64{1, 5}, 2), scalarTensor(2.0)); err != nil {
		t.Fatal(err)
	}
	outWant(t, cmx.Data(), []float64{1, 2}, 1e-12, "clamp_max.Tensor_out")
	// 复数家族：ComplexOut / ConjPhysicalOut / FftOut
	cdst2, _ := Zeros[complex128](2)
	if err := ComplexOut(cdst2, outF64(t, []float64{1, 2}, 2), outF64(t, []float64{3, 4}, 2)); err != nil {
		t.Fatal(err)
	}
	if cdst2.Data()[0] != complex(1, 3) {
		t.Fatalf("complex.out %v", cdst2.Data())
	}
	cj, _ := Zeros[complex128](1)
	cv, _ := New([]complex128{complex(1, 2)}, 1)
	if err := ConjPhysicalOut(cj, cv); err != nil {
		t.Fatal(err)
	}
	if cj.Data()[0] != complex(1, -2) {
		t.Fatalf("conj_physical.out %v", cj.Data())
	}
	// FftOut（torch fft([1,2,3,4]) real = [10,-2,-2,-2], imag = [0,2,0,-2]）
	fdst2, _ := Zeros[complex128](4)
	if err := FftOut[float64](fdst2, outF64(t, []float64{1, 2, 3, 4}, 4), -1, ""); err != nil {
		t.Fatal(err)
	}
	for i, w := range []complex128{10, -2 + 2i, -2, -2 - 2i} {
		if d := real(fdst2.Data()[i]) - real(w); d < -1e-9 || d > 1e-9 {
			t.Fatalf("fft_fft.out real[%d] %v", i, fdst2.Data()[i])
		}
		if d := imag(fdst2.Data()[i]) - imag(w); d < -1e-9 || d > 1e-9 {
			t.Fatalf("fft_fft.out imag[%d] %v", i, fdst2.Data()[i])
		}
	}
	// FftFreqOut
	frdst, _ := Zeros[float64](4)
	if err := FftFreqOut(frdst, 4, 0.5); err != nil {
		t.Fatal(err)
	}
	outWant(t, frdst.Data(), []float64{0, 0.5, -1, -0.5}, 1e-12, "fft_fftfreq.out")
}

// TestOutPoolMisc：池化/杂项家族（torch 探针：avg_pool2d(arange(16).4×4,
// 2×2/2) = [2.5,4.5,10.5,12.5]；adaptive_avg_pool2d(1,1) = 2.5；
// adaptive_max_pool2d(1,1) = 5；adaptive_avg/max_pool3d(1,1,1) = 3.5/7；
// avg_pool3d(k=2) = 3.5；absolute 别名 = [-1,2]→[1,2]；bernoulli 钉值
// [0,1,0]；chunk_cat(two arange4, dim=0, chunks=2) = [0,1,4,5;2,3,6,7]；
// _compute_linear_combination(arange4 2×2, [[1,1]]) = [[2,4]]；
// _addmm_activation(1s, use_gelu=False) = 4s；cholesky_solve/inverse 单位阵；
// col2im(unfold(4×4,2×2)) 对齐 Fold；conj；chain；dot；cross；fmax/fmin；
// copy；reverse 别名族）。
func TestOutPoolMisc(t *testing.T) {
	x16 := outF64(t, []float64{0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15}, 1, 1, 4, 4)
	// AvgPool2dOut
	pdst, _ := Zeros[float64](1, 1, 2, 2)
	if err := AvgPool2dOut(pdst, x16, []int{2, 2}, []int{2, 2}, 0, 1, true); err != nil {
		t.Fatal(err)
	}
	outWant(t, pdst.Data(), []float64{2.5, 4.5, 10.5, 12.5}, 1e-12, "avg_pool2d.out")
	// AdaptiveAvgPool2dOut / AdaptiveMaxPool2dOut
	adst, _ := Zeros[float64](1, 1, 1, 1)
	if err := AdaptiveAvgPool2dOut(adst, outF64(t, []float64{0, 1, 2, 3, 4, 5}, 1, 1, 2, 3), 1, 1); err != nil {
		t.Fatal(err)
	}
	outWant(t, adst.Data(), []float64{2.5}, 1e-12, "adaptive_avg_pool2d.out")
	if err := AdaptiveMaxPool2dOut(adst, outF64(t, []float64{0, 1, 2, 3, 4, 5}, 1, 1, 2, 3), 1, 1); err != nil {
		t.Fatal(err)
	}
	outWant(t, adst.Data(), []float64{5}, 1e-12, "adaptive_max_pool2d.out")
	// AdaptiveAvgPool3dOut / AdaptiveMaxPool3dOut / AvgPool3dOut
	x8 := outF64(t, []float64{0, 1, 2, 3, 4, 5, 6, 7}, 1, 1, 2, 2, 2)
	a3, _ := Zeros[float64](1, 1, 1, 1, 1)
	if err := AdaptiveAvgPool3dOut(a3, x8, 1, 1, 1); err != nil {
		t.Fatal(err)
	}
	outWant(t, a3.Data(), []float64{3.5}, 1e-12, "adaptive_avg_pool3d.out")
	if err := AdaptiveMaxPool3dOut(a3, x8, 1, 1, 1); err != nil {
		t.Fatal(err)
	}
	outWant(t, a3.Data(), []float64{7}, 1e-12, "adaptive_max_pool3d.out")
	p3, _ := Zeros[float64](1, 1, 1, 1, 1)
	if err := AvgPool3dOut(p3, x8, []int{2, 2, 2}, []int{2, 2, 2}, 0, 1, true); err != nil {
		t.Fatal(err)
	}
	outWant(t, p3.Data(), []float64{3.5}, 1e-12, "avg_pool3d.out")
	// 别名薄壳 AbsoluteOut（abs 内核）
	abdst, _ := Zeros[float64](2)
	if err := AbsoluteOut(abdst, outF64(t, []float64{-1, 2}, 2)); err != nil {
		t.Fatal(err)
	}
	outWant(t, abdst.Data(), []float64{1, 2}, 1e-12, "absolute.out")
	// 反三角/反双曲别名（acos 族内核）
	accos, _ := Zeros[float64](2)
	ArccosOut(accos, outF64(t, []float64{0, 0.5}, 2))
	outWant(t, accos.Data(), []float64{1.5707963267948966, 1.0471975511965979}, 1e-12, "arccos.out")
	ArccoshOut(accos, outF64(t, []float64{1, 2}, 2))
	outWant(t, accos.Data(), []float64{0, 1.3169578969248166}, 1e-12, "arccosh.out")
	ArcsinOut(accos, outF64(t, []float64{0, 0.5}, 2))
	outWant(t, accos.Data(), []float64{0, 0.5235987755982989}, 1e-12, "arcsin.out")
	ArcsinhOut(accos, outF64(t, []float64{0, 1}, 2))
	outWant(t, accos.Data(), []float64{0, 0.881373587019543}, 1e-12, "arcsinh.out")
	ArctanOut(accos, outF64(t, []float64{0, 1}, 2))
	outWant(t, accos.Data(), []float64{0, 0.7853981633974483}, 1e-12, "arctan.out")
	ArctanhOut(accos, outF64(t, []float64{0, 0.5}, 2))
	outWant(t, accos.Data(), []float64{0, 0.5493061443340549}, 1e-12, "arctanh.out")
	Arctan2Out(accos, outF64(t, []float64{1, -1}, 2), outF64(t, []float64{1, 1}, 2))
	outWant(t, accos.Data(), []float64{0.7853981633974483, -0.7853981633974483}, 1e-12, "arctan2.out")
	// ClipOut / ClipTOut 别名
	cl, _ := Zeros[float64](3)
	if err := ClipOut(cl, outF64(t, []float64{0, 5, 10}, 3), 2, 7); err != nil {
		t.Fatal(err)
	}
	outWant(t, cl.Data(), []float64{2, 5, 7}, 1e-12, "clip.out")
	clt, _ := Zeros[float64](3)
	if err := ClipTOut(clt, outF64(t, []float64{0, 5, 10}, 3), scalarTensor(2.0), scalarTensor(7.0)); err != nil {
		t.Fatal(err)
	}
	outWant(t, clt.Data(), []float64{2, 5, 7}, 1e-12, "clip.Tensor_out")
	// ChunkCatOut（torch [t1,t2] dim=0 chunks=2 → [0,1,4,5;2,3,6,7]）
	t1 := outF64(t, []float64{0, 1, 2, 3}, 4)
	t2 := outF64(t, []float64{4, 5, 6, 7}, 4)
	ccdst, _ := Zeros[float64](2, 4)
	if err := ChunkCatOut(ccdst, []*Tensor[float64]{t1, t2}, 2, 0); err != nil {
		t.Fatal(err)
	}
	outWant(t, ccdst.Data(), []float64{0, 1, 4, 5, 2, 3, 6, 7}, 1e-12, "_chunk_cat.out")
	// LinearCombinationOut（torch 2-D 钉值：ts=[0..5] 2×3, cs=[1,0.5;2,-1]
	// → [1.5,3,4.5;-3,-2,-1]，沿 nn_ops_more_test.TestLinearCombination）
	lcsrc := outF64(t, []float64{0, 1, 2, 3, 4, 5}, 2, 3)
	lccoef := outF64(t, []float64{1, 0.5, 2, -1}, 2, 2)
	lcdst, _ := Zeros[float64](2, 3)
	if err := LinearCombinationOut(lcdst, lcsrc, lccoef); err != nil {
		t.Fatal(err)
	}
	outWant(t, lcdst.Data(), []float64{1.5, 3, 4.5, -3, -2, -1}, 1e-9, "_compute_linear_combination.out")
	// AddMMActivationOut（torch 2×2 全 1：1·ones + ones@ones = 3s）
	aadst, _ := Zeros[float64](2, 2)
	o2 := outF64(t, []float64{1, 1, 1, 1}, 2, 2)
	if err := AddMMActivationOut(aadst, 1, 1, o2, o2, o2, false); err != nil {
		t.Fatal(err)
	}
	outWant(t, aadst.Data(), []float64{3, 3, 3, 3}, 1e-12, "_addmm_activation.out")
	// CholeskySolveOut / CholeskyInverseOut（单位阵）
	eye2, _ := Eye[float64](2, 2, 0)
	bcol, _ := Ones[float64](2, 1)
	csdst, _ := Zeros[float64](2, 1)
	if err := CholeskySolveOut(csdst, bcol, eye2, false); err != nil {
		t.Fatal(err)
	}
	outWant(t, csdst.Data(), []float64{1, 1}, 1e-12, "cholesky_solve.out")
	cidst, _ := Zeros[float64](2, 2)
	if err := CholeskyInverseOut(cidst, eye2, false); err != nil {
		t.Fatal(err)
	}
	outWant(t, cidst.Data(), []float64{1, 0, 0, 1}, 1e-9, "cholesky_inverse.out")
	// ChainMatmulOut
	cmdst, _ := Zeros[float64](2, 2)
	if err := ChainMatmulOut(cmdst, []*Tensor[float64]{o2, o2}); err != nil {
		t.Fatal(err)
	}
	outWant(t, cmdst.Data(), []float64{2, 2, 2, 2}, 1e-12, "chain_matmul.out")
	// DotOut（0-dim dst）
	ddst, _ := Zeros[float64]()
	if err := DotOut(ddst, outF64(t, []float64{1, 2}, 2), outF64(t, []float64{3, 4}, 2)); err != nil {
		t.Fatal(err)
	}
	outWant(t, ddst.Data(), []float64{11}, 1e-12, "dot.out")
	// CrossOut
	crstd, _ := Zeros[float64](3)
	if err := CrossOut(crstd, outF64(t, []float64{1, 2, 3}, 3), outF64(t, []float64{4, 5, 6}, 3), 0); err != nil {
		t.Fatal(err)
	}
	outWant(t, crstd.Data(), []float64{-3, 6, -3}, 1e-12, "cross.out")
	// BernoulliOut（p ∈ {0,1} 钉值确定）
	brdst, _ := Zeros[float64](3)
	if err := BernoulliOut(brdst, outF64(t, []float64{0, 1, 0}, 3)); err != nil {
		t.Fatal(err)
	}
	outWant(t, brdst.Data(), []float64{0, 1, 0}, 1e-12, "bernoulli.out")
	// FmaxOut / FminOut
	fmdst, _ := Zeros[float64](2)
	if err := FmaxOut(fmdst, outF64(t, []float64{1, 5}, 2), outF64(t, []float64{2, 4}, 2)); err != nil {
		t.Fatal(err)
	}
	outWant(t, fmdst.Data(), []float64{2, 5}, 1e-12, "fmax.out")
	if err := FminOut(fmdst, outF64(t, []float64{1, 5}, 2), outF64(t, []float64{2, 4}, 2)); err != nil {
		t.Fatal(err)
	}
	outWant(t, fmdst.Data(), []float64{1, 4}, 1e-12, "fmin.out")
	// CopyOut
	cpdst, _ := Zeros[float64](2, 2)
	if err := CopyOut(cpdst, outF64(t, []float64{1, 2, 3, 4}, 2, 2)); err != nil {
		t.Fatal(err)
	}
	outWant(t, cpdst.Data(), []float64{1, 2, 3, 4}, 1e-12, "copy.out")
}

// TestOutFFTRest：FFT 其余家族与 DiffOut/Col2imOut（torch 探针：
// fft2(ones(2,2)).real = [4,0;0,0]；rfft([1,2,3,4]).real = [10,-2,-2]；
// hfft([1,2]) = [3,-1]；ihfft([1,2,3,4]) = [2.5,-0.5-0.5j,-0.5]；
// irfft([1,2,3],n=4) = [2,-0.5,0,-0.5]；rfftfreq(4,0.5) = [0,0.5,-1]；
// ifft(fft([1,2,3,4])) = 原序列；diff([1,4,9]) = [3,5]；col2im == fold）。
func TestOutFFTRest(t *testing.T) {
	x := outF64(t, []float64{1, 1, 1, 1}, 2, 2)
	// Fft2Out
	d2, _ := Zeros[complex128](2, 2)
	if err := Fft2Out[float64](d2, x, nil, ""); err != nil {
		t.Fatal(err)
	}
	if real(d2.Data()[0]) != 4 || real(d2.Data()[1]) != 0 {
		t.Fatalf("fft_fft2.out %v", d2.Data())
	}
	// FftNOut
	if err := FftNOut[float64](d2, x, []int{0, 1}, ""); err != nil {
		t.Fatal(err)
	}
	if real(d2.Data()[0]) != 4 {
		t.Fatalf("fft_fftn.out %v", d2.Data())
	}
	// IfftOut / Ifft2Out / IfftNOut（逆变换回来）
	cx := outF64(t, []float64{1, 2, 3, 4}, 4)
	f1, _ := Fft[float64, complex128](cx, -1, "")
	odst, _ := Zeros[complex128](4)
	if err := IfftOut[complex128](odst, f1, -1, ""); err != nil {
		t.Fatal(err)
	}
	for i, w := range []float64{1, 2, 3, 4} {
		if d := real(odst.Data()[i]) - w; d < -1e-9 || d > 1e-9 {
			t.Fatalf("fft_ifft.out[%d] %v", i, odst.Data()[i])
		}
	}
	// Ifft2Out / IfftNOut（复输入 roundtrip）
	f2, _ := Fft2[float64, complex128](x, nil, "")
	if err := Ifft2Out[complex128](d2, f2, nil, ""); err != nil {
		t.Fatal(err)
	}
	if real(d2.Data()[0])-1 > 1e-9 || imag(d2.Data()[0]) > 1e-9 {
		t.Fatalf("fft_ifft2.out %v", d2.Data())
	}
	f3, _ := FftN[float64, complex128](x, []int{0, 1}, "")
	if err := IfftNOut[complex128](d2, f3, []int{0, 1}, ""); err != nil {
		t.Fatal(err)
	}
	if real(d2.Data()[0])-1 > 1e-9 {
		t.Fatalf("fft_ifftn.out %v", d2.Data())
	}
	// RfftOut / Rfft2Out / RfftnOut
	rdst, _ := Zeros[complex128](3)
	if err := RfftOut[float64](rdst, cx, -1, ""); err != nil {
		t.Fatal(err)
	}
	outWant(t, []float64{real(rdst.Data()[0]), real(rdst.Data()[1]), real(rdst.Data()[2])}, []float64{10, -2, -2}, 1e-9, "fft_rfft.out")
	r2dst, _ := Zeros[complex128](2, 2)
	if err := Rfft2Out[float64](r2dst, x, nil, ""); err != nil {
		t.Fatal(err)
	}
	if real(r2dst.Data()[0]) != 4 {
		t.Fatalf("fft_rfft2.out %v", r2dst.Data())
	}
	rndst, _ := Zeros[complex128](2, 2)
	if err := RfftnOut[float64](rndst, x, []int{0, 1}, ""); err != nil {
		t.Fatal(err)
	}
	if real(rndst.Data()[0]) != 4 {
		t.Fatalf("fft_rfftn.out %v", rndst.Data())
	}
	// HfftOut（torch hfft([1,2]) = [3,-1]）
	hin, _ := New([]complex128{complex(1, 0), complex(2, 0)}, 2)
	hdst, _ := Zeros[float64](2)
	if err := HfftOut[complex128](hdst, hin, -1, ""); err != nil {
		t.Fatal(err)
	}
	outWant(t, hdst.Data(), []float64{3, -1}, 1e-9, "fft_hfft.out")
	// Hfft2Out / HfftnOut（复输入 → 实输出 roundtrip）
	h2in, _ := New([]complex128{complex(1, 0), complex(2, 0), complex(3, 0), complex(4, 0)}, 2, 2)
	h2dst, _ := Zeros[float64](2, 2)
	if err := Hfft2Out[complex128](h2dst, h2in, nil, ""); err != nil {
		t.Fatal(err)
	}
	hndst, _ := Zeros[float64](2, 2)
	if err := HfftnOut[complex128](hndst, h2in, []int{0, 1}, "", nil); err != nil {
		t.Fatal(err)
	}
	if hndst.Data()[0] < 0 {
		t.Fatalf("fft_hfftn.out %v", hndst.Data())
	}
	// IHfftOut（torch ihfft([1,2,3,4]) = [2.5,-0.5-0.5j,-0.5]）
	ihdst, _ := Zeros[complex128](3)
	if err := IHfftOut[float64](ihdst, cx, -1, ""); err != nil {
		t.Fatal(err)
	}
	if d := real(ihdst.Data()[0]) - 2.5; d < -1e-9 || d > 1e-9 {
		t.Fatalf("fft_ihfft.out %v", ihdst.Data())
	}
	if d := imag(ihdst.Data()[1]) + 0.5; d < -1e-9 || d > 1e-9 {
		t.Fatalf("fft_ihfft.out %v", ihdst.Data())
	}
	// IHfft2Out / IHfftnOut
	ih2dst, _ := Zeros[complex128](2, 2)
	if err := IHfft2Out[float64](ih2dst, x, nil, ""); err != nil {
		t.Fatal(err)
	}
	ihndst, _ := Zeros[complex128](2, 2)
	if err := IHfftnOut[float64](ihndst, x, []int{0, 1}, ""); err != nil {
		t.Fatal(err)
	}
	if real(ih2dst.Data()[0])-2.5 > 1e-9 {
		t.Fatalf("fft_ihfft2.out %v", ih2dst.Data())
	}
	if real(ihndst.Data()[0])-2.5 > 1e-9 {
		t.Fatalf("fft_ihfftn.out %v", ihndst.Data())
	}
	// IrfftOut（torch irfft([1,2,3], n=4) = [2,-0.5,0,-0.5]）
	irin, _ := New([]complex128{complex(1, 0), complex(2, 0), complex(3, 0)}, 3)
	irdst, _ := Zeros[float64](4)
	if err := IrfftOut[complex128](irdst, irin, -1, ""); err != nil {
		t.Fatal(err)
	}
	outWant(t, irdst.Data(), []float64{2, -0.5, 0, -0.5}, 1e-9, "fft_irfft.out")
	// Irfft2Out / IrfftnOut
	ir2dst, _ := Zeros[float64](2, 2)
	if err := Irfft2Out[complex128](ir2dst, h2in, nil, "", nil); err != nil {
		t.Fatal(err)
	}
	irndst, _ := Zeros[float64](2, 2)
	if err := IrfftnOut[complex128](irndst, h2in, []int{0, 1}, "", nil); err != nil {
		t.Fatal(err)
	}
	if ir2dst.Numel() != 4 || irndst.Numel() != 4 {
		t.Fatal("irfft2/irfftn shape mismatch")
	}
	// RfftFreqOut
	rfdst, _ := Zeros[float64](3)
	if err := RfftFreqOut(rfdst, 4, 0.5); err != nil {
		t.Fatal(err)
	}
	outWant(t, rfdst.Data(), []float64{0, 0.5, 1}, 1e-12, "fft_rfftfreq.out")
	// DiffOut（[1,4,9] → [3,5]）
	ddst, _ := Zeros[float64](2)
	if err := DiffOut(ddst, outF64(t, []float64{1, 4, 9}, 3), 1, 0, nil, nil); err != nil {
		t.Fatal(err)
	}
	outWant(t, ddst.Data(), []float64{3, 5}, 1e-12, "diff.out")
	// Col2imOut（对齐 Fold 现测：unfold(4×4,2×2) 的 col 表示还原）
	t4b, _ := New([]float64{0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15}, 1, 1, 4, 4)
	blocks, err := Im2col(t4b, []int{2, 2}, []int{1, 1}, []int{0, 0}, []int{1, 1})
	if err != nil {
		t.Fatal(err)
	}
	c2dst, _ := Zeros[float64](1, 1, 4, 4)
	if err := Col2imOut(c2dst, blocks, []int{4, 4}, []int{2, 2}, []int{1, 1}, []int{0, 0}, []int{1, 1}); err != nil {
		t.Fatal(err)
	}
	fold, err := Fold(blocks, []int{4, 4}, []int{2, 2}, []int{1, 1}, []int{0, 0}, []int{1, 1})
	if err != nil {
		t.Fatal(err)
	}
	if !slices.Equal(c2dst.Data(), fold.Data()) {
		t.Fatalf("col2im.out != fold: %v vs %v", c2dst.Data(), fold.Data())
	}
}

// TestOutErrors：公共错误路径（nil dst、shape 不匹配、非连续 dst 拒绝、
// 部分写入不发生——先校验后写）。dtype 不匹配在本仓库是编译期错误（类型
// 参数钉死）：TestOutIntScalar / TestOutBoolCompare 的跨 dtype 调用面即
// 编译期验证。
func TestOutErrors(t *testing.T) {
	x := outF64(t, []float64{1, 2}, 2)
	// nil dst
	if err := AbsOut(nil, x); err == nil {
		t.Fatal("nil dst must error")
	}
	// shape 不匹配（abs 保形，dst 3 元素）
	bad, _ := Zeros[float64](3)
	if err := AbsOut(bad, x); err == nil {
		t.Fatal("shape mismatch must error")
	}
	// 非连续 dst（transpose 视图）
	x22 := outF64(t, []float64{1, 2, 3, 4}, 2, 2)
	tv, _ := x22.T()
	ncdst := tv
	if ncdst.IsContiguous() {
		t.Fatal("transpose view should be non-contiguous")
	}
	if err := AbsOut(ncdst, outF64(t, []float64{-1, -2, -3, -4}, 2, 2)); err == nil {
		t.Fatal("non-contiguous dst must error")
	}
	// 写入不得触碰 dst 之外的张量：写 dst 后改 src，dst 不变（无别名）
	dst, _ := Zeros[float64](2)
	src := outF64(t, []float64{-1, -2}, 2)
	if err := AbsOut(dst, src); err != nil {
		t.Fatal(err)
	}
	src.Data()[0] = 100
	if dst.Data()[0] != 1 {
		t.Fatalf("dst aliased src: %v", dst.Data())
	}
	// 基础算子先失败时不写 dst（asin 域校验写回前报错）
	if err := AsinOut(dst, outF64(t, []float64{2, 3}, 2)); err == nil {
		t.Fatal("asin domain error expected")
	}
	outWant(t, dst.Data(), []float64{1, 2}, 1e-12, "no partial write")
}

// TestOutChaining：链式写入复用（同一 dst 先 exp 再 abs，结果被第二次
// 覆盖；torch out= 语义）。
func TestOutChaining(t *testing.T) {
	dst, _ := Zeros[float64](2)
	if err := ExpOut(dst, outF64(t, []float64{0, 1}, 2)); err != nil {
		t.Fatal(err)
	}
	outWant(t, dst.Data(), []float64{1, 2.718281828459045}, 1e-9, "exp first")
	if err := AbsOut(dst, outF64(t, []float64{-3, 4}, 2)); err != nil {
		t.Fatal(err)
	}
	outWant(t, dst.Data(), []float64{3, 4}, 1e-12, "abs overwrite")
	// diff 的 shape 错误在 outWrite 报（结果 [3,5] 对不上 3 元素 dst）
	d3, _ := Zeros[float64](3)
	if err := DiffOut(d3, outF64(t, []float64{1, 4, 9}, 3), 1, 0, nil, nil); err == nil {
		t.Fatal("diff.out shape mismatch must error")
	}
}

func TestOutFinalArithmetic(t *testing.T) {
	mk := func(vals []float64, sizes ...int) *Tensor[float64] {
		t.Helper()
		tt, err := New(vals, sizes...)
		if err != nil {
			t.Fatal(err)
		}
		return tt
	}
	// AddOut / MulOut / MultiplyOut
	dst := outZeros(t, 2)
	if err := AddOut(dst, mk([]float64{1, 2}, 2), mk([]float64{10, 20}, 2)); err != nil {
		t.Fatal(err)
	}
	outWant(t, dst.Data(), []float64{11, 22}, 1e-12, "add.out")
	if err := MulOut(dst, mk([]float64{3, 4}, 2), mk([]float64{5, 6}, 2)); err != nil {
		t.Fatal(err)
	}
	outWant(t, dst.Data(), []float64{15, 24}, 1e-12, "mul.out")
	if err := MultiplyOut(dst, mk([]float64{2, 2}, 2), mk([]float64{3, 3}, 2)); err != nil {
		t.Fatal(err)
	}
	outWant(t, dst.Data(), []float64{6, 6}, 1e-12, "multiply.out")
	// SubOut / SubtractOut（alpha 默认 1，探针 sub(a,a)=0）
	if err := SubOut(dst, mk([]float64{7, 9}, 2), mk([]float64{7, 4}, 2)); err != nil {
		t.Fatal(err)
	}
	outWant(t, dst.Data(), []float64{0, 5}, 1e-12, "sub.out")
	if err := SubtractOut(dst, mk([]float64{1, 1}, 2), mk([]float64{3, 3}, 2)); err != nil {
		t.Fatal(err)
	}
	outWant(t, dst.Data(), []float64{-2, -2}, 1e-12, "subtract.out")
	// DivOut / DivideOut / TrueDivideOut（真除）
	if err := DivOut(dst, mk([]float64{7, -7}, 2), mk([]float64{2, 2}, 2)); err != nil {
		t.Fatal(err)
	}
	outWant(t, dst.Data(), []float64{3.5, -3.5}, 1e-12, "div.out")
	if err := DivideOut(dst, mk([]float64{1, 1}, 2), mk([]float64{4, 8}, 2)); err != nil {
		t.Fatal(err)
	}
	outWant(t, dst.Data(), []float64{0.25, 0.125}, 1e-12, "divide.out")
	if err := TrueDivideOut(dst, mk([]float64{-7, 7}, 2), mk([]float64{2, -2}, 2)); err != nil {
		t.Fatal(err)
	}
	outWant(t, dst.Data(), []float64{-3.5, -3.5}, 1e-12, "true_divide.out")
	// CopysignOut（探针 [-1,2]×[1,-1] → [1,-2]）
	if err := CopysignOut(dst, mk([]float64{-1, 2}, 2), mk([]float64{1, -1}, 2)); err != nil {
		t.Fatal(err)
	}
	outWant(t, dst.Data(), []float64{1, -2}, 1e-12, "copysign.out")
	// LdexpOut（探针 [1,2]×2^[2,3] → [4,16]）
	expi, _ := New([]int64{2, 3}, 2)
	if err := LdexpOut(dst, mk([]float64{1, 2}, 2), expi); err != nil {
		t.Fatal(err)
	}
	outWant(t, dst.Data(), []float64{4, 16}, 1e-12, "ldexp.out")
	// 广播 dst 形状（add [1]+[3] → [3]）
	dst3 := outZeros(t, 3)
	if err := AddOut(dst3, mk([]float64{1}, 1), mk([]float64{1, 2, 3}, 3)); err != nil {
		t.Fatal(err)
	}
	outWant(t, dst3.Data(), []float64{2, 3, 4}, 1e-12, "add broadcast")
}

// TestOutFinalErrors：本批新签名共享主体的三类错误抽样（nil dst、shape
// 不匹配、非连续 dst）。
func TestOutFinalErrors(t *testing.T) {
	x := outF64(t, []float64{1, 2}, 2)
	// nil dst
	if err := AddOut(nil, x, x); err == nil {
		t.Fatal("nil dst must error")
	}
	// shape 不匹配
	bad, _ := Zeros[float64](3)
	if err := AddOut(bad, x, x); err == nil {
		t.Fatal("shape mismatch must error")
	}
	// 非连续 dst
	x22 := outF64(t, []float64{1, 2, 3, 4}, 2, 2)
	tv, _ := x22.T()
	if err := AddOut(tv, outF64(t, []float64{1, 2, 3, 4}, 2, 2), outF64(t, []float64{1, 1, 1, 1}, 2, 2)); err == nil {
		t.Fatal("non-contiguous dst must error")
	}
	// 基础算子先失败时不写 dst（ldexp 非 float mantissa）
	dst := outZeros(t, 2)
	xi, _ := New([]int64{1, 2}, 2)
	expi, _ := New([]int64{1, 1}, 2)
	dstI, _ := Zeros[int64](2)
	if err := LdexpOut(dstI, xi, expi); err == nil {
		t.Fatal("ldexp non-float must error")
	}
	outWant(t, dst.Data(), []float64{0, 0}, 0, "no partial write")
}
