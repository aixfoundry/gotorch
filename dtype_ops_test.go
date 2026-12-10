package gotorch

import (
	"math"
	"math/cmplx"
	"slices"
	"testing"
)

// dtype_ops_test.go：W47 复数/dtype 域算子。钉值全部来自真 PyTorch 2.12.1
//（wrapper /home/pana/.local/share/gotorch-pylibs/gotorch-py3，torch 2.12.1+cu130，
// 生成脚本 /tmp/opencode/gen_w47_pins*.py，torch.float64/complex128）。
// 复数以 [re, im] 对表示（沿用 fft_test.go 惯例）。

// eqPair 比较复数与 [re,im] 钉值。
func eqPair(got complex128, want [2]float64, tol float64) bool {
	return math.Abs(real(got)-want[0]) <= tol && math.Abs(imag(got)-want[1]) <= tol
}

func checkPairs(t *testing.T, name string, got []complex128, want cpxPin, tol float64) {
	t.Helper()
	if len(got) != len(want) {
		t.Fatalf("%s: len %d want %d", name, len(got), len(want))
	}
	for i, g := range got {
		if !eqPair(g, want[i], tol) {
			t.Fatalf("%s[%d] = %v, want (%v,%v)", name, i, g, want[i][0], want[i][1])
		}
	}
}

func w47CheckF64(t *testing.T, name string, got, want []float64, tol float64) {
	t.Helper()
	if len(got) != len(want) {
		t.Fatalf("%s: len %d want %d", name, len(got), len(want))
	}
	for i := range want {
		if math.Abs(got[i]-want[i]) > tol {
			t.Fatalf("%s[%d] = %v, want %v", name, i, got[i], want[i])
		}
	}
}

// gradPair 读叶子 .grad 的复数值序列。
func gradPair(t *testing.T, z *Tensor[complex128]) []complex128 {
	t.Helper()
	g := z.Grad()
	if g == nil {
		t.Fatalf("nil grad")
	}
	out := make([]complex128, g.Impl.Numel)
	copy(out, g.Impl.Data)
	return out
}

func TestComplexOpPinned(t *testing.T) {
	re, _ := New([]float64{1, -2, 0.5}, 3)
	im, _ := New([]float64{3, 4, -1.5}, 3)
	if err := re.SetRequiresGrad(true); err != nil {
		t.Fatal(err)
	}
	if err := im.SetRequiresGrad(true); err != nil {
		t.Fatal(err)
	}
	// torch: complex_fwd [(1+3j), (-2+4j), (0.5-1.5j)]
	z, err := Complex[float64, complex128](re, im)
	if err != nil {
		t.Fatal(err)
	}
	checkPairs(t, "fwd", z.Impl.Data, cpxPin{{1, 3}, {-2, 4}, {0.5, -1.5}}, 1e-12)
	// seed [1+1j, -2j, 3+0.5j] → re.grad [1,0,3]、im.grad [1,-2,0.5]（钉值）。
	seed, _ := New([]complex128{1 + 1i, -2i, 3 + 0.5i}, 3)
	if err := z.Backward(seed); err != nil {
		t.Fatal(err)
	}
	w47CheckF64(t, "grad_re", re.Grad().Impl.Data, []float64{1, 0, 3}, 1e-12)
	w47CheckF64(t, "grad_im", im.Grad().Impl.Data, []float64{1, -2, 0.5}, 1e-12)

	// broadcast（torch 钉值：im [3.0] 广播到 [3]）。
	re2, _ := New([]float64{1, -2, 0.5}, 3)
	im2, _ := New([]float64{3}, 1)
	zb, err := Complex[float64, complex128](re2, im2)
	if err != nil {
		t.Fatal(err)
	}
	checkPairs(t, "bcast", zb.Impl.Data, cpxPin{{1, 3}, {-2, 3}, {0.5, 3}}, 1e-12)

	// 方法形态。
	zm, err := re2.Complex(im2)
	if err != nil {
		t.Fatal(err)
	}
	if !slices.Equal(zm.Impl.Data, zb.Impl.Data) {
		t.Fatal("Complex dual form mismatch")
	}
}

func TestRealImagPinned(t *testing.T) {
	z, _ := New([]complex128{1 + 2i, -3 + 0.5i, 0 - 1i}, 3)
	if err := z.SetRequiresGrad(true); err != nil {
		t.Fatal(err)
	}
	// torch: real_f64 [1,-3,0]，seed [1,-2,3] → z.grad [(1+0j),(-2+0j),(3+0j)]。
	r, err := Real[complex128, float64](z)
	if err != nil {
		t.Fatal(err)
	}
	w47CheckF64(t, "real_fwd", r.Impl.Data, []float64{1, -3, 0}, 1e-12)
	g, _ := New([]float64{1, -2, 3}, 3)
	if err := r.Backward(g); err != nil {
		t.Fatal(err)
	}
	checkPairs(t, "real_grad", gradPair(t, z), cpxPin{{1, 0}, {-2, 0}, {3, 0}}, 1e-12)

	// imag：torch imag_f64 [2,0.5,-1]，z.grad = i·seed（钉值 [(1j),(-2j),(3j)]…注：
	// seed 复用 [1,-2,3] → [1j,-2j,3j]）。
	z2, _ := New([]complex128{1 + 2i, -3 + 0.5i, 0 - 1i}, 3)
	if err := z2.SetRequiresGrad(true); err != nil {
		t.Fatal(err)
	}
	im, err := Imag[complex128, float64](z2)
	if err != nil {
		t.Fatal(err)
	}
	w47CheckF64(t, "imag_fwd", im.Impl.Data, []float64{2, 0.5, -1}, 1e-12)
	if err := im.Backward(g); err != nil {
		t.Fatal(err)
	}
	checkPairs(t, "imag_grad", gradPair(t, z2), cpxPin{{0, 1}, {0, -2}, {0, 3}}, 1e-12)

	// 实输入：torch real 返回自身值；imag 返回全零。
	x, _ := New([]float64{1, 2}, 2)
	xr, _ := Real[float64, float64](x)
	if !slices.Equal(xr.Impl.Data, x.Impl.Data) {
		t.Fatal("real of real passthrough")
	}
	xi, _ := Imag[float64, float64](x)
	for _, v := range xi.Impl.Data {
		if v != 0 {
			t.Fatal("imag of real must be zeros")
		}
	}

	// 方法形态一致性。
	rm, _ := z.Real[float64]()
	if !slices.Equal(rm.Impl.Data, r.Impl.Data) {
		t.Fatal("Real dual form mismatch")
	}
	im2, _ := z2.Imag[float64]()
	if !slices.Equal(im2.Impl.Data, im.Impl.Data) {
		t.Fatal("Imag dual form mismatch")
	}
}

func TestAnglePinned(t *testing.T) {
	z, _ := New([]complex128{1 + 1i, -2 + 0.5i, 0, -1 - 1i}, 4)
	if err := z.SetRequiresGrad(true); err != nil {
		t.Fatal(err)
	}
	// torch: angle_c128_fwd [0.7853981633974483, 2.896613990462929, 0, -2.356194490192345]。
	a, err := Angle[complex128, float64](z)
	if err != nil {
		t.Fatal(err)
	}
	w47CheckF64(t, "fwd", a.Impl.Data,
		[]float64{0.7853981633974483, 2.896613990462929, 0, -2.356194490192345}, 1e-12)
	// torch: seed [1,-2,3,0.5] → grad [(-0.5+0.5j),(0.23529+0.94118j),0j,(0.25-0.25j)]。
	g, _ := New([]float64{1, -2, 3, 0.5}, 4)
	if err := a.Backward(g); err != nil {
		t.Fatal(err)
	}
	checkPairs(t, "grad", gradPair(t, z), cpxPin{
		{-0.4999999999999999, 0.4999999999999999},
		{0.23529411764705882, 0.9411764705882353},
		{0, 0},
		{0.24999999999999994, -0.24999999999999994}}, 1e-12)

	// 实输入（torch 钉值）：正→0、负→π、+0/-0→0/-0 符号位；grad 全零。
	x, _ := New([]float64{1, -2, 0, math.Copysign(0, -1)}, 4)
	if err := x.SetRequiresGrad(true); err != nil {
		t.Fatal(err)
	}
	ar, err := Angle[float64, float64](x)
	if err != nil {
		t.Fatal(err)
	}
	w47CheckF64(t, "real_fwd", ar.Impl.Data, []float64{0, math.Pi, 0, 0}, 1e-12)
	gr, _ := New([]float64{1, 2, 3, 4}, 4)
	if err := ar.Backward(gr); err != nil {
		t.Fatal(err)
	}
	for _, v := range x.Grad().Impl.Data {
		if v != 0 {
			t.Fatalf("real angle grad must be zero, got %v", v)
		}
	}
	// -0 实部符号位（torch atan2(+0,-0)=π；探针 angle_negzero_re_complex=π）。
	z0, _ := New([]complex128{complex(math.Copysign(0, -1), 0)}, 1)
	a0, _ := Angle[complex128, float64](z0)
	if math.Abs(a0.Impl.Data[0]-math.Pi) > 1e-9 {
		t.Fatalf("angle(+0,-0) = %v, want pi", a0.Impl.Data[0])
	}
	// 方法形态。
	am, _ := z.Angle[float64]()
	if !slices.Equal(am.Impl.Data, a.Impl.Data) {
		t.Fatal("Angle dual form mismatch")
	}
}

func TestConjPinned(t *testing.T) {
	z, _ := New([]complex128{1 + 2i, -3 + 0.5i}, 2)
	if err := z.SetRequiresGrad(true); err != nil {
		t.Fatal(err)
	}
	// torch: conj_fwd [(1-2j),(-3-0.5j)]，seed [(1+1j),(-2j)] → grad [(1-1j),(+2j)]。
	c, err := Conj(z)
	if err != nil {
		t.Fatal(err)
	}
	checkPairs(t, "fwd", c.Impl.Data, cpxPin{{1, -2}, {-3, -0.5}}, 1e-12)
	seed, _ := New([]complex128{1 + 1i, -2i}, 2)
	if err := c.Backward(seed); err != nil {
		t.Fatal(err)
	}
	checkPairs(t, "grad", gradPair(t, z), cpxPin{{1, -1}, {0, 2}}, 1e-12)

	// 实输入：返回自身（torch 探针 same object / same storage）。
	x, _ := New([]float64{1, -2}, 2)
	cx, err := Conj(x)
	if err != nil {
		t.Fatal(err)
	}
	if cx != x {
		t.Fatal("conj of real must return the same tensor")
	}

	// 实输入链（torch 钉值 conj_real_grad [2,-4]）：c*c 求和后回传 2x。
	xr, _ := New([]float64{1, -2}, 2)
	if err := xr.SetRequiresGrad(true); err != nil {
		t.Fatal(err)
	}
	cj, _ := Conj(xr)
	sq, err := cj.Mul(cj)
	if err != nil {
		t.Fatal(err)
	}
	sum, err := sq.Sum()
	if err != nil {
		t.Fatal(err)
	}
	if err := sum.Backward(nil); err != nil {
		t.Fatal(err)
	}
	w47CheckF64(t, "real_chain_grad", xr.Grad().Impl.Data, []float64{2, -4}, 1e-12)

	// 方法形态。
	cm, _ := z.Conj()
	if !slices.Equal(cm.Impl.Data, c.Impl.Data) {
		t.Fatal("Conj dual form mismatch")
	}
}

func TestViewAsRealViewAsComplexPinned(t *testing.T) {
	z, _ := New([]complex128{1 + 2i, -3 + 0.5i, 0 - 1i}, 3)
	// torch: var_c128 [[1,2],[-3,0.5],[0,-1]]（[..,3]→[..,3,2]）。
	vr, err := ViewAsReal[complex128, float64](z)
	if err != nil {
		t.Fatal(err)
	}
	if !slices.Equal(vr.Shape(), []int{3, 2}) {
		t.Fatalf("var shape %v", vr.Shape())
	}
	want := []float64{1, 2, -3, 0.5, 0, -1}
	w47CheckF64(t, "var", vr.Impl.Data, want, 1e-12)

	// 梯度（torch 钉值 var_grad）：seed [[1,2],[3,4],[5,6]] → z.grad = 1+2i, 3+4i, 5+6i。
	if err := z.SetRequiresGrad(true); err != nil {
		t.Fatal(err)
	}
	vr2, _ := ViewAsReal[complex128, float64](z)
	g, _ := New([]float64{1, 2, 3, 4, 5, 6}, 3, 2)
	if err := vr2.Backward(g); err != nil {
		t.Fatal(err)
	}
	checkPairs(t, "var_grad", gradPair(t, z), cpxPin{{1, 2}, {3, 4}, {5, 6}}, 1e-12)

	// ViewAsComplex（torch 钉值 vac_c128 [(1+2j),(3-4j)]）。
	r, _ := New([]float64{1, 2, 3, -4}, 2, 2)
	vc, err := ViewAsComplex[float64, complex128](r)
	if err != nil {
		t.Fatal(err)
	}
	if !slices.Equal(vc.Shape(), []int{2}) {
		t.Fatalf("vac shape %v", vc.Shape())
	}
	checkPairs(t, "vac", vc.Impl.Data, cpxPin{{1, 2}, {3, -4}}, 1e-12)

	// 梯度（torch 钉值 vac_grad）：seed [1+1j,2+2j] → [[1,1],[2,2]]。
	if err := r.SetRequiresGrad(true); err != nil {
		t.Fatal(err)
	}
	vc2, _ := ViewAsComplex[float64, complex128](r)
	gc, _ := New([]complex128{1 + 1i, 2 + 2i}, 2)
	if err := vc2.Backward(gc); err != nil {
		t.Fatal(err)
	}
	w47CheckF64(t, "vac_grad", r.Grad().Impl.Data, []float64{1, 1, 2, 2}, 1e-12)

	// 错误路径（torch 探针钉定语义）。
	// 尾维非 2："Tensor must have a last dimension of size 2"。
	bad, _ := New([]float64{1, 2, 3}, 1, 3)
	if _, err := ViewAsComplex[float64, complex128](bad); err == nil {
		t.Fatal("last dim != 2 must error")
	}
	// 尾维 stride 非 1："Tensor must have a last dimension with stride 1"。
	// transpose 后 stride=(1,2)，尾维 stride 2。
	tr, _ := r.Transpose(0, 1)
	if _, err := ViewAsComplex[float64, complex128](tr); err == nil {
		t.Fatal("last-dim stride != 1 must error")
	}
	// 中间维 stride 奇数（切片视图）："stride divisible by 2"。
	// 构造 [2,3] 切 [.., :2]：strides (3,1)，stride[0]=3 奇数。
	sliced, _ := New([]float64{1, 2, 9, 3, 4, 9}, 2, 3)
	_ = sliced
	if v, err := sliced.View(2, 3); err == nil {
		s2, _ := v.View(6)
		// 以手工 impl 构造非连续视图（尾维 stride 1、外维 stride 3）。
		impl := &TensorImpl[float64]{Data: s2.Impl.Data, Offset: 0}
		_ = impl.SetSizesAndStrides([]int{2, 2}, []int{3, 1})
		odd := &Tensor[float64]{Impl: impl}
		if _, err := ViewAsComplex[float64, complex128](odd); err == nil {
			t.Fatal("odd outer stride must error")
		}
	}
	// dtype 不匹配：复输入报错。
	if _, err := ViewAsComplex[complex128, complex128](z); err == nil {
		t.Fatal("view_as_complex on complex must error")
	}
	if _, err := ViewAsReal[float64, float64](r); err == nil {
		t.Fatal("view_as_real on real must error")
	}

	// 方法形态。
	vm, _ := z.ViewAsReal[float64]()
	if !slices.Equal(vm.Impl.Data, vr.Impl.Data) {
		t.Fatal("ViewAsReal dual form mismatch")
	}
	vcm, _ := r.ViewAsComplex[complex128]()
	if !slices.Equal(vcm.Impl.Data, vc.Impl.Data) {
		t.Fatal("ViewAsComplex dual form mismatch")
	}
}

func TestCastToPinned(t *testing.T) {
	// torch 钉值（cast_* 探针）。
	f, _ := New([]float64{2.7, -2.7}, 2)
	l, err := CastTo[float64, int64](f)
	if err != nil {
		t.Fatal(err)
	}
	w47CheckF64(t, "cast_long", toF64(l.Impl.Data), []float64{2, -2}, 0) // 截断向零

	b, err := CastTo[float64, bool](w47F64(t, []float64{0, 2.5, -1}))
	if err != nil {
		t.Fatal(err)
	}
	for i, want := range []bool{false, true, true} {
		if b.Impl.Data[i] != want {
			t.Fatalf("cast_bool[%d]=%v want %v", i, b.Impl.Data[i], want)
		}
	}

	c, err := CastTo[float64, complex128](w47F64(t, []float64{1.5, -2}))
	if err != nil {
		t.Fatal(err)
	}
	checkPairs(t, "cast_c128", c.Impl.Data, cpxPin{{1.5, 0}, {-2, 0}}, 1e-12)

	cr, err := CastTo[complex128, float64](w47C128(t, []complex128{1 + 2i, -3 - 4i}))
	if err != nil {
		t.Fatal(err)
	}
	w47CheckF64(t, "cast_c_f64", cr.Impl.Data, []float64{1, -3}, 1e-12) // 落实部（torch 警告）

	// 复→复保精度转换（torch cast_f64_c64）。
	c64, err := CastTo[complex128, complex64](w47C128(t, []complex128{1.5 + 0i, -2 + 0i}))
	if err != nil {
		t.Fatal(err)
	}
	for i, want := range []complex64{complex64(1.5), complex64(-2)} {
		if c64.Impl.Data[i] != want {
			t.Fatalf("c64[%d]=%v want %v", i, c64.Impl.Data[i], want)
		}
	}

	// bool→complex（torch cast_bool_c128 [1+0j, 0j]）。
	bc, err := CastTo[bool, complex128](w47Bool(t, []bool{true, false}))
	if err != nil {
		t.Fatal(err)
	}
	checkPairs(t, "bool_c128", bc.Impl.Data, cpxPin{{1, 0}, {0, 0}}, 1e-12)

	// int→float（torch cast_double [3,-7]）。
	i2f, err := CastTo[int64, float64](w47I64(t, []int64{3, -7}))
	if err != nil {
		t.Fatal(err)
	}
	w47CheckF64(t, "int_f64", i2f.Impl.Data, []float64{3, -7}, 1e-12)

	// int→complex（torch cast_int_c128 [(3+0j),(-7+0j)]）。
	i2c, err := CastTo[int64, complex128](w47I64(t, []int64{3, -7}))
	if err != nil {
		t.Fatal(err)
	}
	checkPairs(t, "int_c128", i2c.Impl.Data, cpxPin{{3, 0}, {-7, 0}}, 1e-12)

	// _cast_ 八件薄别名一致性（Double/Float/Int/Long/Bool/Complex 映射 CastTo）。
	d, _ := CastDouble[float64, float64](w47F64(t, []float64{1.5}))
	ff, _ := CastFloat[float64, float64](w47F64(t, []float64{1.5}))
	ln, _ := CastLong[float64, int64](f)
	it, _ := CastInt[float64, int64](f)
	bl, _ := CastBool[float64, bool](w47F64(t, []float64{0, 1}))
	cp, _ := CastComplex[float64, complex128](w47F64(t, []float64{1}))
	c64a, _ := CastComplex64[float64, complex64](w47F64(t, []float64{1}))
	cf, _ := Cfloat[float64, complex64](w47F64(t, []float64{1}))
	cd, _ := Cdouble[float64, complex128](w47F64(t, []float64{1}))
	if d.Impl.Data[0] != 1.5 || ff.Impl.Data[0] != 1.5 || ln.Impl.Data[0] != 2 ||
		it.Impl.Data[0] != 2 || bl.Impl.Data[0] != false || cp.Impl.Data[0] != 1 ||
		c64a.Impl.Data[0] != 1 || cf.Impl.Data[0] != 1 || cd.Impl.Data[0] != 1 {
		t.Fatal("cast family alias mismatch")
	}

	// 方法形态（torch .to）。
	tm, err := f.To[int64]()
	if err != nil {
		t.Fatal(err)
	}
	if !slices.Equal(tm.Impl.Data, l.Impl.Data) {
		t.Fatal("To dual form mismatch")
	}

	// CastTo 梯度恒等直通（float→float64 同 dtype 链）。
	x, _ := New([]float64{1, 2}, 2)
	if err := x.SetRequiresGrad(true); err != nil {
		t.Fatal(err)
	}
	y, _ := CastTo[float64, float64](x)
	g, _ := New([]float64{5, 7}, 2)
	if err := y.Backward(g); err != nil {
		t.Fatal(err)
	}
	w47CheckF64(t, "cast_grad", x.Grad().Impl.Data, []float64{5, 7}, 1e-12)
}

func TestResolveNegConj(t *testing.T) {
	// torch 探针：resolve_neg/resolve_conj 值透传；Go 侧无 neg/conj 视图，
	// 返回自身（值语义，报告注明）。
	z, _ := New([]complex128{1 + 2i, -3 + 0.5i}, 2)
	rn, err := ResolveNeg(z)
	if err != nil {
		t.Fatal(err)
	}
	if rn != z {
		t.Fatal("resolve_neg must pass through")
	}
	rc, err := ResolveConj(z)
	if err != nil {
		t.Fatal(err)
	}
	if rc != z {
		t.Fatal("resolve_conj must pass through")
	}
	x, _ := New([]float64{-1, 2}, 2)
	xr, _ := ResolveNeg(x)
	if !slices.Equal(xr.Impl.Data, x.Impl.Data) {
		t.Fatal("resolve_neg real values")
	}
	// 方法形态。
	zm, _ := z.ResolveNeg()
	zc, _ := z.ResolveConj()
	if zm != z || zc != z {
		t.Fatal("Resolve dual form mismatch")
	}
}

// ---- 测试夹具 ----

func w47F64(t *testing.T, v []float64) *Tensor[float64] {
	t.Helper()
	x, err := tensorFrom(v, []int{len(v)})
	if err != nil {
		t.Fatal(err)
	}
	return x
}

func w47C128(t *testing.T, v []complex128) *Tensor[complex128] {
	t.Helper()
	x, err := tensorFrom(v, []int{len(v)})
	if err != nil {
		t.Fatal(err)
	}
	return x
}

func w47I64(t *testing.T, v []int64) *Tensor[int64] {
	t.Helper()
	x, err := tensorFrom(v, []int{len(v)})
	if err != nil {
		t.Fatal(err)
	}
	return x
}

func w47Bool(t *testing.T, v []bool) *Tensor[bool] {
	t.Helper()
	x, err := tensorFrom(v, []int{len(v)})
	if err != nil {
		t.Fatal(err)
	}
	return x
}

// cmplx 内核自检（float32 提升路径）。
func TestDtypeOpsF32Promote(t *testing.T) {
	z, _ := New([]complex64{complex64(1 + 2i), complex64(-3 + 0.5i)}, 2)
	a, err := Angle[complex64, float32](z)
	if err != nil {
		t.Fatal(err)
	}
	want := cmplx.Phase(complex128(1 + 2i))
	if math.Abs(float64(a.Impl.Data[0])-want) > 1e-6 {
		t.Fatalf("f32 angle %v want %v", a.Impl.Data[0], want)
	}
	r, err := Real[complex64, float32](z)
	if err != nil {
		t.Fatal(err)
	}
	if r.Impl.Data[0] != 1 || r.Impl.Data[1] != -3 {
		t.Fatalf("f32 real %v", r.Impl.Data)
	}
	c64, err := CastTo[complex64, complex64](z)
	if err != nil {
		t.Fatal(err)
	}
	if c64.Impl.Data[0] != complex64(1+2i) {
		t.Fatalf("c64 cast %v", c64.Impl.Data[0])
	}
}

// cpxPin 是 [re, im] 对的切片（原 fft_test.go 定义；fft 域迁 gotorch/fft 后
// root 测试仍用此惯例，这里留一份别名副本）。
type cpxPin = [][2]float64
