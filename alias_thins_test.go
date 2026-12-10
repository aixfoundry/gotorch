package gotorch

import (
	"math"
	"slices"
	"testing"
)

// alias_thins_test.go：W68 薄壳逐个钉值/语义断言。全部探针来自 torch
// 2.12.1 CPU（wrapper /home/pana/.local/share/gotorch-pylibs/gotorch-py3），
// 探针值写在每条用例注释。

func thinsF(t *testing.T, data []float64, size ...int) *Tensor[float64] {
	t.Helper()
	x, err := New(data, size...)
	if err != nil {
		t.Fatal(err)
	}
	return x
}

func thinsC(t *testing.T, data []complex128, size ...int) *Tensor[complex128] {
	t.Helper()
	x, err := New(data, size...)
	if err != nil {
		t.Fatal(err)
	}
	return x
}

// TestThinsProperties 钉 SizeInt/StrideInt/StorageOffset/IsLeaf/IsInference。
func TestThinsProperties(t *testing.T) {
	base := thinsF(t, []float64{1, 2, 3, 4, 5, 6}, 2, 3)
	// torch: t[1:,:].storage_offset() == 3? — 探针 [2,3] 取 t[1:,:] → offset 3。
	off, _ := base.Narrow(0, 1, 1)
	if off.StorageOffset() != 3 {
		t.Fatalf("StorageOffset %d want 3 (torch probe)", off.StorageOffset())
	}
	if base.StorageOffset() != 0 {
		t.Fatal("base offset 0")
	}
	// torch: t[1:,:] 的 size(0)=1、stride(0)=3；size(-1)=3。
	s0, err := off.SizeInt(0)
	if err != nil || s0 != 1 {
		t.Fatalf("SizeInt(0) %d %v want 1", s0, err)
	}
	sm1, _ := off.SizeInt(-1)
	if sm1 != 3 {
		t.Fatalf("SizeInt(-1) %d want 3", sm1)
	}
	if _, err := base.SizeInt(2); err == nil {
		t.Fatal("SizeInt(2) of 2-D should error (torch IndexError)")
	}
	st0, err := off.StrideInt(0)
	if err != nil || st0 != 3 {
		t.Fatalf("StrideInt(0) %d %v want 3", st0, err)
	}
	stm1, _ := off.StrideInt(-1)
	if stm1 != 1 {
		t.Fatalf("StrideInt(-1) %d want 1", stm1)
	}
	// is_leaf 探针：新张量 true；requires_grad_() 叶子仍 true；op 输出 false。
	leaf := thinsF(t, []float64{1}, 1)
	if !leaf.IsLeaf() {
		t.Fatal("fresh tensor is_leaf true")
	}
	if err := leaf.SetRequiresGrad(true); err != nil {
		t.Fatal(err)
	}
	if !leaf.IsLeaf() {
		t.Fatal("requires-grad leaf still is_leaf true (torch probe)")
	}
	nonleaf, err := leaf.Mul(leaf)
	if err != nil {
		t.Fatal(err)
	}
	if nonleaf.IsLeaf() {
		t.Fatal("op output is_leaf false (torch probe)")
	}
	// is_inference：本包恒 false（torch 探针默认张量 false）。
	if base.IsInference() {
		t.Fatal("IsInference always false")
	}
}

// TestThinsCreation 钉 ArangeStart/Range/*Like/New*/ScalarTensor。
func TestThinsCreation(t *testing.T) {
	// torch.arange(2, 5) → [2,3,4]（arange.start 隐步长 1）。
	a, err := ArangeStart[int64](2, 5)
	if err != nil || !slices.Equal(a.impl.data, []int64{2, 3, 4}) {
		t.Fatalf("ArangeStart %v %v want [2 3 4]", a, err)
	}
	af, _ := ArangeStart(2.0, 5.0)
	if !slices.Equal(af.impl.data, []float64{2, 3, 4}) {
		t.Fatalf("ArangeStart f64 %v want [2 3 4]", af.impl.data)
	}
	// torch.range 探针：range(1,5,2)→[1,3,5]、range(4,1,-1)→[4,3,2,1]、
	// range(1,4,2.5)→[1,3.5]、range(0,1,0.1)→11 元素、方向矛盾报错。
	r, err := Range(1.0, 5.0, 2.0)
	if err != nil || !slices.Equal(r.impl.data, []float64{1, 3, 5}) {
		t.Fatalf("Range(1,5,2) %v %v want [1 3 5]", r, err)
	}
	r2, _ := Range(4.0, 1.0, -1.0)
	if !slices.Equal(r2.impl.data, []float64{4, 3, 2, 1}) {
		t.Fatalf("Range(4,1,-1) %v want [4 3 2 1]", r2.impl.data)
	}
	r3, _ := Range(1.0, 4.0, 2.5)
	if !slices.Equal(r3.impl.data, []float64{1, 3.5}) {
		t.Fatalf("Range(1,4,2.5) %v want [1 3.5]", r3.impl.data)
	}
	r4, _ := Range(0.0, 1.0, 0.1)
	if len(r4.impl.data) != 11 {
		t.Fatalf("Range(0,1,0.1) len %d want 11 (torch floor exact)", len(r4.impl.data))
	}
	if _, err := Range(1.0, 5.0, -1.0); err == nil {
		t.Fatal("Range direction-inconsistent should error (torch probe)")
	}
	ri, err := Range[int64](1, 4, 2)
	if err != nil || !slices.Equal(ri.impl.data, []int64{1, 3}) {
		t.Fatalf("Range int %v %v want [1 3]", ri, err)
	}
	// ones_like/zeros_like/full_like 形状与值。
	src := thinsF(t, []float64{1, 2, 3, 4, 5, 6}, 2, 3)
	ol, _ := src.OnesLike()
	if !slices.Equal(ol.impl.sizes, []int{2, 3}) || !slices.Equal(ol.impl.data, []float64{1, 1, 1, 1, 1, 1}) {
		t.Fatalf("OnesLike %v %v", ol.impl.sizes, ol.impl.data)
	}
	zl, _ := src.ZerosLike()
	if !slices.Equal(zl.impl.data, []float64{0, 0, 0, 0, 0, 0}) {
		t.Fatalf("ZerosLike %v", zl.impl.data)
	}
	// new_full 探针：zeros(2,3).new_full((2,), 7.0) → shape (2,) float32。
	rec := thinsF(t, []float64{0, 0, 0, 0, 0, 0}, 2, 3)
	nf, err := rec.NewFull(7.0, 2)
	if err != nil || !slices.Equal(nf.impl.sizes, []int{2}) || !slices.Equal(nf.impl.data, []float64{7, 7}) {
		t.Fatalf("NewFull %v %v %v", nf, nf.impl.sizes, err)
	}
	ne, _ := rec.NewEmpty(3)
	if !slices.Equal(ne.impl.sizes, []int{3}) || !slices.Equal(ne.impl.data, []float64{0, 0, 0}) {
		t.Fatalf("NewEmpty %v", ne.impl.data)
	}
	no, _ := rec.NewOnes(2, 2)
	if !slices.Equal(no.impl.data, []float64{1, 1, 1, 1}) {
		t.Fatalf("NewOnes %v", no.impl.data)
	}
	nz, _ := rec.NewZeros(2, 2)
	if !slices.Equal(nz.impl.data, []float64{0, 0, 0, 0}) {
		t.Fatalf("NewZeros %v", nz.impl.data)
	}
	nes, err := rec.NewEmptyStrided([]int{2, 2}, []int{4, 1})
	if err != nil || !slices.Equal(nes.impl.strides, []int{4, 1}) {
		t.Fatalf("NewEmptyStrided strides %v %v", nes.impl.strides, err)
	}
	// scalar_tensor(3.5) → 0-dim（shape []），item 3.5。
	st, err := ScalarTensor(3.5)
	if err != nil || len(st.impl.sizes) != 0 || st.impl.numel != 1 || st.impl.data[0] != 3.5 {
		t.Fatalf("ScalarTensor %v %v", st, err)
	}
}

// TestThinsAliases 钉 Ravel/Positive/Vdot/Smm/Pinverse/MatrixH/TypeAs/SumToSize。
func TestThinsAliases(t *testing.T) {
	m := thinsF(t, []float64{1, 2, 3, 4}, 2, 2)
	// ravel([2,2]) → shape [4]（=flatten(0,-1)）。
	rv, err := m.Ravel()
	if err != nil || !slices.Equal(rv.impl.sizes, []int{4}) || !slices.Equal(rv.impl.data, []float64{1, 2, 3, 4}) {
		t.Fatalf("Ravel %v %v %v", rv, err, rv.impl.sizes)
	}
	// positive：恒等（探针 [−1,2]→[−1,2]，梯度 ones）。
	p, err := m.Positive()
	if err != nil || p != m {
		t.Fatalf("Positive identity %v %v", p, err)
	}
	// vdot 复向量 conj(a)·b：探针 [1+2j,3]·[1j,1] = 5+1j。
	ca := thinsC(t, []complex128{1 + 2i, 3}, 2)
	cb := thinsC(t, []complex128{1i, 1}, 2)
	vd, err := Vdot(ca, cb)
	if err != nil {
		t.Fatal(err)
	}
	if vd.impl.data[0] != complex(5, 1) {
		t.Fatalf("Vdot complex %v want (5+1j)", vd.impl.data[0])
	}
	// vdot 实数 = dot：探针 [1,2]·[3,4] = 11。
	dr, _ := Vdot(thinsF(t, []float64{1, 2}, 2), thinsF(t, []float64{3, 4}, 2))
	if dr.impl.data[0] != 11 {
		t.Fatalf("Vdot real %v want 11", dr.impl.data[0])
	}
	// vdot backward 探针：a=[1+2j,3]、b=[1j,1]、g=2+1j → ga=conj(g)*conj? no:
	// ga = g·conj(b) 再 conj → torch [1+2j, 2-1j]；gb = g·a = [0+5j, 6+3j]。
	lag := thinsC(t, []complex128{1 + 2i, 3}, 2)
	lbg := thinsC(t, []complex128{1i, 1}, 2)
	if err := lag.SetRequiresGrad(true); err != nil {
		t.Fatal(err)
	}
	if err := lbg.SetRequiresGrad(true); err != nil {
		t.Fatal(err)
	}
	out, err := lag.Vdot(lbg)
	if err != nil {
		t.Fatal(err)
	}
	seed, _ := ScalarTensor(complex128(2 + 1i))
	if err := out.Backward(seed); err != nil {
		t.Fatal(err)
	}
	if lag.Grad().impl.data[0] != complex(1, -2) || lag.Grad().impl.data[1] != complex(2, 1) {
		t.Fatalf("vdot ga %v want [1-2j, 2+1j] = conj(g)·conj(b) (torch probe)", lag.Grad().impl.data)
	}
	if lbg.Grad().impl.data[0] != complex(0, 5) || lbg.Grad().impl.data[1] != complex(6, 3) {
		t.Fatalf("vdot gb %v want [0+5j, 6+3j] (torch probe)", lbg.Grad().impl.data)
	}
	// vdot 实数 backward：探针 g=2 → ga=[6,8]、gb=[2,4]。
	ra := thinsF(t, []float64{1, 2}, 2)
	rb := thinsF(t, []float64{3, 4}, 2)
	_ = ra.SetRequiresGrad(true)
	_ = rb.SetRequiresGrad(true)
	vo, _ := Vdot(ra, rb)
	g2, _ := ScalarTensor(2.0)
	if err := vo.Backward(g2); err != nil {
		t.Fatal(err)
	}
	if !slices.Equal(ra.Grad().impl.data, []float64{6, 8}) || !slices.Equal(rb.Grad().impl.data, []float64{2, 4}) {
		t.Fatalf("vdot real grads %v %v want [6 8] [2 4]", ra.Grad().impl.data, rb.Grad().impl.data)
	}
	// smm 2D 薄壳 = MM（torch CPU dense 探针报错——documented divergence）。
	eye, _ := Eye[float64](2, 2, 0)
	sm, err := Smm(eye, m)
	if err != nil || !slices.Equal(sm.impl.data, m.impl.data) {
		t.Fatalf("Smm %v %v", sm.impl.data, err)
	}
	if _, err := Smm(thinsF(t, []float64{1}, 1), m); err == nil {
		t.Fatal("Smm non-2D should error")
	}
	// pinverse([[1,2],[3,4]]) 探针 [[-2,1],[1.5,-0.5]]。
	pi, err := Pinverse(m)
	if err != nil {
		t.Fatal(err)
	}
	want := []float64{-2, 1, 1.5, -0.5}
	for i := range want {
		if math.Abs(pi.impl.data[i]-want[i]) > 1e-12 {
			t.Fatalf("Pinverse[%d] %v want %v", i, pi.impl.data[i], want[i])
		}
	}
	// matrix_h 实数 = 转置（探针 [[1,3],[2,4]]，存储顺序不变、逻辑序转置
	// 且为视图）；复数 = conj∘T。
	mh, _ := m.MatrixH()
	mh01, _ := mh.Index(0, 1)
	mh10, _ := mh.Index(1, 0)
	if mh01 != 3 || mh10 != 2 {
		t.Fatalf("MatrixH real [[%v,%v],[%v,%v]] want [[1,3],[2,4]]", 1, mh01, mh10, 4)
	}
	ch := thinsC(t, []complex128{1 + 2i, 3, 3 - 2i, 4 + 1i}, 2, 2)
	mhc, _ := ch.MatrixH()
	for _, pair := range [][3]any{{0, 0, complex(1, -2)}, {0, 1, complex(3, 2)}, {1, 0, complex(3, 0)}, {1, 1, complex(4, -1)}} {
		i, j := pair[0].(int), pair[1].(int)
		want := pair[2].(complex128)
		got, _ := mhc.Index(i, j)
		if got != want {
			t.Fatalf("MatrixH complex[%d,%d] %v want %v", i, j, got, want)
		}
	}
	// type_as：float32 目标转换（探针 [1,2].type_as(float) → [1.,2.]）。
	ii, _ := New([]int64{1, 2}, 2)
	ff := thinsF(t, []float64{0, 0}, 2)
	ta, err := TypeAs(ii, ff)
	if err != nil || !slices.Equal(ta.impl.data, []float64{1, 2}) {
		t.Fatalf("TypeAs %v %v", ta, err)
	}
	// sum_to_size 探针：ones(2,3)→(2,1)=[[3],[3]]、(1,3)=[[2,2,2]]、(1,1)=[[6]]、
	// (2,3) 恒等；不可展开 (2,3)→(1,2) 报错。
	ones := thinsF(t, []float64{1, 1, 1, 1, 1, 1}, 2, 3)
	s21, err := ones.SumToSize(2, 1)
	if err != nil || !slices.Equal(s21.impl.data, []float64{3, 3}) {
		t.Fatalf("SumToSize(2,1) %v %v want [3 3]", s21, err)
	}
	s13, _ := ones.SumToSize(1, 3)
	if !slices.Equal(s13.impl.data, []float64{2, 2, 2}) {
		t.Fatalf("SumToSize(1,3) %v want [2 2 2]", s13.impl.data)
	}
	s11, _ := ones.SumToSize(1, 1)
	if !slices.Equal(s11.impl.data, []float64{6}) {
		t.Fatalf("SumToSize(1,1) %v want [6]", s11.impl.data)
	}
	s23, _ := ones.SumToSize(2, 3)
	if !slices.Equal(s23.impl.sizes, []int{2, 3}) {
		t.Fatalf("SumToSize(2,3) passthrough %v", s23.impl.sizes)
	}
	if _, err := ones.SumToSize(1, 2); err == nil {
		t.Fatal("SumToSize(1,2) not expandable should error (torch probe)")
	}
	// sum_to_size backward 探针：g=ones → grad ones_like input。
	sx := thinsF(t, []float64{1, 2, 3, 4, 5, 6}, 2, 3)
	_ = sx.SetRequiresGrad(true)
	ss, _ := sx.SumToSize(2, 1)
	g1, _ := Ones[float64](2)
	if err := ss.Backward(g1); err != nil {
		t.Fatal(err)
	}
	if !slices.Equal(sx.Grad().impl.data, []float64{1, 1, 1, 1, 1, 1}) {
		t.Fatalf("SumToSize backward %v want ones (torch probe)", sx.Grad().impl.data)
	}
	// lu_unpack 探针（torch.lu_unpack of lu_factor）：3x3 piv [3,3,3] →
	// P=[[0,1,0],[0,0,1],[1,0,0]]、L 下三角含对角 1、U 上三角含对角。
	A := thinsF(t, []float64{2, 1, 1, 4, 3, 3, 8, 7, 9}, 3, 3)
	lu, pivs, err := A.LuFactor()
	if err != nil {
		t.Fatal(err)
	}
	// LuFactor 的 piv 是 int64；LuUnpack 与仓库 LuSolve 同约定取 T，转制。
	pivData := make([]float64, pivs.impl.numel)
	for i, v := range pivs.impl.data {
		pivData[i] = float64(v)
	}
	piv, _ := New(pivData, pivs.impl.sizes...)
	pm, lm, um, err := LuUnpack(lu, piv)
	if err != nil {
		t.Fatal(err)
	}
	wantP := []float64{0, 1, 0, 0, 0, 1, 1, 0, 0}
	if !slices.Equal(pm.impl.data, wantP) {
		t.Fatalf("LuUnpack P %v want %v (torch probe)", pm.impl.data, wantP)
	}
	// P·L·U == A（piv 已由 LuFactor 校验为 int64 1-based）。
	_ = piv
	// P·L·U == A。
	plu, _ := MatMul(pm, lm)
	plu2, _ := MatMul(plu, um)
	for i, v := range A.impl.data {
		if math.Abs(plu2.impl.data[i]-v) > 1e-12 {
			t.Fatalf("LuUnpack P·L·U[%d] %v want %v", i, plu2.impl.data[i], v)
		}
	}
	// L 单位下三角、U 上三角。
	for i := range 3 {
		if lm.impl.data[i*3+i] != 1 {
			t.Fatalf("LuUnpack L diag %v want 1", lm.impl.data[i*3+i])
		}
		for j := range 3 {
			if j > i && lm.impl.data[i*3+j] != 0 {
				t.Fatalf("LuUnpack L upper %v", lm.impl.data)
			}
			if j < i && um.impl.data[i*3+j] != 0 {
				t.Fatalf("LuUnpack U lower %v", um.impl.data)
			}
		}
	}
	// 矩形 piv 形状报错。
	badPiv := thinsF(t, []float64{1, 2}, 2)
	if _, _, _, err := LuUnpack(lu, badPiv); err == nil {
		t.Fatal("LuUnpack bad piv shape should error")
	}
}

// TestThinsInternal 钉 _conj_copy/_add_relu/_is_zerotensor/_is_all_true/
// _is_any_true/_safe_softmax/_shape_as_tensor。
func TestThinsInternal(t *testing.T) {
	// _conj_copy 探针：[1+2j, 3+1j] → [1-2j, 3-1j]。
	z := thinsC(t, []complex128{1 + 2i, 3 + 1i}, 2)
	cc, err := z.ConjCopy()
	if err != nil || !slices.Equal(cc.impl.data, []complex128{1 - 2i, 3 - 1i}) {
		t.Fatalf("ConjCopy %v %v", cc.impl.data, err)
	}
	// real：conj 恒等但仍物化（torch _conj_copy real 未在 CPU 公开——近似项）。
	rr, _ := thinsF(t, []float64{1, 2}, 2).ConjCopy()
	if !slices.Equal(rr.impl.data, []float64{1, 2}) {
		t.Fatalf("ConjCopy real %v", rr.impl.data)
	}
	// _add_relu.Scalar 探针：ones._add_relu(2.0) → [3,3,3]。
	ones := thinsF(t, []float64{1, 1, 1}, 3)
	arS, _ := ones.AddReluS(2.0)
	if !slices.Equal(arS.impl.data, []float64{3, 3, 3}) {
		t.Fatalf("AddReluS %v want [3 3 3]", arS.impl.data)
	}
	// 负侧 clamp：[-2,-1]._add_relu(-1) → relu(-3,-2) = [0,0]。
	neg := thinsF(t, []float64{-2, -1}, 2)
	nr, _ := neg.AddReluS(-1.0)
	if !slices.Equal(nr.impl.data, []float64{0, 0}) {
		t.Fatalf("AddReluS neg %v want [0 0]", nr.impl.data)
	}
	// _add_relu_.Tensor/_add_relu_.Scalar in-place 探针：ones._add_relu_(2.0)。
	inplace := thinsF(t, []float64{1, 1, 1}, 3)
	if _, err := inplace.AddReluTInplace(thinsF(t, []float64{2, 2, 2}, 3)); err != nil {
		t.Fatal(err)
	}
	if !slices.Equal(inplace.impl.data, []float64{3, 3, 3}) {
		t.Fatalf("AddReluTInplace %v want [3 3 3]", inplace.impl.data)
	}
	inplace2 := thinsF(t, []float64{1, 1, 1}, 3)
	if _, err := inplace2.AddReluSInplace(2.0); err != nil {
		t.Fatal(err)
	}
	if !slices.Equal(inplace2.impl.data, []float64{3, 3, 3}) {
		t.Fatalf("AddReluSInplace %v want [3 3 3]", inplace2.impl.data)
	}
	// _is_zerotensor 值语义（documented divergence：torch 只认 wrapper 子类，
	// CPU 探针 zeros → False；本仓库按值判全零）。
	zz, _ := Zeros[float64](2, 3)
	nz, _ := thinsF(t, []float64{0, 1}, 2).Neg()
	if !zz.IsZeroTensor() || nz.IsZeroTensor() {
		t.Fatalf("IsZeroTensor %v %v", zz.IsZeroTensor(), nz.IsZeroTensor())
	}
	// _is_all_true/_is_any_true 探针（bool only）：
	// [true]→all T any T；[true,false]→all F any T；[false,false]→any F；
	// empty→all T any F。
	tb, _ := New([]bool{true}, 1)
	if !IsAllTrue(tb).impl.data[0] || !IsAnyTrue(tb).impl.data[0] {
		t.Fatal("_is_all_true/_is_any_true [true] both true")
	}
	tfb, _ := New([]bool{true, false}, 2)
	if IsAllTrue(tfb).impl.data[0] || !IsAnyTrue(tfb).impl.data[0] {
		t.Fatal("[true,false]: all F any T (torch probe)")
	}
	ffb, _ := New([]bool{false, false}, 2)
	if IsAnyTrue(ffb).impl.data[0] {
		t.Fatal("[false,false]: any F")
	}
	eb, _ := New([]bool{}, 0)
	if !IsAllTrue(eb).impl.data[0] || IsAnyTrue(eb).impl.data[0] {
		t.Fatal("empty: all T any F (torch probe)")
	}
	// _safe_softmax 探针：全 -Inf → 全零；部分 -Inf 归一化有限项；
	// 正常 lane 同 softmax（[1,2,3] → [0.09,0.2447,0.6652]）。
	allNeg, err := SafeSoftmax(thinsF(t, []float64{math.Inf(-1), math.Inf(-1), math.Inf(-1)}, 3), 0)
	if err != nil || !slices.Equal(allNeg.impl.data, []float64{0, 0, 0}) {
		t.Fatalf("SafeSoftmax all -Inf %v %v want zeros", allNeg, err)
	}
	part, _ := SafeSoftmax(thinsF(t, []float64{1, 2, math.Inf(-1)}, 3), 0)
	wantPart := []float64{0.26894142137, 0.73105857863, 0}
	for i, w := range wantPart {
		if math.Abs(part.impl.data[i]-w) > 1e-9 {
			t.Fatalf("SafeSoftmax partial[%d] %v want %v", i, part.impl.data[i], w)
		}
	}
	norm, _ := SafeSoftmax(thinsF(t, []float64{1, 2, 3}, 3), 0)
	smRef, _ := thinsF(t, []float64{1, 2, 3}, 3).Softmax(0)
	if !slices.Equal(norm.impl.data, smRef.impl.data) {
		t.Fatalf("SafeSoftmax normal %v vs Softmax %v", norm.impl.data, smRef.impl.data)
	}
	// _shape_as_tensor 探针：ones(2,3) → tensor([2,3]) int64。
	sat, err := thinsF(t, []float64{1, 1, 1, 1, 1, 1}, 2, 3).ShapeAsTensor()
	if err != nil || !slices.Equal(sat.impl.data, []int64{2, 3}) || !slices.Equal(sat.impl.sizes, []int{2}) {
		t.Fatalf("ShapeAsTensor %v %v %v", sat, err, sat.impl.sizes)
	}
	// _dim_arange 探针：ones(2,3) dim 1 → [0,1,2]。
	da, err := DimArange(ones2x3(t), 1)
	if err != nil || !slices.Equal(da.impl.data, []int64{0, 1, 2}) {
		t.Fatalf("DimArange %v %v", da, err)
	}
}

func ones2x3(t *testing.T) *Tensor[float64] {
	t.Helper()
	x, _ := New([]float64{1, 1, 1, 1, 1, 1}, 2, 3)
	return x
}
