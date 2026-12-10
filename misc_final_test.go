package gotorch

import (
	"math"
	"os"
	"slices"
	"testing"
)

// misc_final_test.go：W69 杂项清扫批次。钉值探针全部来自 torch 2.12.1
// CPU wrapper（/home/pana/.local/share/gotorch-pylibs/gotorch-py3），探针
// 数值逐条写在用例注释；FD 用 checkGrad/runFDAll（fdTol=1e-5）。

func mfF(t *testing.T, data []float64, size ...int) *Tensor[float64] {
	t.Helper()
	x, err := New(append([]float64{}, data...), size...)
	if err != nil {
		t.Fatal(err)
	}
	return x
}

// logicalData reads the tensor's logical-order elements (Data() returns the
// whole shared storage for contiguous views, so tests need this).
func logicalData[T DType](t *Tensor[T]) []T {
	out := make([]T, 0, t.impl.numel)
	for v := range t.iterSeq() {
		out = append(out, v)
	}
	return out
}

func mfIdx(t *testing.T, data []int64, size ...int) *Tensor[int64] {
	t.Helper()
	x, err := New(data, size...)
	if err != nil {
		t.Fatal(err)
	}
	return x
}

// TestVSplitPins: 探针 arange(12).reshape(4,3) vsplit(2) → [(2,3),(2,3)]，
// 第 1 段 [[0,1,2],[3,4,5]]；array 形 [3,-3] → [(3,3),(0,3),(3,3)]；
// 1-D 报 "requires a tensor with at least 2 dimension"；不整除报
// "not divisible by the split_size"。
func TestVSplitPins(t *testing.T) {
	x := mfF(t, []float64{0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11}, 4, 3)
	parts, err := x.VSplitInt(2)
	if err != nil {
		t.Fatal(err)
	}
	if len(parts) != 2 || !slices.Equal(parts[0].Shape(), []int{2, 3}) {
		t.Fatalf("vsplit shapes %v", shapesOf(parts))
	}
	if !slices.Equal(logicalData(parts[0]), []float64{0, 1, 2, 3, 4, 5}) ||
		!slices.Equal(logicalData(parts[1]), []float64{6, 7, 8, 9, 10, 11}) {
		t.Fatalf("vsplit data %v %v", logicalData(parts[0]), logicalData(parts[1]))
	}
	arr, err := x.VSplitArray([]int{3, 3})
	if err != nil {
		t.Fatal(err)
	}
	// 探针 [3,3] → [(3,3),(0,3),(3,3)]（边界裁剪、空段合法）。
	if len(arr) != 3 || !slices.Equal(arr[1].Shape(), []int{0, 3}) {
		t.Fatalf("vsplit array shapes %v %v", len(arr), shapesOf(arr))
	}
	if _, err := mfF(t, []float64{1, 2, 3, 4}, 4).VSplitInt(2); err == nil {
		t.Fatal("vsplit 1-D must error")
	}
	if _, err := mfF(t, []float64{1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12}, 4, 3).VSplitInt(3); err == nil {
		t.Fatal("vsplit indivisible must error")
	}
	// 双形态：包级 vs 方法（形状断言已覆盖语义）。
	if _, errF := VSplitInt(x, 2); errF != nil {
		t.Fatal(errF)
	}
}

func shapesOf[T DType](ts []*Tensor[T]) []int {
	out := make([]int, 0, len(ts))
	for _, p := range ts {
		out = append(out, product(p.Shape()))
		_ = p
	}
	return out
}

// TestLogicalInplacePins: 探针 [1,0,1]&[1,1,0]→[1,0,0]、logical_not_ →
// [0,1]、float self [1.0,0.0,2.0]&[1,0,0]→[1.0,0.0,0.0]、bool 精确写
// true/false。
func TestLogicalInplacePins(t *testing.T) {
	a := mfF(t, []float64{1, 0, 1}, 3)
	b := mfF(t, []float64{1, 1, 0}, 3)
	out, err := a.LogicalAndInplace(b)
	if err != nil || out != a {
		t.Fatalf("logical_and_ self=%v err=%v", out == a, err)
	}
	if !slices.Equal(a.Data(), []float64{1, 0, 0}) {
		t.Fatalf("logical_and_ %v", a.Data())
	}
	n := mfF(t, []float64{1, 0}, 2)
	if _, err := n.LogicalNotInplace(); err != nil {
		t.Fatal(err)
	}
	if !slices.Equal(n.Data(), []float64{0, 1}) {
		t.Fatalf("logical_not_ %v", n.Data())
	}
	o := mfF(t, []float64{1, 0}, 2)
	if _, err := o.LogicalOrInplace(mfF(t, []float64{0, 0}, 2)); err != nil {
		t.Fatal(err)
	}
	if !slices.Equal(o.Data(), []float64{1, 0}) {
		t.Fatalf("logical_or_ %v", o.Data())
	}
	xo := mfF(t, []float64{1, 0}, 2)
	if _, err := xo.LogicalXorInplace(mfF(t, []float64{1, 1}, 2)); err != nil {
		t.Fatal(err)
	}
	if !slices.Equal(xo.Data(), []float64{0, 1}) {
		t.Fatalf("logical_xor_ %v", xo.Data())
	}
	// bool 张量：结果精确 bool 值。
	ba, _ := New([]bool{true, false}, 2)
	bb, _ := New([]bool{true, true}, 2)
	if _, err := ba.LogicalAndInplace(bb); err != nil {
		t.Fatal(err)
	}
	if !slices.Equal(ba.Data(), []bool{true, false}) {
		t.Fatalf("bool and_ %v", ba.Data())
	}
	// 广播改 self 形状必须报错（inplaceWrite 守卫）。
	if _, err := mfF(t, []float64{1, 0}, 2).LogicalAndInplace(mfF(t, []float64{1, 0, 1}, 3)); err == nil {
		t.Fatal("logical_and_ broadcast must error")
	}
}

// TestMaskedFillFamily: 探针 masked_fill.Tensor [[T,F,T],[F,T,F]] v=-2.5 →
// [[-2.5,1,-2.5],[1,-2.5,1]]；rank-1 value（含 numel-1）报 "only supports a
// 0-dimensional value tensor"；masked_fill_ 返回 self。
func TestMaskedFillFamily(t *testing.T) {
	x := mfF(t, []float64{1, 1, 1, 1, 1, 1}, 2, 3)
	mask, _ := New([]bool{true, false, true, false, true, false}, 2, 3)
	v0 := Scalar(-2.5)
	out, err := x.MaskedFillT(mask, v0)
	if err != nil {
		t.Fatal(err)
	}
	if !slices.Equal(out.Data(), []float64{-2.5, 1, -2.5, 1, -2.5, 1}) {
		t.Fatalf("masked_fill.Tensor %v", out.Data())
	}
	v1r, _ := New([]float64{2.0}, 1)
	if _, err := x.MaskedFillT(mask, v1r); err == nil {
		t.Fatal("rank-1 value must error")
	}
	tt := mfF(t, []float64{1, 1}, 2)
	ret, err := tt.MaskedFillSInplace(NewMask(t, []bool{true, false}, 2), -3.5)
	if err != nil || ret != tt || !slices.Equal(tt.Data(), []float64{-3.5, 1}) {
		t.Fatalf("masked_fill_ self=%v data=%v err=%v", ret == tt, tt.Data(), err)
	}
	tt2 := mfF(t, []float64{1, 1}, 2)
	if _, err := tt2.MaskedFillTInplace(NewMask(t, []bool{false, true}, 2), v0); err != nil {
		t.Fatal(err)
	}
	if !slices.Equal(tt2.Data(), []float64{1, -2.5}) {
		t.Fatalf("masked_fill_.Tensor %v", tt2.Data())
	}
}

func NewMask(t *testing.T, b []bool, size ...int) *Tensor[bool] {
	t.Helper()
	m, err := New(b, size...)
	if err != nil {
		t.Fatal(err)
	}
	return m
}

// TestIndexFillTDim: 探针 index_fill_.int_Tensor dim0 idx=[1] v=7 →
// [[1,1,1],[7,7,7]]；rank-1 value 报错；.int_Scalar 薄壳与 IndexFill 一致。
func TestIndexFillTDim(t *testing.T) {
	x := mfF(t, []float64{1, 1, 1, 1, 1, 1}, 2, 3)
	v := Scalar(7.0)
	out, err := x.IndexFillTDim(0, mfIdx(t, []int64{1}, 1), v)
	if err != nil {
		t.Fatal(err)
	}
	if !slices.Equal(out.Data(), []float64{1, 1, 1, 7, 7, 7}) {
		t.Fatalf("index_fill_.int_Tensor %v", out.Data())
	}
	v1, _ := New([]float64{7}, 1)
	if _, err := x.IndexFillTDim(0, mfIdx(t, []int64{1}, 1), v1); err == nil {
		t.Fatal("rank-1 value must error")
	}
	sd, err := x.IndexFillSDim(1, mfIdx(t, []int64{0, 2}, 2), -1)
	if err != nil {
		t.Fatal(err)
	}
	if !slices.Equal(sd.Data(), []float64{-1, 1, -1, -1, 1, -1}) {
		t.Fatalf("index_fill_.int_Scalar %v", sd.Data())
	}
}

// TestScatterReduceInplace: 探针 ones(3,5) idx=[[0],[1],[2]] src=2 fill →
// sum inc_self → 对角位 3、返回 self。
func TestScatterReduceInplace(t *testing.T) {
	x := mfF(t, []float64{1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1}, 3, 5)
	idx, _ := New([]int64{0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 2, 2, 2, 2, 2}, 3, 5)
	src := mfF(t, []float64{2, 0, 0, 0, 0, 2, 0, 0, 0, 0, 2, 0, 0, 0, 0}, 3, 5)
	ret, err := x.ScatterReduceInplace(0, idx, src, "sum", true)
	if err != nil || ret != x {
		t.Fatalf("self=%v err=%v", ret == x, err)
	}
	// 探针 sum inc_self [[3,1,1,1,1],[3,...],[3,...]]。
	if !slices.Equal(x.Data(), []float64{3, 1, 1, 1, 1, 3, 1, 1, 1, 1, 3, 1, 1, 1, 1}) {
		t.Fatalf("scatter_reduce_ %v", x.Data())
	}
	// sum 精确钉值（1-D 探针）：ones(3) idx=[0,1,1] src=[5,6,7] amax inc →
	// [5,7,1]。
	y := mfF(t, []float64{1, 1, 1}, 3)
	yidx := mfIdx(t, []int64{0, 1, 1}, 3)
	ysrc := mfF(t, []float64{5, 6, 7}, 3)
	if _, err := y.ScatterReduceInplace(0, yidx, ysrc, "max", true); err != nil {
		t.Fatal(err)
	}
	if !slices.Equal(y.Data(), []float64{5, 7, 1}) {
		t.Fatalf("scatter_reduce_ amax %v", y.Data())
	}
}

// TestRmsNormPinsFD: 探针 [1,2,3] w=[1,0.5,2] →
// [0.4629100498862757, 0.4629100498862757, 2.7774602993176543]；
// eps=nil 默认 dtype eps（探针 [1e-7] → 0.9890793030567286）；normalized_shape
// 非尾维/权重失配报错；FD 双叶。
func TestRmsNormPinsFD(t *testing.T) {
	// FD 双叶（探针 autograd 值不同 pin，靠 FD 验证公式）。
	a := fdLeafT([]float64{1, -2, 0.5, 3, -0.25, 2}, 2, 3)
	w := fdLeafT([]float64{1, 0.5, 2}, 3)
	runFDAll(t, "rmsnorm", []*Tensor[float64]{a, w}, func(ls []*Tensor[float64]) (*Tensor[float64], error) {
		return RmsNorm(ls[0], []int{3}, ls[1], nil)
	})
	// 钉值（torch 2.12.1）：x=[1,2,3] w=[1,.5,2]。
	x := mfF(t, []float64{1, 2, 3}, 3)
	wt := mfF(t, []float64{1, 0.5, 2}, 3)
	y, err := RmsNorm(x, []int{3}, wt, nil)
	if err != nil {
		t.Fatal(err)
	}
	want := []float64{0.4629100498862757, 0.4629100498862757, 2.7774602993176543}
	if !approxF(y.Data(), want, 1e-12) {
		t.Fatalf("rms_norm %v", y.Data())
	}
	// 无权重钉值：[1,2,3] → [0.46291, 0.92582, 1.38873]。
	y2, err := RmsNorm(x, []int{3}, nil, nil)
	if err != nil {
		t.Fatal(err)
	}
	want2 := []float64{0.4629100498862757, 0.9258200997725514, 1.3887301496588271}
	if !approxF(y2.Data(), want2, 1e-12) {
		t.Fatalf("rms_norm now %v", y2.Data())
	}
	// 显式 eps：1e-2 → [0.4624148705148565, 0.924829741029713, 1.3872446115445696]。
	e := 1e-2
	y3, err := RmsNorm(x, []int{3}, nil, &e)
	if err != nil {
		t.Fatal(err)
	}
	want3 := []float64{0.4624148705148565, 0.924829741029713, 1.3872446115445696}
	if !approxF(y3.Data(), want3, 1e-12) {
		t.Fatalf("rms_norm eps %v", y3.Data())
	}
	// 多维 normalized_shape 形状校验。
	if _, err := RmsNorm(mfF(t, []float64{1, 2, 3, 4, 5, 6}, 2, 3), []int{3}, nil, nil); err != nil {
		t.Fatalf("rms (3,) on (2,3) legal: %v", err)
	}
	if _, err := RmsNorm(mfF(t, []float64{1, 2, 3, 4, 5, 6}, 2, 3), []int{2}, nil, nil); err == nil {
		t.Fatal("normalized_shape mismatch must error")
	}
	w2 := mfF(t, []float64{1, 2}, 2)
	if _, err := RmsNorm(x, []int{3}, w2, nil); err == nil {
		t.Fatal("weight shape mismatch must error")
	}
	// 双形态：方法版一致。
	ym, err := x.RmsNorm([]int{3}, wt, nil)
	if err != nil || !slices.Equal(ym.Data(), y.Data()) {
		t.Fatalf("rms dual form %v %v", err, ym.Data())
	}
}

// TestNormExceptDimPinsFD: 探针 r2 dim0 → (2,1) [3.7416,8.7749]、dim1 →
// (1,3) [4.1231,5.3852,6.7082]、dim=-1 → 标量 9.5394、r1 dim0 → |x| 逐元；
// keepdim=false 压维 (3,)；dim 越界报 torch 文本；FD（p=2 公式）。
func TestNormExceptDimPinsFD(t *testing.T) {
	a := fdLeafT([]float64{1, 2, 3, 4, 5, 6}, 2, 3)
	runFDAll(t, "ned", []*Tensor[float64]{a}, func(ls []*Tensor[float64]) (*Tensor[float64], error) {
		return NormExceptDim(ls[0], 0, true)
	})
	runFDAll(t, "ned-r1", []*Tensor[float64]{fdLeafT([]float64{1, -2, 3}, 3)}, func(ls []*Tensor[float64]) (*Tensor[float64], error) {
		return NormExceptDim(ls[0], 0, false)
	})
	v := mfF(t, []float64{1, 2, 3, 4, 5, 6}, 2, 3)
	n0, err := v.NormExceptDim(0, true)
	if err != nil || !slices.Equal(n0.Shape(), []int{2, 1}) {
		t.Fatalf("ned dim0 shape %v err %v", n0.Shape(), err)
	}
	if !approxF(n0.Data(), []float64{3.7416573867739413, 8.774964387392123}, 1e-12) {
		t.Fatalf("ned dim0 %v", n0.Data())
	}
	n1, _ := v.NormExceptDim(1, true)
	if !slices.Equal(n1.Shape(), []int{1, 3}) || !approxF(n1.Data(), []float64{4.123105625617661, 5.385164807134504, 6.708203932499369}, 1e-12) {
		t.Fatalf("ned dim1 %v %v", n1.Shape(), n1.Data())
	}
	ns, _ := v.NormExceptDim(-1, true)
	if len(ns.Shape()) != 0 || !approxF(ns.Data(), []float64{9.539392014169456}, 1e-12) {
		t.Fatalf("ned dim-1 %v %v", ns.Shape(), ns.Data())
	}
	n0k, _ := v.NormExceptDim(0, false)
	if !slices.Equal(n0k.Shape(), []int{2}) {
		t.Fatalf("ned keepdim=false %v", n0k.Shape())
	}
	r1 := mfF(t, []float64{0, 1, 2, 3}, 4)
	nr1, _ := r1.NormExceptDim(0, false)
	if !slices.Equal(nr1.Shape(), []int{4}) || !approxF(nr1.Data(), []float64{0, 1, 2, 3}, 1e-12) {
		t.Fatalf("ned rank1 %v", nr1.Data())
	}
	if _, err := v.NormExceptDim(2, true); err == nil {
		t.Fatal("dim out of range must error")
	}
}

// TestThresholdMishRad2DegNextAfterInplace: 探针 threshold_ [-2,0.5,3] th=-0.5
// val=-1 → [-1,0.5,3]、int [-2,5] th=0 val=-1 → [-1,5]；mish_ [-1,0,1] →
// [-0.30340146137410895, 0, 0.8650983882673103]；rad2deg_ [0.5,1] →
// [28.64788975654116, 57.29577951308232]；nextafter_ f64 1→2 = 1+2⁻⁵²。
func TestThresholdMishRad2DegNextAfterInplace(t *testing.T) {
	a := mfF(t, []float64{-2, 0.5, 3}, 3)
	ret, err := a.ThresholdInplace(-0.5, -1)
	if err != nil || ret != a || !slices.Equal(a.Data(), []float64{-1, 0.5, 3}) {
		t.Fatalf("threshold_ %v self=%v err=%v", a.Data(), ret == a, err)
	}
	ai, err := New([]int64{-2, 5}, 2)
	if err != nil {
		t.Fatal(err)
	}
	if _, err := ai.ThresholdInplace(0, -1); err != nil {
		t.Fatal(err)
	}
	if !slices.Equal(ai.Data(), []int64{-1, 5}) {
		t.Fatalf("threshold_ int %v", ai.Data())
	}
	m := mfF(t, []float64{-1, 0, 1}, 3)
	if _, err := m.MishInplace(); err != nil {
		t.Fatal(err)
	}
	if !approxF(m.Data(), []float64{-0.30340146137410895, 0, 0.8650983882673103}, 1e-12) {
		t.Fatalf("mish_ %v", m.Data())
	}
	r := mfF(t, []float64{0.5, 1}, 2)
	if _, err := r.Rad2DegInplace(); err != nil {
		t.Fatal(err)
	}
	if !approxF(r.Data(), []float64{28.64788975654116, 57.29577951308232}, 1e-9) {
		t.Fatalf("rad2deg_ %v", r.Data())
	}
	na := mfF(t, []float64{1}, 1)
	nb := mfF(t, []float64{2}, 1)
	if _, err := na.NextAfterInplace(nb); err != nil {
		t.Fatal(err)
	}
	if !approxF(na.Data(), []float64{1 + math.Pow(2, -52)}, 1e-18) {
		t.Fatalf("nextafter_ %v", na.Data())
	}
	// renorm_ 复用 base（base 已 FD+钉值），仅断言写回 self。
	rr := mfF(t, []float64{3, 4, 1, 1}, 2, 2)
	if _, err := rr.RenormInplace(2, 1, 2.5); err != nil {
		t.Fatal(err)
	}
	if !approxF(rr.Data(), []float64{2.5 / math.Sqrt(10) * 3, 2.5 / math.Sqrt(17) * 4,
		2.5 / math.Sqrt(10) * 1, 2.5 / math.Sqrt(17) * 1}, 1e-12) {
		t.Fatalf("renorm_ %v", rr.Data())
	}
}

// TestGradFlagFamily: requires_grad_ 薄壳、retain_grad no-op、retains_grad、
// set_data 沿 Set_ 语义。
func TestGradFlagFamily(t *testing.T) {
	x := mfF(t, []float64{1, 2}, 2)
	if err := x.RequiresGradSet(true); err != nil {
		t.Fatal(err)
	}
	if !requiresGradOf(x) {
		t.Fatal("requires_grad_ true")
	}
	x.RetainGrad() // no-op
	if x.RetainsGrad() {
		t.Fatal("leaf retains_grad must be false (torch pin)")
	}
	if err := x.RequiresGradSet(false); err != nil {
		t.Fatal(err)
	}
	// 非 leaf requires_grad_ 报错（torch 探针 "you can only change requires
	// grad flags of leaf variables"）。
	y := fdLeafT([]float64{1, 2}, 2)
	wrong, err := y.Mul(Scalar(2.0))
	if err != nil {
		t.Fatal(err)
	}
	if err := wrong.RequiresGradSet(false); err == nil {
		t.Fatal("non-leaf requires_grad_ must error")
	}
	// 非 leaf retains_grad：本仓库非 leaf 恒 True（doc 差异）。
	if !wrong.RetainsGrad() {
		t.Fatal("non-leaf retains_grad true in this repo")
	}
	// set_data：内容拷贝+形状替换（探针 set_ shape swap (3,)→(2,2)）。
	sd := mfF(t, []float64{0, 0, 0}, 3)
	src := mfF(t, []float64{1, 2, 3, 4}, 2, 2)
	if _, err := sd.SetData(src); err != nil {
		t.Fatal(err)
	}
	if !slices.Equal(sd.Shape(), []int{2, 2}) || !slices.Equal(sd.Data(), []float64{1, 2, 3, 4}) {
		t.Fatalf("set_data %v %v", sd.Shape(), sd.Data())
	}
	// src 修改不影响 sd（内容拷贝语义）。
	src.writeFlat(0, 99)
	if sd.Data()[0] != 1 {
		t.Fatal("set_data must copy")
	}
}

// Scalar wraps a scalar as a 0-D tensor (test helper).
func Scalar[T DType](v T) *Tensor[T] { return scalarTensor(v) }

// TestPutPins: 探针 put [1,3] v=[10,20] → [0,10,2,20,4,5]、返回拷贝；put_
// 返回 self；accumulate [1,1]+[10,20] → 位 1 = 31；负索引 [-1] → 末位；
// 越界报 "out of range: tried to access index 7 on a tensor of 6 elements."；
// values numel 失配报错；backward torch pin x=[1,0,1,…]（FD 只验未写位）。
func TestPutPins(t *testing.T) {
	x := mfF(t, []float64{0, 1, 2, 3, 4, 5}, 6)
	idx := mfIdx(t, []int64{1, 3}, 2)
	v := mfF(t, []float64{10, 20}, 2)
	out, err := x.Put(idx, v, false)
	if err != nil {
		t.Fatal(err)
	}
	if !slices.Equal(out.Data(), []float64{0, 10, 2, 20, 4, 5}) {
		t.Fatalf("put %v", out.Data())
	}
	if x.Data()[1] != 1 {
		t.Fatal("put must return a copy")
	}
	// accumulate：重复位累加（探针 [1,1]+[10,20] → 31）。
	xa := mfF(t, []float64{0, 1, 2, 3, 4, 5}, 6)
	oa, err := xa.Put(mfIdx(t, []int64{1, 1}, 2), mfF(t, []float64{10, 20}, 2), true)
	if err != nil {
		t.Fatal(err)
	}
	if !slices.Equal(oa.Data(), []float64{0, 31, 2, 3, 4, 5}) {
		t.Fatalf("put acc %v", oa.Data())
	}
	// 负索引折叠（探针 [-1] → 99 在末位）。
	xn := mfF(t, []float64{0, 1, 2, 3, 4, 5}, 6)
	on, err := xn.Put(mfIdx(t, []int64{-1}, 1), mfF(t, []float64{99}, 1), false)
	if err != nil {
		t.Fatal(err)
	}
	if !slices.Equal(on.Data(), []float64{0, 1, 2, 3, 4, 99}) {
		t.Fatalf("put neg %v", on.Data())
	}
	// 越界/失配报错（torch 文本）。
	if _, err := x.Put(mfIdx(t, []int64{7}, 1), mfF(t, []float64{1}, 1), false); err == nil {
		t.Fatal("put oob must error")
	}
	if _, err := x.Put(idx, mfF(t, []float64{10}, 1), false); err == nil {
		t.Fatal("put vlen must error")
	}
	// 2-D flat 索引（探针 [1,4] → [[0,-1,2],[3,-2,5]]）。
	p2 := mfF(t, []float64{0, 1, 2, 3, 4, 5}, 2, 3)
	o2, err := p2.Put(mfIdx(t, []int64{1, 4}, 2), mfF(t, []float64{-1, -2}, 2), false)
	if err != nil {
		t.Fatal(err)
	}
	if !slices.Equal(o2.Data(), []float64{0, -1, 2, 3, -2, 5}) {
		t.Fatalf("put 2d %v", o2.Data())
	}
	// put_ 返回 self。
	xp := mfF(t, []float64{0, 1, 2}, 3)
	ret, err := xp.PutInplace(mfIdx(t, []int64{0}, 1), mfF(t, []float64{9}, 1), false)
	if err != nil || ret != xp || xp.Data()[0] != 9 {
		t.Fatalf("put_ self=%v data=%v err=%v", ret == xp, xp.Data(), err)
	}
	// FD：values 与 x 的未写位（torch pin [1,0,1,…]）。
	leaf := fdLeafT([]float64{0.3, 1.4, -0.2, 0.8, -0.5, 2.1}, 6)
	runFDAll(t, "put", []*Tensor[float64]{leaf, fdLeafT([]float64{0.7, 1.9}, 2)}, func(ls []*Tensor[float64]) (*Tensor[float64], error) {
		return Put(ls[0], mfIdx(t, []int64{1, 3}, 2), ls[1], false)
	})
}

// TestRReluWithNoisePins: 探针 train 态 noise 写入 slope（x<0）、1（x≥0），
// eval 态 noise 不动 slope=(l+u)/2；backward grad=g·slope。
func TestRReluWithNoisePins(t *testing.T) {
	x := mfF(t, []float64{-2, 3, -0.5}, 3)
	noise := mfF(t, []float64{0, 0, 0}, 3)
	out, err := RReluWithNoise(x, 0.1, 0.3, false, noise)
	if err != nil {
		t.Fatal(err)
	}
	// eval 探针 slope=0.2：out=[-0.4, 3, -0.1]，noise 不动。
	if !approxF(out.Data(), []float64{-0.4, 3, -0.1}, 1e-12) {
		t.Fatalf("rrelu eval %v", out.Data())
	}
	if !slices.Equal(noise.Data(), []float64{0, 0, 0}) {
		t.Fatalf("eval noise untouched %v", noise.Data())
	}
	// train 态：noise 缓冲 slope ∈ [0.1,0.3]、正位 1。
	xt := mfF(t, []float64{-2, 3, -0.5}, 3)
	nt := mfF(t, []float64{0, 0, 0}, 3)
	outT, err := RReluWithNoise(xt, 0.1, 0.3, true, nt)
	if err != nil {
		t.Fatal(err)
	}
	for i, v := range outT.Data() {
		if i == 1 {
			if v != 3 {
				t.Fatalf("train pos %v", outT.Data())
			}
			if nt.Data()[1] != 1 {
				t.Fatalf("train noise pos must be 1: %v", nt.Data())
			}
			continue
		}
		if v >= 0 || !approxF([]float64{v}, []float64{xt.Data()[i] * nt.Data()[i]}, 1e-12) {
			t.Fatalf("train neg out=%v noise=%v", outT.Data(), nt.Data())
		}
		if s := nt.Data()[i]; s < 0.1 || s > 0.3 {
			t.Fatalf("slope %v out of [0.1,0.3]", s)
		}
	}
	// FD：backward 对保存 slope 可微（train 态 slope 随机但与 noise 一致，
	// FD 用 eval 态钉 slope=(l+u)/2 路径）。
	leaf := fdLeafT([]float64{-0.4, 0.6, -1.2}, 3)
	nn := mfF(t, []float64{0, 0, 0}, 3)
	runFDAll(t, "rreluNoise", []*Tensor[float64]{leaf}, func(ls []*Tensor[float64]) (*Tensor[float64], error) {
		return RReluWithNoise(ls[0], 0.1, 0.3, false, nn)
	})
	// noise 形状失配报错。
	if _, err := RReluWithNoise(x, 0.1, 0.3, true, mfF(t, []float64{0, 0}, 2)); err == nil {
		t.Fatal("noise shape mismatch must error")
	}
	// l>u 报错。
	if _, err := RReluWithNoise(x, 0.5, 0.3, true, mfF(t, []float64{0, 0, 0}, 3)); err == nil {
		t.Fatal("lower>upper must error")
	}
	// 双形态。
	o2, err := x.RReluWithNoise(0.1, 0.3, false, noise)
	if err != nil || !slices.Equal(o2.Data(), out.Data()) {
		t.Fatalf("rrelu dual %v", err)
	}
}

// TestNonzeroStaticPins: 探针 [[1,0,2],[0,3,0]] size=5 → 首行 (0,0),(0,2),
// (1,1) 余填 -1；fill=7 填 7；size=2 截断；1-D 输出 [size,1]；size<0 报
// "'size' must be an non-negative integer"。
func TestNonzeroStaticPins(t *testing.T) {
	x, _ := New([]int64{1, 0, 2, 0, 3, 0}, 2, 3)
	z, err := NonzeroStatic(x, 5)
	if err != nil {
		t.Fatal(err)
	}
	if !slices.Equal(z.Shape(), []int{5, 2}) {
		t.Fatalf("nz shape %v", z.Shape())
	}
	if !slices.Equal(z.Data(), []int64{0, 0, 0, 2, 1, 1, -1, -1, -1, -1}) {
		t.Fatalf("nz %v", z.Data())
	}
	zf, _ := NonzeroStaticFill(x, 3, 7)
	if !slices.Equal(zf.Data(), []int64{0, 0, 0, 2, 1, 1}) {
		t.Fatalf("nz fill rows %v", zf.Data())
	}
	zt, _ := NonzeroStatic(x, 2)
	if !slices.Equal(zt.Data(), []int64{0, 0, 0, 2}) {
		t.Fatalf("nz trunc %v", zt.Data())
	}
	z1, _ := NonzeroStatic(mfF(t, []float64{0, 1, 0, 2}, 4), 2)
	if !slices.Equal(z1.Shape(), []int{2, 1}) || !slices.Equal(z1.Data(), []int64{1, 3}) {
		t.Fatalf("nz 1d %v %v", z1.Shape(), z1.Data())
	}
	zf7, _ := NonzeroStaticFill(mfF(t, []float64{0, 0}, 2), 3, 3)
	if !slices.Equal(zf7.Data(), []int64{3, 3, 3}) {
		t.Fatalf("nz allzero fill %v", zf7.Data())
	}
	if _, err := NonzeroStatic(x, -1); err == nil {
		t.Fatal("negative size must error")
	}
}

// TestRemainderST: 探针 7%[3,-3] → [1,-2]、-7%[3,-3] → [2,-1]；FD 标量方向
// （标量位无梯度、t 侧 db=-g·floor(s/t) 经 sumToShape）。
func TestRemainderST(t *testing.T) {
	r, err := RemainderST(7.0, mfF(t, []float64{3, -3}, 2))
	if err != nil {
		t.Fatal(err)
	}
	if !slices.Equal(r.Data(), []float64{1, -2}) {
		t.Fatalf("rem ST %v", r.Data())
	}
	r2, _ := RemainderST(-7.0, mfF(t, []float64{3, -3}, 2))
	if !slices.Equal(r2.Data(), []float64{2, -1}) {
		t.Fatalf("rem ST neg %v", r2.Data())
	}
	// FD（t 叶）：s%t 的 d/dt = -floor(s/t)。
	tl := fdLeafT([]float64{3.1, -2.7}, 2)
	runFDAll(t, "remST", []*Tensor[float64]{tl}, func(ls []*Tensor[float64]) (*Tensor[float64], error) {
		return RemainderST(7.5, ls[0])
	})
}

// TestResultTypeScalars: 探针 bool×bool→bool、bool×int→int64、int×float→
// float64、float×f32→f32（dtype 名组合提升）。
func TestResultTypeScalars(t *testing.T) {
	cases := []struct{ a, b, want string }{
		{"bool", "bool", "bool"},
		{"bool", "int64", "int64"},
		{"int64", "bool", "int64"},
		{"int64", "int64", "int64"},
		{"bool", "float32", "float32"},
		{"bool", "float64", "float64"},
		{"int64", "float32", "float32"},
		{"int64", "float64", "float64"},
		{"float32", "float32", "float32"},
		{"float32", "float64", "float64"},
		{"float64", "float64", "float64"},
	}
	for _, c := range cases {
		got, err := ResultTypeSS(c.a, c.b)
		if err != nil || got != c.want {
			t.Fatalf("ResultTypeSS(%s,%s)=%v err %v want %s", c.a, c.b, got, err, c.want)
		}
	}
	// Scalar_Tensor / Tensor_Scalar：f32 张量 × float 标量 → float32（探针
	// d32 float×f32→f32）、× int → float32、bool 张量 × int → int64。
	tf := f64T(t, []float64{1}) // float64 tensor
	got, err := ResultTypeST("float32", tf)
	if err != nil || got != "float64" {
		t.Fatalf("ST f64 tensor × f32 scalar = %s err %v", got, err)
	}
	got, err = ResultTypeTS(tf, "int64")
	if err != nil || got != "float64" {
		t.Fatalf("TS = %s err %v", got, err)
	}
	ti, _ := New([]int64{1})
	if got, _ := ResultTypeST("float64", ti); got != "float64" {
		t.Fatalf("ST i64 × f64 = %s", got)
	}
	if _, err := ResultTypeSS("nonsense", "bool"); err == nil {
		t.Fatal("unknown dtype name must error")
	}
}

// TestLinspaceMixedPins: 探针 linspace(0.5, tensor(2.5), 4) →
// [0.5,1.1666,1.8333,2.5]、steps=1 → [start]；rank-1 numel-1 界报
// "only supports 0-dimensional"。
func TestLinspaceMixedPins(t *testing.T) {
	e0, _ := New([]float64{2.5})
	s0, _ := New([]float64{0.5})
	a, err := LinspaceST(0.5, e0, 4)
	if err != nil {
		t.Fatal(err)
	}
	if !approxF(a.Data(), []float64{0.5, 1.1666666666666665, 1.8333333333333335, 2.5}, 1e-12) {
		t.Fatalf("linspace ST %v", a.Data())
	}
	b, _ := LinspaceTS(s0, 2.5, 4)
	if !approxF(b.Data(), a.Data(), 0) {
		t.Fatalf("linspace TS %v", b.Data())
	}
	c, _ := LinspaceST(1.5, e0, 1)
	if !approxF(c.Data(), []float64{1.5}, 1e-12) {
		t.Fatalf("linspace steps1 %v", c.Data())
	}
	r1, _ := New([]float64{2.5}, 1)
	if _, err := LinspaceST(0.5, r1, 3); err == nil {
		t.Fatal("rank-1 end must error")
	}
	if _, err := LinspaceTS(r1, 2.5, 3); err == nil {
		t.Fatal("rank-1 start must error")
	}
	// out= 变体：写入 dst。
	dst := make([]float64, 4)
	dd, _ := tensorFrom(dst, []int{4})
	if _, err := LinspaceSTOut(dd, 0.5, e0, 4); err != nil {
		t.Fatal(err)
	}
	if !approxF(dd.Data(), a.Data(), 0) {
		t.Fatalf("linspace ST out %v", dd.Data())
	}
	dd2, _ := tensorFrom(make([]float64, 4), []int{4})
	if _, err := LinspaceTSOut(dd2, s0, 2.5, 4); err != nil {
		t.Fatal(err)
	}
	if !approxF(dd2.Data(), a.Data(), 0) {
		t.Fatalf("linspace TS out %v", dd2.Data())
	}
	// 方法形态。
	m, _ := s0.LinspaceTS(2.5, 4)
	if !approxF(m.Data(), a.Data(), 0) {
		t.Fatalf("linspace TS method %v", m.Data())
	}
}

// TestRandLikePins: 形状/值域统计断言（随机算子按惯例统计断言）。
func TestRandLikePins(t *testing.T) {
	Seed(42)
	x := mfF(t, []float64{0, 0, 0, 0, 0, 0}, 2, 3)
	r, err := x.RandLike()
	if err != nil || !slices.Equal(r.Shape(), []int{2, 3}) {
		t.Fatalf("rand_like %v err %v", r.Shape(), err)
	}
	for _, v := range r.Data() {
		if v < 0 || v >= 1 {
			t.Fatalf("rand_like out of [0,1): %v", r.Data())
		}
	}
	n, err := x.RandnLike()
	if err != nil || !slices.Equal(n.Shape(), []int{2, 3}) {
		t.Fatalf("randn_like %v err %v", n.Shape(), err)
	}
	var sum float64
	for _, v := range n.Data() {
		sum += v
	}
	mean := sum / 6
	if math.Abs(mean) > 1.5 {
		t.Fatalf("randn_like mean %v absurd", mean)
	}
	// 函数形态同形。
	rf, _ := RandLike(x)
	if !slices.Equal(rf.Shape(), []int{2, 3}) {
		t.Fatal("RandLike func shape")
	}
}

// TestConvPaddingModePins: 探针 conv1d same k3 d2 [1..8] →
// [3,4,6,8,10,12,5,6]（pad (2,2)）；k4 d1 → pad (1,2)（out=[5,8,11,14,17,6]
// 用 [1..6] x）；valid 同 Conv1d p=0；same+stride>1 报 "padding='same' is
// not supported for strided convolutions"；conv2d same k2 pads (0,1,0,1)
// 逐位钉 [44,54,64,28, ...]。
func TestConvPaddingModePins(t *testing.T) {
	// conv1d same k3 d2（探针逐位值，x=[1..8] w=[1,0,1] d=2）。
	x8 := mfF(t, []float64{1, 2, 3, 4, 5, 6, 7, 8}, 1, 1, 8)
	w3 := mfF(t, []float64{1, 0, 1}, 1, 1, 3)
	o, err := Conv1dPaddingMode(x8, w3, nil, 1, "same", 2, 1)
	if err != nil {
		t.Fatal(err)
	}
	if !slices.Equal(o.Shape(), []int{1, 1, 8}) {
		t.Fatalf("same shape %v", o.Shape())
	}
	if !slices.Equal(o.Data(), []float64{3, 4, 6, 8, 10, 12, 5, 6}) {
		t.Fatalf("same k3d2 %v", o.Data())
	}
	// conv1d same k4 d1（探针 [20,30,40,50,32,17]，x=[1..6] w=[1,2,3,4]，
	// pads (1,2)）。
	x6 := mfF(t, []float64{1, 2, 3, 4, 5, 6}, 1, 1, 6)
	w4 := mfF(t, []float64{1, 2, 3, 4}, 1, 1, 4)
	o4, err := Conv1dPaddingMode(x6, w4, nil, 1, "same", 1, 1)
	if err != nil {
		t.Fatal(err)
	}
	if !slices.Equal(o4.Data(), []float64{20, 30, 40, 50, 32, 17}) {
		t.Fatalf("same k4 %v", o4.Data())
	}
	// valid。
	wv := mfF(t, []float64{1, 0, 1}, 1, 1, 3)
	ov, err := Conv1dPaddingMode(x6, wv, nil, 1, "valid", 1, 1)
	if err != nil {
		t.Fatal(err)
	}
	if !slices.Equal(ov.Data(), []float64{4, 6, 8, 10}) {
		t.Fatalf("valid %v", ov.Data())
	}
	// same + stride 2 报 torch 文本。
	if _, err := Conv1dPaddingMode(x6, wv, nil, 2, "same", 1, 1); err == nil {
		t.Fatal("same stride2 must error")
	}
	// 非法字符串。
	if _, err := Conv1dPaddingMode(x6, wv, nil, 1, "zeros", 1, 1); err == nil {
		t.Fatal("bad padding must error")
	}
	// conv2d same k2（探针 [44,54,64,28, 84,94,104,44, 124,134,144,60,
	// 41,44,47,16]，x=[1..16] w=[[1,2],[3,4]]，pads (0,1,0,1)）。
	x2d := mfF(t, []float64{1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16}, 1, 1, 4, 4)
	w2d := mfF(t, []float64{1, 2, 3, 4}, 1, 1, 2, 2)
	o2, err := Conv2dPaddingMode(x2d, w2d, nil, []int{1, 1}, "same", []int{1, 1}, 1)
	if err != nil {
		t.Fatal(err)
	}
	want := []float64{44, 54, 64, 28, 84, 94, 104, 44, 124, 134, 144, 60, 41, 44, 47, 16}
	if !slices.Equal(o2.Data(), want) {
		t.Fatalf("conv2d same %v", o2.Data())
	}
	// conv2d same k3（探针 pads (1,1,1,1)，与 Conv2d p=1 一致）。
	w3d := mfF(t, []float64{1, 2, 3, 4, 5, 6, 7, 8, 9}, 1, 1, 3, 3)
	o3, err := Conv2dPaddingMode(x2d, w3d, nil, []int{1, 1}, "same", []int{1, 1}, 1)
	if err != nil {
		t.Fatal(err)
	}
	ref, err := Conv2d(x2d, w3d, nil, []int{1, 1}, []int{1, 1}, []int{1, 1}, 1)
	if err != nil {
		t.Fatal(err)
	}
	if !slices.Equal(o3.Data(), ref.Data()) {
		t.Fatalf("conv2d same k3 %v vs %v", o3.Data(), ref.Data())
	}
	// conv2d same 混合 stride 报错。
	if _, err := Conv2dPaddingMode(x2d, w2d, nil, []int{1, 2}, "same", []int{1, 1}, 1); err == nil {
		t.Fatal("conv2d same mixed stride must error")
	}
	// conv2d valid。
	v2, err := Conv2dPaddingMode(x2d, w2d, nil, []int{1, 1}, "valid", []int{1, 1}, 1)
	if err != nil {
		t.Fatal(err)
	}
	rv, _ := Conv2d(x2d, w2d, nil, []int{1, 1}, []int{0, 0}, []int{1, 1}, 1)
	if !slices.Equal(v2.Data(), rv.Data()) {
		t.Fatalf("conv2d valid %v vs %v", v2.Data(), rv.Data())
	}
	// 方法形态。
	m, err := x6.Conv1dPaddingMode(wv, nil, 1, "valid", 1, 1)
	if err != nil || !slices.Equal(m.Data(), ov.Data()) {
		t.Fatalf("conv1d method %v", err)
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

// TestFillScalarMapping: FillScalar（tensor_meta.go 既有）映射报告——
// aten::fill.Scalar 语义 = 全新全值张量，探针 torch.full 形状/值一致。
func TestFillScalarMapping(t *testing.T) {
	x := mfF(t, []float64{1, 2, 3, 4}, 2, 2)
	f, err := x.FillScalar(7)
	if err != nil {
		t.Fatal(err)
	}
	if !slices.Equal(f.Shape(), []int{2, 2}) || !slices.Equal(f.Data(), []float64{7, 7, 7, 7}) {
		t.Fatalf("FillScalar %v %v", f.Shape(), f.Data())
	}
}

// TestRmsNormEpsDefaultPin: 探针 [1e-7] eps=nil → 0.9890793030567286（f64
// dtype eps 默认）。
func TestRmsNormEpsDefaultPin(t *testing.T) {
	x := mfF(t, []float64{1e-7}, 1)
	y, err := RmsNorm(x, []int{1}, nil, nil)
	if err != nil {
		t.Fatal(err)
	}
	if !approxF(y.Data(), []float64{0.9890793030567286}, 1e-9) {
		t.Fatalf("rms tiny %v", y.Data())
	}
}

func TestMiscFinal2Closures(t *testing.T) {
	// DivModeOut：trunc 负数商。
	dst, _ := Zeros[float64](2)
	a, _ := tensorFrom([]float64{-7, 7}, []int{2})
	b, _ := tensorFrom([]float64{2, 2}, []int{2})
	if err := DivModeOut(dst, a, b, "trunc"); err != nil {
		t.Fatal(err)
	}
	if !approxF(dst.Data(), []float64{-3, 3}, 1e-12) {
		t.Fatalf("div.out_mode trunc %v", dst.Data())
	}
	// MatrixSqrth：PSD [[4,0],[0,9]] → 对角 2/3（Eigh 路径）。
	m, _ := tensorFrom([]float64{4, 0, 0, 9}, []int{2, 2})
	sq, err := MatrixSqrth(m)
	if err != nil {
		t.Fatal(err)
	}
	if !approxF(sq.Data(), []float64{2, 0, 0, 3}, 1e-9) {
		t.Fatalf("matrix_sqrth %v", sq.Data())
	}
	// MaskedScatterInplace：mask 两处写 source 前两值。
	t6, _ := tensorFrom([]float64{0, 0, 0, 0}, []int{4})
	mask, _ := tensorFrom([]bool{true, false, true, false}, []int{4})
	src, _ := tensorFrom([]float64{7, 8}, []int{2})
	res, err := MaskedScatterInplace(t6, mask, src)
	if err != nil {
		t.Fatal(err)
	}
	if res != t6 || !approxF(t6.Data(), []float64{7, 0, 8, 0}, 0) {
		t.Fatalf("masked_scatter_ %v", t6.Data())
	}
	// Ormqr：Q·other 与 HouseholderProduct 构造一致（正交性断言）。
	ga, _ := tensorFrom([]float64{4, 1, 2, 3, 8, 7}, []int{3, 2})
	tau, _ := tensorFrom([]float64{0.5, 0.8}, []int{2})
	other, _ := tensorFrom([]float64{1, 0, 0, 1, 0, 0}, []int{3, 2})
	q, err := HouseholderProduct(ga, tau)
	if err != nil {
		t.Fatal(err)
	}
	leftRes, err := Ormqr(ga, tau, other, true, false)
	if err != nil {
		t.Fatal(err)
	}
	ref, err := MatMul(q, other)
	if err != nil {
		t.Fatal(err)
	}
	if !approxF(leftRes.Data(), ref.Data(), 1e-12) {
		t.Fatalf("ormqr left %v want %v", leftRes.Data(), ref.Data())
	}
	// FromFile：f64 往返。
	tmp := t.TempDir() + "/vals.bin"
	vals := []float64{1.5, -2.25, 3.125}
	buf := make([]byte, 24)
	for i, v := range vals {
		bits := math.Float64bits(v)
		for k := range 8 {
			buf[i*8+k] = byte(bits >> (8 * k))
		}
	}
	if err := os.WriteFile(tmp, buf, 0o644); err != nil {
		t.Fatal(err)
	}
	ft, err := FromFile[float64](tmp)
	if err != nil {
		t.Fatal(err)
	}
	if !approxF(ft.Data(), vals, 0) {
		t.Fatalf("from_file %v", ft.Data())
	}
}
