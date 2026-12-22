package gotorch

import (
	"errors"
	"slices"
	"testing"
)

// inplace_ops_test.go：单张量 in-place 数学族。
// 钉值来源：torch 2.12.1（wrapper /home/pana/.local/share/gotorch-pylibs/
// gotorch-py3），探针脚本输出见 PR 报告；随机族按区间/统计断言（rootRand 采样
// 非确定）。每个函数一组：原地生效 + 返回 self + grad 叶子报错；错误路径单独
// 用例；末尾链式调用示例。
func ipWant(t *testing.T, got, want []float64, tol float64, ctx string) {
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

// TestInplaceArithPinned：算术族 torch 钉值 + 返回 self + 视图写回。
// 钉值（torch 2.12.1）：[1,2]+[10,20]=[11,22]；[1,2]+3=[4,5]；
// [1,2]-[10,20]=[-9,-18]；[1,2]-3=[-2,-1]；[1,2]*3=[3,6]；[10,20]/4=[2.5,5]；
// [2,3]**2=[4,9]。
func TestInplaceArithPinned(t *testing.T) {
	type ipCase struct {
		name string
		// run 就地写 t 并返回 self。
		run  func(t *Tensor[float64]) (*Tensor[float64], error)
		in   []float64
		want []float64
	}
	cases := []ipCase{
		{"add_T", func(x *Tensor[float64]) (*Tensor[float64], error) {
			return x.AddInplace(outF64(t, []float64{10, 20}, 2))
		}, []float64{1, 2}, []float64{11, 22}},
		{"add_S", func(x *Tensor[float64]) (*Tensor[float64], error) { return x.AddSInplace(3) },
			[]float64{1, 2}, []float64{4, 5}},
		{"sub_T", func(x *Tensor[float64]) (*Tensor[float64], error) {
			return x.SubInplace(outF64(t, []float64{10, 20}, 2))
		}, []float64{1, 2}, []float64{-9, -18}},
		{"sub_S", func(x *Tensor[float64]) (*Tensor[float64], error) { return x.SubSInplace(3) },
			[]float64{1, 2}, []float64{-2, -1}},
		{"mul_T", func(x *Tensor[float64]) (*Tensor[float64], error) {
			return x.MulInplace(outF64(t, []float64{10, 20}, 2))
		}, []float64{1, 2}, []float64{10, 40}},
		{"mul_S", func(x *Tensor[float64]) (*Tensor[float64], error) { return x.MulSInplace(3) },
			[]float64{1, 2}, []float64{3, 6}},
		{"div_T", func(x *Tensor[float64]) (*Tensor[float64], error) {
			return x.DivInplace(outF64(t, []float64{4, 8}, 2))
		}, []float64{10, 20}, []float64{2.5, 2.5}},
		{"div_S", func(x *Tensor[float64]) (*Tensor[float64], error) { return x.DivSInplace(4) },
			[]float64{10, 20}, []float64{2.5, 5}},
		{"pow_S", func(x *Tensor[float64]) (*Tensor[float64], error) { return x.PowSInplace(2) },
			[]float64{2, 3}, []float64{4, 9}},
		{"fill", func(x *Tensor[float64]) (*Tensor[float64], error) { return x.FillInplace(7) },
			[]float64{1, 2}, []float64{7, 7}},
		{"zero", func(x *Tensor[float64]) (*Tensor[float64], error) { return x.ZeroInplace() },
			[]float64{1, 2}, []float64{0, 0}},
		{"copysign", func(x *Tensor[float64]) (*Tensor[float64], error) {
			return x.CopysignInplace(outF64(t, []float64{-3, 4}, 2))
		}, []float64{1, -2}, []float64{-1, 2}},
		{"relu", func(x *Tensor[float64]) (*Tensor[float64], error) { return x.ReluInplace() },
			[]float64{-1, 0, 2}, []float64{0, 0, 2}},
	}
	for _, c := range cases {
		t.Run(c.name, func(t *testing.T) {
			x := outF64(t, c.in, len(c.in))
			r, err := c.run(x)
			if err != nil {
				t.Fatalf("%s: %v", c.name, err)
			}
			if r != x { // torch：`_` 变体返回 self
				t.Fatalf("%s: must return self", c.name)
			}
			ipWant(t, x.Data(), c.want, 1e-12, c.name)
		})
	}
}

// TestInplaceNonContigView：非连续视图写回走逻辑序（torch in-place 保视图语义）。
func TestInplaceNonContigView(t *testing.T) {
	a := outF64(t, []float64{1, 2, 3, 4}, 2, 2)
	v, err := a.Transpose(0, 1)
	if err != nil {
		t.Fatalf("transpose: %v", err)
	}
	if _, err := v.AddSInplace(10); err != nil {
		t.Fatalf("add_: %v", err)
	}
	// 转置视图逻辑序 [1,3,2,4] 加 10 → 存储 [11,12,13,14]。
	ipWant(t, a.Data(), []float64{11, 12, 13, 14}, 1e-12, "noncontig")
}

// TestInplaceClampPinned：clamp 族（torch：[0,5,10]→clamp(2,8)=[2,5,8]；
// clamp_min(3)=[3,5,10]；clamp_max(6)=[0,5,6]；clip_ 与 clamp_ 同实现）。
func TestInplaceClampPinned(t *testing.T) {
	x := outF64(t, []float64{0, 5, 10}, 3)
	if r, err := x.ClampInplace(2, 8); err != nil || r != x {
		t.Fatalf("clamp_: %v", err)
	}
	ipWant(t, x.Data(), []float64{2, 5, 8}, 1e-12, "clamp_")
	y := outF64(t, []float64{0, 5, 10}, 3)
	if _, err := y.ClipInplace(2, 8); err != nil {
		t.Fatalf("clip_: %v", err)
	}
	ipWant(t, y.Data(), []float64{2, 5, 8}, 1e-12, "clip_")
	mn := outF64(t, []float64{0, 5, 10}, 3)
	if _, err := mn.ClampMinInplace(3); err != nil {
		t.Fatalf("clamp_min_: %v", err)
	}
	ipWant(t, mn.Data(), []float64{3, 5, 10}, 1e-12, "clamp_min_")
	mx := outF64(t, []float64{0, 5, 10}, 3)
	if _, err := mx.ClampMaxInplace(6); err != nil {
		t.Fatalf("clamp_max_: %v", err)
	}
	ipWant(t, mx.Data(), []float64{0, 5, 6}, 1e-12, "clamp_max_")
	// int64 clamp_（torch：[1,5,9].clamp_(2,8)=[2,5,8]）。
	iv, _ := New([]int64{1, 5, 9}, 3)
	if _, err := iv.ClampInplace(2, 8); err != nil {
		t.Fatalf("clamp_ int: %v", err)
	}
	if !slices.Equal(iv.Data(), []int64{2, 5, 8}) {
		t.Fatalf("clamp_ int: %v", iv.Data())
	}
}

// TestInplaceBitwisePinned：位运算族 int64 与 bool。
// 钉值（torch）：[5,6]&[3,3]=[1,2]；|3=[7,7]；^[3,3]=[6,5]；
// [1,2]<<[2,3]=[4,16]；[16,-8]>>[2,1]=[4,-4]。
func TestInplaceBitwisePinned(t *testing.T) {
	a, _ := New([]int64{5, 6}, 2)
	b, _ := New([]int64{3, 3}, 2)
	if r, err := a.BitwiseAndInplace(b); err != nil || r != a {
		t.Fatalf("and_: %v", err)
	}
	if !slices.Equal(a.Data(), []int64{1, 2}) {
		t.Fatalf("and_: %v", a.Data())
	}
	c, _ := New([]int64{5, 6}, 2)
	if _, err := c.BitwiseOrSInplace(3); err != nil {
		t.Fatalf("or_S: %v", err)
	}
	if !slices.Equal(c.Data(), []int64{7, 7}) {
		t.Fatalf("or_S: %v", c.Data())
	}
	d, _ := New([]int64{5, 6}, 2)
	if _, err := d.BitwiseXorInplace(b); err != nil {
		t.Fatalf("xor_: %v", err)
	}
	if !slices.Equal(d.Data(), []int64{6, 5}) {
		t.Fatalf("xor_: %v", d.Data())
	}
	l, _ := New([]int64{1, 2}, 2)
	lb, _ := New([]int64{2, 3}, 2)
	if r, err := l.BitwiseLeftShiftInplace(lb); err != nil || r != l {
		t.Fatalf("lsh_: %v", err)
	}
	if !slices.Equal(l.Data(), []int64{4, 16}) {
		t.Fatalf("lsh_: %v", l.Data())
	}
	r, _ := New([]int64{16, -8}, 2)
	rb, _ := New([]int64{2, 1}, 2)
	if _, err := r.BitwiseRightShiftInplace(rb); err != nil {
		t.Fatalf("rsh_: %v", err)
	}
	if !slices.Equal(r.Data(), []int64{4, -4}) {
		t.Fatalf("rsh_: %v", r.Data())
	}
	// bool 位运算（torch 支持）。
	ba, _ := New([]bool{true, false}, 2)
	bb, _ := New([]bool{true, true}, 2)
	if _, err := ba.BitwiseAndInplace(bb); err != nil {
		t.Fatalf("and_ bool: %v", err)
	}
	if !slices.Equal(ba.Data(), []bool{true, false}) {
		t.Fatalf("and_ bool: %v", ba.Data())
	}
}

// TestInplaceGradSafety：grad 叶子与非叶子 in-place 报 ErrInplaceGrad
// （保守正确取舍：torch 对非叶子用 version counter 允许，本仓库无 version
// counter，统一拒绝）。
func TestInplaceGradSafety(t *testing.T) {
	leaf, _ := Ones[float64](2)
	if err := leaf.SetRequiresGrad(true); err != nil {
		t.Fatalf("SetRequiresGrad: %v", err)
	}
	if _, err := leaf.AddSInplace(1); !errors.Is(err, ErrInplaceGrad) {
		t.Fatalf("leaf add_: want ErrInplaceGrad, got %v", err)
	}
	// 非叶子：out-of-place 构图后的结果带 grad_fn。
	x, _ := Ones[float64](2)
	if err := x.SetRequiresGrad(true); err != nil {
		t.Fatalf("SetRequiresGrad: %v", err)
	}
	nonLeaf, err := x.MulS(2)
	if err != nil {
		t.Fatalf("MulS: %v", err)
	}
	if nonLeaf.Impl.GradFn == nil {
		t.Fatal("nonLeaf must have grad_fn")
	}
	if _, err := nonLeaf.AddSInplace(1); !errors.Is(err, ErrInplaceGrad) {
		t.Fatalf("nonleaf add_: want ErrInplaceGrad, got %v", err)
	}
	// 无 grad 跟踪 → 直接写。
	free, _ := Ones[float64](2)
	if _, err := free.AddSInplace(1); err != nil {
		t.Fatalf("untracked add_: %v", err)
	}
	ipWant(t, free.Data(), []float64{2, 2}, 1e-12, "untracked")
	// scatter_/zero_ 等其余入口同样被 guard。
	if _, err := leaf.ZeroInplace(); !errors.Is(err, ErrInplaceGrad) {
		t.Fatalf("leaf zero_: want ErrInplaceGrad, got %v", err)
	}
	ind, _ := New([]int64{0}, 1)
	src, _ := New([]float64{1}, 1)
	if _, err := leaf.ScatterInplace(0, ind, src); !errors.Is(err, ErrInplaceGrad) {
		t.Fatalf("leaf scatter_: want ErrInplaceGrad, got %v", err)
	}
}

// TestInplaceErrors：错误路径（shape 不保形广播、bitwise float、越界 index）。
func TestInplaceErrors(t *testing.T) {
	x, _ := Ones[float64](2)
	if _, err := x.MulInplace(outF64(t, []float64{1, 2, 3}, 3)); err == nil {
		t.Fatal("mul_ shape change: want error")
	} else if !errors.Is(err, ErrShapeMismatch) {
		t.Fatalf("mul_ shape change: %v", err)
	}
	// 广播收窄（[1,2]+[1,1] 保形 ok；torch 钉 shape-preserving bcast）。
	sq, _ := New([]float64{1, 2}, 1, 2)
	one, _ := New([]float64{1}, 1, 1)
	if _, err := sq.AddInplace(one); err != nil {
		t.Fatalf("add_ shape-preserving bcast: %v", err)
	}
	ipWant(t, sq.Data(), []float64{2, 3}, 1e-12, "bcast")
	// 形状会变的广播拒绝（torch "output with shape [1, 2] doesn't match ..."）。
	col, _ := New([]float64{1, 2}, 1, 2)
	colT, _ := col.Transpose(0, 1) // [2,1]
	wide, _ := New([]float64{1, 2}, 1, 2)
	if _, err := colT.AddInplace(wide); err == nil {
		t.Fatal("add_ expanding bcast: want error")
	}
	f, _ := Ones[float64](2)
	fs, _ := Ones[float64](2)
	if _, err := f.BitwiseAndInplace(fs); err == nil {
		t.Fatal("bitwise_ float: want error")
	}
	oob, _ := New([]int64{5}, 1)
	ind, _ := New([]int64{0}, 1)
	src, _ := New([]float64{1}, 1)
	if _, err := x.ScatterInplace(0, oob, src); err == nil {
		t.Fatal("scatter_ oob: want error")
	}
	if _, err := x.ScatterInplace(0, ind, outF64(t, []float64{1, 2}, 2)); err == nil {
		t.Fatal("scatter_ bad src: want error")
	}
}

// TestInplaceChain：链式调用示例（torch 惯用法 x.add_(b).mul_(s)）。
func TestInplaceChain(t *testing.T) {
	x, _ := Ones[float64](3)
	b, _ := New([]float64{1, 2, 3}, 3)
	got, err := x.AddInplace(b)
	if err != nil {
		t.Fatalf("chain add_: %v", err)
	}
	// 方法返回 self，可继续链式。
	got, err = got.MulSInplace(2)
	if err != nil {
		t.Fatalf("chain mul_: %v", err)
	}
	if _, err := got.ReluInplace(); err != nil {
		t.Fatalf("chain relu_: %v", err)
	}
	if _, err := got.ClampMaxInplace(4); err != nil {
		t.Fatalf("chain clamp_max_: %v", err)
	}
	ipWant(t, x.Data(), []float64{4, 4, 4}, 1e-12, "chain")
}

// TestInplaceAddCMulDivPinned：addcmul_/addcdiv_ 钉值（torch 2.12.1：
// [1,2].addcmul_([10,20],[3,4],value=0.5)=[16,42]；
// [1,2].addcdiv_([10,20],[4,8],value=0.5)=[2.25,3.25]；广播保形）。
func TestInplaceAddCMulDivPinned(t *testing.T) {
	x := outF64(t, []float64{1, 2}, 2)
	t1 := outF64(t, []float64{10, 20}, 2)
	t2 := outF64(t, []float64{3, 4}, 2)
	r, err := x.AddCMulInplace(t1, t2, 0.5)
	if err != nil || r != x {
		t.Fatalf("addcmul_: %v", err)
	}
	ipWant(t, x.Data(), []float64{16, 42}, 1e-12, "addcmul_")
	y := outF64(t, []float64{1, 2}, 2)
	d1 := outF64(t, []float64{10, 20}, 2)
	d2 := outF64(t, []float64{4, 8}, 2)
	if _, err := y.AddCDivInplace(d1, d2, 0.5); err != nil {
		t.Fatalf("addcdiv_: %v", err)
	}
	ipWant(t, y.Data(), []float64{2.25, 3.25}, 1e-12, "addcdiv_")
	// 广播保形：[1,2] 行向量 += value*t1*t2 with t1,t2 列广播。
	m := outF64(t, []float64{1, 2, 3, 4}, 2, 2)
	col1, _ := New([]float64{10, 20}, 2, 1)
	col2, _ := New([]float64{1, 2}, 2, 1)
	if _, err := m.AddCMulInplace(col1, col2, 0.5); err != nil {
		t.Fatalf("addcmul_ bcast: %v", err)
	}
	// 列广播：t1*t2 = [[10],[40]] 广播到两列 → [6,7,23,24]（torch 钉）。
	ipWant(t, m.Data(), []float64{6, 7, 23, 24}, 1e-12, "addcmul_ bcast")
}

// TestInplaceBitwiseNotPinned：bitwise_not_ 钉值（torch：[5,-6]→[-6,5]；
// bool [T,F]→[F,T]；float 报错）。
func TestInplaceBitwiseNotPinned(t *testing.T) {
	a, _ := New([]int64{5, -6}, 2)
	if r, err := a.BitwiseNotInplace(); err != nil || r != a {
		t.Fatalf("bitwise_not_: %v", err)
	}
	if !slices.Equal(a.Data(), []int64{-6, 5}) {
		t.Fatalf("bitwise_not_ int: %v", a.Data())
	}
	ba, _ := New([]bool{true, false}, 2)
	if _, err := ba.BitwiseNotInplace(); err != nil {
		t.Fatalf("bitwise_not_ bool: %v", err)
	}
	if !slices.Equal(ba.Data(), []bool{false, true}) {
		t.Fatalf("bitwise_not_ bool: %v", ba.Data())
	}
	f, _ := Ones[float64](2)
	if _, err := f.BitwiseNotInplace(); err == nil {
		t.Fatal("bitwise_not_ float: want error")
	}
}

// TestClampTensorBounds：ClampT/ClipT/ClampTInplace Tensor 边界（torch 2.12.1
// 探针钉：[0,5,10] clamp(min=[2,3,6])=[2,5,10]；clamp(min=None,max=7)=
// [0,5,7]；clamp(min=2,max=[7,6,8])=[2,5,8]；双 nil 报错）。
func TestClampTensorBounds(t *testing.T) {
	x := outF64(t, []float64{0, 5, 10}, 3)
	mn := outF64(t, []float64{2, 3, 6}, 3)
	r, err := ClampT(x, mn, nil)
	if err != nil || r == x {
		t.Fatalf("clampT min: %v", err)
	}
	ipWant(t, r.Data(), []float64{2, 5, 10}, 1e-12, "clampT min")
	// 标量广播（0-dim）max。
	mx, _ := New([]float64{7}, 1)
	r2, err := x.ClampT(nil, mx)
	if err != nil {
		t.Fatalf("clampT max: %v", err)
	}
	ipWant(t, r2.Data(), []float64{0, 5, 7}, 1e-12, "clampT max")
	// 双界混合广播。
	mnS, _ := New([]float64{2}, 1)
	mxV := outF64(t, []float64{7, 6, 8}, 3)
	r3, err := ClipT(x, mnS, mxV)
	if err != nil {
		t.Fatalf("clipT both: %v", err)
	}
	ipWant(t, r3.Data(), []float64{2, 5, 8}, 1e-12, "clipT both")
	// 双 nil 报错（torch "At least one of 'min' or 'max' must not be None"）。
	if _, err := x.ClampT(nil, nil); err == nil {
		t.Fatal("clampT both nil: want error")
	}
	// in-place。
	y := outF64(t, []float64{0, 5, 10}, 3)
	ry, err := y.ClampTInplace(mnS, mxV)
	if err != nil || ry != y {
		t.Fatalf("clampT_: %v", err)
	}
	ipWant(t, y.Data(), []float64{2, 5, 8}, 1e-12, "clampT_")
	// 广播 shape 不保形 → in-place 报错。
	big, _ := New([]float64{1, 2, 3, 4}, 2, 2)
	if _, err := y.ClampTInplace(big, nil); err == nil {
		t.Fatal("clampT_ expanding: want error")
	}
}

// TestClampTGrad：Tensor 边界三向梯度，平局与 torch mask 语义一致
// （探针钉：x=[3,3,8,8,1,9,3,8], min=[3,3,3,3,3,3,4,4], max=[8,8,8,8,8,8,8,7]：
// xg=[1,1,1,1,0,0,0,0], mng=[0,0,0,0,1,0,1,0], mxg=[0,0,0,0,0,1,0,1]）。
func TestClampTGrad(t *testing.T) {
	x := fdLeafT([]float64{3, 3, 8, 8, 1, 9, 3, 8}, 8)
	mn := fdLeafT([]float64{3, 3, 3, 3, 3, 3, 4, 4}, 8)
	mx := fdLeafT([]float64{8, 8, 8, 8, 8, 8, 8, 7}, 8)
	y, err := ClampT(x, mn, mx)
	if err != nil {
		t.Fatalf("clampT: %v", err)
	}
	ipWant(t, y.Data(), []float64{3, 3, 8, 8, 3, 8, 4, 7}, 1e-12, "clampT fwd")
	seed, _ := Ones[float64](8)
	if err := y.Backward(seed); err != nil {
		t.Fatalf("backward: %v", err)
	}
	ipWant(t, x.Grad().Data(), []float64{1, 1, 1, 1, 0, 0, 0, 0}, 1e-12, "xg")
	ipWant(t, mn.Grad().Data(), []float64{0, 0, 0, 0, 1, 0, 1, 0}, 1e-12, "mng")
	ipWant(t, mx.Grad().Data(), []float64{0, 0, 0, 0, 0, 1, 0, 1}, 1e-12, "mxg")
	// FD 对照（可微区：x 严格在界内/界外各取一点）。
	runFDAll(t, "clampT", []*Tensor[float64]{fdLeafT([]float64{0, 5, 10}, 3), fdLeafT([]float64{1, 2, 3}, 3)},
		func(ls []*Tensor[float64]) (*Tensor[float64], error) { return ClampT(ls[0], ls[1], nil) })
}

// TestClampTFDBroadcast：广播边界的 FD（max 为 0-dim 标量张量）。
func TestClampTFDBroadcast(t *testing.T) {
	runFDAll(t, "clampT_scalarMax",
		[]*Tensor[float64]{fdLeafT([]float64{0, 5, 10}, 3), fdLeafT([]float64{4}, 1)},
		func(ls []*Tensor[float64]) (*Tensor[float64], error) { return ls[0].ClampT(nil, ls[1]) })
}

// TestLerpVariants：lerp 变体钉值（torch 2.12.1 f64 探针：lerp(s,e,0.25)
// 标量 = [0.25,12.5]；lerp_ 张量权重 0.75 = [0.75,17.5]；语义
// start+(end−start)·w；梯度探针 dstart=0.75, dend=0.25）。
func TestLerpVariants(t *testing.T) {
	s := outF64(t, []float64{0, 10}, 2)
	e := outF64(t, []float64{1, 20}, 2)
	r, err := LerpS(s, e, 0.25)
	if err != nil {
		t.Fatalf("lerpS: %v", err)
	}
	ipWant(t, r.Data(), []float64{0.25, 12.5}, 1e-12, "lerp.Scalar")
	// 方法形态。
	r2, err := s.LerpS(e, 0.25)
	if err != nil {
		t.Fatalf("LerpS method: %v", err)
	}
	ipWant(t, r2.Data(), []float64{0.25, 12.5}, 1e-12, "LerpS method")
	// in-place 标量。
	s1 := outF64(t, []float64{0, 10}, 2)
	if rr, err := s1.LerpSInplace(e, 0.25); err != nil || rr != s1 {
		t.Fatalf("lerp_ S: %v", err)
	}
	ipWant(t, s1.Data(), []float64{0.25, 12.5}, 1e-12, "lerp_.Scalar")
	// in-place 张量权重。
	s2 := outF64(t, []float64{0, 10}, 2)
	w := scalarTensor(0.75)
	if _, err := s2.LerpInplace(e, w); err != nil {
		t.Fatalf("lerp_ T: %v", err)
	}
	ipWant(t, s2.Data(), []float64{0.75, 17.5}, 1e-12, "lerp_.Tensor")
	// 广播保形失败：end 2 元素广播不成 [2] start? end 更大不保形。
	big := outF64(t, []float64{1, 2, 3, 4}, 2, 2)
	if _, err := s2.LerpInplace(big, w); err == nil {
		t.Fatal("lerp_ expanding: want error")
	}
	// LerpS 梯度（torch 探针 dstart=1−w, dend=w）。
	sl := fdLeafT([]float64{0, 10}, 2)
	el := fdLeafT([]float64{1, 20}, 2)
	out, err := LerpS(sl, el, 0.25)
	if err != nil {
		t.Fatalf("lerpS fwd: %v", err)
	}
	seed, _ := Ones[float64](2)
	if err := out.Backward(seed); err != nil {
		t.Fatalf("lerpS bwd: %v", err)
	}
	ipWant(t, sl.Grad().Data(), []float64{0.75, 0.75}, 1e-12, "lerpS dstart")
	ipWant(t, el.Grad().Data(), []float64{0.25, 0.25}, 1e-12, "lerpS dend")
	runFDAll(t, "lerpS", []*Tensor[float64]{fdLeafT([]float64{0, 10}, 2), fdLeafT([]float64{1, 20}, 2)},
		func(ls []*Tensor[float64]) (*Tensor[float64], error) { return LerpS(ls[0], ls[1], 0.3) })
}

func TestInplaceCompareScalarFamily(t *testing.T) {
	// torch 探针：gt_/ge_/eq_/ne_/lt_/le_ 的 .Scalar 变体写回 self dtype 0/1；
	// bool self 合法（gt_ bool [F,F]、ne_ bool [F,T]、lt_ bool [F,T]）。
	cases := []struct {
		name string
		run  func(x *Tensor[float64]) (*Tensor[float64], error)
		in   []float64
		want []float64
	}{
		{"gt_S", func(x *Tensor[float64]) (*Tensor[float64], error) { return x.GtSInplace(3) },
			[]float64{1, 3}, []float64{0, 0}},
		{"ge_S", func(x *Tensor[float64]) (*Tensor[float64], error) { return x.GeSInplace(3) },
			[]float64{1, 3}, []float64{0, 1}},
		{"eq_S", func(x *Tensor[float64]) (*Tensor[float64], error) { return x.EqSInplace(3) },
			[]float64{1, 3}, []float64{0, 1}},
		{"ne_S", func(x *Tensor[float64]) (*Tensor[float64], error) { return x.NeSInplace(3) },
			[]float64{1, 3}, []float64{1, 0}},
		{"lt_S", func(x *Tensor[float64]) (*Tensor[float64], error) { return x.LtSInplace(3) },
			[]float64{1, 3}, []float64{1, 0}},
		{"le_S", func(x *Tensor[float64]) (*Tensor[float64], error) { return x.LeSInplace(3) },
			[]float64{1, 3}, []float64{1, 1}},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			x := outF64(t, append([]float64(nil), tc.in...), len(tc.in))
			r, err := tc.run(x)
			if err != nil || r != x {
				t.Fatalf("%s: err %v self %v", tc.name, err, r == x)
			}
			ipWant(t, x.Data(), tc.want, 0, tc.name)
		})
	}
	// Tensor 形态补全：ne_/lt_（torch: ne_ [0,1]、lt_ [1,0]）。
	ne := outF64(t, []float64{1, 3}, 2)
	other := outF64(t, []float64{1, 2}, 2)
	if _, err := ne.NeInplace(other); err != nil || !slices.Equal(ne.Data(), []float64{0, 1}) {
		t.Fatalf("ne_ pin [0,1]: %v %v", ne.Data(), err)
	}
	lt := outF64(t, []float64{1, 3}, 2)
	if _, err := lt.LtInplace(outF64(t, []float64{2, 2}, 2)); err != nil || !slices.Equal(lt.Data(), []float64{1, 0}) {
		t.Fatalf("lt_ pin [1,0]: %v %v", lt.Data(), err)
	}
	// bool self（torch 探针：ne_ bool [false,true]）。
	b1, _ := New([]bool{true, false}, 2)
	bt, _ := New([]bool{true, true}, 2)
	if _, err := b1.NeInplace(bt); err != nil || !slices.Equal(b1.Data(), []bool{false, true}) {
		t.Fatalf("ne_ bool pin [false,true]: %v %v", b1.Data(), err)
	}
	// int64 self（torch: greater_ int S [0,1]）。
	ii, _ := New([]int64{1, 5}, 2)
	if _, err := ii.GtSInplace(3); err != nil || !slices.Equal(ii.Data(), []int64{0, 1}) {
		t.Fatalf("gt_ int pin [0,1]: %v %v", ii.Data(), err)
	}
	// self-shrink 报错（torch 文案 `output with shape [1] doesn't match the
	// broadcast shape [2]`）。
	sh := outF64(t, []float64{1}, 1)
	big := outF64(t, []float64{2, 3}, 2)
	if _, err := sh.LtInplace(big); err == nil {
		t.Fatal("lt_ self-shrink must error")
	}
	// 图守卫。
	g := fdLeafT([]float64{1, 2}, 2)
	o2, _ := Zeros[float64](2)
	if _, err := g.GtInplace(o2); err == nil {
		t.Fatal("gt_ on grad-tracked tensor must error")
	}
}

// TestInplaceUnderNoGrad: in-place edits of a requires-grad leaf are torch-
// legal under no_grad (EMA copy_, optimizer state loads) and must stay
// rejected under grad mode — the guard previously ignored the grad switch.
func TestInplaceUnderNoGrad(t *testing.T) {
	src, _ := Full(3.0, 4)
	dst, _ := Full(1.0, 4)
	if err := dst.SetRequiresGrad(true); err != nil {
		t.Fatal(err)
	}
	var cerr error
	NoGrad(func() any { _, cerr = dst.CopyInplace(src); return nil })
	if cerr != nil {
		t.Fatalf("NoGrad in-place rejected: %v", cerr)
	}
	if gd := dst.Data(); gd[0] != 3.0 {
		t.Fatalf("NoGrad copy_ wrote %v, want 3", gd[0])
	}
	if _, err := dst.CopyInplace(src); err == nil {
		t.Fatal("grad-mode in-place on a requires-grad leaf should error")
	}
	// values unchanged by the rejected op; grad stays requestable
	if gd := dst.Data(); gd[0] != 3.0 {
		t.Fatalf("rejected copy_ mutated %v", gd[0])
	}
	if err := dst.SetRequiresGrad(true); err != nil {
		t.Fatal(err)
	}
}
