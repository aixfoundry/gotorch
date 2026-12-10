package gotorch

import (
	"errors"
	"math"
	"slices"
	"strings"
	"testing"
)

// inplace_ops_test.go：单张量 in-place 数学族。
// 钉值来源：torch 2.12.1（wrapper /home/pana/.local/share/gotorch-pylibs/
// gotorch-py3），探针脚本输出见 PR 报告；随机族按区间/统计断言（rootRand 采样
// 非确定）。每个函数一组：原地生效 + 返回 self + grad 叶子报错；错误路径单独
// 用例；末尾链式调用示例。

// f64 new 帮助函数（表驱动用）。
func ipNew(t *testing.T, vals []float64, sizes ...int) *Tensor[float64] {
	t.Helper()
	tt, err := New(vals, sizes...)
	if err != nil {
		t.Fatalf("fixture %v: %v", vals, err)
	}
	return tt
}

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
			return x.AddInplace(ipNew(t, []float64{10, 20}, 2))
		}, []float64{1, 2}, []float64{11, 22}},
		{"add_S", func(x *Tensor[float64]) (*Tensor[float64], error) { return x.AddSInplace(3) },
			[]float64{1, 2}, []float64{4, 5}},
		{"sub_T", func(x *Tensor[float64]) (*Tensor[float64], error) {
			return x.SubInplace(ipNew(t, []float64{10, 20}, 2))
		}, []float64{1, 2}, []float64{-9, -18}},
		{"sub_S", func(x *Tensor[float64]) (*Tensor[float64], error) { return x.SubSInplace(3) },
			[]float64{1, 2}, []float64{-2, -1}},
		{"mul_T", func(x *Tensor[float64]) (*Tensor[float64], error) {
			return x.MulInplace(ipNew(t, []float64{10, 20}, 2))
		}, []float64{1, 2}, []float64{10, 40}},
		{"mul_S", func(x *Tensor[float64]) (*Tensor[float64], error) { return x.MulSInplace(3) },
			[]float64{1, 2}, []float64{3, 6}},
		{"div_T", func(x *Tensor[float64]) (*Tensor[float64], error) {
			return x.DivInplace(ipNew(t, []float64{4, 8}, 2))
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
			return x.CopysignInplace(ipNew(t, []float64{-3, 4}, 2))
		}, []float64{1, -2}, []float64{-1, 2}},
		{"relu", func(x *Tensor[float64]) (*Tensor[float64], error) { return x.ReluInplace() },
			[]float64{-1, 0, 2}, []float64{0, 0, 2}},
	}
	for _, c := range cases {
		t.Run(c.name, func(t *testing.T) {
			x := ipNew(t, c.in, len(c.in))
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
	a := ipNew(t, []float64{1, 2, 3, 4}, 2, 2)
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
	x := ipNew(t, []float64{0, 5, 10}, 3)
	if r, err := x.ClampInplace(2, 8); err != nil || r != x {
		t.Fatalf("clamp_: %v", err)
	}
	ipWant(t, x.Data(), []float64{2, 5, 8}, 1e-12, "clamp_")
	y := ipNew(t, []float64{0, 5, 10}, 3)
	if _, err := y.ClipInplace(2, 8); err != nil {
		t.Fatalf("clip_: %v", err)
	}
	ipWant(t, y.Data(), []float64{2, 5, 8}, 1e-12, "clip_")
	mn := ipNew(t, []float64{0, 5, 10}, 3)
	if _, err := mn.ClampMinInplace(3); err != nil {
		t.Fatalf("clamp_min_: %v", err)
	}
	ipWant(t, mn.Data(), []float64{3, 5, 10}, 1e-12, "clamp_min_")
	mx := ipNew(t, []float64{0, 5, 10}, 3)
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

// TestInplaceSeluPinned：selu_ 钉值（torch 2.12.1 F.selu(inplace=True)）：
// [-1,0,2] → [-1.1113307476043701, 0, 2.1014020442962646]。
func TestInplaceSeluPinned(t *testing.T) {
	x := ipNew(t, []float64{-1, 0, 2}, 3)
	if r, err := x.SeluInplace(); err != nil || r != x {
		t.Fatalf("selu_: %v", err)
	}
	ipWant(t, x.Data(), []float64{-1.1113307378125625, 0, 2.101401974710961}, 1e-12, "selu_")
}

// TestInplaceScatterPinned：scatter_/index_add_ 钉值。
// torch：[1,2,3].scatter_(0,[2,0],[9,8])=[8,2,9]（重复 index 最后写赢：
// zeros(4).scatter_(0,[1,1],[5,7])=[0,7,0,0]）；index_add_ 重复 index 累加。
func TestInplaceScatterPinned(t *testing.T) {
	x := ipNew(t, []float64{1, 2, 3}, 3)
	ind, _ := New([]int64{2, 0}, 2)
	src, _ := New([]float64{9, 8}, 2)
	if r, err := x.ScatterInplace(0, ind, src); err != nil || r != x {
		t.Fatalf("scatter_: %v", err)
	}
	ipWant(t, x.Data(), []float64{8, 2, 9}, 1e-12, "scatter_")
	y := ipNew(t, []float64{1, 2, 3}, 3)
	if _, err := y.IndexAddInplace(0, ind, src); err != nil {
		t.Fatalf("index_add_: %v", err)
	}
	ipWant(t, y.Data(), []float64{9, 2, 12}, 1e-12, "index_add_")
	// 注：本仓库 scatter 族（scatterDims）只支持 1-D index；torch 的 2-D index
	// scatter_ 超出该家族能力，与 out-of-place Scatter 一致继承此限制。
	// 重复 index 最后写赢。
	dup := make([]float64, 4)
	for i := range dup {
		dup[i] = 0
	}
	w, _ := New(dup, 4)
	indDup, _ := New([]int64{1, 1}, 2)
	srcDup, _ := New([]float64{5, 7}, 2)
	if _, err := w.ScatterInplace(0, indDup, srcDup); err != nil {
		t.Fatalf("scatter_ dup: %v", err)
	}
	ipWant(t, w.Data(), []float64{0, 7, 0, 0}, 1e-12, "scatter_ dup")
	// index 越界（torch "index out of range in self"）。
	oob, _ := New([]int64{5}, 1)
	if _, err := y.IndexAddInplace(0, oob, src); err == nil {
		t.Fatal("index_add_ oob: want error")
	}
}

// TestInplaceRandomRange：随机族非确定采样按区间断言（rootRand）。
func TestInplaceRandomRange(t *testing.T) {
	Seed(7)
	b, _ := Ones[float64](64)
	if r, err := b.BernoulliInplace(0.5); err != nil || r != b {
		t.Fatalf("bern_: %v", err)
	}
	ones, zeros := 0, 0
	for _, v := range b.Data() {
		if v == 1 {
			ones++
		} else if v == 0 {
			zeros++
		}
	}
	if ones+zeros != 64 {
		t.Fatalf("bern_: only 0/1 allowed, got %d ones %d zeros", ones, zeros)
	}
	Seed(7)
	p, _ := Ones[float64](8)
	if _, err := p.BernoulliInplace(1); err != nil {
		t.Fatalf("bern_ p=1: %v", err)
	}
	ipWant(t, p.Data(), []float64{1, 1, 1, 1, 1, 1, 1, 1}, 0, "bern_ p=1")
	if _, err := p.BernoulliInplace(0); err != nil {
		t.Fatalf("bern_ p=0: %v", err)
	}
	ipWant(t, p.Data(), make([]float64, 8), 0, "bern_ p=0")
	if _, err := p.BernoulliInplace(1.5); err == nil {
		t.Fatal("bern_ p=1.5: want error")
	}
	Seed(7)
	u, _ := Zeros[float64](64)
	if _, err := u.UniformInplace(2, 3); err != nil {
		t.Fatalf("uniform_: %v", err)
	}
	for _, v := range u.Data() {
		if v < 2 || v >= 3 {
			t.Fatalf("uniform_ out of [2,3): %v", v)
		}
	}
	eq, _ := Zeros[float64](3)
	if _, err := eq.UniformInplace(2, 2); err != nil { // torch: low==high 填 low
		t.Fatalf("uniform_ equal: %v", err)
	}
	ipWant(t, eq.Data(), []float64{2, 2, 2}, 1e-12, "uniform_ equal")
	if _, err := u.UniformInplace(3, 2); err == nil { // torch from>to 报错
		t.Fatal("uniform_ low>high: want error")
	}
	Seed(7)
	n, _ := Zeros[float64](64)
	if _, err := n.NormalInplace(5, 0.5); err != nil {
		t.Fatalf("normal_: %v", err)
	}
	var sum float64
	for _, v := range n.Data() {
		sum += v
	}
	mean := sum / 64
	if mean < 4.5 || mean > 5.5 {
		t.Fatalf("normal_ mean %v too far from 5", mean)
	}
	z0, _ := Zeros[float64](3)
	if _, err := z0.NormalInplace(5, 0); err != nil { // std==0 → 全 mean
		t.Fatalf("normal_ std=0: %v", err)
	}
	ipWant(t, z0.Data(), []float64{5, 5, 5}, 1e-12, "normal_ std=0")
	if _, err := z0.NormalInplace(0, -1); err == nil {
		t.Fatal("normal_ std<0: want error")
	}
	ri, _ := Zeros[int64](64)
	if _, err := ri.RandomInplace(5, 10); err != nil {
		t.Fatalf("random_: %v", err)
	}
	for _, v := range ri.Data() {
		if v < 5 || v >= 10 {
			t.Fatalf("random_ out of [5,10): %d", v)
		}
	}
	if _, err := ri.RandomInplace(7, 3); err == nil {
		t.Fatal("random_ low>=high: want error")
	}
	rf, _ := Zeros[float64](16)
	if _, err := rf.RandomInplace(3, 7); err != nil { // float dtype 落整数值
		t.Fatalf("random_ f: %v", err)
	}
	for _, v := range rf.Data() {
		if v != float64(int64(v)) || v < 3 || v >= 7 {
			t.Fatalf("random_ f not integral in [3,7): %v", v)
		}
	}
	// 非 float dtype 拒绝（torch "not implemented for 'Long'"）。
	lng, _ := New([]int64{1, 2}, 2)
	if _, err := lng.UniformInplace(0, 1); err == nil {
		t.Fatal("uniform_ int: want error")
	}
	if _, err := lng.NormalInplace(0, 1); err == nil {
		t.Fatal("normal_ int: want error")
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
	if nonLeaf.impl.gradFn == nil {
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
	if _, err := x.MulInplace(ipNew(t, []float64{1, 2, 3}, 3)); err == nil {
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
	if _, err := x.ScatterInplace(0, ind, ipNew(t, []float64{1, 2}, 2)); err == nil {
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

// --- W55 追加测试 ---

// TestInplaceUnaryPinned：一元 in-place 补全 torch 2.12.1 钉值。探针脚本
// 对 [-2,-0.5,0,0.7,1.5] 逐算子（asin/acos/atanh 用 [-0.5,0,0.5,0.7,0.9]、
// acosh 用 [1.5,2,2.5,3,4]、log 族用 [0.5,1,2,0.7,1.5]、sqrt 用 [4,9,0.25,2,0]）。
func TestInplaceUnaryPinned(t *testing.T) {
	type uc struct {
		name string
		run  func(x *Tensor[float64]) (*Tensor[float64], error)
		in   []float64
		want []float64
	}
	cases := []uc{
		{"abs_", func(x *Tensor[float64]) (*Tensor[float64], error) { return x.AbsInplace() },
			[]float64{-2, -0.5, 0, 0.7, 1.5}, []float64{2, 0.5, 0, 0.7, 1.5}},
		{"neg_", func(x *Tensor[float64]) (*Tensor[float64], error) { return x.NegInplace() },
			[]float64{-2, -0.5, 0, 0.7, 1.5}, []float64{2, 0.5, -0, -0.7, -1.5}},
		{"exp_", func(x *Tensor[float64]) (*Tensor[float64], error) { return x.ExpInplace() },
			[]float64{-2, -0.5, 0, 0.7, 1.5},
			[]float64{0.1353352832366127, 0.6065306597126334, 1, 2.0137527074704766, 4.4816890703380645}},
		{"expm1_", func(x *Tensor[float64]) (*Tensor[float64], error) { return x.Expm1Inplace() },
			[]float64{-2, -0.5, 0, 0.7, 1.5},
			[]float64{-0.8646647167633873, -0.3934693402873666, 0, 1.0137527074704764, 3.481689070338065}},
		{"sin_", func(x *Tensor[float64]) (*Tensor[float64], error) { return x.SinInplace() },
			[]float64{-2, -0.5, 0, 0.7, 1.5},
			[]float64{-0.9092974268256817, -0.479425538604203, 0, 0.644217687237691, 0.9974949866040544}},
		{"sinh_", func(x *Tensor[float64]) (*Tensor[float64], error) { return x.SinhInplace() },
			[]float64{-2, -0.5, 0, 0.7, 1.5},
			[]float64{-3.626860407847019, -0.5210953054937474, 0, 0.7585837018395334, 2.1292794550948173}},
		{"tan_", func(x *Tensor[float64]) (*Tensor[float64], error) { return x.TanInplace() },
			[]float64{-2, -0.5, 0, 0.7, 1.5},
			[]float64{2.185039863261519, -0.5463024898437905, 0, 0.8422883804630794, 14.101419947171719}},
		{"tanh_", func(x *Tensor[float64]) (*Tensor[float64], error) { return x.TanhInplace() },
			[]float64{-2, -0.5, 0, 0.7, 1.5},
			[]float64{-0.9640275800758169, -0.46211715726000974, 0, 0.6043677771171635, 0.9051482536448664}},
		{"sigmoid_", func(x *Tensor[float64]) (*Tensor[float64], error) { return x.SigmoidInplace() },
			[]float64{-2, -0.5, 0, 0.7, 1.5},
			[]float64{0.11920292202211755, 0.3775406687981454, 0.5, 0.6681877721681662, 0.8175744761936437}},
		{"erf_", func(x *Tensor[float64]) (*Tensor[float64], error) { return x.ErfInplace() },
			[]float64{-2, -0.5, 0, 0.7, 1.5},
			[]float64{-0.9953222650189527, -0.5204998778130465, 0, 0.6778011938374184, 0.9661051464753108}},
		{"erfc_", func(x *Tensor[float64]) (*Tensor[float64], error) { return x.ErfcInplace() },
			[]float64{-2, -0.5, 0, 0.7, 1.5},
			[]float64{1.9953222650189528, 1.5204998778130465, 1, 0.32219880616258156, 0.033894853524689274}},
		{"sqrt_", func(x *Tensor[float64]) (*Tensor[float64], error) { return x.SqrtInplace() },
			[]float64{4, 9, 0.25, 2, 0}, []float64{2, 3, 0.5, 1.4142135623730951, 0}},
		{"trunc_", func(x *Tensor[float64]) (*Tensor[float64], error) { return x.TruncInplace() },
			[]float64{-2, -0.5, 0, 0.7, 1.5}, []float64{-2, -0, 0, 0, 1}},
		{"frac_", func(x *Tensor[float64]) (*Tensor[float64], error) { return x.FracInplace() },
			[]float64{-2, -0.5, 0, 0.7, 1.5}, []float64{0, -0.5, 0, 0.7, 0.5}},
		{"round_", func(x *Tensor[float64]) (*Tensor[float64], error) { return x.RoundInplace() },
			[]float64{-2, -0.5, 0, 0.7, 1.5}, []float64{-2, -0, 0, 1, 2}},
		{"ceil_", func(x *Tensor[float64]) (*Tensor[float64], error) { return x.CeilInplace() },
			[]float64{-2, -0.5, 0, 0.7, 1.5}, []float64{-2, -0, 0, 1, 2}},
		{"floor_", func(x *Tensor[float64]) (*Tensor[float64], error) { return x.FloorInplace() },
			[]float64{-2, -0.5, 0, 0.7, 1.5}, []float64{-2, -1, 0, 0, 1}},
		{"log_", func(x *Tensor[float64]) (*Tensor[float64], error) { return x.LogInplace() },
			[]float64{0.5, 1, 2, 0.7, 1.5},
			[]float64{-0.6931471805599453, 0, 0.6931471805599453, -0.35667494393873245, 0.4054651081081644}},
		{"log2_", func(x *Tensor[float64]) (*Tensor[float64], error) { return x.Log2Inplace() },
			[]float64{0.5, 1, 2, 0.7, 1.5},
			[]float64{-1, 0, 1, -0.5145731728297583, 0.5849625007211562}},
		{"log10_", func(x *Tensor[float64]) (*Tensor[float64], error) { return x.Log10Inplace() },
			[]float64{0.5, 1, 2, 0.7, 1.5},
			[]float64{-0.3010299956639812, 0, 0.3010299956639812, -0.1549019599857432, 0.17609125905568124}},
		{"log1p_", func(x *Tensor[float64]) (*Tensor[float64], error) { return x.Log1pInplace() },
			[]float64{0.5, 1, 2, 0.7, 1.5},
			[]float64{0.4054651081081644, 0.6931471805599453, 1.0986122886681098, 0.5306282510621704, 0.9162907318741551}},
		{"atan_", func(x *Tensor[float64]) (*Tensor[float64], error) { return x.AtanInplace() },
			[]float64{-2, -0.5, 0, 0.7, 1.5},
			[]float64{-1.1071487177940904, -0.4636476090008061, 0, 0.6107259643892086, 0.982793723247329}},
		{"asin_", func(x *Tensor[float64]) (*Tensor[float64], error) { return x.AsinInplace() },
			[]float64{-0.5, 0, 0.5, 0.7, 0.9},
			[]float64{-0.5235987755982989, 0, 0.5235987755982989, 0.775397496610753, 1.1197695149986342}},
		{"acos_", func(x *Tensor[float64]) (*Tensor[float64], error) { return x.AcosInplace() },
			[]float64{-0.5, 0, 0.5, 0.7, 0.9},
			[]float64{2.0943951023931957, 1.5707963267948966, 1.0471975511965976, 0.7953988301841436, 0.45102681179626236}},
		{"atanh_", func(x *Tensor[float64]) (*Tensor[float64], error) { return x.AtanhInplace() },
			[]float64{-0.5, 0, 0.5, 0.7, 0.9},
			[]float64{-0.5493061443340548, 0, 0.5493061443340548, 0.8673005276940531, 1.4722194895832204}},
		{"asinh_", func(x *Tensor[float64]) (*Tensor[float64], error) { return x.AsinhInplace() },
			[]float64{-2, -0.5, 0, 0.7, 1.5},
			[]float64{-1.4436354751788103, -0.48121182505960347, 0, 0.6526665660823557, 1.1947632172871094}},
		{"acosh_", func(x *Tensor[float64]) (*Tensor[float64], error) { return x.AcoshInplace() },
			[]float64{1.5, 2, 2.5, 3, 4},
			[]float64{0.9624236501192069, 1.3169578969248166, 1.566799236972411, 1.762747174039086, 2.0634370688955608}},
		{"atan2_", func(x *Tensor[float64]) (*Tensor[float64], error) {
			return x.Atan2Inplace(ipNew(t, []float64{2, 1, -0.5, 4, 1}, 5))
		},
			[]float64{1, -2, 0.5, 3, -1},
			[]float64{0.4636476090008061, -1.1071487177940904, 2.356194490192345, 0.6435011087932844, -0.7853981633974483}},
		{"celu_", func(x *Tensor[float64]) (*Tensor[float64], error) { return x.CeluInplace(1.5) },
			[]float64{-2, 0.5, 1}, []float64{-1.10460429282641, 0.5, 1}},
	}
	for _, c := range cases {
		t.Run(c.name, func(t *testing.T) {
			x := ipNew(t, c.in, len(c.in))
			r, err := c.run(x)
			if err != nil {
				t.Fatalf("%s: %v", c.name, err)
			}
			if r != x {
				t.Fatalf("%s: must return self", c.name)
			}
			for i := range c.want {
				d := x.Data()[i] - c.want[i]
				if d < -1e-12 || d > 1e-12 {
					t.Fatalf("%s: [%d] %v != %v", c.name, i, x.Data()[i], c.want[i])
				}
			}
		})
	}
}

// TestInplaceUnaryGradGuard：一元族 guard 抽查（沿 W50 requiresGradOf 判据）。
func TestInplaceUnaryGradGuard(t *testing.T) {
	leaf, _ := Ones[float64](2)
	if err := leaf.SetRequiresGrad(true); err != nil {
		t.Fatalf("SetRequiresGrad: %v", err)
	}
	for name, run := range map[string]func(*Tensor[float64]) (*Tensor[float64], error){
		"abs_":     func(x *Tensor[float64]) (*Tensor[float64], error) { return x.AbsInplace() },
		"exp_":     func(x *Tensor[float64]) (*Tensor[float64], error) { return x.ExpInplace() },
		"neg_":     func(x *Tensor[float64]) (*Tensor[float64], error) { return x.NegInplace() },
		"sqrt_":    func(x *Tensor[float64]) (*Tensor[float64], error) { return x.SqrtInplace() },
		"atan2_":   func(x *Tensor[float64]) (*Tensor[float64], error) { return x.Atan2Inplace(x) },
		"sigmoid_": func(x *Tensor[float64]) (*Tensor[float64], error) { return x.SigmoidInplace() },
		"addcmul_": func(x *Tensor[float64]) (*Tensor[float64], error) {
			return x.AddCMulInplace(x, x, 2)
		},
		"addcdiv_": func(x *Tensor[float64]) (*Tensor[float64], error) {
			return x.AddCDivInplace(x, x, 2)
		},
		"clampT_": func(x *Tensor[float64]) (*Tensor[float64], error) {
			return x.ClampTInplace(ipNew(t, []float64{0, 0}, 2), nil)
		},
		"frac_": func(x *Tensor[float64]) (*Tensor[float64], error) { return x.FracInplace() },
	} {
		if _, err := run(leaf); !errors.Is(err, ErrInplaceGrad) {
			t.Fatalf("%s: want ErrInplaceGrad, got %v", name, err)
		}
	}
}

// TestInplaceAddCMulDivPinned：addcmul_/addcdiv_ 钉值（torch 2.12.1：
// [1,2].addcmul_([10,20],[3,4],value=0.5)=[16,42]；
// [1,2].addcdiv_([10,20],[4,8],value=0.5)=[2.25,3.25]；广播保形）。
func TestInplaceAddCMulDivPinned(t *testing.T) {
	x := ipNew(t, []float64{1, 2}, 2)
	t1 := ipNew(t, []float64{10, 20}, 2)
	t2 := ipNew(t, []float64{3, 4}, 2)
	r, err := x.AddCMulInplace(t1, t2, 0.5)
	if err != nil || r != x {
		t.Fatalf("addcmul_: %v", err)
	}
	ipWant(t, x.Data(), []float64{16, 42}, 1e-12, "addcmul_")
	y := ipNew(t, []float64{1, 2}, 2)
	d1 := ipNew(t, []float64{10, 20}, 2)
	d2 := ipNew(t, []float64{4, 8}, 2)
	if _, err := y.AddCDivInplace(d1, d2, 0.5); err != nil {
		t.Fatalf("addcdiv_: %v", err)
	}
	ipWant(t, y.Data(), []float64{2.25, 3.25}, 1e-12, "addcdiv_")
	// 广播保形：[1,2] 行向量 += value*t1*t2 with t1,t2 列广播。
	m := ipNew(t, []float64{1, 2, 3, 4}, 2, 2)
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
	x := ipNew(t, []float64{0, 5, 10}, 3)
	mn := ipNew(t, []float64{2, 3, 6}, 3)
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
	mxV := ipNew(t, []float64{7, 6, 8}, 3)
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
	y := ipNew(t, []float64{0, 5, 10}, 3)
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

// TestInplaceAlphaDropout：alpha_dropout_ 统计断言（torch 常数钉：
// p=0.25 → α′=−1.7580993408473766, scale=0.8672579238579332,
// shift=0.3811813960698242, drop 值=−1.1435441882094726；kept 值 =
// scale·x+shift）。eval 态恒等；p 出界报错；叶子 guard。
func TestInplaceAlphaDropout(t *testing.T) {
	// eval 恒等（torch F.alpha_dropout(training=False) 原样返回）。
	x := ipNew(t, []float64{-1, 0.5, 2, -3}, 4)
	orig := append([]float64(nil), x.Data()...)
	if r, err := x.AlphaDropoutInplace(0.25, false); err != nil || r != x {
		t.Fatalf("eval: %v", err)
	}
	ipWant(t, x.Data(), orig, 0, "eval identity")
	// train：值域 = {scale·x+shift} ∪ {drop}，且一次 draw 一元素。
	Seed(11)
	y := ipNew(t, []float64{-1, 0.5, 2, -3, 4, 0}, 6)
	if _, err := y.AlphaDropoutInplace(0.25, true); err != nil {
		t.Fatalf("train: %v", err)
	}
	scale, shift, drop := 0.8672579238579332, 0.3811813960698242, -1.1435441882094726
	wantKeep := map[float64]bool{}
	for _, v := range []float64{-1, 0.5, 2, -3, 4, 0} {
		wantKeep[scale*v+shift] = true
	}
	nDrop := 0
	for _, v := range y.Data() {
		if wantKeep[v] {
			continue
		}
		d := v - drop
		if d < -1e-12 || d > 1e-12 {
			t.Fatalf("alpha_dropout_ value %v not in kept/drop set", v)
		}
		nDrop++
	}
	if nDrop == 0 {
		t.Fatal("alpha_dropout_: no drops in 6 draws (p=0.25, seed 11)")
	}
	// p 校验。
	if _, err := x.AlphaDropoutInplace(1.5, true); err == nil {
		t.Fatal("p=1.5: want error")
	}
	if _, err := x.AlphaDropoutInplace(-0.1, true); err == nil {
		t.Fatal("p<0: want error")
	}
	// guard。
	leaf, _ := Ones[float64](2)
	if err := leaf.SetRequiresGrad(true); err != nil {
		t.Fatalf("SetRequiresGrad: %v", err)
	}
	if _, err := leaf.AlphaDropoutInplace(0.5, true); !errors.Is(err, ErrInplaceGrad) {
		t.Fatalf("guard: want ErrInplaceGrad, got %v", err)
	}
}

// TestNuclearNormPinned：nuclear_norm 钉值（torch 2.12.1）。
// [[1,2],[3,4]] → 5.8309518948453（=Σsvdvals [5.464985704219043,0.36596619062625746]）；
// batch [2,3,4]（seed 3）dim=(1,2)→[4.513948794907883,4.842579389943897]、
// dim=(0,1)→[3.1369788167372263,2.425246239264119,3.2198071736700618,2.09284826606883]。
func TestNuclearNormPinned(t *testing.T) {
	a, _ := New([]float64{1, 2, 3, 4}, 2, 2)
	v, err := a.NuclearNorm(nil, false)
	if err != nil {
		t.Fatalf("nuclear 2x2: %v", err)
	}
	if s, _ := v.Item(); s-s5 < -1e-9 || s-s5 > 1e-9 {
		t.Fatalf("nuclear 2x2: %v != %v", s, s5)
	}
	// batch 固定矩阵：手算两片 3x4/2x4…… 用 svdvals 等价断言（同内核）。
	b := ipNew(t, []float64{
		-0.21774879177876416, 0.1466771298110492, 0.6690811213485476, -0.5141241139283437,
		-1.5859705131070332, -0.7477303158580806, 0.653905739227061, 0.9104898970780404,
		1.0784352439814244, 0.34363379791442283, 0.7198251676658504, 0.8306180904619974,
		0.5086538773635347, -1.5265849021757647, -1.9011297009275108, 0.2482403276470407,
		0.028752867895017985, 0.24243710319485537, 0.7841722963522199, -0.9984183369540185,
		1.1860480205849184, 0.4136633498764265, 0.18411092659478248, -0.15401259447374294,
	}, 2, 3, 4)
	vb, err := NuclearNorm(b, []int{1, 2}, false)
	if err != nil {
		t.Fatalf("nuclear batch: %v", err)
	}
	ipWant(t, vb.Data(), []float64{4.513948794907883, 4.842579389943897}, 1e-9, "nuclear dim12")
	// dim=(2,1) 同值（nuclear 对 dim 顺序对称）。
	vb21, err := NuclearNorm(b, []int{2, 1}, false)
	if err != nil {
		t.Fatalf("nuclear dim21: %v", err)
	}
	ipWant(t, vb21.Data(), []float64{4.513948794907883, 4.842579389943897}, 1e-9, "nuclear dim21")
	// dim=(0,1)：shape [4]。
	vd01, err := NuclearNorm(b, []int{0, 1}, false)
	if err != nil {
		t.Fatalf("nuclear dim01: %v", err)
	}
	ipWant(t, vd01.Data(), []float64{3.1369788167372263, 2.425246239264119, 3.2198071736700618, 2.09284826606883}, 1e-9, "nuclear dim01")
	// 负 dim 等价。
	vneg, err := NuclearNorm(b, []int{-2, -1}, false)
	if err != nil {
		t.Fatalf("nuclear neg: %v", err)
	}
	ipWant(t, vneg.Data(), []float64{4.513948794907883, 4.842579389943897}, 1e-9, "nuclear neg")
	// keepdim：[2,1,1]。
	vk, err := NuclearNorm(b, []int{1, 2}, true)
	if err != nil {
		t.Fatalf("nuclear keepdim: %v", err)
	}
	if !slices.Equal(vk.impl.sizes, []int{2, 1, 1}) {
		t.Fatalf("keepdim shape %v", vk.impl.sizes)
	}
	// nil dims 对 2-D 归约成标量；错误路径：重复/越界 dim、rank<2。
	if _, err := a.NuclearNorm([]int{0, 0}, false); err == nil {
		t.Fatal("dup dims: want error")
	}
	if _, err := a.NuclearNorm([]int{1, 3}, false); err == nil {
		t.Fatal("dim oob: want error")
	}
	if _, err := a.NuclearNorm([]int{0}, false); err == nil {
		t.Fatal("single dim: want error")
	}
	one, _ := New([]float64{1}, 1)
	if _, err := NuclearNorm(one, nil, false); err == nil {
		t.Fatal("1d: want error")
	}
}

// s5 pins Σσ([[1,2],[3,4]]) = 5.8309518948453.
const s5 = 5.8309518948453

// TestNuclearNormGrad：backward = U·diag(g)·Vh（torch autograd 探针钉：
// [[1,2],[3,4]] → [[-0.5144957554275261,0.8574929257125442],
// [0.8574929257125441,0.5144957554275263]]）+ FD。
func TestNuclearNormGrad(t *testing.T) {
	x := fdLeafT([]float64{1, 2, 3, 4}, 2, 2)
	y, err := x.NuclearNorm(nil, false)
	if err != nil {
		t.Fatalf("forward: %v", err)
	}
	seed, _ := Ones[float64]() // 0-dim 标量种子（output shape []）
	if err := y.Backward(seed); err != nil {
		t.Fatalf("backward: %v", err)
	}
	ipWant(t, x.Grad().Data(),
		[]float64{-0.5144957554275261, 0.8574929257125442, 0.8574929257125441, 0.5144957554275263},
		1e-9, "nuclear grad 2x2")
	runFDAll(t, "nuclear", []*Tensor[float64]{fdLeafT([]float64{1, 2, 3, 4}, 2, 2)},
		func(ls []*Tensor[float64]) (*Tensor[float64], error) { return ls[0].NuclearNorm(nil, false) })
	runFDAll(t, "nuclear_batch", []*Tensor[float64]{fdLeafT([]float64{1, 2, 3, 4, 5, 6, 7, 8}, 2, 2, 2)},
		func(ls []*Tensor[float64]) (*Tensor[float64], error) { return NuclearNorm(ls[0], []int{1, 2}, false) })
	runFDAll(t, "nuclear_dim01", []*Tensor[float64]{fdLeafT([]float64{1, 2, 3, 4, 5, 6, 7, 8}, 2, 2, 2)},
		func(ls []*Tensor[float64]) (*Tensor[float64], error) { return NuclearNorm(ls[0], []int{0, 1}, false) })
}

// --- W58：激活 in-place / dropout in-place / 一元尾巴 / cum_ / lerp_ / exponential_ ---

// TestW58ActivationInplacePinned：激活 in-place 钉值（torch 2.12.1 f64 探针，
// 输入 [-2,-0.5,0.25,3]）：
// gelu_=[-0.04550026389635842,-0.15426876936299344,0.14967658142073093,2.99595030590511]
// silu_=[-0.2384058440442351,-0.1887703343990727,0.14054412522144952,2.8577223804672998]
// leaky_relu_(0.2)=[-0.4,-0.1,0.25,3]；hardtanh_(-0.5,1)=[-0.5,-0.5,0.25,1]
// hardsigmoid_=[1/6,5/12,13/24,1]；hardswish_=[-1/3,-5/24,0.13541666666666666,3]
// elu_(1.5)=[-1.296997075145081,-0.5902040104310499,0.25,3]
func TestW58ActivationInplacePinned(t *testing.T) {
	in := []float64{-2, -0.5, 0.25, 3}
	type c struct {
		name string
		run  func(x *Tensor[float64]) (*Tensor[float64], error)
		want []float64
	}
	cases := []c{
		{"gelu_", func(x *Tensor[float64]) (*Tensor[float64], error) { return x.GeluInplace() },
			[]float64{-0.04550026389635842, -0.15426876936299344, 0.14967658142073093, 2.99595030590511}},
		{"silu_", func(x *Tensor[float64]) (*Tensor[float64], error) { return x.SiluInplace() },
			[]float64{-0.2384058440442351, -0.1887703343990727, 0.14054412522144952, 2.8577223804672998}},
		{"leaky_relu_", func(x *Tensor[float64]) (*Tensor[float64], error) { return x.LeakyReLUInplace(0.2) },
			[]float64{-0.4, -0.1, 0.25, 3}},
		{"hardtanh_", func(x *Tensor[float64]) (*Tensor[float64], error) { return x.HardtanhInplace(-0.5, 1) },
			[]float64{-0.5, -0.5, 0.25, 1}},
		{"hardsigmoid_", func(x *Tensor[float64]) (*Tensor[float64], error) { return x.HardsigmoidInplace() },
			[]float64{1.0 / 6, 5.0 / 12, 13.0 / 24, 1}},
		{"hardswish_", func(x *Tensor[float64]) (*Tensor[float64], error) { return x.HardswishInplace() },
			[]float64{-1.0 / 3, -5.0 / 24, 0.13541666666666666, 3}},
		{"elu_", func(x *Tensor[float64]) (*Tensor[float64], error) { return x.ELUInplace(1.5) },
			[]float64{-1.296997075145081, -0.5902040104310499, 0.25, 3}},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			// New 不复制输入切片（视图语义）：in-place 写进共享底层数组，
			// 每例必须复制，避免污染后续用例的输入。
			x := ipNew(t, append([]float64(nil), in...), len(in))
			r, err := tc.run(x)
			if err != nil || r != x {
				t.Fatalf("%s: err %v, self %v", tc.name, err, r == x)
			}
			ipWant(t, x.Data(), tc.want, 1e-12, tc.name)
		})
	}
	// celu_ 已由 W55 提供（回归抽查：F.celu(α=1.5,inplace) f64 探针）。
	x := ipNew(t, append([]float64(nil), in...), len(in))
	if _, err := x.CeluInplace(1.5); err != nil {
		t.Fatalf("celu_: %v", err)
	}
	ipWant(t, x.Data(), []float64{-1.10460429282641, -0.4252030341393161, 0.25, 3}, 1e-12, "celu_")
	// Hardtanh 的 min>max：torch clamp 语义 min(max(x,min),max) → 全 max
	// （torch 探针钉 [0.5]→[-1]）；本仓库 Hardtanh 分支序（minVal 优先）给
	// minVal——记录 divergence，回归钉本仓库行为。
	y := ipNew(t, []float64{0.5}, 1)
	if _, err := y.HardtanhInplace(1, -1); err != nil {
		t.Fatalf("hardtanh_ min>max: %v", err)
	}
	ipWant(t, y.Data(), []float64{1}, 0, "hardtanh_ min>max (divergence pinned)")
}

// TestW58ActivationInplaceGradGuard：激活 in-place 全族 grad 叶子 guard。
func TestW58ActivationInplaceGradGuard(t *testing.T) {
	leaf, _ := Ones[float64](2)
	if err := leaf.SetRequiresGrad(true); err != nil {
		t.Fatalf("SetRequiresGrad: %v", err)
	}
	for name, run := range map[string]func(*Tensor[float64]) (*Tensor[float64], error){
		"gelu_":        func(x *Tensor[float64]) (*Tensor[float64], error) { return x.GeluInplace() },
		"silu_":        func(x *Tensor[float64]) (*Tensor[float64], error) { return x.SiluInplace() },
		"leaky_relu_":  func(x *Tensor[float64]) (*Tensor[float64], error) { return x.LeakyReLUInplace(0.2) },
		"hardtanh_":    func(x *Tensor[float64]) (*Tensor[float64], error) { return x.HardtanhInplace(-1, 1) },
		"hardsigmoid_": func(x *Tensor[float64]) (*Tensor[float64], error) { return x.HardsigmoidInplace() },
		"hardswish_":   func(x *Tensor[float64]) (*Tensor[float64], error) { return x.HardswishInplace() },
		"elu_":         func(x *Tensor[float64]) (*Tensor[float64], error) { return x.ELUInplace(1) },
		"cos_":         func(x *Tensor[float64]) (*Tensor[float64], error) { return x.CosInplace() },
		"cosh_":        func(x *Tensor[float64]) (*Tensor[float64], error) { return x.CoshInplace() },
		"digamma_":     func(x *Tensor[float64]) (*Tensor[float64], error) { return x.DigammaInplace() },
		"lgamma_":      func(x *Tensor[float64]) (*Tensor[float64], error) { return x.LgammaInplace() },
		"erfinv_":      func(x *Tensor[float64]) (*Tensor[float64], error) { return x.ErfinvInplace() },
		"exp2_":        func(x *Tensor[float64]) (*Tensor[float64], error) { return x.Exp2Inplace() },
		"float_power_": func(x *Tensor[float64]) (*Tensor[float64], error) { return x.FloatPowerSInplace(2) },
		"cumsum_":      func(x *Tensor[float64]) (*Tensor[float64], error) { return x.CumSumInplace(0) },
		"cumprod_":     func(x *Tensor[float64]) (*Tensor[float64], error) { return x.CumProdInplace(0) },
		"lerp_":        func(x *Tensor[float64]) (*Tensor[float64], error) { return x.LerpSInplace(x, 0.5) },
		"lerp_ T":      func(x *Tensor[float64]) (*Tensor[float64], error) { return x.LerpInplace(x, scalarTensor(0.5)) },
		"exponential_": func(x *Tensor[float64]) (*Tensor[float64], error) { return x.ExponentialInplace(1) },
		"dropout_":     func(x *Tensor[float64]) (*Tensor[float64], error) { return x.DropoutInplace(0.5, true) },
		"feat_drop_":   func(x *Tensor[float64]) (*Tensor[float64], error) { return x.FeatureDropoutInplace(0.5, true) },
		"feat_alpha_":  func(x *Tensor[float64]) (*Tensor[float64], error) { return x.FeatureAlphaDropoutInplace(0.5, true) },
	} {
		if _, err := run(leaf); !errors.Is(err, ErrInplaceGrad) {
			t.Fatalf("%s: want ErrInplaceGrad, got %v", name, err)
		}
	}
}

// TestW58HardsigmoidBase：Hardsigmoid base 钉值 + 梯度三态（torch：公式
// clamp(x/6+1/2,0,1)；f64 探针 [-3,0,3]→[0,0.5,1]；边界 ±3 grad=0）。
func TestW58HardsigmoidBase(t *testing.T) {
	x := ipNew(t, []float64{-3, 0, 0.25, 3}, 4)
	y, err := x.Hardsigmoid()
	if err != nil {
		t.Fatalf("hardsigmoid: %v", err)
	}
	ipWant(t, y.Data(), []float64{0, 0.5, 13.0 / 24, 1}, 1e-12, "hardsigmoid")
	// 梯度：|x|<3 → 1/6，边界为 0（torch 探针 hsig grad [-3,3]=[0,0]）。
	leaf := fdLeafT([]float64{-3, 0, 0.25, 3}, 4)
	out, err := leaf.Hardsigmoid()
	if err != nil {
		t.Fatalf("forward: %v", err)
	}
	seed, _ := Ones[float64](4)
	if err := out.Backward(seed); err != nil {
		t.Fatalf("backward: %v", err)
	}
	ipWant(t, leaf.Grad().Data(), []float64{0, 1.0 / 6, 1.0 / 6, 0}, 1e-12, "hardsigmoid grad")
	runFDAll(t, "hardsigmoid", []*Tensor[float64]{fdLeafT([]float64{-2.9, 0.1, 2.9, -0.1}, 4)},
		func(ls []*Tensor[float64]) (*Tensor[float64], error) { return ls[0].Hardsigmoid() })
	// 函数形态 + dtype：torch hardsigmoid 拒绝 Long/Bool（"not implemented
	// for 'Long'"）；本仓库 floatKernel 对非 float 落 0（与 SeluInplace 同一
	// 记录 divergence），回归钉本仓库行为（int64 → 全 0）。
	f, err := Hardsigmoid(x)
	if err != nil || f == x {
		t.Fatalf("Hardsigmoid func: %v", err)
	}
	j, _ := New([]int64{1, 2}, 2)
	jo, err := j.Hardsigmoid()
	if err != nil {
		t.Fatalf("hardsigmoid int (divergence): %v", err)
	}
	if !slices.Equal(jo.Data(), []int64{0, 0}) {
		t.Fatalf("hardsigmoid int divergence: %v", jo.Data())
	}
}

// TestW58UnaryTailPinned：一元尾巴钉值（torch 2.12.1 f64 探针，输入
// [-2,-0.5,0.25,3]；digamma/lgamma 用 [0.5,1,2,3]）。
func TestW58UnaryTailPinned(t *testing.T) {
	x := ipNew(t, []float64{-2, -0.5, 0.25, 3}, 4)
	if r, err := x.CosInplace(); err != nil || r != x {
		t.Fatalf("cos_: %v", err)
	}
	ipWant(t, x.Data(), []float64{-0.4161468365471424, 0.8775825618903728, 0.9689124217106447, -0.9899924966004454}, 1e-12, "cos_")
	y := ipNew(t, []float64{-2, -0.5, 0.25, 3}, 4)
	if _, err := y.CoshInplace(); err != nil {
		t.Fatalf("cosh_: %v", err)
	}
	ipWant(t, y.Data(), []float64{3.7621956910836314, 1.1276259652063807, 1.0314130998795732, 10.067661995777765}, 1e-12, "cosh_")
	d := ipNew(t, []float64{0.5, 1, 2, 3}, 4)
	if _, err := d.DigammaInplace(); err != nil {
		t.Fatalf("digamma_: %v", err)
	}
	ipWant(t, d.Data(), []float64{-1.9635100260214229, -0.5772156649015328, 0.422784335098467, 0.922784335098467}, 1e-8, "digamma_")
	l := ipNew(t, []float64{0.5, 1, 2, 3}, 4)
	if _, err := l.LgammaInplace(); err != nil {
		t.Fatalf("lgamma_: %v", err)
	}
	ipWant(t, l.Data(), []float64{0.5723649429247001, 0, 0, 0.6931471805599453}, 1e-12, "lgamma_")
	e := ipNew(t, []float64{0, 0.5, -0.9}, 3)
	if _, err := e.ErfinvInplace(); err != nil {
		t.Fatalf("erfinv_: %v", err)
	}
	ipWant(t, e.Data(), []float64{0, 0.4769362762044699, -1.1630871536766743}, 1e-12, "erfinv_")
	p := ipNew(t, []float64{0.5, 2, -1}, 3)
	if _, err := p.Exp2Inplace(); err != nil {
		t.Fatalf("exp2_: %v", err)
	}
	ipWant(t, p.Data(), []float64{1.4142135623730951, 4, 0.5}, 1e-12, "exp2_")
	// float_power_：torch 探针 [2,4,0.25]^0.5 = [√2,2,0.5]（f64）；f32 T 的
	// 写回截断是 FloatPowerS 的文档化 divergence。
	z := ipNew(t, []float64{2, 4, 0.25}, 3)
	if r, err := z.FloatPowerSInplace(0.5); err != nil || r != z {
		t.Fatalf("float_power_: %v", err)
	}
	ipWant(t, z.Data(), []float64{1.4142135623730951, 2, 0.5}, 1e-12, "float_power_")
	// float_power_ 对 int T：torch 报 "requires dtype Double"——本仓库写回
	// 截断（divergence，接 FloatPowerS 的既有语义），只验证不 panic。
	ii, _ := New([]int64{4, 9}, 2)
	if _, err := ii.FloatPowerSInplace(0.5); err != nil {
		t.Fatalf("float_power_ int: %v", err)
	}
}

// TestW58CumInplacePinned：cumsum_/cumprod_ 钉值（torch 2.12.1 f64 探针：
// [[1,2],[3,4]] cumsum_(0)=[[1,2],[4,6]]、cumsum_(-1)=[[1,3],[3,7]]、
// cumprod_(0)=[[1,2],[3,8]]、cumprod_(-1)=[[1,2],[3,12]]）；越界 dim 报错。
func TestW58CumInplacePinned(t *testing.T) {
	base := []float64{1, 2, 3, 4}
	cs := ipNew(t, append([]float64(nil), base...), 2, 2)
	if r, err := cs.CumSumInplace(0); err != nil || r != cs {
		t.Fatalf("cumsum_: %v", err)
	}
	ipWant(t, cs.Data(), []float64{1, 2, 4, 6}, 1e-12, "cumsum_ 0")
	cs2 := ipNew(t, append([]float64(nil), base...), 2, 2)
	if _, err := cs2.CumSumInplace(-1); err != nil {
		t.Fatalf("cumsum_ -1: %v", err)
	}
	ipWant(t, cs2.Data(), []float64{1, 3, 3, 7}, 1e-12, "cumsum_ -1")
	cp := ipNew(t, append([]float64(nil), base...), 2, 2)
	if _, err := cp.CumProdInplace(0); err != nil {
		t.Fatalf("cumprod_: %v", err)
	}
	ipWant(t, cp.Data(), []float64{1, 2, 3, 8}, 1e-12, "cumprod_ 0")
	cp2 := ipNew(t, append([]float64(nil), base...), 2, 2)
	if _, err := cp2.CumProdInplace(-1); err != nil {
		t.Fatalf("cumprod_ -1: %v", err)
	}
	ipWant(t, cp2.Data(), []float64{1, 2, 3, 12}, 1e-12, "cumprod_ -1")
	bad, _ := Zeros[float64](2)
	if _, err := bad.CumSumInplace(5); err == nil {
		t.Fatal("cumsum_ dim oob: want error")
	}
	if _, err := bad.CumProdInplace(-5); err == nil {
		t.Fatal("cumprod_ dim oob: want error")
	}
}

// TestW58LerpVariants：lerp 变体钉值（torch 2.12.1 f64 探针：lerp(s,e,0.25)
// 标量 = [0.25,12.5]；lerp_ 张量权重 0.75 = [0.75,17.5]；语义
// start+(end−start)·w；梯度探针 dstart=0.75, dend=0.25）。
func TestW58LerpVariants(t *testing.T) {
	s := ipNew(t, []float64{0, 10}, 2)
	e := ipNew(t, []float64{1, 20}, 2)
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
	s1 := ipNew(t, []float64{0, 10}, 2)
	if rr, err := s1.LerpSInplace(e, 0.25); err != nil || rr != s1 {
		t.Fatalf("lerp_ S: %v", err)
	}
	ipWant(t, s1.Data(), []float64{0.25, 12.5}, 1e-12, "lerp_.Scalar")
	// in-place 张量权重。
	s2 := ipNew(t, []float64{0, 10}, 2)
	w := scalarTensor(0.75)
	if _, err := s2.LerpInplace(e, w); err != nil {
		t.Fatalf("lerp_ T: %v", err)
	}
	ipWant(t, s2.Data(), []float64{0.75, 17.5}, 1e-12, "lerp_.Tensor")
	// 广播保形失败：end 2 元素广播不成 [2] start? end 更大不保形。
	big := ipNew(t, []float64{1, 2, 3, 4}, 2, 2)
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

// TestW58ExponentialInplace：exponential_ 统计断言（Exp(λ)：均值 1/λ、
// std 1/λ、非负；torch 探钉 lam=-1/0 报错文案）；float-only 校验。
func TestW58ExponentialInplace(t *testing.T) {
	Seed(3)
	x, _ := Zeros[float64](200000)
	if _, err := x.ExponentialInplace(2.0); err != nil {
		t.Fatalf("exponential_: %v", err)
	}
	var sum, sum2 float64
	for _, v := range x.Data() {
		if v < 0 {
			t.Fatalf("exponential_ negative: %v", v)
		}
		sum += v
		sum2 += v * v
	}
	n := float64(len(x.Data()))
	mean := sum / n
	std := math.Sqrt(sum2/n - mean*mean)
	if math.Abs(mean-0.5) > 0.01 || math.Abs(std-0.5) > 0.01 {
		t.Fatalf("exponential_(λ=2): mean %v std %v, want ~0.5", mean, std)
	}
	// λ 校验（torch 文案钉）。
	if _, err := x.ExponentialInplace(0); err == nil {
		t.Fatal("lam=0: want error")
	} else if !strings.Contains(err.Error(), "lambda") {
		t.Fatalf("lam=0 msg: %v", err)
	}
	if _, err := x.ExponentialInplace(-1); err == nil {
		t.Fatal("lam<0: want error")
	}
	// float-only（torch uniform_ 同族文案）。
	ii, _ := New([]int64{1, 2}, 2)
	if _, err := ii.ExponentialInplace(1); err == nil {
		t.Fatal("exponential_ int: want error")
	}
	// 返回 self。
	r, err := x.ExponentialInplace(1)
	if err != nil || r != x {
		t.Fatalf("self: %v", err)
	}
}

// TestW58DropoutInplace：dropout_ 语义（eval 恒等返回 self；train p=1 全零、
// p=0 恒等；train 值域 ⊆ {0, scale·x}；p 越界报错 torch 文案）。
func TestW58DropoutInplace(t *testing.T) {
	in := []float64{1, 2, 3, 4}
	x := ipNew(t, in, 4)
	if r, err := x.DropoutInplace(0.5, false); err != nil || r != x {
		t.Fatalf("eval: %v", err)
	}
	ipWant(t, x.Data(), in, 0, "eval identity")
	Seed(5)
	y := ipNew(t, in, 4)
	if _, err := y.DropoutInplace(0, true); err != nil {
		t.Fatalf("p=0: %v", err)
	}
	ipWant(t, y.Data(), in, 0, "p=0 identity")
	z := ipNew(t, in, 4)
	if _, err := z.DropoutInplace(1, true); err != nil {
		t.Fatalf("p=1: %v", err)
	}
	ipWant(t, z.Data(), make([]float64, 4), 0, "p=1 zeros")
	Seed(5)
	w2, _ := Zeros[float64](1024)
	if _, err := w2.DropoutInplace(0.4, true); err != nil {
		t.Fatalf("train: %v", err)
	}
	for _, v := range w2.Data() {
		if v != 0 && math.Abs(v-1/(1-0.4)) > 1e-12 {
			t.Fatalf("dropout_ value %v not in {0, %.6f}", v, 1/0.6)
		}
	}
	// p 越界（torch 文案钉）。
	if _, err := ipNew(t, in, 4).DropoutInplace(1.5, true); err == nil {
		t.Fatal("p>1: want error")
	}
	if _, err := ipNew(t, in, 4).DropoutInplace(-0.1, true); err == nil {
		t.Fatal("p<0: want error")
	}
}

// TestW58FeatureDropoutInplace：feature_dropout_ 通道语义（整 (n,c) 平面
// 一致置零/放大；eval 恒等；rank<2 报错 torch 文案；p 越界报错）。
func TestW58FeatureDropoutInplace(t *testing.T) {
	x, _ := Ones[float64](2, 3, 2, 2)
	orig := append([]float64(nil), x.Data()...)
	if r, err := x.FeatureDropoutInplace(0.5, false); err != nil || r != x {
		t.Fatalf("eval: %v", err)
	}
	ipWant(t, x.Data(), orig, 0, "eval identity")
	Seed(9)
	y, _ := Ones[float64](2, 3, 2, 2)
	if _, err := y.FeatureDropoutInplace(0.5, true); err != nil {
		t.Fatalf("train: %v", err)
	}
	// 每个平面 (n,c) 内部值必须一致，且 ∈ {0, 2}（scale=1/(1−0.5)）。
	plane := 4
	for pi := 0; pi < 6; pi++ {
		v0 := y.Data()[pi*plane]
		if v0 != 0 && v0 != 2 {
			t.Fatalf("plane %d head value %v invalid", pi, v0)
		}
		for j := 1; j < plane; j++ {
			if y.Data()[pi*plane+j] != v0 {
				t.Fatalf("plane %d not uniform: %v vs %v", pi, y.Data()[pi*plane+j], v0)
			}
		}
	}
	if _, err := ipNew(t, []float64{1, 2}, 2).FeatureDropoutInplace(0.5, true); err == nil || !strings.Contains(err.Error(), "2 dimensions") {
		t.Fatalf("rank1: want rank error, got %v", err)
	}
	yy, _ := Ones[float64](2, 2)
	if _, err := yy.FeatureDropoutInplace(1.5, true); err == nil {
		t.Fatal("p>1: want error")
	}
}

// TestW58FeatureAlphaDropoutInplace：feature_alpha_dropout_ 通道语义（整
// 平面置换为 scale·α′+shift 饱和值或过仿射；eval 恒等；rank<2 / p 越界报错）。
func TestW58FeatureAlphaDropoutInplace(t *testing.T) {
	in := []float64{1, -1, 2, 0, -2, 3, 0.5, 4}
	x, _ := New(append([]float64(nil), in...), 2, 2, 2)
	orig := append([]float64(nil), x.Data()...)
	if r, err := x.FeatureAlphaDropoutInplace(0.25, false); err != nil || r != x {
		t.Fatalf("eval: %v", err)
	}
	ipWant(t, x.Data(), orig, 0, "eval identity")
	Seed(13)
	y, _ := New(append([]float64(nil), in...), 2, 2, 2)
	if _, err := y.FeatureAlphaDropoutInplace(0.25, true); err != nil {
		t.Fatalf("train: %v", err)
	}
	ap := -1.7580993408473766 // α′ = −λ·α（alphaDropoutTransform 的返回值已是乘积）
	scale, shift := 0.8672579238579332, 0.3811813960698242
	dropVal := scale*ap + shift
	plane := 2
	for pi := 0; pi < 4; pi++ {
		v0 := y.Data()[pi*plane]
		isDrop := math.Abs(v0-dropVal) < 1e-12
		isKeep := math.Abs(v0-scale*in[pi*plane]-shift) < 1e-12
		if !isDrop && !isKeep {
			t.Fatalf("plane %d value %v neither kept nor dropped", pi, v0)
		}
		for j := 0; j < plane; j++ {
			v := y.Data()[pi*plane+j]
			if isDrop && math.Abs(v-dropVal) > 1e-12 {
				t.Fatalf("drop plane %d mixed: %v", pi, v)
			}
			if isKeep && math.Abs(v-scale*in[pi*plane+j]-shift) > 1e-12 {
				t.Fatalf("keep plane %d mixed: %v", pi, v)
			}
		}
	}
	if _, err := ipNew(t, []float64{1, 2}, 2).FeatureAlphaDropoutInplace(0.5, true); err == nil || !strings.Contains(err.Error(), "2 dimensions") {
		t.Fatalf("rank1: want rank error, got %v", err)
	}
	zz, _ := Ones[float64](2, 2)
	if _, err := zz.FeatureAlphaDropoutInplace(1.0, true); err == nil {
		t.Fatal("p>=1: want error")
	}
}

// --- activations_misc.go：Dropout/FeatureDropout 函数态 + SmoothL1Loss base ---

// TestW58FunctionalDropout：Dropout 函数态（train 值域 ⊆ {0, scale·x}、掩码
// 进图 backward 幸存位 ×1/(1−p)（torch dropout grad 探针）；eval 恒等返回
// self；p 越界报错）；FeatureDropout 平面一致性 + rank≥2。
func TestW58FunctionalDropout(t *testing.T) {
	in := []float64{1, 2, 3, 4}
	// eval 恒等（torch F.dropout(training=False) 原样返回）。
	x, _ := New(append([]float64(nil), in...), 4)
	ev, err := x.Dropout(0.5, false)
	if err != nil || ev != x {
		t.Fatalf("eval: %v", err)
	}
	ipWant(t, x.Data(), in, 0, "eval identity")
	// train p=0 恒等、p=1 全零。
	z0, _ := New(append([]float64(nil), in...), 4)
	if r, err := z0.Dropout(0, true); err != nil || r != z0 {
		t.Fatalf("p=0: %v self=%v", err, r == z0)
	}
	ipWant(t, z0.Data(), in, 0, "p=0 identity")
	z1, _ := New(append([]float64(nil), in...), 4)
	z1o, err := z1.Dropout(1, true)
	if err != nil {
		t.Fatalf("p=1: %v", err)
	}
	ipWant(t, z1o.Data(), make([]float64, 4), 0, "p=1 zeros")
	// train 值域。
	Seed(21)
	y, _ := New(make([]float64, 256), 256)
	for i := range 256 {
		y.writeFlat(i, 1)
	}
	yo, err := y.Dropout(0.4, true)
	if err != nil {
		t.Fatalf("train: %v", err)
	}
	for _, v := range yo.Data() {
		if v != 0 && math.Abs(v-1/0.6) > 1e-12 {
			t.Fatalf("dropout value %v invalid", v)
		}
	}
	// 掩码进图：幸存位置梯度 ×1/(1−p)（torch dropout backward 探针）。
	Seed(21)
	g := fdLeafT([]float64{1, 2, 3, 4}, 4)
	out, err := g.Dropout(0.5, true)
	if err != nil {
		t.Fatalf("graph fwd: %v", err)
	}
	if out.impl.gradFn == nil {
		t.Fatal("dropout train must build graph")
	}
	seed, _ := Ones[float64](4)
	if err := out.Backward(seed); err != nil {
		t.Fatalf("backward: %v", err)
	}
	want := map[float64]bool{0: true, 2: true} // 幸存位 grad=2
	for _, gv := range g.Grad().Data() {
		if !want[gv] {
			t.Fatalf("dropout grad %v not in {0,2}", gv)
		}
	}
	// p 越界。
	if _, err := x.Dropout(1.5, true); err == nil {
		t.Fatal("p>1: want error")
	}
	if _, err := x.Dropout(-0.1, true); err == nil {
		t.Fatal("p<0: want error")
	}
	// FeatureDropout：平面一致 + rank≥2。
	fx, _ := New([]float64{1, 2}, 2)
	if _, err := fx.FeatureDropout(0.5, true); err == nil || !strings.Contains(err.Error(), "2 dimensions") {
		t.Fatalf("rank1: want rank error, got %v", err)
	}
	Seed(31)
	fy, _ := New([]float64{1, 1, 1, 1, 1, 1, 1, 1}, 2, 2, 2)
	fyo, err := fy.FeatureDropout(0.5, true)
	if err != nil {
		t.Fatalf("fd train: %v", err)
	}
	for pi := 0; pi < 4; pi++ {
		v0 := fyo.Data()[pi*2]
		if v0 != 0 && v0 != 2 {
			t.Fatalf("fd plane %d value %v", pi, v0)
		}
		if fyo.Data()[pi*2+1] != v0 {
			t.Fatalf("fd plane %d not uniform", pi)
		}
	}
	// 函数形态 FeatureDropout（eval，out-of-place 原样返回）。
	fr, err := FeatureDropout(fy, 0, true)
	if err != nil {
		t.Fatalf("FeatureDropout func: %v", err)
	}
	ipWant(t, fr.Data(), []float64{1, 1, 1, 1, 1, 1, 1, 1}, 0, "fd p=0")
	// 函数形态 Dropout（p=0 eval 恒等原样返回）。
	dr, err := z1.Dropout(0, false)
	if err != nil {
		t.Fatalf("Dropout func: %v", err)
	}
	ipWant(t, dr.Data(), []float64{1, 2, 3, 4}, 0, "Dropout func p=0 identity")
}

// TestW58SmoothL1LossBase：根包 SmoothL1Loss 钉值（torch 2.12.1 f32 探针：
// inp=[0.1,1,2], tgt=0：β=1 none=[0.005,0.5,1.5]、β=0.5 none=[0.01,0.75,1.75]；
// β=1 mean=0.6683333516120911 grad=[0.03333334,1/3,1/3]；β<0 报错文案）。
func TestW58SmoothL1LossBase(t *testing.T) {
	in, _ := New([]float64{0.1, 1, 2}, 3)
	tg, _ := New([]float64{0, 0, 0}, 3)
	l1, err := SmoothL1Loss(in, tg, 1.0, ReduceNone)
	if err != nil {
		t.Fatalf("sl1: %v", err)
	}
	ipWant(t, l1.Data(), []float64{0.005000000353902578, 0.5, 1.5}, 1e-9, "sl1 b=1 none")
	l2, err := SmoothL1Loss(in, tg, 0.5, ReduceNone)
	if err != nil {
		t.Fatalf("sl1 b=0.5: %v", err)
	}
	ipWant(t, l2.Data(), []float64{0.010000000707805157, 0.75, 1.75}, 1e-9, "sl1 b=0.5 none")
	lm, err := SmoothL1Loss(in, tg, 1.0, ReduceMean)
	if err != nil {
		t.Fatalf("sl1 mean: %v", err)
	}
	if got := lm.impl.data[0]; math.Abs(got-0.6683333333333333) > 1e-9 {
		t.Fatalf("sl1 mean: %v != 0.6683333...", got)
	}
	// β=0 → L1。
	l0, err := SmoothL1Loss(in, tg, 0, ReduceSum)
	if err != nil {
		t.Fatalf("sl1 b=0: %v", err)
	}
	if got := l0.impl.data[0]; math.Abs(got-3.1) > 1e-12 {
		t.Fatalf("sl1 b=0 sum: %v != 3.1", got)
	}
	// 梯度（torch 探针 β=1 mean grad=[0.03333334,1/3,1/3]；target grad=0）。
	gi := fdLeafT([]float64{0.1, 1, 2}, 3)
	gt := fdLeafT([]float64{0, 0, 0}, 3)
	lg, err := SmoothL1Loss(gi, gt, 1.0, ReduceMean)
	if err != nil {
		t.Fatalf("sl1 graph: %v", err)
	}
	seed, _ := Ones[float64]()
	if err := lg.Backward(seed); err != nil {
		t.Fatalf("sl1 bwd: %v", err)
	}
	// mean 图路径：seed → Mean 节点除 numel → 局部导数 d/beta（0.1/3/3）。
	ipWant(t, gi.Grad().Data(), []float64{1.0 / 30, 1.0 / 3, 1.0 / 3}, 1e-12, "sl1 grad")
	ipWant(t, gt.Grad().Data(), []float64{-1.0 / 30, -1.0 / 3, -1.0 / 3}, 1e-12, "sl1 tgt grad")
	// none 路径局部导数（无 reduction 除法）：d/beta。
	ni := fdLeafT([]float64{0.1, 1, 2}, 3)
	nt, _ := New([]float64{0, 0, 0}, 3)
	ln, err := SmoothL1Loss(ni, nt, 1.0, ReduceNone)
	if err != nil {
		t.Fatalf("sl1 none: %v", err)
	}
	ns, _ := Ones[float64](3)
	if err := ln.Backward(ns); err != nil {
		t.Fatalf("sl1 none bwd: %v", err)
	}
	ipWant(t, ni.Grad().Data(), []float64{0.1, 1, 1}, 1e-12, "sl1 none grad")
	runFDAll(t, "smooth_l1", []*Tensor[float64]{fdLeafT([]float64{0.1, 1, 2}, 3), fdLeafT([]float64{0, 0, 0}, 3)},
		func(ls []*Tensor[float64]) (*Tensor[float64], error) {
			return SmoothL1Loss(ls[0], ls[1], 0.5, ReduceMean)
		})
	// 错误路径：β<0（torch 文案）、shape 不匹配。
	if _, err := SmoothL1Loss(in, tg, -1, ReduceMean); err == nil || !strings.Contains(err.Error(), "negative") {
		t.Fatalf("beta<0: got %v", err)
	}
	t3, _ := New([]float64{0, 0, 0, 0}, 4)
	if _, err := SmoothL1Loss(in, t3, 1, ReduceMean); err == nil {
		t.Fatal("shape mismatch: want error")
	}
	// 方法形态。
	m, err := in.SmoothL1Loss(tg, 1.0, ReduceNone)
	if err != nil {
		t.Fatalf("method: %v", err)
	}
	ipWant(t, m.Data(), []float64{0.005000000353902578, 0.5, 1.5}, 1e-9, "sl1 method")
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
			x := ipNew(t, append([]float64(nil), tc.in...), len(tc.in))
			r, err := tc.run(x)
			if err != nil || r != x {
				t.Fatalf("%s: err %v self %v", tc.name, err, r == x)
			}
			ipWant(t, x.Data(), tc.want, 0, tc.name)
		})
	}
	// Tensor 形态补全：ne_/lt_（torch: ne_ [0,1]、lt_ [1,0]）。
	ne := ipNew(t, []float64{1, 3}, 2)
	other := ipNew(t, []float64{1, 2}, 2)
	if _, err := ne.NeInplace(other); err != nil || !slices.Equal(ne.Data(), []float64{0, 1}) {
		t.Fatalf("ne_ pin [0,1]: %v %v", ne.Data(), err)
	}
	lt := ipNew(t, []float64{1, 3}, 2)
	if _, err := lt.LtInplace(ipNew(t, []float64{2, 2}, 2)); err != nil || !slices.Equal(lt.Data(), []float64{1, 0}) {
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
	sh := ipNew(t, []float64{1}, 1)
	big := ipNew(t, []float64{2, 3}, 2)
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

func TestInplaceMathShellsW64(t *testing.T) {
	// heaviside_（torch: [0,1,-1] heaviside_ [7,2,3] → [7,1,0]）。
	h := ipNew(t, []float64{0, 1, -1}, 3)
	v := ipNew(t, []float64{7, 2, 3}, 3)
	ret, err := h.HeavisideInplace(v)
	if err != nil || ret != h {
		t.Fatalf("heaviside_: err %v self %v", err, ret == h)
	}
	ipWant(t, h.Data(), []float64{7, 1, 0}, 0, "heaviside_")
	// int64（torch: [0,1,-1] heaviside_ [5,2,3] → [5,1,0]）。
	hi, _ := New([]int64{0, 1, -1}, 3)
	vi, _ := New([]int64{5, 2, 3}, 3)
	if _, err := hi.HeavisideInplace(vi); err != nil || !slices.Equal(hi.Data(), []int64{5, 1, 0}) {
		t.Fatalf("heaviside_ int pin [5,1,0]: %v %v", hi.Data(), err)
	}
	// deg2rad_（torch: [180,90] → [π/2·2, π/2] f64 逐位）。
	d := ipNew(t, []float64{180, 90}, 2)
	if _, err := d.Deg2RadInplace(); err != nil {
		t.Fatalf("deg2rad_: %v", err)
	}
	ipWant(t, d.Data(), []float64{math.Pi, math.Pi / 2}, 1e-12, "deg2rad_")
	// i0_（torch: [1,2] → [1.2660658777520082, 2.279585302336067]；本仓库
	// i0Poly 近似在 1e-7 相对误差内与 torch 一致——特殊函数近似精度，见
	// special.go 探针注释）。
	i0 := ipNew(t, []float64{1, 2}, 2)
	if _, err := i0.I0Inplace(); err != nil {
		t.Fatalf("i0_: %v", err)
	}
	ipWant(t, i0.Data(), []float64{1.2660658777520082, 2.279585302336067}, 1e-6, "i0_")
	// nan_to_num_ 默认值（f64: nan→0、±inf→±MaxFloat64；torch 探针一致）。
	n := ipNew(t, []float64{math.NaN(), math.Inf(1), math.Inf(-1), 1}, 4)
	nan, pos, neg := 0.0, 5.0, -5.0
	if _, err := n.NanToNumInplace(&nan, &pos, &neg); err != nil {
		t.Fatalf("nan_to_num_: %v", err)
	}
	ipWant(t, n.Data(), []float64{0, 5, -5, 1}, 0, "nan_to_num_ args")
	n2 := ipNew(t, []float64{math.NaN(), math.Inf(1), math.Inf(-1), 1}, 4)
	if _, err := n2.NanToNumInplace(nil, nil, nil); err != nil {
		t.Fatalf("nan_to_num_ default: %v", err)
	}
	ipWant(t, n2.Data(), []float64{0, math.MaxFloat64, -math.MaxFloat64, 1}, 0, "nan_to_num_ default")
	// int64 no-op（torch 探针：int nan_to_num_ 原样）。
	ni, _ := New([]int64{1, 2}, 2)
	if _, err := ni.NanToNumInplace(nil, nil, nil); err != nil || !slices.Equal(ni.Data(), []int64{1, 2}) {
		t.Fatalf("nan_to_num_ int no-op: %v %v", ni.Data(), err)
	}
	// FD：deg2rad_ 的 out-of-place 内核梯度 π/180 已有 FD 覆盖（unary_math.go
	// 探针），in-place 写值不建图——只补 i0_ 的图守卫。
	g := fdLeafT([]float64{1, 2}, 2)
	if _, err := g.I0Inplace(); err == nil {
		t.Fatal("i0_ on grad-tracked tensor must error")
	}
	// 缩形报错（heaviside_ 广播 [1]→[3] 合法、[3] self 搭 [2] other 报错）。
	h2 := ipNew(t, []float64{0, 0, 0}, 3)
	v1 := ipNew(t, []float64{7}, 1)
	if _, err := h2.HeavisideInplace(v1); err != nil {
		t.Fatalf("heaviside_ broadcast [1]→[3]: %v", err)
	}
	ipWant(t, h2.Data(), []float64{7, 7, 7}, 0, "heaviside_ bcast")
	h3 := ipNew(t, []float64{0, 0, 0}, 3)
	v2 := ipNew(t, []float64{7, 8}, 2)
	if _, err := h3.HeavisideInplace(v2); err == nil {
		t.Fatal("heaviside_ shrink must error")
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
