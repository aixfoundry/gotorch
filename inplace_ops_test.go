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
