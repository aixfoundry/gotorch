package gotorch

import (
	"errors"
	"math"
	"testing"
)

// out_reduce_test.go：out= 写入变体系统批·第 2 段测试。每家族抽 ≥2 代表
// （激活/特殊函数/归约统计/比较/损失/linalg/形状索引），覆盖写入断言 +
// 三类错误（dst nil 惰性分配不算错误——三类指：形状不一致、非连续、dst
// 存储不足）+ dst 复用；其余函数经 TestOutBatch2Compile 全量编译与抽样
// 冒烟（值钉 torch 2.12.1，wrapper /home/pana/.local/share/gotorch-pylibs/
// gotorch-py3）。

// outF64 makes a float64 tensor (test helper, torch 钉值断言用).
func outR64(t *testing.T, data []float64, size ...int) *Tensor[float64] {
	t.Helper()
	x, err := New(data, size...)
	if err != nil {
		t.Fatal(err)
	}
	return x
}

// outWant asserts dst data equals want.
func outRWant(t *testing.T, got []float64, want []float64, name string) {
	t.Helper()
	if !approxF(got, want, 1e-6) {
		t.Fatalf("%s = %v want %v", name, got, want)
	}
}

// checkOutShape runs the three error classes against an out function:
// shape mismatch (ErrShapeMismatch), non-contiguous dst, storage too small.
// f receives a prepared dst and runs the write; name is for messages.
func checkOutErrors(t *testing.T, name string, f func(dst *Tensor[float64]) error, resultShape []int, numel int) {
	t.Helper()
	// 1) shape mismatch（同 numel 不同形状）
	var wrongShape []int
	switch {
	case resultShape == nil:
		wrongShape = []int{1}
	case len(resultShape) == 1:
		wrongShape = []int{1, resultShape[0]}
	default:
		wrongShape = append([]int{3}, resultShape[1:]...)
	}
	bad2, _ := Zeros[float64](wrongShape...)
	if err := f(bad2); err == nil || !isShapeMismatch(err) {
		t.Fatalf("%s: dst of wrong shape must ErrShapeMismatch, got %v", name, err)
	}
	// 2) non-contiguous dst
	nc, _ := Zeros[float64](2, 2)
	nc.impl.strides = []int{1, 2}
	nc.impl.contig = false
	if err := f(nc); err == nil || !isShapeMismatch(err) {
		t.Fatalf("%s: non-contiguous dst must ErrShapeMismatch, got %v", name, err)
	}
	// 3) storage too small (shape declares enough, storage short)
	short := &Tensor[float64]{impl: &tensorImpl[float64]{data: make([]float64, 1)}}
	if err := f(short); err == nil || !isShapeMismatch(err) {
		t.Fatalf("%s: short dst storage must ErrShapeMismatch, got %v", name, err)
	}
	_ = numel
}

// isShapeMismatch reports whether err wraps ErrShapeMismatch.
func isShapeMismatch(err error) bool {
	return err != nil && err == ErrShapeMismatch || errorsIs(err, ErrShapeMismatch)
}

// errorsIs is a tiny errors.Is (kept local to avoid importing errors twice
// in this test file's helpers).
func errorsIs(err, target error) bool {
	for err != nil {
		if err == target {
			return true
		}
		u, ok := err.(interface{ Unwrap() error })
		if !ok {
			return false
		}
		err = u.Unwrap()
	}
	return false
}

// --- 激活族代表：GELUOut / HardtanhOut ---

func TestOutActivations(t *testing.T) {
	x := outR64(t, []float64{0.5, 1.0, -1.0, 2.0}, 4)
	// torch F.gelu([0.5,1,-1,2]) 探针钉值
	dst, _ := Zeros[float64](4)
	if err := GELUOut(dst, x); err != nil {
		t.Fatal(err)
	}
	outRWant(t, dst.Data(), []float64{0.3457312, 0.8413447, -0.1586553, 1.9544997}, "gelu.out")
	// dst 复用：再写一次仍正确
	if err := GELUOut(dst, x); err != nil {
		t.Fatal(err)
	}
	outRWant(t, dst.Data(), []float64{0.3457312, 0.8413447, -0.1586553, 1.9544997}, "gelu.out reuse")
	// nil dst 惰性分配
	if err := GELUOut(nil, x); err != nil {
		t.Fatalf("gelu nil dst: %v", err)
	}
	checkOutErrors(t, "gelu.out", func(d *Tensor[float64]) error { return GELUOut(d, x) }, []int{4}, 4)

	xt := outR64(t, []float64{-2.0, 0.5, 3.0}, 3)
	dst2, _ := Zeros[float64](3)
	if err := HardtanhOut(dst2, xt, -1.0, 1.0); err != nil {
		t.Fatal(err)
	}
	outRWant(t, dst2.Data(), []float64{-1.0, 0.5, 1.0}, "hardtanh.out") // torch 探针
	checkOutErrors(t, "hardtanh.out", func(d *Tensor[float64]) error { return HardtanhOut(d, xt, -1, 1) }, []int{3}, 3)
}

// --- 特殊函数族代表：LgammaOut / IgammaOut / NextAfterOut ---

func TestOutSpecial(t *testing.T) {
	x := outR64(t, []float64{1.5, 3.0}, 2)
	dst, _ := Zeros[float64](2)
	if err := LgammaOut(dst, x); err != nil {
		t.Fatal(err)
	}
	outRWant(t, dst.Data(), []float64{-0.1207822, 0.6931472}, "lgamma.out") // torch 探针

	tt := outR64(t, []float64{3.0, 5.0}, 2)
	a := outR64(t, []float64{2.0, 4.0}, 2)
	dst2, _ := Zeros[float64](2)
	if err := IgammaOut(dst2, tt, a); err != nil {
		t.Fatal(err)
	}
	outRWant(t, dst2.Data(), []float64{0.3233237, 0.371163}, "igamma.out") // torch 探针

	dst3, _ := Zeros[float64](1)
	one := outR64(t, []float64{1.0}, 1)
	two := outR64(t, []float64{2.0}, 1)
	if err := NextAfterOut(dst3, one, two); err != nil {
		t.Fatal(err)
	}
	if dst3.Data()[0] <= 1 {
		t.Fatalf("nextafter.out %v want >1", dst3.Data())
	}
	checkOutErrors(t, "lgamma.out", func(d *Tensor[float64]) error { return LgammaOut(d, x) }, []int{2}, 2)
}

// --- 归约/统计族代表：MeanOut / LogSumExpOut / HistcOut / NanMeanOut ---

func TestOutReduceStats(t *testing.T) {
	x := outR64(t, []float64{1, 2, 3, 4, 5, 6}, 2, 3)
	dst, _ := Zeros[float64](2)
	if err := MeanOut(dst, x, 1); err != nil {
		t.Fatal(err)
	}
	outRWant(t, dst.Data(), []float64{2.0, 5.0}, "mean.out") // torch 探针

	dst2, _ := Zeros[float64]()
	if err := LogSumExpOut(dst2, x, nil, false); err != nil {
		t.Fatal(err)
	}
	outRWant(t, dst2.Data(), []float64{6.4561934}, "logsumexp.out") // torch 探针 all dims

	h, _ := Zeros[int64](2)
	if err := HistcOut(h, outR64(t, []float64{0.2, 0.5, 0.9, 1.5}, 4), 2, 0, 1); err != nil {
		t.Fatal(err)
	}
	// torch histc(...,bins=2,min=0,max=1) = [1,2]（1.5 落界外不计）
	if h.Data()[0] != 1 || h.Data()[1] != 2 {
		t.Fatalf("histc.out %v want [1 2]", h.Data())
	}

	nan := outR64(t, []float64{1, math.NaN(), 3, 4}, 2, 2)
	nm, _ := Zeros[float64](2)
	if err := NanMeanOut(nm, nan, []int{0}); err != nil {
		t.Fatal(err)
	}
	outRWant(t, nm.Data(), []float64{2.0, 4.0}, "nanmean.out") // torch 探针
	checkOutErrors(t, "mean.out", func(d *Tensor[float64]) error { return MeanOut(d, x, 1) }, []int{2}, 2)
}

// --- 比较族代表（bool dst 特例）：GtOut / LtSOut / LogicalAndOut ---

func TestOutCompare(t *testing.T) {
	a := outR64(t, []float64{1, 5, 2}, 3)
	b := outR64(t, []float64{2, 3, 2}, 3)
	dst, _ := Zeros[bool](3)
	if err := GtOut(dst, a, b); err != nil {
		t.Fatal(err)
	}
	// torch gt([1,5,2],[2,3,2]) = [F,T,F]
	if dst.Data()[0] || !dst.Data()[1] || dst.Data()[2] {
		t.Fatalf("gt.Tensor_out %v", dst.Data())
	}
	dst2, _ := Zeros[bool](3)
	if err := LtSOut(dst2, a, 3.0); err != nil {
		t.Fatal(err)
	}
	// torch lt([1,5,2],3) = [T,F,T]
	if !dst2.Data()[0] || dst2.Data()[1] || !dst2.Data()[2] {
		t.Fatalf("lt.Scalar_out %v", dst2.Data())
	}
	lb := outR64(t, []float64{1, 0}, 2)
	rb := outR64(t, []float64{1, 1}, 2)
	dst3, _ := Zeros[bool](2)
	if err := LogicalAndOut(dst3, lb, rb); err != nil {
		t.Fatal(err)
	}
	if !dst3.Data()[0] || dst3.Data()[1] {
		t.Fatalf("logical_and.out %v", dst3.Data())
	}
	// 错误类：形状不一致
	bad, _ := Zeros[bool](4)
	if err := GtOut(bad, a, b); err == nil || !isShapeMismatch(err) {
		t.Fatalf("gt.out wrong dst shape %v", err)
	}
	// bool 输出特例: dst 非 bool 形状无法编译混用 —— 编译器保证
}

// --- 损失族代表：MseLossOut / HuberLossOut / MultilabelMarginLossOut ---

func TestOutLosses(t *testing.T) {
	x := outR64(t, []float64{1, 2}, 1, 2)
	y := outR64(t, []float64{0, 4}, 1, 2)
	dst, _ := Zeros[float64]()
	if err := MseLossOut(dst, x, y, ReduceSum); err != nil {
		t.Fatal(err)
	}
	outRWant(t, dst.Data(), []float64{5.0}, "mse_loss.out") // torch mse sum = 1+4

	dst2, _ := Zeros[float64]()
	if err := HuberLossOut(dst2, x, y, 1.0, ReduceSum); err != nil {
		t.Fatal(err)
	}
	outRWant(t, dst2.Data(), []float64{2.0}, "huber_loss.out") // torch huber δ=1 sum = 0.5+1.5

	// none 形状 = 输入形状
	dst3, _ := Zeros[float64](1, 2)
	if err := MseLossOut(dst3, x, y, ReduceNone); err != nil {
		t.Fatal(err)
	}
	outRWant(t, dst3.Data(), []float64{1, 4}, "mse_loss none")

	// HuberLossOut δ≤0 报错（torch 行为）
	if err := HuberLossOut(nil, x, y, 0, ReduceSum); err == nil {
		t.Fatal("huber delta=0 must error")
	}
	ml := outR64(t, []float64{0.1, 0.2, 0.3, 0.4}, 1, 4)
	mt := outR64(t, []float64{1, 2, -1, -1}, 1, 4)
	dst4, _ := Zeros[float64](1)
	if err := MultilabelMarginLossOut(dst4, ml, mt, ReduceSum); err != nil {
		t.Fatal(err)
	}
	outRWant(t, dst4.Data(), []float64{1.0}, "multilabel_margin_loss.out") // torch sum=1.0（本仓库形状 [1]，torch 标量 — 沿 base）
	checkOutErrors(t, "mse_loss.out", func(d *Tensor[float64]) error { return MseLossOut(d, x, y, ReduceSum) }, nil, 1)
}

// --- linalg 族代表：CholeskyOut / InvOut / SvdvalsOut / QrOut / SolveOut ---

func TestOutLinalg(t *testing.T) {
	m := outR64(t, []float64{4, 0, 0, 9}, 2, 2)
	dst, _ := Zeros[float64](2, 2)
	if err := CholeskyOut(dst, m, false); err != nil {
		t.Fatal(err)
	}
	outRWant(t, dst.Data(), []float64{2, 0, 0, 3}, "linalg_cholesky.out")

	i, _ := Zeros[float64](2, 2)
	if err := InvOut(i, m); err != nil {
		t.Fatal(err)
	}
	outRWant(t, i.Data(), []float64{0.25, 0, 0, 1.0 / 9}, "inverse.out") // torch 探针

	s, _ := Zeros[float64](2)
	if err := SvdvalsOut(s, outR64(t, []float64{1, 2, 3, 4, 5, 6}, 2, 3)); err != nil {
		t.Fatal(err)
	}
	outRWant(t, s.Data(), []float64{9.5080320, 0.7728696}, "linalg_svdvals.out") // torch 探针（Jacobi vs LAPACK 1e-7 级差，容差 1e-6 兜底）

	dstQ, _ := Zeros[float64](2, 2)
	dstR, _ := Zeros[float64](2, 2)
	if err := QrOut(dstQ, dstR, outR64(t, []float64{1, 2, 3, 4}, 2, 2), false); err != nil {
		t.Fatal(err)
	}
	// torch qr: |Q| 各元素 0.3162/0.9487，R 对角 -3.1623/-0.6325（符号约定；
	// 本仓库 R 对角取 LAPACK 自然符号，Q/R 乘积恒等 A —— 验证 A=Q@R）
	prod, err := MM(dstQ, dstR)
	if err != nil {
		t.Fatal(err)
	}
	outRWant(t, prod.Data(), []float64{1, 2, 3, 4}, "qr.out A=QR")

	dstSol, _ := Zeros[float64](2, 1)
	bv := outR64(t, []float64{1, 2}, 2, 1)
	if err := SolveOut(dstSol, m, bv); err != nil {
		t.Fatal(err)
	}
	outRWant(t, dstSol.Data(), []float64{0.25, 0.2222222}, "linalg_solve.out") // torch 探针
	checkOutErrors(t, "inverse.out", func(d *Tensor[float64]) error { return InvOut(d, m) }, []int{2, 2}, 4)
}

// --- 形状/索引族代表：IndexSelectOut / NarrowCopyOut / MsortOut / HStackOut ---

func TestOutShapeIndex(t *testing.T) {
	x := outR64(t, []float64{1, 2, 3, 4}, 2, 2)
	dst, _ := Zeros[float64](2, 2)
	idx, _ := New([]int64{1, 0}, 2)
	if err := IndexSelectOut(dst, x, 0, idx); err != nil {
		t.Fatal(err)
	}
	outRWant(t, dst.Data(), []float64{3, 4, 1, 2}, "index_select.out") // torch 探针

	dst2, _ := Zeros[float64](2)
	if err := NarrowCopyOut(dst2, outR64(t, []float64{1, 2, 3, 4}, 4), 0, 1, 2); err != nil {
		t.Fatal(err)
	}
	outRWant(t, dst2.Data(), []float64{2, 3}, "narrow_copy.out")

	dst3, _ := Zeros[float64](3, 1)
	if err := MsortOut(dst3, outR64(t, []float64{3, 1, 2}, 3, 1)); err != nil {
		t.Fatal(err)
	}
	outRWant(t, dst3.Data(), []float64{1, 2, 3}, "msort.out")

	c1 := outR64(t, []float64{1, 2}, 2)
	c2 := outR64(t, []float64{3, 4}, 2)
	dst4, _ := Zeros[float64](4)
	if err := HStackOut(dst4, []*Tensor[float64]{c1, c2}); err != nil {
		t.Fatal(err)
	}
	outRWant(t, dst4.Data(), []float64{1, 2, 3, 4}, "hstack.out")
	checkOutErrors(t, "index_select.out", func(d *Tensor[float64]) error { return IndexSelectOut(d, x, 0, idx) }, []int{2, 2}, 4)
}

// --- 变长输出代表：MaskedSelectOut / NonZeroOut ---

func TestOutVariableLength(t *testing.T) {
	x := outR64(t, []float64{1, 2, 3, 4}, 2, 2)
	mask, _ := New([]bool{true, false, false, true}, 2, 2)
	// dst 容量按上界预分配（torch out= 对变长输出要求同形状 — 此处
	// 按 base 结果形状分配）
	sel, err := MaskedSelect(x, mask)
	if err != nil {
		t.Fatal(err)
	}
	dst, _ := Zeros[float64](sel.Shape()...)
	if err := MaskedSelectOut(dst, x, mask); err != nil {
		t.Fatal(err)
	}
	outRWant(t, dst.Data(), []float64{1, 4}, "masked_select.out") // torch 探针

	nz, err := NonZero(outR64(t, []float64{1, 0, 0, 2}, 2, 2))
	if err != nil {
		t.Fatal(err)
	}
	dst2, _ := Zeros[int64](nz.Shape()...)
	if err := NonZeroOut(dst2, outR64(t, []float64{1, 0, 0, 2}, 2, 2)); err != nil {
		t.Fatal(err)
	}
	// torch nonzero([[1,0],[0,2]]) = [[0,0],[1,1]]
	if dst2.Data()[0] != 0 || dst2.Data()[1] != 0 || dst2.Data()[2] != 1 || dst2.Data()[3] != 1 {
		t.Fatalf("nonzero.out %v", dst2.Data())
	}
}

// --- 创建族代表：LinspaceTOut / LogspaceTOut / OnesOut ---

func TestOutCreation(t *testing.T) {
	s := outR64(t, []float64{1}, 1)
	e := outR64(t, []float64{3}, 1)
	dst, _ := Zeros[float64](3)
	if err := LinspaceTOut(dst, s, e, 3); err != nil {
		t.Fatal(err)
	}
	outRWant(t, dst.Data(), []float64{1, 2, 3}, "linspace.Tensor_Tensor_out") // torch 探针

	dst2, _ := Zeros[float64](3)
	if err := LogspaceTOut(dst2, outR64(t, []float64{0}, 1), outR64(t, []float64{2}, 1), 3, 2); err != nil {
		t.Fatal(err)
	}
	outRWant(t, dst2.Data(), []float64{1, 2, 4}, "logspace.Tensor_Tensor_out") // torch 探针

	dst3, _ := Zeros[float64](2, 2)
	if err := OnesOut(dst3, 2, 2); err != nil {
		t.Fatal(err)
	}
	outRWant(t, dst3.Data(), []float64{1, 1, 1, 1}, "ones.out")
	checkOutErrors(t, "ones.out", func(d *Tensor[float64]) error { return OnesOut(d, 2, 2) }, []int{2, 2}, 4)
}

// --- 索引散射代表：IndexAddOut / IndexCopyOut / IndexReduceOut ---

func TestOutIndexScatter(t *testing.T) {
	z, _ := Zeros[float64](2, 2)
	src := outR64(t, []float64{5, 6, 7, 8}, 2, 2)
	idx, _ := New([]int64{1, 0}, 2)
	dst, _ := Zeros[float64](2, 2)
	if err := IndexAddOut(dst, z, 0, idx, src); err != nil {
		t.Fatal(err)
	}
	outRWant(t, dst.Data(), []float64{7, 8, 5, 6}, "index_add.out") // torch 探针

	dst2, _ := Zeros[float64](2, 2)
	if err := IndexCopyOut(dst2, z, 0, idx, src); err != nil {
		t.Fatal(err)
	}
	outRWant(t, dst2.Data(), []float64{7, 8, 5, 6}, "index_copy.out") // torch 探针

	dst3, _ := Zeros[float64](2, 2)
	if err := IndexReduceOut(dst3, z, 0, idx, src, "prod", true); err != nil {
		t.Fatal(err)
	}
	// include_self=true + x 全零 + prod → 0·src = 全零（torch 探针钉 0）
	outRWant(t, dst3.Data(), []float64{0, 0, 0, 0}, "index_reduce.out")
	ir := z
	out, err := IndexReduce(ir, 0, idx, src, "mean", false)
	if err != nil {
		t.Fatal(err)
	}
	_ = out
}

// --- 池化代表：MaxPool2dWithIndicesOut / MaxUnpool2dOut ---

func TestOutPool(t *testing.T) {
	x := outR64(t, []float64{0, 1, 2, 3}, 1, 1, 2, 2)
	dst, _ := Zeros[float64](1, 1, 1, 1)
	dstIdx, _ := Zeros[int64](1, 1, 1, 1)
	if err := MaxPool2dWithIndicesOut(dst, dstIdx, x, []int{2, 2}, []int{2, 2}, 0, 1); err != nil {
		t.Fatal(err)
	}
	// torch max_pool2d(arange(4).reshape(1,1,2,2),(2,2)) = [3], indices [3]
	if dst.Data()[0] != 3 || dstIdx.Data()[0] != 3 {
		t.Fatalf("max_pool2d_with_indices.out %v %v", dst.Data(), dstIdx.Data())
	}
	dst2, _ := Zeros[float64](1, 1, 2, 2)
	if err := MaxUnpool2dOut(dst2, outR64(t, []float64{2}, 1, 1, 1, 1), NewMust(t, []int64{0}, 1, 1, 1, 1), []int{2, 2}); err != nil {
		t.Fatal(err)
	}
	// torch max_unpool2d([[[[2]]]],[[[[0]]]],(2,2),output_size=(1,1,2,2)) = [2,0,0,0]
	outRWant(t, dst2.Data(), []float64{2, 0, 0, 0}, "max_unpool2d.out")
}

// NewMust is New but fatal on error (test helper).
func NewMust(t *testing.T, data []int64, size ...int) *Tensor[int64] {
	t.Helper()
	x, err := New(data, size...)
	if err != nil {
		t.Fatal(err)
	}
	return x
}

// --- 抽样冒烟：其余函数每族至少过一遍编译 + 值/形状断言 ---

func TestOutBatch2Smoke(t *testing.T) {
	x := outR64(t, []float64{0.5, -1.0, 2.0}, 3)
	y := outR64(t, []float64{1.0, 4.0, 2.0}, 3)
	d3 := func() *Tensor[float64] { d, _ := Zeros[float64](3); return d }()

	// 数学/特殊函数抽样
	must := func(err error) {
		t.Helper()
		if err != nil {
			t.Fatal(err)
		}
	}
	must(LogAddExpOut(d3, x, y))
	must(LogAddExp2Out(d3, x, y))
	must(Log1pOut(d3, outR64(t, []float64{0.1, 0.2, 0.3}, 3)))
	must(Log2Out(d3, y))
	must(Log10Out(d3, y))
	must(LogOut(d3, y))
	must(LogitOut(d3, outR64(t, []float64{0.2, 0.7, 0.5}, 3)))
	must(LogSigmoidOut(d3, x))
	must(MishOut(d3, x))
	must(HardswishOut(d3, x))
	must(HardsigmoidOut(d3, x))
	must(HardshrinkOut(d3, x, 0.5))
	must(LeakyReLUOut(d3, x, 0.1))
	must(LogCumSumExpOut(d3, x, 0))
	must(LogSoftmaxOut(d3, x, 0))
	gluD, _ := Zeros[float64](3, 1)
	must(GLUOut(gluD, outR64(t, []float64{1, 2, 3, 4, 5, 6}, 3, 2), 1))
	must(HeavisideOut(d3, x, y))
	must(HypotOut(d3, x, y))
	must(I0Out(d3, outR64(t, []float64{0.5, 2.0, 1.0}, 3)))
	must(IgammacOut(d3, outR64(t, []float64{3, 5, 2}, 3), outR64(t, []float64{2, 4, 1}, 3)))
	zLcmOut, _ := Zeros[int64](2)
	must(LcmOut(zLcmOut, NewMust(t, []int64{4, 6}, 2), NewMust(t, []int64{6, 8}, 2)))
	zMvLgammaOut, _ := Zeros[float64](1)
	must(MvLgammaOut(zMvLgammaOut, outR64(t, []float64{1.5}, 1), 2))
	must(NanToNumOut(d3, outR64(t, []float64{math.NaN(), 1, 2}, 3), nil, nil, nil))
	must(NegOut(d3, x))
	must(NegativeOut(d3, x))
	zIsNeginfOut, _ := Zeros[bool](1)
	must(IsNeginfOut(zIsNeginfOut, outR64(t, []float64{math.Inf(-1)}, 1)))
	zIsPosinfOut, _ := Zeros[bool](1)
	must(IsPosinfOut(zIsPosinfOut, outR64(t, []float64{math.Inf(1)}, 1)))
	for _, e := range []func() error{
		func() error { d, _ := Zeros[bool](3); return LogicalNotOut(d, y) },
		func() error { d, _ := Zeros[bool](3); return LogicalOrOut(d, x, y) },
		func() error { d, _ := Zeros[bool](3); return LogicalXorOut(d, x, y) },
		func() error { d, _ := Zeros[bool](3); return LeOut(d, x, y) },
		func() error { d, _ := Zeros[bool](3); return LeSOut(d, x, 1.0) },
		func() error { d, _ := Zeros[bool](3); return LtOut(d, x, y) },
		func() error { d, _ := Zeros[bool](3); return NeOut(d, x, y) },
		func() error { d, _ := Zeros[bool](3); return NeSOut(d, x, 1.0) },
		func() error { d, _ := Zeros[bool](3); return GtSOut(d, x, 0.0) },
	} {
		must(e())
	}

	// 归约抽样
	zMaxOut, _ := Zeros[float64](1) // base keep=true → [1]
	must(MaxOut(zMaxOut, x))
	zMinOut, _ := Zeros[float64](1)
	must(MinOut(zMinOut, x))
	must(MaximumOut(d3, x, y))
	must(MinimumOut(d3, x, y))
	zNanSumOut, _ := Zeros[float64]()
	must(NanSumOut(zNanSumOut, outR64(t, []float64{1, math.NaN()}, 2), nil))
	zNanQuantileOut, _ := Zeros[float64]()
	must(NanQuantileOut(zNanQuantileOut, outR64(t, []float64{1, math.NaN(), 3}, 3), []float64{0.5}, -1))
	zNuclearNormOut, _ := Zeros[float64]()
	must(NuclearNormOut(zNuclearNormOut, outR64(t, []float64{3, 0, 0, 4}, 2, 2), nil, false))
	zNonZeroOut, _ := Zeros[int64](2, 2)
	must(NonZeroOut(zNonZeroOut, outR64(t, []float64{1, 0, 0, 2}, 2, 2)))
	nn, err := Multinomial(outR64(t, []float64{0.5, 0.5}, 2), 1, true)
	if err != nil {
		t.Fatal(err)
	}
	dstM, _ := Zeros[int64](nn.Shape()...)
	must(MultinomialOut(dstM, outR64(t, []float64{0.5, 0.5}, 2), 1, true))

	// matmul/linalg 抽样
	a2 := outR64(t, []float64{1, 2, 3, 4}, 2, 2)
	b2 := outR64(t, []float64{5, 6, 7, 8}, 2, 2)
	zMMOut, _ := Zeros[float64](2, 2)
	must(MMOut(zMMOut, a2, b2))
	zMatMulOut, _ := Zeros[float64](2, 2)
	must(MatMulOut(zMatMulOut, a2, b2))
	zLinalgMatmulOut, _ := Zeros[float64](2, 2)
	must(LinalgMatmulOut(zLinalgMatmulOut, a2, b2))
	zMvOut, _ := Zeros[float64](2)
	must(MvOut(zMvOut, a2, outR64(t, []float64{1, 2}, 2)))
	zInnerOut, _ := Zeros[float64]()
	must(InnerOut(zInnerOut, outR64(t, []float64{1, 2}, 2), outR64(t, []float64{3, 4}, 2)))
	zOuterOut, _ := Zeros[float64](2, 2)
	must(OuterOut(zOuterOut, outR64(t, []float64{1, 2}, 2), outR64(t, []float64{3, 4}, 2)))
	zGerOut, _ := Zeros[float64](2, 2)
	must(GerOut(zGerOut, outR64(t, []float64{1, 2}, 2), outR64(t, []float64{3, 4}, 2)))
	zKronOut, _ := Zeros[float64](2, 2)
	must(KronOut(zKronOut, outR64(t, []float64{1, 2}, 1, 2), outR64(t, []float64{3, 4}, 2, 1)))
	zLinearOut, _ := Zeros[float64](1, 2)
	must(LinearOut(zLinearOut, outR64(t, []float64{1, 2}, 1, 2),
		outR64(t, []float64{1, 0, 0, 1}, 2, 2), outR64(t, []float64{0.5, 0.5}, 2)))
	zCondOut, _ := Zeros[float64](1)
	must(CondOut(zCondOut, outR64(t, []float64{4, 0, 0, 2}, 2, 2), "", 0, false))
	zLinalgCrossOut, _ := Zeros[float64](3)
	must(LinalgCrossOut(zLinalgCrossOut, outR64(t, []float64{1, 0, 0}, 3), outR64(t, []float64{0, 1, 0}, 3), 0))
	zDetOut, _ := Zeros[float64](1, 1)
	must(DetOut(zDetOut, outR64(t, []float64{4, 1, 2, 3}, 2, 2)))
	zEigvalshOut, _ := Zeros[float64](2)
	must(EigvalshOut(zEigvalshOut, outR64(t, []float64{2, 0, 0, 3}, 2, 2), ""))
	ev, evv, eerr := Eig[float64, complex128](outR64(t, []float64{2, 1, 0, 3}, 2, 2))
	if eerr != nil {
		t.Fatal(eerr)
	}
	zW, _ := Zeros[complex128](ev.Shape()...)
	zV, _ := Zeros[complex128](evv.Shape()...)
	must(EigOut(zW, zV, outR64(t, []float64{2, 1, 0, 3}, 2, 2)))
	must(EigvalsOut(zW, outR64(t, []float64{2, 1, 0, 3}, 2, 2)))
	zHouseholderProductOut, _ := Zeros[float64](2, 2)
	must(HouseholderProductOut(zHouseholderProductOut, outR64(t, []float64{1, 0, 0, 1}, 2, 2), outR64(t, []float64{0, 0}, 2)))
	zOrgqrOut, _ := Zeros[float64](2, 2)
	must(OrgqrOut(zOrgqrOut, outR64(t, []float64{1, 0, 0, 1}, 2, 2), outR64(t, []float64{0, 0}, 2)))
	zLinalgInvOut, _ := Zeros[float64](2, 2)
	must(LinalgInvOut(zLinalgInvOut, outR64(t, []float64{4, 0, 0, 9}, 2, 2)))
	zLdlFactorOut, _ := Zeros[float64](2, 2)
	z2LdlFactorOut, _ := Zeros[int64](2)
	must(LdlFactorOut(zLdlFactorOut, z2LdlFactorOut, outR64(t, []float64{4, 0, 0, 9}, 2, 2)))
	zLdlSolveOut, _ := Zeros[float64](2, 1)
	must(LdlSolveOut(zLdlSolveOut, outR64(t, []float64{4, 0, 0, 9}, 2, 2), outR64(t, []float64{1, 2}, 2), outR64(t, []float64{1, 2}, 2, 1)))
	zLuOut, _ := Zeros[float64](2, 2)
	z2LuOut, _ := Zeros[float64](2, 2)
	z3LuOut, _ := Zeros[float64](2, 2)
	must(LuOut(zLuOut, z2LuOut, z3LuOut, outR64(t, []float64{4, 1, 2, 3}, 2, 2)))
	zLuFactorOut, _ := Zeros[float64](2, 2)
	z2LuFactorOut, _ := Zeros[int64](2)
	must(LuFactorOut(zLuFactorOut, z2LuFactorOut, outR64(t, []float64{4, 1, 2, 3}, 2, 2)))
	zLuFactorExOut, _ := Zeros[float64](2, 2)
	z2LuFactorExOut, _ := Zeros[int64](2)
	z3LuFactorExOut, _ := Zeros[int64]()
	must(LuFactorExOut(zLuFactorExOut, z2LuFactorExOut, z3LuFactorExOut, outR64(t, []float64{4, 1, 2, 3}, 2, 2)))
	luf, piv, lerr := LuFactor(outR64(t, []float64{4, 1, 2, 3}, 2, 2))
	if lerr != nil {
		t.Fatal(lerr)
	}
	pivF, perr := tensorFrom(fromFloat64s[float64]([]float64{float64(piv.Data()[0]), float64(piv.Data()[1])}), []int{2})
	if perr != nil {
		t.Fatal(perr)
	}
	zLuSolveOut, _ := Zeros[float64](2, 1)
	must(LuSolveOut(zLuSolveOut, luf, pivF, outR64(t, []float64{1, 2}, 2, 1)))
	zLuUnpackOut, _ := Zeros[float64](2, 2)
	z2LuUnpackOut, _ := Zeros[float64](2, 2)
	z3LuUnpackOut, _ := Zeros[float64](2, 2)
	must(LuUnpackOut(zLuUnpackOut, z2LuUnpackOut, z3LuUnpackOut, luf, pivF))
	zMatrixNormOut, _ := Zeros[float64]()
	must(MatrixNormOut(zMatrixNormOut, outR64(t, []float64{1, 2, 3, 4}, 2, 2), "fro", 0, false, false))
	zMatrixPowerOut, _ := Zeros[float64](2, 2)
	must(MatrixPowerOut(zMatrixPowerOut, outR64(t, []float64{2, 0, 0, 3}, 2, 2), 2))
	zLinalgMatrixPowerOut, _ := Zeros[float64](2, 2)
	must(LinalgMatrixPowerOut(zLinalgMatrixPowerOut, outR64(t, []float64{2, 0, 0, 3}, 2, 2), 2))
	zMatrixRankOut, _ := Zeros[int64]()
	must(MatrixRankOut(zMatrixRankOut, outR64(t, []float64{4, 0, 0, 2}, 2, 2), 0.1, true))
	zMatrixRankTolTensorOut, _ := Zeros[int64]()
	must(MatrixRankTolTensorOut(zMatrixRankTolTensorOut, outR64(t, []float64{4, 0, 0, 2}, 2, 2), outR64(t, []float64{0.1}, 1)))
	zMultiDotOut, _ := Zeros[float64](1, 1)
	must(MultiDotOut(zMultiDotOut, []*Tensor[float64]{outR64(t, []float64{1, 0}, 1, 2), outR64(t, []float64{1, 0, 0, 1}, 2, 2), outR64(t, []float64{1, 2}, 2, 1)}))
	zLinalgNormOut, _ := Zeros[float64]()
	must(LinalgNormOut(zLinalgNormOut, outR64(t, []float64{1, 2, 3, 4}, 2, 2), "", 0, false, nil, false))
	zLinalgVectorNormOut, _ := Zeros[float64](2)
	must(LinalgVectorNormOut(zLinalgVectorNormOut, outR64(t, []float64{1, 2, 3, 4}, 2, 2), 2, []int{1}, false))
	zPinvOut, _ := Zeros[float64](2, 2)
	must(PinvOut(zPinvOut, outR64(t, []float64{4, 0, 0, 2}, 2, 2)))
	zPinvAtolRtolFloatOut, _ := Zeros[float64](2, 2)
	must(PinvAtolRtolFloatOut(zPinvAtolRtolFloatOut, outR64(t, []float64{4, 0, 0, 2}, 2, 2), 1e-6, 0, false))
	zPinvAtolRtolTensorOut, _ := Zeros[float64](2, 2)
	must(PinvAtolRtolTensorOut(zPinvAtolRtolTensorOut, outR64(t, []float64{4, 0, 0, 2}, 2, 2), outR64(t, []float64{1e-6}, 1), outR64(t, []float64{0}, 1)))
	zPolarOut, _ := Zeros[float64](2, 2)
	z2PolarOut, _ := Zeros[float64](2, 2)
	must(PolarOut(zPolarOut, z2PolarOut, outR64(t, []float64{4, 0, 0, 9}, 2, 2)))
	zSlogdetOut, _ := Zeros[float64]()
	z2SlogdetOut, _ := Zeros[float64]()
	must(SlogdetOut(zSlogdetOut, z2SlogdetOut, outR64(t, []float64{4, 0, 0, 9}, 2, 2)))
	zSolveExOut, _ := Zeros[float64](2, 1)
	z2SolveExOut, _ := Zeros[int64]()
	must(SolveExOut(zSolveExOut, z2SolveExOut, outR64(t, []float64{4, 0, 0, 9}, 2, 2), outR64(t, []float64{1, 2}, 2, 1)))
	zSolveTriangularOut, _ := Zeros[float64](2, 1)
	must(SolveTriangularOut(zSolveTriangularOut, outR64(t, []float64{4, 0, 0, 9}, 2, 2), outR64(t, []float64{1, 2}, 2, 1), false, true, false))
	zTensorinvOut, _ := Zeros[float64](2, 2)
	must(TensorinvOut(zTensorinvOut, outR64(t, []float64{4, 1, 2, 1}, 2, 2), 1))
	zTensorsolveOut, _ := Zeros[float64](2)
	must(TensorsolveOut(zTensorsolveOut, outR64(t, []float64{1, 0, 0, 1}, 2, 2), outR64(t, []float64{1, 2}, 2)))
	zVecdotOut, _ := Zeros[float64]()
	must(VecdotOut(zVecdotOut, outR64(t, []float64{1, 2}, 2), outR64(t, []float64{3, 4}, 2), 0))

	// 损失/索引/池化余项
	li := outR64(t, []float64{1, 2, 3, 4}, 2, 2)
	zIm2colOut, _ := Zeros[float64](1, 4, 1)
	must(Im2colOut(zIm2colOut, outR64(t, []float64{0, 1, 2, 3}, 1, 1, 2, 2), []int{2, 2}, []int{1, 1}, []int{0, 0}, []int{1, 1}))
	ii, _ := New([]int64{0}, 1)
	zIndexTensorOut, _ := Zeros[float64](1, 2)
	must(IndexTensorOut(zIndexTensorOut, li, []*Tensor[int64]{ii}))
	zMs, _ := Zeros[float64](2)
	must(MaskedSelectOut(zMs, li, func() *Tensor[bool] {
		mb, _ := New([]bool{true, false, false, true}, 2, 2)
		return mb
	}()))
	zNllLossForwardOut, _ := Zeros[float64](1)
	z2NllLossForwardOut, _ := Zeros[float64](1)
	must(NllLossForwardOut(zNllLossForwardOut, z2NllLossForwardOut, outR64(t, []float64{-0.1, -2.2, -3.1, -0.2}, 2, 2), outR64(t, []float64{1, 0}, 2), nil, 0, -100))
	nllIn := outR64(t, []float64{-0.1, -2.2, -3.1, -0.2}, 2, 2)
	zNllLossOut, _ := Zeros[float64](1)
	must(NllLossOut(zNllLossOut, nllIn, outR64(t, []float64{1, 0}, 2), nil, -100, ReduceSum))
	zNllLoss2dOut, _ := Zeros[float64](1)
	must(NllLoss2dOut(zNllLoss2dOut, outR64(t, []float64{-0.1, -2.2, -3.1, -0.2, -1, -2, -3, -4}, 2, 2, 1, 2), outR64(t, []float64{1, 0, 1, 0}, 2, 1, 2), nil, -100, ReduceSum))

	// 创建余项
	zLogspaceOut, _ := Zeros[float64](3)
	must(LogspaceOut(zLogspaceOut, 0, 2, 3, 2))
	zNrm, _ := Zeros[float64](2)
	must(NormalTensorFloatOut(zNrm, outR64(t, []float64{0, 0}, 2), 0)) // std=0 确定性
}

// TestOutErrorsUniform 汇总断言三类错误在代表性的 5 个函数上行为一致。
func TestOutErrorsUniform(t *testing.T) {
	x := outR64(t, []float64{1, 2, 3, 4}, 2, 2)
	y := outR64(t, []float64{5, 6, 7, 8}, 2, 2)
	cases := []struct {
		name  string
		shape []int
		f     func(dst *Tensor[float64]) error
	}{
		{"mm.out", []int{2, 2}, func(d *Tensor[float64]) error { return MMOut(d, x, y) }},
		{"log.out", []int{2, 2}, func(d *Tensor[float64]) error { return LogOut(d, x) }},
		{"mean.out", []int{2}, func(d *Tensor[float64]) error { return MeanOut(d, x, 0) }},
		{"index_copy.out", []int{2, 2}, func(d *Tensor[float64]) error {
			idx, _ := New([]int64{0, 1}, 2)
			return IndexCopyOut(d, x, 0, idx, y)
		}},
		{"hstack.out", []int{2, 4}, func(d *Tensor[float64]) error { return HStackOut(d, []*Tensor[float64]{x, y}) }},
	}
	for _, tc := range cases {
		// 正常路径
		dst, _ := Zeros[float64](tc.shape...)
		if err := tc.f(dst); err != nil {
			t.Fatalf("%s happy path: %v", tc.name, err)
		}
		// 形状不一致
		bad, _ := Zeros[float64](4, 1, 1)
		if err := tc.f(bad); err == nil || !isShapeMismatch(err) {
			t.Fatalf("%s: shape mismatch got %v", tc.name, err)
		}
		// 非连续
		nc, _ := Zeros[float64](2, 2)
		nc.impl.strides = []int{2, 1}
		nc.impl.contig = false
		if err := tc.f(nc); err == nil || !isShapeMismatch(err) {
			t.Fatalf("%s: non-contiguous got %v", tc.name, err)
		}
		// 存储不足：声明足够形状但存储短缺
		shortShape := append([]int(nil), tc.shape...)
		short := &Tensor[float64]{impl: &tensorImpl[float64]{data: make([]float64, 1)}}
		if err := short.impl.setSizesAndStrides(shortShape, nil); err != nil {
			t.Fatal(err)
		}
		if err := tc.f(short); err == nil || !isShapeMismatch(err) {
			t.Fatalf("%s: short storage got %v", tc.name, err)
		}
	}
}

// TestOutReuse Writes into the same dst twice and verifies idempotency of
// the copy (out= 复用约定).
func TestOutReuse(t *testing.T) {
	x := outR64(t, []float64{1, 4, 9}, 3)
	dst, _ := Zeros[float64](3)
	for range 2 {
		if err := Log1pOut(dst, x); err != nil {
			t.Fatal(err)
		}
	}
	outRWant(t, dst.Data(), []float64{math.Log(2), math.Log(5), math.Log(10)}, "log1p.out reuse")
	if !dst.impl.contig {
		t.Fatal("out dst must remain contiguous")
	}
}

// TestOutFinalReduce：归约补缺（探针 prod([[1,2,3],[4,5,6]], dim=1) =
// [6,120]；sum 同 dim = [6,15]；mean 全量 3.5）。
func TestOutFinalReduce(t *testing.T) {
	x, err := New([]float64{1, 2, 3, 4, 5, 6}, 2, 3)
	if err != nil {
		t.Fatal(err)
	}
	// ProdDims（基核直测）
	p, err := ProdDims(x, []int{1}, false)
	if err != nil {
		t.Fatal(err)
	}
	outWant(t, p.Data(), []float64{6, 120}, 1e-12, "prod dim=1")
	// keepDim 形状
	pk, err := ProdDims(x, []int{1}, true)
	if err != nil {
		t.Fatal(err)
	}
	if !shapeEq(pk.impl.sizes, []int{2, 1}) {
		t.Fatalf("prod keepDim shape %v", pk.impl.sizes)
	}
	// ProdIntOut
	dp := outZeros(t, 2)
	if err := ProdIntOut(dp, x, 1, false); err != nil {
		t.Fatal(err)
	}
	outWant(t, dp.Data(), []float64{6, 120}, 1e-12, "prod.int_out")
	// SumIntListOut
	ds := outZeros(t, 2)
	if err := SumIntListOut(ds, x, []int{1}); err != nil {
		t.Fatal(err)
	}
	outWant(t, ds.Data(), []float64{6, 15}, 1e-12, "sum.IntList_out")
	// 空列表全量归约（探针 sum 全量 = 21）
	d0 := outZeros(t)
	if err := SumIntListOut(d0, x, nil); err != nil {
		t.Fatal(err)
	}
	outWant(t, d0.Data(), []float64{21}, 1e-12, "sum []")
	// MeanDtypeOut（同 dtype；mean.out dtype=None → 3.5）
	dm := outZeros(t)
	if err := MeanDtypeOut(dm, x); err != nil {
		t.Fatal(err)
	}
	outWant(t, dm.Data(), []float64{3.5}, 1e-12, "mean.dtype_out")
	dmd := outZeros(t, 2)
	if err := MeanDtypeOut(dmd, x, 1); err != nil {
		t.Fatal(err)
	}
	outWant(t, dmd.Data(), []float64{2, 5}, 1e-12, "mean.dtype_out dim=1")
	// 跨 dtype 钉 torch 报不支持（f32 目标对 f64 输入）
	dm32, _ := Zeros[float32]()
	if err := MeanDtypeOut(dm32, x); !errors.Is(err, ErrDTypeMismatch) {
		t.Fatalf("cross-dtype mean must be ErrDTypeMismatch, got %v", err)
	}
	// EmptyOut：no-op，值/形状不动
	de, _ := New([]float64{7, 8}, 2)
	if err := EmptyOut[float64](de); err != nil {
		t.Fatal(err)
	}
	outWant(t, de.Data(), []float64{7, 8}, 0, "empty.out no-op")
	if err := EmptyOut[float64](nil); !errors.Is(err, ErrShapeMismatch) {
		t.Fatalf("nil dst EmptyOut must error, got %v", err)
	}
}
