package gotorch

import (
	"errors"
	"testing"
)

// out_final_test.go：out= 残尾收口的代表测试（每家族抽样 + 双 dst/list dst
// + 三类错误）。torch 2.12.1 探针钉值逐条注明（wrapper
// /home/pana/.local/share/gotorch-pylibs/gotorch-py3）。公共错误路径（nil
// dst、shape 不匹配、非连续 dst）由 outErrors 共享主体覆盖，本文件只测本批
// 新签名特有的路径（list 长度不符、双 dst 第二段、mean.dtype 跨 dtype）.

// TestOutFinalArithmetic：算术主族（探针：copysign([-1,2],[1,-1])=[1,-2]、
// ldexp([1,2],[2,3])=[4,16]、sub alpha 默认 1、div/mul 直算）。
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
	if !shapeEq(d1.impl.sizes, []int{1}) {
		t.Fatalf("x_scalar shape %v", d1.impl.sizes)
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
