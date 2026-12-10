package gotorch

import "fmt"

// out_final.go：out= 残尾收口（清单 out_left.txt 81 条的分类处置）。约定沿
// out_math.go/out_reduce.go：XxxOut(dst, <与基础算子一致的参数>) error，
// dst 首参；复用 outWrite（nil/形状/连续校验 + 逐元素写回）与 outInto
// （nil dst 惰性分配、形状/连续/容量校验 + 拷入）。仅包级函数（out= 是缓冲
// 写入 API 变体，双形态豁免沿 out_math.go 裁量）。dtype 不匹配是编译期
// 错误（类型参数钉死），唯 mean.dtype_out 有显式跨 dtype 运行时校验
// （checkOutDtype，沿 mm.dtype 先例）。
//
// 映射（已有实现，本文件不重复）：max.unary_out/min.unary_out → MaxOut/
// MinOut（out_reduce.go 全局归约 0-dim）；slogdet.out → SlogdetOut、
// polar.out（repo Polar=linalg 极分解双 dst）→ PolarOut（out_reduce.go）；
// _stack.out → StackOut（out_nn.go）；linspace.{Scalar_Tensor,Tensor_Scalar}
// _out → LinspaceSTOut/LinspaceTSOut（misc_final.go）；special_*.n_scalar_out
// 12 条 → 既有 SpecialXxxOut（out_nn.go，基础算子的 n 已是 int64 标量）；
// add.out/all.all_out/any.all_out 等单条映射见各 Out。
//
// N/A 落档（无代码，见任务报告）：_grouped_mm.out/_int_mm.out/_scaled_mm
// (.v2).out/_scaled_addmm.out/_scaled_grouped_mm_v2.out（量化/FP8，repo 无
// 基核）、hash_tensor.out（torch 2.12.1 CPU 无此 op）、稀疏五件
// （sparse_sampled_addmm/hspmm/sspaddmm/_convert_indices_*.out）、
// _native_batch_norm_legit(.no_stats).out（内部组合件）、
// _upsample_bicubic2d_aa.out（repo 缺 AA-bicubic 前向基核）、
// _upsample_lanczos2d_aa.out（torch 2.12.1 CPU build 无此 op）。

// writeParts writes the split/unbind chunks into the dst list (torch 要求
// out 列表长度与分块数一致——split_copy 探针 "expected an out= argument of
// size 3, got size 2"），逐段 outInto（形状/连续校验 + 拷入，nil 段惰性）.
// 分块是 Narrow/Squeeze 视图（非连续、offset 感知），先物化为连续拷贝——
// copy= copy 语义即 materialize.
func writeParts[T DType](name string, dsts, parts []*Tensor[T]) error {
	if len(dsts) != len(parts) {
		return fmt.Errorf("%w: %s expected %d out tensors, got %d", ErrShapeMismatch, name, len(parts), len(dsts))
	}
	for i := range parts {
		if _, err := outInto(dsts[i], parts[i].Clone()); err != nil {
			return err
		}
	}
	return nil
}

// --- 算术主族（add/mul/sub/div 及别名；true_divide=真除同核） ---

// AddOut writes a+b into dst (aten::add.out).
func AddOut[T DType](dst, a, b *Tensor[T]) error {
	return outWrite("add.out", dst, func() (*Tensor[T], error) { return Add(a, b) })
}

// MulOut writes a·b into dst (aten::mul.out).
func MulOut[T DType](dst, a, b *Tensor[T]) error {
	return outWrite("mul.out", dst, func() (*Tensor[T], error) { return Mul(a, b) })
}

// MultiplyOut is torch's multiply.out — documented alias of MulOut.
func MultiplyOut[T DType](dst, a, b *Tensor[T]) error { return MulOut(dst, a, b) }

// SubOut writes a−b into dst (aten::sub.out；schema 的 alpha 走默认 1——
// repo 基核 Sub 无 alpha 参数，报告注明).
func SubOut[T DType](dst, a, b *Tensor[T]) error {
	return outWrite("sub.out", dst, func() (*Tensor[T], error) { return Sub(a, b) })
}

// SubtractOut is torch's subtract.out — documented alias of SubOut.
func SubtractOut[T DType](dst, a, b *Tensor[T]) error { return SubOut(dst, a, b) }

// DivOut writes a/b (true division) into dst (aten::div.out).
func DivOut[T DType](dst, a, b *Tensor[T]) error {
	return outWrite("div.out", dst, func() (*Tensor[T], error) { return Div(a, b) })
}

// DivideOut is torch's divide.out — documented alias of DivOut（探针
// divide/divide 与 div 同核真除）.
func DivideOut[T DType](dst, a, b *Tensor[T]) error { return DivOut(dst, a, b) }

// TrueDivideOut is torch's true_divide.out — documented alias of DivOut.
func TrueDivideOut[T DType](dst, a, b *Tensor[T]) error { return DivOut(dst, a, b) }

// CopysignOut writes copysign(t, b) into dst (aten::copysign.out; 探针
// copysign([-1,2],[1,-1]) = [1,-2]).
func CopysignOut[T DType](dst, t, b *Tensor[T]) error {
	return outWrite("copysign.out", dst, func() (*Tensor[T], error) { return Copysign(t, b) })
}

// LdexpOut writes mantissa·2^exp into dst (aten::ldexp.out; exp int64
// broadcast，探针 ldexp([1,2],[2,3]) = [4,16]).
func LdexpOut[T DType](dst, t *Tensor[T], exp *Tensor[int64]) error {
	return outWrite("ldexp.out", dst, func() (*Tensor[T], error) { return Ldexp(t, exp) })
}

// --- 融合 / scatter / 结构件 ---

// AddReluOut writes relu(t+b) into dst (aten::_add_relu.out; alpha 默认 1).
func AddReluOut[T DType](dst, t, b *Tensor[T]) error {
	return outWrite("_add_relu.out", dst, func() (*Tensor[T], error) { return AddRelu(t, b) })
}

// ScatterReduceOut folds src into t at index positions along dim into dst
// (aten::scatter_reduce.two_out; 探针 zeros(2,2)、idx [[0,0],[1,0]]、
// src [[1,2],[3,4]]、sum、include_self → [[1,6],[3,0]]).
func ScatterReduceOut[T DType](dst *Tensor[T], t *Tensor[T], dim int, index *Tensor[int64], src *Tensor[T], reduce string, includeSelf bool) error {
	return outWrite("scatter_reduce.two_out", dst, func() (*Tensor[T], error) {
		return ScatterReduce(t, dim, index, src, reduce, includeSelf)
	})
}

// NonzeroStaticOut writes the first `size` nonzero coordinates ([size,rank]
// int64, 尾行 −1) into dst (aten::nonzero_static.out; fill 默认 −1，显式
// fill 走基核 NonzeroStaticFill).
func NonzeroStaticOut[T DType](dst *Tensor[int64], t *Tensor[T], size int) error {
	return outWrite("nonzero_static.out", dst, func() (*Tensor[int64], error) {
		return NonzeroStatic(t, size)
	})
}

// RReluWithNoiseOut writes the RReLU sample into dst (aten::
// rrelu_with_noise.out; noise 语义沿基核：train 态写入 slopes，eval 态不动).
func RReluWithNoiseOut[T DType](dst, t *Tensor[T], lower, upper float64, train bool, noise *Tensor[T]) error {
	return outWrite("rrelu_with_noise.out", dst, func() (*Tensor[T], error) {
		return RReluWithNoise(t, lower, upper, train, noise)
	})
}

// --- 归约补缺（prod dim 变体 / sum dims / mean dtype） ---

// ProdDims returns the product along dims (aten::prod.int; keepDim 保持
// size-1 维).
//
// shortcut: forward-only——torch 有 prod.dim 导数（切片余子积），本壳未建
// 图（沿 Polar/lu 族的 no-backward 报告裁量），需要梯度时升级为逐切片余子
// 积反向.
func ProdDims[T DType](t *Tensor[T], dims []int, keepDim bool) (*Tensor[T], error) {
	return reduceKeep(t, dims, keepDim, arith[T]().mul)
}

// ProdIntOut writes the product along dim into dst (aten::prod.int_out;
// schema 的 dtype 走默认 None——同 dtype 计算).
func ProdIntOut[T DType](dst *Tensor[T], t *Tensor[T], dim int, keepDim bool) error {
	return outWrite("prod.int_out", dst, func() (*Tensor[T], error) {
		return ProdDims(t, []int{dim}, keepDim)
	})
}

// SumIntListOut writes the sum over the dim list into dst
// (aten::sum.IntList_out; 空列表 = 全量归约，沿 Sum).
func SumIntListOut[T DType](dst *Tensor[T], t *Tensor[T], dims []int) error {
	return outWrite("sum.IntList_out", dst, func() (*Tensor[T], error) { return Sum(t, dims...) })
}

// MeanDtypeOut writes the mean over dims into dst with an explicit output
// dtype (aten::mean.out 的 dtype 参数——清单 mean.dtype_out)。C==T 同核
// （沿 mm.dtype 的 checkOutDtype 先例）；跨 dtype 钉 torch 报不支持.
func MeanDtypeOut[T, C DType](dst *Tensor[C], t *Tensor[T], dims ...int) error {
	if err := checkOutDtype[T, C](); err != nil {
		return err
	}
	return outWrite("mean.dtype_out", dst, func() (*Tensor[C], error) {
		out, err := Mean(t, dims...)
		if err != nil {
			return nil, err
		}
		return any(out).(*Tensor[C]), nil
	})
}

// EmptyOut is a no-op: empty.out's result IS dst itself（torch 探针
// empty(out=t) 返回 t 原对象，不写值——empty 语义即"未初始化"）。dst 须非
// nil；值/形状完全不动（doc 注明，清单要求的行为）.
func EmptyOut[T DType](dst *Tensor[T]) error {
	if dst == nil {
		return fmt.Errorf("%w: empty.out: dst must not be nil", ErrShapeMismatch)
	}
	return nil
}

// --- 直方图（双 dst：hist + bin_edges） ---

// HistogramBinsCtsOut writes the (hist, bin_edges) pair for evenly spaced
// bins over [lo,hi] into dstHist/dstEdges (aten::histogram.bin_ct_out;
// 探针 [0.5,0.7,1.2,5.5,3.3] bins=3 range=(0,6) → hist [3,1,1]、edges
// [0,2,4,6]).
func HistogramBinsCtsOut[T DType](dstHist, dstEdges *Tensor[float64], t *Tensor[T], bins int, lo, hi float64) error {
	h, e, err := HistogramBins(t, bins, lo, hi)
	if err != nil {
		return err
	}
	if _, err := outInto(dstHist, h); err != nil {
		return err
	}
	_, err = outInto(dstEdges, e)
	return err
}

// HistogramBinsTensorOut writes the (hist, bin_edges) pair for explicit
// tensor edges into dstHist/dstEdges (aten::histogram.bins_tensor_out;
// 探针 [0.5,1.5,2.5] edges [0,1,3] → hist [1,2]).
func HistogramBinsTensorOut[T DType](dstHist, dstEdges *Tensor[float64], t *Tensor[T], bins *Tensor[float64]) error {
	h, e, err := HistogramBinsTensor(t, bins)
	if err != nil {
		return err
	}
	if _, err := outInto(dstHist, h); err != nil {
		return err
	}
	_, err = outInto(dstEdges, e)
	return err
}

// --- linalg ---

// OrmqrOut writes the Householder product Q·other (or its transpose/side
// variants) into dst (aten::ormqr.out).
func OrmqrOut[T DType](dst, input, tau, other *Tensor[T], left, transpose bool) error {
	return outWrite("ormqr.out", dst, func() (*Tensor[T], error) {
		return Ormqr(input, tau, other, left, transpose)
	})
}

// ldlFactorExImpl computes the packed LDLᵀ factor with info semantics
// (aten::linalg_ldl_factor_ex, check_errors=False 姿态：零主元 → info=k+1
// 而非报错——torch 2.12.1 探针零矩阵 → info=1)。不定矩阵仍报错：本仓库内
// 核无 Bunch–Kaufman 2×2 块编码（torch 探针 piv=[-2,-2] 无法表示），沿
// LdlFactor 的显式错误约定（报告注明分歧）。
func ldlFactorExImpl[T DType](t *Tensor[T]) (*Tensor[T], *Tensor[int64], *Tensor[int64], error) {
	const op = "ldl_factor_ex"
	if err := rejectComplex[T](op); err != nil {
		return nil, nil, nil, err
	}
	n, _, batch, err := lastMatDims(t, op, true)
	if err != nil {
		return nil, nil, nil, err
	}
	bases := matBases(t, batch)
	shape := batchShapeOf(t)
	all := make([]float64, 0, batch*n*n)
	pivs := make([]int64, 0, batch*n)
	infos := make([]int64, batch)
	for b := range batch {
		m := matToF64(t, bases[b], n, n)
		if ldlIsIndefinite(m, n) {
			return nil, nil, nil, fmt.Errorf("%w: ldl_factor_ex: indefinite matrix (Bunch–Kaufman 2x2 pivoting unsupported)", ErrShapeMismatch)
		}
		ld, info := ldlKernel(m, n)
		infos[b] = int64(info)
		all = append(all, ld...)
		for k := range n {
			pivs = append(pivs, int64(k+1))
		}
	}
	out, err := f64ToMat[T](all, shape, n, n)
	if err != nil {
		return nil, nil, nil, err
	}
	pivT, err := tensorFrom(pivs, []int{len(pivs)})
	if err != nil {
		return nil, nil, nil, err
	}
	infoT, err := tensorFrom(infos, shape)
	if err != nil {
		return nil, nil, nil, err
	}
	return out, pivT, infoT, nil
}

// LdlFactorExOut writes the (LD, pivots, info) triple into the three dsts
// (aten::linalg_ldl_factor_ex.out; piv/info int64，info 语义见
// ldlFactorExImpl；探针 [[4,1],[1,3]] → LD [[4,0],[0.25,2.75]]、piv [1,2]、
// info 0).
func LdlFactorExOut[T DType](dstLD *Tensor[T], dstPiv, dstInfo *Tensor[int64], t *Tensor[T]) error {
	ld, piv, info, err := ldlFactorExImpl(t)
	if err != nil {
		return err
	}
	if _, err := outInto(dstLD, ld); err != nil {
		return err
	}
	if _, err := outInto(dstPiv, piv); err != nil {
		return err
	}
	_, err = outInto(dstInfo, info)
	return err
}

// --- logspace 混合边界（repo 无 Scalar_Tensor/Tensor_Scalar 基核，Out 直
// 调 logspaceTensor 内核 + scalar0Of 校验——linspace 同族先例） ---

// LogspaceSTOut writes base^[start..end(0-D tensor)] into dst
// (aten::logspace.Scalar_Tensor_out; 探针 logspace(0, tensor(2), 3) =
// [1,10,100]).
func LogspaceSTOut[T Float](dst *Tensor[T], start float64, end *Tensor[T], steps int, base float64) error {
	e, err := scalar0Of(end, "logspace", "end")
	if err != nil {
		return err
	}
	out, err := logspaceTensor[T](start, e, steps, base)
	if err != nil {
		return err
	}
	_, err = outInto(dst, out)
	return err
}

// LogspaceTSOut writes base^[start(0-D tensor)..end] into dst
// (aten::logspace.Tensor_Scalar_out).
func LogspaceTSOut[T Float](dst *Tensor[T], start *Tensor[T], end float64, steps int, base float64) error {
	s, err := scalar0Of(start, "logspace", "start")
	if err != nil {
		return err
	}
	out, err := logspaceTensor[T](s, end, steps, base)
	if err != nil {
		return err
	}
	_, err = outInto(dst, out)
	return err
}

// --- special 多项式 x_scalar_out 12 条（标量 x × 张量 n；n_scalar_out 12
// 条映射到既有 SpecialXxxOut，见文件头）。torch 探针：n 逐元素取值、负 n →
// 0（无递推分支）、输出形状 = n 形状、x 标量广播。 ---

// specialPolyXS is the shared x_scalar kernel: scalar x, tensor degree n
// (elementwise; n<0 → 0 per torch 2.12.1 probe).
func specialPolyXS[T DType](x T, n *Tensor[int64], k func(int64, float64) float64) (*Tensor[T], error) {
	xf := asFloat64(x)
	data := make([]T, n.impl.numel)
	for i, nv := range n.impl.data {
		if nv < 0 {
			data[i] = zeroTyped[T]()
			continue
		}
		data[i] = fromFloat64[T](k(nv, xf))
	}
	return tensorFrom(data, n.impl.sizes)
}

// SpecialChebyshevPolynomialTXSOut writes T_n(x) for scalar x into dst
// (aten::special_chebyshev_polynomial_t.x_scalar_out; 探针 x=0.5,
// n=[0,1,2,3] → [1,0.5,-0.5,-1]).
func SpecialChebyshevPolynomialTXSOut[T DType](dst *Tensor[T], x T, n *Tensor[int64]) error {
	return outWrite("special_chebyshev_polynomial_t.x_scalar_out", dst, func() (*Tensor[T], error) {
		return specialPolyXS(x, n, chebyshevT)
	})
}

// SpecialChebyshevPolynomialUXSOut writes U_n(x) for scalar x into dst
// (aten::special_chebyshev_polynomial_u.x_scalar_out).
func SpecialChebyshevPolynomialUXSOut[T DType](dst *Tensor[T], x T, n *Tensor[int64]) error {
	return outWrite("special_chebyshev_polynomial_u.x_scalar_out", dst, func() (*Tensor[T], error) {
		return specialPolyXS(x, n, chebyshevU)
	})
}

// SpecialChebyshevPolynomialVXSOut writes V_n(x) for scalar x into dst
// (aten::special_chebyshev_polynomial_v.x_scalar_out).
func SpecialChebyshevPolynomialVXSOut[T DType](dst *Tensor[T], x T, n *Tensor[int64]) error {
	return outWrite("special_chebyshev_polynomial_v.x_scalar_out", dst, func() (*Tensor[T], error) {
		return specialPolyXS(x, n, chebyshevV)
	})
}

// SpecialChebyshevPolynomialWXSOut writes W_n(x) for scalar x into dst
// (aten::special_chebyshev_polynomial_w.x_scalar_out).
func SpecialChebyshevPolynomialWXSOut[T DType](dst *Tensor[T], x T, n *Tensor[int64]) error {
	return outWrite("special_chebyshev_polynomial_w.x_scalar_out", dst, func() (*Tensor[T], error) {
		return specialPolyXS(x, n, chebyshevW)
	})
}

// SpecialHermitePolynomialHXSOut writes H_n(x) for scalar x into dst
// (aten::special_hermite_polynomial_h.x_scalar_out; 探针 x=0.5,
// n=[0,1,2,3] → [1,1,-1,-5]).
func SpecialHermitePolynomialHXSOut[T DType](dst *Tensor[T], x T, n *Tensor[int64]) error {
	return outWrite("special_hermite_polynomial_h.x_scalar_out", dst, func() (*Tensor[T], error) {
		return specialPolyXS(x, n, hermiteH)
	})
}

// SpecialHermitePolynomialHeXSOut writes He_n(x) for scalar x into dst
// (aten::special_hermite_polynomial_he.x_scalar_out).
func SpecialHermitePolynomialHeXSOut[T DType](dst *Tensor[T], x T, n *Tensor[int64]) error {
	return outWrite("special_hermite_polynomial_he.x_scalar_out", dst, func() (*Tensor[T], error) {
		return specialPolyXS(x, n, hermiteHe)
	})
}

// SpecialLaguerrePolynomialLXSOut writes L_n(x) for scalar x into dst
// (aten::special_laguerre_polynomial_l.x_scalar_out).
func SpecialLaguerrePolynomialLXSOut[T DType](dst *Tensor[T], x T, n *Tensor[int64]) error {
	return outWrite("special_laguerre_polynomial_l.x_scalar_out", dst, func() (*Tensor[T], error) {
		return specialPolyXS(x, n, laguerreL)
	})
}

// SpecialLegendrePolynomialPXSOut writes P_n(x) for scalar x into dst
// (aten::special_legendre_polynomial_p.x_scalar_out).
func SpecialLegendrePolynomialPXSOut[T DType](dst *Tensor[T], x T, n *Tensor[int64]) error {
	return outWrite("special_legendre_polynomial_p.x_scalar_out", dst, func() (*Tensor[T], error) {
		return specialPolyXS(x, n, legendreP)
	})
}

// SpecialShiftedChebyshevPolynomialTXSOut writes T_n(2x−1) for scalar x into
// dst (aten::special_shifted_chebyshev_polynomial_t.x_scalar_out; x=0.5 →
// 定义域中心 0，n=[0..3] → [1,0,-1,0]；shiftV/shiftW 同位 → [1,-1,-1,1]/
// [1,1,-1,-1]).
func SpecialShiftedChebyshevPolynomialTXSOut[T DType](dst *Tensor[T], x T, n *Tensor[int64]) error {
	return outWrite("special_shifted_chebyshev_polynomial_t.x_scalar_out", dst, func() (*Tensor[T], error) {
		return specialPolyXS(x, n, func(m int64, xv float64) float64 { return chebyshevT(m, shiftedCheb(xv)) })
	})
}

// SpecialShiftedChebyshevPolynomialUXSOut writes U_n(2x−1) for scalar x into
// dst (aten::special_shifted_chebyshev_polynomial_u.x_scalar_out).
func SpecialShiftedChebyshevPolynomialUXSOut[T DType](dst *Tensor[T], x T, n *Tensor[int64]) error {
	return outWrite("special_shifted_chebyshev_polynomial_u.x_scalar_out", dst, func() (*Tensor[T], error) {
		return specialPolyXS(x, n, func(m int64, xv float64) float64 { return chebyshevU(m, shiftedCheb(xv)) })
	})
}

// SpecialShiftedChebyshevPolynomialVXSOut writes V_n(2x−1) for scalar x into
// dst (aten::special_shifted_chebyshev_polynomial_v.x_scalar_out).
func SpecialShiftedChebyshevPolynomialVXSOut[T DType](dst *Tensor[T], x T, n *Tensor[int64]) error {
	return outWrite("special_shifted_chebyshev_polynomial_v.x_scalar_out", dst, func() (*Tensor[T], error) {
		return specialPolyXS(x, n, func(m int64, xv float64) float64 { return chebyshevV(m, shiftedCheb(xv)) })
	})
}

// SpecialShiftedChebyshevPolynomialWXSOut writes W_n(2x−1) for scalar x into
// dst (aten::special_shifted_chebyshev_polynomial_w.x_scalar_out).
func SpecialShiftedChebyshevPolynomialWXSOut[T DType](dst *Tensor[T], x T, n *Tensor[int64]) error {
	return outWrite("special_shifted_chebyshev_polynomial_w.x_scalar_out", dst, func() (*Tensor[T], error) {
		return specialPolyXS(x, n, func(m int64, xv float64) float64 { return chebyshevW(m, shiftedCheb(xv)) })
	})
}

// --- list 输出件（split/unbind 的 copy_out 形态；签名裁量：dst 列表首参，
// 长度须与分块数一致——torch 探针钉） ---

// SplitCopyTensorOut writes the split_size chunks of t along dim into the
// dst list (aten::split_copy.Tensor_out; 探针 arange6 split_size=2 dim=0 →
// 两段 [0,1,2]/[3,4,5]).
func SplitCopyTensorOut[T DType](dsts []*Tensor[T], t *Tensor[T], splitSize, dim int) error {
	parts, err := SplitTensor(t, splitSize, dim)
	if err != nil {
		return err
	}
	return writeParts("split_copy.Tensor_out", dsts, parts)
}

// SplitWithSizesCopyOut writes the per-size chunks of t along dim into the
// dst list (aten::split_with_sizes_copy.out).
func SplitWithSizesCopyOut[T DType](dsts []*Tensor[T], t *Tensor[T], sizes []int, dim int) error {
	parts, err := SplitWithSizes(t, sizes, dim)
	if err != nil {
		return err
	}
	return writeParts("split_with_sizes_copy.out", dsts, parts)
}

// UnbindCopyIntOut writes the dim-unbound slices of t into the dst list
// (aten::unbind_copy.int_out; 段数 = sizes[dim]).
func UnbindCopyIntOut[T DType](dsts []*Tensor[T], t *Tensor[T], dim int) error {
	parts, err := Unbind(t, dim)
	if err != nil {
		return err
	}
	return writeParts("unbind_copy.int_out", dsts, parts)
}

// --- upsample 残尾（基核已有的 AA/area/nearest-exact 补 Out 薄壳；bicubic
// AA 前向与 lanczos AA 基核缺 → N/A，见文件头） ---

// UpsampleBilinear2dAAOut writes the antialiased bilinear resize into dst
// (aten::_upsample_bilinear2d_aa.out).
func UpsampleBilinear2dAAOut[T DType](dst, x *Tensor[T], oH, oW int, alignCorners bool) error {
	return outWrite("_upsample_bilinear2d_aa.out", dst, func() (*Tensor[T], error) {
		return UpsampleBilinear2dAA(x, oH, oW, alignCorners)
	})
}

// UpsampleInterArea2dOut writes the area resize into dst
// (aten::_upsample_inter_area2d.out).
func UpsampleInterArea2dOut[T DType](dst, x *Tensor[T], oH, oW int) error {
	return outWrite("_upsample_inter_area2d.out", dst, func() (*Tensor[T], error) {
		return UpsampleInterArea2d(x, oH, oW)
	})
}

// UpsampleNearestExact1dOut writes the nearest-exact 1-D resize into dst
// (aten::_upsample_nearest_exact1d.out; 探针 arange4 → 6:
// [0,1,1,2,3,3]).
func UpsampleNearestExact1dOut[T DType](dst, x *Tensor[T], oL int) error {
	return outWrite("_upsample_nearest_exact1d.out", dst, func() (*Tensor[T], error) {
		return UpsampleNearestExact1d(x, oL)
	})
}

// UpsampleNearestExact2dOut writes the nearest-exact 2-D resize into dst
// (aten::_upsample_nearest_exact2d.out).
func UpsampleNearestExact2dOut[T DType](dst, x *Tensor[T], oH, oW int) error {
	return outWrite("_upsample_nearest_exact2d.out", dst, func() (*Tensor[T], error) {
		return UpsampleNearestExact2d(x, oH, oW)
	})
}

// UpsampleNearestExact3dOut writes the nearest-exact 3-D resize into dst
// (aten::_upsample_nearest_exact3d.out).
func UpsampleNearestExact3dOut[T DType](dst, x *Tensor[T], oD, oH, oW int) error {
	return outWrite("_upsample_nearest_exact3d.out", dst, func() (*Tensor[T], error) {
		return UpsampleNearestExact3d(x, oD, oH, oW)
	})
}
