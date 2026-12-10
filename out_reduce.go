package gotorch

import "fmt"

// out_reduce.go：out= 写入变体系统批·第 2 段（清单 138 条）。统一约定：
//   - 签名 XxxOut(dst *Tensor[T], <基础算子参数>) error，dst 第一参；
//   - dst 为 nil 时惰性分配（沿 LinspaceOut 约定，直接返回 base 结果）；
//   - 非 nil dst 校验：形状一致 / 连续（均 ErrShapeMismatch）→ 拷入 → nil；
//   - out= 写入不携带梯度（torch out= 同样不支持 autograd —— 拷贝后 dst
//     是无图叶子；base 的 record 节点随 src 丢弃）；
//   - 仅包级函数（豁免双形态，报告注明）；
//   - .Scalar 后缀沿仓库 S 中缀惯例（Gt.Scalar_out → GtSOut）；
//   - .str_ord / .scalar / .atol_rtol 等参数化重载归并到主 Out 签名
//     （参数齐全版，注释注明归并）。
// 多输出算子按 base 返回顺序给多个 dst。跳过项见报告（3 条：无同核 base）。

// outInto 是本文件统一的 out= 写入：dst 非 nil 时校验形状一致与连续，
// 拷入数据后返回 dst；nil dst 原样返回 src（惰性分配）。
func outInto[T DType](dst, src *Tensor[T]) (*Tensor[T], error) {
	if dst == nil {
		return src, nil
	}
	if !shapeEq(dst.Impl.Sizes, src.Impl.Sizes) {
		return nil, fmt.Errorf("%w: out dst %v vs result %v", ErrShapeMismatch, dst.Impl.Sizes, src.Impl.Sizes)
	}
	if !dst.Impl.Contig {
		return nil, fmt.Errorf("%w: out dst must be contiguous, got %v", ErrShapeMismatch, dst.Impl.Sizes)
	}
	if len(dst.Impl.Data) < src.Impl.Numel {
		return nil, fmt.Errorf("%w: out dst storage %d < %d", ErrShapeMismatch, len(dst.Impl.Data), src.Impl.Numel)
	}
	copy(dst.Impl.Data, src.Impl.Data)
	return dst, nil
}

// --- 激活族 ---

// GELUOut writes the exact (erf) GELU of t into dst (aten::gelu.out).
func GELUOut[T DType](dst, t *Tensor[T]) error {
	out, err := GELU(t)
	if err != nil {
		return err
	}
	_, err = outInto(dst, out)
	return err
}

// GLUOut writes a·σ(b) from t split in half along dim into dst
// (aten::glu.out).
func GLUOut[T DType](dst, t *Tensor[T], dim int) error {
	out, err := GLU(t, dim)
	if err != nil {
		return err
	}
	_, err = outInto(dst, out)
	return err
}

// HardshrinkOut writes the hard-shrink of t into dst (aten::hardshrink.out).
func HardshrinkOut[T DType](dst, t *Tensor[T], lambd T) error {
	out, err := Hardshrink(t, lambd)
	if err != nil {
		return err
	}
	_, err = outInto(dst, out)
	return err
}

// HardsigmoidOut writes the hard sigmoid of t into dst
// (aten::hardsigmoid.out).
func HardsigmoidOut[T DType](dst, t *Tensor[T]) error {
	out, err := Hardsigmoid(t)
	if err != nil {
		return err
	}
	_, err = outInto(dst, out)
	return err
}

// HardswishOut writes the hard swish of t into dst (aten::hardswish.out).
func HardswishOut[T DType](dst, t *Tensor[T]) error {
	out, err := Hardswish(t)
	if err != nil {
		return err
	}
	_, err = outInto(dst, out)
	return err
}

// HardtanhOut writes t clamped to [minVal, maxVal] into dst
// (aten::hardtanh.out).
func HardtanhOut[T DType](dst, t *Tensor[T], minVal, maxVal T) error {
	out, err := Hardtanh(t, minVal, maxVal)
	if err != nil {
		return err
	}
	_, err = outInto(dst, out)
	return err
}

// LeakyReLUOut writes the leaky ReLU of t into dst (aten::leaky_relu.out).
func LeakyReLUOut[T DType](dst, t *Tensor[T], negativeSlope T) error {
	out, err := LeakyReLU(t, negativeSlope)
	if err != nil {
		return err
	}
	_, err = outInto(dst, out)
	return err
}

// LogSigmoidOut writes log σ(x) of t into dst (aten::log_sigmoid.out).
func LogSigmoidOut[T DType](dst, t *Tensor[T]) error {
	out, err := LogSigmoid(t)
	if err != nil {
		return err
	}
	_, err = outInto(dst, out)
	return err
}

// MishOut writes mish(t) = x·tanh(softplus(x)) into dst (aten::mish.out).
func MishOut[T DType](dst, t *Tensor[T]) error {
	out, err := Mish(t)
	if err != nil {
		return err
	}
	_, err = outInto(dst, out)
	return err
}

// --- 比较族（bool 输出：dst 是 *Tensor[bool]，比较族特例）---

// GtOut writes a > b elementwise into dst (aten::gt.Tensor_out); bool output.
func GtOut[T DType](dst *Tensor[bool], a, b *Tensor[T]) error {
	out, err := Gt(a, b)
	if err != nil {
		return err
	}
	_, err = outInto(dst, out)
	return err
}

// GtSOut writes t > s elementwise into dst (aten::gt.Scalar_out — .Scalar
// 沿仓库 S 中缀惯例归并为 GtSOut); bool output.
func GtSOut[T DType](dst *Tensor[bool], t *Tensor[T], s T) error {
	out, err := GtS(t, s)
	if err != nil {
		return err
	}
	_, err = outInto(dst, out)
	return err
}

// LeOut writes a <= b elementwise into dst (aten::le.Tensor_out); bool.
func LeOut[T DType](dst *Tensor[bool], a, b *Tensor[T]) error {
	out, err := Le(a, b)
	if err != nil {
		return err
	}
	_, err = outInto(dst, out)
	return err
}

// LeSOut writes t <= s elementwise into dst (aten::le.Scalar_out); bool.
func LeSOut[T DType](dst *Tensor[bool], t *Tensor[T], s T) error {
	out, err := LeS(t, s)
	if err != nil {
		return err
	}
	_, err = outInto(dst, out)
	return err
}

// LtOut writes a < b elementwise into dst (aten::lt.Tensor_out); bool.
func LtOut[T DType](dst *Tensor[bool], a, b *Tensor[T]) error {
	out, err := Lt(a, b)
	if err != nil {
		return err
	}
	_, err = outInto(dst, out)
	return err
}

// LtSOut writes t < s elementwise into dst (aten::lt.Scalar_out); bool.
func LtSOut[T DType](dst *Tensor[bool], t *Tensor[T], s T) error {
	out, err := LtS(t, s)
	if err != nil {
		return err
	}
	_, err = outInto(dst, out)
	return err
}

// NeOut writes a != b elementwise into dst (aten::ne.Tensor_out); bool.
func NeOut[T DType](dst *Tensor[bool], a, b *Tensor[T]) error {
	out, err := Ne(a, b)
	if err != nil {
		return err
	}
	_, err = outInto(dst, out)
	return err
}

// NeSOut writes t != s elementwise into dst (aten::ne.Scalar_out); bool.
func NeSOut[T DType](dst *Tensor[bool], t *Tensor[T], s T) error {
	out, err := NeS(t, s)
	if err != nil {
		return err
	}
	_, err = outInto(dst, out)
	return err
}

// LogicalAndOut writes a && b into dst (aten::logical_and.out); bool.
func LogicalAndOut[T DType](dst *Tensor[bool], a, b *Tensor[T]) error {
	out, err := LogicalAnd(a, b)
	if err != nil {
		return err
	}
	_, err = outInto(dst, out)
	return err
}

// LogicalNotOut writes !t into dst (aten::logical_not.out); bool.
func LogicalNotOut[T DType](dst *Tensor[bool], t *Tensor[T]) error {
	out, err := LogicalNot(t)
	if err != nil {
		return err
	}
	_, err = outInto(dst, out)
	return err
}

// LogicalOrOut writes a || b into dst (aten::logical_or.out); bool.
func LogicalOrOut[T DType](dst *Tensor[bool], a, b *Tensor[T]) error {
	out, err := LogicalOr(a, b)
	if err != nil {
		return err
	}
	_, err = outInto(dst, out)
	return err
}

// LogicalXorOut writes a ⊕ b into dst (aten::logical_xor.out); bool.
func LogicalXorOut[T DType](dst *Tensor[bool], a, b *Tensor[T]) error {
	out, err := LogicalXor(a, b)
	if err != nil {
		return err
	}
	_, err = outInto(dst, out)
	return err
}

// IsNeginfOut writes t == −Inf into dst (aten::isneginf.out); bool.
func IsNeginfOut[T DType](dst *Tensor[bool], t *Tensor[T]) error {
	out, err := IsNeginf(t)
	if err != nil {
		return err
	}
	_, err = outInto(dst, out)
	return err
}

// IsPosinfOut writes t == +Inf into dst (aten::isposinf.out); bool.
func IsPosinfOut[T DType](dst *Tensor[bool], t *Tensor[T]) error {
	out, err := IsPosinf(t)
	if err != nil {
		return err
	}
	_, err = outInto(dst, out)
	return err
}

// --- 数学/特殊函数族 ---

// HeavisideOut writes the step function into dst (aten::heaviside.out).
func HeavisideOut[T DType](dst, t, values *Tensor[T]) error {
	out, err := Heaviside(t, values)
	if err != nil {
		return err
	}
	_, err = outInto(dst, out)
	return err
}

// HypotOut writes sqrt(a²+b²) into dst (aten::hypot.out).
func HypotOut[T DType](dst, a, b *Tensor[T]) error {
	out, err := Hypot(a, b)
	if err != nil {
		return err
	}
	_, err = outInto(dst, out)
	return err
}

// I0Out writes the modified Bessel function of t into dst (aten::i0.out).
func I0Out[T DType](dst, t *Tensor[T]) error {
	out, err := I0(t)
	if err != nil {
		return err
	}
	_, err = outInto(dst, out)
	return err
}

// IgammaOut writes the regularized lower incomplete gamma γ(t,x) into dst
// (aten::igamma.out; receiver is t, x second — torch 参数序).
func IgammaOut[T DType](dst, t, x *Tensor[T]) error {
	out, err := Igamma(t, x)
	if err != nil {
		return err
	}
	_, err = outInto(dst, out)
	return err
}

// IgammacOut writes the regularized upper incomplete gamma Γ(t,x) into dst
// (aten::igammac.out).
func IgammacOut[T DType](dst, t, x *Tensor[T]) error {
	out, err := Igammac(t, x)
	if err != nil {
		return err
	}
	_, err = outInto(dst, out)
	return err
}

// LcmOut writes lcm(t,b) into dst (aten::lcm.out).
func LcmOut[T DType](dst, t, b *Tensor[T]) error {
	out, err := Lcm(t, b)
	if err != nil {
		return err
	}
	_, err = outInto(dst, out)
	return err
}

// LgammaOut writes ln Γ(t) into dst (aten::lgamma.out).
func LgammaOut[T DType](dst, t *Tensor[T]) error {
	out, err := Lgamma(t)
	if err != nil {
		return err
	}
	_, err = outInto(dst, out)
	return err
}

// LogOut writes ln(t) into dst (aten::log.out).
func LogOut[T DType](dst, t *Tensor[T]) error {
	out, err := Log(t)
	if err != nil {
		return err
	}
	_, err = outInto(dst, out)
	return err
}

// Log10Out writes log₁₀(t) into dst (aten::log10.out).
func Log10Out[T DType](dst, t *Tensor[T]) error {
	out, err := Log10(t)
	if err != nil {
		return err
	}
	_, err = outInto(dst, out)
	return err
}

// Log1pOut writes ln(1+t) into dst (aten::log1p.out).
func Log1pOut[T DType](dst, t *Tensor[T]) error {
	out, err := Log1p(t)
	if err != nil {
		return err
	}
	_, err = outInto(dst, out)
	return err
}

// Log2Out writes log₂(t) into dst (aten::log2.out).
func Log2Out[T DType](dst, t *Tensor[T]) error {
	out, err := Log2(t)
	if err != nil {
		return err
	}
	_, err = outInto(dst, out)
	return err
}

// LogAddExpOut writes log(eᵃ+eᵇ) into dst (aten::logaddexp.out).
func LogAddExpOut[T DType](dst, a, b *Tensor[T]) error {
	out, err := LogAddExp(a, b)
	if err != nil {
		return err
	}
	_, err = outInto(dst, out)
	return err
}

// LogAddExp2Out writes log₂(2ᵃ+2ᵇ) into dst (aten::logaddexp2.out).
func LogAddExp2Out[T DType](dst, a, b *Tensor[T]) error {
	out, err := LogAddExp2(a, b)
	if err != nil {
		return err
	}
	_, err = outInto(dst, out)
	return err
}

// LogitOut writes ln(p/(1−p)) into dst (aten::logit.out).
func LogitOut[T DType](dst, t *Tensor[T]) error {
	out, err := Logit(t)
	if err != nil {
		return err
	}
	_, err = outInto(dst, out)
	return err
}

// LogSumExpOut writes log Σ exp along dims into dst (aten::logsumexp.out;
// dims 参数保留).
func LogSumExpOut[T DType](dst, t *Tensor[T], dims []int, keepDims bool) error {
	out, err := LogSumExp(t, dims, keepDims)
	if err != nil {
		return err
	}
	_, err = outInto(dst, out)
	return err
}

// MvLgammaOut writes ln Γ_p(t) into dst (aten::mvlgamma.out).
func MvLgammaOut[T DType](dst, t *Tensor[T], p int) error {
	out, err := MvLgamma(t, p)
	if err != nil {
		return err
	}
	_, err = outInto(dst, out)
	return err
}

// NanToNumOut writes t with NaN/±Inf replaced into dst (aten::nan_to_num.out;
// nil 指针沿 torch 默认 0/大数).
func NanToNumOut[T DType](dst, t *Tensor[T], nan, posinf, neginf *float64) error {
	out, err := NanToNum(t, nan, posinf, neginf)
	if err != nil {
		return err
	}
	_, err = outInto(dst, out)
	return err
}

// NegOut writes −t into dst (aten::neg.out).
func NegOut[T DType](dst, t *Tensor[T]) error {
	out, err := Neg(t)
	if err != nil {
		return err
	}
	_, err = outInto(dst, out)
	return err
}

// NegativeOut is the same-kernel alias of NegOut (aten::negative.out —
// torch 注册的 negative 与 neg 同核，薄别名).
func NegativeOut[T DType](dst, t *Tensor[T]) error { return NegOut(dst, t) }

// NextAfterOut writes the next representable float step into dst
// (aten::nextafter.out).
func NextAfterOut[T DType](dst, t, b *Tensor[T]) error {
	out, err := NextAfter(t, b)
	if err != nil {
		return err
	}
	_, err = outInto(dst, out)
	return err
}

// --- 归约/统计族 ---

// MaxOut writes the global maximum (0-dim) into dst (aten::max.out).
func MaxOut[T DType](dst, t *Tensor[T]) error {
	out, err := Max(t)
	if err != nil {
		return err
	}
	_, err = outInto(dst, out)
	return err
}

// MinOut writes the global minimum (0-dim) into dst (aten::min.out).
func MinOut[T DType](dst, t *Tensor[T]) error {
	out, err := Min(t)
	if err != nil {
		return err
	}
	_, err = outInto(dst, out)
	return err
}

// MaximumOut writes elementwise max(t,b) into dst (aten::maximum.out).
func MaximumOut[T DType](dst, t, b *Tensor[T]) error {
	out, err := Maximum(t, b)
	if err != nil {
		return err
	}
	_, err = outInto(dst, out)
	return err
}

// MinimumOut writes elementwise min(t,b) into dst (aten::minimum.out).
func MinimumOut[T DType](dst, t, b *Tensor[T]) error {
	out, err := Minimum(t, b)
	if err != nil {
		return err
	}
	_, err = outInto(dst, out)
	return err
}

// MeanOut writes the mean over dims into dst (aten::mean.out).
func MeanOut[T DType](dst, t *Tensor[T], dims ...int) error {
	out, err := Mean(t, dims...)
	if err != nil {
		return err
	}
	_, err = outInto(dst, out)
	return err
}

// HistcOut writes the histogram counts into dst (aten::histc.out; int64
// 输出，dst 是 *Tensor[int64] — dtype 按算子实际输出特例).
func HistcOut[T DType](dst *Tensor[int64], t *Tensor[T], bins int, min, max float64) error {
	out, err := Histc(t, bins, min, max)
	if err != nil {
		return err
	}
	_, err = outInto(dst, out)
	return err
}

// MultinomialOut writes numSamples drawn indices into dst
// (aten::multinomial.out; int64 输出特例).
func MultinomialOut[T DType](dst *Tensor[int64], probs *Tensor[T], numSamples int, replacement bool) error {
	out, err := Multinomial(probs, numSamples, replacement)
	if err != nil {
		return err
	}
	_, err = outInto(dst, out)
	return err
}

// NanMeanOut writes the NaN-skipping mean over dims into dst
// (aten::nanmean.out).
func NanMeanOut[T DType](dst, t *Tensor[T], dims []int) error {
	out, err := NanMean(t, dims)
	if err != nil {
		return err
	}
	_, err = outInto(dst, out)
	return err
}

// NanSumOut writes the NaN-skipping sum over dims into dst
// (aten::nansum.out).
func NanSumOut[T DType](dst, t *Tensor[T], dims []int) error {
	out, err := NanSum(t, dims)
	if err != nil {
		return err
	}
	_, err = outInto(dst, out)
	return err
}

// NanQuantileOut writes the NaN-skipping quantile(s) into dst
// (aten::nanquantile.out 与 .scalar_out 归并 — q 统一为切片，标量重载由
// 单元素切片表达).
func NanQuantileOut[T DType](dst, t *Tensor[T], q []float64, dim int) error {
	out, err := NanQuantile(t, q, dim)
	if err != nil {
		return err
	}
	_, err = outInto(dst, out)
	return err
}

// NuclearNormOut writes the nuclear (trace) norm into dst
// (aten::nuclear_norm.out).
func NuclearNormOut[T DType](dst, t *Tensor[T], dims []int, keepdims bool) error {
	out, err := NuclearNorm(t, dims, keepdims)
	if err != nil {
		return err
	}
	_, err = outInto(dst, out)
	return err
}

// NonZeroOut writes the [N,2] coordinate pairs of non-zeros into dst
// (aten::nonzero.out; int64 输出特例).
func NonZeroOut[T DType](dst *Tensor[int64], x *Tensor[T]) error {
	out, err := NonZero(x)
	if err != nil {
		return err
	}
	_, err = outInto(dst, out)
	return err
}

// --- 矩阵乘/线性代数薄壳 ---

// MatMulOut writes a@b into dst (aten::matmul.out).
func MatMulOut[T DType](dst, a, b *Tensor[T]) error {
	out, err := MatMul(a, b)
	if err != nil {
		return err
	}
	_, err = outInto(dst, out)
	return err
}

// MMOut writes the 2-D product a@b into dst (aten::mm.out).
func MMOut[T DType](dst, a, b *Tensor[T]) error {
	out, err := MM(a, b)
	if err != nil {
		return err
	}
	_, err = outInto(dst, out)
	return err
}

// MvOut writes mat@vec into dst (aten::mv.out).
func MvOut[T DType](dst, mat, vec *Tensor[T]) error {
	out, err := Mv(mat, vec)
	if err != nil {
		return err
	}
	_, err = outInto(dst, out)
	return err
}

// InnerOut writes the inner product into dst (aten::inner.out).
func InnerOut[T DType](dst, a, b *Tensor[T]) error {
	out, err := Inner(a, b)
	if err != nil {
		return err
	}
	_, err = outInto(dst, out)
	return err
}

// OuterOut writes the outer product into dst (aten::outer.out).
func OuterOut[T DType](dst, a, b *Tensor[T]) error {
	out, err := Outer(a, b)
	if err != nil {
		return err
	}
	_, err = outInto(dst, out)
	return err
}

// GerOut writes the outer product into dst (aten::ger.out — deprecated
// alias of outer; base Ger 同核薄别名，注释沿 Ger).
func GerOut[T DType](dst, a, b *Tensor[T]) error {
	out, err := Ger(a, b)
	if err != nil {
		return err
	}
	_, err = outInto(dst, out)
	return err
}

// KronOut writes the Kronecker product into dst (aten::kron.out).
func KronOut[T DType](dst, a, b *Tensor[T]) error {
	out, err := Kron(a, b)
	if err != nil {
		return err
	}
	_, err = outInto(dst, out)
	return err
}

// LinearOut writes x@Wᵀ+b into dst (aten::linear.out; bias 可 nil).
func LinearOut[T DType](dst, input, weight, bias *Tensor[T]) error {
	out, err := Linear(input, weight, bias)
	if err != nil {
		return err
	}
	_, err = outInto(dst, out)
	return err
}

// --- linalg 族 ---

// CholeskyOut writes the Cholesky factor into dst (aten::linalg_cholesky.out).
func CholeskyOut[T DType](dst, t *Tensor[T], upper bool) error {
	out, err := Cholesky(t, upper)
	if err != nil {
		return err
	}
	_, err = outInto(dst, out)
	return err
}

// CondOut writes the condition number into dst (aten::linalg_cond.out).
func CondOut[T DType](dst, t *Tensor[T], p string, pNum float64, useNum bool) error {
	out, err := Cond(t, p, pNum, useNum)
	if err != nil {
		return err
	}
	_, err = outInto(dst, out)
	return err
}

// LinalgCrossOut writes a×b along dim into dst (aten::linalg_cross.out).
func LinalgCrossOut[T DType](dst, a, b *Tensor[T], dim int) error {
	out, err := LinalgCross(a, b, dim)
	if err != nil {
		return err
	}
	_, err = outInto(dst, out)
	return err
}

// DetOut writes the determinant into dst (aten::linalg_det.out).
func DetOut[T DType](dst, t *Tensor[T]) error {
	out, err := Det(t)
	if err != nil {
		return err
	}
	_, err = outInto(dst, out)
	return err
}

// EigOut writes the (eigenvalues, eigenvectors) pair into dstW/dstV
// (aten::linalg_eig.out; C 是复数输出 dtype — 双类型沿 Eig 先例).
func EigOut[T, C DType](dstW, dstV *Tensor[C], t *Tensor[T]) error {
	w, v, err := Eig[T, C](t)
	if err != nil {
		return err
	}
	if _, err := outInto(dstW, w); err != nil {
		return err
	}
	_, err = outInto(dstV, v)
	return err
}

// EigvalsOut writes the eigenvalues into dst (aten::linalg_eigvals.out).
func EigvalsOut[T, C DType](dst *Tensor[C], t *Tensor[T]) error {
	out, err := Eigvals[T, C](t)
	if err != nil {
		return err
	}
	_, err = outInto(dst, out)
	return err
}

// EigvalshOut writes the Hermitian eigenvalues (ascending) into dst
// (aten::linalg_eigvalsh.out).
func EigvalshOut[T DType](dst, t *Tensor[T], uplo string) error {
	out, err := Eigvalsh(t, uplo)
	if err != nil {
		return err
	}
	_, err = outInto(dst, out)
	return err
}

// HouseholderProductOut writes Q = ∏ Hᵢ from packed (a, tau) into dst
// (aten::linalg_householder_product.out).
func HouseholderProductOut[T DType](dst, a, tau *Tensor[T]) error {
	out, err := HouseholderProduct(a, tau)
	if err != nil {
		return err
	}
	_, err = outInto(dst, out)
	return err
}

// OrgqrOut is the same-kernel alias of HouseholderProductOut
// (aten::orgqr.out — LAPACK orgqr 旧名，同核薄别名).
func OrgqrOut[T DType](dst, a, tau *Tensor[T]) error { return HouseholderProductOut(dst, a, tau) }

// InvOut writes the matrix inverse into dst (aten::inverse.out).
func InvOut[T DType](dst, t *Tensor[T]) error {
	out, err := Inv(t)
	if err != nil {
		return err
	}
	_, err = outInto(dst, out)
	return err
}

// LinalgInvOut is the same-kernel alias of InvOut
// (aten::linalg_inv.out — 与 inverse 同核，薄别名).
func LinalgInvOut[T DType](dst, t *Tensor[T]) error { return InvOut(dst, t) }

// LdlFactorOut writes the packed LDLᵀ (LD, pivots) into dst/dstPiv
// (aten::linalg_ldl_factor.out; piv int64).
func LdlFactorOut[T DType](dst *Tensor[T], dstPiv *Tensor[int64], t *Tensor[T]) error {
	ld, piv, err := LdlFactor(t)
	if err != nil {
		return err
	}
	if _, err := outInto(dst, ld); err != nil {
		return err
	}
	_, err = outInto(dstPiv, piv)
	return err
}

// LdlSolveOut writes the LDLᵀ solve X = A⁻¹B into dst
// (aten::linalg_ldl_solve.out; torch 参数序 ldl_solve(LD, piv, B)).
func LdlSolveOut[T DType](dst, ld, piv, b *Tensor[T]) error {
	out, err := LdlSolve(ld, piv, b)
	if err != nil {
		return err
	}
	_, err = outInto(dst, out)
	return err
}

// LstsqOut writes the least-squares (solution, rank, residuals, singular
// values) into the four dsts in torch 返回序 (aten::linalg_lstsq.out;
// rank int64 特例).
func LstsqOut[T DType](dstSol *Tensor[T], dstRank *Tensor[int64], dstResid, dstSV *Tensor[T], t, b *Tensor[T], driver string) error {
	sol, rank, resid, sv, err := Lstsq(t, b, driver)
	if err != nil {
		return err
	}
	if _, err := outInto(dstSol, sol); err != nil {
		return err
	}
	if _, err := outInto(dstRank, rank); err != nil {
		return err
	}
	if resid != nil {
		if _, err := outInto(dstResid, resid); err != nil {
			return err
		}
	}
	if sv != nil {
		if _, err := outInto(dstSV, sv); err != nil {
			return err
		}
	}
	return nil
}

// LuOut writes the (P, L, U) factorization with A = P·L·U into the three
// dsts (aten::linalg_lu.out; LuP 同核).
func LuOut[T DType](dstP, dstL, dstU, t *Tensor[T]) error {
	p, l, u, err := Lu(t)
	if err != nil {
		return err
	}
	if _, err := outInto(dstP, p); err != nil {
		return err
	}
	if _, err := outInto(dstL, l); err != nil {
		return err
	}
	_, err = outInto(dstU, u)
	return err
}

// LuFactorOut writes the packed (LU, pivots) into dst/dstPiv
// (aten::linalg_lu_factor.out; piv int64).
func LuFactorOut[T DType](dst *Tensor[T], dstPiv *Tensor[int64], t *Tensor[T]) error {
	lu, piv, err := LuFactor(t)
	if err != nil {
		return err
	}
	if _, err := outInto(dst, lu); err != nil {
		return err
	}
	_, err = outInto(dstPiv, piv)
	return err
}

// LuFactorExOut writes the packed (LU, pivots, info) into the three dsts
// (aten::linalg_lu_factor_ex.out; piv/info int64).
func LuFactorExOut[T DType](dst *Tensor[T], dstPiv, dstInfo *Tensor[int64], t *Tensor[T]) error {
	lu, piv, info, err := LuFactorEx(t)
	if err != nil {
		return err
	}
	if _, err := outInto(dst, lu); err != nil {
		return err
	}
	if _, err := outInto(dstPiv, piv); err != nil {
		return err
	}
	_, err = outInto(dstInfo, info)
	return err
}

// LuSolveOut writes the LU solve X = A⁻¹B into dst (aten::lu_solve.out;
// torch 参数序 lu_solve(LU, piv, B)).
func LuSolveOut[T DType](dst, lu, piv, b *Tensor[T]) error {
	out, err := LuSolve(lu, piv, b)
	if err != nil {
		return err
	}
	_, err = outInto(dst, out)
	return err
}

// LuUnpackOut writes the (P, L, U) unpack into the three dsts
// (aten::lu_unpack.out).
func LuUnpackOut[T DType](dstP, dstL, dstU, lu, piv *Tensor[T]) error {
	p, l, u, err := LuUnpack(lu, piv)
	if err != nil {
		return err
	}
	if _, err := outInto(dstP, p); err != nil {
		return err
	}
	if _, err := outInto(dstL, l); err != nil {
		return err
	}
	_, err = outInto(dstU, u)
	return err
}

// LinalgMatmulOut writes torch.linalg.matmul(a,b) into dst
// (aten::linalg_matmul.out; MatMul 同核).
func LinalgMatmulOut[T DType](dst, a, b *Tensor[T]) error {
	out, err := LinalgMatmul(a, b)
	if err != nil {
		return err
	}
	_, err = outInto(dst, out)
	return err
}

// MatrixNormOut writes the matrix norm into dst (aten::linalg_matrix_norm.out
// — .str_ord_out 的字符串/数值 ord 重载归并入主签名参数齐全版).
func MatrixNormOut[T DType](dst, t *Tensor[T], ord string, ordNum float64, useNum, keepdim bool) error {
	out, err := MatrixNorm(t, ord, ordNum, useNum, keepdim)
	if err != nil {
		return err
	}
	_, err = outInto(dst, out)
	return err
}

// MatrixPowerOut writes Aⁿ into dst (aten::matrix_power.out).
func MatrixPowerOut[T DType](dst, t *Tensor[T], n int) error {
	out, err := MatrixPower(t, n)
	if err != nil {
		return err
	}
	_, err = outInto(dst, out)
	return err
}

// LinalgMatrixPowerOut is the same-kernel alias of MatrixPowerOut
// (aten::linalg_matrix_power.out — torch 双注册名，薄别名).
func LinalgMatrixPowerOut[T DType](dst, t *Tensor[T], n int) error {
	return MatrixPowerOut(dst, t, n)
}

// MatrixRankOut writes the rank into dst (aten::linalg_matrix_rank.out 与
// .atol_rtol_float_out 归并 — torch 的 atol/rtol float 对并入仓库 base 的
// (tol, useTol) 参数；int64 输出特例).
func MatrixRankOut[T DType](dst *Tensor[int64], t *Tensor[T], tol float64, useTol bool) error {
	out, err := MatrixRank(t, tol, useTol)
	if err != nil {
		return err
	}
	_, err = outInto(dst, out)
	return err
}

// MatrixRankTolTensorOut writes the rank with a tensor tolerance into dst
// (aten::linalg_matrix_rank.atol_rtol_tensor_out 与 .out_tol_tensor 归并 —
// tol 张量取首元素；int64 输出特例).
func MatrixRankTolTensorOut[T DType](dst *Tensor[int64], t *Tensor[T], tol *Tensor[float64]) error {
	if tol == nil || tol.Impl.Numel != 1 {
		return fmt.Errorf("%w: matrix_rank tol tensor must hold exactly 1 element", ErrShapeMismatch)
	}
	out, err := MatrixRank(t, asFloat64(flatValue(tol, 0)), true)
	if err != nil {
		return err
	}
	_, err = outInto(dst, out)
	return err
}

// MultiDotOut writes the chained product into dst (aten::linalg_multi_dot.out).
func MultiDotOut[T DType](dst *Tensor[T], mats []*Tensor[T]) error {
	out, err := MultiDot(mats)
	if err != nil {
		return err
	}
	_, err = outInto(dst, out)
	return err
}

// LinalgNormOut writes the vector/matrix norm into dst
// (aten::linalg_norm.out — ord 字符串/数值重载归并入参数齐全版).
func LinalgNormOut[T DType](dst, t *Tensor[T], ord string, ordNum float64, useNum bool, dims []int, keepdim bool) error {
	out, err := LinalgNorm(t, ord, ordNum, useNum, dims, keepdim)
	if err != nil {
		return err
	}
	_, err = outInto(dst, out)
	return err
}

// LinalgVectorNormOut writes the vector norm into dst
// (aten::linalg_vector_norm.out).
func LinalgVectorNormOut[T DType](dst, t *Tensor[T], ord float64, dims []int, keepdim bool) error {
	out, err := LinalgVectorNorm(t, ord, dims, keepdim)
	if err != nil {
		return err
	}
	_, err = outInto(dst, out)
	return err
}

// PinvOut writes the pseudo-inverse into dst (aten::linalg_pinv.out —
// torch 默认容差路径).
func PinvOut[T DType](dst, t *Tensor[T]) error {
	out, err := Pinv(t, 0, 0, 0, false, false, false)
	if err != nil {
		return err
	}
	_, err = outInto(dst, out)
	return err
}

// PinvAtolRtolFloatOut writes the pseudo-inverse with float rtol/atol into
// dst (aten::linalg_pinv.atol_rtol_float_out; useRcond=false useTol=true
// 沿 base 语义).
func PinvAtolRtolFloatOut[T DType](dst, t *Tensor[T], rtol, atol float64, hermitian bool) error {
	out, err := Pinv(t, 0, rtol, atol, false, true, hermitian)
	if err != nil {
		return err
	}
	_, err = outInto(dst, out)
	return err
}

// PinvAtolRtolTensorOut writes the pseudo-inverse with tensor rtol/atol into
// dst (aten::linalg_pinv.atol_rtol_tensor_out — 0-dim 张量取首元素).
func PinvAtolRtolTensorOut[T DType](dst, t *Tensor[T], rtol, atol *Tensor[float64]) error {
	if rtol == nil || atol == nil || rtol.Impl.Numel != 1 || atol.Impl.Numel != 1 {
		return fmt.Errorf("%w: pinv rtol/atol tensors must hold exactly 1 element", ErrShapeMismatch)
	}
	out, err := Pinv(t, 0, asFloat64(flatValue(rtol, 0)), asFloat64(flatValue(atol, 0)), false, true, false)
	if err != nil {
		return err
	}
	_, err = outInto(dst, out)
	return err
}

// PolarOut writes the (P, U) polar decomposition into the two dsts
// (aten::linalg_polar.out).
func PolarOut[T DType](dstP, dstU, t *Tensor[T]) error {
	p, u, err := Polar(t)
	if err != nil {
		return err
	}
	if _, err := outInto(dstP, p); err != nil {
		return err
	}
	_, err = outInto(dstU, u)
	return err
}

// QrOut writes the (Q, R) factorization into the two dsts
// (aten::linalg_qr.out).
func QrOut[T DType](dstQ, dstR, t *Tensor[T], complete bool) error {
	q, r, err := Qr(t, complete)
	if err != nil {
		return err
	}
	if _, err := outInto(dstQ, q); err != nil {
		return err
	}
	_, err = outInto(dstR, r)
	return err
}

// SlogdetOut writes the (sign, logabsdet) pair into the two dsts
// (aten::linalg_slogdet.out).
func SlogdetOut[T DType](dstSign, dstLogabs, t *Tensor[T]) error {
	sign, logabs, err := Slogdet(t)
	if err != nil {
		return err
	}
	if _, err := outInto(dstSign, sign); err != nil {
		return err
	}
	_, err = outInto(dstLogabs, logabs)
	return err
}

// SolveOut writes the square solve X = A⁻¹B into dst (aten::linalg_solve.out).
func SolveOut[T DType](dst, t, b *Tensor[T]) error {
	out, err := Solve(t, b)
	if err != nil {
		return err
	}
	_, err = outInto(dst, out)
	return err
}

// SolveExOut writes the (solution, info) pair into dst/dstInfo
// (aten::linalg_solve_ex.out; info int64).
func SolveExOut[T DType](dst *Tensor[T], dstInfo *Tensor[int64], t, b *Tensor[T]) error {
	sol, info, err := SolveEx(t, b)
	if err != nil {
		return err
	}
	if _, err := outInto(dst, sol); err != nil {
		return err
	}
	_, err = outInto(dstInfo, info)
	return err
}

// SolveTriangularOut writes the triangular solve into dst
// (aten::linalg_solve_triangular.out).
func SolveTriangularOut[T DType](dst, t, b *Tensor[T], upper, left, unitriangular bool) error {
	out, err := SolveTriangular(t, b, upper, left, unitriangular)
	if err != nil {
		return err
	}
	_, err = outInto(dst, out)
	return err
}

// SvdvalsOut writes the singular values into dst (aten::linalg_svdvals.out).
func SvdvalsOut[T DType](dst, t *Tensor[T]) error {
	out, err := Svdvals(t)
	if err != nil {
		return err
	}
	_, err = outInto(dst, out)
	return err
}

// TensorinvOut writes the tensor inverse into dst (aten::linalg_tensorinv.out).
func TensorinvOut[T DType](dst, t *Tensor[T], ind int) error {
	out, err := Tensorinv(t, ind)
	if err != nil {
		return err
	}
	_, err = outInto(dst, out)
	return err
}

// TensorsolveOut writes the tensor solve into dst
// (aten::linalg_tensorsolve.out).
func TensorsolveOut[T DType](dst, a, b *Tensor[T]) error {
	out, err := Tensorsolve(a, b)
	if err != nil {
		return err
	}
	_, err = outInto(dst, out)
	return err
}

// VecdotOut writes the dot product along dim into dst
// (aten::linalg_vecdot.out).
func VecdotOut[T DType](dst, a, b *Tensor[T], dim int) error {
	out, err := Vecdot(a, b, dim)
	if err != nil {
		return err
	}
	_, err = outInto(dst, out)
	return err
}

// --- 创建/序列族 ---

// LinspaceTOut writes Tensor-bound linspace values into dst
// (aten::linspace.Tensor_Tensor_out).
func LinspaceTOut[T Float](dst, start, end *Tensor[T], steps int) error {
	out, err := LinspaceT(start, end, steps)
	if err != nil {
		return err
	}
	_, err = outInto(dst, out)
	return err
}

// LogspaceOut writes base^linspace values into dst (aten::logspace.out;
// base 显式，参数齐全版)。LogspaceBase 本身即 out 形态（dst 第一参），
// 直接透传.
func LogspaceOut[T Float](dst *Tensor[T], start, stop float64, steps int, base float64) error {
	_, err := LogspaceBase(dst, start, stop, steps, base)
	return err
}

// LogspaceTOut writes Tensor-bound logspace values into dst
// (aten::logspace.Tensor_Tensor_out).
func LogspaceTOut[T Float](dst, start, end *Tensor[T], steps int, base float64) error {
	out, err := LogspaceT(start, end, steps, base)
	if err != nil {
		return err
	}
	_, err = outInto(dst, out)
	return err
}

// OnesOut writes a one-filled tensor of the given sizes into dst
// (aten::ones.out).
func OnesOut[T DType](dst *Tensor[T], sizes ...int) error {
	out, err := Ones[T](sizes...)
	if err != nil {
		return err
	}
	_, err = outInto(dst, out)
	return err
}

// NormalTensorFloatOut writes N(mean, std) samples into dst
// (aten::normal.Tensor_float_out — std 为标量的重载；mean 张量定形状，
// std=0 确定性填 mean). RNG 采样，非可微.
func NormalTensorFloatOut[T DType](dst, mean *Tensor[T], std float64) error {
	out, err := Normal(mean, scalarTensor(fromFloat64[T](std)))
	if err != nil {
		return err
	}
	_, err = outInto(dst, out)
	return err
}

// --- 形状/堆叠/索引族 ---

// HStackOut writes the horizontal stack into dst (aten::hstack.out).
func HStackOut[T DType](dst *Tensor[T], tensors []*Tensor[T]) error {
	out, err := HStack(tensors)
	if err != nil {
		return err
	}
	_, err = outInto(dst, out)
	return err
}

// Im2colOut writes the image-to-column gather into dst (aten::im2col.out).
func Im2colOut[T DType](dst, input *Tensor[T], kernelSize, stride, padding, dilation []int) error {
	out, err := Im2col(input, kernelSize, stride, padding, dilation)
	if err != nil {
		return err
	}
	_, err = outInto(dst, out)
	return err
}

// IndexTensorOut writes the advanced-indexed gather into dst
// (aten::index.Tensor_out).
func IndexTensorOut[T DType](dst, x *Tensor[T], indices []*Tensor[int64]) error {
	out, err := IndexTensor(x, indices)
	if err != nil {
		return err
	}
	_, err = outInto(dst, out)
	return err
}

// IndexAddOut writes x with source added at indices along dim into dst
// (aten::index_add.out).
func IndexAddOut[T DType](dst, x *Tensor[T], dim int, indices *Tensor[int64], source *Tensor[T]) error {
	out, err := IndexAdd(x, dim, indices, source)
	if err != nil {
		return err
	}
	_, err = outInto(dst, out)
	return err
}

// IndexCopyOut writes x with source copied at indices along dim into dst
// (aten::index_copy.out).
func IndexCopyOut[T DType](dst, x *Tensor[T], dim int, index *Tensor[int64], src *Tensor[T]) error {
	out, err := IndexCopy(x, dim, index, src)
	if err != nil {
		return err
	}
	_, err = outInto(dst, out)
	return err
}

// IndexReduceOut writes x reduced with src at indices into dst
// (aten::index_reduce.out).
func IndexReduceOut[T DType](dst, x *Tensor[T], dim int, index *Tensor[int64], src *Tensor[T], reduce string, includeSelf bool) error {
	out, err := IndexReduce(x, dim, index, src, reduce, includeSelf)
	if err != nil {
		return err
	}
	_, err = outInto(dst, out)
	return err
}

// IndexSelectOut writes the selected rows/channels into dst
// (aten::index_select.out).
func IndexSelectOut[T DType](dst, x *Tensor[T], dim int, indices *Tensor[int64]) error {
	out, err := IndexSelect(x, dim, indices)
	if err != nil {
		return err
	}
	_, err = outInto(dst, out)
	return err
}

// MaskedSelectOut writes the mask-selected elements into dst
// (aten::masked_select.out; 变长输出 — dst 存储须 ≥ 选中数).
func MaskedSelectOut[T DType](dst, t *Tensor[T], mask *Tensor[bool]) error {
	out, err := MaskedSelect(t, mask)
	if err != nil {
		return err
	}
	_, err = outInto(dst, out)
	return err
}

// MsortOut writes the dim-0 sorted rows into dst (aten::msort.out).
func MsortOut[T DType](dst, t *Tensor[T]) error {
	out, err := Msort(t)
	if err != nil {
		return err
	}
	_, err = outInto(dst, out)
	return err
}

// NarrowCopyOut writes the materialized narrow into dst
// (aten::narrow_copy.out).
func NarrowCopyOut[T DType](dst, t *Tensor[T], dim, start, length int) error {
	out, err := NarrowCopy(t, dim, start, length)
	if err != nil {
		return err
	}
	_, err = outInto(dst, out)
	return err
}

// MaxPool2dWithIndicesOut writes the (values, indices) pool pair into
// dst/dstIdx (aten::max_pool2d_with_indices.out; indices int64 特例).
func MaxPool2dWithIndicesOut[T DType](dst *Tensor[T], dstIdx *Tensor[int64], x *Tensor[T], kernel, stride []int, padding, dilation int) error {
	out, idx, err := MaxPool2dWithIndices(x, kernel, stride, padding, dilation)
	if err != nil {
		return err
	}
	if _, err := outInto(dst, out); err != nil {
		return err
	}
	_, err = outInto(dstIdx, idx)
	return err
}

// MaxPool3dWithIndicesOut writes the (values, indices) pool pair into
// dst/dstIdx (aten::max_pool3d_with_indices.out).
func MaxPool3dWithIndicesOut[T DType](dst *Tensor[T], dstIdx *Tensor[int64], x *Tensor[T], kernel, stride []int, padding, dilation int) error {
	out, idx, err := MaxPool3dWithIndices(x, kernel, stride, padding, dilation)
	if err != nil {
		return err
	}
	if _, err := outInto(dst, out); err != nil {
		return err
	}
	_, err = outInto(dstIdx, idx)
	return err
}

// MaxUnpool2dOut writes the un-pooled scatter into dst
// (aten::max_unpool2d.out).
func MaxUnpool2dOut[T DType](dst, input *Tensor[T], indices *Tensor[int64], outputSize []int) error {
	out, err := MaxUnpool2d(input, indices, outputSize)
	if err != nil {
		return err
	}
	_, err = outInto(dst, out)
	return err
}

// MaxUnpool3dOut writes the un-pooled scatter into dst
// (aten::max_unpool3d.out).
func MaxUnpool3dOut[T DType](dst, input *Tensor[T], indices *Tensor[int64], outputSize []int) error {
	out, err := MaxUnpool3d(input, indices, outputSize)
	if err != nil {
		return err
	}
	_, err = outInto(dst, out)
	return err
}

// --- 损失族 ---

// MseLossOut writes mean/sum/none of (input−target)² into dst
// (aten::mse_loss.out — 根包无独立 base，沿 nn.MSELoss 的 Sub/Mul/归约组合
// 同式复现；根包不能 import nn（反向依赖），故在根包以基础算子组合).
func MseLossOut[T DType](dst, input, target *Tensor[T], reduction Reduction) error {
	diff, err := input.Sub(target)
	if err != nil {
		return err
	}
	sq, err := diff.Mul(diff)
	if err != nil {
		return err
	}
	var out *Tensor[T]
	switch reduction {
	case ReduceSum:
		out, err = sq.Sum()
	case ReduceNone:
		out = sq
	default:
		out, err = sq.Mean()
	}
	if err != nil {
		return err
	}
	_, err = outInto(dst, out)
	return err
}

// HuberLossOut writes mean/sum/none of the Huber loss into dst
// (aten::huber_loss.out). 根包无 nn.HuberLoss 同名 base（nn 不可反向导入），
// 复用根包 SmoothL1Loss 内核 + 恒等式 huber(d,δ) = δ·smooth_l1(d,δ)
// （|d|<δ: δ·0.5d²/δ = 0.5d²；否则 δ·(|d|−δ/2)，逐元素严格成立，线性
// reduction 可交换）.
func HuberLossOut[T DType](dst, input, target *Tensor[T], delta float64, reduction Reduction) error {
	if delta <= 0 {
		return fmt.Errorf("%w: huber_loss delta %v must be > 0", ErrDimInvalid, delta)
	}
	elem, err := SmoothL1Loss(input, target, delta, reduction)
	if err != nil {
		return err
	}
	scaled, err := elem.MulS(fromFloat64[T](delta))
	if err != nil {
		return err
	}
	_, err = outInto(dst, scaled)
	return err
}

// MultilabelMarginLossOut writes the multi-label margin loss into dst
// (aten::multilabel_margin_loss.out).
func MultilabelMarginLossOut[T DType](dst, input, target *Tensor[T], reduction Reduction) error {
	out, err := MultilabelMarginLoss(input, target, reduction)
	if err != nil {
		return err
	}
	_, err = outInto(dst, out)
	return err
}

// NllLossOut writes the [N,C] negative log likelihood into dst
// (aten::nll_loss.out — 根包 NllLossNd 统一核覆盖 [N,C] 与 [N,C,d1,...]).
func NllLossOut[T DType](dst, input, target, weight *Tensor[T], ignoreIndex int64, reduction Reduction) error {
	out, err := NllLossNd(input, target, weight, ignoreIndex, reduction)
	if err != nil {
		return err
	}
	_, err = outInto(dst, out)
	return err
}

// NllLoss2dOut writes the spatial [N,C,H,W] NLL into dst
// (aten::nll_loss2d.out).
func NllLoss2dOut[T DType](dst, input, target, weight *Tensor[T], ignoreIndex int64, reduction Reduction) error {
	out, err := NllLoss2d(input, target, weight, ignoreIndex, reduction)
	if err != nil {
		return err
	}
	_, err = outInto(dst, out)
	return err
}

// NllLossForwardOut writes the (loss, total_weight) forward pair into
// dst/dstWeight (aten::nll_loss_forward.output — forward 的输出 overload；
// reduction 沿 aten 枚举 0=mean 1=sum 2=none).
func NllLossForwardOut[T DType](dst, dstWeight, input, target, weight *Tensor[T], reduction int, ignoreIndex int64) error {
	loss, tw, err := NllLossForward(input, target, weight, reduction, ignoreIndex)
	if err != nil {
		return err
	}
	if _, err := outInto(dst, loss); err != nil {
		return err
	}
	_, err = outInto(dstWeight, tw)
	return err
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
