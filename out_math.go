package gotorch

import "fmt"

// out_math.go：out= 写入变体族（aten *.out，清单 out_t1.txt 138 条，第 1 段
// abs→ge）。统一约定：XxxOut(dst, <与基础算子完全一致的参数>) error —— 先调
// 基础算子得 res，再校验 dst 非 nil、res.Shape()==dst.Shape()（ErrShapeMismatch
// 包装）、dst 连续（IsContiguous；本族只支持连续 dst，非连续报错），随后按
// 逻辑序把 res 逐元素写进 dst（writeFlat，offset/stride 感知），返回 nil。
// 本族仅包级函数：out= 是缓冲写入 API 变体，方法形态对本批豁免（AGENTS 双
// 形态约定的裁量，随任务报告注明）。dtype 不匹配在本仓库是编译期错误（类型
// 参数钉死），无运行时形态。
// 别名薄壳：absolute→abs、arccos/arccosh/arcsin/arcsinh/arctan/arctan2/
// arctanh→acos/acosh/asin/asinh/atan/atan2/atanh、concat/concatenate→cat、
// clip→clamp（functional.py 别名），复用同核实现。
// 跳过（4 条，随报告列明）：aminmax.out（mn+mx 双输出）、cummax.out /
// cummin.out（values+indices 双输出）、binary_cross_entropy.out（基础算子
// BCELoss 在 nn 包，根包 import nn 成环）。

// outWrite runs the base kernel f and copies its logical elements into dst
// (shared out= body: nil/shape/contiguity validation then writeFlat copy).
func OutWrite[T DType](name string, dst *Tensor[T], f func() (*Tensor[T], error)) error {
	if dst == nil {
		return fmt.Errorf("%w: %s: dst must not be nil", ErrShapeMismatch, name)
	}
	res, err := f()
	if err != nil {
		return err
	}
	if !shapeEq(res.Impl.Sizes, dst.Impl.Sizes) {
		return fmt.Errorf("%w: %s: result shape %v does not match dst shape %v", ErrShapeMismatch, name, res.Impl.Sizes, dst.Impl.Sizes)
	}
	if !dst.IsContiguous() {
		return fmt.Errorf("%w: %s: dst must be contiguous (out= supports contiguous dst only)", ErrShapeMismatch, name)
	}
	i := 0
	for v := range res.IterSeq() {
		dst.WriteFlat(i, v)
		i++
	}
	return nil
}

// --- fused matmul / 拼接 / 内部件 ---

// AddMMActivationOut writes the fused addmm+activation into dst
// (aten::_addmm_activation.out).
func AddMMActivationOut[T DType](dst *Tensor[T], beta, alpha T, m1, m2, input *Tensor[T], useGELU bool) error {
	return outWrite("_addmm_activation.out", dst, func() (*Tensor[T], error) {
		return AddMMActivation(beta, alpha, m1, m2, input, useGELU)
	})
}

// ChunkCatOut writes the chunk-concat result into dst (aten::_chunk_cat.out;
// 参数序沿仓库 ChunkCat：numChunks 在前，torch 侧为 dim, num_chunks).
func ChunkCatOut[T DType](dst *Tensor[T], tensors []*Tensor[T], numChunks, dim int) error {
	return outWrite("_chunk_cat.out", dst, func() (*Tensor[T], error) {
		return ChunkCat(tensors, numChunks, dim)
	})
}

// LinearCombinationOut writes Σ_c tensors·coeffs into dst
// (aten::_compute_linear_combination.out；仓库基名 LinearCombination).
func LinearCombinationOut[T DType](dst *Tensor[T], tensors, coeffs *Tensor[T]) error {
	return outWrite("_compute_linear_combination.out", dst, func() (*Tensor[T], error) {
		return LinearCombination(tensors, coeffs)
	})
}

// LogSoftmaxOut writes log_softmax(t, dim) into dst (aten::_log_softmax.out).
func LogSoftmaxOut[T DType](dst *Tensor[T], t *Tensor[T], dim int) error {
	return outWrite("_log_softmax.out", dst, func() (*Tensor[T], error) { return LogSoftmax(t, dim) })
}

// LogCumSumExpOut writes the cumulative log-sum-exp into dst
// (aten::_logcumsumexp.out).
func LogCumSumExpOut[T DType](dst *Tensor[T], t *Tensor[T], dim int) error {
	return outWrite("_logcumsumexp.out", dst, func() (*Tensor[T], error) { return LogCumSumExp(t, dim) })
}

// SoftmaxOut writes softmax(t, dim) into dst (aten::_softmax.out).
func SoftmaxOut[T DType](dst *Tensor[T], t *Tensor[T], dim int) error {
	return outWrite("_softmax.out", dst, func() (*Tensor[T], error) { return Softmax(t, dim) })
}

// --- 一元数学（float 内核，int 落地沿基础算子行为） ---

// AbsOut writes |t| into dst (aten::abs.out); kernel Abs.
func AbsOut[T DType](dst, t *Tensor[T]) error {
	return outWrite("abs.out", dst, func() (*Tensor[T], error) { return Abs(t) })
}

// AbsoluteOut is torch's absolute.out — documented alias of AbsOut.
func AbsoluteOut[T DType](dst, t *Tensor[T]) error { return AbsOut(dst, t) }

// AcosOut writes arccos into dst (aten::acos.out); kernel Acos.
func AcosOut[T DType](dst, t *Tensor[T]) error {
	return outWrite("acos.out", dst, func() (*Tensor[T], error) { return Acos(t) })
}

// AcoshOut writes arccosh into dst (aten::acosh.out); kernel Acosh.
func AcoshOut[T DType](dst, t *Tensor[T]) error {
	return outWrite("acosh.out", dst, func() (*Tensor[T], error) { return Acosh(t) })
}

// AdaptiveAvgPool2dOut writes the adaptive average pool into dst
// (aten::adaptive_avg_pool2d.out).
func AdaptiveAvgPool2dOut[T DType](dst, x *Tensor[T], oH, oW int) error {
	return outWrite("adaptive_avg_pool2d.out", dst, func() (*Tensor[T], error) {
		return AdaptiveAvgPool2d(x, oH, oW)
	})
}

// AdaptiveAvgPool3dOut writes the 3-D adaptive average pool into dst
// (aten::adaptive_avg_pool3d.out).
func AdaptiveAvgPool3dOut[T DType](dst, x *Tensor[T], oD, oH, oW int) error {
	return outWrite("adaptive_avg_pool3d.out", dst, func() (*Tensor[T], error) {
		return AdaptiveAvgPool3d(x, oD, oH, oW)
	})
}

// AdaptiveMaxPool2dOut writes the adaptive max pool into dst
// (aten::adaptive_max_pool2d.out).
func AdaptiveMaxPool2dOut[T DType](dst, x *Tensor[T], oH, oW int) error {
	return outWrite("adaptive_max_pool2d.out", dst, func() (*Tensor[T], error) {
		return AdaptiveMaxPool2d(x, oH, oW)
	})
}

// AdaptiveMaxPool3dOut writes the 3-D adaptive max pool into dst
// (aten::adaptive_max_pool3d.out).
func AdaptiveMaxPool3dOut[T DType](dst, x *Tensor[T], oD, oH, oW int) error {
	return outWrite("adaptive_max_pool3d.out", dst, func() (*Tensor[T], error) {
		return AdaptiveMaxPool3d(x, oD, oH, oW)
	})
}

// AddbmmOut writes input + beta·Σ b1@b2 into dst (aten::addbmm.out).
func AddbmmOut[T DType](dst, input, b1, b2 *Tensor[T], beta, alpha T) error {
	return outWrite("addbmm.out", dst, func() (*Tensor[T], error) {
		return Addbmm(input, b1, b2, beta, alpha)
	})
}

// AddCDivOut writes input + value·t1/t2 into dst (aten::addcdiv.out).
func AddCDivOut[T DType](dst, input, t1, t2 *Tensor[T], value T) error {
	return outWrite("addcdiv.out", dst, func() (*Tensor[T], error) {
		return AddCDiv(input, t1, t2, value)
	})
}

// AddCMulOut writes input + value·t1·t2 into dst (aten::addcmul.out).
func AddCMulOut[T DType](dst, input, t1, t2 *Tensor[T], value T) error {
	return outWrite("addcmul.out", dst, func() (*Tensor[T], error) {
		return AddCMul(input, t1, t2, value)
	})
}

// AddMMOut writes beta·input + alpha·m1@m2 into dst (aten::addmm.out).
func AddMMOut[T DType](dst *Tensor[T], beta, alpha T, m1, m2, input *Tensor[T]) error {
	return outWrite("addmm.out", dst, func() (*Tensor[T], error) {
		return AddMM(beta, alpha, m1, m2, input)
	})
}

// AddMVOut writes input + beta + alpha·mat@vec into dst (aten::addmv.out).
func AddMVOut[T DType](dst, input, mat, vec *Tensor[T], beta, alpha T) error {
	return outWrite("addmv.out", dst, func() (*Tensor[T], error) {
		return AddMV(input, mat, vec, beta, alpha)
	})
}

// AddrOut writes input + beta·1 + alpha·x1⊗x2 into dst (aten::addr.out).
func AddrOut[T DType](dst, input, x1, x2 *Tensor[T], beta, alpha T) error {
	return outWrite("addr.out", dst, func() (*Tensor[T], error) {
		return Addr(input, x1, x2, beta, alpha)
	})
}

// AllDimsOut writes whether every element over dims is true into dst
// (aten::all.dims_out; dst bool).
func AllDimsOut(dst, t *Tensor[bool], dims []int) error {
	return outWrite("all.dims_out", dst, func() (*Tensor[bool], error) { return AllDims(t, dims) })
}

// AllOut writes the scalar all into dst (aten::all.out; 0-dim dst).
func AllOut(dst, t *Tensor[bool]) error {
	return outWrite("all.out", dst, func() (*Tensor[bool], error) { return All(t), nil })
}

// AmaxOut writes the max over dims into dst (aten::amax.out).
func AmaxOut[T DType](dst, t *Tensor[T], dims []int, keepDims bool) error {
	return outWrite("amax.out", dst, func() (*Tensor[T], error) { return Amax(t, dims, keepDims) })
}

// AminOut writes the min over dims into dst (aten::amin.out).
func AminOut[T DType](dst, t *Tensor[T], dims []int, keepDims bool) error {
	return outWrite("amin.out", dst, func() (*Tensor[T], error) { return Amin(t, dims, keepDims) })
}

// AngleOut writes the elementwise polar angle into dst
// (aten::angle.out; dst 的 dtype F，z 的 dtype T).
func AngleOut[T, F DType](dst *Tensor[F], z *Tensor[T]) error {
	return outWrite("angle.out", dst, func() (*Tensor[F], error) { return Angle[T, F](z) })
}

// AnyDimsOut writes whether any element over dims is true into dst
// (aten::any.dims_out; dst bool).
func AnyDimsOut(dst, t *Tensor[bool], dims []int) error {
	return outWrite("any.dims_out", dst, func() (*Tensor[bool], error) { return AnyDims(t, dims) })
}

// AnyOut writes the scalar any into dst (aten::any.out; 0-dim dst).
func AnyOut(dst, t *Tensor[bool]) error {
	return outWrite("any.out", dst, func() (*Tensor[bool], error) { return Any(t), nil })
}

// ArangeOut writes start..stop by step into dst (aten::arange.out; 形状由
// start/stop/step 决定，dst 须与之同形).
func ArangeOut[T DType](dst *Tensor[T], start, stop, step T) error {
	return outWrite("arange.out", dst, func() (*Tensor[T], error) { return Arange(start, stop, step) })
}

// ArangeStartOut writes start..stop by implicit unit step into dst
// (aten::arange.start_out).
func ArangeStartOut[T DType](dst *Tensor[T], start, stop T) error {
	return outWrite("arange.start_out", dst, func() (*Tensor[T], error) { return ArangeStart(start, stop) })
}

// ArccosOut is torch's arccos.out — documented alias of AcosOut.
func ArccosOut[T DType](dst, t *Tensor[T]) error { return AcosOut(dst, t) }

// ArccoshOut is torch's arccosh.out — documented alias of AcoshOut.
func ArccoshOut[T DType](dst, t *Tensor[T]) error { return AcoshOut(dst, t) }

// ArcsinOut is torch's arcsin.out — documented alias of AsinOut.
func ArcsinOut[T DType](dst, t *Tensor[T]) error { return AsinOut(dst, t) }

// ArcsinhOut is torch's arcsinh.out — documented alias of AsinhOut.
func ArcsinhOut[T DType](dst, t *Tensor[T]) error { return AsinhOut(dst, t) }

// ArctanOut is torch's arctan.out — documented alias of AtanOut.
func ArctanOut[T DType](dst, t *Tensor[T]) error { return AtanOut(dst, t) }

// Arctan2Out is torch's arctan2.out — documented alias of Atan2Out.
func Arctan2Out[T DType](dst, a, b *Tensor[T]) error { return Atan2Out(dst, a, b) }

// ArctanhOut is torch's arctanh.out — documented alias of AtanhOut.
func ArctanhOut[T DType](dst, t *Tensor[T]) error { return AtanhOut(dst, t) }

// ArgMaxOut writes the argmax index into dst (aten::argmax.out; dst int64).
func ArgMaxOut[T DType](dst *Tensor[int64], t *Tensor[T]) error {
	return outWrite("argmax.out", dst, func() (*Tensor[int64], error) { return ArgMax(t) })
}

// ArgMinOut writes the argmin index into dst (aten::argmin.out; dst int64).
func ArgMinOut[T DType](dst *Tensor[int64], t *Tensor[T]) error {
	return outWrite("argmin.out", dst, func() (*Tensor[int64], error) { return ArgMin(t) })
}

// AsinOut writes arcsin into dst (aten::asin.out); kernel Asin.
func AsinOut[T DType](dst, t *Tensor[T]) error {
	return outWrite("asin.out", dst, func() (*Tensor[T], error) { return Asin(t) })
}

// AsinhOut writes arcsinh into dst (aten::asinh.out); kernel Asinh.
func AsinhOut[T DType](dst, t *Tensor[T]) error {
	return outWrite("asinh.out", dst, func() (*Tensor[T], error) { return Asinh(t) })
}

// AtanOut writes arctan into dst (aten::atan.out); kernel Atan.
func AtanOut[T DType](dst, t *Tensor[T]) error {
	return outWrite("atan.out", dst, func() (*Tensor[T], error) { return Atan(t) })
}

// Atan2Out writes atan2(a, b) into dst (aten::atan2.out).
func Atan2Out[T DType](dst, a, b *Tensor[T]) error {
	return outWrite("atan2.out", dst, func() (*Tensor[T], error) { return Atan2(a, b) })
}

// AtanhOut writes arctanh into dst (aten::atanh.out); kernel Atanh.
func AtanhOut[T DType](dst, t *Tensor[T]) error {
	return outWrite("atanh.out", dst, func() (*Tensor[T], error) { return Atanh(t) })
}

// AvgPool2dOut writes the 2-D average pool into dst (aten::avg_pool2d.out).
func AvgPool2dOut[T DType](dst, x *Tensor[T], kernel, stride []int, padding, dilation int, countIncludePad bool) error {
	return outWrite("avg_pool2d.out", dst, func() (*Tensor[T], error) {
		return AvgPool2d(x, kernel, stride, padding, dilation, countIncludePad)
	})
}

// AvgPool3dOut writes the 3-D average pool into dst (aten::avg_pool3d.out).
func AvgPool3dOut[T DType](dst, x *Tensor[T], kernel, stride []int, padding, dilation int, countIncludePad bool) error {
	return outWrite("avg_pool3d.out", dst, func() (*Tensor[T], error) {
		return AvgPool3d(x, kernel, stride, padding, dilation, countIncludePad)
	})
}

// BaddbmmOut writes input + beta·1 + alpha·b1@b2 into dst
// (aten::baddbmm.out).
func BaddbmmOut[T DType](dst, input, b1, b2 *Tensor[T], beta, alpha T) error {
	return outWrite("baddbmm.out", dst, func() (*Tensor[T], error) {
		return Baddbmm(input, b1, b2, beta, alpha)
	})
}

// BernoulliOut writes the Bernoulli(p) sample into dst (aten::bernoulli.out;
// dst 与 p 同形).
func BernoulliOut[T DType](dst, p *Tensor[T]) error {
	return outWrite("bernoulli.out", dst, func() (*Tensor[T], error) { return Bernoulli(p) })
}

// --- 位运算（int64/bool；shift 仅 int64，沿基础算子校验） ---

// BitwiseAndSOut writes t & s into dst (aten::bitwise_and.Scalar_out).
func BitwiseAndSOut[T DType](dst, t *Tensor[T], s T) error {
	return outWrite("bitwise_and.Scalar_out", dst, func() (*Tensor[T], error) { return BitwiseAndS(t, s) })
}

// BitwiseAndOut writes t & b into dst (aten::bitwise_and.Tensor_out).
func BitwiseAndOut[T DType](dst, t, b *Tensor[T]) error {
	return outWrite("bitwise_and.Tensor_out", dst, func() (*Tensor[T], error) { return BitwiseAnd(t, b) })
}

// BitwiseLeftShiftSOut writes t << s into dst
// (aten::bitwise_left_shift.Tensor_Scalar_out).
func BitwiseLeftShiftSOut[T DType](dst, t *Tensor[T], s int64) error {
	return outWrite("bitwise_left_shift.Tensor_Scalar_out", dst, func() (*Tensor[T], error) {
		return BitwiseLeftShiftS(t, s)
	})
}

// BitwiseLeftShiftOut writes t << b into dst
// (aten::bitwise_left_shift.Tensor_out).
func BitwiseLeftShiftOut[T DType](dst, a, b *Tensor[T]) error {
	return outWrite("bitwise_left_shift.Tensor_out", dst, func() (*Tensor[T], error) {
		return BitwiseLeftShift(a, b)
	})
}

// BitwiseNotOut writes ~t into dst (aten::bitwise_not.out).
func BitwiseNotOut[T DType](dst, t *Tensor[T]) error {
	return outWrite("bitwise_not.out", dst, func() (*Tensor[T], error) { return BitwiseNot(t) })
}

// BitwiseOrSOut writes t | s into dst (aten::bitwise_or.Scalar_out).
func BitwiseOrSOut[T DType](dst, t *Tensor[T], s T) error {
	return outWrite("bitwise_or.Scalar_out", dst, func() (*Tensor[T], error) { return BitwiseOrS(t, s) })
}

// BitwiseOrOut writes t | b into dst (aten::bitwise_or.Tensor_out).
func BitwiseOrOut[T DType](dst, t, b *Tensor[T]) error {
	return outWrite("bitwise_or.Tensor_out", dst, func() (*Tensor[T], error) { return BitwiseOr(t, b) })
}

// BitwiseRightShiftSOut writes t >> s into dst
// (aten::bitwise_right_shift.Tensor_Scalar_out).
func BitwiseRightShiftSOut[T DType](dst, t *Tensor[T], s int64) error {
	return outWrite("bitwise_right_shift.Tensor_Scalar_out", dst, func() (*Tensor[T], error) {
		return BitwiseRightShiftS(t, s)
	})
}

// BitwiseRightShiftOut writes t >> b into dst
// (aten::bitwise_right_shift.Tensor_out).
func BitwiseRightShiftOut[T DType](dst, a, b *Tensor[T]) error {
	return outWrite("bitwise_right_shift.Tensor_out", dst, func() (*Tensor[T], error) {
		return BitwiseRightShift(a, b)
	})
}

// BitwiseXorSOut writes t ^ s into dst (aten::bitwise_xor.Scalar_out).
func BitwiseXorSOut[T DType](dst, t *Tensor[T], s T) error {
	return outWrite("bitwise_xor.Scalar_out", dst, func() (*Tensor[T], error) { return BitwiseXorS(t, s) })
}

// BitwiseXorOut writes t ^ b into dst (aten::bitwise_xor.Tensor_out).
func BitwiseXorOut[T DType](dst, t, b *Tensor[T]) error {
	return outWrite("bitwise_xor.Tensor_out", dst, func() (*Tensor[T], error) { return BitwiseXor(t, b) })
}

// BmmOut writes the batched matmul into dst (aten::bmm.out).
func BmmOut[T DType](dst, a, b *Tensor[T]) error {
	return outWrite("bmm.out", dst, func() (*Tensor[T], error) { return Bmm(a, b) })
}

// CatOut writes the concatenation into dst (aten::cat.out).
func CatOut[T DType](dst *Tensor[T], tensors []*Tensor[T], dim int) error {
	return outWrite("cat.out", dst, func() (*Tensor[T], error) { return Cat(tensors, dim) })
}

// CeilOut writes ⌈t⌉ into dst (aten::ceil.out); kernel Ceil.
func CeilOut[T DType](dst, t *Tensor[T]) error {
	return outWrite("ceil.out", dst, func() (*Tensor[T], error) { return Ceil(t) })
}

// ChainMatmulOut writes the n-way matmul into dst (aten::chain_matmul.out).
func ChainMatmulOut[T DType](dst *Tensor[T], mats []*Tensor[T]) error {
	return outWrite("chain_matmul.out", dst, func() (*Tensor[T], error) { return ChainMatmul(mats) })
}

// CholeskyInverseOut writes the inverse from a Cholesky factor into dst
// (aten::cholesky_inverse.out).
func CholeskyInverseOut[T DType](dst, l *Tensor[T], upper bool) error {
	return outWrite("cholesky_inverse.out", dst, func() (*Tensor[T], error) {
		return CholeskyInverse(l, upper)
	})
}

// CholeskySolveOut writes the Cholesky solve into dst
// (aten::cholesky_solve.out).
func CholeskySolveOut[T DType](dst, b, l *Tensor[T], upper bool) error {
	return outWrite("cholesky_solve.out", dst, func() (*Tensor[T], error) {
		return CholeskySolve(b, l, upper)
	})
}

// --- clamp 族 ---

// ClampTOut writes clamp with Tensor bounds into dst (aten::clamp.Tensor_out;
// nil 界不设界，双 nil 沿 ClampT 报错).
func ClampTOut[T DType](dst, t, min, max *Tensor[T]) error {
	return outWrite("clamp.Tensor_out", dst, func() (*Tensor[T], error) { return ClampT(t, min, max) })
}

// ClampOut writes clamp(t, min, max) into dst (aten::clamp.out).
func ClampOut[T DType](dst, t *Tensor[T], min, max T) error {
	return outWrite("clamp.out", dst, func() (*Tensor[T], error) { return Clamp(t, min, max) })
}

// ClampMaxTOut writes elementwise min(t, max) into dst
// (aten::clamp_max.Tensor_out; clamp_max 的 Tensor 边界即 Minimum).
func ClampMaxTOut[T DType](dst, t, max *Tensor[T]) error {
	return outWrite("clamp_max.Tensor_out", dst, func() (*Tensor[T], error) { return Minimum(t, max) })
}

// ClampMaxOut writes clamp_max(t, max) into dst (aten::clamp_max.out).
func ClampMaxOut[T DType](dst, t *Tensor[T], max T) error {
	return outWrite("clamp_max.out", dst, func() (*Tensor[T], error) { return ClampMax(t, max) })
}

// ClampMinTOut writes elementwise max(t, min) into dst
// (aten::clamp_min.Tensor_out; clamp_min 的 Tensor 边界即 Maximum).
func ClampMinTOut[T DType](dst, t, min *Tensor[T]) error {
	return outWrite("clamp_min.Tensor_out", dst, func() (*Tensor[T], error) { return Maximum(t, min) })
}

// ClampMinOut writes clamp_min(t, min) into dst (aten::clamp_min.out).
func ClampMinOut[T DType](dst, t *Tensor[T], min T) error {
	return outWrite("clamp_min.out", dst, func() (*Tensor[T], error) { return ClampMin(t, min) })
}

// ClipTOut is torch's clip with Tensor bounds — alias of ClampTOut.
func ClipTOut[T DType](dst, t, min, max *Tensor[T]) error { return ClampTOut(dst, t, min, max) }

// ClipOut is torch's clip.out — documented alias of ClampOut.
func ClipOut[T DType](dst, t *Tensor[T], min, max T) error { return ClampOut(dst, t, min, max) }

// Col2imOut writes the col2im (fold) result into dst (aten::col2im.out).
func Col2imOut[T DType](dst, input *Tensor[T], outputSize, kernelSize, stride, padding, dilation []int) error {
	return outWrite("col2im.out", dst, func() (*Tensor[T], error) {
		return Col2im(input, outputSize, kernelSize, stride, padding, dilation)
	})
}

// ColumnStackOut writes the column stack into dst (aten::column_stack.out).
func ColumnStackOut[T DType](dst *Tensor[T], tensors []*Tensor[T]) error {
	return outWrite("column_stack.out", dst, func() (*Tensor[T], error) { return ColumnStack(tensors) })
}

// ComplexOut writes the complex tensor re+i·im into dst (aten::complex.out;
// dst 的 dtype C，输入 dtype T).
func ComplexOut[T, C DType](dst *Tensor[C], re, im *Tensor[T]) error {
	return outWrite("complex.out", dst, func() (*Tensor[C], error) { return Complex[T, C](re, im) })
}

// ConcatOut is torch's concat.out — documented alias of CatOut.
func ConcatOut[T DType](dst *Tensor[T], tensors []*Tensor[T], dim int) error {
	return CatOut(dst, tensors, dim)
}

// ConcatenateOut is torch's concatenate.out — documented alias of CatOut.
func ConcatenateOut[T DType](dst *Tensor[T], tensors []*Tensor[T], dim int) error {
	return CatOut(dst, tensors, dim)
}

// ConjPhysicalOut writes conj(z) into dst (aten::conj_physical.out).
func ConjPhysicalOut[T DType](dst, z *Tensor[T]) error {
	return outWrite("conj_physical.out", dst, func() (*Tensor[T], error) { return ConjPhysical(z) })
}

// CopyOut writes src (broadcast against dst) into dst (aten::copy.out;
// 语义同 CopyInplace 但无图 guard——out= 缓冲写入约定).
func CopyOut[T DType](dst, src *Tensor[T]) error {
	return outWrite("copy.out", dst, func() (*Tensor[T], error) {
		shape, err := broadcastShapes(dst.Impl.Sizes, src.Impl.Sizes)
		if err != nil {
			return nil, err
		}
		if !shapeEq(shape, dst.Impl.Sizes) {
			return nil, fmt.Errorf("%w: copy: result shape %v does not match dst shape %v", ErrShapeMismatch, shape, dst.Impl.Sizes)
		}
		return &Tensor[T]{Impl: broadcastImpls(shape, src)}, nil
	})
}

// CopysignSOut writes copysign(t, s) into dst (aten::copysign.Scalar_out;
// 标量包 0-dim 张量复用 Copysign 内核).
func CopysignSOut[T DType](dst, t *Tensor[T], s T) error {
	return outWrite("copysign.Scalar_out", dst, func() (*Tensor[T], error) {
		return Copysign(t, scalarTensor(s))
	})
}

// CosOut writes cos into dst (aten::cos.out); kernel Cos.
func CosOut[T DType](dst, t *Tensor[T]) error {
	return outWrite("cos.out", dst, func() (*Tensor[T], error) { return Cos(t) })
}

// CoshOut writes cosh into dst (aten::cosh.out); kernel Cosh.
func CoshOut[T DType](dst, t *Tensor[T]) error {
	return outWrite("cosh.out", dst, func() (*Tensor[T], error) { return Cosh(t) })
}

// CrossOut writes the cross product into dst (aten::cross.out).
func CrossOut[T DType](dst, t, other *Tensor[T], dim int) error {
	return outWrite("cross.out", dst, func() (*Tensor[T], error) { return Cross(t, other, dim) })
}

// CumProdOut writes the cumulative product into dst (aten::cumprod.out).
func CumProdOut[T DType](dst, t *Tensor[T], dim int) error {
	return outWrite("cumprod.out", dst, func() (*Tensor[T], error) { return CumProd(t, dim) })
}

// CumSumOut writes the cumulative sum into dst (aten::cumsum.out).
func CumSumOut[T DType](dst, t *Tensor[T], dim int) error {
	return outWrite("cumsum.out", dst, func() (*Tensor[T], error) { return CumSum(t, dim) })
}

// Deg2RadOut writes degrees→radians into dst (aten::deg2rad.out).
func Deg2RadOut[T DType](dst, t *Tensor[T]) error {
	return outWrite("deg2rad.out", dst, func() (*Tensor[T], error) { return Deg2Rad(t) })
}

// DiagOut writes the diagonal extraction/placement into dst
// (aten::diag.out; 1-D 输入成矩阵、2-D 输入取对角).
func DiagOut[T DType](dst, t *Tensor[T], diagonal int) error {
	return outWrite("diag.out", dst, func() (*Tensor[T], error) { return Diag(t, diagonal) })
}

// DiffOut writes the n-th difference into dst (aten::diff.out).
func DiffOut[T DType](dst, t *Tensor[T], n, dim int, prepend, append *Tensor[T]) error {
	return outWrite("diff.out", dst, func() (*Tensor[T], error) { return Diff(t, n, dim, prepend, append) })
}

// DigammaOut writes digamma into dst (aten::digamma.out); kernel Digamma.
func DigammaOut[T DType](dst, t *Tensor[T]) error {
	return outWrite("digamma.out", dst, func() (*Tensor[T], error) { return Digamma(t) })
}

// DotOut writes the dot product into dst (aten::dot.out; 0-dim dst).
func DotOut[T DType](dst, a, b *Tensor[T]) error {
	return outWrite("dot.out", dst, func() (*Tensor[T], error) { return Dot(a, b) })
}

// DStackOut writes the depth stack into dst (aten::dstack.out).
func DStackOut[T DType](dst *Tensor[T], tensors []*Tensor[T]) error {
	return outWrite("dstack.out", dst, func() (*Tensor[T], error) { return DStack(tensors) })
}

// ELUOut writes ELU(t, alpha) into dst (aten::elu.out); kernel ELU.
func ELUOut[T DType](dst, t *Tensor[T], alpha T) error {
	return outWrite("elu.out", dst, func() (*Tensor[T], error) { return ELU(t, alpha) })
}

// EqSOut writes t == s into dst (aten::eq.Scalar_out; dst bool).
func EqSOut[T DType](dst *Tensor[bool], t *Tensor[T], s T) error {
	return outWrite("eq.Scalar_out", dst, func() (*Tensor[bool], error) { return EqS(t, s) })
}

// EqOut writes a == b into dst (aten::eq.Tensor_out; dst bool).
func EqOut[T DType](dst *Tensor[bool], a, b *Tensor[T]) error {
	return outWrite("eq.Tensor_out", dst, func() (*Tensor[bool], error) { return Eq(a, b) })
}

// ErfOut writes erf into dst (aten::erf.out); kernel Erf.
func ErfOut[T DType](dst, t *Tensor[T]) error {
	return outWrite("erf.out", dst, func() (*Tensor[T], error) { return Erf(t) })
}

// ErfcOut writes erfc into dst (aten::erfc.out); kernel Erfc.
func ErfcOut[T DType](dst, t *Tensor[T]) error {
	return outWrite("erfc.out", dst, func() (*Tensor[T], error) { return Erfc(t) })
}

// ErfinvOut writes erf⁻¹ into dst (aten::erfinv.out); kernel Erfinv.
func ErfinvOut[T DType](dst, t *Tensor[T]) error {
	return outWrite("erfinv.out", dst, func() (*Tensor[T], error) { return Erfinv(t) })
}

// ExpOut writes e^t into dst (aten::exp.out); kernel Exp.
func ExpOut[T DType](dst, t *Tensor[T]) error {
	return outWrite("exp.out", dst, func() (*Tensor[T], error) { return Exp(t) })
}

// Exp2Out writes 2^t into dst (aten::exp2.out); kernel Exp2.
func Exp2Out[T DType](dst, t *Tensor[T]) error {
	return outWrite("exp2.out", dst, func() (*Tensor[T], error) { return Exp2(t) })
}

// Expm1Out writes e^t−1 into dst (aten::expm1.out); kernel Expm1.
func Expm1Out[T DType](dst, t *Tensor[T]) error {
	return outWrite("expm1.out", dst, func() (*Tensor[T], error) { return Expm1(t) })
}

// EyeMOut writes an n×m identity into dst (aten::eye.m_out; k=0).
func EyeMOut[T DType](dst *Tensor[T], n, m int) error {
	return outWrite("eye.m_out", dst, func() (*Tensor[T], error) { return Eye[T](n, m, 0) })
}

// EyeOut writes an n×n identity into dst (aten::eye.out).
func EyeOut[T DType](dst *Tensor[T], n int) error {
	return outWrite("eye.out", dst, func() (*Tensor[T], error) { return Eye[T](n, n, 0) })
}

// --- FFT（双类型参数显式，沿基础算子约定） ---

// FftOut writes the DFT into dst (aten::fft_fft.out; dst complex).
func FftOut[T, C DType](dst *Tensor[C], t *Tensor[T], dim int, norm string) error {
	return outWrite("fft_fft.out", dst, func() (*Tensor[C], error) { return Fft[T, C](t, dim, norm) })
}

// Fft2Out writes the 2-D DFT into dst (aten::fft_fft2.out).
func Fft2Out[T, C DType](dst *Tensor[C], t *Tensor[T], dims []int, norm string) error {
	return outWrite("fft_fft2.out", dst, func() (*Tensor[C], error) { return Fft2[T, C](t, dims, norm) })
}

// FftFreqOut writes the DFT sample frequencies into dst
// (aten::fft_fftfreq.out).
func FftFreqOut[T Float](dst *Tensor[T], n int, d float64) error {
	return outWrite("fft_fftfreq.out", dst, func() (*Tensor[T], error) { return FftFreq[T](n, d) })
}

// FftNOut writes the N-D DFT into dst (aten::fft_fftn.out).
func FftNOut[T, C DType](dst *Tensor[C], t *Tensor[T], dims []int, norm string) error {
	return outWrite("fft_fftn.out", dst, func() (*Tensor[C], error) { return FftN[T, C](t, dims, norm) })
}

// HfftOut writes the inverse one-sided real FFT into dst
// (aten::fft_hfft.out; dst real).
func HfftOut[T, C DType](dst *Tensor[C], x *Tensor[T], dim int, norm string) error {
	return outWrite("fft_hfft.out", dst, func() (*Tensor[C], error) { return Hfft[T, C](x, dim, norm) })
}

// Hfft2Out writes the 2-D inverse one-sided real FFT into dst
// (aten::fft_hfft2.out).
func Hfft2Out[T, C DType](dst *Tensor[C], x *Tensor[T], dims []int, norm string) error {
	return outWrite("fft_hfft2.out", dst, func() (*Tensor[C], error) { return Hfft2[T, C](x, dims, norm) })
}

// HfftnOut writes the N-D inverse one-sided real FFT into dst
// (aten::fft_hfftn.out; s 为输出截断长度).
func HfftnOut[T, C DType](dst *Tensor[C], x *Tensor[T], dims []int, norm string, s []int) error {
	return outWrite("fft_hfftn.out", dst, func() (*Tensor[C], error) { return Hfftn[T, C](x, dims, norm, s) })
}

// IfftOut writes the inverse DFT into dst (aten::fft_ifft.out).
func IfftOut[T, C DType](dst *Tensor[C], t *Tensor[T], dim int, norm string) error {
	return outWrite("fft_ifft.out", dst, func() (*Tensor[C], error) { return Ifft[T, C](t, dim, norm) })
}

// Ifft2Out writes the 2-D inverse DFT into dst (aten::fft_ifft2.out).
func Ifft2Out[T, C DType](dst *Tensor[C], t *Tensor[T], dims []int, norm string) error {
	return outWrite("fft_ifft2.out", dst, func() (*Tensor[C], error) { return Ifft2[T, C](t, dims, norm) })
}

// IfftNOut writes the N-D inverse DFT into dst (aten::fft_ifftn.out).
func IfftNOut[T, C DType](dst *Tensor[C], t *Tensor[T], dims []int, norm string) error {
	return outWrite("fft_ifftn.out", dst, func() (*Tensor[C], error) { return IfftN[T, C](t, dims, norm) })
}

// IHfftOut writes the one-sided forward real FFT into dst
// (aten::fft_ihfft.out; dst complex).
func IHfftOut[T, C DType](dst *Tensor[C], x *Tensor[T], dim int, norm string) error {
	return outWrite("fft_ihfft.out", dst, func() (*Tensor[C], error) { return IHfft[T, C](x, dim, norm) })
}

// IHfft2Out writes the 2-D one-sided forward real FFT into dst
// (aten::fft_ihfft2.out).
func IHfft2Out[T, C DType](dst *Tensor[C], x *Tensor[T], dims []int, norm string) error {
	return outWrite("fft_ihfft2.out", dst, func() (*Tensor[C], error) { return IHfft2[T, C](x, dims, norm) })
}

// IHfftnOut writes the N-D one-sided forward real FFT into dst
// (aten::fft_ihfftn.out).
func IHfftnOut[T, C DType](dst *Tensor[C], x *Tensor[T], dims []int, norm string) error {
	return outWrite("fft_ihfftn.out", dst, func() (*Tensor[C], error) { return IHfftn[T, C](x, dims, norm) })
}

// IrfftOut writes the one-sided inverse real FFT into dst
// (aten::fft_irfft.out; dst real).
func IrfftOut[T, C DType](dst *Tensor[C], x *Tensor[T], dim int, norm string) error {
	return outWrite("fft_irfft.out", dst, func() (*Tensor[C], error) { return Irfft[T, C](x, dim, norm) })
}

// Irfft2Out writes the 2-D one-sided inverse real FFT into dst
// (aten::fft_irfft2.out; s 为输出截断长度).
func Irfft2Out[T, C DType](dst *Tensor[C], x *Tensor[T], dims []int, norm string, s []int) error {
	return outWrite("fft_irfft2.out", dst, func() (*Tensor[C], error) { return Irfft2[T, C](x, dims, norm, s) })
}

// IrfftnOut writes the N-D one-sided inverse real FFT into dst
// (aten::fft_irfftn.out).
func IrfftnOut[T, C DType](dst *Tensor[C], x *Tensor[T], dims []int, norm string, s []int) error {
	return outWrite("fft_irfftn.out", dst, func() (*Tensor[C], error) { return Irfftn[T, C](x, dims, norm, s) })
}

// RfftOut writes the one-sided forward real FFT into dst
// (aten::fft_rfft.out; dst complex).
func RfftOut[T, C DType](dst *Tensor[C], x *Tensor[T], dim int, norm string) error {
	return outWrite("fft_rfft.out", dst, func() (*Tensor[C], error) { return Rfft[T, C](x, dim, norm) })
}

// Rfft2Out writes the 2-D one-sided forward real FFT into dst
// (aten::fft_rfft2.out).
func Rfft2Out[T, C DType](dst *Tensor[C], x *Tensor[T], dims []int, norm string) error {
	return outWrite("fft_rfft2.out", dst, func() (*Tensor[C], error) { return Rfft2[T, C](x, dims, norm) })
}

// RfftFreqOut writes the one-sided sample frequencies into dst
// (aten::fft_rfftfreq.out).
func RfftFreqOut[T Float](dst *Tensor[T], n int, d float64) error {
	return outWrite("fft_rfftfreq.out", dst, func() (*Tensor[T], error) { return RfftFreq[T](n, d) })
}

// RfftnOut writes the N-D one-sided forward real FFT into dst
// (aten::fft_rfftn.out).
func RfftnOut[T, C DType](dst *Tensor[C], x *Tensor[T], dims []int, norm string) error {
	return outWrite("fft_rfftn.out", dst, func() (*Tensor[C], error) { return Rfftn[T, C](x, dims, norm) })
}

// --- 一元尾巴 / 标量二元 / 归约拼装 ---

// FixOut writes trunc toward zero into dst (aten::fix.out); kernel Fix.
func FixOut[T DType](dst, t *Tensor[T]) error {
	return outWrite("fix.out", dst, func() (*Tensor[T], error) { return Fix(t) })
}

// FloorOut writes ⌊t⌋ into dst (aten::floor.out); kernel Floor.
func FloorOut[T DType](dst, t *Tensor[T]) error {
	return outWrite("floor.out", dst, func() (*Tensor[T], error) { return Floor(t) })
}

// FloorDivideOut writes ⌊t/b⌋ into dst (aten::floor_divide.out).
func FloorDivideOut[T DType](dst, t, b *Tensor[T]) error {
	return outWrite("floor_divide.out", dst, func() (*Tensor[T], error) { return FloorDivide(t, b) })
}

// FmaxOut writes the NaN-skipping max into dst (aten::fmax.out).
func FmaxOut[T DType](dst, t, b *Tensor[T]) error {
	return outWrite("fmax.out", dst, func() (*Tensor[T], error) { return Fmax(t, b) })
}

// FminOut writes the NaN-skipping min into dst (aten::fmin.out).
func FminOut[T DType](dst, t, b *Tensor[T]) error {
	return outWrite("fmin.out", dst, func() (*Tensor[T], error) { return Fmin(t, b) })
}

// FmodSOut writes the truncated remainder against a scalar into dst
// (aten::fmod.Scalar_out).
func FmodSOut[T DType](dst, t *Tensor[T], s T) error {
	return outWrite("fmod.Scalar_out", dst, func() (*Tensor[T], error) { return FmodS(t, s) })
}

// FracOut writes the fractional part into dst (aten::frac.out); kernel Frac.
func FracOut[T DType](dst, t *Tensor[T]) error {
	return outWrite("frac.out", dst, func() (*Tensor[T], error) { return Frac(t) })
}

// FullOut fills dst with value (aten::full.out; torch 侧 size 决定形状，此处
// 形状取自 dst 本身).
func FullOut[T DType](dst *Tensor[T], value T) error {
	return outWrite("full.out", dst, func() (*Tensor[T], error) { return Full(value, dst.Shape()...) })
}

// GatherOut writes the gather into dst (aten::gather.out).
func GatherOut[T DType](dst, x *Tensor[T], dim int, index *Tensor[int64]) error {
	return outWrite("gather.out", dst, func() (*Tensor[T], error) { return Gather(x, dim, index) })
}

// GcdOut writes gcd(t, b) into dst (aten::gcd.out; int64).
func GcdOut[T DType](dst, t, b *Tensor[T]) error {
	return outWrite("gcd.out", dst, func() (*Tensor[T], error) { return Gcd(t, b) })
}

// GeSOut writes t >= s into dst (aten::ge.Scalar_out; dst bool).
func GeSOut[T DType](dst *Tensor[bool], t *Tensor[T], s T) error {
	return outWrite("ge.Scalar_out", dst, func() (*Tensor[bool], error) { return GeS(t, s) })
}

// GeOut writes a >= b into dst (aten::ge.Tensor_out; dst bool).
func GeOut[T DType](dst *Tensor[bool], a, b *Tensor[T]) error {
	return outWrite("ge.Tensor_out", dst, func() (*Tensor[bool], error) { return Ge(a, b) })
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

// outWrite is the package-internal spelling of OutWrite (extension packages
// call the exported form); thin shell keeps in-package call sites unchanged.
func outWrite[T DType](name string, dst *Tensor[T], f func() (*Tensor[T], error)) error {
	return OutWrite(name, dst, f)
}
