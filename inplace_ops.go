package gotorch

import (
	"errors"
	"fmt"
	"math"
)

// 单张量 in-place 数学族（aten `_` 后缀变体）：add_/sub_/mul_/div_/pow_/fill_/
// zero_/copysign_/clamp_ 族/bitwise_ 族/bernoulli_/uniform_/normal_/random_/
// relu_/selu_/scatter_/index_add_。foreach.go 的 _foreach_* 列表族独立成文件，本文件
// 只做单张量。命名 XxxInplace（Go 标识符不能以 `_` 结尾对齐 torch），方法+包级
// 双形态，全部返回 self 便于链式（torch 2.12.1 探针：所有 `_` 变体返回 self）。

// ErrInplaceGrad is returned when an in-place op targets a tensor referenced
// by the autograd graph. 图安全取舍（与 torch 的差异）：torch 对 requires_grad
// 的叶子报错、对图内非叶子张量用 version counter 允许（backward 端检测）；本仓库
// 无 version counter，保存张量会被原地写悄悄改坏，因此统一拒绝——叶子与非叶子
// 都报 ErrInplaceGrad（保守正确：宁可报错也不产出错误梯度）。
var ErrInplaceGrad = errors.New("gotorch: in-place on a grad-tracked tensor")

// inplaceGuard rejects tensors referenced by the graph (requiresGradOf is the
// torch criterion requires_grad = flag || grad_fn, autograd.go) — except
// under NoGrad, where torch permits in-place edits of requires-grad leaves
// (torch/nn EMA 的 copy_、优化器 load_state_dict 都走这条路；无数值影响).
func inplaceGuard[T DType](name string, t *Tensor[T]) error {
	if gradMode && requiresGradOf(t) {
		return fmt.Errorf("%w: %s: a leaf Variable that requires grad is being used in an in-place operation", ErrInplaceGrad, name)
	}
	return nil
}

// inplaceCopy writes out's logical elements into t in logical order
// (in-place write entry; writeFlat 复用 foreach.go 的私有实现，同包直接调用).
func inplaceCopy[T DType](t, out *Tensor[T]) {
	i := 0
	for v := range out.IterSeq() {
		t.WriteFlat(i, v)
		i++
	}
}

// inplaceWrite computes a fresh result with f and writes it back into t,
// returning self (torch `_` semantics). torch in-place never changes the
// output shape: 结果 shape 必须等于 self，否则报 "output with shape ...
// doesn't match the broadcast shape"（torch 2.12.1 探针钉）。
func inplaceWrite[T DType](name string, t *Tensor[T], f func() (*Tensor[T], error)) (*Tensor[T], error) {
	if err := inplaceGuard(name, t); err != nil {
		return nil, err
	}
	out, err := f()
	if err != nil {
		return nil, err
	}
	if !shapeEq(out.Impl.Sizes, t.Impl.Sizes) {
		return nil, fmt.Errorf("%w: %s: output with shape %v doesn't match the broadcast shape %v", ErrShapeMismatch, name, t.Impl.Sizes, out.Impl.Sizes)
	}
	inplaceCopy(t, out)
	return t, nil
}

// --- 算术（标量与张量两形态） ---

// AddInplace adds b elementwise in place (aten::add_.Tensor); broadcasting
// must preserve self's shape.
func AddInplace[T DType](t, b *Tensor[T]) (*Tensor[T], error) {
	return inplaceWrite("add_", t, func() (*Tensor[T], error) { return t.Add(b) })
}

// AddInplace is the method form of AddInplace.
func (t *Tensor[T]) AddInplace(b *Tensor[T]) (*Tensor[T], error) { return AddInplace(t, b) }

// AddSInplace adds a scalar in place (aten::add_.Scalar).
func AddSInplace[T DType](t *Tensor[T], s T) (*Tensor[T], error) {
	return inplaceWrite("add_", t, func() (*Tensor[T], error) { return t.AddS(s) })
}

// AddSInplace is the method form of AddSInplace.
func (t *Tensor[T]) AddSInplace(s T) (*Tensor[T], error) { return AddSInplace(t, s) }

// SubInplace subtracts b in place (aten::sub_.Tensor).
func SubInplace[T DType](t, b *Tensor[T]) (*Tensor[T], error) {
	return inplaceWrite("sub_", t, func() (*Tensor[T], error) { return t.Sub(b) })
}

// SubInplace is the method form of SubInplace.
func (t *Tensor[T]) SubInplace(b *Tensor[T]) (*Tensor[T], error) { return SubInplace(t, b) }

// SubSInplace subtracts a scalar in place (aten::sub_.Scalar).
func SubSInplace[T DType](t *Tensor[T], s T) (*Tensor[T], error) {
	return inplaceWrite("sub_", t, func() (*Tensor[T], error) { return t.SubS(s) })
}

// SubSInplace is the method form of SubSInplace.
func (t *Tensor[T]) SubSInplace(s T) (*Tensor[T], error) { return SubSInplace(t, s) }

// MulInplace multiplies by b in place (aten::mul_.Tensor).
func MulInplace[T DType](t, b *Tensor[T]) (*Tensor[T], error) {
	return inplaceWrite("mul_", t, func() (*Tensor[T], error) { return t.Mul(b) })
}

// MulInplace is the method form of MulInplace.
func (t *Tensor[T]) MulInplace(b *Tensor[T]) (*Tensor[T], error) { return MulInplace(t, b) }

// MulSInplace multiplies by a scalar in place (aten::mul_.Scalar).
func MulSInplace[T DType](t *Tensor[T], s T) (*Tensor[T], error) {
	return inplaceWrite("mul_", t, func() (*Tensor[T], error) { return t.MulS(s) })
}

// MulSInplace is the method form of MulSInplace.
func (t *Tensor[T]) MulSInplace(s T) (*Tensor[T], error) { return MulSInplace(t, s) }

// DivInplace divides by b in place (aten::div_.Tensor). torch 拒绝 int64 div_
// （result_type Float 无法 cast），本仓库沿用既有 out-of-place Div 的 Go 截断
// 语义——已记录的 divergence。
func DivInplace[T DType](t, b *Tensor[T]) (*Tensor[T], error) {
	return inplaceWrite("div_", t, func() (*Tensor[T], error) { return t.Div(b) })
}

// DivInplace is the method form of DivInplace.
func (t *Tensor[T]) DivInplace(b *Tensor[T]) (*Tensor[T], error) { return DivInplace(t, b) }

// DivSInplace divides by a scalar in place (aten::div_.Scalar).
func DivSInplace[T DType](t *Tensor[T], s T) (*Tensor[T], error) {
	return inplaceWrite("div_", t, func() (*Tensor[T], error) { return t.DivS(s) })
}

// DivSInplace is the method form of DivSInplace.
func (t *Tensor[T]) DivSInplace(s T) (*Tensor[T], error) { return DivSInplace(t, s) }

// PowSInplace raises to a scalar power in place (aten::pow_.Scalar).
func PowSInplace[T DType](t *Tensor[T], exponent T) (*Tensor[T], error) {
	return inplaceWrite("pow_", t, func() (*Tensor[T], error) { return t.PowS(exponent) })
}

// PowSInplace is the method form of PowSInplace.
func (t *Tensor[T]) PowSInplace(exponent T) (*Tensor[T], error) { return PowSInplace(t, exponent) }

// FillInplace fills every element with v (aten::fill_.Scalar). torch returns
// self; works for any dtype including int64 (fill_(7) 探针钉).
func FillInplace[T DType](t *Tensor[T], v T) (*Tensor[T], error) {
	if err := inplaceGuard("fill_", t); err != nil {
		return nil, err
	}
	for i := range t.Impl.Numel {
		t.WriteFlat(i, v)
	}
	return t, nil
}

// FillInplace is the method form of FillInplace.
func (t *Tensor[T]) FillInplace(v T) (*Tensor[T], error) { return FillInplace(t, v) }

// ZeroInplace zeroes every element (aten::zero_).
func ZeroInplace[T DType](t *Tensor[T]) (*Tensor[T], error) {
	if err := inplaceGuard("zero_", t); err != nil {
		return nil, err
	}
	for i := range t.Impl.Numel {
		t.WriteFlat(i, zeroTyped[T]())
	}
	return t, nil
}

// ZeroInplace is the method form of ZeroInplace.
func (t *Tensor[T]) ZeroInplace() (*Tensor[T], error) { return ZeroInplace(t) }

// CopysignInplace replaces each element's sign with b's in place
// (aten::copysign_). torch 拒绝 int64（RuntimeError）；本仓库薄壳沿用既有
// Copysign 的 float 内核——int64 落 0（记录的 divergence）。
func CopysignInplace[T DType](t, b *Tensor[T]) (*Tensor[T], error) {
	return inplaceWrite("copysign_", t, func() (*Tensor[T], error) { return t.Copysign(b) })
}

// CopysignInplace is the method form of CopysignInplace.
func (t *Tensor[T]) CopysignInplace(b *Tensor[T]) (*Tensor[T], error) {
	return CopysignInplace(t, b)
}

// --- clamp 族 ---

// ClampInplace clamps elements to [min, max] in place (aten::clamp_).
func ClampInplace[T DType](t *Tensor[T], min, max T) (*Tensor[T], error) {
	return inplaceWrite("clamp_", t, func() (*Tensor[T], error) { return t.Clamp(min, max) })
}

// ClampInplace is the method form of ClampInplace.
func (t *Tensor[T]) ClampInplace(min, max T) (*Tensor[T], error) { return ClampInplace(t, min, max) }

// ClampMinInplace clamps from below in place (aten::clamp_min_).
func ClampMinInplace[T DType](t *Tensor[T], min T) (*Tensor[T], error) {
	return inplaceWrite("clamp_min_", t, func() (*Tensor[T], error) { return t.ClampMin(min) })
}

// ClampMinInplace is the method form of ClampMinInplace.
func (t *Tensor[T]) ClampMinInplace(min T) (*Tensor[T], error) { return ClampMinInplace(t, min) }

// ClampMaxInplace clamps from above in place (aten::clamp_max_).
func ClampMaxInplace[T DType](t *Tensor[T], max T) (*Tensor[T], error) {
	return inplaceWrite("clamp_max_", t, func() (*Tensor[T], error) { return t.ClampMax(max) })
}

// ClampMaxInplace is the method form of ClampMaxInplace.
func (t *Tensor[T]) ClampMaxInplace(max T) (*Tensor[T], error) { return ClampMaxInplace(t, max) }

// ClipInplace is torch's clip_ — a documented alias of clamp_ sharing the
// same implementation (functional.py clip == clamp).
func ClipInplace[T DType](t *Tensor[T], min, max T) (*Tensor[T], error) {
	return ClampInplace(t, min, max)
}

// ClipInplace is the method form of ClipInplace.
func (t *Tensor[T]) ClipInplace(min, max T) (*Tensor[T], error) { return ClipInplace(t, min, max) }

// --- 位运算（int64 与 bool；shift 仅 int64） ---

// BitwiseAndInplace applies & in place (aten::bitwise_and_.Tensor).
func BitwiseAndInplace[T DType](t, b *Tensor[T]) (*Tensor[T], error) {
	return inplaceWrite("bitwise_and_", t, func() (*Tensor[T], error) { return t.BitwiseAnd(b) })
}

// BitwiseAndInplace is the method form of BitwiseAndInplace.
func (t *Tensor[T]) BitwiseAndInplace(b *Tensor[T]) (*Tensor[T], error) {
	return BitwiseAndInplace(t, b)
}

// BitwiseAndSInplace applies & with a scalar (aten::bitwise_and_.Scalar).
func BitwiseAndSInplace[T DType](t *Tensor[T], s T) (*Tensor[T], error) {
	return inplaceWrite("bitwise_and_", t, func() (*Tensor[T], error) { return t.BitwiseAndS(s) })
}

// BitwiseAndSInplace is the method form of BitwiseAndSInplace.
func (t *Tensor[T]) BitwiseAndSInplace(s T) (*Tensor[T], error) { return BitwiseAndSInplace(t, s) }

// BitwiseOrInplace applies | in place (aten::bitwise_or_.Tensor).
func BitwiseOrInplace[T DType](t, b *Tensor[T]) (*Tensor[T], error) {
	return inplaceWrite("bitwise_or_", t, func() (*Tensor[T], error) { return t.BitwiseOr(b) })
}

// BitwiseOrInplace is the method form of BitwiseOrInplace.
func (t *Tensor[T]) BitwiseOrInplace(b *Tensor[T]) (*Tensor[T], error) {
	return BitwiseOrInplace(t, b)
}

// BitwiseOrSInplace applies | with a scalar (aten::bitwise_or_.Scalar).
func BitwiseOrSInplace[T DType](t *Tensor[T], s T) (*Tensor[T], error) {
	return inplaceWrite("bitwise_or_", t, func() (*Tensor[T], error) { return t.BitwiseOrS(s) })
}

// BitwiseOrSInplace is the method form of BitwiseOrSInplace.
func (t *Tensor[T]) BitwiseOrSInplace(s T) (*Tensor[T], error) { return BitwiseOrSInplace(t, s) }

// BitwiseXorInplace applies ^ in place (aten::bitwise_xor_.Tensor).
func BitwiseXorInplace[T DType](t, b *Tensor[T]) (*Tensor[T], error) {
	return inplaceWrite("bitwise_xor_", t, func() (*Tensor[T], error) { return t.BitwiseXor(b) })
}

// BitwiseXorInplace is the method form of BitwiseXorInplace.
func (t *Tensor[T]) BitwiseXorInplace(b *Tensor[T]) (*Tensor[T], error) {
	return BitwiseXorInplace(t, b)
}

// BitwiseXorSInplace applies ^ with a scalar (aten::bitwise_xor_.Scalar).
func BitwiseXorSInplace[T DType](t *Tensor[T], s T) (*Tensor[T], error) {
	return inplaceWrite("bitwise_xor_", t, func() (*Tensor[T], error) { return t.BitwiseXorS(s) })
}

// BitwiseXorSInplace is the method form of BitwiseXorSInplace.
func (t *Tensor[T]) BitwiseXorSInplace(s T) (*Tensor[T], error) { return BitwiseXorSInplace(t, s) }

// BitwiseLeftShiftInplace shifts left in place (aten::bitwise_left_shift_).
func BitwiseLeftShiftInplace[T DType](t, b *Tensor[T]) (*Tensor[T], error) {
	return inplaceWrite("bitwise_left_shift_", t, func() (*Tensor[T], error) { return t.BitwiseLeftShift(b) })
}

// BitwiseLeftShiftInplace is the method form of BitwiseLeftShiftInplace.
func (t *Tensor[T]) BitwiseLeftShiftInplace(b *Tensor[T]) (*Tensor[T], error) {
	return BitwiseLeftShiftInplace(t, b)
}

// BitwiseRightShiftInplace shifts right in place (aten::bitwise_right_shift_).
func BitwiseRightShiftInplace[T DType](t, b *Tensor[T]) (*Tensor[T], error) {
	return inplaceWrite("bitwise_right_shift_", t, func() (*Tensor[T], error) { return t.BitwiseRightShift(b) })
}

// BitwiseRightShiftInplace is the method form of BitwiseRightShiftInplace.
func (t *Tensor[T]) BitwiseRightShiftInplace(b *Tensor[T]) (*Tensor[T], error) {
	return BitwiseRightShiftInplace(t, b)
}

// --- 随机族（creation.go 的 rootRand RNG；非确定采样按范围/统计断言） ---

// checkFloatT rejects non-float tensors for the random float family
// (torch: uniform_/normal_ "not implemented for 'Long'"). half/bf16 采样收容
// 味道（torch half uniform_/normal_/cauchy_/log_normal_/exponential_/poisson
// 均可用——2.4.0 探针；dirichlet/standard_gamma half torch 拒绝，各自入口
// 显式回绝）。
func checkFloatT[T DType](name string) error {
	switch any(zeroTyped[T]()).(type) {
	case float32, float64, Float16, BFloat16:
		return nil
	default:
		return fmt.Errorf("%w: %s not implemented for non-float dtype", ErrShapeMismatch, name)
	}
}

// BernoulliInplace draws Bernoulli(p) per element in place
// (aten::bernoulli_.Scalar). p must lie in [0,1] (torch 2.12.1 错误文案钉).
func BernoulliInplace[T DType](t *Tensor[T], p T) (*Tensor[T], error) {
	if err := inplaceGuard("bernoulli_", t); err != nil {
		return nil, err
	}
	f := asFloat64(p)
	if f < 0 || f > 1 {
		return nil, fmt.Errorf("%w: bernoulli_ expects p to be in [0, 1], but got p=%v", ErrShapeMismatch, f)
	}
	for i := range t.Impl.Numel {
		if rootRand.Float64() < f {
			t.WriteFlat(i, oneTyped[T]())
		} else {
			t.WriteFlat(i, zeroTyped[T]())
		}
	}
	return t, nil
}

// BernoulliInplace is the method form of BernoulliInplace.
func (t *Tensor[T]) BernoulliInplace(p T) (*Tensor[T], error) { return BernoulliInplace(t, p) }

// UniformInplace draws U[low, high) per element in place (aten::uniform_).
// low > high errors (torch 文案钉); low == high fills low everywhere. Float
// dtypes only (torch 拒绝 Long).
func UniformInplace[T DType](t *Tensor[T], low, high float64) (*Tensor[T], error) {
	if err := inplaceGuard("uniform_", t); err != nil {
		return nil, err
	}
	if err := checkFloatT[T]("uniform_"); err != nil {
		return nil, err
	}
	if low > high {
		return nil, fmt.Errorf("%w: uniform_ expects to return a [from, to) range, but found from=%v > to=%v", ErrShapeMismatch, low, high)
	}
	for i := range t.Impl.Numel {
		t.WriteFlat(i, fromFloat64[T](low+rootRand.Float64()*(high-low)))
	}
	return t, nil
}

// UniformInplace is the method form of UniformInplace.
func (t *Tensor[T]) UniformInplace(low, high float64) (*Tensor[T], error) {
	return UniformInplace(t, low, high)
}

// NormalInplace draws N(mean, std) per element in place (aten::normal_).
// std must be >= 0 (std == 0 fills mean, torch 探针钉). Float dtypes only.
func NormalInplace[T DType](t *Tensor[T], mean, std float64) (*Tensor[T], error) {
	if err := inplaceGuard("normal_", t); err != nil {
		return nil, err
	}
	if err := checkFloatT[T]("normal_"); err != nil {
		return nil, err
	}
	if std < 0 {
		return nil, fmt.Errorf("%w: normal expects std >= 0.0, but found std %v", ErrShapeMismatch, std)
	}
	for i := range t.Impl.Numel {
		t.WriteFlat(i, fromFloat64[T](mean+std*rootRand.NormFloat64()))
	}
	return t, nil
}

// NormalInplace is the method form of NormalInplace.
func (t *Tensor[T]) NormalInplace(mean, std float64) (*Tensor[T], error) {
	return NormalInplace(t, mean, std)
}

// RandomInplace draws integers uniform in [low, high) in place
// (aten::random_.from_to)，float dtype 落整数值（torch random_ 即整数采样：
// f32 上界 2^24、f64 2^53、i64 2^63-1，为必填 [low, high) 形式；无参默认上界
// 由 dtype 决定，Go 无默认实参故不提供）。torch 对 bool 也支持 random_，此处
// 与 uniform_/normal_ 一并拒绝 bool/complex——记录的 divergence。
func RandomInplace[T DType](t *Tensor[T], low, high int64) (*Tensor[T], error) {
	if err := inplaceGuard("random_", t); err != nil {
		return nil, err
	}
	switch any(zeroTyped[T]()).(type) {
	case bool, complex64, complex128:
		return nil, fmt.Errorf("%w: random_ not implemented for dtype %T", ErrShapeMismatch, zeroTyped[T]())
	}
	if high <= low {
		return nil, fmt.Errorf("%w: random_ expects to return a [from, to) range, but found from=%d >= to=%d", ErrShapeMismatch, low, high)
	}
	for i := range t.Impl.Numel {
		v := low + rootRand.Int64N(high-low)
		var w T
		if _, isInt := any(w).(int64); isInt {
			w = any(v).(T)
		} else {
			w = fromFloat64[T](float64(v))
		}
		t.WriteFlat(i, w)
	}
	return t, nil
}

// RandomInplace is the method form of RandomInplace.
func (t *Tensor[T]) RandomInplace(low, high int64) (*Tensor[T], error) {
	return RandomInplace(t, low, high)
}

// --- 激活 in-place ---

// ReluInplace applies max(t,0) in place (aten::relu_).
func ReluInplace[T DType](t *Tensor[T]) (*Tensor[T], error) {
	return inplaceWrite("relu_", t, func() (*Tensor[T], error) { return t.Relu() })
}

// ReluInplace is the method form of ReluInplace.
func (t *Tensor[T]) ReluInplace() (*Tensor[T], error) { return ReluInplace(t) }

// SeluInplace applies SELU in place (aten::selu_)。torch 无 Tensor.selu_
// Python 绑定（探针：AttributeError），钉值经 F.selu(inplace=True) 取得；
// 内核复用 activations.go seluKernel（int64 沿用 floatFn1 的落 0 行为，
// torch 对 int 报 RuntimeError——记录的 divergence）。
func SeluInplace[T DType](t *Tensor[T]) (*Tensor[T], error) {
	return inplaceWrite("selu_", t, func() (*Tensor[T], error) { return unary(t, floatFn1[T](seluKernel)) })
}

// SeluInplace is the method form of SeluInplace.
func (t *Tensor[T]) SeluInplace() (*Tensor[T], error) { return SeluInplace(t) }

// --- scatter / index_add ---

// ScatterInplace writes src values into index positions of t along dim in
// place (aten::scatter_.src)。重复 index 最后写赢（torch 探针钉
// [0,7,0,0]）；经 scatter_ops.go scatterDims 校验后走 Clone+写回，避免
// scatterInto 的连续布局假设误伤非连续视图。
func ScatterInplace[T DType](t *Tensor[T], dim int, index *Tensor[int64], src *Tensor[T]) (*Tensor[T], error) {
	if err := inplaceGuard("scatter_", t); err != nil {
		return nil, err
	}
	d, _, indT, err := scatterDims("scatter_", t, dim, index, src)
	if err != nil {
		return nil, err
	}
	out := scatterInto(t.Clone(), d, indexInts(indT), src, len(t.Impl.Sizes), false)
	inplaceCopy(t, out)
	return t, nil
}

// ScatterInplace is the method form of ScatterInplace.
func (t *Tensor[T]) ScatterInplace(dim int, index *Tensor[int64], src *Tensor[T]) (*Tensor[T], error) {
	return ScatterInplace(t, dim, index, src)
}

// IndexAddInplace adds source slices into t at index positions along dim in
// place (aten::index_add_); 重复 index 累加。
func IndexAddInplace[T DType](t *Tensor[T], dim int, indices *Tensor[int64], source *Tensor[T]) (*Tensor[T], error) {
	if err := inplaceGuard("index_add_", t); err != nil {
		return nil, err
	}
	d, _, indT, err := scatterDims("index_add_", t, dim, indices, source)
	if err != nil {
		return nil, err
	}
	out := scatterInto(t.Clone(), d, indexInts(indT), source, len(t.Impl.Sizes), true)
	inplaceCopy(t, out)
	return t, nil
}

// IndexAddInplace is the method form of IndexAddInplace.
func (t *Tensor[T]) IndexAddInplace(dim int, indices *Tensor[int64], source *Tensor[T]) (*Tensor[T], error) {
	return IndexAddInplace(t, dim, indices, source)
}

// 一元 in-place 补全（内核复用 out-of-place 同名函数）。
//
// 全部走 inplaceWrite：guard → out-of-place 内核 → shape 保形校验 → 逻辑序写回。
// 领域校验（asin/acos/atanh/acosh）由 out-of-place 前置检查承担，in-place 与
// torch 一样在写回前报错（不产生部分写入）。

// inplaceUnary wraps the out-of-place unary op t.op() into an in-place write.
func inplaceUnary[T DType](name string, t *Tensor[T], op func() (*Tensor[T], error)) (*Tensor[T], error) {
	return inplaceWrite(name, t, op)
}

// AbsInplace applies |t| in place (aten::abs_); kernel Abs (ops.go).
func AbsInplace[T DType](t *Tensor[T]) (*Tensor[T], error) {
	return inplaceUnary("abs_", t, t.Abs)
}

// AbsInplace is the method form of AbsInplace.
func (t *Tensor[T]) AbsInplace() (*Tensor[T], error) { return AbsInplace(t) }

// AcosInplace applies arccos in place (aten::acos_); kernel Acos (unary_math.go).
func AcosInplace[T DType](t *Tensor[T]) (*Tensor[T], error) {
	return inplaceUnary("acos_", t, t.Acos)
}

// AcosInplace is the method form of AcosInplace.
func (t *Tensor[T]) AcosInplace() (*Tensor[T], error) { return AcosInplace(t) }

// AcoshInplace applies arccosh in place (aten::acosh_); kernel Acosh (ops.go).
func AcoshInplace[T DType](t *Tensor[T]) (*Tensor[T], error) {
	return inplaceUnary("acosh_", t, t.Acosh)
}

// AcoshInplace is the method form of AcoshInplace.
func (t *Tensor[T]) AcoshInplace() (*Tensor[T], error) { return AcoshInplace(t) }

// AsinInplace applies arcsin in place (aten::asin_); kernel Asin (unary_math.go).
func AsinInplace[T DType](t *Tensor[T]) (*Tensor[T], error) {
	return inplaceUnary("asin_", t, t.Asin)
}

// AsinInplace is the method form of AsinInplace.
func (t *Tensor[T]) AsinInplace() (*Tensor[T], error) { return AsinInplace(t) }

// AsinhInplace applies arcsinh in place (aten::asinh_); kernel Asinh (ops.go).
func AsinhInplace[T DType](t *Tensor[T]) (*Tensor[T], error) {
	return inplaceUnary("asinh_", t, t.Asinh)
}

// AsinhInplace is the method form of AsinhInplace.
func (t *Tensor[T]) AsinhInplace() (*Tensor[T], error) { return AsinhInplace(t) }

// AtanInplace applies arctan in place (aten::atan_); kernel Atan (unary_math.go).
func AtanInplace[T DType](t *Tensor[T]) (*Tensor[T], error) {
	return inplaceUnary("atan_", t, t.Atan)
}

// AtanInplace is the method form of AtanInplace.
func (t *Tensor[T]) AtanInplace() (*Tensor[T], error) { return AtanInplace(t) }

// Atan2Inplace replaces t with atan2(t, b) in place (aten::atan2_). torch 的
// atan2_ 语义是 self = atan2(self, other)（探针钉：a.atan2_(b)）；广播须保形。
func Atan2Inplace[T DType](t, b *Tensor[T]) (*Tensor[T], error) {
	return inplaceWrite("atan2_", t, func() (*Tensor[T], error) { return t.Atan2(b) })
}

// Atan2Inplace is the method form of Atan2Inplace.
func (t *Tensor[T]) Atan2Inplace(b *Tensor[T]) (*Tensor[T], error) { return Atan2Inplace(t, b) }

// AtanhInplace applies arctanh in place (aten::atanh_); kernel Atanh (ops.go).
func AtanhInplace[T DType](t *Tensor[T]) (*Tensor[T], error) {
	return inplaceUnary("atanh_", t, t.Atanh)
}

// AtanhInplace is the method form of AtanhInplace.
func (t *Tensor[T]) AtanhInplace() (*Tensor[T], error) { return AtanhInplace(t) }

// CeilInplace rounds up in place (aten::ceil_); kernel Ceil (ops.go).
func CeilInplace[T DType](t *Tensor[T]) (*Tensor[T], error) {
	return inplaceUnary("ceil_", t, t.Ceil)
}

// CeilInplace is the method form of CeilInplace.
func (t *Tensor[T]) CeilInplace() (*Tensor[T], error) { return CeilInplace(t) }

// CeluInplace applies CELU(α) in place (aten::celu_)。torch 无 Tensor.celu_
// 绑定（探针 AttributeError），钉值经 F.celu(inplace=True)；内核复用
// activations.go 的 CELU（α 校验在其内，写回前报错）。
func CeluInplace[T DType](t *Tensor[T], alpha T) (*Tensor[T], error) {
	return inplaceWrite("celu_", t, func() (*Tensor[T], error) { return t.CELU(alpha) })
}

// CeluInplace is the method form of CeluInplace.
func (t *Tensor[T]) CeluInplace(alpha T) (*Tensor[T], error) { return CeluInplace(t, alpha) }

// ErfInplace applies erf in place (aten::erf_); kernel Erf (activations.go).
func ErfInplace[T DType](t *Tensor[T]) (*Tensor[T], error) {
	return inplaceUnary("erf_", t, t.Erf)
}

// ErfInplace is the method form of ErfInplace.
func (t *Tensor[T]) ErfInplace() (*Tensor[T], error) { return ErfInplace(t) }

// ErfcInplace applies erfc in place (aten::erfc_); kernel Erfc (activations.go).
func ErfcInplace[T DType](t *Tensor[T]) (*Tensor[T], error) {
	return inplaceUnary("erfc_", t, t.Erfc)
}

// ErfcInplace is the method form of ErfcInplace.
func (t *Tensor[T]) ErfcInplace() (*Tensor[T], error) { return ErfcInplace(t) }

// ExpInplace applies exp in place (aten::exp_); kernel Exp (ops.go).
func ExpInplace[T DType](t *Tensor[T]) (*Tensor[T], error) {
	return inplaceUnary("exp_", t, t.Exp)
}

// ExpInplace is the method form of ExpInplace.
func (t *Tensor[T]) ExpInplace() (*Tensor[T], error) { return ExpInplace(t) }

// Expm1Inplace applies e^t−1 in place (aten::expm1_); kernel Expm1 (ops.go).
func Expm1Inplace[T DType](t *Tensor[T]) (*Tensor[T], error) {
	return inplaceUnary("expm1_", t, t.Expm1)
}

// Expm1Inplace is the method form of Expm1Inplace.
func (t *Tensor[T]) Expm1Inplace() (*Tensor[T], error) { return Expm1Inplace(t) }

// FloorInplace rounds down in place (aten::floor_); kernel Floor (ops.go).
func FloorInplace[T DType](t *Tensor[T]) (*Tensor[T], error) {
	return inplaceUnary("floor_", t, t.Floor)
}

// FloorInplace is the method form of FloorInplace.
func (t *Tensor[T]) FloorInplace() (*Tensor[T], error) { return FloorInplace(t) }

// LogInplace applies ln in place (aten::log_); kernel Log (ops.go).
func LogInplace[T DType](t *Tensor[T]) (*Tensor[T], error) {
	return inplaceUnary("log_", t, t.Log)
}

// LogInplace is the method form of LogInplace.
func (t *Tensor[T]) LogInplace() (*Tensor[T], error) { return LogInplace(t) }

// Log2Inplace applies log2 in place (aten::log2_); kernel Log2 (ops.go).
func Log2Inplace[T DType](t *Tensor[T]) (*Tensor[T], error) {
	return inplaceUnary("log2_", t, t.Log2)
}

// Log2Inplace is the method form of Log2Inplace.
func (t *Tensor[T]) Log2Inplace() (*Tensor[T], error) { return Log2Inplace(t) }

// Log10Inplace applies log10 in place (aten::log10_); kernel Log10 (ops.go).
func Log10Inplace[T DType](t *Tensor[T]) (*Tensor[T], error) {
	return inplaceUnary("log10_", t, t.Log10)
}

// Log10Inplace is the method form of Log10Inplace.
func (t *Tensor[T]) Log10Inplace() (*Tensor[T], error) { return Log10Inplace(t) }

// Log1pInplace applies ln(1+t) in place (aten::log1p_); kernel Log1p (ops.go).
func Log1pInplace[T DType](t *Tensor[T]) (*Tensor[T], error) {
	return inplaceUnary("log1p_", t, t.Log1p)
}

// Log1pInplace is the method form of Log1pInplace.
func (t *Tensor[T]) Log1pInplace() (*Tensor[T], error) { return Log1pInplace(t) }

// NegInplace negates in place (aten::neg_); kernel Neg (ops.go).
func NegInplace[T DType](t *Tensor[T]) (*Tensor[T], error) {
	return inplaceUnary("neg_", t, t.Neg)
}

// NegInplace is the method form of NegInplace.
func (t *Tensor[T]) NegInplace() (*Tensor[T], error) { return NegInplace(t) }

// RoundInplace rounds halves-to-even in place (aten::round_); kernel Round (ops.go).
func RoundInplace[T DType](t *Tensor[T]) (*Tensor[T], error) {
	return inplaceUnary("round_", t, t.Round)
}

// RoundInplace is the method form of RoundInplace.
func (t *Tensor[T]) RoundInplace() (*Tensor[T], error) { return RoundInplace(t) }

// SigmoidInplace applies σ in place (aten::sigmoid_); kernel Sigmoid
// (activations.go)。
func SigmoidInplace[T DType](t *Tensor[T]) (*Tensor[T], error) {
	return inplaceUnary("sigmoid_", t, t.Sigmoid)
}

// SigmoidInplace is the method form of SigmoidInplace.
func (t *Tensor[T]) SigmoidInplace() (*Tensor[T], error) { return SigmoidInplace(t) }

// SinInplace applies sin in place (aten::sin_); kernel Sin (unary_math.go).
func SinInplace[T DType](t *Tensor[T]) (*Tensor[T], error) {
	return inplaceUnary("sin_", t, t.Sin)
}

// SinInplace is the method form of SinInplace.
func (t *Tensor[T]) SinInplace() (*Tensor[T], error) { return SinInplace(t) }

// SinhInplace applies sinh in place (aten::sinh_); kernel Sinh (unary_math.go).
func SinhInplace[T DType](t *Tensor[T]) (*Tensor[T], error) {
	return inplaceUnary("sinh_", t, t.Sinh)
}

// SinhInplace is the method form of SinhInplace.
func (t *Tensor[T]) SinhInplace() (*Tensor[T], error) { return SinhInplace(t) }

// SqrtInplace applies √ in place (aten::sqrt_); kernel Sqrt (ops.go).
func SqrtInplace[T DType](t *Tensor[T]) (*Tensor[T], error) {
	return inplaceUnary("sqrt_", t, t.Sqrt)
}

// SqrtInplace is the method form of SqrtInplace.
func (t *Tensor[T]) SqrtInplace() (*Tensor[T], error) { return SqrtInplace(t) }

// TanInplace applies tan in place (aten::tan_); kernel Tan (unary_math.go).
func TanInplace[T DType](t *Tensor[T]) (*Tensor[T], error) {
	return inplaceUnary("tan_", t, t.Tan)
}

// TanInplace is the method form of TanInplace.
func (t *Tensor[T]) TanInplace() (*Tensor[T], error) { return TanInplace(t) }

// TanhInplace applies tanh in place (aten::tanh_); kernel Tanh (activations.go).
func TanhInplace[T DType](t *Tensor[T]) (*Tensor[T], error) {
	return inplaceUnary("tanh_", t, t.Tanh)
}

// TanhInplace is the method form of TanhInplace.
func (t *Tensor[T]) TanhInplace() (*Tensor[T], error) { return TanhInplace(t) }

// TruncInplace truncates in place (aten::trunc_); kernel Trunc (unary_math.go).
func TruncInplace[T DType](t *Tensor[T]) (*Tensor[T], error) {
	return inplaceUnary("trunc_", t, t.Trunc)
}

// TruncInplace is the method form of TruncInplace.
func (t *Tensor[T]) TruncInplace() (*Tensor[T], error) { return TruncInplace(t) }

// FracInplace keeps the fractional part in place (aten::frac_); kernel Frac
// (unary_math.go)。
func FracInplace[T DType](t *Tensor[T]) (*Tensor[T], error) {
	return inplaceUnary("frac_", t, t.Frac)
}

// FracInplace is the method form of FracInplace.
func (t *Tensor[T]) FracInplace() (*Tensor[T], error) { return FracInplace(t) }

// addcmul_/addcdiv_ 单张量。

// AddCMulInplace adds value·t1·t2 in place (aten::addcmul_)。语义与 foreach
// 版（AddCMul）一致：self + value·t1·t2（探针钉 [1,2].addcmul_([10,20],[3,4],
// value=0.5)=[16,42]）；广播须保形。
func AddCMulInplace[T DType](t, t1, t2 *Tensor[T], value T) (*Tensor[T], error) {
	return inplaceWrite("addcmul_", t, func() (*Tensor[T], error) { return t.AddCMul(t1, t2, value) })
}

// AddCMulInplace is the method form of AddCMulInplace.
func (t *Tensor[T]) AddCMulInplace(t1, t2 *Tensor[T], value T) (*Tensor[T], error) {
	return AddCMulInplace(t, t1, t2, value)
}

// AddCDivInplace adds value·t1/t2 in place (aten::addcdiv_)。探针钉
// [1,2].addcdiv_([10,20],[4,8],value=0.5)=[2.25,3.25]。
func AddCDivInplace[T DType](t, t1, t2 *Tensor[T], value T) (*Tensor[T], error) {
	return inplaceWrite("addcdiv_", t, func() (*Tensor[T], error) { return t.AddCDiv(t1, t2, value) })
}

// AddCDivInplace is the method form of AddCDivInplace.
func (t *Tensor[T]) AddCDivInplace(t1, t2 *Tensor[T], value T) (*Tensor[T], error) {
	return AddCDivInplace(t, t1, t2, value)
}

// bitwise_not_。

// BitwiseNotInplace applies ~t in place (aten::bitwise_not_)；仅 int64/bool
// （float 沿 BitwiseNot 报错，torch 同）。
func BitwiseNotInplace[T DType](t *Tensor[T]) (*Tensor[T], error) {
	return inplaceWrite("bitwise_not_", t, t.BitwiseNot)
}

// BitwiseNotInplace is the method form of BitwiseNotInplace.
func (t *Tensor[T]) BitwiseNotInplace() (*Tensor[T], error) { return BitwiseNotInplace(t) }

// clamp Tensor 边界（域注明：本文件只做 in-place，非 in-place
// 的 ClampT/ClipT 亦置于此，因 ops.go 已有标量版本、Tensor 边界版本与
// in-place 版语义同族）。

// ClampT clamps with Tensor bounds (aten::clamp.Tensor): nil min/max 不设界
// （torch clamp(None, max) 语义；双 nil 报错，torch 文案钉）。min/max 各自
// 广播；backward：g 仅在 min < x < max 处通过，x 压在 min 上给 min、压在
// max 上给 max（平局 x==bound 时 torch 的 mask 语义：min 先检查 x>=min，
// max 仅在 x<max 时通过——探针钉 xg=[1,1,1,1,0,0,0,0], mng=[0,0,0,0,1,0,1,0],
// mxg=[0,0,0,0,0,1,0,1]）。
func ClampT[T DType](t, min, max *Tensor[T]) (*Tensor[T], error) {
	if min == nil && max == nil {
		return nil, fmt.Errorf("%w: clamp: At least one of 'min' or 'max' must not be nil", ErrShapeMismatch)
	}
	ts := t.Impl.Sizes
	minReal, maxReal := min, max
	var ms, xs []int
	if min != nil {
		ms = min.Impl.Sizes
	}
	if max != nil {
		xs = max.Impl.Sizes
	}
	// record 不接受 nil 输入：nil 界用占位标量（0 值、无梯度需求）补槽，
	// backward 沿 minReal/maxReal 只给真实存在的界分配梯度（对应槽 nil）。
	if min == nil {
		min = scalarTensor(zeroTyped[T]())
	}
	if max == nil {
		max = scalarTensor(zeroTyped[T]())
	}
	return record("ClampT", []*Tensor[T]{t, min, max},
		func() (*Tensor[T], error) {
			return clampTBroadcast(t, minReal, maxReal)
		},
		func(g, _ *Tensor[T]) ([]*Tensor[T], error) {
			return clampTBackward(g, t, minReal, maxReal, ts, ms, xs)
		})
}

// clampTBroadcast computes clamp over the broadcast of (t, min, max);
// nil bounds skip. 逐元素走 iterSeq 逻辑序（自然处理 stride=0 广播视图）。
func clampTBroadcast[T DType](t, min, max *Tensor[T]) (*Tensor[T], error) {
	shape := t.Impl.Sizes
	for _, b := range []*Tensor[T]{min, max} {
		if b == nil {
			continue
		}
		s, err := broadcastShapes(shape, b.Impl.Sizes)
		if err != nil {
			return nil, err
		}
		shape = s
	}
	data := make([]T, product(shape))
	for i := range data {
		v := flatValue(t, broadcastFlat(t.Impl.Sizes, shape, i))
		if min != nil {
			mv := flatValue(min, broadcastFlat(min.Impl.Sizes, shape, i))
			if gtAny(any(mv), any(v)) {
				v = mv
			}
		}
		if max != nil {
			xv := flatValue(max, broadcastFlat(max.Impl.Sizes, shape, i))
			if gtAny(any(v), any(xv)) {
				v = xv
			}
		}
		data[i] = v
	}
	return tensorFrom(data, shape)
}

// clampTBackward distributes g to self/min/max: self keeps g where
// min < x < max（min 压制处给 min；max 压制处给 max；平局归 self，与 torch
// mask 语义一致）。广播槽多重映射时累加（探针钉 xg=[1,1,1,1,0,0,0,0]、
// mng=[0,0,0,0,1,0,1,0]、mxg=[0,0,0,0,0,1,0,1]）。
func clampTBackward[T DType](g, t, min, max *Tensor[T], ts, ms, xs []int) ([]*Tensor[T], error) {
	gt := make([]T, product(ts))
	var gm, gx []T
	if min != nil {
		gm = make([]T, product(ms))
	}
	if max != nil {
		gx = make([]T, product(xs))
	}
	shape := g.Impl.Sizes
	add := func(dst []T, di int, v T) {
		dst[di] = fromFloat64[T](asFloat64(dst[di]) + asFloat64(v))
	}
	i := 0
	for gv := range g.IterSeq() {
		ti := broadcastFlat(ts, shape, i)
		xv := flatValue(t, ti)
		pass := true
		if min != nil {
			mi := broadcastFlat(ms, shape, i)
			mv := flatValue(min, mi)
			if gtAny(any(mv), any(xv)) {
				add(gm, mi, gv) // x 压在 min 上 → 梯度流给 min（累加广播）
				pass = false
			}
		}
		if pass && max != nil {
			xi := broadcastFlat(xs, shape, i)
			xmax := flatValue(max, xi)
			if gtAny(any(xv), any(xmax)) {
				add(gx, xi, gv) // x 压在 max 上 → 梯度流给 max
				pass = false
			}
		}
		if pass {
			add(gt, ti, gv)
		}
		i++
	}
	out := []*Tensor[T]{}
	for _, spec := range []struct {
		data  []T
		sizes []int
	}{{gt, ts}, {gm, ms}, {gx, xs}} {
		if spec.data == nil {
			out = append(out, nil)
			continue
		}
		d, err := tensorFrom(spec.data, spec.sizes)
		if err != nil {
			return nil, err
		}
		out = append(out, d)
	}
	return out, nil
}

// ClampT is the method form of ClampT.
func (t *Tensor[T]) ClampT(min, max *Tensor[T]) (*Tensor[T], error) { return ClampT(t, min, max) }

// ClipT is torch's clip with Tensor bounds — documented alias of ClampT
// (functional.py clip == clamp).
func ClipT[T DType](t, min, max *Tensor[T]) (*Tensor[T], error) { return ClampT(t, min, max) }

// ClipT is the method form of ClipT.
func (t *Tensor[T]) ClipT(min, max *Tensor[T]) (*Tensor[T], error) { return ClipT(t, min, max) }

// ClampTInplace is the in-place form of ClampT (aten::clamp_.Tensor)。
func ClampTInplace[T DType](t, min, max *Tensor[T]) (*Tensor[T], error) {
	return inplaceWrite("clamp_", t, func() (*Tensor[T], error) { return ClampT(t, min, max) })
}

// ClampTInplace is the method form of ClampTInplace.
func (t *Tensor[T]) ClampTInplace(min, max *Tensor[T]) (*Tensor[T], error) {
	return ClampTInplace(t, min, max)
}

// ClipTInplace is torch's clip_ with Tensor bounds — alias of ClampTInplace.
func ClipTInplace[T DType](t, min, max *Tensor[T]) (*Tensor[T], error) {
	return ClampTInplace(t, min, max)
}

// ClipTInplace is the method form of ClipTInplace.
func (t *Tensor[T]) ClipTInplace(min, max *Tensor[T]) (*Tensor[T], error) {
	return ClipTInplace(t, min, max)
}

// alpha_dropout_。

// AlphaDropoutInplace applies SELU-native alpha dropout in place
// (aten::alpha_dropout_)。train 态按 dropout_more.go 的 alphaDropoutTransform
// 仿射掩码逐元素采样（每元素一次 draw，与 AlphaDropout 一致）；eval 态恒等
// 返回（torch F.alpha_dropout(training=False) 原样返回）。p 校验沿
// alphaDropoutCore 的 [0,1) 约定。非可微（torch 该算子 backward 端也按随机
// mask 线性化，此处 in-place 无图），无 record。
func AlphaDropoutInplace[T DType](t *Tensor[T], p float64, train bool) (*Tensor[T], error) {
	if err := inplaceGuard("alpha_dropout_", t); err != nil {
		return nil, err
	}
	if p < 0 || p >= 1 {
		return nil, fmt.Errorf("%w: alpha_dropout_ probability %v outside [0,1)", ErrDimInvalid, p)
	}
	if !train {
		return t, nil
	}
	ap, scale, shift := alphaDropoutTransform(p)
	for i := range t.Impl.Numel {
		if rootRand.Float64() < p {
			t.WriteFlat(i, fromFloat64[T](scale*ap+shift))
		} else {
			t.WriteFlat(i, fromFloat64[T](scale*asFloat64(flatValue(t, i))+shift))
		}
	}
	return t, nil
}

// AlphaDropoutInplace is the method form of AlphaDropoutInplace.
func (t *Tensor[T]) AlphaDropoutInplace(p float64, train bool) (*Tensor[T], error) {
	return AlphaDropoutInplace(t, p, train)
}

// 激活 in-place / dropout in-place / 一元尾巴 / cum_ / lerp_。

// GeluInplace applies exact GELU in place (aten::gelu_). torch 无 Tensor.gelu_
// Python 绑定（探针 AttributeError），钉值经 aten gelu_ / F.gelu 取得；内核复用
// activations.go geluF（exact erf 形式，torch 默认 approximate='none'）。
func GeluInplace[T DType](t *Tensor[T]) (*Tensor[T], error) {
	return inplaceWrite("gelu_", t, func() (*Tensor[T], error) { return unary(t, geluF[T]) })
}

// GeluInplace is the method form of GeluInplace.
func (t *Tensor[T]) GeluInplace() (*Tensor[T], error) { return GeluInplace(t) }

// LeakyReLUInplace applies LeakyReLU in place (aten::leaky_relu_)。torch 无
// Tensor.leaky_relu_ 绑定，钉值经 torch._C._nn.leaky_relu_；内核复用
// activations.go 的 LeakyReLU。
func LeakyReLUInplace[T DType](t *Tensor[T], negativeSlope T) (*Tensor[T], error) {
	return inplaceWrite("leaky_relu_", t, func() (*Tensor[T], error) { return t.LeakyReLU(negativeSlope) })
}

// LeakyReLUInplace is the method form of LeakyReLUInplace.
func (t *Tensor[T]) LeakyReLUInplace(negativeSlope T) (*Tensor[T], error) {
	return LeakyReLUInplace(t, negativeSlope)
}

// HardtanhInplace clamps to [minVal, maxVal] in place (aten::hardtanh_)；
// 内核复用 activations.go 的 Hardtanh。
func HardtanhInplace[T DType](t *Tensor[T], minVal, maxVal T) (*Tensor[T], error) {
	return inplaceWrite("hardtanh_", t, func() (*Tensor[T], error) { return t.Hardtanh(minVal, maxVal) })
}

// HardtanhInplace is the method form of HardtanhInplace.
func (t *Tensor[T]) HardtanhInplace(minVal, maxVal T) (*Tensor[T], error) {
	return HardtanhInplace(t, minVal, maxVal)
}

// Hardsigmoid applies the hard sigmoid (aten::hardsigmoid): clamp(x/6+1/2, 0, 1).
// Backward: |x| < 3 → g/6, else 0 (derivatives.yaml hardsigmoid).
func (t *Tensor[T]) Hardsigmoid() (*Tensor[T], error) {
	return record("Hardsigmoid", []*Tensor[T]{t},
		func() (*Tensor[T], error) {
			return unary(t, floatFn1[T](func(x float64) float64 {
				return min(max(x/6+0.5, 0), 1)
			}))
		},
		func(g, _ *Tensor[T]) ([]*Tensor[T], error) {
			ga, err := binaryOp(nil, g, t, func(gv, x T) T {
				return floatKernel2(gv, x, func(gf, xf float64) float64 {
					if xf > -3 && xf < 3 {
						return gf / 6
					}
					return 0
				})
			})
			return []*Tensor[T]{ga}, err
		})
}

// Hardsigmoid is the function form of (*Tensor[T]).Hardsigmoid.
func Hardsigmoid[T DType](t *Tensor[T]) (*Tensor[T], error) { return t.Hardsigmoid() }

// HardsigmoidInplace applies the hard sigmoid in place (aten::hardsigmoid_)；
// torch 无 Tensor.hardsigmoid_ 绑定，钉值经 torch._C._nn.hardsigmoid_。
func HardsigmoidInplace[T DType](t *Tensor[T]) (*Tensor[T], error) {
	return inplaceWrite("hardsigmoid_", t, t.Hardsigmoid)
}

// HardsigmoidInplace is the method form of HardsigmoidInplace.
func (t *Tensor[T]) HardsigmoidInplace() (*Tensor[T], error) { return HardsigmoidInplace(t) }

// HardswishInplace applies HardSwish in place (aten::hardswish_)；torch 无
// Tensor.hardswish_ 绑定，钉值经 torch._C._nn.hardswish_；内核复用
// activations.go 的 Hardswish。
func HardswishInplace[T DType](t *Tensor[T]) (*Tensor[T], error) {
	return inplaceWrite("hardswish_", t, t.Hardswish)
}

// HardswishInplace is the method form of HardswishInplace.
func (t *Tensor[T]) HardswishInplace() (*Tensor[T], error) { return HardswishInplace(t) }

// ELUInplace applies ELU(α) in place (aten::elu_)；torch 无 Tensor.elu_ 绑定，
// 钉值经 torch._C._nn.elu_；内核复用 activations.go 的 ELU。
func ELUInplace[T DType](t *Tensor[T], alpha T) (*Tensor[T], error) {
	return inplaceWrite("elu_", t, func() (*Tensor[T], error) { return t.ELU(alpha) })
}

// ELUInplace is the method form of ELUInplace.
func (t *Tensor[T]) ELUInplace(alpha T) (*Tensor[T], error) { return ELUInplace(t, alpha) }

// SiluInplace applies SiLU in place (aten::silu_)。torch 无 Tensor.silu_
// Python 绑定（探针 AttributeError），但 aten 算子存在（torch.ops.aten.silu_），
// 钉值经其取得；内核复用 activations.go siluKernel。
func SiluInplace[T DType](t *Tensor[T]) (*Tensor[T], error) {
	return inplaceWrite("silu_", t, func() (*Tensor[T], error) { return unary(t, floatFn1[T](siluKernel)) })
}

// SiluInplace is the method form of SiluInplace.
func (t *Tensor[T]) SiluInplace() (*Tensor[T], error) { return SiluInplace(t) }

// DropoutInplace applies inverted dropout in place (aten::dropout_, F.dropout
// inplace=True)：train 态按 Bernoulli(1−p) 掩码置零并放大 1/(1−p)（与
// dropout_more.go channelDropout 的逐元素版本一致）；eval 恒等返回（torch
// dropout_ training=False 原样返回 self）。p 校验 [0,1]（torch 探针钉文案）。
// 非 in-place 图路径用根包函数态 Dropout（activations_misc.go，掩码进图）。
func DropoutInplace[T DType](t *Tensor[T], p float64, train bool) (*Tensor[T], error) {
	if err := inplaceGuard("dropout_", t); err != nil {
		return nil, err
	}
	if p < 0 || p > 1 {
		return nil, fmt.Errorf("%w: dropout_ probability has to be between 0 and 1, but got %v", ErrDimInvalid, p)
	}
	if !train || p == 0 {
		return t, nil
	}
	scale := 1 / (1 - p)
	for i := range t.Impl.Numel {
		if rootRand.Float64() < p {
			t.WriteFlat(i, zeroTyped[T]())
		} else {
			t.WriteFlat(i, scaleFloat(flatValue(t, i), scale))
		}
	}
	return t, nil
}

// DropoutInplace is the method form of DropoutInplace.
func (t *Tensor[T]) DropoutInplace(p float64, train bool) (*Tensor[T], error) {
	return DropoutInplace(t, p, train)
}

// FeatureDropoutInplace zeroes whole (n,c) planes in place
// (aten::feature_dropout_, F.dropout1d/2d/3d 的 in-place 版)：每平面一次
// Bernoulli(1−p) 采样，幸存平面放大 1/(1−p)；eval 恒等。rank ≥ 2（torch 探针
// 钉 "Feature dropout requires at least 2 dimensions"）。
func FeatureDropoutInplace[T DType](t *Tensor[T], p float64, train bool) (*Tensor[T], error) {
	if err := inplaceGuard("feature_dropout_", t); err != nil {
		return nil, err
	}
	if p < 0 || p > 1 {
		return nil, fmt.Errorf("%w: feature_dropout_ probability has to be between 0 and 1, but got %v", ErrDimInvalid, p)
	}
	if len(t.Impl.Sizes) < 2 {
		return nil, fmt.Errorf("%w: feature_dropout_ requires at least 2 dimensions in the input, got %v", ErrShapeMismatch, t.Impl.Sizes)
	}
	if !train || p == 0 {
		return t, nil
	}
	scale := 1 / (1 - p)
	plane := product(t.Impl.Sizes[2:])
	nPlanes := t.Impl.Numel / plane
	drops := make([]bool, nPlanes)
	for pi := range drops {
		drops[pi] = rootRand.Float64() < p
	}
	for i := range t.Impl.Numel {
		if drops[i/plane] {
			t.WriteFlat(i, zeroTyped[T]())
		} else {
			t.WriteFlat(i, scaleFloat(flatValue(t, i), scale))
		}
	}
	return t, nil
}

// FeatureDropoutInplace is the method form of FeatureDropoutInplace.
func (t *Tensor[T]) FeatureDropoutInplace(p float64, train bool) (*Tensor[T], error) {
	return FeatureDropoutInplace(t, p, train)
}

// FeatureAlphaDropoutInplace applies channel-wise alpha dropout in place
// (aten::feature_alpha_dropout_)：整通道置换为 scale·α′+shift 饱和值，幸存
// 通道过 scale·x+shift 仿射（与 dropout_more.go alphaDropoutTransform 常数
// 一致）；eval 恒等返回。p 校验 [0,1)，rank ≥ 2。
func FeatureAlphaDropoutInplace[T DType](t *Tensor[T], p float64, train bool) (*Tensor[T], error) {
	if err := inplaceGuard("feature_alpha_dropout_", t); err != nil {
		return nil, err
	}
	if p < 0 || p >= 1 {
		return nil, fmt.Errorf("%w: feature_alpha_dropout_ probability %v outside [0,1)", ErrDimInvalid, p)
	}
	if len(t.Impl.Sizes) < 2 {
		return nil, fmt.Errorf("%w: feature_alpha_dropout_ requires at least 2 dimensions in the input, got %v", ErrShapeMismatch, t.Impl.Sizes)
	}
	if !train || p == 0 {
		return t, nil
	}
	ap, scale, shift := alphaDropoutTransform(p)
	plane := product(t.Impl.Sizes[2:])
	nPlanes := t.Impl.Numel / plane
	drops := make([]bool, nPlanes)
	for pi := range drops {
		drops[pi] = rootRand.Float64() < p
	}
	for i := range t.Impl.Numel {
		if drops[i/plane] {
			t.WriteFlat(i, fromFloat64[T](scale*ap+shift))
		} else {
			t.WriteFlat(i, fromFloat64[T](scale*asFloat64(flatValue(t, i))+shift))
		}
	}
	return t, nil
}

// FeatureAlphaDropoutInplace is the method form of FeatureAlphaDropoutInplace.
func (t *Tensor[T]) FeatureAlphaDropoutInplace(p float64, train bool) (*Tensor[T], error) {
	return FeatureAlphaDropoutInplace(t, p, train)
}

// ExponentialInplace draws Exp(λ) per element in place (aten::exponential_):
// 逆变换 −ln(u)/λ（u∈(0,1]），均值 1/λ、标准差 1/λ。torch 用 rejection 采样，
// 数值上分布一致（文档化 divergence：底层算法不同，统计性质相同）。λ 必须
// > 0（torch 文案钉），float dtypes only。
func ExponentialInplace[T DType](t *Tensor[T], lam float64) (*Tensor[T], error) {
	if err := inplaceGuard("exponential_", t); err != nil {
		return nil, err
	}
	if err := checkFloatT[T]("exponential_"); err != nil {
		return nil, err
	}
	if lam <= 0 {
		return nil, fmt.Errorf("%w: exponential_ expects lambda > 0.0, but found lambda=%v", ErrShapeMismatch, lam)
	}
	for i := range t.Impl.Numel {
		// u=0 概率为零但防御一下（math.Log(0) = −Inf）。
		u := rootRand.Float64()
		for u == 0 {
			u = rootRand.Float64()
		}
		t.WriteFlat(i, fromFloat64[T](-math.Log(u)/lam))
	}
	return t, nil
}

// ExponentialInplace is the method form of ExponentialInplace.
func (t *Tensor[T]) ExponentialInplace(lam float64) (*Tensor[T], error) {
	return ExponentialInplace(t, lam)
}

// 一元 in-place 尾巴（内核均在 unary_math.go /
// special.go / ops.go，经 inplaceUnary 包装，grad guard 与 shape 校验同族） ---

// CosInplace applies cos in place (aten::cos_); kernel Cos (unary_math.go).
func CosInplace[T DType](t *Tensor[T]) (*Tensor[T], error) {
	return inplaceUnary("cos_", t, t.Cos)
}

// CosInplace is the method form of CosInplace.
func (t *Tensor[T]) CosInplace() (*Tensor[T], error) { return CosInplace(t) }

// CoshInplace applies cosh in place (aten::cosh_); kernel Cosh (unary_math.go).
func CoshInplace[T DType](t *Tensor[T]) (*Tensor[T], error) {
	return inplaceUnary("cosh_", t, t.Cosh)
}

// CoshInplace is the method form of CoshInplace.
func (t *Tensor[T]) CoshInplace() (*Tensor[T], error) { return CoshInplace(t) }

// DigammaInplace applies digamma in place (aten::digamma_); kernel Digamma
// (special.go).
func DigammaInplace[T DType](t *Tensor[T]) (*Tensor[T], error) {
	return inplaceUnary("digamma_", t, t.Digamma)
}

// DigammaInplace is the method form of DigammaInplace.
func (t *Tensor[T]) DigammaInplace() (*Tensor[T], error) { return DigammaInplace(t) }

// LgammaInplace applies lgamma in place (aten::lgamma_); kernel Lgamma
// (special.go).
func LgammaInplace[T DType](t *Tensor[T]) (*Tensor[T], error) {
	return inplaceUnary("lgamma_", t, t.Lgamma)
}

// LgammaInplace is the method form of LgammaInplace.
func (t *Tensor[T]) LgammaInplace() (*Tensor[T], error) { return LgammaInplace(t) }

// ErfinvInplace applies erf⁻¹ in place (aten::erfinv_); kernel Erfinv
// (special.go).
func ErfinvInplace[T DType](t *Tensor[T]) (*Tensor[T], error) {
	return inplaceUnary("erfinv_", t, t.Erfinv)
}

// ErfinvInplace is the method form of ErfinvInplace.
func (t *Tensor[T]) ErfinvInplace() (*Tensor[T], error) { return ErfinvInplace(t) }

// Exp2Inplace applies 2^t in place (aten::exp2_); kernel Exp2 (ops.go).
func Exp2Inplace[T DType](t *Tensor[T]) (*Tensor[T], error) {
	return inplaceUnary("exp2_", t, t.Exp2)
}

// Exp2Inplace is the method form of Exp2Inplace.
func (t *Tensor[T]) Exp2Inplace() (*Tensor[T], error) { return Exp2Inplace(t) }

// FloatPowerSInplace raises t to a scalar exponent in place with float_power
// semantics (aten::float_power_.Scalar)。torch 无 Tensor.float_power_ 绑定
// （探针 AttributeError，方法挂在 torch.Tensor 上：t.float_power_(e)）；
// torch 的 float_power 结果强制 f64（Float 输入报 "requires dtype Double"），
// 本仓库编译期定长 dtype，沿用 FloatPowerS 的写回 divergence（f32 截断 f64
// 结果）；内核复用 creation_more.go 的 FloatPowerS（含梯度）。
func FloatPowerSInplace[T DType](t *Tensor[T], exponent float64) (*Tensor[T], error) {
	return inplaceWrite("float_power_", t, func() (*Tensor[T], error) { return FloatPowerS(t, exponent) })
}

// FloatPowerSInplace is the method form of FloatPowerSInplace.
func (t *Tensor[T]) FloatPowerSInplace(exponent float64) (*Tensor[T], error) {
	return FloatPowerSInplace(t, exponent)
}

// --- cum_ ---

// CumSumInplace computes the inclusive cumulative sum along dim in place
// (aten::cumsum_)；内核复用 reduce.go 的 CumSum（含梯度路径，写回前报错）。
func CumSumInplace[T DType](t *Tensor[T], dim int) (*Tensor[T], error) {
	return inplaceWrite("cumsum_", t, func() (*Tensor[T], error) { return t.CumSum(dim) })
}

// CumSumInplace is the method form of CumSumInplace.
func (t *Tensor[T]) CumSumInplace(dim int) (*Tensor[T], error) { return CumSumInplace(t, dim) }

// CumProdInplace computes the inclusive cumulative product along dim in
// place (aten::cumprod_)；内核复用 reduce_more.go 的 CumProd。
func CumProdInplace[T DType](t *Tensor[T], dim int) (*Tensor[T], error) {
	return inplaceWrite("cumprod_", t, func() (*Tensor[T], error) { return t.CumProd(dim) })
}

// CumProdInplace is the method form of CumProdInplace.
func (t *Tensor[T]) CumProdInplace(dim int) (*Tensor[T], error) { return CumProdInplace(t, dim) }

// --- lerp 变体 ---

// LerpS returns start + weight*(end-start) with a scalar weight
// (aten::lerp.Scalar). Backward: dstart = g*(1−w), dend = g·w（标量 weight
// 不产生梯度，与 torch 一致）。语义探针钉：torch.lerp([0,10],[1,20],0.25) =
// [0.25,12.5]。
func LerpS[T DType](start *Tensor[T], end *Tensor[T], weight T) (*Tensor[T], error) {
	return Lerp(start, end, scalarTensor(weight))
}

// LerpS is the method form of LerpS.
func (start *Tensor[T]) LerpS(end *Tensor[T], weight T) (*Tensor[T], error) {
	return LerpS(start, end, weight)
}

// LerpSInplace lerps toward end with a scalar weight in place
// (aten::lerp_.Scalar)；内核复用 LerpS（广播 shape 保形校验在 inplaceWrite）。
func LerpSInplace[T DType](start *Tensor[T], end *Tensor[T], weight T) (*Tensor[T], error) {
	return inplaceWrite("lerp_", start, func() (*Tensor[T], error) { return LerpS(start, end, weight) })
}

// LerpSInplace is the method form of LerpSInplace.
func (start *Tensor[T]) LerpSInplace(end *Tensor[T], weight T) (*Tensor[T], error) {
	return LerpSInplace(start, end, weight)
}

// LerpInplace lerps toward end with a tensor weight in place
// (aten::lerp_.Tensor)；torch 无 Tensor.lerp_ 绑定，钉值经 torch.lerp_。
func LerpInplace[T DType](start, end, weight *Tensor[T]) (*Tensor[T], error) {
	return inplaceWrite("lerp_", start, func() (*Tensor[T], error) { return Lerp(start, end, weight) })
}

// LerpInplace is the method form of LerpInplace.
func (start *Tensor[T]) LerpInplace(end, weight *Tensor[T]) (*Tensor[T], error) {
	return LerpInplace(start, end, weight)
}

// --- in-place 薄壳族（base 已有，inplaceWrite 写回 self）---

// ThresholdInplace replaces t with threshold(t) in place (aten::threshold_;
// 探针 [-2,0.5,3] th=-0.5 val=-1 → [-1,0.5,3]、int [-2,5] th=0 val=-1 →
// [-1,5]).
func ThresholdInplace[T DType](t *Tensor[T], threshold, value T) (*Tensor[T], error) {
	return inplaceWrite("threshold_", t, func() (*Tensor[T], error) { return t.Threshold(threshold, value) })
}

// ThresholdInplace is the method form of ThresholdInplace.
func (t *Tensor[T]) ThresholdInplace(threshold, value T) (*Tensor[T], error) {
	return ThresholdInplace(t, threshold, value)
}

// MishInplace replaces t with mish(t) in place (aten::mish_; 探针
// [-1,0,1] → [-0.30340146137410895, 0, 0.8650983882673103]).
func MishInplace[T DType](t *Tensor[T]) (*Tensor[T], error) {
	return inplaceWrite("mish_", t, func() (*Tensor[T], error) { return t.Mish() })
}

// MishInplace is the method form of MishInplace.
func (t *Tensor[T]) MishInplace() (*Tensor[T], error) { return MishInplace(t) }

// RenormInplace rescales sub-tensors along dim to maxnorm in place
// (aten::renorm_; base Renorm 既有并已 FD).
func RenormInplace[T DType](t *Tensor[T], p float64, dim int, maxnorm float64) (*Tensor[T], error) {
	return inplaceWrite("renorm_", t, func() (*Tensor[T], error) { return t.Renorm(p, dim, maxnorm) })
}

// RenormInplace is the method form of RenormInplace.
func (t *Tensor[T]) RenormInplace(p float64, dim int, maxnorm float64) (*Tensor[T], error) {
	return RenormInplace(t, p, dim, maxnorm)
}

// Rad2DegInplace converts radians to degrees in place (aten::rad2deg_;
// 探针 [0.5,1] → [28.64788975654116, 57.29577951308232]).
func Rad2DegInplace[T DType](t *Tensor[T]) (*Tensor[T], error) {
	return inplaceWrite("rad2deg_", t, func() (*Tensor[T], error) { return t.Rad2Deg() })
}

// Rad2DegInplace is the method form of Rad2DegInplace.
func (t *Tensor[T]) Rad2DegInplace() (*Tensor[T], error) { return Rad2DegInplace(t) }

// NextAfterInplace writes nextafter(t, b) into t in place (aten::
// nextafter_; 探针 f32 1→2 = 1.0000001192092896，f64 = 1+2⁻⁵²).
func NextAfterInplace[T DType](t, b *Tensor[T]) (*Tensor[T], error) {
	return inplaceWrite("nextafter_", t, func() (*Tensor[T], error) { return t.NextAfter(b) })
}

// NextAfterInplace is the method form of NextAfterInplace.
func (t *Tensor[T]) NextAfterInplace(b *Tensor[T]) (*Tensor[T], error) {
	return NextAfterInplace(t, b)
}
