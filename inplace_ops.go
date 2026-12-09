package gotorch

import (
	"errors"
	"fmt"
)

// 单张量 in-place 数学族（aten `_` 后缀变体）：add_/sub_/mul_/div_/pow_/fill_/
// zero_/copysign_/clamp_ 族/bitwise_ 族/bernoulli_/uniform_/normal_/random_/
// relu_/selu_/scatter_/index_add_。foreach.go 的 _foreach_* 列表族归 W49，本文件
// 只做单张量。命名 XxxInplace（Go 标识符不能以 `_` 结尾对齐 torch），方法+包级
// 双形态，全部返回 self 便于链式（torch 2.12.1 探针：所有 `_` 变体返回 self）。

// ErrInplaceGrad is returned when an in-place op targets a tensor referenced
// by the autograd graph. 图安全取舍（与 torch 的差异）：torch 对 requires_grad
// 的叶子报错、对图内非叶子张量用 version counter 允许（backward 端检测）；本仓库
// 无 version counter，保存张量会被原地写悄悄改坏，因此统一拒绝——叶子与非叶子
// 都报 ErrInplaceGrad（保守正确：宁可报错也不产出错误梯度）。
var ErrInplaceGrad = errors.New("gotorch: in-place on a grad-tracked tensor")

// inplaceGuard rejects tensors referenced by the graph (requiresGradOf is the
// torch criterion requires_grad = flag || grad_fn, autograd.go).
func inplaceGuard[T DType](name string, t *Tensor[T]) error {
	if requiresGradOf(t) {
		return fmt.Errorf("%w: %s: a leaf Variable that requires grad is being used in an in-place operation", ErrInplaceGrad, name)
	}
	return nil
}

// inplaceCopy writes out's logical elements into t in logical order
// (in-place write entry; writeFlat 复用 foreach.go 的私有实现，同包直接调用).
func inplaceCopy[T DType](t, out *Tensor[T]) {
	i := 0
	for v := range out.iterSeq() {
		t.writeFlat(i, v)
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
	if !shapeEq(out.impl.sizes, t.impl.sizes) {
		return nil, fmt.Errorf("%w: %s: output with shape %v doesn't match the broadcast shape %v", ErrShapeMismatch, name, t.impl.sizes, out.impl.sizes)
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
	for i := range t.impl.numel {
		t.writeFlat(i, v)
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
	for i := range t.impl.numel {
		t.writeFlat(i, zeroTyped[T]())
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
// (torch: uniform_/normal_ "not implemented for 'Long'").
func checkFloatT[T DType](name string) error {
	switch any(zeroTyped[T]()).(type) {
	case float32, float64:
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
	for i := range t.impl.numel {
		if rootRand.Float64() < f {
			t.writeFlat(i, oneTyped[T]())
		} else {
			t.writeFlat(i, zeroTyped[T]())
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
	for i := range t.impl.numel {
		t.writeFlat(i, fromFloat64[T](low+rootRand.Float64()*(high-low)))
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
	for i := range t.impl.numel {
		t.writeFlat(i, fromFloat64[T](mean+std*rootRand.NormFloat64()))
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
	for i := range t.impl.numel {
		v := low + rootRand.Int64N(high-low)
		var w T
		if _, isInt := any(w).(int64); isInt {
			w = any(v).(T)
		} else {
			w = fromFloat64[T](float64(v))
		}
		t.writeFlat(i, w)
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
	out := scatterInto(t.Clone(), d, indexInts(indT), src, len(t.impl.sizes), false)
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
	out := scatterInto(t.Clone(), d, indexInts(indT), source, len(t.impl.sizes), true)
	inplaceCopy(t, out)
	return t, nil
}

// IndexAddInplace is the method form of IndexAddInplace.
func (t *Tensor[T]) IndexAddInplace(dim int, indices *Tensor[int64], source *Tensor[T]) (*Tensor[T], error) {
	return IndexAddInplace(t, dim, indices, source)
}
