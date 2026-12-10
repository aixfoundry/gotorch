package gotorch

import (
	"fmt"
	"math"
)

// numOps is the numeric kernel set for float32/float64/int64. DType also
// admits bool; arithmetic on bool rejects at runtime via invalidType.
type numOps[T DType] struct {
	add, sub, mul, div func(T, T) T
}

// arith returns the arithmetic kernel for T; bool errors.
func arith[T DType]() numOps[T] {
	switch any([]T(nil)).(type) {
	case []float32:
		return wrapOps[T](binary(func(a, b float32) float32 { return a + b }),
			binary(func(a, b float32) float32 { return a - b }),
			binary(func(a, b float32) float32 { return a * b }),
			binary(func(a, b float32) float32 { return a / b }))
	case []float64:
		return wrapOps[T](binary(func(a, b float64) float64 { return a + b }),
			binary(func(a, b float64) float64 { return a - b }),
			binary(func(a, b float64) float64 { return a * b }),
			binary(func(a, b float64) float64 { return a / b }))
	case []int64:
		return wrapOps[T](binary(func(a, b int64) int64 { return a + b }),
			binary(func(a, b int64) int64 { return a - b }),
			binary(func(a, b int64) int64 { return a * b }),
			binary(func(a, b int64) int64 { return a / b }))
	case []complex128:
		return wrapOps[T, complex128](binary(func(a, b complex128) complex128 { return a + b }),
			binary(func(a, b complex128) complex128 { return a - b }),
			binary(func(a, b complex128) complex128 { return a * b }),
			binary(func(a, b complex128) complex128 { return a / b }))
	case []complex64:
		return wrapOps[T, complex64](binary(func(a, b complex64) complex64 { return a + b }),
			binary(func(a, b complex64) complex64 { return a - b }),
			binary(func(a, b complex64) complex64 { return a * b }),
			binary(func(a, b complex64) complex64 { return a / b }))
	default:

		panic(fmt.Errorf("%w: arithmetic on bool", ErrShapeMismatch))
	}
}

// wrapOps upcasts concrete kernels into the generic struct.
func wrapOps[T DType, F float32 | float64 | int64 | complex64 | complex128](add, sub, mul, div func(F, F) F) numOps[T] {
	return numOps[T]{
		add: func(a, b T) T { return any(add(any(a).(F), any(b).(F))).(T) },
		sub: func(a, b T) T { return any(sub(any(a).(F), any(b).(F))).(T) },
		mul: func(a, b T) T { return any(mul(any(a).(F), any(b).(F))).(T) },
		div: func(a, b T) T { return any(div(any(a).(F), any(b).(F))).(T) },
	}
}

// binary adapts a concrete op to the generic signature.
func binary[F float32 | float64 | int64 | complex64 | complex128](f func(F, F) F) func(F, F) F {
	return f
}

// divScalar returns a closure dividing each input by den (numeric T).
func divScalar[T DType](den int) func(T) T {
	switch any([]T(nil)).(type) {
	case []float32:
		d := float32(den)
		return func(v T) T { return any(float32(any(v).(float32)) / d).(T) }
	case []float64:
		d := float64(den)
		return func(v T) T { return any(any(v).(float64) / d).(T) }
	case []int64:
		d := int64(den)
		return func(v T) T { return any(any(v).(int64) / d).(T) }
	default:
		return func(T) T { return zeroTyped[T]() }
	}
}

// zeroTyped returns the zero value of T.
func zeroTyped[T DType]() T { var zero T; return zero }

// gtAny compares two boxed numerics.
func gtAny(a, b any) bool {
	switch x := a.(type) {
	case float32:
		return x > b.(float32)
	case float64:
		return x > b.(float64)
	case int64:
		return x > b.(int64)
	default:
		return false
	}
}

// fnExp returns exp for numeric T.
func fnExp[T DType](v T) T { return floatKernel(v, math.Exp) }

// fnLog returns ln for numeric T.
func fnLog[T DType](v T) T { return floatKernel(v, math.Log) }

// fnSqrt returns sqrt for numeric T.
func fnSqrt[T DType](v T) T { return floatKernel(v, math.Sqrt) }

// floatKernel applies a float64 kernel to one numeric value.
func floatKernel[T DType](v T, f func(float64) float64) T {
	switch x := any(v).(type) {
	case float32:
		return any(float32(f(float64(x)))).(T)
	case float64:
		return any(f(x)).(T)
	default:
		var zero T
		return zero
	}
}

// fnAbs returns |v|.
func fnAbs[T DType](v T) T {
	switch x := any(v).(type) {
	case float32:
		return any(absF(float64(x), func(y float64) float32 { return float32(y) })).(T)
	case float64:
		return any(math.Abs(x)).(T)
	case int64:
		if x < 0 {
			return any(-x).(T)
		}
		return any(x).(T)
	default:
		var zero T
		return zero
	}
}

// fnNeg returns -v.
func fnNeg[T DType](v T) T {
	switch x := any(v).(type) {
	case float32:
		return any(-x).(T)
	case float64:
		return any(-x).(T)
	case int64:
		return any(-x).(T)
	default:
		var zero T
		return zero
	}
}

// fnRelu returns max(v,0).
func fnRelu[T DType](v T) T {
	switch x := any(v).(type) {
	case float32:
		return any(max(x, 0)).(T)
	case float64:
		return any(max(x, 0)).(T)
	case int64:
		return any(max(x, 0)).(T)
	default:
		var zero T
		return zero
	}
}

// absF is a small helper avoiding importing math for one call.
func absF(v float64, conv func(float64) float32) float32 {
	return conv(math.Abs(v))
}

// FloatPowerS raises t to a scalar exponent with torch's float_power f64
// promotion (aten::float_power.Scalar: the result dtype is always float64,
// int inputs included). This repo's DType is compile-time fixed, so the f64
// kernel runs in float64 and writes back into T — a documented divergence:
// float32 T rounds torch's f64 result to f32; int64 T truncates fractional
// results on write-back (torch would keep 4^0.5=2 as f64 2.0; here int64 2).
// Differentiable in t (d/dt = e·t^(e-1), Pow.Scalar's rule) via Custom.
func FloatPowerS[T DType](t *Tensor[T], exponent float64) (*Tensor[T], error) {
	return record("FloatPowerS", []*Tensor[T]{t},
		func() (*Tensor[T], error) {
			data := make([]T, t.impl.numel)
			i := 0
			for v := range t.iterSeq() {
				data[i] = fromFloat64[T](math.Pow(asFloat64(v), exponent))
				i++
			}
			return contigLike(t, data), nil
		},
		func(g, out *Tensor[T]) ([]*Tensor[T], error) {
			ga := make([]T, t.impl.numel)
			i := 0
			for v := range t.iterSeq() {
				// d/dt t^e = e * t^(e-1) = e * out / t (t≠0)
				tf := asFloat64(v)
				var d float64
				if tf != 0 {
					d = exponent * asFloat64(out.impl.data[i]) / tf
				} else if exponent == 1 {
					d = 1
				}
				ga[i] = fromFloat64[T](asFloat64(g.impl.data[g.impl.offset+i]) * d)
				i++
			}
			return []*Tensor[T]{contigLike(t, ga)}, nil
		})
}

// FloatPowerS is the method form of FloatPowerS.
func (t *Tensor[T]) FloatPowerS(exponent float64) (*Tensor[T], error) {
	return FloatPowerS(t, exponent)
}

// FloatPower raises t to e elementwise with broadcasting and float_power
// semantics (aten::float_power.Tensor_Tensor). Same promotion note as
// FloatPowerS: torch returns f64; here the f64 kernel (math.Pow, not the
// int64 integer ipow Pow uses) writes back into T. Differentiable with the
// Pow.Tensor_Tensor rules: dt = g·e·t^(e-1), de = g·out·ln(t).
func FloatPower[T DType](t, e *Tensor[T]) (*Tensor[T], error) {
	return record("FloatPower", []*Tensor[T]{t, e},
		func() (*Tensor[T], error) {
			shape, err := broadcastShapes(t.impl.sizes, e.impl.sizes)
			if err != nil {
				return nil, fmt.Errorf("float_power: %w", err)
			}
			it := broadcastImpls(shape, t)
			ie := broadcastImpls(shape, e)
			data := make([]T, product(shape))
			for i := range data {
				data[i] = fromFloat64[T](math.Pow(
					asFloat64(it.data[broadcastIndex(it, shape, i)]),
					asFloat64(ie.data[broadcastIndex(ie, shape, i)])))
			}
			res := &Tensor[T]{impl: &tensorImpl[T]{data: data}}
			if err := res.impl.setSizesAndStrides(shape, nil); err != nil {
				return nil, err
			}
			return res, nil
		},
		func(g, out *Tensor[T]) ([]*Tensor[T], error) {
			shape, _ := broadcastShapes(t.impl.sizes, e.impl.sizes)
			gt := make([]T, t.impl.numel)
			ge := make([]T, e.impl.numel)
			it := broadcastImpls(shape, t)
			ie := broadcastImpls(shape, e)
			for i := range product(shape) {
				f := broadcastIndex(it, shape, i)
				fi := broadcastIndex(ie, shape, i)
				gOf := asFloat64(g.impl.data[g.impl.offset+i])
				tf := asFloat64(it.data[f])
				ef := asFloat64(ie.data[fi])
				// sum-to-shape: accumulate by flat position of each input.
				gt[f%len(gt)] = fromFloat64[T](asFloat64(gt[f%len(gt)]) + gOf*ef*math.Pow(tf, ef-1))
				ge[fi%len(ge)] = fromFloat64[T](asFloat64(ge[fi%len(ge)]) + gOf*asFloat64(out.impl.data[out.impl.offset+i])*math.Log(tf))
			}
			return []*Tensor[T]{contigLike(t, gt), contigLike(e, ge)}, nil
		})
}

// FloatPower is the method form of FloatPower.
func (t *Tensor[T]) FloatPower(e *Tensor[T]) (*Tensor[T], error) { return FloatPower(t, e) }

// FloatPowerTS raises a scalar base to each element of e with float_power
// semantics (aten::float_power.Scalar, s^e). torch 提升到 f64——本仓库 DType
// 编译期定长，f64 内核写回 T（与 FloatPowerS 同一已记录 divergence）。可微性
// 挂在 e（d/de = g·s^e·ln s），标量底数为常数——复用 FloatPower 的 Tensor
// 节点即可：把 s 包成 0-dim 张量走 FloatPower（对 s 侧求 0 梯度并丢弃）。
func FloatPowerTS[T DType](e *Tensor[T], s float64) (*Tensor[T], error) {
	return FloatPower(scalarTensor(fromFloat64[T](s)), e)
}

// FloatPowerTS is the method form of FloatPowerTS (exponent receiver).
func (e *Tensor[T]) FloatPowerTS(s float64) (*Tensor[T], error) { return FloatPowerTS(e, s) }

// FloatPowerTInplace raises t to e elementwise in place
// (aten::float_power_.Tensor). torch 拒绝非 f64 self（`the base given to
// float_power_ has dtype Float but the operation's result requires dtype
// Double`——2.12.1 探针钉）；本仓库 DType 定长，沿用 FloatPowerSInplace 的
// 写回 divergence：任意 T 均以 f64 内核算完写回，f32 截断、int64 截断。
func FloatPowerTInplace[T DType](t, e *Tensor[T]) (*Tensor[T], error) {
	return inplaceWrite("float_power_", t, func() (*Tensor[T], error) { return FloatPower(t, e) })
}

// FloatPowerTInplace is the method form of FloatPowerTInplace.
func (t *Tensor[T]) FloatPowerTInplace(e *Tensor[T]) (*Tensor[T], error) {
	return FloatPowerTInplace(t, e)
}

// RemainderS returns the elementwise floor remainder against a scalar
// (aten::remainder.Scalar) by broadcasting it as a 0-dim tensor through
// Remainder 的完整 backward（da=g、db=-g·floor(a/b)，标量侧梯度入图后被
// 丢弃——logic_scalar.go 的 *.Scalar 家族语义）.
func RemainderS[T DType](t *Tensor[T], s T) (*Tensor[T], error) {
	return t.Remainder(scalarTensor(s))
}

// RemainderS is the method form of RemainderS.
func (t *Tensor[T]) RemainderS(s T) (*Tensor[T], error) { return t.Remainder(scalarTensor(s)) }

// FmodS returns the elementwise truncated remainder against a scalar
// (aten::fmod.Scalar)；backward 与 Fmod 一致（仅被除数取 g）.
func FmodS[T DType](t *Tensor[T], s T) (*Tensor[T], error) {
	return t.Fmod(scalarTensor(s))
}

// FmodS is the method form of FmodS.
func (t *Tensor[T]) FmodS(s T) (*Tensor[T], error) { return t.Fmod(scalarTensor(s)) }
