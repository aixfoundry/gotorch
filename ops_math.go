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
