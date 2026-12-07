package gotorch

import "math"

// asFloat64 decodes a numeric value to float64.
func asFloat64[T DType](v T) float64 {
	switch x := any(v).(type) {
	case float32:
		return float64(x)
	case float64:
		return x
	case int64:
		return float64(x)
	default:
		return 0
	}
}

// fromFloat64 encodes a float64 back into T.
func fromFloat64[T DType](f float64) T {
	switch any(zeroTyped[T]()).(type) {
	case float32:
		return any(float32(f)).(T)
	case float64:
		return any(f).(T)
	case int64:
		return any(int64(f)).(T)
	default:
		return zeroTyped[T]()
	}
}

// scaleFloat multiplies a numeric value by a float64 factor.
func scaleFloat[T DType](v T, s float64) T {
	switch x := any(v).(type) {
	case float32:
		return any(float32(float64(x) * s)).(T)
	case float64:
		return any(x * s).(T)
	case int64:
		return any(int64(float64(x) * s)).(T)
	default:
		return v
	}
}

// subOne returns v-1 for numeric types (pow's b-1 exponent).
func subOne[T DType](v T) T {
	switch x := any(v).(type) {
	case float32:
		return any(x - 1).(T)
	case float64:
		return any(x - 1).(T)
	case int64:
		return any(x - 1).(T)
	default:
		return v
	}
}

// fnPow returns a^b; float uses math.Pow, int64 integer exponentiation
// (negative exponents yield 0, where PyTorch would raise).
func fnPow[T DType](a, b T) T {
	switch x := any(a).(type) {
	case float32:
		return any(float32(math.Pow(float64(x), float64(any(b).(float32))))).(T)
	case float64:
		return any(math.Pow(x, any(b).(float64))).(T)
	case int64:
		return any(ipow(x, any(b).(int64))).(T)
	default:
		return zeroTyped[T]()
	}
}

// ipow is integer exponentiation by squaring.
func ipow(base, exp int64) int64 {
	if exp < 0 {
		return 0
	}
	r := int64(1)
	for exp > 0 {
		if exp&1 == 1 {
			r *= base
		}
		base *= base
		exp >>= 1
	}
	return r
}

// Pow returns a^b elementwise with broadcasting (aten::pow.Tensor_Tensor).
// derivatives.yaml pow.Tensor_Tensor: self: grad*other*self^(other-1);
// other: grad*result*ln(self).
func (t *Tensor[T]) Pow(b *Tensor[T]) (*Tensor[T], error) {
	as, bs := t.impl.sizes, b.impl.sizes
	return record("Pow", []*Tensor[T]{t, b},
		func() (*Tensor[T], error) { return binaryOp(nil, t, b, fnPow[T]) },
		func(g, out *Tensor[T]) ([]*Tensor[T], error) {
			p, err := binaryOp(nil, t, b, func(a, e T) T { return fnPow(a, subOne(e)) })
			if err != nil {
				return nil, err
			}
			ga, err := binaryOp(nil, g, b, arith[T]().mul)
			if err != nil {
				return nil, err
			}
			ga, err = binaryOp(nil, ga, p, arith[T]().mul)
			if err != nil {
				return nil, err
			}
			ga, err = sumToShape(ga, as)
			if err != nil {
				return nil, err
			}
			la, err := unary(t, func(v T) T { return floatKernel(v, math.Log) })
			if err != nil {
				return nil, err
			}
			gb, err := binaryOp(nil, g, out, arith[T]().mul)
			if err != nil {
				return nil, err
			}
			gb, err = binaryOp(nil, gb, la, arith[T]().mul)
			if err != nil {
				return nil, err
			}
			gb, err = sumToShape(gb, bs)
			return []*Tensor[T]{ga, gb}, err
		})
}

// Reciprocal returns 1/t elementwise (aten::reciprocal).
// derivatives.yaml reciprocal: self: -grad/(self*self) = -grad*out².
func (t *Tensor[T]) Reciprocal() (*Tensor[T], error) {
	return record("Reciprocal", []*Tensor[T]{t},
		func() (*Tensor[T], error) {
			return unary(t, func(v T) T { return floatKernel(v, func(f float64) float64 { return 1 / f }) })
		},
		func(g, out *Tensor[T]) ([]*Tensor[T], error) {
			ga, err := binaryOp(nil, g, out, arith[T]().mul)
			if err != nil {
				return nil, err
			}
			ga, err = binaryOp(nil, ga, out, arith[T]().mul)
			if err != nil {
				return nil, err
			}
			ga, err = unary(ga, fnNeg[T])
			return []*Tensor[T]{ga}, err
		})
}

// Clamp clamps elements to [min, max] (aten::clamp, scalar bounds).
// Backward passes grad where min <= x <= max and zero outside.
func (t *Tensor[T]) Clamp(min, max T) (*Tensor[T], error) {
	return record("Clamp", []*Tensor[T]{t},
		func() (*Tensor[T], error) {
			return unary(t, func(v T) T {
				switch {
				case gtAny(any(min), any(v)):
					return min
				case gtAny(any(v), any(max)):
					return max
				default:
					return v
				}
			})
		},
		func(g, _ *Tensor[T]) ([]*Tensor[T], error) {
			ga, err := binaryOp(nil, g, t, func(a, x T) T {
				if !gtAny(any(min), any(x)) && !gtAny(any(x), any(max)) {
					return a
				}
				return zeroTyped[T]()
			})
			return []*Tensor[T]{ga}, err
		})
}

// Sign returns -1, 0 or 1 elementwise (aten::sign). Backward is zero.
func (t *Tensor[T]) Sign() (*Tensor[T], error) {
	return record("Sign", []*Tensor[T]{t},
		func() (*Tensor[T], error) { return unary(t, signVal[T]) },
		func(g, _ *Tensor[T]) ([]*Tensor[T], error) {
			zero, err := Zeros[T](g.impl.sizes...)
			return []*Tensor[T]{zero}, err
		})
}

// signVal returns -1/0/1 for numeric v.
func signVal[T DType](v T) T {
	var zero T
	switch {
	case gtAny(any(v), any(zero)):
		return oneTyped[T]()
	case gtAny(any(zero), any(v)):
		return fnNeg(oneTyped[T]())
	default:
		return zero
	}
}

// Floor returns floor(t) elementwise (aten::floor). Backward is zero.
func (t *Tensor[T]) Floor() (*Tensor[T], error) {
	return record("Floor", []*Tensor[T]{t},
		func() (*Tensor[T], error) { return unary(t, func(v T) T { return intSafe(v, math.Floor) }) },
		zeroGradOf[T])
}

// Ceil returns ceil(t) elementwise (aten::ceil). Backward is zero.
func (t *Tensor[T]) Ceil() (*Tensor[T], error) {
	return record("Ceil", []*Tensor[T]{t},
		func() (*Tensor[T], error) { return unary(t, func(v T) T { return intSafe(v, math.Ceil) }) },
		zeroGradOf[T])
}

// Round returns the nearest integer, halves to even, like torch.round
// (aten::round). Backward is zero.
func (t *Tensor[T]) Round() (*Tensor[T], error) {
	return record("Round", []*Tensor[T]{t},
		func() (*Tensor[T], error) { return unary(t, func(v T) T { return intSafe(v, math.RoundToEven) }) },
		zeroGradOf[T])
}

// intSafe applies a float rounding kernel but leaves int64 unchanged.
func intSafe[T DType](v T, f func(float64) float64) T {
	switch x := any(v).(type) {
	case float32:
		return any(float32(f(float64(x)))).(T)
	case float64:
		return any(f(x)).(T)
	default:
		return v
	}
}

// zeroGradOf is the shared backward for rounding ops: all-zero gradient.
func zeroGradOf[T DType](g, _ *Tensor[T]) ([]*Tensor[T], error) {
	zero, err := Zeros[T](g.impl.sizes...)
	return []*Tensor[T]{zero}, err
}

// Log2 returns log base 2 (aten::log2). derivatives: self: grad/(self*ln2).
func (t *Tensor[T]) Log2() (*Tensor[T], error) {
	return record("Log2", []*Tensor[T]{t},
		func() (*Tensor[T], error) { return unary(t, func(v T) T { return floatKernel(v, math.Log2) }) },
		func(g, _ *Tensor[T]) ([]*Tensor[T], error) { return logBaseGrad(g, t, math.Ln2) })
}

// Log10 returns log base 10 (aten::log10). derivatives: self: grad/(self*ln10).
func (t *Tensor[T]) Log10() (*Tensor[T], error) {
	return record("Log10", []*Tensor[T]{t},
		func() (*Tensor[T], error) { return unary(t, func(v T) T { return floatKernel(v, math.Log10) }) },
		func(g, _ *Tensor[T]) ([]*Tensor[T], error) { return logBaseGrad(g, t, math.Ln10) })
}

// logBaseGrad computes grad/(x*lnBase).
func logBaseGrad[T DType](g, x *Tensor[T], lnBase float64) ([]*Tensor[T], error) {
	denom, err := unary(x, func(v T) T { return floatKernel(v, func(f float64) float64 { return f * lnBase }) })
	if err != nil {
		return nil, err
	}
	ga, err := binaryOp(nil, g, denom, arith[T]().div)
	return []*Tensor[T]{ga}, err
}
