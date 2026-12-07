package gotorch

import "math"

// floatKernel2 applies a float64 two-arg kernel to numeric values (int64
// yields zero, like floatKernel).
func floatKernel2[T DType](a, b T, f func(float64, float64) float64) T {
	switch x := any(a).(type) {
	case float32:
		return any(float32(f(float64(x), float64(any(b).(float32))))).(T)
	case float64:
		return any(f(x, any(b).(float64))).(T)
	default:
		var zero T
		return zero
	}
}

// maskedGrad2 keeps g where keep(a, b) holds over the broadcast shape of
// (a, b); used by Maximum/Minimum whose backward is a comparison mask.
func maskedGrad2[T DType](g, a, b *Tensor[T], keep func(any, any) bool) *Tensor[T] {
	shape := g.impl.sizes
	ia := broadcastImpls(shape, a)
	ib := broadcastImpls(shape, b)
	ig := broadcastImpls(shape, g)
	data := make([]T, product(shape))
	for i := range data {
		if keep(any(ia.data[broadcastIndex(ia, shape, i)]), any(ib.data[broadcastIndex(ib, shape, i)])) {
			data[i] = ig.data[broadcastIndex(ig, shape, i)]
		}
	}
	out := &Tensor[T]{impl: &tensorImpl[T]{data: data}}
	_ = out.impl.setSizesAndStrides(shape, nil)
	return out
}

// Maximum returns the elementwise maximum of t and b with broadcasting
// (aten::maximum). Backward sends the gradient to a where a > b, to b where
// b > a, and on ties to BOTH inputs in full (PyTorch maximum semantics:
// grad == (self == result) resp. (other == result)).
func (t *Tensor[T]) Maximum(b *Tensor[T]) (*Tensor[T], error) {
	as, bs := t.impl.sizes, b.impl.sizes
	return record("Maximum", []*Tensor[T]{t, b},
		func() (*Tensor[T], error) {
			return binaryOp(nil, t, b, func(x, y T) T { return maxRed(x, y) })
		},
		func(g, _ *Tensor[T]) ([]*Tensor[T], error) {
			ga, err := sumToShape(maskedGrad2(g, t, b, geAny), as)
			if err != nil {
				return nil, err
			}
			gb, err := sumToShape(maskedGrad2(g, t, b, leAny), bs)
			return []*Tensor[T]{ga, gb}, err
		})
}

// Minimum returns the elementwise minimum of t and b with broadcasting
// (aten::minimum). Ties give both inputs the full gradient, like Maximum.
func (t *Tensor[T]) Minimum(b *Tensor[T]) (*Tensor[T], error) {
	as, bs := t.impl.sizes, b.impl.sizes
	return record("Minimum", []*Tensor[T]{t, b},
		func() (*Tensor[T], error) {
			return binaryOp(nil, t, b, func(x, y T) T { return minRed(x, y) })
		},
		func(g, _ *Tensor[T]) ([]*Tensor[T], error) {
			ga, err := sumToShape(maskedGrad2(g, t, b, leAny), as)
			if err != nil {
				return nil, err
			}
			gb, err := sumToShape(maskedGrad2(g, t, b, geAny), bs)
			return []*Tensor[T]{ga, gb}, err
		})
}

// Atan2 returns atan2(a, b) elementwise with broadcasting (aten::atan2).
// Backward: da = g*b/(a²+b²), db = -g*a/(a²+b²).
func Atan2[T DType](a, b *Tensor[T]) (*Tensor[T], error) {
	as, bs := a.impl.sizes, b.impl.sizes
	return record("Atan2", []*Tensor[T]{a, b},
		func() (*Tensor[T], error) {
			return binaryOp(nil, a, b, func(x, y T) T { return floatKernel2(x, y, math.Atan2) })
		},
		func(g, _ *Tensor[T]) ([]*Tensor[T], error) {
			den, err := atan2Denom(a, b)
			if err != nil {
				return nil, err
			}
			ga, err := binaryOp(nil, g, b, arith[T]().mul)
			if err != nil {
				return nil, err
			}
			ga, err = binaryOp(nil, ga, den, arith[T]().div)
			if err != nil {
				return nil, err
			}
			ga, err = sumToShape(ga, as)
			if err != nil {
				return nil, err
			}
			gb, err := binaryOp(nil, g, a, arith[T]().mul)
			if err != nil {
				return nil, err
			}
			gb, err = binaryOp(nil, gb, den, arith[T]().div)
			if err != nil {
				return nil, err
			}
			gb, err = unary(gb, fnNeg[T])
			if err != nil {
				return nil, err
			}
			gb, err = sumToShape(gb, bs)
			return []*Tensor[T]{ga, gb}, err
		})
}

// atan2Denom returns a²+b² over the broadcast shape.
func atan2Denom[T DType](a, b *Tensor[T]) (*Tensor[T], error) {
	a2, err := binaryOp(nil, a, a, arith[T]().mul)
	if err != nil {
		return nil, err
	}
	b2, err := binaryOp(nil, b, b, arith[T]().mul)
	if err != nil {
		return nil, err
	}
	return binaryOp(nil, a2, b2, arith[T]().add)
}

// Lerp returns start + weight*(end-start) with three-way broadcasting
// (aten::lerp.Tensor). Backward: dstart = g*(1-w), dend = g*w,
// dweight = g*(end-start), each summed back to its input shape.
func Lerp[T DType](start, end, weight *Tensor[T]) (*Tensor[T], error) {
	ss, es, ws := start.impl.sizes, end.impl.sizes, weight.impl.sizes
	return record("Lerp", []*Tensor[T]{start, end, weight},
		func() (*Tensor[T], error) {
			diff, err := binaryOp(nil, end, start, arith[T]().sub)
			if err != nil {
				return nil, err
			}
			prod, err := binaryOp(nil, weight, diff, arith[T]().mul)
			if err != nil {
				return nil, err
			}
			return binaryOp(nil, start, prod, arith[T]().add)
		},
		func(g, _ *Tensor[T]) ([]*Tensor[T], error) {
			diff, err := binaryOp(nil, end, start, arith[T]().sub)
			if err != nil {
				return nil, err
			}
			omw, err := unary(weight, func(v T) T { return fromFloat64[T](1 - asFloat64(v)) })
			if err != nil {
				return nil, err
			}
			gs, err := binaryOp(nil, g, omw, arith[T]().mul)
			if err != nil {
				return nil, err
			}
			ge, err := binaryOp(nil, g, weight, arith[T]().mul)
			if err != nil {
				return nil, err
			}
			gw, err := binaryOp(nil, g, diff, arith[T]().mul)
			if err != nil {
				return nil, err
			}
			if gs, err = sumToShape(gs, ss); err != nil {
				return nil, err
			}
			if ge, err = sumToShape(ge, es); err != nil {
				return nil, err
			}
			if gw, err = sumToShape(gw, ws); err != nil {
				return nil, err
			}
			return []*Tensor[T]{gs, ge, gw}, nil
		})
}

// scaleByValue multiplies every element by scalar v.
func scaleByValue[T DType](x *Tensor[T], v T) (*Tensor[T], error) {
	return unary(x, func(e T) T { return scaleFloat(e, asFloat64(v)) })
}

// AddCMul returns input + value*t1*t2 with broadcasting
// (aten::addcmul). Backward: dinput = g, dt1 = g*value*t2,
// dt2 = g*value*t1.
func AddCMul[T DType](input, t1, t2 *Tensor[T], value T) (*Tensor[T], error) {
	is, as, bs := input.impl.sizes, t1.impl.sizes, t2.impl.sizes
	return record("AddCMul", []*Tensor[T]{input, t1, t2},
		func() (*Tensor[T], error) {
			p, err := binaryOp(nil, t1, t2, arith[T]().mul)
			if err != nil {
				return nil, err
			}
			p, err = scaleByValue(p, value)
			if err != nil {
				return nil, err
			}
			return binaryOp(nil, input, p, arith[T]().add)
		},
		func(g, _ *Tensor[T]) ([]*Tensor[T], error) {
			gv, err := scaleByValue(g, value)
			if err != nil {
				return nil, err
			}
			gi, err := sumToShape(g, is)
			if err != nil {
				return nil, err
			}
			ga, err := binaryOp(nil, gv, t2, arith[T]().mul)
			if err != nil {
				return nil, err
			}
			if ga, err = sumToShape(ga, as); err != nil {
				return nil, err
			}
			gb, err := binaryOp(nil, gv, t1, arith[T]().mul)
			if err != nil {
				return nil, err
			}
			if gb, err = sumToShape(gb, bs); err != nil {
				return nil, err
			}
			return []*Tensor[T]{gi, ga, gb}, nil
		})
}

// AddCDiv returns input + value*t1/t2 with broadcasting (aten::addcdiv).
// Backward: dinput = g, dt1 = g*value/t2, dt2 = -g*value*t1/t2².
func AddCDiv[T DType](input, t1, t2 *Tensor[T], value T) (*Tensor[T], error) {
	is, as, bs := input.impl.sizes, t1.impl.sizes, t2.impl.sizes
	return record("AddCDiv", []*Tensor[T]{input, t1, t2},
		func() (*Tensor[T], error) {
			q, err := binaryOp(nil, t1, t2, arith[T]().div)
			if err != nil {
				return nil, err
			}
			q, err = scaleByValue(q, value)
			if err != nil {
				return nil, err
			}
			return binaryOp(nil, input, q, arith[T]().add)
		},
		func(g, _ *Tensor[T]) ([]*Tensor[T], error) {
			gv, err := scaleByValue(g, value)
			if err != nil {
				return nil, err
			}
			gi, err := sumToShape(g, is)
			if err != nil {
				return nil, err
			}
			ga, err := binaryOp(nil, gv, t2, arith[T]().div)
			if err != nil {
				return nil, err
			}
			if ga, err = sumToShape(ga, as); err != nil {
				return nil, err
			}
			t2sq, err := binaryOp(nil, t2, t2, arith[T]().mul)
			if err != nil {
				return nil, err
			}
			num, err := binaryOp(nil, gv, t1, arith[T]().mul)
			if err != nil {
				return nil, err
			}
			gb, err := binaryOp(nil, num, t2sq, arith[T]().div)
			if err != nil {
				return nil, err
			}
			gb, err = unary(gb, fnNeg[T])
			if err != nil {
				return nil, err
			}
			if gb, err = sumToShape(gb, bs); err != nil {
				return nil, err
			}
			return []*Tensor[T]{gi, ga, gb}, nil
		})
}

// fnFmod returns the C-style remainder a - trunc(a/b)*b (math.Mod for floats,
// % for int64 which truncates like fmod).
func fnFmod[T DType](a, b T) T {
	if x, ok := any(a).(int64); ok {
		return any(x % any(b).(int64)).(T)
	}
	return floatKernel2(a, b, math.Mod)
}

// Fmod returns the elementwise truncated remainder with broadcasting
// (aten::fmod.Tensor). Backward: only the dividend gets g; the divisor is
// treated as non-differentiable, like PyTorch fmod (which leaves other's grad
// unset).
//
// shortcut: d/db is mathematically -trunc(a/b) but PyTorch zeroes it; we
// return nil to match. Use Remainder when the divisor gradient is needed.
func (t *Tensor[T]) Fmod(b *Tensor[T]) (*Tensor[T], error) {
	as := t.impl.sizes
	return record("Fmod", []*Tensor[T]{t, b},
		func() (*Tensor[T], error) { return binaryOp(nil, t, b, fnFmod[T]) },
		func(g, _ *Tensor[T]) ([]*Tensor[T], error) {
			ga, err := sumToShape(g, as)
			return []*Tensor[T]{ga, nil}, err
		})
}

// fnRemainder returns Python-style floor remainder a - floor(a/b)*b.
func fnRemainder[T DType](a, b T) T {
	af, bf := asFloat64(a), asFloat64(b)
	return fromFloat64[T](af - math.Floor(af/bf)*bf)
}

// Remainder returns the elementwise floor remainder with broadcasting
// (aten::remainder.Tensor). Backward: da = g, db = -g*floor(a/b).
func (t *Tensor[T]) Remainder(b *Tensor[T]) (*Tensor[T], error) {
	as, bs := t.impl.sizes, b.impl.sizes
	return record("Remainder", []*Tensor[T]{t, b},
		func() (*Tensor[T], error) { return binaryOp(nil, t, b, fnRemainder[T]) },
		func(g, _ *Tensor[T]) ([]*Tensor[T], error) {
			ga, err := sumToShape(g, as)
			if err != nil {
				return nil, err
			}
			q, err := binaryOp(nil, t, b, func(x, y T) T {
				return floatKernel2(x, y, func(p, s float64) float64 { return math.Floor(p / s) })
			})
			if err != nil {
				return nil, err
			}
			gb, err := binaryOp(nil, g, q, arith[T]().mul)
			if err != nil {
				return nil, err
			}
			gb, err = unary(gb, fnNeg[T])
			if err != nil {
				return nil, err
			}
			if gb, err = sumToShape(gb, bs); err != nil {
				return nil, err
			}
			return []*Tensor[T]{ga, gb}, nil
		})
}

// Exp2 returns 2^t elementwise (aten::exp2). Backward: g*ln2*out.
func (t *Tensor[T]) Exp2() (*Tensor[T], error) {
	return record("Exp2", []*Tensor[T]{t},
		func() (*Tensor[T], error) { return unary(t, func(v T) T { return floatKernel(v, math.Exp2) }) },
		func(g, out *Tensor[T]) ([]*Tensor[T], error) {
			ga, err := binaryOp(nil, g, out, arith[T]().mul)
			if err != nil {
				return nil, err
			}
			ga, err = unary(ga, func(v T) T { return scaleFloat(v, math.Ln2) })
			return []*Tensor[T]{ga}, err
		})
}

// Log1p returns ln(1+t) elementwise (aten::log1p). Backward: g/(1+t).
func (t *Tensor[T]) Log1p() (*Tensor[T], error) {
	return record("Log1p", []*Tensor[T]{t},
		func() (*Tensor[T], error) { return unary(t, func(v T) T { return floatKernel(v, math.Log1p) }) },
		func(g, _ *Tensor[T]) ([]*Tensor[T], error) {
			den, err := addOneTensor(t)
			if err != nil {
				return nil, err
			}
			ga, err := binaryOp(nil, g, den, arith[T]().div)
			return []*Tensor[T]{ga}, err
		})
}

// Expm1 returns e^t - 1 elementwise (aten::expm1). Backward: g*(out+1).
func (t *Tensor[T]) Expm1() (*Tensor[T], error) {
	return record("Expm1", []*Tensor[T]{t},
		func() (*Tensor[T], error) { return unary(t, func(v T) T { return floatKernel(v, math.Expm1) }) },
		func(g, out *Tensor[T]) ([]*Tensor[T], error) {
			den, err := addOneTensor(out)
			if err != nil {
				return nil, err
			}
			ga, err := binaryOp(nil, g, den, arith[T]().mul)
			return []*Tensor[T]{ga}, err
		})
}

// addOneTensor returns t+1 elementwise.
func addOneTensor[T DType](t *Tensor[T]) (*Tensor[T], error) {
	return unary(t, func(v T) T { return floatKernel(v, func(f float64) float64 { return f + 1 }) })
}

// Hypot returns sqrt(a²+b²) elementwise with broadcasting (aten::hypot).
// Backward: da = g*a/out, db = g*b/out.
func Hypot[T DType](a, b *Tensor[T]) (*Tensor[T], error) {
	as, bs := a.impl.sizes, b.impl.sizes
	return record("Hypot", []*Tensor[T]{a, b},
		func() (*Tensor[T], error) {
			return binaryOp(nil, a, b, func(x, y T) T { return floatKernel2(x, y, math.Hypot) })
		},
		func(g, out *Tensor[T]) ([]*Tensor[T], error) {
			ga, err := binaryOp(nil, g, a, arith[T]().mul)
			if err != nil {
				return nil, err
			}
			ga, err = binaryOp(nil, ga, out, arith[T]().div)
			if err != nil {
				return nil, err
			}
			if ga, err = sumToShape(ga, as); err != nil {
				return nil, err
			}
			gb, err := binaryOp(nil, g, b, arith[T]().mul)
			if err != nil {
				return nil, err
			}
			gb, err = binaryOp(nil, gb, out, arith[T]().div)
			if err != nil {
				return nil, err
			}
			if gb, err = sumToShape(gb, bs); err != nil {
				return nil, err
			}
			return []*Tensor[T]{ga, gb}, nil
		})
}
