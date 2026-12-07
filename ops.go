package gotorch

import "fmt"

// Add returns a+b elementwise with broadcasting.
// derivatives.yaml add.Tensor: self: grad; other: grad (sum_to_shape each).
func (t *Tensor[T]) Add(b *Tensor[T]) (*Tensor[T], error) {
	as, bs := t.impl.sizes, b.impl.sizes
	return record("Add", []*Tensor[T]{t, b},
		func() (*Tensor[T], error) { return AddTo(nil, t, b) },
		func(g, _ *Tensor[T]) ([]*Tensor[T], error) {
			ga, err := sumToShape(g, as)
			if err != nil {
				return nil, err
			}
			gb, err := sumToShape(g, bs)
			return []*Tensor[T]{ga, gb}, err
		})
}

// Sub returns a-b elementwise with broadcasting.
// derivatives.yaml sub.Tensor: self: grad; other: -grad (sum_to_shape each).
func (t *Tensor[T]) Sub(b *Tensor[T]) (*Tensor[T], error) {
	as, bs := t.impl.sizes, b.impl.sizes
	return record("Sub", []*Tensor[T]{t, b},
		func() (*Tensor[T], error) { return SubTo(nil, t, b) },
		func(g, _ *Tensor[T]) ([]*Tensor[T], error) {
			ga, err := sumToShape(g, as)
			if err != nil {
				return nil, err
			}
			gb, err := sumToShape(g, bs)
			if err != nil {
				return nil, err
			}
			ngb, err := unary(gb, fnNeg[T])
			return []*Tensor[T]{ga, ngb}, err
		})
}

// Mul returns a*b elementwise with broadcasting.
// derivatives.yaml mul.Tensor: self: grad*other; other: grad*self.
func (t *Tensor[T]) Mul(b *Tensor[T]) (*Tensor[T], error) {
	as, bs := t.impl.sizes, b.impl.sizes
	return record("Mul", []*Tensor[T]{t, b},
		func() (*Tensor[T], error) { return MulTo(nil, t, b) },
		func(g, _ *Tensor[T]) ([]*Tensor[T], error) {
			ga, err := binaryOp(nil, g, b, arith[T]().mul)
			if err != nil {
				return nil, err
			}
			gb, err := binaryOp(nil, g, t, arith[T]().mul)
			if err != nil {
				return nil, err
			}
			ga, err = sumToShape(ga, as)
			if err != nil {
				return nil, err
			}
			gb, err = sumToShape(gb, bs)
			return []*Tensor[T]{ga, gb}, err
		})
}

// Div returns a/b elementwise; float divide-by-zero follows Go semantics
// (±Inf/NaN), int64 is Go truncating division (panics on zero divisor).
// derivatives.yaml div.Tensor: self: grad/other; other: -grad*self/other².
func (t *Tensor[T]) Div(b *Tensor[T]) (*Tensor[T], error) {
	as, bs := t.impl.sizes, b.impl.sizes
	return record("Div", []*Tensor[T]{t, b},
		func() (*Tensor[T], error) { return DivTo(nil, t, b) },
		func(g, _ *Tensor[T]) ([]*Tensor[T], error) {
			gbRaw, err := binaryOp(nil, g, b, arith[T]().div)
			if err != nil {
				return nil, err
			}
			ga, err := sumToShape(gbRaw, as)
			if err != nil {
				return nil, err
			}
			// -g*a/b²：先再除一次 b 得 g/b²，乘 a，取负。
			gbb, err := binaryOp(nil, gbRaw, b, arith[T]().div)
			if err != nil {
				return nil, err
			}
			gb, err := binaryOp(nil, gbb, t, arith[T]().mul)
			if err != nil {
				return nil, err
			}
			gb, err = sumToShape(gb, bs)
			if err != nil {
				return nil, err
			}
			ngb, err := unary(gb, fnNeg[T])
			return []*Tensor[T]{ga, ngb}, err
		})
}

// binOpCode selects an arithmetic binary op for the optional SIMD fast path.
type binOpCode uint8

const (
	opAdd binOpCode = iota
	opSub
	opMul
	opDiv
)

// AddTo computes a+b into dst (allocated when nil); the out variant of Add.
func AddTo[T DType](dst, a, b *Tensor[T]) (*Tensor[T], error) {
	if out, ok := binaryOpFast(dst, a, b, opAdd); ok {
		return out, nil
	}
	return binaryOp(dst, a, b, arith[T]().add)
}

// SubTo computes a-b into dst; the out variant of Sub.
func SubTo[T DType](dst, a, b *Tensor[T]) (*Tensor[T], error) {
	if out, ok := binaryOpFast(dst, a, b, opSub); ok {
		return out, nil
	}
	return binaryOp(dst, a, b, arith[T]().sub)
}

// MulTo computes a*b into dst; the out variant of Mul.
func MulTo[T DType](dst, a, b *Tensor[T]) (*Tensor[T], error) {
	if out, ok := binaryOpFast(dst, a, b, opMul); ok {
		return out, nil
	}
	return binaryOp(dst, a, b, arith[T]().mul)
}

// DivTo computes a/b into dst; the out variant of Div.
func DivTo[T DType](dst, a, b *Tensor[T]) (*Tensor[T], error) {
	if out, ok := binaryOpFast(dst, a, b, opDiv); ok {
		return out, nil
	}
	return binaryOp(dst, a, b, arith[T]().div)
}

// binaryOp runs f over broadcast inputs into dst (allocated when nil).
func binaryOp[T DType](dst, a, b *Tensor[T], f func(T, T) T) (*Tensor[T], error) {
	shape, err := broadcastShapes(a.impl.sizes, b.impl.sizes)
	if err != nil {
		return nil, err
	}
	if dst == nil {
		dst = &Tensor[T]{impl: &tensorImpl[T]{data: make([]T, product(shape))}}
		if err := dst.impl.setSizesAndStrides(shape, nil); err != nil {
			return nil, err
		}
	} else {
		if len(dst.impl.data) < product(shape) {
			return nil, fmt.Errorf("%w: dst storage %d < %d", ErrShapeMismatch, len(dst.impl.data), product(shape))
		}
		if err := dst.impl.setSizesAndStrides(shape, nil); err != nil {
			return nil, err
		}
	}
	ia := broadcastImpls(shape, a)
	ib := broadcastImpls(shape, b)
	for i := range dst.impl.numel {
		dst.impl.data[i] = f(ia.data[broadcastIndex(ia, shape, i)], ib.data[broadcastIndex(ib, shape, i)])
	}
	return dst, nil
}

// Exp returns exp(t) elementwise.
// derivatives.yaml exp: self: grad*result.
func (t *Tensor[T]) Exp() (*Tensor[T], error) {
	return record("Exp", []*Tensor[T]{t},
		func() (*Tensor[T], error) { return unary(t, fnExp[T]) },
		func(g, out *Tensor[T]) ([]*Tensor[T], error) {
			ga, err := binaryOp(nil, g, out, arith[T]().mul)
			return []*Tensor[T]{ga}, err
		})
}

// Log returns ln(t) elementwise.
// derivatives.yaml log: self: grad/self.
func (t *Tensor[T]) Log() (*Tensor[T], error) {
	return record("Log", []*Tensor[T]{t},
		func() (*Tensor[T], error) { return unary(t, fnLog[T]) },
		func(g, _ *Tensor[T]) ([]*Tensor[T], error) {
			ga, err := binaryOp(nil, g, t, arith[T]().div)
			return []*Tensor[T]{ga}, err
		})
}

// Sqrt returns sqrt(t) elementwise.
// derivatives.yaml sqrt: self: grad/(2*sqrt(self)) = grad/(2*out).
func (t *Tensor[T]) Sqrt() (*Tensor[T], error) {
	return record("Sqrt", []*Tensor[T]{t},
		func() (*Tensor[T], error) { return unary(t, fnSqrt[T]) },
		func(g, out *Tensor[T]) ([]*Tensor[T], error) {
			// g/(2*out)：先除 out 再乘 0.5，避开倒数精度损失。
			ga, err := binaryOp(nil, g, out, arith[T]().div)
			if err != nil {
				return nil, err
			}
			ga, err = mulHalf(ga)
			return []*Tensor[T]{ga}, err
		})
}

// mulHalf scales every element by 0.5 (float) or truncating int division
// by 2 for int64 (P2 autograd targets float dtypes anyway).
func mulHalf[T DType](t *Tensor[T]) (*Tensor[T], error) {
	return unary(t, func(v T) T {
		switch x := any(v).(type) {
		case float32:
			return any(x * 0.5).(T)
		case float64:
			return any(x * 0.5).(T)
		default:
			return any(any(x).(int64) / 2).(T)
		}
	})
}

// Abs returns |t| elementwise.
// derivatives.yaml abs: self: grad*sign(self).
func (t *Tensor[T]) Abs() (*Tensor[T], error) {
	return record("Abs", []*Tensor[T]{t},
		func() (*Tensor[T], error) { return unary(t, fnAbs[T]) },
		func(g, _ *Tensor[T]) ([]*Tensor[T], error) { return signGrad(g, t) })
}

// signGrad multiplies grad by sign(x) elementwise (abs backward).
func signGrad[T DType](g, x *Tensor[T]) ([]*Tensor[T], error) {
	ga, err := binaryOp(g, g, x, func(a, b T) T {
		var zero T
		switch {
		case gtAny(any(b), any(zero)):
			return a
		case gtAny(any(zero), any(b)):
			return fnNeg(a)
		default:
			return zero
		}
	})
	return []*Tensor[T]{ga}, err
}

// Neg returns -t elementwise.
// derivatives.yaml neg: self: -grad.
func (t *Tensor[T]) Neg() (*Tensor[T], error) {
	return record("Neg", []*Tensor[T]{t},
		func() (*Tensor[T], error) { return unary(t, fnNeg[T]) },
		func(g, _ *Tensor[T]) ([]*Tensor[T], error) {
			ng, err := unary(g, fnNeg[T])
			return []*Tensor[T]{ng}, err
		})
}

// Relu returns max(t,0) elementwise.
// derivatives.yaml relu: self: grad*(result>0).
func (t *Tensor[T]) Relu() (*Tensor[T], error) {
	return record("Relu", []*Tensor[T]{t},
		func() (*Tensor[T], error) { return unary(t, fnRelu[T]) },
		func(g, out *Tensor[T]) ([]*Tensor[T], error) {
			var zero T
			ga, err := binaryOp(g, g, out, func(a, b T) T {
				if gtAny(any(b), any(zero)) {
					return a
				}
				return zero
			})
			return []*Tensor[T]{ga}, err
		})
}

// unary applies f elementwise into a fresh contiguous tensor.
func unary[T DType](t *Tensor[T], f func(T) T) (*Tensor[T], error) {
	data := make([]T, t.impl.numel)
	i := 0
	for v := range t.iterSeq() {
		data[i] = f(v)
		i++
	}
	out := &Tensor[T]{impl: &tensorImpl[T]{data: data}}
	// setSizesAndStrides 不会失败：sizes 复制自合法源。
	_ = out.impl.setSizesAndStrides(t.impl.sizes, nil)
	return out, nil
}
