package gotorch

import "fmt"

// Add returns a+b elementwise with broadcasting.
func (t *Tensor[T]) Add(b *Tensor[T]) (*Tensor[T], error) {
	return AddTo[T](nil, t, b)
}

// Sub returns a-b elementwise with broadcasting.
func (t *Tensor[T]) Sub(b *Tensor[T]) (*Tensor[T], error) {
	return SubTo[T](nil, t, b)
}

// Mul returns a*b elementwise with broadcasting.
func (t *Tensor[T]) Mul(b *Tensor[T]) (*Tensor[T], error) {
	return MulTo[T](nil, t, b)
}

// Div returns a/b elementwise; float divide-by-zero follows Go semantics
// (±Inf/NaN), int64 is Go truncating division (panics on zero divisor).
func (t *Tensor[T]) Div(b *Tensor[T]) (*Tensor[T], error) {
	return DivTo[T](nil, t, b)
}

// AddTo computes a+b into dst (allocated when nil); the out variant of Add.
func AddTo[T DType](dst, a, b *Tensor[T]) (*Tensor[T], error) {
	return binaryOp(dst, a, b, arith[T]().add)
}

// SubTo computes a-b into dst; the out variant of Sub.
func SubTo[T DType](dst, a, b *Tensor[T]) (*Tensor[T], error) {
	return binaryOp(dst, a, b, arith[T]().sub)
}

// MulTo computes a*b into dst; the out variant of Mul.
func MulTo[T DType](dst, a, b *Tensor[T]) (*Tensor[T], error) {
	return binaryOp(dst, a, b, arith[T]().mul)
}

// DivTo computes a/b into dst; the out variant of Div.
func DivTo[T DType](dst, a, b *Tensor[T]) (*Tensor[T], error) {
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
	for i := 0; i < dst.impl.numel; i++ {
		dst.impl.data[i] = f(ia.data[broadcastIndex(ia, shape, i)], ib.data[broadcastIndex(ib, shape, i)])
	}
	return dst, nil
}

// Exp returns exp(t) elementwise.
func (t *Tensor[T]) Exp() (*Tensor[T], error) { return unary(t, fnExp[T]) }

// Log returns ln(t) elementwise.
func (t *Tensor[T]) Log() (*Tensor[T], error) { return unary(t, fnLog[T]) }

// Sqrt returns sqrt(t) elementwise.
func (t *Tensor[T]) Sqrt() (*Tensor[T], error) { return unary(t, fnSqrt[T]) }

// Abs returns |t| elementwise.
func (t *Tensor[T]) Abs() (*Tensor[T], error) { return unary(t, fnAbs[T]) }

// Neg returns -t elementwise.
func (t *Tensor[T]) Neg() (*Tensor[T], error) { return unary(t, fnNeg[T]) }

// Relu returns max(t,0) elementwise.
func (t *Tensor[T]) Relu() (*Tensor[T], error) { return unary(t, fnRelu[T]) }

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
