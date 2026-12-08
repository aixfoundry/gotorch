package gotorch

// Comparison ops return *Tensor[bool] and never build a graph (PyTorch marks
// them non-differentiable).

// Eq returns a==b elementwise with broadcasting (aten::eq.Tensor).
func (t *Tensor[T]) Eq(b *Tensor[T]) (*Tensor[bool], error) {
	return compareOp(t, b, eqAny)
}

// Eq is the function form of (*Tensor[T]).Eq.
func Eq[T DType](a, b *Tensor[T]) (*Tensor[bool], error) { return a.Eq(b) }

// Ne returns a!=b elementwise with broadcasting (aten::ne.Tensor).
func (t *Tensor[T]) Ne(b *Tensor[T]) (*Tensor[bool], error) {
	return compareOp(t, b, func(a, c any) bool { return !eqAny(a, c) })
}

// Ne is the function form of (*Tensor[T]).Ne.
func Ne[T DType](a, b *Tensor[T]) (*Tensor[bool], error) { return a.Ne(b) }

// Lt returns a<b elementwise with broadcasting (aten::lt.Tensor).
func (t *Tensor[T]) Lt(b *Tensor[T]) (*Tensor[bool], error) {
	return compareOp(t, b, ltAny)
}

// Lt is the function form of (*Tensor[T]).Lt.
func Lt[T DType](a, b *Tensor[T]) (*Tensor[bool], error) { return a.Lt(b) }

// Le returns a<=b elementwise with broadcasting (aten::le.Tensor).
func (t *Tensor[T]) Le(b *Tensor[T]) (*Tensor[bool], error) {
	return compareOp(t, b, leAny)
}

// Le is the function form of (*Tensor[T]).Le.
func Le[T DType](a, b *Tensor[T]) (*Tensor[bool], error) { return a.Le(b) }

// Gt returns a>b elementwise with broadcasting (aten::gt.Tensor).
func (t *Tensor[T]) Gt(b *Tensor[T]) (*Tensor[bool], error) {
	return compareOp(t, b, gtAny)
}

// Gt is the function form of (*Tensor[T]).Gt.
func Gt[T DType](a, b *Tensor[T]) (*Tensor[bool], error) { return a.Gt(b) }

// Ge returns a>=b elementwise with broadcasting (aten::ge.Tensor).
func (t *Tensor[T]) Ge(b *Tensor[T]) (*Tensor[bool], error) {
	return compareOp(t, b, geAny)
}

// Ge is the function form of (*Tensor[T]).Ge.
func Ge[T DType](a, b *Tensor[T]) (*Tensor[bool], error) { return a.Ge(b) }

// compareOp broadcasts and applies a comparison, producing bool data.
func compareOp[T DType](a, b *Tensor[T], f func(any, any) bool) (*Tensor[bool], error) {
	shape, err := broadcastShapes(a.impl.sizes, b.impl.sizes)
	if err != nil {
		return nil, err
	}
	data := make([]bool, product(shape))
	ia := broadcastImpls(shape, a)
	ib := broadcastImpls(shape, b)
	for i := range data {
		data[i] = f(any(ia.data[broadcastIndex(ia, shape, i)]), any(ib.data[broadcastIndex(ib, shape, i)]))
	}
	out := &Tensor[bool]{impl: &tensorImpl[bool]{data: data}}
	_ = out.impl.setSizesAndStrides(shape, nil)
	return out, nil
}

// eqAny compares two boxed numerics/bools.
func eqAny(a, b any) bool {
	switch x := a.(type) {
	case float32:
		return x == b.(float32)
	case float64:
		return x == b.(float64)
	case int64:
		return x == b.(int64)
	case bool:
		return x == b.(bool)
	default:
		return false
	}
}

// ltAny compares two boxed numerics with <.
func ltAny(a, b any) bool {
	switch x := a.(type) {
	case float32:
		return x < b.(float32)
	case float64:
		return x < b.(float64)
	case int64:
		return x < b.(int64)
	default:
		return false
	}
}

// leAny compares two boxed numerics with <=.
func leAny(a, b any) bool {
	return ltAny(a, b) || eqAny(a, b)
}

// geAny compares two boxed numerics with >=.
func geAny(a, b any) bool {
	return gtAny(a, b) || eqAny(a, b)
}
