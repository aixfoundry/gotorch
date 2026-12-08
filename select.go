package gotorch

// Where selects x where cond is true and y otherwise, broadcasting all three
// inputs (aten::where.self). cond is non-differentiable; backward routes the
// gradient to x or y by the broadcast mask, then sums back to each input.
func Where[T DType](cond *Tensor[bool], x, y *Tensor[T]) (*Tensor[T], error) {
	shape, err := broadcastShapes(cond.impl.sizes, x.impl.sizes)
	if err != nil {
		return nil, err
	}
	shape, err = broadcastShapes(shape, y.impl.sizes)
	if err != nil {
		return nil, err
	}
	xs, ys := x.impl.sizes, y.impl.sizes
	condSrc := cond
	return record("Where", []*Tensor[T]{x, y},
		func() (*Tensor[T], error) {
			ic := broadcastImpls(shape, condSrc)
			ix := broadcastImpls(shape, x)
			iy := broadcastImpls(shape, y)
			data := make([]T, product(shape))
			for i := range data {
				if ic.data[broadcastIndex(ic, shape, i)] {
					data[i] = ix.data[broadcastIndex(ix, shape, i)]
				} else {
					data[i] = iy.data[broadcastIndex(iy, shape, i)]
				}
			}
			out := &Tensor[T]{impl: &tensorImpl[T]{data: data}}
			_ = out.impl.setSizesAndStrides(shape, nil)
			return out, nil
		},
		func(g, _ *Tensor[T]) ([]*Tensor[T], error) {
			gx, err := sumToShape(maskedGrad(g, condSrc, shape, true), xs)
			if err != nil {
				return nil, err
			}
			gy, err := sumToShape(maskedGrad(g, condSrc, shape, false), ys)
			return []*Tensor[T]{gx, gy}, err
		})
}

// Where is the method form of Where (torch Tensor.where(cond, other); the receiver is x).
func (x *Tensor[T]) Where(cond *Tensor[bool], y *Tensor[T]) (*Tensor[T], error) {
	return Where(cond, x, y)
}

// maskedGrad keeps g where cond broadcasts to want, zeroing elsewhere.
func maskedGrad[T DType](g *Tensor[T], cond *Tensor[bool], shape []int, want bool) *Tensor[T] {
	ic := broadcastImpls(shape, cond)
	data := make([]T, product(shape))
	for i := range data {
		if ic.data[broadcastIndex(ic, shape, i)] == want {
			data[i] = flatValue(g, i)
		}
	}
	out := &Tensor[T]{impl: &tensorImpl[T]{data: data}}
	_ = out.impl.setSizesAndStrides(shape, nil)
	return out
}

// MaskedFill 现已在 special_extra.go 中实现，支持 mask 广播
// （aten::masked_fill.Scalar 的完整语义），此处旧的同形实现删除。
