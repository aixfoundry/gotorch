package gotorch

import "fmt"

// Unfold returns a strided sliding-window view along dim (aten::unfold):
// the output has a new trailing dim of size holding the window elements,
// with (dimSize-size)/step+1 windows. Backward scatter-adds the gradient
// back to the source positions (overlapping windows with step<size sum).
func (t *Tensor[T]) Unfold(dim, size, step int) (*Tensor[T], error) {
	n := len(t.impl.sizes)
	d := normDim(dim, n)
	if d < 0 {
		return nil, fmt.Errorf("%w: unfold dim %d of rank %d", ErrDimInvalid, dim, n)
	}
	if size <= 0 || step <= 0 {
		return nil, fmt.Errorf("%w: unfold size %d step %d", ErrShapeMismatch, size, step)
	}
	src := t.impl.sizes
	windows := (src[d]-size)/step + 1
	if src[d] < size {
		return nil, fmt.Errorf("%w: unfold window %d > dim size %d", ErrShapeMismatch, size, src[d])
	}
	outSizes := append([]int(nil), src...)
	outSizes[d] = windows
	outSizes = append(outSizes, size)
	outStrides := append([]int(nil), t.impl.strides...)
	// d 维跨窗口 step·stride[d]；新末维为窗内偏移 stride[d]。
	outStrides[d] = t.impl.strides[d] * step
	outStrides = append(outStrides, t.impl.strides[d])
	return record("Unfold", []*Tensor[T]{t},
		func() (*Tensor[T], error) {
			res := &tensorImpl[T]{data: t.impl.data, offset: t.impl.offset}
			if err := res.setSizesAndStrides(outSizes, outStrides); err != nil {
				return nil, err
			}
			return &Tensor[T]{impl: res}, nil
		},
		func(g, _ *Tensor[T]) ([]*Tensor[T], error) {
			// g 的末维 k 对应源位置 (i*step+k)；重叠窗口沿 d 逐位累加。
			gn := n + 1
			out := &Tensor[T]{impl: contigImpl(make([]T, product(src)), src)}
			gc := g.contiguousInto()
			add := arith[T]().add
			idx := make([]int, gn)
			for v := range gc.iterSeq() {
				off := 0
				mul := 1
				for i := n - 1; i >= 0; i-- {
					di := idx[i]
					if i == d {
						di = idx[i]*step + idx[n] // 窗口起点 + 窗内偏移
					}
					off += di * mul
					mul *= src[i]
				}
				out.impl.data[off] = add(out.impl.data[off], v)
				increment(idx, gc.impl.sizes)
			}
			return []*Tensor[T]{out}, nil
		})
}

// Unfold is the function form of (*Tensor[T]).Unfold.
func Unfold[T DType](t *Tensor[T], dim, size, step int) (*Tensor[T], error) {
	return t.Unfold(dim, size, step)
}
