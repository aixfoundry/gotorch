package gotorch

import (
	"fmt"
	"slices"
)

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

// MaskedFill replaces elements where mask is true with value (aten::masked_fill
// .Scalar). mask must have the same shape as t. Backward is zero at masked
// positions and the incoming gradient elsewhere.
func (t *Tensor[T]) MaskedFill(mask *Tensor[bool], value T) (*Tensor[T], error) {
	if !slices.Equal(mask.impl.sizes, t.impl.sizes) {
		return nil, fmt.Errorf("%w: masked_fill mask %v for %v", ErrShapeMismatch, mask.impl.sizes, t.impl.sizes)
	}
	return record("MaskedFill", []*Tensor[T]{t},
		func() (*Tensor[T], error) {
			data := make([]T, t.impl.numel)
			for i := range data {
				if flatValue(mask, i) {
					data[i] = value
				} else {
					data[i] = flatValue(t, i)
				}
			}
			return tensorFrom(data, t.impl.sizes)
		},
		func(g, _ *Tensor[T]) ([]*Tensor[T], error) {
			data := make([]T, t.impl.numel)
			for i := range data {
				if !flatValue(mask, i) {
					data[i] = flatValue(g, i)
				}
			}
			ga, err := tensorFrom(data, t.impl.sizes)
			return []*Tensor[T]{ga}, err
		})
}
