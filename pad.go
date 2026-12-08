package gotorch

import "fmt"

// ConstantPadNd pads (or crops, negative amounts) x with value on every
// dimension (aten::constant_pad_nd). pad holds 2·dims amounts applied
// right-to-left starting at the last dim (pad[0],pad[1] pad the last dim
// before/after, pad[2],pad[3] the next-to-last, …); missing leading pairs
// mean no padding, matching the aten contract. Backward crops the gradient
// back to the input region (the crop is a gather, so dropped bands
// contribute nothing).
func ConstantPadNd[T DType](x *Tensor[T], pad []int, value T) (*Tensor[T], error) {
	rank := len(x.impl.sizes)
	if rank == 0 || len(pad) == 0 || len(pad) > 2*rank || len(pad)%2 != 0 {
		return nil, fmt.Errorf("%w: constant_pad_nd pad %v for rank %d", ErrShapeMismatch, pad, rank)
	}
	before := make([]int, rank)
	outSizes := append([]int(nil), x.impl.sizes...)
	// pad pairs index the last len(pad)/2 dims
	for k := range len(pad) / 2 {
		d := rank - 1 - k
		b, a := pad[2*k], pad[2*k+1]
		size := x.impl.sizes[d]
		if size+b+a <= 0 {
			return nil, fmt.Errorf("%w: constant_pad_nd pad %v empties dim %d (size %d)", ErrShapeMismatch, pad, d, size)
		}
		before[d] = b
		outSizes[d] = size + b + a
	}
	src := append([]int(nil), x.impl.sizes...)
	return record("ConstantPadNd", []*Tensor[T]{x},
		func() (*Tensor[T], error) { return padForward(x, before, outSizes, value) },
		func(g, _ *Tensor[T]) ([]*Tensor[T], error) {
			return []*Tensor[T]{padBackward(g, src, before, outSizes)}, nil
		})
}

// ConstantPadNd is the method form of ConstantPadNd.
func (x *Tensor[T]) ConstantPadNd(pad []int, value T) (*Tensor[T], error) {
	return ConstantPadNd(x, pad, value)
}

// bumpIndex advances idx to the next row-major position of sizes; it returns
// false when the last position was just left.
func bumpIndex(idx, sizes []int) bool {
	for i := len(idx) - 1; i >= 0; i-- {
		idx[i]++
		if idx[i] < sizes[i] {
			return true
		}
		idx[i] = 0
	}
	return false
}

// padForward writes value outside the input region and copies x inside.
func padForward[T DType](x *Tensor[T], before, outSizes []int, value T) (*Tensor[T], error) {
	rank := len(outSizes)
	data := make([]T, product(outSizes))
	idx := make([]int, rank)
	for p := range data {
		off := x.impl.offset
		inBounds := true
		for d := range rank {
			i := idx[d] - before[d]
			if i < 0 || i >= x.impl.sizes[d] {
				inBounds = false
				break
			}
			off += i * x.impl.strides[d]
		}
		if inBounds {
			data[p] = x.impl.data[off]
		} else {
			data[p] = value
		}
		bumpIndex(idx, outSizes)
	}
	return tensorFrom(data, outSizes)
}

// padBackward gathers the gradient on the input region; when a negative pad
// dropped input cells, positions outside the padded output read zero
// (aten behavior: those gradients are discarded).
func padBackward[T DType](g *Tensor[T], src, before, outSizes []int) *Tensor[T] {
	rank := len(src)
	gd := g.contiguousInto().impl.data
	// contiguous strides of the padded output
	outStrides := make([]int, rank)
	acc := 1
	for i := rank - 1; i >= 0; i-- {
		outStrides[i] = acc
		acc *= outSizes[i]
	}
	data := make([]T, product(src))
	var zero T
	idx := make([]int, rank)
	for p := range data {
		data[p] = zero
		inOut := true
		off := 0
		for d := range rank {
			o := idx[d] + before[d]
			if o < 0 || o >= outSizes[d] {
				inOut = false
				break
			}
			off += o * outStrides[d]
		}
		if inOut {
			data[p] = gd[off]
		}
		bumpIndex(idx, src)
	}
	out := &Tensor[T]{impl: &tensorImpl[T]{data: data}}
	// setSizesAndStrides 不会失败：sizes 复制自合法张量。
	_ = out.impl.setSizesAndStrides(src, nil)
	return out
}
