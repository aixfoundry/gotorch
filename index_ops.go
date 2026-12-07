package gotorch

import "fmt"

// indexInts collects an int64 index tensor in row-major logical order.
func indexInts(t *Tensor[int64]) []int64 {
	out := make([]int64, 0, t.impl.numel)
	for v := range t.iterSeq() {
		out = append(out, v)
	}
	return out
}

// IndexSelect gathers slices of x along dim using the 1-D int64 indices
// (aten::index_select). Output shape matches x with dim resized to
// len(indices). Backward scatter-adds g back onto the selected positions, so
// repeated indices accumulate.
func IndexSelect[T DType](x *Tensor[T], dim int, indices *Tensor[int64]) (*Tensor[T], error) {
	n := len(x.impl.sizes)
	d := normDim(dim, n)
	if d < 0 {
		return nil, fmt.Errorf("%w: index_select dim %d of rank %d", ErrDimInvalid, dim, n)
	}
	if len(indices.impl.sizes) != 1 {
		return nil, fmt.Errorf("%w: index_select indices rank %d", ErrShapeMismatch, len(indices.impl.sizes))
	}
	size := x.impl.sizes[d]
	for _, iv := range indexInts(indices) {
		if iv < 0 || int(iv) >= size {
			return nil, fmt.Errorf("%w: index_select index %d out of range %d", ErrDimInvalid, iv, size)
		}
	}
	outSizes := append([]int(nil), x.impl.sizes...)
	outSizes[d] = indices.impl.sizes[0]
	return record("IndexSelect", []*Tensor[T]{x},
		func() (*Tensor[T], error) { return indexSelectForward(x, d, indexInts(indices), outSizes), nil },
		func(g, _ *Tensor[T]) ([]*Tensor[T], error) {
			return []*Tensor[T]{indexScatterAdd(g, d, indexInts(indices), x.impl.sizes, outSizes)}, nil
		})
}

// indexSelectForward gathers rows along d from x.
func indexSelectForward[T DType](x *Tensor[T], d int, ind []int64, outSizes []int) *Tensor[T] {
	n := len(x.impl.sizes)
	data := make([]T, product(outSizes))
	idx := make([]int, n)
	for flat := range data {
		off := x.impl.offset
		for i := range n {
			di := idx[i]
			if i == d {
				di = int(ind[idx[i]])
			}
			off += di * x.impl.strides[i]
		}
		data[flat] = x.impl.data[off]
		increment(idx, outSizes)
	}
	res := &Tensor[T]{impl: &tensorImpl[T]{data: data}}
	_ = res.impl.setSizesAndStrides(outSizes, nil)
	return res
}

// indexScatterAdd scatters g onto a zero tensor of xSizes; positions along d
// are replaced by the indices, and repeated indices add.
func indexScatterAdd[T DType](g *Tensor[T], d int, ind []int64, xSizes, outSizes []int) *Tensor[T] {
	n := len(xSizes)
	add := arith[T]().add
	data := make([]T, product(xSizes))
	idx := make([]int, n)
	for gv := range g.iterSeq() {
		off := 0
		mul := 1
		for i := n - 1; i >= 0; i-- {
			di := idx[i]
			if i == d {
				di = int(ind[idx[i]])
			}
			off += di * mul
			mul *= xSizes[i]
		}
		data[off] = add(data[off], gv)
		increment(idx, outSizes)
	}
	res := &Tensor[T]{impl: &tensorImpl[T]{data: data}}
	_ = res.impl.setSizesAndStrides(xSizes, nil)
	return res
}

// Gather gathers values along dim using an int64 index of the same rank as x
// (aten::gather). Output has index's shape. Backward scatters g back to x;
// index is non-differentiable.
func Gather[T DType](x *Tensor[T], dim int, index *Tensor[int64]) (*Tensor[T], error) {
	n := len(x.impl.sizes)
	d := normDim(dim, n)
	if d < 0 {
		return nil, fmt.Errorf("%w: gather dim %d of rank %d", ErrDimInvalid, dim, n)
	}
	if len(index.impl.sizes) != n {
		return nil, fmt.Errorf("%w: gather index rank %d for x rank %d", ErrShapeMismatch, len(index.impl.sizes), n)
	}
	for i := range n {
		if i != d && index.impl.sizes[i] > x.impl.sizes[i] {
			return nil, fmt.Errorf("%w: gather index dim %d size %d > %d", ErrShapeMismatch, i, index.impl.sizes[i], x.impl.sizes[i])
		}
	}
	size := x.impl.sizes[d]
	iv := indexInts(index)
	for _, v := range iv {
		if v < 0 || int(v) >= size {
			return nil, fmt.Errorf("%w: gather index %d out of range %d", ErrDimInvalid, v, size)
		}
	}
	idxSizes := append([]int(nil), index.impl.sizes...)
	return record("Gather", []*Tensor[T]{x},
		func() (*Tensor[T], error) { return gatherForward(x, d, iv, idxSizes), nil },
		func(g, _ *Tensor[T]) ([]*Tensor[T], error) {
			return []*Tensor[T]{gatherBackward(g, d, iv, x.impl.sizes, idxSizes)}, nil
		})
}

// gatherForward reads x at the positions named by the index.
func gatherForward[T DType](x *Tensor[T], d int, iv []int64, idxSizes []int) *Tensor[T] {
	n := len(idxSizes)
	data := make([]T, product(idxSizes))
	idx := make([]int, n)
	for flat := range data {
		off := x.impl.offset
		for i := range n {
			di := idx[i]
			if i == d {
				di = int(iv[flat])
			}
			off += di * x.impl.strides[i]
		}
		data[flat] = x.impl.data[off]
		increment(idx, idxSizes)
	}
	res := &Tensor[T]{impl: &tensorImpl[T]{data: data}}
	_ = res.impl.setSizesAndStrides(idxSizes, nil)
	return res
}

// gatherBackward scatter-adds g back to a zero tensor of xSizes.
func gatherBackward[T DType](g *Tensor[T], d int, iv []int64, xSizes, idxSizes []int) *Tensor[T] {
	n := len(xSizes)
	add := arith[T]().add
	data := make([]T, product(xSizes))
	idx := make([]int, n)
	flat := 0
	for gv := range g.iterSeq() {
		off := 0
		mul := 1
		for i := n - 1; i >= 0; i-- {
			di := idx[i]
			if i == d {
				di = int(iv[flat])
			}
			off += di * mul
			mul *= xSizes[i]
		}
		data[off] = add(data[off], gv)
		increment(idx, idxSizes)
		flat++
	}
	res := &Tensor[T]{impl: &tensorImpl[T]{data: data}}
	_ = res.impl.setSizesAndStrides(xSizes, nil)
	return res
}
