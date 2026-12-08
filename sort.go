package gotorch

import (
	"fmt"
	"sort"
)

// TopK returns the k largest values along dim and their int64 indices
// (aten::topk), sorted descending. dim may be any axis, not just the last.
// Values are differentiable (gradient scattered through the indices); the
// indices are not.
func (t *Tensor[T]) TopK(k, dim int) (values *Tensor[T], indices *Tensor[int64], err error) {
	n := len(t.impl.sizes)
	d := normDim(dim, n)
	if d < 0 {
		return nil, nil, fmt.Errorf("%w: topk dim %d of rank %d", ErrDimInvalid, dim, n)
	}
	if k < 0 || k > t.impl.sizes[d] {
		return nil, nil, fmt.Errorf("%w: topk k=%d for dim size %d", ErrShapeMismatch, k, t.impl.sizes[d])
	}
	values, indices, err = t.sortRecorded("TopK", d, k, true)
	return values, indices, err
}

// TopK is the function form of (*Tensor[T]).TopK.
func TopK[T DType](t *Tensor[T], k, dim int) (values *Tensor[T], indices *Tensor[int64], err error) {
	return t.TopK(k, dim)
}

// Sort returns the values along dim in order (descending or ascending) and
// the int64 indices that produced them (aten::sort). Values are
// differentiable; indices are not.
func (t *Tensor[T]) Sort(dim int, descending bool) (values *Tensor[T], indices *Tensor[int64], err error) {
	n := len(t.impl.sizes)
	d := normDim(dim, n)
	if d < 0 {
		return nil, nil, fmt.Errorf("%w: sort dim %d of rank %d", ErrDimInvalid, dim, n)
	}
	values, indices, err = t.sortRecorded("Sort", d, t.impl.sizes[d], descending)
	return values, indices, err
}

// Sort is the function form of (*Tensor[T]).Sort.
func Sort[T DType](t *Tensor[T], dim int, descending bool) (values *Tensor[T], indices *Tensor[int64], err error) {
	return t.Sort(dim, descending)
}

// sortRecorded builds the values graph node and hands back the indices.
func (t *Tensor[T]) sortRecorded(name string, d, k int, descending bool) (*Tensor[T], *Tensor[int64], error) {
	var idx *Tensor[int64]
	values, err := record(name, []*Tensor[T]{t},
		func() (*Tensor[T], error) {
			v, ix := sortForward(t, k, d, descending)
			idx = ix
			return v, nil
		},
		func(g, _ *Tensor[T]) ([]*Tensor[T], error) {
			return []*Tensor[T]{scatterByIndices(g, idx, t.impl.sizes, d)}, nil
		})
	if err != nil {
		return nil, nil, err
	}
	return values, idx, nil
}

// sortForward sorts every lane along dim d, keeping the first k positions.
func sortForward[T DType](t *Tensor[T], k, d int, descending bool) (*Tensor[T], *Tensor[int64]) {
	sizes := t.impl.sizes
	laneLen := sizes[d]
	outSizes := append([]int(nil), sizes...)
	outSizes[d] = k
	inBases := laneBases(t.impl.offset, sizes, t.impl.strides, d)
	outStrides := contigStrides(outSizes)
	outBases := laneBases(0, outSizes, outStrides, d)
	sd, osd := t.impl.strides[d], outStrides[d]
	data := make([]T, product(outSizes))
	ix := make([]int64, product(outSizes))
	for lane, base := range inBases {
		vals := make([]T, laneLen)
		for j := range laneLen {
			vals[j] = t.impl.data[base+j*sd]
		}
		for j, src := range sortedLane(vals, descending, k) {
			data[outBases[lane]+j*osd] = vals[src]
			ix[outBases[lane]+j*osd] = int64(src)
		}
	}
	values := &Tensor[T]{impl: &tensorImpl[T]{data: data}}
	_ = values.impl.setSizesAndStrides(outSizes, nil)
	indices := &Tensor[int64]{impl: &tensorImpl[int64]{data: ix}}
	_ = indices.impl.setSizesAndStrides(outSizes, nil)
	return values, indices
}

// sortedLane returns the first k positions of vals in the requested order.
// Ties keep their original order (stable sort).
func sortedLane[T DType](vals []T, descending bool, k int) []int {
	order := make([]int, len(vals))
	for i := range order {
		order[i] = i
	}
	if descending {
		sort.SliceStable(order, func(a, b int) bool {
			return gtAny(any(vals[order[a]]), any(vals[order[b]]))
		})
	} else {
		sort.SliceStable(order, func(a, b int) bool {
			return ltAny(any(vals[order[a]]), any(vals[order[b]]))
		})
	}
	return order[:k]
}

// scatterByIndices writes each gradient element back to its source position
// along dim d (inverse of a sort permutation).
func scatterByIndices[T DType](g *Tensor[T], idx *Tensor[int64], inSizes []int, d int) *Tensor[T] {
	outStrides := contigStrides(inSizes)
	outBases := laneBases(0, inSizes, outStrides, d)
	idxStrides := contigStrides(idx.impl.sizes)
	idxBases := laneBases(0, idx.impl.sizes, idxStrides, d)
	outLen := idx.impl.sizes[d]
	gg := g.contiguousInto()
	sd := outStrides[d]
	isd := idxStrides[d]
	add := arith[T]().add
	data := make([]T, product(inSizes))
	for lane := range outBases {
		for j := range outLen {
			pos := int(idx.impl.data[idxBases[lane]+j*isd])
			off := outBases[lane] + pos*sd
			data[off] = add(data[off], gg.impl.data[gg.impl.offset+idxBases[lane]+j*isd])
		}
	}
	out := &Tensor[T]{impl: &tensorImpl[T]{data: data}}
	_ = out.impl.setSizesAndStrides(inSizes, nil)
	return out
}

// laneBases returns the storage offsets of each lane's dim-d element 0,
// enumerating the other dims in row-major order.
func laneBases(offset int, sizes, strides []int, d int) []int {
	laneLen := sizes[d]
	if laneLen == 0 {
		return nil
	}
	lanes := product(sizes) / laneLen
	bases := make([]int, 0, lanes)
	idx := make([]int, len(sizes))
	for range lanes {
		off := offset
		for i := range sizes {
			off += idx[i] * strides[i]
		}
		bases = append(bases, off)
		for i := len(sizes) - 1; i >= 0; i-- {
			if i == d {
				continue
			}
			idx[i]++
			if idx[i] < sizes[i] {
				break
			}
			idx[i] = 0
		}
	}
	return bases
}
