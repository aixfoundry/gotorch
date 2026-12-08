package gotorch

import (
	"fmt"
	"slices"
)

// IndexAdd adds source slices into x at index positions along dim
// (aten::index_add). index is 1-D, source matches x except dim sized
// len(index). Backward: x's gradient is the scatter-add of g (repeated
// indices accumulate); source's gradient is g itself (same shape).
func IndexAdd[T DType](x *Tensor[T], dim int, indices *Tensor[int64], source *Tensor[T]) (*Tensor[T], error) {
	d, _, indT, err := scatterDims("index_add", x, dim, indices, source)
	if err != nil {
		return nil, err
	}
	ind := indexInts(indT)
	xs := x.impl.sizes
	n := len(xs)
	return record("IndexAdd", []*Tensor[T]{x, source},
		func() (*Tensor[T], error) { return scatterInto(x.Clone(), d, ind, source, n, true), nil },
		func(g, _ *Tensor[T]) ([]*Tensor[T], error) {
			// out[i]=x[i] 处处成立（ind 行只是加了 source）：dx=g 恒等；
			// dsrc = g 沿 dim 的 index_select（derivatives.yaml index_add:
			// self: grad, source: grad.index_select(dim, index)）。
			gs := indexSelectForward(g.contiguousInto(), d, ind, source.impl.sizes)
			return []*Tensor[T]{g.Clone(), gs}, nil
		})
}

// IndexAdd is the method form of IndexAdd.
func (x *Tensor[T]) IndexAdd(dim int, indices *Tensor[int64], source *Tensor[T]) (*Tensor[T], error) {
	return IndexAdd(x, dim, indices, source)
}

// Scatter writes src values into index positions of x along dim, keeping x
// elsewhere (aten::scatter.src). Backward: src's gradient gathers g at its
// written positions — with repeated indices the LAST write wins in the
// forward, so only that write receives its gradient (a deterministic choice;
// torch documents scatter's duplicated-index backward as nondeterministic);
// x's gradient is g at the untouched positions.
func Scatter[T DType](x *Tensor[T], dim int, index *Tensor[int64], src *Tensor[T]) (*Tensor[T], error) {
	d, _, indT, err := scatterDims("scatter", x, dim, index, src)
	if err != nil {
		return nil, err
	}
	ind := indexInts(indT)
	xs := x.impl.sizes
	n := len(xs)
	return record("Scatter", []*Tensor[T]{x, src},
		func() (*Tensor[T], error) { return scatterInto(x.Clone(), d, ind, src, n, false), nil },
		func(g, _ *Tensor[T]) ([]*Tensor[T], error) {
			last := scatterLastWrite(g, d, ind, src, n)
			gx := &Tensor[T]{impl: contigImpl(make([]T, product(xs)), xs)}
			gc := g.contiguousInto()
			for i, lv := range last {
				if lv < 0 {
					gx.impl.data[i] = gc.impl.data[i]
				}
			}
			gs := &Tensor[T]{impl: contigImpl(make([]T, src.impl.numel), src.impl.sizes)}
			for i, lv := range last {
				if lv >= 0 {
					gs.impl.data[lv] = gc.impl.data[i]
				}
			}
			return []*Tensor[T]{gx, gs}, nil
		})
}

// Scatter is the method form of Scatter.
func (x *Tensor[T]) Scatter(dim int, index *Tensor[int64], src *Tensor[T]) (*Tensor[T], error) {
	return Scatter(x, dim, index, src)
}

// ScatterAdd adds src values into x at index positions along dim
// (aten::scatter_add). Backward: both gradients gather g at the index
// positions — duplicates accumulate in forward and backward alike, so the
// aggregation is deterministic.
func ScatterAdd[T DType](x *Tensor[T], dim int, index *Tensor[int64], src *Tensor[T]) (*Tensor[T], error) {
	d, _, indT, err := scatterDims("scatter_add", x, dim, index, src)
	if err != nil {
		return nil, err
	}
	ind := indexInts(indT)
	n := len(x.impl.sizes)
	return record("ScatterAdd", []*Tensor[T]{x, src},
		func() (*Tensor[T], error) { return scatterInto(x.Clone(), d, ind, src, n, true), nil },
		func(g, _ *Tensor[T]) ([]*Tensor[T], error) {
			// out[non-ind]+=x、out[ind]+=src：x 的梯度恒等（未覆盖位置照样
			// 传递）；src 位置 (k,j) 读 g[ind[k],j]（沿 d 的 gather，dup 聚
			// 合与 forward 对称、确定）。
			gs := indexSelectForward(g.contiguousInto(), d, ind, src.impl.sizes)
			return []*Tensor[T]{g.Clone(), gs}, nil
		})
}

// ScatterAdd is the method form of ScatterAdd.
func (x *Tensor[T]) ScatterAdd(dim int, index *Tensor[int64], src *Tensor[T]) (*Tensor[T], error) {
	return ScatterAdd(x, dim, index, src)
}

// scatterDims validates x/dim/src for the scatter family: index must be 1-D
// with in-range values and src must be x's shape with dim sized len(index).
// Returns the normalized dim, the required src shape and the raw index.
func scatterDims[T DType](name string, x *Tensor[T], dim int, indices *Tensor[int64], src *Tensor[T]) (int, []int, *Tensor[int64], error) {
	n := len(x.impl.sizes)
	d := normDim(dim, n)
	if d < 0 {
		return 0, nil, nil, fmt.Errorf("%w: %s dim %d of rank %d", ErrDimInvalid, name, dim, n)
	}
	if len(indices.impl.sizes) != 1 {
		return 0, nil, nil, fmt.Errorf("%w: %s index rank %d", ErrShapeMismatch, name, len(indices.impl.sizes))
	}
	size := x.impl.sizes[d]
	for _, iv := range indexInts(indices) {
		if iv < 0 || int(iv) >= size {
			return 0, nil, nil, fmt.Errorf("%w: %s index %d out of range %d", ErrDimInvalid, name, iv, size)
		}
	}
	srcSizes := append([]int(nil), x.impl.sizes...)
	srcSizes[d] = indices.impl.sizes[0]
	if !slices.Equal(src.impl.sizes, srcSizes) {
		return 0, nil, nil, fmt.Errorf("%w: %s src %v, want %v", ErrShapeMismatch, name, src.impl.sizes, srcSizes)
	}
	return d, srcSizes, indices, nil
}

// scatterInto computes Scatter/ScatterAdd/IndexAdd's forward: starting from
// x's clone, write (add=false) or add (add=true) src values at the indexed
// positions along d.
func scatterInto[T DType](out *Tensor[T], d int, ind []int64, src *Tensor[T], n int, add bool) *Tensor[T] {
	op := arith[T]().add
	s := src.contiguousInto()
	idx := make([]int, n)
	for v := range s.iterSeq() {
		off := 0
		mul := 1
		for i := n - 1; i >= 0; i-- {
			di := idx[i]
			if i == d {
				di = int(ind[idx[i]])
			}
			off += di * mul
			mul *= out.impl.sizes[i]
		}
		if add {
			out.impl.data[off] = op(out.impl.data[off], v)
		} else {
			out.impl.data[off] = v
		}
		increment(idx, s.impl.sizes)
	}
	return out
}

// scatterLastWrite records, for every output position, the src logical flat
// coordinate that wrote it last (-1 when untouched by scatter).
func scatterLastWrite[T DType](out *Tensor[T], d int, ind []int64, src *Tensor[T], n int) []int {
	last := make([]int, product(out.impl.sizes))
	for i := range last {
		last[i] = -1
	}
	s := src.contiguousInto()
	idx := make([]int, n)
	flat := 0
	for range s.impl.numel {
		off := 0
		mul := 1
		for i := n - 1; i >= 0; i-- {
			di := idx[i]
			if i == d {
				di = int(ind[idx[i]])
			}
			off += di * mul
			mul *= out.impl.sizes[i]
		}
		last[off] = flat
		increment(idx, s.impl.sizes)
		flat++
	}
	return last
}

// gatherAtDim scatter-adds g into a zero tensor of sizes, replacing the d
// coordinate by ind (gather backward for scatter-add style ops).
func gatherAtDim[T DType](g *Tensor[T], d int, ind []int64, sizes []int, n int) *Tensor[T] {
	out := &Tensor[T]{impl: contigImpl(make([]T, product(sizes)), sizes)}
	gc := g.contiguousInto()
	add := arith[T]().add
	idx := make([]int, n)
	for v := range gc.iterSeq() {
		off := 0
		mul := 1
		for i := n - 1; i >= 0; i-- {
			di := idx[i]
			if i == d {
				di = int(ind[idx[i]])
			}
			off += di * mul
			mul *= sizes[i]
		}
		out.impl.data[off] = add(out.impl.data[off], v)
		increment(idx, gc.impl.sizes)
	}
	return out
}

// contigImpl wraps data as a contiguous impl of sizes.
func contigImpl[T DType](data []T, sizes []int) *tensorImpl[T] {
	res := &tensorImpl[T]{data: data}
	_ = res.setSizesAndStrides(sizes, nil)
	return res
}
