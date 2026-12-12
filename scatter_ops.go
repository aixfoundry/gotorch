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
	xs := x.Impl.Sizes
	n := len(xs)
	return record("IndexAdd", []*Tensor[T]{x, source},
		func() (*Tensor[T], error) { return scatterInto(x.Clone(), d, ind, source, n, true), nil },
		func(g, _ *Tensor[T]) ([]*Tensor[T], error) {
			// out[i]=x[i] 处处成立（ind 行只是加了 source）：dx=g 恒等；
			// dsrc = g 沿 dim 的 index_select（derivatives.yaml index_add:
			// self: grad, source: grad.index_select(dim, index)）。
			gs := indexSelectForward(g.ContiguousInto(), d, ind, source.Impl.Sizes)
			return []*Tensor[T]{g.Clone(), gs}, nil
		},
		// jvp：out 切线 = tx + ind 位散射 ts（同算子作用于切线，散射累加）。
		func(ins, tans []*Tensor[T], o *Tensor[T]) (*Tensor[T], error) {
			tx, ts := tans[0], tans[1]
			if tx == nil {
				z, zerr := Zeros[T](x.Impl.Sizes...)
				if zerr != nil {
					return nil, zerr
				}
				return scatterInto(z, d, ind, ts, n, true), nil
			}
			if ts == nil {
				return tx.Clone(), nil
			}
			return scatterInto(tx.Clone(), d, ind, ts, n, true), nil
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
	xs := x.Impl.Sizes
	n := len(xs)
	return record("Scatter", []*Tensor[T]{x, src},
		func() (*Tensor[T], error) { return scatterInto(x.Clone(), d, ind, src, n, false), nil },
		func(g, _ *Tensor[T]) ([]*Tensor[T], error) {
			last := scatterLastWrite(g, d, ind, src, n)
			gx := &Tensor[T]{Impl: contigImpl(make([]T, product(xs)), xs)}
			gc := g.ContiguousInto()
			for i, lv := range last {
				if lv < 0 {
					gx.Impl.Data[i] = gc.Impl.Data[i]
				}
			}
			gs := &Tensor[T]{Impl: contigImpl(make([]T, src.Impl.Numel), src.Impl.Sizes)}
			for i, lv := range last {
				if lv >= 0 {
					gs.Impl.Data[lv] = gc.Impl.Data[i]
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
	n := len(x.Impl.Sizes)
	return record("ScatterAdd", []*Tensor[T]{x, src},
		func() (*Tensor[T], error) { return scatterInto(x.Clone(), d, ind, src, n, true), nil },
		func(g, _ *Tensor[T]) ([]*Tensor[T], error) {
			// out[non-ind]+=x、out[ind]+=src：x 的梯度恒等（未覆盖位置照样
			// 传递）；src 位置 (k,j) 读 g[ind[k],j]（沿 d 的 gather，dup 聚
			// 合与 forward 对称、确定）。
			gs := indexSelectForward(g.ContiguousInto(), d, ind, src.Impl.Sizes)
			return []*Tensor[T]{g.Clone(), gs}, nil
		},
		// jvp：out 切线 = tx + ind 位散射 ts（同算子作用于切线）。
		func(ins, tans []*Tensor[T], o *Tensor[T]) (*Tensor[T], error) {
			tx, ts := tans[0], tans[1]
			if tx == nil {
				z, zerr := Zeros[T](x.Impl.Sizes...)
				if zerr != nil {
					return nil, zerr
				}
				return scatterInto(z, d, ind, ts, n, true), nil
			}
			if ts == nil {
				return tx.Clone(), nil
			}
			return scatterInto(tx.Clone(), d, ind, ts, n, true), nil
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
	n := len(x.Impl.Sizes)
	d := normDim(dim, n)
	if d < 0 {
		return 0, nil, nil, fmt.Errorf("%w: %s dim %d of rank %d", ErrDimInvalid, name, dim, n)
	}
	if len(indices.Impl.Sizes) != 1 {
		return 0, nil, nil, fmt.Errorf("%w: %s index rank %d", ErrShapeMismatch, name, len(indices.Impl.Sizes))
	}
	size := x.Impl.Sizes[d]
	for _, iv := range indexInts(indices) {
		if iv < 0 || int(iv) >= size {
			return 0, nil, nil, fmt.Errorf("%w: %s index %d out of range %d", ErrDimInvalid, name, iv, size)
		}
	}
	srcSizes := append([]int(nil), x.Impl.Sizes...)
	srcSizes[d] = indices.Impl.Sizes[0]
	if !slices.Equal(src.Impl.Sizes, srcSizes) {
		return 0, nil, nil, fmt.Errorf("%w: %s src %v, want %v", ErrShapeMismatch, name, src.Impl.Sizes, srcSizes)
	}
	return d, srcSizes, indices, nil
}

// scatterInto computes Scatter/ScatterAdd/IndexAdd's forward: starting from
// x's clone, write (add=false) or add (add=true) src values at the indexed
// positions along d.
func scatterInto[T DType](out *Tensor[T], d int, ind []int64, src *Tensor[T], n int, add bool) *Tensor[T] {
	op := arith[T]().add
	s := src.ContiguousInto()
	idx := make([]int, n)
	for v := range s.IterSeq() {
		off := 0
		mul := 1
		for i := n - 1; i >= 0; i-- {
			di := idx[i]
			if i == d {
				di = int(ind[idx[i]])
			}
			off += di * mul
			mul *= out.Impl.Sizes[i]
		}
		if add {
			out.Impl.Data[off] = op(out.Impl.Data[off], v)
		} else {
			out.Impl.Data[off] = v
		}
		increment(idx, s.Impl.Sizes)
	}
	return out
}

// scatterLastWrite records, for every output position, the src logical flat
// coordinate that wrote it last (-1 when untouched by scatter).
func scatterLastWrite[T DType](out *Tensor[T], d int, ind []int64, src *Tensor[T], n int) []int {
	last := make([]int, product(out.Impl.Sizes))
	for i := range last {
		last[i] = -1
	}
	s := src.ContiguousInto()
	idx := make([]int, n)
	flat := 0
	for range s.Impl.Numel {
		off := 0
		mul := 1
		for i := n - 1; i >= 0; i-- {
			di := idx[i]
			if i == d {
				di = int(ind[idx[i]])
			}
			off += di * mul
			mul *= out.Impl.Sizes[i]
		}
		last[off] = flat
		increment(idx, s.Impl.Sizes)
		flat++
	}
	return last
}

// ScatterReduce combines src values into x at index positions along dim
// with sum/prod/min/max/mean (aten::scatter_reduce, torch's two=... alias).
// include_self=false starts each target from the neutral element instead of
// x's value. Pins from torch 2.12.1 probes:
//   - sum inc=false: target = sum(src@idx), x untouched elsewhere
//   - mean inc=true:  counts self once, plus one per src slot (dup [1,2,3]
//     onto [10] -> (10+1+2+3)/4); inc=false counts src slots only
//   - min/max: same fold with include_self deciding the seed
//   - inc=false targets untouched by any index keep x's value (and gradient)
//
// Differentiable: x's gradient passes through untouched positions for
// sum/mean and reaches the extrema for min/max; src's gradient gathers g at
// the indexed positions, split per the reduce (sum: identity; mean: 1/count;
// prod inc=true: out/src quotient, inc=false: out/src product rule over the
// other writes; min/max: gradient to the winning value only, ties split
// evenly — matching torch's scatter_reduce backward probes).
func ScatterReduce[T DType](x *Tensor[T], dim int, index *Tensor[int64], src *Tensor[T], reduce string, includeSelf bool) (*Tensor[T], error) {
	n := len(x.Impl.Sizes)
	d := normDim(dim, n)
	if d < 0 {
		return nil, fmt.Errorf("%w: scatter_reduce dim %d of rank %d", ErrDimInvalid, dim, n)
	}
	switch reduce {
	case "sum", "prod", "min", "max", "mean":
	default:
		return nil, fmt.Errorf("%w: reduce argument must be either sum, prod, mean, amax or amin, got %s", ErrDimInvalid, reduce)
	}
	// torch allows N-D index matching x's rank with dim sized per lane; src
	// matches index's shape exactly.
	if !slices.Equal(index.Impl.Sizes, src.Impl.Sizes) {
		return nil, fmt.Errorf("%w: scatter_reduce src %v, want index shape %v", ErrShapeMismatch, src.Impl.Sizes, index.Impl.Sizes)
	}
	if len(index.Impl.Sizes) != n {
		return nil, fmt.Errorf("%w: scatter_reduce index rank %d, want %d", ErrShapeMismatch, len(index.Impl.Sizes), n)
	}
	for i := range n {
		if i != d && index.Impl.Sizes[i] != x.Impl.Sizes[i] {
			return nil, fmt.Errorf("%w: scatter_reduce index %v vs x %v", ErrShapeMismatch, index.Impl.Sizes, x.Impl.Sizes)
		}
	}
	size := x.Impl.Sizes[d]
	for _, iv := range indexInts(index) {
		if iv < 0 || int(iv) >= size {
			return nil, fmt.Errorf("%w: scatter_reduce index %d out of bounds for dimension %d with size %d", ErrDimInvalid, iv, d, size)
		}
	}
	ind := indexInts(index)
	return record("ScatterReduce", []*Tensor[T]{x, src},
		func() (*Tensor[T], error) {
			return scatterReduceForward(x.Clone(), d, ind, src, n, reduce, includeSelf), nil
		},
		func(g, _ *Tensor[T]) ([]*Tensor[T], error) {
			return scatterReduceBackward(g, x, src, d, ind, n, reduce, includeSelf)
		})
}

// ScatterReduce is the method form of ScatterReduce.
func (x *Tensor[T]) ScatterReduce(dim int, index *Tensor[int64], src *Tensor[T], reduce string, includeSelf bool) (*Tensor[T], error) {
	return ScatterReduce(x, dim, index, src, reduce, includeSelf)
}

// scatterNeutral returns the include_self=false seed for each reduce.
func scatterNeutral[T DType](reduce string) T {
	if reduce == "prod" {
		return oneTyped[T]()
	}
	return zeroTyped[T]() // sum/mean; min/max fold over src values only
}

// scatterReduceForward folds src into x's clone along d (x is the input
// whose clone out is; self values are read from out before folding).
func scatterReduceForward[T DType](out *Tensor[T], d int, ind []int64, src *Tensor[T], n int, reduce string, includeSelf bool) *Tensor[T] {
	// Accumulate per target position, then fold once so inc=false neutral
	// starts are exact.
	type slot struct {
		self T
		vals []T
	}
	add, mul := arith[T]().add, arith[T]().mul
	acc := map[int]*slot{}
	s := src.ContiguousInto()
	idx := make([]int, n)
	flat := 0
	for v := range s.IterSeq() {
		off := 0
		m := 1
		for i := n - 1; i >= 0; i-- {
			di := idx[i]
			if i == d {
				// N-D index values are read in the src element's row-major
				// position (ind[flat]); for 1-D ind flat == the d coordinate.
				di = int(ind[flat])
			}
			off += di * m
			m *= out.Impl.Sizes[i]
		}
		sl := acc[off]
		if sl == nil {
			sl = &slot{self: out.Impl.Data[off]}
			acc[off] = sl
		}
		sl.vals = append(sl.vals, v)
		increment(idx, s.Impl.Sizes)
		flat++
	}
	for off, sl := range acc {
		seed := sl.self
		if !includeSelf {
			seed = scatterNeutral[T](reduce)
		}
		out.Impl.Data[off] = foldReduce(seed, sl.vals, reduce, add, mul, includeSelf)
	}
	return out
}

// foldReduce folds seed plus src values per the reduce. seed is self when
// include_self, else the neutral element (prod: 1, sum/mean: 0; min/max
// pass self anyway so ties and NaN keep torch's preference order).
func foldReduce[T DType](seed T, vals []T, reduce string, add, mul func(T, T) T, includeSelf bool) T {
	cmp := func(a, b T, wantMax bool) T {
		if isNaNAny(any(a)) {
			return a
		}
		if isNaNAny(any(b)) {
			return b
		}
		if wantMax {
			if gtAny(any(b), any(a)) {
				return b
			}
			return a
		}
		if ltAny(any(b), any(a)) {
			return b
		}
		return a
	}
	switch reduce {
	case "min", "max":
		acc := vals[0]
		if includeSelf {
			acc = cmp(seed, vals[0], reduce == "max")
		}
		for _, v := range vals[1:] {
			acc = cmp(acc, v, reduce == "max")
		}
		return acc
	case "prod":
		acc := seed
		for _, v := range vals {
			acc = mul(acc, v)
		}
		return acc
	case "mean":
		acc := vals[0]
		for _, v := range vals[1:] {
			acc = add(acc, v)
		}
		if includeSelf {
			acc = add(acc, seed)
			return divScalar[T](len(vals) + 1)(acc)
		}
		return divScalar[T](len(vals))(acc)
	default: // sum
		acc := seed
		for _, v := range vals {
			acc = add(acc, v)
		}
		return acc
	}
}

// scatterReduceBackward distributes g to x and src per the reduce. Pins
// from torch 2.12.1 autograd probes:
//   - sum: dx = g at untouched (inc=true) else 0; dsrc = g[idx]
//   - mean: each contributor (self per flag + every src slot) gets g/count
//   - prod inc=true: d(src_i)=g*out/src_i, d(self)=g*out/self (out/self is
//     the product of the other factors); inc=false: d(src_i)=g*product(others)
//   - min/max: everything except the winning value gets zero; a winner
//     strictly better than self takes all of g, self wins otherwise
//     (torch probes: [5,1,2,1]->amin dsrc=[1,1,0]; NaN src wins min)
func scatterReduceBackward[T DType](g *Tensor[T], x, src *Tensor[T], d int, ind []int64, n int, reduce string, includeSelf bool) ([]*Tensor[T], error) {
	s := src.ContiguousInto()
	groups := map[int][]int{} // target position (x flat) -> src flat coords
	order := []int{}          // target positions in first-touch order
	idx := make([]int, n)
	for flat := range s.Impl.Numel {
		off := 0
		m := 1
		for i := n - 1; i >= 0; i-- {
			di := idx[i]
			if i == d {
				di = int(ind[flat])
			}
			off += di * m
			m *= x.Impl.Sizes[i]
		}
		if groups[off] == nil {
			order = append(order, off)
		}
		groups[off] = append(groups[off], flat)
		increment(idx, s.Impl.Sizes)
	}
	gc := g.ContiguousInto()
	xc := x.ContiguousInto()
	// x's gradient starts from g (identity for untouched positions; indexed
	// positions overwrite per the reduce below).
	gx := make([]T, product(x.Impl.Sizes))
	copy(gx, gc.Impl.Data[gc.Impl.Offset:])
	gs := make([]T, s.Impl.Numel)
	op := arith[T]()
	add := op.add
	for _, off := range order {
		grp := groups[off]
		gout := gc.Impl.Data[gc.Impl.Offset+off]
		switch reduce {
		case "sum":
			for _, c := range grp {
				gs[c] = add(gs[c], gout)
			}
			if !includeSelf {
				gx[off] = zeroTyped[T]()
			}
		case "mean":
			// torch pin: every contributor (self per flag + each src slot)
			// divides the same count; inc=false has no self term.
			count := len(grp)
			if includeSelf {
				count++
			}
			if !includeSelf {
				gx[off] = zeroTyped[T]()
			} else {
				gx[off] = divScalar[T](count)(gout)
			}
			for _, c := range grp {
				gs[c] = add(gs[c], divScalar[T](count)(gout))
			}
		case "prod":
			prod := oneTyped[T]()
			if includeSelf {
				prod = xc.Impl.Data[off]
			}
			for _, c := range grp {
				prod = op.mul(prod, s.Impl.Data[c])
			}
			if includeSelf {
				// d(self) = g*out/self (out/self = product of src factors)
				gx[off] = op.mul(gout, op.div(prod, xc.Impl.Data[off]))
			} else {
				gx[off] = zeroTyped[T]()
			}
			for _, c := range grp {
				// d(src_i) = g*out/src_i — identical rule with self folded in
				// or out (inc=false: out/src_i = product of the others).
				gs[c] = add(gs[c], op.mul(gout, op.div(prod, s.Impl.Data[c])))
			}
		case "min", "max":
			gx[off] = zeroTyped[T]()
			best := -2 // -2 none, -1 self, else src flat
			var bv T
			if includeSelf {
				best, bv = -1, xc.Impl.Data[off]
			}
			for _, c := range grp {
				v := s.Impl.Data[c]
				if best == -2 || isNaNAny(any(v)) ||
					(reduce == "max" && gtAny(any(v), any(bv))) ||
					(reduce == "min" && ltAny(any(v), any(bv))) {
					best, bv = c, v
				}
			}
			if best == -1 {
				gx[off] = gout
			} else if best >= 0 {
				gs[best] = add(gs[best], gout)
			}
		}
	}
	return []*Tensor[T]{&Tensor[T]{Impl: contigImpl(gx, x.Impl.Sizes)}, &Tensor[T]{Impl: contigImpl(gs, s.Impl.Sizes)}}, nil
}

// gatherAtDim scatter-adds g into a zero tensor of sizes, replacing the d
// coordinate by ind (gather backward for scatter-add style ops).
func gatherAtDim[T DType](g *Tensor[T], d int, ind []int64, sizes []int, n int) *Tensor[T] {
	out := &Tensor[T]{Impl: contigImpl(make([]T, product(sizes)), sizes)}
	gc := g.ContiguousInto()
	add := arith[T]().add
	idx := make([]int, n)
	for v := range gc.IterSeq() {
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
		out.Impl.Data[off] = add(out.Impl.Data[off], v)
		increment(idx, gc.Impl.Sizes)
	}
	return out
}

// contigImpl wraps data as a contiguous impl of sizes.
func contigImpl[T DType](data []T, sizes []int) *TensorImpl[T] {
	res := &TensorImpl[T]{Data: data}
	_ = res.SetSizesAndStrides(sizes, nil)
	return res
}

// --- scatter_reduce_.two（base ScatterReduce=scatter_reduce.two 已实现，
// 本壳补 in-place；返回 self）---

// ScatterReduceInplace folds src into t at index positions along dim in
// place (aten::scatter_reduce_.two).
func ScatterReduceInplace[T DType](t *Tensor[T], dim int, index *Tensor[int64], src *Tensor[T], reduce string, includeSelf bool) (*Tensor[T], error) {
	if err := inplaceGuard("scatter_reduce_", t); err != nil {
		return nil, err
	}
	out, err := t.ScatterReduce(dim, index, src, reduce, includeSelf)
	if err != nil {
		return nil, err
	}
	inplaceCopy(t, out)
	return t, nil
}

// ScatterReduceInplace is the method form of ScatterReduceInplace.
func (t *Tensor[T]) ScatterReduceInplace(dim int, index *Tensor[int64], src *Tensor[T], reduce string, includeSelf bool) (*Tensor[T], error) {
	return ScatterReduceInplace(t, dim, index, src, reduce, includeSelf)
}
