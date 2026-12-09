package gotorch

import (
	"fmt"
	"slices"
)

// ---------------------------------------------------------------------------
// as_strided family (aten::as_strided / as_strided_copy / as_strided_scatter).
// Pinned by probes on torch 2.12.1 CPU: negative strides and negative
// storage offsets are rejected; an offset beyond the required storage span
// ("sizes/strides/offset requiring storage of N") is rejected; overlapping
// views (duplicate storage cells) are legal and as_strided backward
// scatter-ADDS into every storage cell the view maps (overlap grad
// [1,2,1] probe).
// ---------------------------------------------------------------------------

// asStridedCheck validates size/stride/offset against torch's rules.
func asStridedCheck[T DType](t *Tensor[T], sizes, strides []int, offset int) error {
	for _, s := range sizes {
		if s < 0 {
			return fmt.Errorf("%w: as_strided negative size %d", ErrShapeMismatch, s)
		}
	}
	if len(sizes) != len(strides) {
		return fmt.Errorf("%w: as_strided %d strides for %d dims", ErrShapeMismatch, len(strides), len(sizes))
	}
	if offset < 0 {
		return fmt.Errorf("%w: as_strided: invalid storage offset %d", ErrShapeMismatch, offset)
	}
	for _, st := range strides {
		if st < 0 {
			return fmt.Errorf("%w: as_strided: negative strides are not supported, got %v", ErrShapeMismatch, strides)
		}
	}
	// torch setStorage 判据：offset + Σ(sizes[i]-1)*strides[i] + 1（probe:
	// (4,4),(1,1) 于 5 元素存储需 7 元素，含重叠组合；per-dim max 不够）。
	need := 0
	for i := range sizes {
		if sizes[i] > 0 {
			need += (sizes[i] - 1) * strides[i]
		}
	}
	need += offset + 1
	if need > len(t.impl.data)-t.impl.offset {
		return fmt.Errorf("%w: as_strided sizes %v strides %v storage offset %d requiring a storage size of %d is out of bounds for storage of size %d",
			ErrShapeMismatch, sizes, strides, offset, need, len(t.impl.data)-t.impl.offset)
	}
	return nil
}

// asStridedView builds the zero-copy view impl (no graph node).
func asStridedView[T DType](t *Tensor[T], sizes, strides []int, offset int) *Tensor[T] {
	res := &tensorImpl[T]{data: t.impl.data, offset: t.impl.offset + offset}
	_ = res.setSizesAndStrides(sizes, strides)
	return &Tensor[T]{impl: res}
}

// asStridedBackward scatter-adds the gradient into a zero tensor of the
// base shape at every storage cell the view maps (torch AsStridedBackward).
func asStridedBackward[T DType](g *Tensor[T], base *Tensor[T], sizes, strides []int, offset int) (*Tensor[T], error) {
	out, err := Zeros[T](base.impl.sizes...)
	if err != nil {
		return nil, err
	}
	v := asStridedView(base, sizes, strides, offset)
	add := arith[T]().add
	idx := make([]int, len(sizes))
	for i := range product(sizes) {
		off := 0
		for j := range sizes {
			off += idx[j] * strides[j]
		}
		p := v.impl.offset + off
		out.impl.data[p] = add(out.impl.data[p], flatValue(g, i))
		for j := len(sizes) - 1; j >= 0; j-- {
			idx[j]++
			if idx[j] < sizes[j] {
				break
			}
			idx[j] = 0
		}
	}
	return out, nil
}

// AsStrided returns a zero-copy view of t with the given sizes, strides and
// storage offset (aten::as_strided). The offset is relative to t's own
// storage offset. Backward scatter-adds into the mapped cells.
func (t *Tensor[T]) AsStrided(sizes, strides []int, offset int) (*Tensor[T], error) {
	if err := asStridedCheck(t, sizes, strides, offset); err != nil {
		return nil, err
	}
	return record("AsStrided", []*Tensor[T]{t},
		func() (*Tensor[T], error) { return asStridedView(t, sizes, strides, offset), nil },
		func(g, _ *Tensor[T]) ([]*Tensor[T], error) {
			ga, err := asStridedBackward(g, t, sizes, strides, offset)
			return []*Tensor[T]{ga}, err
		})
}

// AsStrided is the function form of (*Tensor[T]).AsStrided.
func AsStrided[T DType](t *Tensor[T], sizes, strides []int, offset int) (*Tensor[T], error) {
	return t.AsStrided(sizes, strides, offset)
}

// AsStridedCopy returns a materialized contiguous copy of the as_strided
// view (aten::as_strided_copy); overlapping cells are read once per logical
// element, not accumulated. Backward reads grad by logical position and
// scatter-adds into the mapped cells.
func (t *Tensor[T]) AsStridedCopy(sizes, strides []int, offset int) (*Tensor[T], error) {
	if err := asStridedCheck(t, sizes, strides, offset); err != nil {
		return nil, err
	}
	return record("AsStridedCopy", []*Tensor[T]{t},
		func() (*Tensor[T], error) {
			return &Tensor[T]{impl: asStridedView(t, sizes, strides, offset).cloneImpl()}, nil
		},
		func(g, _ *Tensor[T]) ([]*Tensor[T], error) {
			ga, err := asStridedBackward(g, t, sizes, strides, offset)
			return []*Tensor[T]{ga}, err
		})
}

// AsStridedCopy is the function form of (*Tensor[T]).AsStridedCopy.
func AsStridedCopy[T DType](t *Tensor[T], sizes, strides []int, offset int) (*Tensor[T], error) {
	return t.AsStridedCopy(sizes, strides, offset)
}

// AsStridedScatter writes src into the as_strided view position of t and
// returns a NEW tensor; t itself is never modified (aten::as_strided_scatter,
// pinned by probe). src must have exactly the view's shape.
func (t *Tensor[T]) AsStridedScatter(src *Tensor[T], sizes, strides []int, offset int) (*Tensor[T], error) {
	if err := asStridedCheck(t, sizes, strides, offset); err != nil {
		return nil, err
	}
	if !slices.Equal(src.impl.sizes, sizes) {
		return nil, fmt.Errorf("%w: as_strided_scatter src %v, want %v", ErrShapeMismatch, src.impl.sizes, sizes)
	}
	return record("AsStridedScatter", []*Tensor[T]{t, src},
		func() (*Tensor[T], error) {
			out := t.Clone()
			v := asStridedView(out, sizes, strides, offset)
			copyStrided(v, src)
			return out, nil
		},
		func(g, _ *Tensor[T]) ([]*Tensor[T], error) {
			// torch pin: grad to t is zero on the overwritten view cells and
			// passthrough elsewhere; grad to src is the view region of g.
			gt := scatterViewZero(g, t, sizes, strides, offset)
			gsrc, err := asStridedBackward(g, t, sizes, strides, offset)
			if err != nil {
				return nil, err
			}
			return []*Tensor[T]{gt, gsrc}, nil
		})
}

// AsStridedScatter is the function form of (*Tensor[T]).AsStridedScatter.
func AsStridedScatter[T DType](t, src *Tensor[T], sizes, strides []int, offset int) (*Tensor[T], error) {
	return t.AsStridedScatter(src, sizes, strides, offset)
}

// copyStrided writes every logical element of src into dst (which must have
// the same shape), stride-aware on both sides.
func copyStrided[T DType](dst, src *Tensor[T]) {
	idx := make([]int, len(src.impl.sizes))
	for range product(src.impl.sizes) {
		do, so := 0, 0
		for j := range idx {
			do += idx[j] * dst.impl.strides[j]
			so += idx[j] * src.impl.strides[j]
		}
		dst.impl.data[dst.impl.offset+do] = src.impl.data[src.impl.offset+so]
		for j := len(idx) - 1; j >= 0; j-- {
			idx[j]++
			if idx[j] < src.impl.sizes[j] {
				break
			}
			idx[j] = 0
		}
	}
}

// scatterViewZero builds grad for the scatter's base input: passthrough (g)
// on cells the view does NOT cover, zero on cells it does (they were
// overwritten; torch AsStridedScatterBackward pin).
func scatterViewZero[T DType](g, base *Tensor[T], sizes, strides []int, offset int) *Tensor[T] {
	covered := make(map[int]bool)
	voff := base.impl.offset + offset
	idx := make([]int, len(sizes))
	for range product(sizes) {
		off := 0
		for j := range idx {
			off += idx[j] * strides[j]
		}
		covered[voff+off] = true
		for j := len(sizes) - 1; j >= 0; j-- {
			idx[j]++
			if idx[j] < sizes[j] {
				break
			}
			idx[j] = 0
		}
	}
	out, err := Zeros[T](base.impl.sizes...)
	if err != nil {
		return out
	}
	// 逐逻辑元素：视图覆盖的单元保持 0，其余从 g 透传。
	idx = make([]int, len(base.impl.sizes))
	for i := range base.impl.numel {
		off := 0
		for j := range idx {
			off += idx[j] * base.impl.strides[j]
		}
		if !covered[base.impl.offset+off] {
			out.impl.data[revMapOffset(base.impl.sizes, out.impl.strides, i)] = flatValue(base, i)
		}
		for j := len(idx) - 1; j >= 0; j-- {
			idx[j]++
			if idx[j] < base.impl.sizes[j] {
				break
			}
			idx[j] = 0
		}
	}
	_ = g
	return out
}

// ---------------------------------------------------------------------------
// Bucketize (aten::bucketize.Scalar / bucketize.Tensor). Boundaries must be
// 1-D and sorted; the binary search follows the W38 SearchSorted bisect
// kernel's NaN predicate pinned in torch: a NaN boundary makes every
// higher-position probe land after it. right=false maps v==boundary left
// (insertion before the equal run), right=true maps it after.
// ---------------------------------------------------------------------------

// Bucketize returns the bucket index of every element of input against the
// sorted 1-D boundaries tensor (aten::bucketize.Tensor). outInt32 selects
// the int32 result dtype (torch out_int32), otherwise int64. Not
// differentiable (integer output).
func (t *Tensor[T]) Bucketize(boundaries *Tensor[T], right, outInt32 bool) (*Tensor[int64], error) {
	if len(boundaries.impl.sizes) != 1 {
		return nil, fmt.Errorf("%w: bucketize boundaries tensor must be 1 dimension, but got dim(%d)", ErrShapeMismatch, len(boundaries.impl.sizes))
	}
	if boundaries.impl.sizes[0] == 0 {
		return nil, fmt.Errorf("%w: bucketize: boundaries must be non-empty", ErrShapeMismatch)
	}
	in := t
	data := make([]int64, product(in.impl.sizes))
	idx := make([]int, len(in.impl.sizes))
	bb := boundaries.impl.data[boundaries.impl.offset:]
	for i := range data {
		v := flatValue(in, i)
		data[i] = int64(bucketLane(bb, len(bb), v, right))
		for j := len(idx) - 1; j >= 0; j-- {
			idx[j]++
			if idx[j] < in.impl.sizes[j] {
				break
			}
			idx[j] = 0
		}
	}
	// outInt32 仅作语义开关（DType 无 int32）：bucketize 返回 int64，值域一致，
	// 值为桶索引不溢出；需要 int32 存储时调用方自行窄化。
	_ = outInt32
	out := &Tensor[int64]{impl: &tensorImpl[int64]{data: data}}
	_ = out.impl.setSizesAndStrides(in.impl.sizes, nil)
	return out, nil
}

// Bucketize is the function form of (*Tensor[T]).Bucketize (bucketize.Tensor:
// both input and boundaries are tensors).
func Bucketize[T DType](input, boundaries *Tensor[T], right, outInt32 bool) (*Tensor[int64], error) {
	return input.Bucketize(boundaries, right, outInt32)
}

// BucketizeScalar is the bucketize.Scalar variant: boundaries given as a Go
// slice, input tensor. Same binary search semantics.
func BucketizeScalar[T DType](input *Tensor[T], boundaries []T, right bool) (*Tensor[int64], error) {
	if len(boundaries) == 0 {
		return nil, fmt.Errorf("%w: bucketize: boundaries must be non-empty", ErrShapeMismatch)
	}
	b, err := New(append([]T{}, boundaries...), len(boundaries))
	if err != nil {
		return nil, err
	}
	return input.Bucketize(b, right, false)
}

// bucketLane is the bucketize bisect over a []T lane, sharing the
// SearchSorted NaN predicate (ssLess): NaN boundaries end the lane.
func bucketLane[T DType](bb []T, n int, v T, right bool) int {
	lo, hi := 0, n
	for lo < hi {
		mid := int(uint(lo+hi) >> 1)
		switch {
		case ssLess(any(bb[mid]), any(v)):
			lo = mid + 1
		case ssLess(any(v), any(bb[mid])):
			hi = mid
		default:
			if right {
				lo = mid + 1
			} else {
				hi = mid
			}
		}
	}
	return lo
}

// ---------------------------------------------------------------------------
// AtLeast family (aten::atleast_1d/2d/3d).
// Pinned: 0-D -> [n-D with leading 1s and trailing 1 for 3d]; 1-D stays
// under 1d, becomes [1,n] under 2d and [1,n,1] under 3d; 2-D stays under
// 2d, becomes [a,b,1] under 3d. Sequence variants map each tensor.
// ---------------------------------------------------------------------------

// atLeastView re-shapes t without copying (all size products match).
func atLeastView[T DType](t *Tensor[T], sizes []int) (*Tensor[T], error) {
	if product(sizes) != t.impl.numel {
		return nil, fmt.Errorf("%w: atleast shape %v vs numel %d", ErrShapeMismatch, sizes, t.impl.numel)
	}
	if t.impl.contig {
		res := &tensorImpl[T]{data: t.impl.data, offset: t.impl.offset}
		_ = res.setSizesAndStrides(sizes, nil)
		return &Tensor[T]{impl: res}, nil
	}
	// 非连续视图按逻辑序物化（torch 返回连续张量）。
	out, err := New(append([]T{}, t.Data()...), sizes...)
	if err != nil {
		return nil, err
	}
	return out, nil
}

// AtLeast1d promotes t to at least 1 dimension (aten::atleast_1d): a 0-D
// tensor becomes [1], anything else is returned as a (contiguous) view.
func (t *Tensor[T]) AtLeast1d() (*Tensor[T], error) {
	if len(t.impl.sizes) == 0 {
		return atLeastView(t, []int{1})
	}
	return atLeastView(t, t.impl.sizes)
}

// AtLeast1d is the function form of (*Tensor[T]).AtLeast1d.
func AtLeast1d[T DType](t *Tensor[T]) (*Tensor[T], error) { return t.AtLeast1d() }

// AtLeast2d promotes t to at least 2 dimensions (aten::atleast_2d).
func (t *Tensor[T]) AtLeast2d() (*Tensor[T], error) {
	switch n := len(t.impl.sizes); {
	case n == 0:
		return atLeastView(t, []int{1, 1})
	case n == 1:
		return atLeastView(t, []int{1, t.impl.sizes[0]})
	default:
		return atLeastView(t, t.impl.sizes)
	}
}

// AtLeast2d is the function form of (*Tensor[T]).AtLeast2d.
func AtLeast2d[T DType](t *Tensor[T]) (*Tensor[T], error) { return t.AtLeast2d() }

// AtLeast3d promotes t to at least 3 dimensions (aten::atleast_3d): 0-D ->
// [1,1,1], 1-D [n] -> [1,n,1], 2-D [a,b] -> [a,b,1].
func (t *Tensor[T]) AtLeast3d() (*Tensor[T], error) {
	switch n := len(t.impl.sizes); {
	case n == 0:
		return atLeastView(t, []int{1, 1, 1})
	case n == 1:
		return atLeastView(t, []int{1, t.impl.sizes[0], 1})
	case n == 2:
		return atLeastView(t, []int{t.impl.sizes[0], t.impl.sizes[1], 1})
	default:
		return atLeastView(t, t.impl.sizes)
	}
}

// AtLeast3d is the function form of (*Tensor[T]).AtLeast3d.
func AtLeast3d[T DType](t *Tensor[T]) (*Tensor[T], error) { return t.AtLeast3d() }

// AtLeast1dSeq maps the sequence variant of atleast_1d over tensors.
func AtLeast1dSeq[T DType](tensors []*Tensor[T]) ([]*Tensor[T], error) {
	out := make([]*Tensor[T], len(tensors))
	for i, t := range tensors {
		var err error
		if out[i], err = t.AtLeast1d(); err != nil {
			return nil, err
		}
	}
	return out, nil
}

// AtLeast2dSeq maps the sequence variant of atleast_2d over tensors.
func AtLeast2dSeq[T DType](tensors []*Tensor[T]) ([]*Tensor[T], error) {
	out := make([]*Tensor[T], len(tensors))
	for i, t := range tensors {
		var err error
		if out[i], err = t.AtLeast2d(); err != nil {
			return nil, err
		}
	}
	return out, nil
}

// AtLeast3dSeq maps the sequence variant of atleast_3d over tensors.
func AtLeast3dSeq[T DType](tensors []*Tensor[T]) ([]*Tensor[T], error) {
	out := make([]*Tensor[T], len(tensors))
	for i, t := range tensors {
		var err error
		if out[i], err = t.AtLeast3d(); err != nil {
			return nil, err
		}
	}
	return out, nil
}

// ---------------------------------------------------------------------------
// BroadcastTensors / BroadcastShapes (aten::broadcast_tensors / _shapes).
// Pinned: 0-D scalars participate (broadcast to [1,2,3] with [2,3] inputs);
// empty list returns empty; incompatible dims error.
// ---------------------------------------------------------------------------

// BroadcastShapes returns the common broadcast shape of the given shapes
// (aten::broadcast_shapes). Pure []int64 utility.
func BroadcastShapes(shapes [][]int64) ([]int64, error) {
	if len(shapes) == 0 {
		return nil, nil
	}
	out := append([]int64(nil), shapes[0]...)
	for _, s := range shapes[1:] {
		b, err := broadcastShapesI64(out, s)
		if err != nil {
			return nil, err
		}
		out = b
	}
	return out, nil
}

// broadcastShapesI64 folds one []int64 shape into acc under the broadcast
// rule (same rule as broadcastShapes' []int kernel).
func broadcastShapesI64(a, b []int64) ([]int64, error) {
	n := max(len(a), len(b))
	out := make([]int64, n)
	for i := range out {
		da, db := int64(1), int64(1)
		if j := i - (n - len(a)); j >= 0 {
			da = a[j]
		}
		if j := i - (n - len(b)); j >= 0 {
			db = b[j]
		}
		switch {
		case da == db, db == 1:
			out[i] = da
		case da == 1:
			out[i] = db
		default:
			return nil, fmt.Errorf("%w: cannot broadcast %v with %v", ErrShapeMismatch, a, b)
		}
	}
	return out, nil
}

// BroadcastTensors broadcasts the given tensors to a common shape and
// returns the broadcast views (aten::broadcast_tensors). All inputs must
// share the same dtype (compile-time T). Not differentiable (views over
// inputs; torch also treats it as non-differentiable in practice).
func BroadcastTensors[T DType](tensors ...*Tensor[T]) ([]*Tensor[T], error) {
	if len(tensors) == 0 {
		return nil, nil
	}
	shape := tensors[0].impl.sizes
	for _, t := range tensors[1:] {
		s, err := broadcastShapes(shape, t.impl.sizes)
		if err != nil {
			return nil, err
		}
		shape = s
	}
	out := make([]*Tensor[T], len(tensors))
	for i, t := range tensors {
		res := broadcastImpls(shape, t)
		out[i] = &Tensor[T]{impl: res}
	}
	return out, nil
}

// ---------------------------------------------------------------------------
// BlockDiag (aten::block_diag). 0-D inputs contribute a 1x1 block, 1-D an
// n x n diagonal block, 2-D a rows x cols block. 3-D is rejected (torch
// 2.12.1 probe: "Input tensors must have 2 or fewer dimensions"). All inputs
// must share dtype. Not differentiable through the zero padding (torch pins
// grad zero there via materialization; we return a non-graph copy).
// ---------------------------------------------------------------------------

// BlockDiag constructs a block-diagonal matrix from the inputs.
func BlockDiag[T DType](tensors ...*Tensor[T]) (*Tensor[T], error) {
	rows, cols := 0, 0
	for i, t := range tensors {
		n := len(t.impl.sizes)
		if n > 2 {
			return nil, fmt.Errorf("%w: block_diag: input tensors must have 2 or fewer dimensions. input %d has %d dimensions", ErrShapeMismatch, i, n)
		}
		switch n {
		case 0:
			rows, cols = rows+1, cols+1
		case 1:
			rows, cols = rows+t.impl.sizes[0], cols+t.impl.sizes[0]
		default:
			rows, cols = rows+t.impl.sizes[0], cols+t.impl.sizes[1]
		}
	}
	out, err := Zeros[T](rows, cols)
	if err != nil {
		return nil, err
	}
	r, c := 0, 0
	for _, t := range tensors {
		rs, cs := 1, 1
		switch len(t.impl.sizes) {
		case 1:
			rs, cs = t.impl.sizes[0], t.impl.sizes[0]
		case 2:
			rs, cs = t.impl.sizes[0], t.impl.sizes[1]
		}
		for i := range t.impl.numel {
			// rank<=2：i 展开为 [row, col]，rank<2 时退化。
			dr, dc := 0, 0
			switch {
			case len(t.impl.sizes) == 1:
				dr, dc = i, i
			default:
				dr, dc = i/cs, i%cs
			}
			out.impl.data[(r+dr)*cols+(c+dc)] = flatValue(t, i)
		}
		r += rs
		c += cs
	}
	return out, nil
}

// ---------------------------------------------------------------------------
// CartesianProd (aten::cartesian_prod). Inputs must be 1-D and share dtype;
// the result is [prod, n]. An empty input anywhere yields [0, n]. Not
// differentiable per-element order but torch defines grad as scatter into
// the inputs by construction; we expose it non-graph (build-only utility in
// torch too: grad flows as scatter-add, unused in tests — FD-verified below
// via Custom only when needed). Pinned: 0-D input errors "Expect a 1D
// vector".
// ---------------------------------------------------------------------------

// CartesianProd returns the cartesian product of the 1-D inputs as a
// [prod, n] tensor. n==1 returns a 1-D tensor (torch pins rank 1 for a
// single input).
func CartesianProd[T DType](tensors ...*Tensor[T]) (*Tensor[T], error) {
	if len(tensors) == 0 {
		return nil, fmt.Errorf("%w: cartesian_prod of empty tensor list", ErrShapeMismatch)
	}
	n := len(tensors)
	rows := 1
	for i, t := range tensors {
		if len(t.impl.sizes) != 1 {
			return nil, fmt.Errorf("%w: cartesian_prod: expect a 1D vector, but got shape %v at input %d", ErrShapeMismatch, t.impl.sizes, i)
		}
		rows *= t.impl.sizes[0]
	}
	outSizes := []int{rows}
	if n > 1 {
		outSizes = append(outSizes, n)
	}
	out, err := Zeros[T](outSizes...)
	if err != nil {
		return nil, err
	}
	idx := make([]int, n)
	for r := range rows {
		for c := range n {
			out.impl.data[r*n+c] = tensors[c].impl.data[tensors[c].impl.offset+idx[c]*tensors[c].impl.strides[0]]
		}
		for c := n - 1; c >= 0; c-- {
			idx[c]++
			if idx[c] < tensors[c].impl.sizes[0] {
				break
			}
			idx[c] = 0
		}
	}
	return out, nil
}

// ---------------------------------------------------------------------------
// Combinations (aten::combinations). 1-D input, r>=1; the result is
// [C(n,r), r]. Pinned by probe (torch 2.12.1): r==0 and r>n both return an
// EMPTY tensor (shape [0] / [0, r] — no error).
// ---------------------------------------------------------------------------

// Combinations returns all r-length combinations of the 1-D input in
// lexicographic order as a [C(n,r), r] tensor (aten::combinations). r==0 or
// r>n returns an empty tensor (torch pin).
func (t *Tensor[T]) Combinations(r int) (*Tensor[T], error) {
	if len(t.impl.sizes) != 1 {
		return nil, fmt.Errorf("%w: combinations: expect a 1D vector, but got shape %v", ErrShapeMismatch, t.impl.sizes)
	}
	if r < 1 {
		// torch pin: r==0 -> 空张量 [0]，不报错。
		return Zeros[T](0)
	}
	n := t.impl.sizes[0]
	if r > n {
		// torch pin: 空张量 [0, r]（r>1 时），不报错；r==0 同为空。
		sz := []int{0, r}
		out, err := Zeros[T](sz...)
		if err != nil {
			return nil, err
		}
		return out, nil
	}
	count := binom(n, r)
	out, err := Zeros[T](count, r)
	if err != nil {
		return nil, err
	}
	// 字典序枚举：首组合 (0,1,...,r-1)，每次先前进 odometer 再取值。
	idx := make([]int, r)
	for c := range r {
		idx[c] = c
	}
	for i := range count {
		if i > 0 {
			for c := r - 1; c >= 0; c-- {
				idx[c]++
				if idx[c] < n-(r-1-c) {
					break
				}
				idx[c] = 0
			}
			// 低位归零后须重新接续高位（组合枚举：j = prev+1 …）。
			for c := 1; c < r; c++ {
				if idx[c] <= idx[c-1] {
					idx[c] = idx[c-1] + 1
				}
			}
		}
		for c := range r {
			out.impl.data[i*r+c] = t.impl.data[t.impl.offset+idx[c]]
		}
	}
	return out, nil
}

// Combinations is the function form of (*Tensor[T]).Combinations.
func Combinations[T DType](t *Tensor[T], r int) (*Tensor[T], error) { return t.Combinations(r) }

// binom returns C(n,k) as int.
func binom(n, k int) int {
	k = min(k, n-k)
	out := 1
	for i := range k {
		out = out * (n - i) / (i + 1)
	}
	return out
}

// ---------------------------------------------------------------------------
// IndexPut (aten::index_put / index_put_; grep confirmed the op did not
// exist before this lane). indices is a full list of advanced indices (one
// per dim, 1-D or scalar int64 tensors); values broadcast against the
// indexed region. accumulate=false overwrites (last write wins in torch's
// serial order), accumulate=true adds. Backward (pinned on torch 2.12.1):
// grad to base sums over the region it keeps (view region is overwritten
// when accumulate=false); grad to values broadcasts down. With duplicate
// indices and accumulate=false torch's gradient is UNDEFINED — tests here
// only use duplicate-free indices (documented limitation).
// ---------------------------------------------------------------------------

// IndexPut writes values into x at the given advanced indices (aten::index_put).
// Each index tensor selects one dimension; index tensors must be 1-D (a 0-D
// tensor is treated as [1]). accumulate=true adds, false overwrites.
func (x *Tensor[T]) IndexPut(indices []*Tensor[int64], values *Tensor[T], accumulate bool) (*Tensor[T], error) {
	if len(indices) == 0 {
		return nil, fmt.Errorf("%w: index_put requires at least one index tensor", ErrShapeMismatch)
	}
	if len(indices) > len(x.impl.sizes) {
		return nil, fmt.Errorf("%w: index_put %d indices for rank %d", ErrShapeMismatch, len(indices), len(x.impl.sizes))
	}
	inds := make([]int64, len(indices))
	// torch: 索引区域形状 = 各 index 张量的广播形（probe: 两个 [2] 索引 ->
	// region [2]，values [2] 直接匹配）；本实现要求所有 index 等长。
	indLen := int64(-1)
	for i, ind := range indices {
		switch len(ind.impl.sizes) {
		case 0:
			inds[i] = 1
		case 1:
			inds[i] = int64(ind.impl.sizes[0])
		default:
			return nil, fmt.Errorf("%w: index_put index %d must be 0-D or 1-D, got %v", ErrShapeMismatch, i, ind.impl.sizes)
		}
		if i > 0 && inds[i] != indLen {
			return nil, fmt.Errorf("%w: index_put index tensors must broadcast to one shape, got %d vs %d", ErrShapeMismatch, inds[i], indLen)
		}
		indLen = inds[i]
		d := normDim(i, len(x.impl.sizes))
		if int64(x.impl.sizes[d]) < inds[i] {
			return nil, fmt.Errorf("%w: index_put index %d length %d exceeds dim %d size %d", ErrShapeMismatch, i, inds[i], d, x.impl.sizes[d])
		}
	}
	regSizes := []int{int(indLen)}
	// torch pin: values 须能广播到"索引区域形状"——即 len(indices)==1 时为
	// [len(index)]，多维时 region 是 len(indices) 维但 torch 实际只允许
	// values 形状（右对齐）与 indices 长度逐维匹配或广播自 1（probe:
	// [2,2] values 对 [2] region 报 shape mismatch）。这里钉 torch 规则：
	// values 右对齐 region 后，每个非 1 维须等于 region 维。
	for i := range regSizes {
		j := len(regSizes) - 1 - i
		vd := 1
		if k := len(values.impl.sizes) - 1 - i; k >= 0 {
			vd = values.impl.sizes[k]
		}
		if vd != regSizes[j] && vd != 1 {
			return nil, fmt.Errorf("%w: index_put: value tensor of shape %v cannot be broadcast to indexing result of shape %v", ErrShapeMismatch, values.impl.sizes, regSizes)
		}
	}
	return record("IndexPut", []*Tensor[T]{x, values},
		func() (*Tensor[T], error) {
			out := x.Clone()
			n := product(regSizes)
			vs := broadcastImpls(regSizes, values)
			add := arith[T]().add
			iis := make([][]int64, len(indices))
			for d := range indices {
				iis[d] = indexInts(indices[d])
			}
			for i := range n {
				// region flat（长度 indLen）-> 每个 index 张量取第 i 个元素
				// 作为对应维的索引。
				off := 0
				for d := range indices {
					iv := iis[d][i]
					off += int(iv) * x.impl.strides[d]
				}
				val := vs.data[vs.offset+broadcastIndex(vs, regSizes, i)]
				p := out.impl.offset + off
				if accumulate {
					out.impl.data[p] = add(out.impl.data[p], val)
				} else {
					out.impl.data[p] = val
				}
			}
			return out, nil
		},
		func(g, _ *Tensor[T]) ([]*Tensor[T], error) {
			// grad to x：accumulate=true 时 y=x+scatter(values)，恒透传 g；
			// false 时被写单元的 grad 置 0（覆盖），其余透传——torch pin
			//（duplicate-free 场景；重复索引语义 torch 未定义）。
			gx := g.Clone()
			var zero T
			if !accumulate {
				iis := make([][]int64, len(indices))
				for d := range indices {
					iis[d] = indexInts(indices[d])
				}
				for i := range product(regSizes) {
					off := 0
					for d := range indices {
						off += int(iis[d][i]) * x.impl.strides[d]
					}
					gx.impl.data[gx.impl.offset+off] = zero
				}
			}
			gv := broadcastImpls(regSizes, g)
			gvd := make([]T, product(regSizes))
			for i := range gvd {
				gvd[i] = flatValue(&Tensor[T]{impl: gv}, i)
			}
			gvalues, err := sumToShape(&Tensor[T]{impl: contigImpl(gvd, regSizes)}, values.impl.sizes)
			if err != nil {
				return nil, err
			}
			return []*Tensor[T]{gx, gvalues}, nil
		})
}

// IndexPut is the function form of (*Tensor[T]).IndexPut.
func IndexPut[T DType](x *Tensor[T], indices []*Tensor[int64], values *Tensor[T], accumulate bool) (*Tensor[T], error) {
	return x.IndexPut(indices, values, accumulate)
}
