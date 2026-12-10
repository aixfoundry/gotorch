package gotorch

import (
	"fmt"
	"slices"
)

// All returns whether every element of a bool tensor is true as a 0-dim bool
// tensor (aten::all). An empty tensor yields true (torch semantics).
// Non-differentiable: never records a graph node.
func All(t *Tensor[bool]) *Tensor[bool] {
	for v := range t.IterSeq() {
		if !v {
			return scalarTensor(false)
		}
	}
	return scalarTensor(true)
}

// Any returns whether any element of a bool tensor is true as a 0-dim bool
// tensor (aten::any). An empty tensor yields false (torch semantics).
// Non-differentiable: never records a graph node.
func Any(t *Tensor[bool]) *Tensor[bool] {
	for v := range t.IterSeq() {
		if v {
			return scalarTensor(true)
		}
	}
	return scalarTensor(false)
}

// --- W54: any/all 沿 dim 变体（bool reduce，无 backward：bool 张量不建图） ---

// boolAlongDim reduces one dim of a bool tensor with the given fold: empty
// lanes yield identity (torch: any→false, all→true along an empty dim,
// probe-pinned), keepDim keeps the dim at size 1.
func boolAlongDim(t *Tensor[bool], d int, keepdim bool, identity bool, fold func(a, b bool) bool) (*Tensor[bool], error) {
	// Fold into a keepdim layout (d → 1) so outFlat can place each lane,
	// then squeeze d away when !keepdim.
	kept := append([]int(nil), t.Impl.Sizes...)
	kept[d] = 1
	data := make([]bool, product(kept)) // zero value false; identities set below
	lanes := laneBases(t.Impl.Offset, t.Impl.Sizes, t.Impl.Strides, d)
	if len(lanes) == 0 {
		// Empty reduction dim: every lane collapses to identity without
		// reading elements (laneBases enumerates nothing over a 0-size dim).
		for i := range data {
			data[i] = identity
		}
	} else {
		for laneI, base := range lanes {
			acc := identity
			for i := range t.Impl.Sizes[d] {
				acc = fold(acc, t.Impl.Data[base+i*t.Impl.Strides[d]])
			}
			// laneI enumerates the free dims row-major; outFlat maps (laneI, 0)
			// to the kept-layout flat slot (the d slot is 0).
			data[outFlat(laneI, 0, kept, d)] = acc
		}
	}
	if keepdim {
		res := &Tensor[bool]{Impl: &TensorImpl[bool]{Data: data}}
		if err := res.Impl.SetSizesAndStrides(kept, nil); err != nil {
			return nil, err
		}
		return res, nil
	}
	res := &Tensor[bool]{Impl: &TensorImpl[bool]{Data: data}}
	if err := res.Impl.SetSizesAndStrides(dropDim(kept, d), nil); err != nil {
		return nil, err
	}
	return res, nil
}

// boolDimsValid normalizes a dim list (torch.any/all with dim: tuple of
// ints); duplicates are torch-legal but redundant, keep the first-seen set.
func boolDimsValid(t *Tensor[bool], dims []int) ([]int, error) {
	n := len(t.Impl.Sizes)
	seen := make([]int, 0, len(dims))
	for _, dim := range dims {
		d := normDim(dim, n)
		if d < 0 {
			return nil, fmt.Errorf("%w: dim %d of rank %d", ErrDimInvalid, dim, n)
		}
		if !slices.Contains(seen, d) {
			seen = append(seen, d)
		}
	}
	return seen, nil
}

// boolReduceDims folds the given dims one at a time (each fold keeps dims at
// size 1 so later folds see a consistent rank), then squeezes them away.
func boolReduceDims(t *Tensor[bool], dims []int, identity bool, fold func(a, b bool) bool) (*Tensor[bool], error) {
	if len(dims) == 0 {
		return t, nil // torch: dim=[] is the identity (probe-pinned)
	}
	cur := t
	for _, d := range dims {
		next, err := boolAlongDim(cur, d, true, identity, fold)
		if err != nil {
			return nil, err
		}
		cur = next
	}
	// Squeeze every folded dim (they sit at size 1).
	outSizes := make([]int, 0, len(cur.Impl.Sizes))
	for _, s := range cur.Impl.Sizes {
		if s != 1 {
			outSizes = append(outSizes, s)
		}
	}
	data := make([]bool, len(cur.Impl.Data))
	copy(data, cur.Impl.Data)
	res := &Tensor[bool]{Impl: &TensorImpl[bool]{Data: data}}
	if err := res.Impl.SetSizesAndStrides(outSizes, nil); err != nil {
		return nil, err
	}
	return res, nil
}

// AnyDim reports whether any element along dim is true (aten::any.dim). The
// dim reduces away, or stays at size 1 with keepdim; an empty lane yields
// false (torch: any over a 0-size dim is false). Non-differentiable (bool).
func AnyDim(t *Tensor[bool], dim int, keepdim bool) (*Tensor[bool], error) {
	n := len(t.Impl.Sizes)
	d := normDim(dim, n)
	if d < 0 {
		return nil, fmt.Errorf("%w: any dim %d of rank %d", ErrDimInvalid, dim, n)
	}
	return boolAlongDim(t, d, keepdim, false, func(a, b bool) bool { return a || b })
}

// AllDim reports whether every element along dim is true (aten::all.dim).
// Empty lanes yield true (torch: all over a 0-size dim is true).
// Non-differentiable (bool).
func AllDim(t *Tensor[bool], dim int, keepdim bool) (*Tensor[bool], error) {
	n := len(t.Impl.Sizes)
	d := normDim(dim, n)
	if d < 0 {
		return nil, fmt.Errorf("%w: all dim %d of rank %d", ErrDimInvalid, dim, n)
	}
	return boolAlongDim(t, d, keepdim, true, func(a, b bool) bool { return a && b })
}

// AnyDims is the multi-dim form of AnyDim (torch.any with dim=[...]).
// Reducing every dim yields a 0-dim tensor (probe: shape []).
func AnyDims(t *Tensor[bool], dims []int) (*Tensor[bool], error) {
	ds, err := boolDimsValid(t, dims)
	if err != nil {
		return nil, err
	}
	slices.Sort(ds)
	return boolReduceDims(t, ds, false, func(a, b bool) bool { return a || b })
}

// AllDims is the multi-dim form of AllDim (torch.all with dim=[...]).
func AllDims(t *Tensor[bool], dims []int) (*Tensor[bool], error) {
	ds, err := boolDimsValid(t, dims)
	if err != nil {
		return nil, err
	}
	slices.Sort(ds)
	return boolReduceDims(t, ds, true, func(a, b bool) bool { return a && b })
}
