package gotorch

import (
	"fmt"
	"math"
	"sort"
)

// Batch-10 special-value comparisons. Like the rest of compare.go these
// return *Tensor[bool] and never build a graph. int64/bool inputs are never
// NaN or ±Inf, which the float64 classification yields for free.

// boolUnaryT maps every element to a bool, producing a bool tensor.
func boolUnaryT[T DType](t *Tensor[T], f func(float64) bool) (*Tensor[bool], error) {
	data := make([]bool, t.impl.numel)
	i := 0
	for v := range t.iterSeq() {
		data[i] = f(asFloat64(v))
		i++
	}
	out := &Tensor[bool]{impl: &tensorImpl[bool]{data: data}}
	_ = out.impl.setSizesAndStrides(t.impl.sizes, nil)
	return out, nil
}

// IsNaN returns true where the element is NaN (aten::isnan).
func (t *Tensor[T]) IsNaN() (*Tensor[bool], error) {
	return boolUnaryT(t, math.IsNaN)
}

// IsInf returns true where the element is ±Inf (aten::isinf).
func (t *Tensor[T]) IsInf() (*Tensor[bool], error) {
	return boolUnaryT(t, func(f float64) bool { return math.IsInf(f, 0) })
}

// IsFinite returns true where the element is neither NaN nor ±Inf
// (aten::isfinite).
func (t *Tensor[T]) IsFinite() (*Tensor[bool], error) {
	return boolUnaryT(t, func(f float64) bool { return !math.IsNaN(f) && !math.IsInf(f, 0) })
}

// IsClose returns |a−b| ≤ atol + rtol·|b| elementwise with broadcasting
// (aten::isclose). NaN ≠ anything (including NaN) unless equalNaN, in which
// case NaN==NaN is close; ±Inf equals ±Inf of the same sign only.
func (t *Tensor[T]) IsClose(other *Tensor[T], rtol, atol float64, equalNaN bool) (*Tensor[bool], error) {
	shape, err := broadcastShapes(t.impl.sizes, other.impl.sizes)
	if err != nil {
		return nil, err
	}
	ia := broadcastImpls(shape, t)
	ib := broadcastImpls(shape, other)
	data := make([]bool, product(shape))
	for i := range data {
		a := asFloat64(ia.data[broadcastIndex(ia, shape, i)])
		b := asFloat64(ib.data[broadcastIndex(ib, shape, i)])
		data[i] = isCloseF(a, b, rtol, atol, equalNaN)
	}
	out := &Tensor[bool]{impl: &tensorImpl[bool]{data: data}}
	_ = out.impl.setSizesAndStrides(shape, nil)
	return out, nil
}

// isCloseF is the scalar torch.isclose kernel. equalNaN makes NaN==NaN
// close; NaN vs a non-NaN value is never close.
func isCloseF(a, b, rtol, atol float64, equalNaN bool) bool {
	if math.IsNaN(a) || math.IsNaN(b) {
		return equalNaN && math.IsNaN(a) && math.IsNaN(b)
	}
	if a == b {
		return true // exact equality, incl. ±Inf of equal sign
	}
	if math.IsInf(a, 0) || math.IsInf(b, 0) {
		return false
	}
	return math.Abs(a-b) <= atol+rtol*math.Abs(b)
}

// Batch-10 reductions: amax/amin over dims (gradient scattered to every
// position equal to the extremum, the torch amax semantics) and median
// (lower median for even counts, gradient to the first median position).

// amaxForward folds each output slot to the max/min over the drop dims.
func amaxForward[T DType](t *Tensor[T], drop []bool, keep, wantMax bool) (*Tensor[T], *Tensor[T], error) {
	if t.impl.numel == 0 {
		return nil, nil, fmt.Errorf("%w: amax of empty tensor", ErrShapeMismatch)
	}
	sizes := t.impl.sizes
	keepShape := make([]int, len(sizes))
	outShape := make([]int, 0, len(sizes))
	for i := range sizes {
		if drop[i] {
			keepShape[i] = 1
		} else {
			keepShape[i] = sizes[i]
			outShape = append(outShape, sizes[i])
		}
	}
	outNum := product(keepShape)
	ext := make([]T, outNum)
	seen := make([]bool, outNum)
	idx := make([]int, len(sizes))
	cmp := maxRed[T]
	if !wantMax {
		cmp = minRed[T]
	}
	for v := range t.iterSeq() {
		of := outIndex(idx, sizes, drop)
		if seen[of] {
			ext[of] = cmp(ext[of], v)
		} else {
			ext[of] = v
			seen[of] = true
		}
		increment(idx, sizes)
	}
	extKeep, err := tensorFrom(ext, keepShape)
	if err != nil {
		return nil, nil, err
	}
	if keep {
		return extKeep, extKeep, nil
	}
	out := &Tensor[T]{impl: &tensorImpl[T]{data: ext}}
	_ = out.impl.setSizesAndStrides(outShape, nil)
	return extKeep, out, nil
}

// Amax returns the maximum over dims with dims dropped (or kept as size 1
// with keepDims) (aten::amax). Backward scatters the gradient to every
// position equal to the maximum — torch amax ties all receive gradient.
func (t *Tensor[T]) Amax(dims []int, keepDims bool) (*Tensor[T], error) {
	return amaxRecord(t, dims, keepDims, true)
}

// Amin returns the minimum over dims (aten::amin); ties scatter like Amax.
func (t *Tensor[T]) Amin(dims []int, keepDims bool) (*Tensor[T], error) {
	return amaxRecord(t, dims, keepDims, false)
}

// amaxRecord wires the shared forward/backward for Amax/Amin. The fold
// returns one of the input values unchanged, so extremum equality is exact.
func amaxRecord[T DType](t *Tensor[T], dims []int, keepDims, wantMax bool) (*Tensor[T], error) {
	sizes := t.impl.sizes
	drop, err := reduceMask(sizes, dims)
	if err != nil {
		return nil, err
	}
	var extKeep *Tensor[T]
	return record("Amax", []*Tensor[T]{t},
		func() (*Tensor[T], error) {
			ek, out, err := amaxForward(t, drop, keepDims, wantMax)
			extKeep = ek
			return out, err
		},
		func(g, _ *Tensor[T]) ([]*Tensor[T], error) {
			gExp := g
			if !keepDims {
				if gExp, err = expandReduced(g, sizes, drop); err != nil {
					return nil, err
				}
			}
			data := make([]T, t.impl.numel)
			i := 0
			idx := make([]int, len(sizes))
			for v := range t.iterSeq() {
				if eqAny(any(v), any(flatValue(extKeep, outIndex(idx, sizes, drop)))) {
					data[i] = flatValue(gExp, i)
				}
				increment(idx, sizes)
				i++
			}
			ga, err := tensorFrom(data, sizes)
			return []*Tensor[T]{ga}, err
		})
}

// Median returns the lower median of all elements as a 0-dim tensor
// (aten::median with dim=None): for even counts the smaller of the two middle
// values. Backward scatters the gradient onto the first position holding the
// median value (torch median dim=None marks only one position differentiable).
func (t *Tensor[T]) Median() (*Tensor[T], error) {
	if t.impl.numel == 0 {
		return nil, fmt.Errorf("%w: median of empty tensor", ErrShapeMismatch)
	}
	vals := logicalT(t)
	sorted := append([]T(nil), vals...)
	sort.SliceStable(sorted, func(a, b int) bool { return ltAny(any(sorted[a]), any(sorted[b])) })
	med := sorted[(len(sorted)-1)/2]
	return record("Median", []*Tensor[T]{t},
		func() (*Tensor[T], error) { return scalarTensor(med), nil },
		func(g, _ *Tensor[T]) ([]*Tensor[T], error) {
			out, err := Zeros[T](t.impl.sizes...)
			if err != nil {
				return nil, err
			}
			for i, v := range vals {
				if eqAny(any(v), any(med)) {
					out.impl.data[i] = g.impl.data[g.impl.offset]
					break
				}
			}
			return []*Tensor[T]{out}, nil
		})
}
