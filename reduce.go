package gotorch

import (
	"fmt"
	"math"
	"sort"
)

// Sum returns the sum of all elements as a 0-dim tensor, or along dims
// (variadic, negative allowed) with reduced dims dropped (PyTorch
// keepdims=False default).
// derivatives.yaml sum: self: expand_as(grad) — expansion is exactly
// sumToShape over the pre-reduction shape.
func (t *Tensor[T]) Sum(dims ...int) (*Tensor[T], error) {
	src := t.impl.sizes
	return record("Sum", []*Tensor[T]{t},
		func() (*Tensor[T], error) { return reduceKeep(t, dims, false, addRed[T]) },
		func(g, _ *Tensor[T]) ([]*Tensor[T], error) {
			ga, err := sumToShape(g, src)
			return []*Tensor[T]{ga}, err
		})
}

// Sum is the function form of (*Tensor[T]).Sum.
func Sum[T DType](t *Tensor[T], dims ...int) (*Tensor[T], error) { return t.Sum(dims...) }

// Mean returns the mean over all elements or along dims.
// derivatives.yaml mean: self: sum_backward(grad)/N — expand then scale.
func (t *Tensor[T]) Mean(dims ...int) (*Tensor[T], error) {
	// nil dims 全量归约：count = numel。
	count := t.impl.numel
	if len(dims) > 0 {
		var err error
		if count, err = t.reduceCount(dims); err != nil {
			return nil, err
		}
	}
	if count == 0 {
		return nil, fmt.Errorf("%w: mean of empty reduction", ErrShapeMismatch)
	}
	src := t.impl.sizes
	return record("Mean", []*Tensor[T]{t},
		func() (*Tensor[T], error) { return meanInto(t, dims, count) },
		func(g, _ *Tensor[T]) ([]*Tensor[T], error) {
			ge, err := sumToShape(g, src)
			if err != nil {
				return nil, err
			}
			ga, err := unary(ge, divScalar[T](count))
			return []*Tensor[T]{ga}, err
		})
}

// Mean is the function form of (*Tensor[T]).Mean.
func Mean[T DType](t *Tensor[T], dims ...int) (*Tensor[T], error) { return t.Mean(dims...) }

// meanInto is the P1 mean computation (sum then divide), extracted so the
// record closure stays allocation-free of autograd concerns.
func meanInto[T DType](t *Tensor[T], dims []int, count int) (*Tensor[T], error) {
	res, err := reduceKeep(t, dims, false, addRed[T])
	if err != nil {
		return nil, err
	}
	inv := divScalar[T](count)
	for i := range res.impl.data {
		res.impl.data[i] = inv(res.impl.data[i])
	}
	return res, nil
}

// Max returns the maximum over all elements as a 0-dim tensor.
// Backward scatters the gradient onto the first-seen maximum.
func (t *Tensor[T]) Max() (*Tensor[T], error) {
	src := t
	return record("Max", []*Tensor[T]{t},
		func() (*Tensor[T], error) { return reduceKeep(t, nil, true, maxRed[T]) },
		func(g, _ *Tensor[T]) ([]*Tensor[T], error) {
			ga, err := scatterExtreme(src, g, true)
			return []*Tensor[T]{ga}, err
		})
}

// Max is the function form of (*Tensor[T]).Max.
func Max[T DType](t *Tensor[T]) (*Tensor[T], error) { return t.Max() }

// Min returns the minimum over all elements as a 0-dim tensor.
// Backward scatters the gradient onto the first-seen minimum.
func (t *Tensor[T]) Min() (*Tensor[T], error) {
	src := t
	return record("Min", []*Tensor[T]{t},
		func() (*Tensor[T], error) { return reduceKeep(t, nil, true, minRed[T]) },
		func(g, _ *Tensor[T]) ([]*Tensor[T], error) {
			ga, err := scatterExtreme(src, g, false)
			return []*Tensor[T]{ga}, err
		})
}

// Min is the function form of (*Tensor[T]).Min.
func Min[T DType](t *Tensor[T]) (*Tensor[T], error) { return t.Min() }

// ArgMax returns the first-index-of-maximum as a 0-dim int64 tensor.
// Non-differentiable: never recorded (no float input gradient exists;
// PyTorch marks argmax nondifferentiable).
func (t *Tensor[T]) ArgMax() (*Tensor[int64], error) {
	if t.impl.numel == 0 {
		return nil, fmt.Errorf("%w: argmax of empty tensor", ErrShapeMismatch)
	}
	best, bestIdx := t.impl.data[t.impl.offset], 0
	i := 0
	for v := range t.iterSeq() {
		if gtAny(any(v), any(best)) {
			best, bestIdx = v, i
		}
		i++
	}
	return scalarTensor(int64(bestIdx)), nil
}

// ArgMax is the function form of (*Tensor[T]).ArgMax.
func ArgMax[T DType](t *Tensor[T]) (*Tensor[int64], error) { return t.ArgMax() }

// reduceCount returns numel of the reduced subspace for the given dims.
func (t *Tensor[T]) reduceCount(dims []int) (int, error) {
	n := len(t.impl.sizes)
	count := 1
	seen := map[int]bool{}
	for _, d := range dims {
		j := normDim(d, n)
		if j < 0 {
			return 0, fmt.Errorf("%w: reduce dim %d of %d-dim tensor", ErrDimInvalid, d, n)
		}
		if !seen[j] {
			seen[j] = true
			count *= t.impl.sizes[j]
		}
	}
	return count, nil
}

// reduceKeep folds elements along dims (nil dims = all). When keep is true
// reduced dims stay as size 1; otherwise dims drop (all-reduce → 0-dim).
// f is a two-arg fold; folding is seeded with the first element per output
// slot so max/min work for any dtype.
func reduceKeep[T DType](t *Tensor[T], dims []int, keep bool, f func(T, T) T) (*Tensor[T], error) {
	n := len(t.impl.sizes)
	drop := map[int]bool{}
	if len(dims) == 0 {
		for i := range n {
			drop[i] = true
		}
	} else {
		for _, d := range dims {
			j := normDim(d, n)
			if j < 0 {
				return nil, fmt.Errorf("%w: reduce dim %d of %d-dim tensor", ErrDimInvalid, d, n)
			}
			drop[j] = true
		}
	}
	var sizes []int
	for i := range n {
		switch {
		case !drop[i]:
			sizes = append(sizes, t.impl.sizes[i])
		case keep:
			sizes = append(sizes, 1)
		}
	}
	outNumel := product(sizes)
	data := make([]T, outNumel)
	first := make([]bool, outNumel)
	for i := range first {
		first[i] = true
	}
	idx := make([]int, n)
	flat := 0
	for v := range t.iterSeq() {
		// 输入索引 → 输出 flat：仅累计未被 reduce 的维。
		of := 0
		mul := 1
		for i := n - 1; i >= 0; i-- {
			if !drop[i] {
				of += idx[i] * mul
				mul *= t.impl.sizes[i]
			}
		}
		if first[of] {
			data[of] = v
			first[of] = false
		} else {
			data[of] = f(data[of], v)
		}
		// odometer increment
		for i := n - 1; i >= 0; i-- {
			idx[i]++
			if idx[i] < t.impl.sizes[i] {
				break
			}
			idx[i] = 0
		}
		flat++
	}
	if sizes == nil {
		sizes = []int{}
	}
	out := &Tensor[T]{impl: &tensorImpl[T]{data: data}}
	// setSizesAndStrides 不会失败：sizes 来自合法源。
	_ = out.impl.setSizesAndStrides(sizes, nil)
	return out, nil
}

// addRed returns the numeric add fold via arith.
func addRed[T DType](a, b T) T { return arith[T]().add(a, b) }

// maxRed folds with greater-than, first-seen wins ties.
func maxRed[T DType](a, b T) T {
	if gtAny(any(b), any(a)) {
		return b
	}
	return a
}

// minRed folds with less-than, first-seen wins ties.
func minRed[T DType](a, b T) T {
	if gtAny(any(a), any(b)) {
		return b
	}
	return a
}

// reduceMask returns a per-dim drop mask: empty dims drops all, otherwise
// each (normalized) dim is marked. Duplicates are harmless.
func reduceMask(sizes, dims []int) ([]bool, error) {
	n := len(sizes)
	drop := make([]bool, n)
	if len(dims) == 0 {
		for i := range drop {
			drop[i] = true
		}
		return drop, nil
	}
	for _, d := range dims {
		j := normDim(d, n)
		if j < 0 {
			return nil, fmt.Errorf("%w: reduce dim %d of rank %d", ErrDimInvalid, d, n)
		}
		drop[j] = true
	}
	return drop, nil
}

// outIndex maps a logical input index to the flat index of the reduced output
// (non-drop dims in order).
func outIndex(idx, sizes []int, drop []bool) int {
	of := 0
	mul := 1
	for i := len(sizes) - 1; i >= 0; i-- {
		if drop[i] {
			continue
		}
		of += idx[i] * mul
		mul *= sizes[i]
	}
	return of
}

// increment advances a row-major odometer.
func increment(idx, sizes []int) {
	for i := len(idx) - 1; i >= 0; i-- {
		idx[i]++
		if idx[i] < sizes[i] {
			return
		}
		idx[i] = 0
	}
}

// expandReduced replicates a grad (with reduced dims dropped) back to sizes.
func expandReduced[T DType](g *Tensor[T], sizes []int, drop []bool) (*Tensor[T], error) {
	out, err := Zeros[T](sizes...)
	if err != nil {
		return nil, err
	}
	idx := make([]int, len(sizes))
	for p := range out.impl.numel {
		goff := g.impl.offset
		k := 0
		for i := range sizes {
			if drop[i] {
				continue
			}
			goff += idx[i] * g.impl.strides[k]
			k++
		}
		if k != len(g.impl.sizes) {
			return nil, fmt.Errorf("%w: grad rank %d for %d kept dims", ErrShapeMismatch, len(g.impl.sizes), k)
		}
		out.impl.data[p] = g.impl.data[goff]
		increment(idx, sizes)
	}
	return out, nil
}

// ArgMin returns the first-index-of-minimum as a 0-dim int64 tensor.
// Non-differentiable (aten::argmin with dim=None).
func (t *Tensor[T]) ArgMin() (*Tensor[int64], error) {
	if t.impl.numel == 0 {
		return nil, fmt.Errorf("%w: argmin of empty tensor", ErrShapeMismatch)
	}
	best, bestIdx := t.impl.data[t.impl.offset], 0
	i := 0
	for v := range t.iterSeq() {
		if gtAny(any(best), any(v)) {
			best, bestIdx = v, i
		}
		i++
	}
	return scalarTensor(int64(bestIdx)), nil
}

// ArgMin is the function form of (*Tensor[T]).ArgMin.
func ArgMin[T DType](t *Tensor[T]) (*Tensor[int64], error) { return t.ArgMin() }

// CumSum returns the inclusive cumulative sum along dim (aten::cumsum).
// Backward is a reverse cumulative sum along the same dim.
func (t *Tensor[T]) CumSum(dim int) (*Tensor[T], error) {
	n := len(t.impl.sizes)
	d := normDim(dim, n)
	if d < 0 {
		return nil, fmt.Errorf("%w: cumsum dim %d of rank %d", ErrDimInvalid, dim, n)
	}
	return record("CumSum", []*Tensor[T]{t},
		func() (*Tensor[T], error) { return cumsumInto(t, d), nil },
		func(g, _ *Tensor[T]) ([]*Tensor[T], error) {
			return []*Tensor[T]{reverseCumSumInto(g, d)}, nil
		})
}

// CumSum is the function form of (*Tensor[T]).CumSum.
func CumSum[T DType](t *Tensor[T], dim int) (*Tensor[T], error) { return t.CumSum(dim) }

// cumsumInto computes an inclusive prefix sum along dim on a contiguous copy.
func cumsumInto[T DType](t *Tensor[T], d int) *Tensor[T] {
	res := &Tensor[T]{impl: t.cloneImpl()}
	data := res.impl.data
	stride := res.impl.strides[d]
	add := arith[T]().add
	idx := make([]int, len(res.impl.sizes))
	for flat := range len(data) {
		if idx[d] > 0 {
			data[flat] = add(data[flat], data[flat-stride])
		}
		increment(idx, res.impl.sizes)
	}
	return res
}

// reverseCumSumInto computes the suffix sum along dim (cumsum backward).
func reverseCumSumInto[T DType](g *Tensor[T], d int) *Tensor[T] {
	res := &Tensor[T]{impl: g.cloneImpl()}
	data := res.impl.data
	stride := res.impl.strides[d]
	size := res.impl.sizes[d]
	add := arith[T]().add
	for flat := len(data) - 1; flat >= 0; flat-- {
		if (flat/stride)%size < size-1 {
			data[flat] = add(data[flat], data[flat+stride])
		}
	}
	return res
}

// LogSumExp returns log(sum(exp(t))) over dims, numerically stable
// (aten::logsumexp). keepDims keeps the reduced dims as size 1. Backward is
// the softmax weights times the expanded gradient.
func (t *Tensor[T]) LogSumExp(dims []int, keepDims bool) (*Tensor[T], error) {
	sizes := t.impl.sizes
	drop, err := reduceMask(sizes, dims)
	if err != nil {
		return nil, err
	}
	if t.impl.numel == 0 {
		return nil, fmt.Errorf("%w: logsumexp of empty tensor", ErrShapeMismatch)
	}
	var outKeep *Tensor[T]
	return record("LogSumExp", []*Tensor[T]{t},
		func() (*Tensor[T], error) {
			ok, out, err := logsumexpForward(t, drop, keepDims)
			outKeep = ok
			return out, err
		},
		func(g, _ *Tensor[T]) ([]*Tensor[T], error) {
			gExp := g
			if !keepDims {
				var err error
				gExp, err = expandReduced(g, sizes, drop)
				if err != nil {
					return nil, err
				}
			}
			diff, err := binaryOp(nil, t, outKeep, arith[T]().sub)
			if err != nil {
				return nil, err
			}
			weights, err := unary(diff, fnExp[T])
			if err != nil {
				return nil, err
			}
			ga, err := binaryOp(nil, gExp, weights, arith[T]().mul)
			return []*Tensor[T]{ga}, err
		})
}

// LogSumExp is the function form of (*Tensor[T]).LogSumExp.
func LogSumExp[T DType](t *Tensor[T], dims []int, keepDims bool) (*Tensor[T], error) {
	return t.LogSumExp(dims, keepDims)
}

// logsumexpForward returns (keepdims output, requested output).
func logsumexpForward[T DType](t *Tensor[T], drop []bool, keepDims bool) (*Tensor[T], *Tensor[T], error) {
	sizes := t.impl.sizes
	outNum := 1
	keepShape := make([]int, len(sizes))
	dropped := make([]int, 0, len(sizes))
	for i := range sizes {
		if drop[i] {
			keepShape[i] = 1
		} else {
			keepShape[i] = sizes[i]
			dropped = append(dropped, sizes[i])
			outNum *= sizes[i]
		}
	}
	maxv := make([]float64, outNum)
	seen := make([]bool, outNum)
	idx := make([]int, len(sizes))
	for v := range t.iterSeq() {
		of := outIndex(idx, sizes, drop)
		f := asFloat64(v)
		if !seen[of] || f > maxv[of] {
			maxv[of] = f
			seen[of] = true
		}
		increment(idx, sizes)
	}
	sumv := make([]float64, outNum)
	for i := range idx {
		idx[i] = 0
	}
	for v := range t.iterSeq() {
		of := outIndex(idx, sizes, drop)
		sumv[of] += math.Exp(asFloat64(v) - maxv[of])
		increment(idx, sizes)
	}
	data := make([]T, outNum)
	for i := range data {
		data[i] = fromFloat64[T](maxv[i] + math.Log(sumv[i]))
	}
	outKeep, err := tensorFrom(data, keepShape)
	if err != nil {
		return nil, nil, err
	}
	if keepDims {
		return outKeep, outKeep, nil
	}
	out := &Tensor[T]{impl: &tensorImpl[T]{data: data}}
	_ = out.impl.setSizesAndStrides(dropped, nil)
	return outKeep, out, nil
}

// Var returns the variance over dims (aten::var / aten::var.dim). Empty dims
// reduces over all elements. unbiased divides by N-1, otherwise by N.
// Backward: 2*(x-mean)/(N-corr) scaled by the expanded gradient.
func (t *Tensor[T]) Var(dims []int, unbiased bool) (*Tensor[T], error) {
	sizes := t.impl.sizes
	drop, err := reduceMask(sizes, dims)
	if err != nil {
		return nil, err
	}
	n := 1
	keepShape := make([]int, len(sizes))
	outShape := make([]int, 0, len(sizes))
	for i := range sizes {
		if drop[i] {
			keepShape[i] = 1
			n *= sizes[i]
		} else {
			keepShape[i] = sizes[i]
			outShape = append(outShape, sizes[i])
		}
	}
	if n == 0 {
		return nil, fmt.Errorf("%w: var of empty reduction", ErrShapeMismatch)
	}
	corr := 0
	if unbiased {
		corr = 1
	}
	denom := float64(n - corr)
	var meanKeep *Tensor[T]
	return record("Var", []*Tensor[T]{t},
		func() (*Tensor[T], error) {
			mk, out, err := varForward(t, drop, n, denom, keepShape, outShape)
			meanKeep = mk
			return out, err
		},
		func(g, _ *Tensor[T]) ([]*Tensor[T], error) {
			gExp, err := expandReduced(g, sizes, drop)
			if err != nil {
				return nil, err
			}
			dev, err := binaryOp(nil, t, meanKeep, arith[T]().sub)
			if err != nil {
				return nil, err
			}
			ga, err := binaryOp(nil, gExp, dev, arith[T]().mul)
			if err != nil {
				return nil, err
			}
			ga, err = unary(ga, func(v T) T { return scaleFloat(v, 2.0/denom) })
			return []*Tensor[T]{ga}, err
		})
}

// Var is the function form of (*Tensor[T]).Var.
func Var[T DType](t *Tensor[T], dims []int, unbiased bool) (*Tensor[T], error) {
	return t.Var(dims, unbiased)
}

// varForward is the two-pass (mean, then squared deviations) forward.
func varForward[T DType](t *Tensor[T], drop []bool, n int, denom float64, keepShape, outShape []int) (*Tensor[T], *Tensor[T], error) {
	sizes := t.impl.sizes
	outNum := product(keepShape)
	mean := make([]float64, outNum)
	idx := make([]int, len(sizes))
	for v := range t.iterSeq() {
		mean[outIndex(idx, sizes, drop)] += asFloat64(v)
		increment(idx, sizes)
	}
	for i := range mean {
		mean[i] /= float64(n)
	}
	variance := make([]float64, outNum)
	for i := range idx {
		idx[i] = 0
	}
	for v := range t.iterSeq() {
		of := outIndex(idx, sizes, drop)
		d := asFloat64(v) - mean[of]
		variance[of] += d * d
		increment(idx, sizes)
	}
	for i := range variance {
		variance[i] /= denom
	}
	meanData := make([]T, outNum)
	varData := make([]T, outNum)
	for i := range meanData {
		meanData[i] = fromFloat64[T](mean[i])
		varData[i] = fromFloat64[T](variance[i])
	}
	mk, err := tensorFrom(meanData, keepShape)
	if err != nil {
		return nil, nil, err
	}
	out := &Tensor[T]{impl: &tensorImpl[T]{data: varData}}
	_ = out.impl.setSizesAndStrides(outShape, nil)
	return mk, out, nil
}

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

// IsNaN is the function form of (*Tensor[T]).IsNaN.
func IsNaN[T DType](t *Tensor[T]) (*Tensor[bool], error) { return t.IsNaN() }

// IsInf returns true where the element is ±Inf (aten::isinf).
func (t *Tensor[T]) IsInf() (*Tensor[bool], error) {
	return boolUnaryT(t, func(f float64) bool { return math.IsInf(f, 0) })
}

// IsInf is the function form of (*Tensor[T]).IsInf.
func IsInf[T DType](t *Tensor[T]) (*Tensor[bool], error) { return t.IsInf() }

// IsFinite returns true where the element is neither NaN nor ±Inf
// (aten::isfinite).
func (t *Tensor[T]) IsFinite() (*Tensor[bool], error) {
	return boolUnaryT(t, func(f float64) bool { return !math.IsNaN(f) && !math.IsInf(f, 0) })
}

// IsFinite is the function form of (*Tensor[T]).IsFinite.
func IsFinite[T DType](t *Tensor[T]) (*Tensor[bool], error) { return t.IsFinite() }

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

// IsClose is the function form of (*Tensor[T]).IsClose.
func IsClose[T DType](t, other *Tensor[T], rtol, atol float64, equalNaN bool) (*Tensor[bool], error) {
	return t.IsClose(other, rtol, atol, equalNaN)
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

// Amax is the function form of (*Tensor[T]).Amax.
func Amax[T DType](t *Tensor[T], dims []int, keepDims bool) (*Tensor[T], error) {
	return t.Amax(dims, keepDims)
}

// Amin returns the minimum over dims (aten::amin); ties scatter like Amax.
func (t *Tensor[T]) Amin(dims []int, keepDims bool) (*Tensor[T], error) {
	return amaxRecord(t, dims, keepDims, false)
}

// Amin is the function form of (*Tensor[T]).Amin.
func Amin[T DType](t *Tensor[T], dims []int, keepDims bool) (*Tensor[T], error) {
	return t.Amin(dims, keepDims)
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

// Median is the function form of (*Tensor[T]).Median.
func Median[T DType](t *Tensor[T]) (*Tensor[T], error) { return t.Median() }

// LogCumSumExp returns log(cumsum(exp(t))) along dim (aten::logcumsumexp),
// the numerically stable shift form (cf. ATen logcumsumexp_forward_kernel):
// with m the running max of the lane prefix and acc the previous log-domain
// result, each step takes
//
//	acc' = m' + log(exp(acc − m') + Σ_new exp(v − m'))
//
// where m' = max(m, v); summing exp(acc−m') in linear space instead of the
// naive log-add keeps both the running-max update and the addition stable.
// Backward is the suffix softmax over each lane: ∂out_k/∂t_j =
// exp(t_j − out_k) for j ≤ k and 0 otherwise, so dx_i sums g_k·exp(t_i−out_k)
// over k ≥ i (triangular; FD-verified).
func (t *Tensor[T]) LogCumSumExp(dim int) (*Tensor[T], error) {
	n := len(t.impl.sizes)
	d := normDim(dim, n)
	if d < 0 {
		return nil, fmt.Errorf("%w: logcumsumexp dim %d of rank %d", ErrDimInvalid, dim, n)
	}
	return record("LogCumSumExp", []*Tensor[T]{t},
		func() (*Tensor[T], error) { return logCumSumExpForward(t, d), nil },
		func(g, out *Tensor[T]) ([]*Tensor[T], error) {
			sizes := t.impl.sizes
			inBases := laneBases(t.impl.offset, sizes, t.impl.strides, d)
			outBases := laneBases(out.impl.offset, sizes, out.impl.strides, d)
			gBases := laneBases(g.impl.offset, sizes, g.impl.strides, d)
			sd, osd, gsd := t.impl.strides[d], out.impl.strides[d], g.impl.strides[d]
			laneLen := sizes[d]
			add, mul, exp := arith[T]().add, arith[T]().mul, fnExp[T]
			gd := make([]T, t.impl.numel)
			for lane := range inBases {
				for i := range laneLen {
					ti := asFloat64(t.impl.data[inBases[lane]+i*sd])
					acc := zeroTyped[T]()
					for k := i; k < laneLen; k++ {
						w := exp(fromFloat64[T](ti - asFloat64(out.impl.data[outBases[lane]+k*osd])))
						acc = add(acc, mul(g.impl.data[gBases[lane]+k*gsd], w))
					}
					gd[inBases[lane]+i*sd] = acc
				}
			}
			return []*Tensor[T]{contigLike(t, gd)}, nil
		})
}

// LogCumSumExp is the function form of (*Tensor[T]).LogCumSumExp.
func LogCumSumExp[T DType](t *Tensor[T], dim int) (*Tensor[T], error) { return t.LogCumSumExp(dim) }

// logCumSumExpForward walks each lane in the stable log-domain recurrence
// described on LogCumSumExp.

func logCumSumExpForward[T DType](t *Tensor[T], d int) *Tensor[T] {
	sizes := t.impl.sizes
	inBases := laneBases(t.impl.offset, sizes, t.impl.strides, d)
	oStrides := contigStrides(sizes)
	outBases := laneBases(0, sizes, oStrides, d)
	sd, osd := t.impl.strides[d], oStrides[d]
	laneLen := sizes[d]
	add, sub := arith[T]().add, arith[T]().sub
	ln, exp := fnLog[T], fnExp[T]
	data := make([]T, product(sizes))
	for lane, base := range inBases {
		var acc, m T
		for j := range laneLen {
			v := t.impl.data[base+j*sd]
			switch {
			case j == 0:
				acc, m = v, v
			case gtAny(any(v), any(m)):
				// 新 max：acc' = v + log(exp(acc−v) + 1)，acc−v = 旧前缀和
				// 相对新 max 的对数余量，恒 ≤ log(laneLen)，无溢出。
				acc = add(v, ln(add(oneTyped[T](), exp(sub(acc, fromFloat64[T](asFloat64(v)))))))
				m = v
			default:
				// m 不变：acc' = m + log(exp(acc−m) + exp(v−m))；acc−m =
				// 旧前缀和相对 m 的对数余量 ≤ log(已见元素数)，稳定。
				mF := fromFloat64[T](asFloat64(m))
				acc = add(mF, ln(add(exp(sub(acc, mF)), exp(sub(v, mF)))))
			}
			data[outBases[lane]+j*osd] = acc
		}
	}
	res := &Tensor[T]{impl: &tensorImpl[T]{data: data}}
	// setSizesAndStrides 不会失败：sizes 复制自合法源。
	_ = res.impl.setSizesAndStrides(sizes, nil)
	return res
}

// TakeAlongDim gathers x along dim at index (aten::take_along_dim). index
// is int64 with x's rank; the d-th dim sizes freely, every other dim is x's
// size or 1 (broadcast, torch semantics). Backward scatter-adds g at the indexed
// positions along d (duplicates accumulate, matching the aten gather
// convention; index is non-differentiable).

func CountNonzero[T DType](t *Tensor[T], dims ...int) (*Tensor[int64], error) {
	n := len(t.impl.sizes)
	drop, err := reduceMask(t.impl.sizes, dims)
	if err != nil {
		return nil, err
	}
	outSizes := make([]int, 0, n)
	for i := range n {
		if !drop[i] {
			outSizes = append(outSizes, t.impl.sizes[i])
		}
	}
	// product(outSizes) ≥ 1：空 outSizes 时 make 仍给 1 个标量槽位，
	// idx[outIndex] 只落在 data[0]。
	data := make([]int64, max(product(outSizes), 1))
	idx := make([]int, n)
	var zero T
	for v := range t.iterSeq() {
		if gtAny(any(v), any(zero)) || gtAny(any(zero), any(v)) {
			data[outIndex(idx, t.impl.sizes, drop)]++
		}
		increment(idx, t.impl.sizes)
	}
	res := &Tensor[int64]{impl: &tensorImpl[int64]{data: data}}
	_ = res.impl.setSizesAndStrides(outSizes, nil)
	return res, nil
}

// CountNonzero is the method form of CountNonzero.
func (t *Tensor[T]) CountNonzero(dims ...int) (*Tensor[int64], error) {
	return CountNonzero(t, dims...)
}
