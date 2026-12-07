package gotorch

import (
	"fmt"
	"math"
)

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
