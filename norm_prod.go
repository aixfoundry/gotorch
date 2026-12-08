package gotorch

import (
	"fmt"
	"math"
)

// Norm returns the p-norm over dims (aten::norm.ScalarOpt_dim). Supported p
// values are 1, 2 and +Inf; anything else errors. keepdims keeps the reduced
// dims as size 1. Backward is the analytic gradient; p=2 takes 0 at x=0.
func (t *Tensor[T]) Norm(p float64, dims []int, keepdims bool) (*Tensor[T], error) {
	if p != 1 && p != 2 && !math.IsInf(p, 1) {
		return nil, fmt.Errorf("%w: norm p=%v (supported 1, 2, +Inf)", ErrShapeMismatch, p)
	}
	sizes := t.impl.sizes
	drop, err := reduceMask(sizes, dims)
	if err != nil {
		return nil, err
	}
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
	var vals, maxAbs []float64
	return record("Norm", []*Tensor[T]{t},
		func() (*Tensor[T], error) {
			out, v, m, err := normForward(t, drop, keepShape, outShape, p, keepdims)
			vals, maxAbs = v, m
			return out, err
		},
		func(g, _ *Tensor[T]) ([]*Tensor[T], error) {
			return normBackward(g, t, drop, vals, maxAbs, p)
		})
}

// Norm is the function form of (*Tensor[T]).Norm.
func Norm[T DType](t *Tensor[T], p float64, dims []int, keepdims bool) (*Tensor[T], error) {
	return t.Norm(p, dims, keepdims)
}

// normForward computes the norm values (flat over the output slots) and, for
// p=+Inf, the per-slot max absolute value.
func normForward[T DType](t *Tensor[T], drop []bool, keepShape, outShape []int, p float64, keepdims bool) (*Tensor[T], []float64, []float64, error) {
	sizes := t.impl.sizes
	outNum := product(keepShape)
	sums := make([]float64, outNum)
	maxAbs := make([]float64, outNum)
	seen := make([]bool, outNum)
	idx := make([]int, len(sizes))
	for v := range t.iterSeq() {
		of := outIndex(idx, sizes, drop)
		a := math.Abs(asFloat64(v))
		switch {
		case p == 1:
			sums[of] += a
		case p == 2:
			sums[of] += a * a
		default:
			if !seen[of] || a > maxAbs[of] {
				maxAbs[of], seen[of] = a, true
			}
		}
		increment(idx, sizes)
	}
	vals := make([]float64, outNum)
	data := make([]T, outNum)
	for i := range vals {
		switch {
		case p == 1:
			vals[i] = sums[i]
		case p == 2:
			vals[i] = math.Sqrt(sums[i])
		default:
			vals[i] = maxAbs[i]
		}
		data[i] = fromFloat64[T](vals[i])
	}
	outKeep, err := tensorFrom(data, keepShape)
	if err != nil {
		return nil, nil, nil, err
	}
	if keepdims {
		return outKeep, vals, maxAbs, nil
	}
	out := &Tensor[T]{impl: &tensorImpl[T]{data: data}}
	_ = out.impl.setSizesAndStrides(outShape, nil)
	return out, vals, maxAbs, nil
}

// normBackward computes the analytic norm gradient.
func normBackward[T DType](g *Tensor[T], t *Tensor[T], drop []bool, vals, maxAbs []float64, p float64) ([]*Tensor[T], error) {
	sizes := t.impl.sizes
	data := make([]T, t.impl.numel)
	idx := make([]int, len(sizes))
	i := 0
	for v := range t.iterSeq() {
		of := outIndex(idx, sizes, drop)
		gv := asFloat64(flatValue(g, of))
		x := asFloat64(v)
		var d float64
		switch {
		case p == 1:
			d = gv * signFloat(x)
		case p == 2:
			if vals[of] != 0 {
				d = gv * x / vals[of]
			}
		default:
			if maxAbs[of] > 0 && math.Abs(x) == maxAbs[of] {
				d = gv * signFloat(x)
			}
		}
		data[i] = fromFloat64[T](d)
		increment(idx, sizes)
		i++
	}
	ga, err := tensorFrom(data, sizes)
	return []*Tensor[T]{ga}, err
}

// signFloat returns -1, 0 or +1.
func signFloat(x float64) float64 {
	switch {
	case x > 0:
		return 1
	case x < 0:
		return -1
	default:
		return 0
	}
}

// Prod returns the product of all elements as a 0-dim tensor (aten::prod).
// Backward computes each cofactor as the product of the other elements, which
// stays exact when some inputs are zero.
//
// shortcut: backward is O(n²), recomputing each cofactor directly; replace
// with prefix/suffix products if Prod is used on large tensors.
func (t *Tensor[T]) Prod() (*Tensor[T], error) {
	vals := make([]T, 0, t.impl.numel)
	for v := range t.iterSeq() {
		vals = append(vals, v)
	}
	return record("Prod", []*Tensor[T]{t},
		func() (*Tensor[T], error) {
			mul := arith[T]().mul
			p := oneTyped[T]()
			for _, v := range vals {
				p = mul(p, v)
			}
			return scalarTensor(p), nil
		},
		func(g, _ *Tensor[T]) ([]*Tensor[T], error) {
			gv, err := g.Item()
			if err != nil {
				return nil, err
			}
			mul := arith[T]().mul
			data := make([]T, len(vals))
			for i := range vals {
				p := oneTyped[T]()
				for j := range vals {
					if i != j {
						p = mul(p, vals[j])
					}
				}
				data[i] = mul(gv, p)
			}
			ga, err := tensorFrom(data, t.impl.sizes)
			return []*Tensor[T]{ga}, err
		})
}

// Prod is the function form of (*Tensor[T]).Prod.
func Prod[T DType](t *Tensor[T]) (*Tensor[T], error) { return t.Prod() }
