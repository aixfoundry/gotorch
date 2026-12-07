package gotorch

import (
	"fmt"
	"math"
	"slices"
)

// Meshgrid builds coordinate grids from N 1-D tensors (aten::meshgrid),
// returning N tensors each of shape [s1, ..., sN]. indexing "ij" (the
// default) varies the k-th input along output dim k; "xy" swaps the first
// two output dims. No gradient: the outputs are index bookkeeping, matching
// aten::meshgrid's non-differentiable outputs.
func Meshgrid[T DType](tensors []*Tensor[T], indexing ...string) ([]*Tensor[T], error) {
	if len(tensors) == 0 {
		return nil, fmt.Errorf("%w: meshgrid needs at least one tensor", ErrShapeMismatch)
	}
	mode := "ij"
	if len(indexing) > 0 {
		mode = indexing[0]
	}
	if mode != "ij" && mode != "xy" {
		return nil, fmt.Errorf("%w: meshgrid indexing %q (want ij or xy)", ErrDimInvalid, mode)
	}
	sizes := make([]int, len(tensors))
	for k, tk := range tensors {
		if len(tk.impl.sizes) != 1 {
			return nil, fmt.Errorf("%w: meshgrid expects 1-D tensors, input %d has rank %d", ErrShapeMismatch, k, len(tk.impl.sizes))
		}
		sizes[k] = tk.impl.sizes[0]
	}
	outSizes := append([]int(nil), sizes...)
	if mode == "xy" && len(sizes) >= 2 {
		outSizes[0], outSizes[1] = outSizes[1], outSizes[0]
	}
	// varyDim maps input k to the output dim holding its values.
	varyDim := func(k int) int {
		if mode == "xy" && len(sizes) >= 2 {
			switch k {
			case 0:
				return 1
			case 1:
				return 0
			}
		}
		return k
	}
	numel := product(outSizes)
	outs := make([]*Tensor[T], len(tensors))
	for k, tk := range tensors {
		data := make([]T, numel)
		idx := make([]int, len(outSizes))
		sd := tk.impl.strides[0]
		for flat := range numel {
			data[flat] = tk.impl.data[tk.impl.offset+idx[varyDim(k)]*sd]
			increment(idx, outSizes)
		}
		out, err := tensorFrom(data, outSizes)
		if err != nil {
			return nil, err
		}
		outs[k] = out
	}
	return outs, nil
}

// Trace returns the sum of the main diagonal of a 2-D tensor (aten::trace).
// Backward scatters the scalar gradient onto the diagonal (identity mask).
func (t *Tensor[T]) Trace() (*Tensor[T], error) {
	if len(t.impl.sizes) != 2 {
		return nil, fmt.Errorf("%w: trace expects 2-D, got rank %d", ErrDimInvalid, len(t.impl.sizes))
	}
	rows, cols := t.impl.sizes[0], t.impl.sizes[1]
	n := min(rows, cols)
	return record("Trace", []*Tensor[T]{t},
		func() (*Tensor[T], error) {
			acc := arith[T]().add
			sum := zeroTyped[T]()
			for i := range n {
				sum = acc(sum, t.impl.data[t.impl.offset+i*t.impl.strides[0]+i*t.impl.strides[1]])
			}
			return scalarTensor(sum), nil
		},
		func(g, _ *Tensor[T]) ([]*Tensor[T], error) {
			gv := g.impl.data[g.impl.offset]
			gd := make([]T, n)
			for i := range gd {
				gd[i] = gv
			}
			g1, err := tensorFrom(gd, []int{n})
			if err != nil {
				return nil, err
			}
			ga, err := diagScatter(g1, rows, cols, 0)
			return []*Tensor[T]{ga}, err
		})
}

// Diagonal returns the diagonal of dims dim1, dim2 (aten::diagonal): the
// selected elements are gathered into a trailing dim while dim1/dim2 drop
// out. Backward scatters the gradient back onto the diagonal positions.
func (t *Tensor[T]) Diagonal(offset, dim1, dim2 int) (*Tensor[T], error) {
	n := len(t.impl.sizes)
	d1, d2 := normDim(dim1, n), normDim(dim2, n)
	if d1 < 0 || d2 < 0 {
		return nil, fmt.Errorf("%w: diagonal dims %d,%d of rank %d", ErrDimInvalid, dim1, dim2, n)
	}
	if d1 == d2 {
		return nil, fmt.Errorf("%w: diagonal dims %d and %d identical", ErrDimInvalid, dim1, dim2)
	}
	rowOff, colOff := 0, 0
	if offset >= 0 {
		colOff = offset
	} else {
		rowOff = -offset
	}
	diagLen := min(t.impl.sizes[d1]-rowOff, t.impl.sizes[d2]-colOff)
	if diagLen < 0 {
		diagLen = 0
	}
	kept := make([]int, 0, n-2)
	for i := range n {
		if i != d1 && i != d2 {
			kept = append(kept, i)
		}
	}
	keptSizes := make([]int, len(kept))
	for j, k := range kept {
		keptSizes[j] = t.impl.sizes[k]
	}
	outSizes := append(append([]int(nil), keptSizes...), diagLen)
	keptStrides := make([]int, len(kept))
	for j, k := range kept {
		keptStrides[j] = t.impl.strides[k]
	}
	sd1, sd2 := t.impl.strides[d1], t.impl.strides[d2]
	return record("Diagonal", []*Tensor[T]{t},
		func() (*Tensor[T], error) {
			data := make([]T, product(outSizes))
			diagEnumerate(keptSizes, keptStrides, diagLen, func(base, i, flat int) {
				data[flat] = t.impl.data[t.impl.offset+base+(i+rowOff)*sd1+(i+colOff)*sd2]
			})
			return tensorFrom(data, outSizes)
		},
		func(g, _ *Tensor[T]) ([]*Tensor[T], error) {
			data := make([]T, t.impl.numel)
			cs := contigStrides(t.impl.sizes)
			cStrides := make([]int, len(kept))
			for j, k := range kept {
				cStrides[j] = cs[k]
			}
			diagEnumerate(keptSizes, cStrides, diagLen, func(base, i, flat int) {
				data[base+(i+rowOff)*cs[d1]+(i+colOff)*cs[d2]] = g.impl.data[g.impl.offset+flat]
			})
			return []*Tensor[T]{contigLike(t, data)}, nil
		})
}

// diagEnumerate walks the kept dims row-major with the diagonal index
// innermost, emitting (keptBase, diagIdx, outFlat) per element.
func diagEnumerate(keptSizes, keptStrides []int, diagLen int, emit func(base, i, flat int)) {
	ki := make([]int, len(keptSizes))
	flat := 0
	for {
		base := 0
		for j := range ki {
			base += ki[j] * keptStrides[j]
		}
		for i := range diagLen {
			emit(base, i, flat)
			flat++
		}
		wrap := true
		for j := len(ki) - 1; j >= 0; j-- {
			ki[j]++
			if ki[j] < keptSizes[j] {
				wrap = false
				break
			}
			ki[j] = 0
		}
		if wrap {
			return
		}
	}
}

// CumMax returns the running maximum along dim with the index of the first
// position attaining it (aten::cummax; ties resolve to the earliest index).
// Values are differentiable — the gradient scatters through the indices;
// the indices are not.
func (t *Tensor[T]) CumMax(dim int) (*Tensor[T], *Tensor[int64], error) {
	return t.cumExtreme("CumMax", dim, true)
}

// CumMin is the running-minimum counterpart (aten::cummin).
func (t *Tensor[T]) CumMin(dim int) (*Tensor[T], *Tensor[int64], error) {
	return t.cumExtreme("CumMin", dim, false)
}

// cumExtreme is the shared cummax/cummin implementation.
func (t *Tensor[T]) cumExtreme(name string, dim int, maximize bool) (*Tensor[T], *Tensor[int64], error) {
	n := len(t.impl.sizes)
	d := normDim(dim, n)
	if d < 0 {
		return nil, nil, fmt.Errorf("%w: cummax/cummin dim %d of rank %d", ErrDimInvalid, dim, n)
	}
	var idx *Tensor[int64]
	values, err := record(name, []*Tensor[T]{t},
		func() (*Tensor[T], error) {
			v, ix := cumExtremeForward(t, d, maximize)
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

// cumExtremeForward computes the running extremum per lane, keeping the
// first index attaining it (strict comparison keeps ties at the earliest).
func cumExtremeForward[T DType](t *Tensor[T], d int, maximize bool) (*Tensor[T], *Tensor[int64]) {
	sizes := t.impl.sizes
	laneLen := sizes[d]
	inBases := laneBases(t.impl.offset, sizes, t.impl.strides, d)
	outStrides := contigStrides(sizes)
	outBases := laneBases(0, sizes, outStrides, d)
	sd, osd := t.impl.strides[d], outStrides[d]
	data := make([]T, product(sizes))
	ix := make([]int64, product(sizes))
	for lane, base := range inBases {
		var best T
		bestIdx := 0
		for j := range laneLen {
			v := t.impl.data[base+j*sd]
			if j == 0 {
				best = v
			} else if maximize {
				if gtAny(any(v), any(best)) {
					best, bestIdx = v, j
				}
			} else if ltAny(any(v), any(best)) {
				best, bestIdx = v, j
			}
			data[outBases[lane]+j*osd] = best
			ix[outBases[lane]+j*osd] = int64(bestIdx)
		}
	}
	out := &Tensor[T]{impl: &tensorImpl[T]{data: data}}
	// setSizesAndStrides 不会失败：sizes 复制自合法源。
	_ = out.impl.setSizesAndStrides(sizes, nil)
	ixT := &Tensor[int64]{impl: &tensorImpl[int64]{data: ix}}
	_ = ixT.impl.setSizesAndStrides(sizes, nil)
	return out, ixT
}

// Dist returns the p-norm of (self − other) as a 0-dim tensor (aten::dist).
// p must be 1, 2 or +Inf. Backward reuses the norm gradient on the
// difference, negated for other.
func (t *Tensor[T]) Dist(other *Tensor[T], p float64) (*Tensor[T], error) {
	if p != 1 && p != 2 && !math.IsInf(p, 1) {
		return nil, fmt.Errorf("%w: dist p=%v (supported 1, 2, +Inf)", ErrShapeMismatch, p)
	}
	var diff *Tensor[T]
	var vals, maxAbs []float64
	allDropped := func(d *Tensor[T]) []bool {
		m := make([]bool, len(d.impl.sizes))
		for i := range m {
			m[i] = true
		}
		return m
	}
	return record("Dist", []*Tensor[T]{t, other},
		func() (*Tensor[T], error) {
			d, err := binaryOp(nil, t, other, arith[T]().sub)
			if err != nil {
				return nil, err
			}
			diff = d
			out, v, m, err := normForward(d, allDropped(d), []int{}, []int{}, p, false)
			vals, maxAbs = v, m
			return out, err
		},
		func(g, _ *Tensor[T]) ([]*Tensor[T], error) {
			gds, err := normBackward(g, diff, allDropped(diff), vals, maxAbs, p)
			if err != nil {
				return nil, err
			}
			gd := gds[0]
			gn, err := unary(gd, fnNeg[T])
			return []*Tensor[T]{gd, gn}, err
		})
}

// Cross computes the 3-D vector cross product of self and other along dim
// (aten::linalg_cross). Shapes must match and the cross dim must have size
// 3. Backward uses the cross-product antisymmetry (torch convention,
// FD-verified): da = other×g, db = g×self.
func (t *Tensor[T]) Cross(other *Tensor[T], dim int) (*Tensor[T], error) {
	n := len(t.impl.sizes)
	d := normDim(dim, n)
	if d < 0 {
		return nil, fmt.Errorf("%w: cross dim %d of rank %d", ErrDimInvalid, dim, n)
	}
	if !slices.Equal(t.impl.sizes, other.impl.sizes) {
		return nil, fmt.Errorf("%w: cross %v vs %v", ErrShapeMismatch, t.impl.sizes, other.impl.sizes)
	}
	if t.impl.sizes[d] != 3 {
		return nil, fmt.Errorf("%w: cross dim %d has size %d (want 3)", ErrShapeMismatch, d, t.impl.sizes[d])
	}
	return record("Cross", []*Tensor[T]{t, other},
		func() (*Tensor[T], error) { return crossInto(t, other, d), nil },
		func(g, _ *Tensor[T]) ([]*Tensor[T], error) {
			return []*Tensor[T]{crossInto(other, g, d), crossInto(g, t, d)}, nil
		})
}

// crossInto evaluates a×b along dim on a fresh contiguous tensor.
func crossInto[T DType](a, b *Tensor[T], d int) *Tensor[T] {
	sizes := a.impl.sizes
	aBases := laneBases(a.impl.offset, sizes, a.impl.strides, d)
	bBases := laneBases(b.impl.offset, sizes, b.impl.strides, d)
	oStrides := contigStrides(sizes)
	oBases := laneBases(0, sizes, oStrides, d)
	sd, bsd, osd := a.impl.strides[d], b.impl.strides[d], oStrides[d]
	mul, sub := arith[T]().mul, arith[T]().sub
	data := make([]T, product(sizes))
	for lane := range aBases {
		a0 := a.impl.data[aBases[lane]]
		a1 := a.impl.data[aBases[lane]+sd]
		a2 := a.impl.data[aBases[lane]+2*sd]
		b0 := b.impl.data[bBases[lane]]
		b1 := b.impl.data[bBases[lane]+bsd]
		b2 := b.impl.data[bBases[lane]+2*bsd]
		data[oBases[lane]] = sub(mul(a1, b2), mul(a2, b1))
		data[oBases[lane]+osd] = sub(mul(a2, b0), mul(a0, b2))
		data[oBases[lane]+2*osd] = sub(mul(a0, b1), mul(a1, b0))
	}
	return contigLike(a, data)
}

// Renorm rescales every sub-tensor along dim whose p-norm (computed over all
// other dims) exceeds maxnorm down to exactly maxnorm (aten::renorm). p must
// be 1, 2 or +Inf and maxnorm positive. Backward follows the aten
// renorm_backward formula with invnorm = 1/(norm+1e-7):
//
//	norm > maxnorm → maxnorm·invnorm·(grad − invnorm·nb),  else grad
//
// where nb is the norm gradient carrying Σ_reduce(self·grad) upstream.
func (t *Tensor[T]) Renorm(p float64, dim int, maxnorm float64) (*Tensor[T], error) {
	if p != 1 && p != 2 && !math.IsInf(p, 1) {
		return nil, fmt.Errorf("%w: renorm p=%v (supported 1, 2, +Inf)", ErrShapeMismatch, p)
	}
	if maxnorm <= 0 {
		return nil, fmt.Errorf("%w: renorm maxnorm %v (want > 0)", ErrShapeMismatch, maxnorm)
	}
	n := len(t.impl.sizes)
	d := normDim(dim, n)
	if d < 0 {
		return nil, fmt.Errorf("%w: renorm dim %d of rank %d", ErrDimInvalid, dim, n)
	}
	reduceDims := make([]int, 0, n-1)
	for i := range n {
		if i != d {
			reduceDims = append(reduceDims, i)
		}
	}
	sizes := t.impl.sizes
	drop, err := reduceMask(sizes, reduceDims)
	if err != nil {
		return nil, err
	}
	keepShape := make([]int, n)
	for i := range n {
		if drop[i] {
			keepShape[i] = 1
		} else {
			keepShape[i] = sizes[i]
		}
	}
	var vals, maxAbs []float64
	return record("Renorm", []*Tensor[T]{t},
		func() (*Tensor[T], error) {
			_, ns, ma, err := normForward(t, drop, keepShape, nil, p, true)
			if err != nil {
				return nil, err
			}
			vals, maxAbs = ns, ma
			data := make([]T, t.impl.numel)
			idx := make([]int, n)
			i := 0
			for x := range t.iterSeq() {
				nv := vals[outIndex(idx, sizes, drop)]
				if nv > maxnorm {
					data[i] = scaleFloat(x, maxnorm/nv)
				} else {
					data[i] = x
				}
				i++
				increment(idx, sizes)
			}
			return contigLike(t, data), nil
		},
		func(g, _ *Tensor[T]) ([]*Tensor[T], error) {
			prod, err := binaryOp(nil, t, g, arith[T]().mul)
			if err != nil {
				return nil, err
			}
			gradOut, err := reduceKeep(prod, reduceDims, true, addRed[T])
			if err != nil {
				return nil, err
			}
			nbs, err := normBackward(gradOut, t, drop, vals, maxAbs, p)
			if err != nil {
				return nil, err
			}
			nb := nbs[0]
			data := make([]T, t.impl.numel)
			idx := make([]int, n)
			i := 0
			for gv := range g.iterSeq() {
				of := outIndex(idx, sizes, drop)
				if nv := vals[of]; nv > maxnorm {
					inv := 1 / (nv + 1e-7)
					// nb has self's shape; read the same logical position.
					nbv := asFloat64(flatValue(nb, i))
					data[i] = fromFloat64[T](maxnorm * inv * (asFloat64(gv) - inv*nbv))
				} else {
					data[i] = gv
				}
				i++
				increment(idx, sizes)
			}
			return []*Tensor[T]{contigLike(t, data)}, nil
		})
}

// ClampMin clamps to at least min (aten::clamp_min). Backward passes the
// gradient only where self > min (strict, per torch).
func (t *Tensor[T]) ClampMin(min T) (*Tensor[T], error) {
	return record("ClampMin", []*Tensor[T]{t},
		func() (*Tensor[T], error) {
			return unary(t, func(v T) T {
				if gtAny(any(min), any(v)) {
					return min
				}
				return v
			})
		},
		func(g, _ *Tensor[T]) ([]*Tensor[T], error) {
			ga, err := binaryOp(nil, g, t, func(a, x T) T {
				if gtAny(any(x), any(min)) {
					return a
				}
				return zeroTyped[T]()
			})
			return []*Tensor[T]{ga}, err
		})
}

// ClampMax clamps to at most max (aten::clamp_max). Backward passes the
// gradient only where self < max (strict, per torch).
func (t *Tensor[T]) ClampMax(max T) (*Tensor[T], error) {
	return record("ClampMax", []*Tensor[T]{t},
		func() (*Tensor[T], error) {
			return unary(t, func(v T) T {
				if gtAny(any(v), any(max)) {
					return max
				}
				return v
			})
		},
		func(g, _ *Tensor[T]) ([]*Tensor[T], error) {
			ga, err := binaryOp(nil, g, t, func(a, x T) T {
				if ltAny(any(x), any(max)) {
					return a
				}
				return zeroTyped[T]()
			})
			return []*Tensor[T]{ga}, err
		})
}

// PowS raises self to a scalar exponent (aten::pow.Scalar) by broadcasting
// the scalar to a constant 0-dim tensor and reusing the tensor Pow node,
// so the gradient flows only to self.
func (t *Tensor[T]) PowS(exponent T) (*Tensor[T], error) {
	return t.Pow(scalarTensor(exponent))
}
