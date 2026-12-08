package gotorch

import (
	"fmt"
	"math"
)

// logicalFloats collects a tensor's elements in row-major logical order as
// float64 (stride/offset aware).
func logicalFloats[T DType](t *Tensor[T]) []float64 {
	out := make([]float64, 0, t.impl.numel)
	for v := range t.iterSeq() {
		out = append(out, asFloat64(v))
	}
	return out
}

// floatsAsT converts float64 values back into T.
func floatsAsT[T DType](f []float64) []T {
	out := make([]T, len(f))
	for i := range f {
		out[i] = fromFloat64[T](f[i])
	}
	return out
}

// CumProd returns the inclusive cumulative product along dim
// (aten::cumprod). Backward uses the O(n) reverse-cumsum identity
// dx_i = (Σ_{j≥i} g_j·out_j)/x_i when the lane has no zero, else an O(n²)
// direct cofactor computation.
func (t *Tensor[T]) CumProd(dim int) (*Tensor[T], error) {
	n := len(t.impl.sizes)
	d := normDim(dim, n)
	if d < 0 {
		return nil, fmt.Errorf("%w: cumprod dim %d of rank %d", ErrDimInvalid, dim, n)
	}
	return record("CumProd", []*Tensor[T]{t},
		func() (*Tensor[T], error) { return cumprodInto(t, d), nil },
		func(g, out *Tensor[T]) ([]*Tensor[T], error) {
			dx, err := cumprodBackward(t, g, out, d)
			return []*Tensor[T]{dx}, err
		})
}

// CumProd is the function form of (*Tensor[T]).CumProd.
func CumProd[T DType](t *Tensor[T], dim int) (*Tensor[T], error) { return t.CumProd(dim) }

// cumprodInto computes an inclusive prefix product along dim on a contiguous
// clone.
func cumprodInto[T DType](t *Tensor[T], d int) *Tensor[T] {
	res := &Tensor[T]{impl: t.cloneImpl()}
	data := res.impl.data
	stride := res.impl.strides[d]
	size := res.impl.sizes[d]
	mul := arith[T]().mul
	for flat := range len(data) {
		if (flat/stride)%size > 0 {
			data[flat] = mul(data[flat], data[flat-stride])
		}
	}
	return res
}

// cumprodBackward computes the cumulative-product gradient.
//
// shortcut: the zero-free branch is O(n); a lane containing any zero falls
// back to the O(n²)-per-lane direct cofactor path below.
func cumprodBackward[T DType](t, g, out *Tensor[T], d int) (*Tensor[T], error) {
	sizes := t.impl.sizes
	hasZero := false
	for v := range t.iterSeq() {
		if v == zeroTyped[T]() {
			hasZero = true
			break
		}
	}
	if !hasZero {
		go_, err := binaryOp(nil, g, out, arith[T]().mul)
		if err != nil {
			return nil, err
		}
		s := reverseCumSumInto(go_, d)
		return binaryOp(nil, s, t, arith[T]().div)
	}
	xv, gv, ov := logicalT(t), logicalT(g), logicalT(out)
	cs := contigStrides(sizes)
	sd := cs[d]
	size := sizes[d]
	add, mul, div := arith[T]().add, arith[T]().mul, arith[T]().div
	data := make([]T, len(xv))
	for f := range data {
		pos := (f / sd) % size
		base := f - pos*sd
		if xv[f] != zeroTyped[T]() {
			var s T
			for j := pos; j < size; j++ {
				at := base + j*sd
				s = add(s, mul(gv[at], ov[at]))
			}
			data[f] = div(s, xv[f])
			continue
		}
		var s T
		for j := pos; j < size; j++ {
			p := oneTyped[T]()
			for k := 0; k <= j; k++ {
				if k != pos {
					p = mul(p, xv[base+k*sd])
				}
			}
			s = add(s, mul(gv[base+j*sd], p))
		}
		data[f] = s
	}
	res := &Tensor[T]{impl: &tensorImpl[T]{data: data}}
	_ = res.impl.setSizesAndStrides(sizes, nil)
	return res, nil
}

// logicalT collects a tensor's elements in row-major logical order.
func logicalT[T DType](t *Tensor[T]) []T {
	out := make([]T, 0, t.impl.numel)
	for v := range t.iterSeq() {
		out = append(out, v)
	}
	return out
}

// Std returns the standard deviation over dims (aten::std.correction):
// sqrt(Var). unbiased divides by N-1, otherwise N. Backward chains the
// variance gradient through 1/(2·std), taking 0 where std is 0.
func (t *Tensor[T]) Std(dims []int, unbiased bool) (*Tensor[T], error) {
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
		return nil, fmt.Errorf("%w: std of empty reduction", ErrShapeMismatch)
	}
	corr := 0
	if unbiased {
		corr = 1
	}
	denom := float64(n - corr)
	var stdVals, meanVals []float64
	return record("Std", []*Tensor[T]{t},
		func() (*Tensor[T], error) {
			mk, out, err := varForward(t, drop, n, denom, keepShape, outShape)
			if err != nil {
				return nil, err
			}
			meanVals = logicalFloats(mk)
			vs := logicalFloats(out)
			stdVals = make([]float64, len(vs))
			data := make([]T, len(vs))
			for i := range vs {
				stdVals[i] = math.Sqrt(vs[i])
				data[i] = fromFloat64[T](stdVals[i])
			}
			return tensorFrom(data, outShape)
		},
		func(g, _ *Tensor[T]) ([]*Tensor[T], error) {
			data := make([]T, t.impl.numel)
			idx := make([]int, len(sizes))
			i := 0
			for v := range t.iterSeq() {
				of := outIndex(idx, sizes, drop)
				var dx float64
				if stdVals[of] != 0 {
					dx = asFloat64(flatValue(g, of)) * (asFloat64(v) - meanVals[of]) / (stdVals[of] * denom)
				}
				data[i] = fromFloat64[T](dx)
				increment(idx, sizes)
				i++
			}
			ga, err := tensorFrom(data, sizes)
			return []*Tensor[T]{ga}, err
		})
}

// Std is the function form of (*Tensor[T]).Std.
func Std[T DType](t *Tensor[T], dims []int, unbiased bool) (*Tensor[T], error) {
	return t.Std(dims, unbiased)
}
