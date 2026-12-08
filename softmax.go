package gotorch

import (
	"fmt"
	"math"
)

// Softmax/LogSoftmax transcribed from torch/nn/functional.py softmax
// (functional.py:2223) and log_softmax (functional.py:2340): both reduce over
// one normalized dim, subtracting the per-slice max for stability (the
// _log_softmax / softmax CPU kernels).

// Softmax computes exp(x−max)/Σ exp(x−max) along dim (aten::softmax).
// Backward is the standard softmax Jacobian per slice: dx = out·(g − Σ(out·g))
// (derivatives.yaml softmax.dim_int with the sum folded to one dim).
func (t *Tensor[T]) Softmax(dim int) (*Tensor[T], error) {
	sizes := t.impl.sizes
	n := len(sizes)
	d := normDim(dim, n)
	if d < 0 {
		return nil, fmt.Errorf("%w: softmax dim %d of rank %d", ErrDimInvalid, dim, n)
	}
	if t.impl.numel == 0 {
		return nil, fmt.Errorf("%w: softmax of empty tensor", ErrShapeMismatch)
	}
	dn := sizes[d]
	outer := product(sizes[:d])
	inner := product(sizes[d+1:])
	var outData []T
	return record("Softmax", []*Tensor[T]{t},
		func() (*Tensor[T], error) {
			xf := logicalFloats(t)
			outData = make([]T, len(xf))
			for o := range outer {
				for i := range inner {
					base := (o*dn)*inner + i
					mx := xf[base]
					for j := 1; j < dn; j++ {
						mx = max(mx, xf[base+j*inner])
					}
					var sum float64
					for j := range dn {
						v := math.Exp(xf[base+j*inner] - mx)
						outData[base+j*inner] = fromFloat64[T](v)
						sum += v
					}
					for j := range dn {
						p := base + j*inner
						outData[p] = fromFloat64[T](asFloat64(outData[p]) / sum)
					}
				}
			}
			return tensorFrom(outData, sizes)
		},
		func(g, _ *Tensor[T]) ([]*Tensor[T], error) {
			// dx_j = p_j·(g_j − Σ_k p_k·g_k) per slice along dim.
			gf := logicalFloats(g)
			gx := make([]T, len(gf))
			for o := range outer {
				for i := range inner {
					base := (o*dn)*inner + i
					var dot float64
					for j := range dn {
						dot += asFloat64(outData[base+j*inner]) * gf[base+j*inner]
					}
					for j := range dn {
						p := base + j*inner
						gx[p] = fromFloat64[T](asFloat64(outData[p]) * (gf[p] - dot))
					}
				}
			}
			gxt, err := tensorFrom(gx, sizes)
			return []*Tensor[T]{gxt}, err
		})
}

// Softmax is the function form of (*Tensor[T]).Softmax.
func Softmax[T DType](t *Tensor[T], dim int) (*Tensor[T], error) { return t.Softmax(dim) }

// LogSoftmax computes x − max − log Σ exp(x − max) along dim
// (aten::log_softmax, stable form). Backward per derivatives.yaml
// _log_softmax_backward_data: dx = g − softmax(x)·Σ g per slice.
func (t *Tensor[T]) LogSoftmax(dim int) (*Tensor[T], error) {
	sizes := t.impl.sizes
	n := len(sizes)
	d := normDim(dim, n)
	if d < 0 {
		return nil, fmt.Errorf("%w: log_softmax dim %d of rank %d", ErrDimInvalid, dim, n)
	}
	if t.impl.numel == 0 {
		return nil, fmt.Errorf("%w: log_softmax of empty tensor", ErrShapeMismatch)
	}
	dn := sizes[d]
	outer := product(sizes[:d])
	inner := product(sizes[d+1:])
	// probs saves softmax(x) so backward needs no recompute.
	var probs []float64
	return record("LogSoftmax", []*Tensor[T]{t},
		func() (*Tensor[T], error) {
			xf := logicalFloats(t)
			out := make([]T, len(xf))
			probs = make([]float64, len(xf))
			for o := range outer {
				for i := range inner {
					base := (o*dn)*inner + i
					mx := xf[base]
					for j := 1; j < dn; j++ {
						mx = max(mx, xf[base+j*inner])
					}
					var sum float64
					for j := range dn {
						sum += math.Exp(xf[base+j*inner] - mx)
					}
					logZ := mx + math.Log(sum)
					for j := range dn {
						p := base + j*inner
						probs[p] = math.Exp(xf[p] - logZ)
						out[p] = fromFloat64[T](xf[p] - logZ)
					}
				}
			}
			return tensorFrom(out, sizes)
		},
		func(g, _ *Tensor[T]) ([]*Tensor[T], error) {
			gf := logicalFloats(g)
			gx := make([]T, len(gf))
			for o := range outer {
				for i := range inner {
					base := (o*dn)*inner + i
					var s float64
					for j := range dn {
						s += gf[base+j*inner]
					}
					for j := range dn {
						p := base + j*inner
						gx[p] = fromFloat64[T](gf[p] - probs[p]*s)
					}
				}
			}
			gxt, err := tensorFrom(gx, sizes)
			return []*Tensor[T]{gxt}, err
		})
}

// LogSoftmax is the function form of (*Tensor[T]).LogSoftmax.
func LogSoftmax[T DType](t *Tensor[T], dim int) (*Tensor[T], error) { return t.LogSoftmax(dim) }
