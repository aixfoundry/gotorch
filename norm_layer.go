package gotorch

import (
	"fmt"
	"math"
	"slices"
)

// LayerNorm normalizes the last len(normalizedShape) dims of x over all
// leading (batch) dims, then applies the optional affine transform
// (aten::layer_norm). Variance is biased (divide by N); the standard deviation
// is sqrt(var+eps). weight/bias, when non-nil, must match normalizedShape.
//
// Backward uses the closed form
//
//	dx = (dxhat - mean(dxhat) - xhat*mean(dxhat*xhat)) / sqrt(var+eps)
//
// with dxhat = g*weight; weight and bias gradients are summed over the batch
// dims.
func LayerNorm[T DType](x *Tensor[T], normalizedShape []int, weight, bias *Tensor[T], eps float64) (*Tensor[T], error) {
	sizes := x.impl.sizes
	r := len(sizes)
	k := len(normalizedShape)
	if k == 0 || k > r {
		return nil, fmt.Errorf("%w: layer_norm normalizedShape %v for rank %d", ErrShapeMismatch, normalizedShape, r)
	}
	if !slices.Equal(sizes[r-k:], normalizedShape) {
		return nil, fmt.Errorf("%w: layer_norm normalizedShape %v vs %v", ErrShapeMismatch, normalizedShape, sizes[r-k:])
	}
	if weight != nil && !slices.Equal(weight.impl.sizes, normalizedShape) {
		return nil, fmt.Errorf("%w: layer_norm weight %v vs %v", ErrShapeMismatch, weight.impl.sizes, normalizedShape)
	}
	if bias != nil && !slices.Equal(bias.impl.sizes, normalizedShape) {
		return nil, fmt.Errorf("%w: layer_norm bias %v vs %v", ErrShapeMismatch, bias.impl.sizes, normalizedShape)
	}
	M := product(sizes[:r-k])
	N := product(normalizedShape)
	inputs := []*Tensor[T]{x}
	if weight != nil {
		inputs = append(inputs, weight)
	}
	if bias != nil {
		inputs = append(inputs, bias)
	}
	var xhat, stdv []float64
	return record("LayerNorm", inputs,
		func() (*Tensor[T], error) {
			out, xh, st, err := layerNormForward(x, M, N, weight, bias, eps)
			xhat, stdv = xh, st
			return out, err
		},
		func(g, _ *Tensor[T]) ([]*Tensor[T], error) {
			return layerNormBackward(g, xhat, stdv, M, N, sizes, normalizedShape, weight, bias), nil
		})
}

// LayerNorm is the method form of LayerNorm.
func (x *Tensor[T]) LayerNorm(normalizedShape []int, weight, bias *Tensor[T], eps float64) (*Tensor[T], error) {
	return LayerNorm(x, normalizedShape, weight, bias, eps)
}

// layerNormForward computes the normalized affine output plus the saved xhat
// and per-row std used by backward.
func layerNormForward[T DType](x *Tensor[T], M, N int, weight, bias *Tensor[T], eps float64) (*Tensor[T], []float64, []float64, error) {
	xf := logicalFloats(x)
	var wf, bf []float64
	if weight != nil {
		wf = logicalFloats(weight)
	}
	if bias != nil {
		bf = logicalFloats(bias)
	}
	xhat := make([]float64, len(xf))
	stdv := make([]float64, M)
	data := make([]T, len(xf))
	for m := range M {
		base := m * N
		var sum float64
		for n := range N {
			sum += xf[base+n]
		}
		mean := sum / float64(N)
		var vsum float64
		for n := range N {
			d := xf[base+n] - mean
			vsum += d * d
		}
		std := math.Sqrt(vsum/float64(N) + eps)
		stdv[m] = std
		for n := range N {
			xh := (xf[base+n] - mean) / std
			xhat[base+n] = xh
			v := xh
			if wf != nil {
				v *= wf[n]
			}
			if bf != nil {
				v += bf[n]
			}
			data[base+n] = fromFloat64[T](v)
		}
	}
	out, err := tensorFrom(data, x.impl.sizes)
	return out, xhat, stdv, err
}

// layerNormBackward computes dx and the (optional) weight/bias gradients.
func layerNormBackward[T DType](g *Tensor[T], xhat, stdv []float64, M, N int, xSizes, normalizedShape []int, weight, bias *Tensor[T]) []*Tensor[T] {
	gf := logicalFloats(g)
	var wf []float64
	if weight != nil {
		wf = logicalFloats(weight)
	}
	dx := make([]T, len(gf))
	var gwAcc, gbAcc []float64
	if weight != nil {
		gwAcc = make([]float64, N)
	}
	if bias != nil {
		gbAcc = make([]float64, N)
	}
	dxhat := make([]float64, N)
	for m := range M {
		base := m * N
		var s1, s2 float64
		for n := range N {
			dh := gf[base+n]
			if wf != nil {
				dh *= wf[n]
			}
			dxhat[n] = dh
			s1 += dh
			s2 += dh * xhat[base+n]
			if gwAcc != nil {
				gwAcc[n] += gf[base+n] * xhat[base+n]
			}
			if gbAcc != nil {
				gbAcc[n] += gf[base+n]
			}
		}
		mdx := s1 / float64(N)
		mdxx := s2 / float64(N)
		for n := range N {
			dx[base+n] = fromFloat64[T]((dxhat[n] - mdx - xhat[base+n]*mdxx) / stdv[m])
		}
	}
	gx, _ := tensorFrom(dx, xSizes)
	grads := []*Tensor[T]{gx}
	if weight != nil {
		gw, _ := tensorFrom(floatsAsT[T](gwAcc), normalizedShape)
		grads = append(grads, gw)
	}
	if bias != nil {
		gb, _ := tensorFrom(floatsAsT[T](gbAcc), normalizedShape)
		grads = append(grads, gb)
	}
	return grads
}
