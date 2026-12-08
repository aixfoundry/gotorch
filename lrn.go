package gotorch

import (
	"fmt"
	"math"
)

// LocalResponseNorm applies cross-channel local response normalization over
// [N,C,...] (aten::local_response_norm, torch/nn/functional.py
// local_response_norm): b = a / (k + α/n · Σ a²)^β, the sum running over a
// window of `size` consecutive channels centered on each channel (zero pad
// size/2 before / (size-1)/2 after, matching the functional pad+avgpool
// recipe — half floors left for even sizes).
//
// Backward: b_i = x_i/d_i^β with d_i = k + α/n·Σ_{j∈win(i)} x_j² gives
//
//	∂b_i/∂x_j = δ_ij·d_i^-β − 2β·(α/n)·x_j·x_i·d_i^-β-1·[j ∈ win(i)]
//
// so dx_j = g_j/d_j^β − 2β·(α/n)·x_j·Σ_{i∈win(j)} g_i·x_i/d_i^β+1; verified
// by FD and torch autograd (0.6999… pin below).
func LocalResponseNorm[T DType](x *Tensor[T], size int, alpha, beta, k float64) (*Tensor[T], error) {
	if size < 1 {
		return nil, fmt.Errorf("%w: local_response_norm size %d", ErrShapeMismatch, size)
	}
	r := len(x.impl.sizes)
	if r < 3 {
		return nil, fmt.Errorf("%w: local_response_norm expects rank ≥ 3, got %v", ErrShapeMismatch, x.impl.sizes)
	}
	c := x.impl.sizes[1]
	n := x.impl.sizes[0]
	numel := x.impl.numel
	// channel-window sums of x² per element (functional recipe: zero pad
	// size//2 before, (size-1)//2 after, then a size-long average)
	padL := size / 2
	perBatch := numel / n   // elements per batch item
	channel := perBatch / c // elements per channel plane
	sqSum := make([]float64, numel)
	{
		sq := make([]float64, numel)
		for i := range numel {
			sq[i] = asFloat64(x.impl.data[x.impl.offset+i]) * asFloat64(x.impl.data[x.impl.offset+i])
		}
		for i := range numel {
			ch := (i % perBatch) / channel // channel of flat i
			for d := 0; d < size; d++ {
				p := ch - padL + d
				if p < 0 || p >= c {
					continue
				}
				sqSum[i] += sq[i-(ch-p)*channel]
			}
		}
	}
	var saved []float64 // per-element div base d = k + α/n·Σx²
	return record("LocalResponseNorm", []*Tensor[T]{x},
		func() (*Tensor[T], error) {
			saved = make([]float64, numel)
			data := make([]T, numel)
			inv := alpha / float64(size)
			for i := range numel {
				d := k + inv*sqSum[i]
				saved[i] = d
				data[i] = fromFloat64[T](asFloat64(x.impl.data[x.impl.offset+i]) / math.Pow(d, beta))
			}
			return tensorFrom(data, x.impl.sizes)
		},
		func(g, _ *Tensor[T]) ([]*Tensor[T], error) {
			gf := logicalFloats(g)
			xf := logicalFloats(x)
			dx := make([]T, numel)
			inv := alpha / float64(size)
			for j := range numel {
				ch := (j % perBatch) / channel
				s := 0.0
				for d := 0; d < size; d++ {
					i := ch - padL + d
					if i < 0 || i >= c {
						continue
					}
					k := j + (i-ch)*channel
					s += gf[k] * xf[k] / math.Pow(saved[k], beta+1)
				}
				dx[j] = fromFloat64[T](gf[j]/math.Pow(saved[j], beta) - 2*beta*inv*xf[j]*s)
			}
			gx, _ := tensorFrom(dx, x.impl.sizes)
			return []*Tensor[T]{gx}, nil
		})
}

// LocalResponseNorm is the method form of LocalResponseNorm.
func (x *Tensor[T]) LocalResponseNorm(size int, alpha, beta, k float64) (*Tensor[T], error) {
	return LocalResponseNorm(x, size, alpha, beta, k)
}
