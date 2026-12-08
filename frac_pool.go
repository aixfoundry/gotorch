package gotorch

import (
	"fmt"
	"math"
)

// fracIntervals returns the per-output window start positions of fractional
// max pooling (ATen FractionalMaxPooling.h generate_intervals): with
// α = (in−k)/(out−1), start[i] = int((i+U)·α) − int(U·α) for i < out−1 and
// start[out−1] = in−k (the last window hugs the right edge). Matches ATen
// float/double arithmetic (values pinned against torch 2.12.1 CPU).
func fracIntervals[T DType](sample T, inSize, outSize, poolSize int) []int {
	seq := make([]int, outSize)
	alpha := (float64(inSize) - float64(poolSize)) / float64(outSize-1)
	s := asFloat64(sample)
	for i := range outSize - 1 {
		seq[i] = int(float64(i)*alpha+s*alpha) - int(s*alpha)
	}
	seq[outSize-1] = inSize - poolSize
	return seq
}

// FractionalMaxPool2d is 2-D fractional max pooling over [N,C,H,W]
// (aten::fractional_max_pool2d): each output position (oh,ow) takes the max
// over the kH×kW window starting at (hStart[oh], wStart[ow]), where the
// starts come from _random_samples[n][c] ∈ [0,1) via the ATen
// generate_intervals formula (α = (in−k)/(out−1)). sample[0] drives W and
// sample[1] drives H — the CPU kernel reads them that way ("one for W and
// one for H"), confirmed empirically against torch 2.12.1. outputSize is
// required (no stride concept); outputSize+k−1 must fit the input.
// _randomSamples may be nil: then U[0],U[1] are drawn from the root RNG
// (gotorch Seed) — not torch's RNG stream, so values pin via explicit
// samples only.
//
// Backward scatters the gradient onto each window's first-seen argmax, and
// windows may overlap (ATen asserts coverage but allows shared input
// positions), so gradients accumulate.
func FractionalMaxPool2d[T DType](x *Tensor[T], kernel []int, outputSize []int, randomSamples *Tensor[T]) (*Tensor[T], error) {
	if len(x.impl.sizes) != 4 {
		return nil, fmt.Errorf("%w: fractional_max_pool2d expects [N,C,H,W], got %v", ErrShapeMismatch, x.impl.sizes)
	}
	if len(kernel) != 2 || kernel[0] <= 0 || kernel[1] <= 0 {
		return nil, fmt.Errorf("%w: fractional_max_pool2d kernel %v", ErrShapeMismatch, kernel)
	}
	if len(outputSize) != 2 || outputSize[0] <= 0 || outputSize[1] <= 0 {
		return nil, fmt.Errorf("%w: fractional_max_pool2d outputSize %v", ErrShapeMismatch, outputSize)
	}
	kH, kW := kernel[0], kernel[1]
	n, c, h, w := x.impl.sizes[0], x.impl.sizes[1], x.impl.sizes[2], x.impl.sizes[3]
	oH, oW := outputSize[0], outputSize[1]
	if oH+kH-1 > h || oW+kW-1 > w {
		return nil, fmt.Errorf("%w: fractional_max_pool2d output %dx%d kernel %dx%d too large for %dx%d",
			ErrShapeMismatch, oH, oW, kH, kW, h, w)
	}
	// ATen: samples [N,C,2], same dtype as input, C must match, N ≥ batch.
	if randomSamples != nil {
		if !slices3D(randomSamples.impl.sizes, n, c) {
			return nil, fmt.Errorf("%w: fractional_max_pool2d _random_samples %v want [≥%d,%d,2]",
				ErrShapeMismatch, randomSamples.impl.sizes, n, c)
		}
	}
	src := x.impl.sizes
	var arg []int
	out, err := record("FractionalMaxPool2d", []*Tensor[T]{x},
		func() (*Tensor[T], error) {
			var samples *Tensor[T]
			if randomSamples != nil {
				samples = randomSamples
			} else {
				// draw U[0],U[1] per plane from the root RNG (Seed controls it)
				s, ferr := randUniformPlaneSamples[T](n * c)
				if ferr != nil {
					return nil, ferr
				}
				samples = s
			}
			o, a, ferr := fracPoolForward(x, samples, kH, kW, oH, oW)
			if ferr != nil {
				return nil, ferr
			}
			arg = a
			return o, nil
		},
		func(g, _ *Tensor[T]) ([]*Tensor[T], error) {
			return []*Tensor[T]{scatterPoolGrad(arg, src, g)}, nil
		})
	return out, err
}

// FractionalMaxPool2d is the method form of FractionalMaxPool2d.
func (x *Tensor[T]) FractionalMaxPool2d(kernel []int, outputSize []int, randomSamples *Tensor[T]) (*Tensor[T], error) {
	return FractionalMaxPool2d(x, kernel, outputSize, randomSamples)
}

// randUniformPlaneSamples draws 2 uniform U[0,1) samples per plane from the
// root RNG (gotorch Seed) as a [planes,2] tensor.
func randUniformPlaneSamples[T DType](planes int) (*Tensor[T], error) {
	data := make([]T, planes*2)
	for i := range data {
		data[i] = fromFloat64[T](rootRand.Float64())
	}
	return tensorFrom(data, []int{planes, 2})
}

// slices3D reports whether sizes is [≥n, c, 2].
func slices3D(sizes []int, n, c int) bool {
	return len(sizes) == 3 && sizes[0] >= n && sizes[1] == c && sizes[2] == 2
}

// fracPoolForward pools and records per-output argmax flat indices. The
// window-start tables are computed in float64 exactly as ATen's scalar_t
// arithmetic (int((i+U)·α) − int(U·α)); torch 2.12.1 CPU pinned.
func fracPoolForward[T DType](x, samples *Tensor[T], kH, kW, oH, oW int) (*Tensor[T], []int, error) {
	n, c, h, w := x.impl.sizes[0], x.impl.sizes[1], x.impl.sizes[2], x.impl.sizes[3]
	outNum := n * c * oH * oW
	data := make([]T, outNum)
	arg := make([]int, outNum)
	sh, sw := x.impl.strides[2], x.impl.strides[3]
	on := 0
	for ni := range n {
		for ci := range c {
			base := x.impl.offset + ni*x.impl.strides[0] + ci*x.impl.strides[1]
			s0 := samples.impl.data[samples.impl.offset+(ni*c+ci)*2]
			s1 := samples.impl.data[samples.impl.offset+(ni*c+ci)*2+1]
			wInts := fracIntervals(s0, w, oW, kW) // sample[0] → W (ATen CPU order)
			hInts := fracIntervals(s1, h, oH, kH) // sample[1] → H
			for oh := range oH {
				hs := hInts[oh]
				for ow := range oW {
					ws := wInts[ow]
					var best T
					bestFlat := -1
					seen := false
					for i := range kH {
						for j := range kW {
							v := x.impl.data[base+(hs+i)*sh+(ws+j)*sw]
							// ATen takes val > maxVal || isnan(val): NaN wins
							if !seen || gtAny(any(v), any(best)) || isNaNAny(v) {
								best, bestFlat, seen = v, ((ni*c+ci)*h+hs+i)*w+ws+j, true
							}
						}
					}
					data[on], arg[on] = best, bestFlat
					on++
				}
			}
		}
	}
	out, err := tensorFrom(data, []int{n, c, oH, oW})
	return out, arg, err
}

// isNaNAny reports whether a boxed numeric is NaN.
func isNaNAny(v any) bool {
	switch t := v.(type) {
	case float32:
		return math.IsNaN(float64(t))
	case float64:
		return math.IsNaN(t)
	default:
		return false
	}
}
