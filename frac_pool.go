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
	if len(x.Impl.Sizes) != 4 {
		return nil, fmt.Errorf("%w: fractional_max_pool2d expects [N,C,H,W], got %v", ErrShapeMismatch, x.Impl.Sizes)
	}
	if len(kernel) != 2 || kernel[0] <= 0 || kernel[1] <= 0 {
		return nil, fmt.Errorf("%w: fractional_max_pool2d kernel %v", ErrShapeMismatch, kernel)
	}
	if len(outputSize) != 2 || outputSize[0] <= 0 || outputSize[1] <= 0 {
		return nil, fmt.Errorf("%w: fractional_max_pool2d outputSize %v", ErrShapeMismatch, outputSize)
	}
	kH, kW := kernel[0], kernel[1]
	n, c, h, w := x.Impl.Sizes[0], x.Impl.Sizes[1], x.Impl.Sizes[2], x.Impl.Sizes[3]
	oH, oW := outputSize[0], outputSize[1]
	if oH+kH-1 > h || oW+kW-1 > w {
		return nil, fmt.Errorf("%w: fractional_max_pool2d output %dx%d kernel %dx%d too large for %dx%d",
			ErrShapeMismatch, oH, oW, kH, kW, h, w)
	}
	// ATen: samples [N,C,2], same dtype as input, C must match, N ≥ batch.
	if randomSamples != nil {
		if !slices3D(randomSamples.Impl.Sizes, n, c) {
			return nil, fmt.Errorf("%w: fractional_max_pool2d _random_samples %v want [≥%d,%d,2]",
				ErrShapeMismatch, randomSamples.Impl.Sizes, n, c)
		}
	}
	src := x.Impl.Sizes
	var arg []int
	out, err := record("FractionalMaxPool2d", []*Tensor[T]{x},
		func() (*Tensor[T], error) {
			var samples *Tensor[T]
			if randomSamples != nil {
				samples = randomSamples
			} else {
				// draw U[0],U[1] per plane from the root RNG (Seed controls it)
				s, ferr := randUniformPlaneSamples[T](n*c, 2)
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
			// 二阶：grad 槽 = arg 位置 gather、x 槽零（探针 probe_pool_dd*.py）。
			return poolGradM("FractionalMaxPool2dGradM", g, x,
				func(gg *Tensor[T]) (*Tensor[T], error) { return scatterPoolGrad(arg, src, gg), nil },
				func(g2 *Tensor[T]) (*Tensor[T], error) {
					return jvpPoolGather(g2, arg, []int{x.Impl.Sizes[0], x.Impl.Sizes[1], oH, oW}), nil
				})
		})
	return out, err
}

// FractionalMaxPool2d is the method form of FractionalMaxPool2d.
func (x *Tensor[T]) FractionalMaxPool2d(kernel []int, outputSize []int, randomSamples *Tensor[T]) (*Tensor[T], error) {
	return FractionalMaxPool2d(x, kernel, outputSize, randomSamples)
}

// randUniformPlaneSamples draws width uniform U[0,1) samples per plane from
// the root RNG (gotorch Seed) as a [planes,width] tensor.
func randUniformPlaneSamples[T DType](planes, width int) (*Tensor[T], error) {
	data := make([]T, planes*width)
	for i := range data {
		data[i] = fromFloat64[T](rootRand.Float64())
	}
	return tensorFrom(data, []int{planes, width})
}

// slices3D reports whether sizes is [≥n, c, 2].
func slices3D(sizes []int, n, c int) bool {
	return len(sizes) == 3 && sizes[0] >= n && sizes[1] == c && sizes[2] == 2
}

// slicesSamples reports whether sizes is [≥n, c, width] (per-plane random
// samples of a fractional max pool).
func slicesSamples(sizes []int, n, c, width int) bool {
	return len(sizes) == 3 && sizes[0] >= n && sizes[1] == c && sizes[2] == width
}

// fracPoolForward pools and records per-output argmax flat indices. The
// window-start tables are computed in float64 exactly as ATen's scalar_t
// arithmetic (int((i+U)·α) − int(U·α)); torch 2.12.1 CPU pinned.
func fracPoolForward[T DType](x, samples *Tensor[T], kH, kW, oH, oW int) (*Tensor[T], []int, error) {
	n, c, h, w := x.Impl.Sizes[0], x.Impl.Sizes[1], x.Impl.Sizes[2], x.Impl.Sizes[3]
	outNum := n * c * oH * oW
	data := make([]T, outNum)
	arg := make([]int, outNum)
	sh, sw := x.Impl.Strides[2], x.Impl.Strides[3]
	on := 0
	for ni := range n {
		for ci := range c {
			base := x.Impl.Offset + ni*x.Impl.Strides[0] + ci*x.Impl.Strides[1]
			s0 := samples.Impl.Data[samples.Impl.Offset+(ni*c+ci)*2]
			s1 := samples.Impl.Data[samples.Impl.Offset+(ni*c+ci)*2+1]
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
							v := x.Impl.Data[base+(hs+i)*sh+(ws+j)*sw]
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

// isNaNAny reports whether a boxed numeric is NaN (half flavors decode to f32).
func isNaNAny(v any) bool {
	switch t := v.(type) {
	case Float16:
		f := t.Float32()
		return f != f
	case BFloat16:
		f := t.Float32()
		return f != f
	case float32:
		return math.IsNaN(float64(t))
	case float64:
		return math.IsNaN(t)
	default:
		return false
	}
}

// FractionalMaxPool3dWithIndices is 3-D fractional max pooling over
// [N,C,D,H,W] (aten::fractional_max_pool3d with return_indices): the same
// ATen generate_intervals formula as the 2-D form, one axis each —
// samples[0] drives D, samples[1] H, samples[2] W (torch 2.12.1 probes
// pinned sample[k]→(D,H,W); see FractionalMaxPool2d for the interval math). kernel and outputSize are [D,H,W]; outputSize+k−1 must fit
// the input per axis. _randomSamples may be nil: then the three U values are
// drawn from the root RNG (gotorch Seed). Indices are int64 per-plane flat
// positions ([0,D·H·W)), first-seen on ties.
//
// Backward scatters the gradient onto each window's first-seen argmax;
// windows may overlap, so gradients accumulate.
func FractionalMaxPool3dWithIndices[T DType](x *Tensor[T], kernel, outputSize []int, randomSamples *Tensor[T]) (*Tensor[T], *Tensor[int64], error) {
	if len(x.Impl.Sizes) != 5 {
		return nil, nil, fmt.Errorf("%w: fractional_max_pool3d expects [N,C,D,H,W], got %v", ErrShapeMismatch, x.Impl.Sizes)
	}
	if len(kernel) != 3 || kernel[0] <= 0 || kernel[1] <= 0 || kernel[2] <= 0 {
		return nil, nil, fmt.Errorf("%w: fractional_max_pool3d kernel %v", ErrShapeMismatch, kernel)
	}
	if len(outputSize) != 3 || outputSize[0] <= 0 || outputSize[1] <= 0 || outputSize[2] <= 0 {
		return nil, nil, fmt.Errorf("%w: fractional_max_pool3d outputSize %v", ErrShapeMismatch, outputSize)
	}
	kD, kH, kW := kernel[0], kernel[1], kernel[2]
	n, c, d, h, w := x.Impl.Sizes[0], x.Impl.Sizes[1], x.Impl.Sizes[2], x.Impl.Sizes[3], x.Impl.Sizes[4]
	oD, oH, oW := outputSize[0], outputSize[1], outputSize[2]
	if oD+kD-1 > d || oH+kH-1 > h || oW+kW-1 > w {
		return nil, nil, fmt.Errorf("%w: fractional_max_pool3d pool %v too large relative to input %v",
			ErrShapeMismatch, kernel, []int{d, h, w})
	}
	// ATen: samples [N,C,3], same dtype as input, C must match, N ≥ batch.
	if randomSamples != nil {
		if !slicesSamples(randomSamples.Impl.Sizes, n, c, 3) {
			return nil, nil, fmt.Errorf("%w: fractional_max_pool3d _random_samples %v want [≥%d,%d,3]",
				ErrShapeMismatch, randomSamples.Impl.Sizes, n, c)
		}
	}
	src := x.Impl.Sizes
	var arg []int
	var idx *Tensor[int64]
	out, err := record("FractionalMaxPool3d", []*Tensor[T]{x},
		func() (*Tensor[T], error) {
			var samples *Tensor[T]
			if randomSamples != nil {
				samples = randomSamples
			} else {
				// draw U[0..2] per plane from the root RNG (Seed controls it)
				s, ferr := randUniformPlaneSamples[T](n*c, 3)
				if ferr != nil {
					return nil, ferr
				}
				samples = s
			}
			o, a, ferr := fracPool3dForward(x, samples, kD, kH, kW, oD, oH, oW)
			if ferr != nil {
				return nil, ferr
			}
			arg = a
			ix := make([]int64, len(a))
			for i, v := range a {
				ix[i] = int64(v)
			}
			idx, ferr = tensorFrom(ix, []int{n, c, oD, oH, oW})
			return o, ferr
		},
		func(g, _ *Tensor[T]) ([]*Tensor[T], error) {
			// 二阶：grad 槽 = arg 位置 gather、x 槽零（探针 probe_pool_dd*.py）。
			return poolGradM("FractionalMaxPool3dGradM", g, x,
				func(gg *Tensor[T]) (*Tensor[T], error) { return scatterPoolGrad(arg, src, gg), nil },
				func(g2 *Tensor[T]) (*Tensor[T], error) {
					return jvpPoolGather(g2, arg, []int{x.Impl.Sizes[0], x.Impl.Sizes[1], oD, oH, oW}), nil
				})
		})
	if err != nil {
		return nil, nil, err
	}
	return out, idx, nil
}

// FractionalMaxPool3dWithIndices is the method form.
func (x *Tensor[T]) FractionalMaxPool3dWithIndices(kernel, outputSize []int, randomSamples *Tensor[T]) (*Tensor[T], *Tensor[int64], error) {
	return FractionalMaxPool3dWithIndices(x, kernel, outputSize, randomSamples)
}

// FractionalMaxPool3d is 3-D fractional max pooling over [N,C,D,H,W]
// (aten::fractional_max_pool3d): the value-only form of
// FractionalMaxPool3dWithIndices.
func FractionalMaxPool3d[T DType](x *Tensor[T], kernel, outputSize []int, randomSamples *Tensor[T]) (*Tensor[T], error) {
	out, _, err := FractionalMaxPool3dWithIndices(x, kernel, outputSize, randomSamples)
	return out, err
}

// FractionalMaxPool3d is the method form of FractionalMaxPool3d.
func (x *Tensor[T]) FractionalMaxPool3d(kernel, outputSize []int, randomSamples *Tensor[T]) (*Tensor[T], error) {
	return FractionalMaxPool3d(x, kernel, outputSize, randomSamples)
}

// fracPool3dForward pools and records per-output argmax logical flat indices
// into x. Interval tables reuse the ATen float64 arithmetic pinned for the
// 2-D kernel; sample[k] maps to the (W,H,D) axes (torch 2.12.1 probe).
func fracPool3dForward[T DType](x, samples *Tensor[T], kD, kH, kW, oD, oH, oW int) (*Tensor[T], []int, error) {
	n, c, d, h, w := x.Impl.Sizes[0], x.Impl.Sizes[1], x.Impl.Sizes[2], x.Impl.Sizes[3], x.Impl.Sizes[4]
	outNum := n * c * oD * oH * oW
	data := make([]T, outNum)
	arg := make([]int, outNum)
	sd, sh, sw := x.Impl.Strides[2], x.Impl.Strides[3], x.Impl.Strides[4]
	on := 0
	for ni := range n {
		for ci := range c {
			base := x.Impl.Offset + ni*x.Impl.Strides[0] + ci*x.Impl.Strides[1]
			so := samples.Impl.Offset + (ni*c+ci)*3
			dInts := fracIntervals(samples.Impl.Data[so], d, oD, kD)   // sample[0] → D
			hInts := fracIntervals(samples.Impl.Data[so+1], h, oH, kH) // sample[1] → H
			wInts := fracIntervals(samples.Impl.Data[so+2], w, oW, kW) // sample[2] → W
			for od := range oD {
				ds := dInts[od]
				for oh := range oH {
					hs := hInts[oh]
					for ow := range oW {
						ws := wInts[ow]
						var best T
						bestFlat := -1
						seen := false
						for i := range kD {
							for j := range kH {
								for k := range kW {
									v := x.Impl.Data[base+(ds+i)*sd+(hs+j)*sh+(ws+k)*sw]
									// ATen takes val > maxVal || isnan(val): NaN wins;
									// indices are per-plane flat ([0,D·H·W), torch pin).
									if !seen || gtAny(any(v), any(best)) || isNaNAny(v) {
										best, bestFlat, seen = v, ((ds+i)*h+hs+j)*w+ws+k, true
									}
								}
							}
						}
						data[on], arg[on] = best, bestFlat
						on++
					}
				}
			}
		}
	}
	out, err := tensorFrom(data, []int{n, c, oD, oH, oW})
	return out, arg, err
}
