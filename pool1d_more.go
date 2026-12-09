package gotorch

import "fmt"

// 1-D pooling family completion: AvgPool1d (with countIncludePad/ceilMode),
// AdaptiveAvgPool1d and AdaptiveMaxPool1d, plus the base MaxPool1d wrapper.
// Formulas per torch/nn/functional.py avg_pool1d:3627 / adaptive_avg_pool1d
// / adaptive_max_pool1d. FractionalMaxPool1d is deliberately skipped: torch
// deprecates the 1D form (functional.py routes it to the 2D kernel) and the
// 2D counterpart already exists.

// poolOutDimCeil computes one pooling output dimension with ceil_mode:
// out = ceil((size+2p-d*(k-1)-1)/s)+1, torch avg_pool2d:1417 "when ceil_mode
// is true, ceil instead of floor"; the last window may start inside the
// padded input but must reach in-bounds data (torch drops windows that would
// otherwise be fully padded: "ensure that the last pooling starts strictly
// inside the input" — torch shifts a non-stride-aligned start left by the
// padding excess so the window touches real data).
func poolOutDimCeil(size, k, s, pad, dil int) (int, error) {
	numer := size + 2*pad - dil*(k-1) - 1
	if numer < 0 {
		return 0, fmt.Errorf("%w: pool output size <1 (input %d kernel %d stride %d pad %d dil %d)", ErrShapeMismatch, size, k, s, pad, dil)
	}
	out := (numer+s-1)/s + 1
	// torch avg_pool2d:1417 adjustment: a last window that starts at or
	// beyond the input edge is pulled back until it covers real data
	// (start ≤ size-1); windows entirely inside padding cannot occur because
	// ceil starts the last window before the padded edge.
	for (out-1)*s >= size+pad {
		out--
	}
	return out, nil
}

// avgPool1dPlan validates the [N,C,L] avg-pool call and returns the geometry.
// ceilMode switches the output-length formula to ceil semantics.
func avgPool1dPlan(sizes, kernel, stride []int, padding int, countIncludePad, ceilMode bool) (n, c, l, k, s, pad, outL int, err error) {
	if len(sizes) != 3 {
		return 0, 0, 0, 0, 0, 0, 0, fmt.Errorf("%w: avg_pool1d expects [N,C,L], got %v", ErrShapeMismatch, sizes)
	}
	n, c, l = sizes[0], sizes[1], sizes[2]
	if len(kernel) != 1 || kernel[0] <= 0 {
		return 0, 0, 0, 0, 0, 0, 0, fmt.Errorf("%w: avg_pool1d kernel %v", ErrShapeMismatch, kernel)
	}
	k = kernel[0]
	if padding < 0 {
		return 0, 0, 0, 0, 0, 0, 0, fmt.Errorf("%w: avg_pool1d negative padding %d", ErrShapeMismatch, padding)
	}
	s = k // stride defaults to kernel
	if len(stride) == 1 {
		if stride[0] <= 0 {
			return 0, 0, 0, 0, 0, 0, 0, fmt.Errorf("%w: avg_pool1d stride %v", ErrShapeMismatch, stride)
		}
		s = stride[0]
	} else if len(stride) > 1 {
		return 0, 0, 0, 0, 0, 0, 0, fmt.Errorf("%w: avg_pool1d stride %v", ErrShapeMismatch, stride)
	}
	// torch rejects stride beyond the ceil-clamped padded input
	if s > l+2*padding {
		return 0, 0, 0, 0, 0, 0, 0, fmt.Errorf("%w: avg_pool1d stride %d too large (input %d pad %d)", ErrShapeMismatch, s, l, padding)
	}
	var derr error
	if ceilMode {
		outL, derr = poolOutDimCeil(l, k, s, padding, 1)
	} else {
		outL, derr = poolOutDim(l, k, s, padding, 1)
	}
	if derr != nil {
		return 0, 0, 0, 0, 0, 0, 0, derr
	}
	_ = countIncludePad
	return n, c, l, k, s, padding, outL, nil
}

// AvgPool1d is 1-D average pooling over [N,C,L] (aten::avg_pool1d).
// stride=nil means stride=kernel. countIncludePad divides by the clipped
// window length min(start+k, L+pad)−start (ATen: padding counts as zeros,
// the ceil tail is trimmed at L+pad); otherwise by the number of in-bounds
// positions. ceilMode extends the last window to cover the ragged tail.
func AvgPool1d[T DType](x *Tensor[T], kernel, stride []int, padding int, countIncludePad, ceilMode bool) (*Tensor[T], error) {
	n, c, l, k, s, pad, outL, err := avgPool1dPlan(x.impl.sizes, kernel, stride, padding, countIncludePad, ceilMode)
	if err != nil {
		return nil, err
	}
	src := x.impl.sizes
	var divs []int
	return record("AvgPool1d", []*Tensor[T]{x},
		func() (*Tensor[T], error) {
			data := make([]T, n*c*outL)
			divs = make([]int, n*c*outL)
			sl := x.impl.strides[2]
			on := 0
			for ni := range n {
				for ci := range c {
					base := x.impl.offset + ni*x.impl.strides[0] + ci*x.impl.strides[1]
					for ol := range outL {
						start := ol*s - pad
						sum, count := 0.0, 0
						for j := range k {
							il := start + j
							if il < 0 || il >= l {
								continue
							}
							sum += asFloat64(x.impl.data[base+il*sl])
							count++
						}
						if count == 0 {
							return nil, fmt.Errorf("%w: empty avg-pool window", ErrShapeMismatch)
						}
						// ATen divisor: CIP uses the clipped window length
						// min(start+k, L+pad)−start (right padding trimmed at
						// the ceil tail); noCIP uses the in-bounds count.
						div := count
						if countIncludePad {
							end := start + k
							if lim := l + pad; end > lim {
								end = lim
							}
							div = end - start
						}
						data[on] = fromFloat64[T](sum / float64(div))
						divs[on] = div
						on++
					}
				}
			}
			return tensorFrom(data, []int{n, c, outL})
		},
		func(g, _ *Tensor[T]) ([]*Tensor[T], error) {
			// spread g·(1/div) over each window's in-bounds positions
			out := &Tensor[T]{impl: &tensorImpl[T]{data: make([]T, product(src))}}
			_ = out.impl.setSizesAndStrides(src, nil)
			add := arith[T]().add
			sl := out.impl.strides[2]
			on := 0
			for ni := range n {
				for ci := range c {
					base := ni*out.impl.strides[0] + ci*out.impl.strides[1]
					for ol := range outL {
						gv := scaleFloat(flatValue(g, on), 1/float64(divs[on]))
						for j := range k {
							il := ol*s - pad + j
							if il < 0 || il >= l {
								continue
							}
							off := base + il*sl
							out.impl.data[off] = add(out.impl.data[off], gv)
						}
						on++
					}
				}
			}
			return []*Tensor[T]{out}, nil
		})
}

// AvgPool1d is the method form of AvgPool1d.
func (x *Tensor[T]) AvgPool1d(kernel, stride []int, padding int, countIncludePad, ceilMode bool) (*Tensor[T], error) {
	return AvgPool1d(x, kernel, stride, padding, countIncludePad, ceilMode)
}

// AdaptiveAvgPool1d pools [N,C,L] to output length oL by averaging each
// adaptive region (aten::adaptive_avg_pool1d); backward spreads the gradient
// evenly over each region.
func AdaptiveAvgPool1d[T DType](x *Tensor[T], oL int) (*Tensor[T], error) {
	if len(x.impl.sizes) != 3 {
		return nil, fmt.Errorf("%w: adaptive_avg_pool1d expects [N,C,L], got %v", ErrShapeMismatch, x.impl.sizes)
	}
	if oL <= 0 {
		return nil, fmt.Errorf("%w: adaptive_avg_pool1d output %d", ErrShapeMismatch, oL)
	}
	n, c, l := x.impl.sizes[0], x.impl.sizes[1], x.impl.sizes[2]
	src := x.impl.sizes
	return record("AdaptiveAvgPool1d", []*Tensor[T]{x},
		func() (*Tensor[T], error) {
			data := make([]T, n*c*oL)
			sl := x.impl.strides[2]
			on := 0
			for ni := range n {
				for ci := range c {
					base := x.impl.offset + ni*x.impl.strides[0] + ci*x.impl.strides[1]
					for ol := range oL {
						ls, le := adaptiveBounds(ol, l, oL)
						sum, count := 0.0, 0
						for il := ls; il < le; il++ {
							sum += asFloat64(x.impl.data[base+il*sl])
							count++
						}
						if count == 0 {
							return nil, fmt.Errorf("%w: empty adaptive window", ErrShapeMismatch)
						}
						data[on] = fromFloat64[T](sum / float64(count))
						on++
					}
				}
			}
			return tensorFrom(data, []int{n, c, oL})
		},
		func(g, _ *Tensor[T]) ([]*Tensor[T], error) {
			out := &Tensor[T]{impl: &tensorImpl[T]{data: make([]T, product(src))}}
			_ = out.impl.setSizesAndStrides(src, nil)
			add := arith[T]().add
			sl := out.impl.strides[2]
			on := 0
			for ni := range n {
				for ci := range c {
					base := ni*out.impl.strides[0] + ci*out.impl.strides[1]
					for ol := range oL {
						ls, le := adaptiveBounds(ol, l, oL)
						gv := scaleFloat(flatValue(g, on), 1/float64(le-ls))
						for il := ls; il < le; il++ {
							off := base + il*sl
							out.impl.data[off] = add(out.impl.data[off], gv)
						}
						on++
					}
				}
			}
			return []*Tensor[T]{out}, nil
		})
}

// AdaptiveAvgPool1d is the method form of AdaptiveAvgPool1d.
func (x *Tensor[T]) AdaptiveAvgPool1d(oL int) (*Tensor[T], error) {
	return AdaptiveAvgPool1d(x, oL)
}

// AdaptiveMaxPool1d pools [N,C,L] to output length oL taking the max of each
// adaptive region (aten::adaptive_max_pool1d); backward scatters to the
// first-seen argmax. WithIndices additionally returns the per-output argmax
// (plain data, no gradient).
func AdaptiveMaxPool1dWithIndices[T DType](x *Tensor[T], oL int) (*Tensor[T], *Tensor[int64], error) {
	if len(x.impl.sizes) != 3 {
		return nil, nil, fmt.Errorf("%w: adaptive_max_pool1d expects [N,C,L], got %v", ErrShapeMismatch, x.impl.sizes)
	}
	if oL <= 0 {
		return nil, nil, fmt.Errorf("%w: adaptive_max_pool1d output %d", ErrShapeMismatch, oL)
	}
	n, c, l := x.impl.sizes[0], x.impl.sizes[1], x.impl.sizes[2]
	src := x.impl.sizes
	var arg []int
	var idx *Tensor[int64]
	out, err := record("AdaptiveMaxPool1dWithIndices", []*Tensor[T]{x},
		func() (*Tensor[T], error) {
			data := make([]T, n*c*oL)
			arg = make([]int, len(data))
			sl := x.impl.strides[2]
			on := 0
			for ni := range n {
				for ci := range c {
					base := x.impl.offset + ni*x.impl.strides[0] + ci*x.impl.strides[1]
					for ol := range oL {
						ls, le := adaptiveBounds(ol, l, oL)
						var best T
						bestFlat := -1
						seen := false
						for il := ls; il < le; il++ {
							v := x.impl.data[base+il*sl]
							if !seen || gtAny(any(v), any(best)) {
								best, bestFlat, seen = v, il, true
							}
						}
						if !seen {
							return nil, fmt.Errorf("%w: empty adaptive max window", ErrShapeMismatch)
						}
						data[on], arg[on] = best, bestFlat
						on++
					}
				}
			}
			o, ferr := tensorFrom(data, []int{n, c, oL})
			if ferr != nil {
				return nil, ferr
			}
			ix := make([]int64, len(arg))
			for i, v := range arg {
				ix[i] = int64(v)
			}
			idx, ferr = tensorFrom(ix, []int{n, c, oL})
			return o, ferr
		},
		func(g, _ *Tensor[T]) ([]*Tensor[T], error) {
			return []*Tensor[T]{scatterPoolGrad(arg, src, g)}, nil
		})
	if err != nil {
		return nil, nil, err
	}
	return out, idx, nil
}

// AdaptiveMaxPool1dWithIndices is the method form of AdaptiveMaxPool1dWithIndices.
func (x *Tensor[T]) AdaptiveMaxPool1dWithIndices(oL int) (*Tensor[T], *Tensor[int64], error) {
	return AdaptiveMaxPool1dWithIndices(x, oL)
}

// AdaptiveMaxPool1d is AdaptiveMaxPool1dWithIndices without the indices.
func AdaptiveMaxPool1d[T DType](x *Tensor[T], oL int) (*Tensor[T], error) {
	out, _, err := AdaptiveMaxPool1dWithIndices(x, oL)
	return out, err
}

// AdaptiveMaxPool1d is the method form of AdaptiveMaxPool1d.
func (x *Tensor[T]) AdaptiveMaxPool1d(oL int) (*Tensor[T], error) {
	return AdaptiveMaxPool1d(x, oL)
}
