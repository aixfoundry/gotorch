package gotorch

import "fmt"

// MaxPool1d is 1-D max pooling over [N,C,L] (aten::max_pool1d). stride=nil
// means stride=kernel.
//
// shortcut: not routed through the 2D kernel by squeeze, because the 2D
// params force uniform padding on both spatial dims and its kernel-1 guard
// rejects torch-legal 1D padding — a dedicated one-dim walk is smaller than
// the wrapper gymnastics. Index convention stays 2D-identical (flat within
// each [n,c] plane, first-seen ties).
func MaxPool1d[T DType](x *Tensor[T], kernel, stride []int, padding, dilation int) (*Tensor[T], error) {
	out, _, err := MaxPool1dWithIndices(x, kernel, stride, padding, dilation)
	return out, err
}

// MaxPool1d is the method form of MaxPool1d.
func (x *Tensor[T]) MaxPool1d(kernel, stride []int, padding, dilation int) (*Tensor[T], error) {
	return MaxPool1d(x, kernel, stride, padding, dilation)
}

// maxPool1dPlan validates the [N,C,L] input and pooling args (dilation<=0 →
// 1), then computes the output length with the PyTorch formula.
func maxPool1dPlan(sizes, kernel, stride []int, padding, dilation int) (n, c, l, k, s, dil, outL int, err error) {
	if len(sizes) != 3 {
		return 0, 0, 0, 0, 0, 0, 0, fmt.Errorf("%w: max_pool1d expects [N,C,L], got %v", ErrShapeMismatch, sizes)
	}
	n, c, l = sizes[0], sizes[1], sizes[2]
	if len(kernel) != 1 || kernel[0] <= 0 {
		return 0, 0, 0, 0, 0, 0, 0, fmt.Errorf("%w: max_pool1d kernel %v", ErrShapeMismatch, kernel)
	}
	k = kernel[0]
	if padding < 0 {
		return 0, 0, 0, 0, 0, 0, 0, fmt.Errorf("%w: max_pool1d negative padding %d", ErrShapeMismatch, padding)
	}
	if dilation <= 0 {
		dilation = 1
	}
	dil = dilation
	s = k // stride defaults to kernel
	if len(stride) == 1 {
		if stride[0] <= 0 {
			return 0, 0, 0, 0, 0, 0, 0, fmt.Errorf("%w: max_pool1d stride %v", ErrShapeMismatch, stride)
		}
		s = stride[0]
	} else if len(stride) > 1 {
		return 0, 0, 0, 0, 0, 0, 0, fmt.Errorf("%w: max_pool1d stride %v", ErrShapeMismatch, stride)
	}
	// torch rejects padding beyond half the effective kernel
	if 2*padding > dilation*(k-1)+1 {
		return 0, 0, 0, 0, 0, 0, 0, fmt.Errorf("%w: max_pool1d padding %d too large for kernel %d dilation %d", ErrShapeMismatch, padding, k, dilation)
	}
	if outL, err = poolOutDim(l, k, s, padding, dilation); err != nil {
		return 0, 0, 0, 0, 0, 0, 0, err
	}
	return n, c, l, k, s, dil, outL, nil
}

// MaxPool1dWithIndices is MaxPool1d additionally returning the per-output
// argmax (aten::max_pool1d_with_indices, like F.max_pool1d_with_indices).
// Indices are int64 positions within each [n,c] plane (in [0,L)),
// first-seen on ties, and are plain data — no gradient. Backward scatters
// the gradient to the recorded argmax positions.
func MaxPool1dWithIndices[T DType](x *Tensor[T], kernel, stride []int, padding, dilation int) (*Tensor[T], *Tensor[int64], error) {
	n, c, l, k, s, dil, outL, err := maxPool1dPlan(x.Impl.Sizes, kernel, stride, padding, dilation)
	if err != nil {
		return nil, nil, err
	}
	src := append([]int(nil), x.Impl.Sizes...)
	var arg []int
	var idx *Tensor[int64]
	if tracingMode {
		TraceAttrs("k", append([]int{}, kernel...), "s", append([]int{}, stride...),
			"p", []int{padding}, "d", []int{dilation})
	}
	out, err := record("MaxPool1dWithIndices", []*Tensor[T]{x},
		func() (*Tensor[T], error) {
			sl := x.Impl.Strides[2]
			data := make([]T, n*c*outL)
			arg = make([]int, n*c*outL)
			on := 0
			for ni := range n {
				for ci := range c {
					base := x.Impl.Offset + ni*x.Impl.Strides[0] + ci*x.Impl.Strides[1]
					for ol := range outL {
						var best T
						bestFlat := -1
						seen := false
						for j := range k {
							il := ol*s - padding + j*dil
							if il < 0 || il >= l {
								continue
							}
							v := x.Impl.Data[base+il*sl]
							if !seen || gtAny(any(v), any(best)) {
								best, bestFlat, seen = v, il, true
							}
						}
						if !seen {
							return nil, fmt.Errorf("%w: empty max-pool window", ErrShapeMismatch)
						}
						data[on], arg[on] = best, bestFlat
						on++
					}
				}
			}
			o, ferr := tensorFrom(data, []int{n, c, outL})
			if ferr != nil {
				return nil, ferr
			}
			ix := make([]int64, len(arg))
			for i, v := range arg {
				ix[i] = int64(v)
			}
			idx, ferr = tensorFrom(ix, []int{n, c, outL})
			return o, ferr
		},
		func(g, _ *Tensor[T]) ([]*Tensor[T], error) {
			// 二阶：grad 槽 = arg 位置 gather、x 槽零（torch 探针）。
			return poolGradM("MaxPool1dWithIndicesGradM", g, x,
				func(gg *Tensor[T]) (*Tensor[T], error) { return scatterPoolGrad(arg, src, gg), nil },
				func(g2 *Tensor[T]) (*Tensor[T], error) {
					return jvpPoolGather(g2, arg, []int{n, c, outL}), nil
				})
		},
		// jvp：值位切线 = argmax 位置 gather（indices 通道 int64 无切线）。
		func(ins, tans []*Tensor[T], o *Tensor[T]) (*Tensor[T], error) {
			return jvpPoolGather(tans[0], arg, []int{n, c, outL}), nil
		})
	if err != nil {
		return nil, nil, err
	}
	return out, idx, nil
}

// MaxPool1dWithIndices is the method form of MaxPool1dWithIndices.
func (x *Tensor[T]) MaxPool1dWithIndices(kernel, stride []int, padding, dilation int) (*Tensor[T], *Tensor[int64], error) {
	return MaxPool1dWithIndices(x, kernel, stride, padding, dilation)
}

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
	n, c, l, k, s, pad, outL, err := avgPool1dPlan(x.Impl.Sizes, kernel, stride, padding, countIncludePad, ceilMode)
	if err != nil {
		return nil, err
	}
	src := x.Impl.Sizes
	var divs []int
	if tracingMode {
		TraceAttrs("k", append([]int{}, kernel...), "s", append([]int{}, stride...),
			"p", []int{padding}, "ceil", boolToInt64(ceilMode), "cip", boolToInt64(countIncludePad))
	}
	return record("AvgPool1d", []*Tensor[T]{x},
		func() (*Tensor[T], error) {
			data := make([]T, n*c*outL)
			divs = make([]int, n*c*outL)
			sl := x.Impl.Strides[2]
			on := 0
			for ni := range n {
				for ci := range c {
					base := x.Impl.Offset + ni*x.Impl.Strides[0] + ci*x.Impl.Strides[1]
					for ol := range outL {
						start := ol*s - pad
						sum, count := 0.0, 0
						for j := range k {
							il := start + j
							if il < 0 || il >= l {
								continue
							}
							sum += asFloat64(x.Impl.Data[base+il*sl])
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
			spread := func(gg *Tensor[T]) (*Tensor[T], error) {
				out := &Tensor[T]{Impl: &TensorImpl[T]{Data: make([]T, product(src))}}
				_ = out.Impl.SetSizesAndStrides(src, nil)
				add := arith[T]().add
				sl := out.Impl.Strides[2]
				on := 0
				for ni := range n {
					for ci := range c {
						base := ni*out.Impl.Strides[0] + ci*out.Impl.Strides[1]
						for ol := range outL {
							gv := scaleFloat(flatValue(gg, on), 1/float64(divs[on]))
							for j := range k {
								il := ol*s - pad + j
								if il < 0 || il >= l {
									continue
								}
								off := base + il*sl
								out.Impl.Data[off] = add(out.Impl.Data[off], gv)
							}
							on++
						}
					}
				}
				return out, nil
			}
			// 二阶：grad 槽 = 同几何 forward、x 槽零（torch 探针）。
			return poolGradM("AvgPool1dGradM", g, x, spread,
				func(g2 *Tensor[T]) (*Tensor[T], error) {
					return AvgPool1d(g2, kernel, stride, padding, countIncludePad, ceilMode)
				})
		},
		// jvp：线性算子——切线 = 同算子作用于切线（探针钉）。
		func(ins, tans []*Tensor[T], o *Tensor[T]) (*Tensor[T], error) {
			return AvgPool1d(tans[0], kernel, stride, padding, countIncludePad, ceilMode)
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
	if len(x.Impl.Sizes) != 3 {
		return nil, fmt.Errorf("%w: adaptive_avg_pool1d expects [N,C,L], got %v", ErrShapeMismatch, x.Impl.Sizes)
	}
	if oL <= 0 {
		return nil, fmt.Errorf("%w: adaptive_avg_pool1d output %d", ErrShapeMismatch, oL)
	}
	n, c, l := x.Impl.Sizes[0], x.Impl.Sizes[1], x.Impl.Sizes[2]
	src := x.Impl.Sizes
	TraceAttrs("out", []int{oL})
	return record("AdaptiveAvgPool1d", []*Tensor[T]{x},
		func() (*Tensor[T], error) { return adaptiveAvgPool1dForward(x, oL) },
		func(g, _ *Tensor[T]) ([]*Tensor[T], error) {
			// 二阶：grad 槽 = 同几何 forward、x 槽零（torch 探针）。
			return poolGradM("AdaptiveAvgPool1dGradM", g, x,
				func(gg *Tensor[T]) (*Tensor[T], error) {
					out := &Tensor[T]{Impl: &TensorImpl[T]{Data: make([]T, product(src))}}
					_ = out.Impl.SetSizesAndStrides(src, nil)
					add := arith[T]().add
					sl := out.Impl.Strides[2]
					on := 0
					for ni := range n {
						for ci := range c {
							base := ni*out.Impl.Strides[0] + ci*out.Impl.Strides[1]
							for ol := range oL {
								ls, le := adaptiveBounds(ol, l, oL)
								gv := scaleFloat(flatValue(gg, on), 1/float64(le-ls))
								for il := ls; il < le; il++ {
									off := base + il*sl
									out.Impl.Data[off] = add(out.Impl.Data[off], gv)
								}
								on++
							}
						}
					}
					return out, nil
				},
				func(g2 *Tensor[T]) (*Tensor[T], error) { return adaptiveAvgPool1dForward(g2, oL) })
		},
		// jvp：线性算子——切线 = 同算子作用于切线。
		func(ins, tans []*Tensor[T], o *Tensor[T]) (*Tensor[T], error) {
			return AdaptiveAvgPool1d(tans[0], oL)
		})
}

// adaptiveAvgPool1dForward averages each adaptive region ([N,C,L] → [N,C,oL];
// shared by the forward record and the create_graph grad-slot kernel).
func adaptiveAvgPool1dForward[T DType](x *Tensor[T], oL int) (*Tensor[T], error) {
	n, c, l := x.Impl.Sizes[0], x.Impl.Sizes[1], x.Impl.Sizes[2]
	data := make([]T, n*c*oL)
	sl := x.Impl.Strides[2]
	on := 0
	for ni := range n {
		for ci := range c {
			base := x.Impl.Offset + ni*x.Impl.Strides[0] + ci*x.Impl.Strides[1]
			for ol := range oL {
				ls, le := adaptiveBounds(ol, l, oL)
				sum, count := 0.0, 0
				for il := ls; il < le; il++ {
					sum += asFloat64(x.Impl.Data[base+il*sl])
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
}

// AdaptiveAvgPool1d is the method form of AdaptiveAvgPool1d.
func (x *Tensor[T]) AdaptiveAvgPool1d(oL int) (*Tensor[T], error) {
	return AdaptiveAvgPool1d(x, oL)
}

// AdaptiveMaxPool1dWithIndices pools [N,C,L] to output length oL taking the max of each
// adaptive region (aten::adaptive_max_pool1d); backward scatters to the
// first-seen argmax. WithIndices additionally returns the per-output argmax
// (plain data, no gradient).
func AdaptiveMaxPool1dWithIndices[T DType](x *Tensor[T], oL int) (*Tensor[T], *Tensor[int64], error) {
	if len(x.Impl.Sizes) != 3 {
		return nil, nil, fmt.Errorf("%w: adaptive_max_pool1d expects [N,C,L], got %v", ErrShapeMismatch, x.Impl.Sizes)
	}
	if oL <= 0 {
		return nil, nil, fmt.Errorf("%w: adaptive_max_pool1d output %d", ErrShapeMismatch, oL)
	}
	n, c, l := x.Impl.Sizes[0], x.Impl.Sizes[1], x.Impl.Sizes[2]
	src := x.Impl.Sizes
	var arg []int
	var idx *Tensor[int64]
	out, err := record("AdaptiveMaxPool1dWithIndices", []*Tensor[T]{x},
		func() (*Tensor[T], error) {
			data := make([]T, n*c*oL)
			arg = make([]int, len(data))
			sl := x.Impl.Strides[2]
			on := 0
			for ni := range n {
				for ci := range c {
					base := x.Impl.Offset + ni*x.Impl.Strides[0] + ci*x.Impl.Strides[1]
					for ol := range oL {
						ls, le := adaptiveBounds(ol, l, oL)
						var best T
						bestFlat := -1
						seen := false
						for il := ls; il < le; il++ {
							v := x.Impl.Data[base+il*sl]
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
			// 二阶：grad 槽 = arg 位置 gather、x 槽零（torch 探针）。
			return poolGradM("AdaptiveMaxPool1dWithIndicesGradM", g, x,
				func(gg *Tensor[T]) (*Tensor[T], error) { return scatterPoolGrad(arg, src, gg), nil },
				func(g2 *Tensor[T]) (*Tensor[T], error) {
					return jvpPoolGather(g2, arg, []int{n, c, oL}), nil
				})
		},
		// jvp：值位切线 = argmax 位置 gather。
		func(ins, tans []*Tensor[T], o *Tensor[T]) (*Tensor[T], error) {
			return jvpPoolGather(tans[0], arg, []int{n, c, oL}), nil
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
