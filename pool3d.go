package gotorch

import (
	"fmt"
)

// pool3dParams is the normalized geometry of a 3-D pooling window.
type pool3dParams struct {
	n, c, d, h, w    int
	kD, kH, kW       int
	sD, sH, sW       int
	pD, pH, pW       int
	dD, dH, dW       int
	outD, outH, outW int
}

// newPool3dParams validates the [N,C,D,H,W] input and kernel/stride/padding/
// dilation arguments, then computes the output size with the PyTorch formula
// floor((D+2p-d*(k-1)-1)/s)+1 per spatial axis.
func newPool3dParams(sizes, kernel, stride []int, padding, dilation int) (pool3dParams, error) {
	var p pool3dParams
	if len(sizes) != 5 {
		return p, fmt.Errorf("%w: pool3d expects [N,C,D,H,W], got %v", ErrShapeMismatch, sizes)
	}
	if len(kernel) != 3 || kernel[0] <= 0 || kernel[1] <= 0 || kernel[2] <= 0 {
		return p, fmt.Errorf("%w: pool3d kernel %v", ErrShapeMismatch, kernel)
	}
	if padding < 0 {
		return p, fmt.Errorf("%w: pool3d negative padding %d", ErrShapeMismatch, padding)
	}
	if dilation <= 0 {
		dilation = 1
	}
	p.n, p.c, p.d, p.h, p.w = sizes[0], sizes[1], sizes[2], sizes[3], sizes[4]
	p.kD, p.kH, p.kW = kernel[0], kernel[1], kernel[2]
	p.sD, p.sH, p.sW = p.kD, p.kH, p.kW // stride defaults to kernel
	switch len(stride) {
	case 0:
	case 3:
		if stride[0] <= 0 || stride[1] <= 0 || stride[2] <= 0 {
			return p, fmt.Errorf("%w: pool3d stride %v", ErrShapeMismatch, stride)
		}
		p.sD, p.sH, p.sW = stride[0], stride[1], stride[2]
	default:
		return p, fmt.Errorf("%w: pool3d stride %v", ErrShapeMismatch, stride)
	}
	p.pD, p.pH, p.pW = padding, padding, padding
	p.dD, p.dH, p.dW = dilation, dilation, dilation
	outs := [3]*int{&p.outD, &p.outH, &p.outW}
	ins := [3]int{p.d, p.h, p.w}
	ks := [3]int{p.kD, p.kH, p.kW}
	ss := [3]int{p.sD, p.sH, p.sW}
	ps := [3]int{p.pD, p.pH, p.pW}
	ds := [3]int{p.dD, p.dH, p.dW}
	for i := range 3 {
		o, err := poolOutDim(ins[i], ks[i], ss[i], ps[i], ds[i])
		if err != nil {
			return p, err
		}
		*outs[i] = o
	}
	return p, nil
}

// forEachPool3dPos visits the in-bounds input positions of one max/avg-pool
// output window in scan order (out-of-bounds padding is skipped, giving the
// -inf semantics for max).
func forEachPool3dPos(p pool3dParams, od, oh, ow int, fn func(id, ih, iw int)) {
	ds := od*p.sD - p.pD
	hs := oh*p.sH - p.pH
	ws := ow*p.sW - p.pW
	for i := range p.kD {
		id := ds + i*p.dD
		if id < 0 || id >= p.d {
			continue
		}
		for j := range p.kH {
			ih := hs + j*p.dH
			if ih < 0 || ih >= p.h {
				continue
			}
			for k := range p.kW {
				iw := ws + k*p.dW
				if iw < 0 || iw >= p.w {
					continue
				}
				fn(id, ih, iw)
			}
		}
	}
}

// MaxPool3d is 3-D max pooling over [N,C,D,H,W] (aten::max_pool3d). stride=nil
// means stride=kernel; dilation<=0 means 1. Backward scatters the gradient to
// the first-seen argmax of each window, matching PyTorch's tie rule.
func MaxPool3d[T DType](x *Tensor[T], kernel, stride []int, padding, dilation int) (*Tensor[T], error) {
	out, _, err := MaxPool3dWithIndices(x, kernel, stride, padding, dilation)
	return out, err
}

// MaxPool3d is the method form of MaxPool3d.
func (x *Tensor[T]) MaxPool3d(kernel, stride []int, padding, dilation int) (*Tensor[T], error) {
	return MaxPool3d(x, kernel, stride, padding, dilation)
}

// MaxPool3dWithIndices is MaxPool3d additionally returning the per-output
// argmax (aten::max_pool3d_with_indices). Indices are int64 flat positions
// within each [n,c] plane (in [0,D*H*W)), first-seen on ties, and are plain
// data — torch's indices output carries no gradient.
func MaxPool3dWithIndices[T DType](x *Tensor[T], kernel, stride []int, padding, dilation int) (*Tensor[T], *Tensor[int64], error) {
	pm, err := newPool3dParams(x.Impl.Sizes, kernel, stride, padding, dilation)
	if err != nil {
		return nil, nil, err
	}
	// PyTorch rejects max-pool padding above half the effective kernel: any
	// further would leave a fully-padded (empty) window.
	if 2*pm.pD > pm.dD*(pm.kD-1)+1 || 2*pm.pH > pm.dH*(pm.kH-1)+1 || 2*pm.pW > pm.dW*(pm.kW-1)+1 {
		return nil, nil, fmt.Errorf("%w: max_pool3d padding %d too large for kernel %v dilation %d", ErrShapeMismatch, padding, kernel, dilation)
	}
	src := x.Impl.Sizes
	var arg []int
	var idx *Tensor[int64]
	if tracingMode {
		TraceAttrs("k", append([]int{}, kernel...), "s", append([]int{}, stride...),
			"p", []int{padding, padding, padding}, "d", []int{dilation, dilation, dilation})
	}
	out, err := record("MaxPool3dWithIndices", []*Tensor[T]{x},
		func() (*Tensor[T], error) {
			o, a, ferr := maxPool3dForward(x, pm)
			if ferr != nil {
				return nil, ferr
			}
			arg = a
			ix := make([]int64, len(a))
			for i, v := range a {
				ix[i] = int64(v)
			}
			idx, ferr = tensorFrom(ix, []int{pm.n, pm.c, pm.outD, pm.outH, pm.outW})
			return o, ferr
		},
		func(g, _ *Tensor[T]) ([]*Tensor[T], error) {
			// 二阶：grad 槽 = arg 位置 gather、x 槽零（torch 探针）。
			return poolGradM("MaxPool3dWithIndicesGradM", g, x,
				func(gg *Tensor[T]) (*Tensor[T], error) { return scatterPoolGrad(arg, src, gg), nil },
				func(g2 *Tensor[T]) (*Tensor[T], error) {
					return jvpPoolGather(g2, arg, []int{pm.n, pm.c, pm.outD, pm.outH, pm.outW}), nil
				})
		},
		// jvp：值位切线 = argmax 位置 gather（indices 通道 int64 无切线）。
		func(ins, tans []*Tensor[T], o *Tensor[T]) (*Tensor[T], error) {
			return jvpPoolGather(tans[0], arg, []int{pm.n, pm.c, pm.outD, pm.outH, pm.outW}), nil
		})
	if err != nil {
		return nil, nil, err
	}
	return out, idx, nil
}

// MaxPool3dWithIndices is the method form of MaxPool3dWithIndices.
func (x *Tensor[T]) MaxPool3dWithIndices(kernel, stride []int, padding, dilation int) (*Tensor[T], *Tensor[int64], error) {
	return MaxPool3dWithIndices(x, kernel, stride, padding, dilation)
}

// maxPool3dForward returns the pooled values and per-output argmax logical
// flat indices into x.
func maxPool3dForward[T DType](x *Tensor[T], pm pool3dParams) (*Tensor[T], []int, error) {
	outNum := pm.n * pm.c * pm.outD * pm.outH * pm.outW
	data := make([]T, outNum)
	arg := make([]int, outNum)
	sd, sh, sw := x.Impl.Strides[2], x.Impl.Strides[3], x.Impl.Strides[4]
	perPlane := pm.d * pm.h * pm.w
	on := 0
	for ni := range pm.n {
		for ci := range pm.c {
			base := x.Impl.Offset + ni*x.Impl.Strides[0] + ci*x.Impl.Strides[1]
			for od := range pm.outD {
				for oh := range pm.outH {
					for ow := range pm.outW {
						var best T
						bestFlat := -1
						seen := false
						forEachPool3dPos(pm, od, oh, ow, func(id, ih, iw int) {
							v := x.Impl.Data[base+id*sd+ih*sh+iw*sw]
							if !seen || gtAny(any(v), any(best)) {
								best, bestFlat, seen = v, ((ni*pm.c+ci)*perPlane+id*pm.h+ih)*pm.w+iw, true
							}
						})
						if !seen {
							return nil, nil, fmt.Errorf("%w: empty max-pool window", ErrShapeMismatch)
						}
						data[on], arg[on] = best, bestFlat
						on++
					}
				}
			}
		}
	}
	out, err := tensorFrom(data, []int{pm.n, pm.c, pm.outD, pm.outH, pm.outW})
	return out, arg, err
}

// AvgPool3d is 3-D average pooling over [N,C,D,H,W] (aten::avg_pool3d).
// countIncludePad divides by the full kernel volume (padding counted as zero);
// otherwise it divides by the number of in-bounds positions.
func AvgPool3d[T DType](x *Tensor[T], kernel, stride []int, padding, dilation int, countIncludePad bool) (*Tensor[T], error) {
	pm, err := newPool3dParams(x.Impl.Sizes, kernel, stride, padding, dilation)
	if err != nil {
		return nil, err
	}
	src := x.Impl.Sizes
	var divs []int
	if tracingMode {
		TraceAttrs("k", append([]int{}, kernel...), "s", append([]int{}, stride...),
			"p", []int{padding, padding, padding}, "cip", boolToInt64(countIncludePad))
	}
	return record("AvgPool3d", []*Tensor[T]{x},
		func() (*Tensor[T], error) {
			out, d, err := avgPool3dForward(x, pm, countIncludePad)
			divs = d
			return out, err
		},
		func(g, _ *Tensor[T]) ([]*Tensor[T], error) {
			// 二阶：grad 槽 = 同几何 forward、x 槽零（torch 探针）。
			return poolGradM("AvgPool3dGradM", g, x,
				func(gg *Tensor[T]) (*Tensor[T], error) { return avgPool3dBackward(gg, pm, divs, src), nil },
				func(g2 *Tensor[T]) (*Tensor[T], error) {
					o, _, err := avgPool3dForward(g2, pm, countIncludePad)
					return o, err
				})
		},
		// jvp：线性算子——切线 = 同算子作用于切线（探针钉）。
		func(ins, tans []*Tensor[T], o *Tensor[T]) (*Tensor[T], error) {
			return AvgPool3d(tans[0], kernel, stride, padding, dilation, countIncludePad)
		})
}

// AvgPool3d is the method form of AvgPool3d.
func (x *Tensor[T]) AvgPool3d(kernel, stride []int, padding, dilation int, countIncludePad bool) (*Tensor[T], error) {
	return AvgPool3d(x, kernel, stride, padding, dilation, countIncludePad)
}

// avgPool3dForward returns the averaged output and per-output divisor.
func avgPool3dForward[T DType](x *Tensor[T], pm pool3dParams, countIncludePad bool) (*Tensor[T], []int, error) {
	outNum := pm.n * pm.c * pm.outD * pm.outH * pm.outW
	data := make([]T, outNum)
	divs := make([]int, outNum)
	sd, sh, sw := x.Impl.Strides[2], x.Impl.Strides[3], x.Impl.Strides[4]
	on := 0
	for ni := range pm.n {
		for ci := range pm.c {
			base := x.Impl.Offset + ni*x.Impl.Strides[0] + ci*x.Impl.Strides[1]
			for od := range pm.outD {
				for oh := range pm.outH {
					for ow := range pm.outW {
						sum, count := 0.0, 0
						forEachPool3dPos(pm, od, oh, ow, func(id, ih, iw int) {
							sum += asFloat64(x.Impl.Data[base+id*sd+ih*sh+iw*sw])
							count++
						})
						div := count
						if countIncludePad {
							div = pm.kD * pm.kH * pm.kW
						}
						if div == 0 {
							return nil, nil, fmt.Errorf("%w: empty avg-pool window", ErrShapeMismatch)
						}
						data[on] = fromFloat64[T](sum / float64(div))
						divs[on] = div
						on++
					}
				}
			}
		}
	}
	out, err := tensorFrom(data, []int{pm.n, pm.c, pm.outD, pm.outH, pm.outW})
	return out, divs, err
}

// avgPool3dBackward spreads each output gradient evenly over its window.
func avgPool3dBackward[T DType](g *Tensor[T], pm pool3dParams, divs, src []int) *Tensor[T] {
	out := &Tensor[T]{Impl: &TensorImpl[T]{Data: make([]T, product(src))}}
	_ = out.Impl.SetSizesAndStrides(src, nil)
	add := arith[T]().add
	sd, sh, sw := out.Impl.Strides[2], out.Impl.Strides[3], out.Impl.Strides[4]
	on := 0
	for ni := range pm.n {
		for ci := range pm.c {
			base := ni*out.Impl.Strides[0] + ci*out.Impl.Strides[1]
			for od := range pm.outD {
				for oh := range pm.outH {
					for ow := range pm.outW {
						gv := scaleFloat(flatValue(g, on), 1/float64(divs[on]))
						forEachPool3dPos(pm, od, oh, ow, func(id, ih, iw int) {
							off := base + id*sd + ih*sh + iw*sw
							out.Impl.Data[off] = add(out.Impl.Data[off], gv)
						})
						on++
					}
				}
			}
		}
	}
	return out
}

// AdaptiveMaxPool3d pools [N,C,D,H,W] to (oD,oH,oW) taking the max of each
// adaptive region (aten::adaptive_max_pool3d). Backward scatters to the
// first-seen argmax.
func AdaptiveMaxPool3d[T DType](x *Tensor[T], oD, oH, oW int) (*Tensor[T], error) {
	if err := adaptiveRank3d(x.Impl.Sizes, "adaptive_max_pool3d"); err != nil {
		return nil, err
	}
	if oD <= 0 || oH <= 0 || oW <= 0 {
		return nil, fmt.Errorf("%w: adaptive_max_pool3d output %dx%dx%d", ErrShapeMismatch, oD, oH, oW)
	}
	src := x.Impl.Sizes
	var arg []int
	return record("AdaptiveMaxPool3d", []*Tensor[T]{x},
		func() (*Tensor[T], error) {
			out, a, err := adaptiveMaxPool3dForward(x, oD, oH, oW)
			arg = a
			return out, err
		},
		func(g, _ *Tensor[T]) ([]*Tensor[T], error) {
			// 二阶：grad 槽 = arg 位置 gather、x 槽零（torch 探针）。
			return poolGradM("AdaptiveMaxPool3dGradM", g, x,
				func(gg *Tensor[T]) (*Tensor[T], error) { return scatterPoolGrad(arg, src, gg), nil },
				func(g2 *Tensor[T]) (*Tensor[T], error) {
					return jvpPoolGather(g2, arg, []int{x.Impl.Sizes[0], x.Impl.Sizes[1], oD, oH, oW}), nil
				})
		},
		// jvp：值位切线 = argmax 位置 gather。
		func(ins, tans []*Tensor[T], o *Tensor[T]) (*Tensor[T], error) {
			return jvpPoolGather(tans[0], arg, []int{x.Impl.Sizes[0], x.Impl.Sizes[1], oD, oH, oW}), nil
		})
}

// AdaptiveMaxPool3d is the method form of AdaptiveMaxPool3d.
func (x *Tensor[T]) AdaptiveMaxPool3d(oD, oH, oW int) (*Tensor[T], error) {
	return AdaptiveMaxPool3d(x, oD, oH, oW)
}

// adaptiveRank3d validates [N,C,D,H,W] rank for adaptive 3-D pooling.
func adaptiveRank3d(sizes []int, name string) error {
	if len(sizes) != 5 {
		return fmt.Errorf("%w: %s expects [N,C,D,H,W], got %v", ErrShapeMismatch, name, sizes)
	}
	return nil
}

// adaptiveMaxPool3dForward returns the max pooled output and argmax indices.
func adaptiveMaxPool3dForward[T DType](x *Tensor[T], oD, oH, oW int) (*Tensor[T], []int, error) {
	n, c, d, h, w := x.Impl.Sizes[0], x.Impl.Sizes[1], x.Impl.Sizes[2], x.Impl.Sizes[3], x.Impl.Sizes[4]
	data := make([]T, n*c*oD*oH*oW)
	arg := make([]int, len(data))
	sd, sh, sw := x.Impl.Strides[2], x.Impl.Strides[3], x.Impl.Strides[4]
	perPlane := d * h * w
	on := 0
	for ni := range n {
		for ci := range c {
			base := x.Impl.Offset + ni*x.Impl.Strides[0] + ci*x.Impl.Strides[1]
			for od := range oD {
				ds, de := adaptiveBounds(od, d, oD)
				for oh := range oH {
					hs, he := adaptiveBounds(oh, h, oH)
					for ow := range oW {
						ws, we := adaptiveBounds(ow, w, oW)
						var best T
						bestFlat := -1
						seen := false
						for id := ds; id < de; id++ {
							for ih := hs; ih < he; ih++ {
								for iw := ws; iw < we; iw++ {
									v := x.Impl.Data[base+id*sd+ih*sh+iw*sw]
									if !seen || gtAny(any(v), any(best)) {
										best, bestFlat, seen = v, ((ni*c+ci)*perPlane+id*h+ih)*w+iw, true
									}
								}
							}
						}
						if !seen {
							return nil, nil, fmt.Errorf("%w: empty adaptive max window", ErrShapeMismatch)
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

// AdaptiveAvgPool3d pools [N,C,D,H,W] to (oD,oH,oW) by averaging each
// adaptive region (aten::adaptive_avg_pool3d). Backward spreads the gradient
// evenly.
func AdaptiveAvgPool3d[T DType](x *Tensor[T], oD, oH, oW int) (*Tensor[T], error) {
	if err := adaptiveRank3d(x.Impl.Sizes, "adaptive_avg_pool3d"); err != nil {
		return nil, err
	}
	if oD <= 0 || oH <= 0 || oW <= 0 {
		return nil, fmt.Errorf("%w: adaptive_avg_pool3d output %dx%dx%d", ErrShapeMismatch, oD, oH, oW)
	}
	src := x.Impl.Sizes
	TraceAttrs("out", []int{oD, oH, oW})
	return record("AdaptiveAvgPool3d", []*Tensor[T]{x},
		func() (*Tensor[T], error) { return adaptiveAvgPool3dForward(x, oD, oH, oW) },
		func(g, _ *Tensor[T]) ([]*Tensor[T], error) {
			// 二阶：grad 槽 = 同几何 forward、x 槽零（torch 探针）。
			return poolGradM("AdaptiveAvgPool3dGradM", g, x,
				func(gg *Tensor[T]) (*Tensor[T], error) { return adaptiveAvgPool3dBackward(gg, src, oD, oH, oW), nil },
				func(g2 *Tensor[T]) (*Tensor[T], error) { return adaptiveAvgPool3dForward(g2, oD, oH, oW) })
		},
		// jvp：线性算子——切线 = 同算子作用于切线。
		func(ins, tans []*Tensor[T], o *Tensor[T]) (*Tensor[T], error) {
			return AdaptiveAvgPool3d(tans[0], oD, oH, oW)
		})
}

// AdaptiveAvgPool3d is the method form of AdaptiveAvgPool3d.
func (x *Tensor[T]) AdaptiveAvgPool3d(oD, oH, oW int) (*Tensor[T], error) {
	return AdaptiveAvgPool3d(x, oD, oH, oW)
}

// adaptiveAvgPool3dForward averages each adaptive region.
func adaptiveAvgPool3dForward[T DType](x *Tensor[T], oD, oH, oW int) (*Tensor[T], error) {
	n, c, d, h, w := x.Impl.Sizes[0], x.Impl.Sizes[1], x.Impl.Sizes[2], x.Impl.Sizes[3], x.Impl.Sizes[4]
	data := make([]T, n*c*oD*oH*oW)
	sd, sh, sw := x.Impl.Strides[2], x.Impl.Strides[3], x.Impl.Strides[4]
	on := 0
	for ni := range n {
		for ci := range c {
			base := x.Impl.Offset + ni*x.Impl.Strides[0] + ci*x.Impl.Strides[1]
			for od := range oD {
				ds, de := adaptiveBounds(od, d, oD)
				for oh := range oH {
					hs, he := adaptiveBounds(oh, h, oH)
					for ow := range oW {
						ws, we := adaptiveBounds(ow, w, oW)
						sum, count := 0.0, 0
						for id := ds; id < de; id++ {
							for ih := hs; ih < he; ih++ {
								for iw := ws; iw < we; iw++ {
									sum += asFloat64(x.Impl.Data[base+id*sd+ih*sh+iw*sw])
									count++
								}
							}
						}
						if count == 0 {
							return nil, fmt.Errorf("%w: empty adaptive window", ErrShapeMismatch)
						}
						data[on] = fromFloat64[T](sum / float64(count))
						on++
					}
				}
			}
		}
	}
	return tensorFrom(data, []int{n, c, oD, oH, oW})
}

// adaptiveAvgPool3dBackward spreads the gradient over each adaptive region.
func adaptiveAvgPool3dBackward[T DType](g *Tensor[T], src []int, oD, oH, oW int) *Tensor[T] {
	n, c, d, h, w := src[0], src[1], src[2], src[3], src[4]
	out := &Tensor[T]{Impl: &TensorImpl[T]{Data: make([]T, product(src))}}
	_ = out.Impl.SetSizesAndStrides(src, nil)
	sd, sh, sw := out.Impl.Strides[2], out.Impl.Strides[3], out.Impl.Strides[4]
	add := arith[T]().add
	on := 0
	for ni := range n {
		for ci := range c {
			base := ni*out.Impl.Strides[0] + ci*out.Impl.Strides[1]
			for od := range oD {
				ds, de := adaptiveBounds(od, d, oD)
				for oh := range oH {
					hs, he := adaptiveBounds(oh, h, oH)
					for ow := range oW {
						ws, we := adaptiveBounds(ow, w, oW)
						div := float64((de - ds) * (he - hs) * (we - ws))
						gv := scaleFloat(flatValue(g, on), 1/div)
						for id := ds; id < de; id++ {
							for ih := hs; ih < he; ih++ {
								for iw := ws; iw < we; iw++ {
									off := base + id*sd + ih*sh + iw*sw
									out.Impl.Data[off] = add(out.Impl.Data[off], gv)
								}
							}
						}
						on++
					}
				}
			}
		}
	}
	return out
}

// MaxUnpool3d inverse of max_pool3d over [N,C,D,H,W] (aten::max_unpool3d),
// with the same scatter/gather convention as MaxUnpool1d/2d: outputSize is
// the [D,H,W] of the reconstruction; uncovered positions are zero; indices
// are plain data (no gradient) so backward gathers at the scattered spots.
func MaxUnpool3d[T DType](input *Tensor[T], indices *Tensor[int64], outputSize []int) (*Tensor[T], error) {
	if len(input.Impl.Sizes) != 5 {
		return nil, fmt.Errorf("%w: max_unpool3d expects [N,C,D,H,W], got %v", ErrShapeMismatch, input.Impl.Sizes)
	}
	sizes, planeLen, err := unpoolPlan(input.Impl.Sizes, indices.Impl.Sizes, outputSize, 3, "max_unpool3d")
	if err != nil {
		return nil, err
	}
	ix := indexInts(indices)
	var arg []int
	out, err := record("MaxUnpool3d", []*Tensor[T]{input},
		func() (*Tensor[T], error) {
			o, a, ferr := unpoolForward(input, ix, sizes, planeLen)
			arg = a
			return o, ferr
		},
		func(g, _ *Tensor[T]) ([]*Tensor[T], error) {
			// 二阶同 MaxUnpool1d：x 槽 nil（未使用），grad 槽散射加。
			return unpoolGradM("MaxUnpool3dGradM", g, input,
				func(gg *Tensor[T]) (*Tensor[T], error) { return unpoolBackward(gg, arg, input.Impl.Sizes), nil },
				func(g2 *Tensor[T]) (*Tensor[T], error) { return unpoolScatterAdd(g2, arg, sizes) })
		})
	return out, err
}

// MaxUnpool3d is the method form of MaxUnpool3d.
func (input *Tensor[T]) MaxUnpool3d(indices *Tensor[int64], outputSize []int) (*Tensor[T], error) {
	return MaxUnpool3d(input, indices, outputSize)
}
