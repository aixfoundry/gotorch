package gotorch

import (
	"fmt"
	"slices"
)

// pool2dParams is the normalized geometry of a 2-D pooling window.
type pool2dParams struct {
	n, c, h, w int
	kH, kW     int
	sH, sW     int
	pH, pW     int
	dH, dW     int
	outH, outW int
}

// newPool2dParams validates the [N,C,H,W] input and kernel/stride/padding/
// dilation arguments, then computes the output size with the PyTorch formula
// floor((H+2p-d*(k-1)-1)/s)+1.
func newPool2dParams(sizes, kernel, stride []int, padding, dilation int) (pool2dParams, error) {
	var p pool2dParams
	if len(sizes) != 4 {
		return p, fmt.Errorf("%w: pool2d expects [N,C,H,W], got %v", ErrShapeMismatch, sizes)
	}
	if len(kernel) != 2 || kernel[0] <= 0 || kernel[1] <= 0 {
		return p, fmt.Errorf("%w: pool2d kernel %v", ErrShapeMismatch, kernel)
	}
	if padding < 0 {
		return p, fmt.Errorf("%w: pool2d negative padding %d", ErrShapeMismatch, padding)
	}
	if dilation <= 0 {
		dilation = 1
	}
	p.n, p.c, p.h, p.w = sizes[0], sizes[1], sizes[2], sizes[3]
	p.kH, p.kW = kernel[0], kernel[1]
	p.sH, p.sW = p.kH, p.kW // stride defaults to kernel
	switch len(stride) {
	case 0:
	case 2:
		if stride[0] <= 0 || stride[1] <= 0 {
			return p, fmt.Errorf("%w: pool2d stride %v", ErrShapeMismatch, stride)
		}
		p.sH, p.sW = stride[0], stride[1]
	default:
		return p, fmt.Errorf("%w: pool2d stride %v", ErrShapeMismatch, stride)
	}
	p.pH, p.pW = padding, padding
	p.dH, p.dW = dilation, dilation
	var err error
	if p.outH, err = poolOutDim(p.h, p.kH, p.sH, p.pH, p.dH); err != nil {
		return p, err
	}
	if p.outW, err = poolOutDim(p.w, p.kW, p.sW, p.pW, p.dW); err != nil {
		return p, err
	}
	return p, nil
}

// poolOutDim computes one pooling output dimension.
func poolOutDim(size, k, s, pad, dil int) (int, error) {
	numer := size + 2*pad - dil*(k-1) - 1
	if numer < 0 {
		return 0, fmt.Errorf("%w: pool output size <1 (input %d kernel %d stride %d pad %d dil %d)", ErrShapeMismatch, size, k, s, pad, dil)
	}
	return numer/s + 1, nil
}

// forEachPoolPos visits the in-bounds input positions of one max/avg-pool
// output window in scan order (out-of-bounds padding is skipped, giving the
// -inf semantics for max).
func forEachPoolPos(p pool2dParams, oh, ow int, fn func(ih, iw int)) {
	hs := oh*p.sH - p.pH
	ws := ow*p.sW - p.pW
	for i := range p.kH {
		ih := hs + i*p.dH
		if ih < 0 || ih >= p.h {
			continue
		}
		for j := range p.kW {
			iw := ws + j*p.dW
			if iw < 0 || iw >= p.w {
				continue
			}
			fn(ih, iw)
		}
	}
}

// MaxPool2d is 2-D max pooling over [N,C,H,W] (aten::max_pool2d). stride=nil
// means stride=kernel; dilation<=0 means 1. Backward scatters the gradient to
// the first-seen argmax of each window, matching PyTorch's tie rule.
func MaxPool2d[T DType](x *Tensor[T], kernel, stride []int, padding, dilation int) (*Tensor[T], error) {
	out, _, err := MaxPool2dWithIndices(x, kernel, stride, padding, dilation)
	return out, err
}

// MaxPool2d is the method form of MaxPool2d.
func (x *Tensor[T]) MaxPool2d(kernel, stride []int, padding, dilation int) (*Tensor[T], error) {
	return MaxPool2d(x, kernel, stride, padding, dilation)
}

// MaxPool2dWithIndices is MaxPool2d additionally returning the per-output
// argmax (aten::max_pool2d_with_indices). Indices are int64 flat positions
// within each [n,c] plane (in [0,H*W)), first-seen on ties, and are plain
// data — torch's indices output carries no gradient.
func MaxPool2dWithIndices[T DType](x *Tensor[T], kernel, stride []int, padding, dilation int) (*Tensor[T], *Tensor[int64], error) {
	pm, err := newPool2dParams(x.impl.sizes, kernel, stride, padding, dilation)
	if err != nil {
		return nil, nil, err
	}
	// PyTorch rejects max-pool padding above half the effective kernel: any
	// further would leave a fully-padded (empty) window.
	if 2*pm.pH > pm.dH*(pm.kH-1)+1 || 2*pm.pW > pm.dW*(pm.kW-1)+1 {
		return nil, nil, fmt.Errorf("%w: max_pool2d padding %d too large for kernel %v dilation %d", ErrShapeMismatch, padding, kernel, dilation)
	}
	src := x.impl.sizes
	var arg []int
	var idx *Tensor[int64]
	out, err := record("MaxPool2dWithIndices", []*Tensor[T]{x},
		func() (*Tensor[T], error) {
			o, a, ferr := maxPoolForward(x, pm)
			if ferr != nil {
				return nil, ferr
			}
			arg = a
			ix := make([]int64, len(a))
			for i, v := range a {
				ix[i] = int64(v)
			}
			idx, ferr = tensorFrom(ix, []int{pm.n, pm.c, pm.outH, pm.outW})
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

// MaxPool2dWithIndices is the method form of MaxPool2dWithIndices.
func (x *Tensor[T]) MaxPool2dWithIndices(kernel, stride []int, padding, dilation int) (*Tensor[T], *Tensor[int64], error) {
	return MaxPool2dWithIndices(x, kernel, stride, padding, dilation)
}

// maxPoolForward returns the pooled values and per-output argmax logical flat
// indices into x.
func maxPoolForward[T DType](x *Tensor[T], pm pool2dParams) (*Tensor[T], []int, error) {
	outNum := pm.n * pm.c * pm.outH * pm.outW
	data := make([]T, outNum)
	arg := make([]int, outNum)
	sh, sw := x.impl.strides[2], x.impl.strides[3]
	on := 0
	for ni := range pm.n {
		for ci := range pm.c {
			base := x.impl.offset + ni*x.impl.strides[0] + ci*x.impl.strides[1]
			for oh := range pm.outH {
				for ow := range pm.outW {
					var best T
					bestFlat := -1
					seen := false
					forEachPoolPos(pm, oh, ow, func(ih, iw int) {
						v := x.impl.data[base+ih*sh+iw*sw]
						if !seen || gtAny(any(v), any(best)) {
							best, bestFlat, seen = v, ((ni*pm.c+ci)*pm.h+ih)*pm.w+iw, true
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
	out, err := tensorFrom(data, []int{pm.n, pm.c, pm.outH, pm.outW})
	return out, arg, err
}

// scatterPoolGrad adds the per-output gradient at the recorded argmax
// positions of a zeroed input-shaped gradient.
func scatterPoolGrad[T DType](arg, src []int, g *Tensor[T]) *Tensor[T] {
	out := &Tensor[T]{impl: &tensorImpl[T]{data: make([]T, product(src))}}
	_ = out.impl.setSizesAndStrides(src, nil)
	add := arith[T]().add
	for i, flat := range arg {
		out.impl.data[flat] = add(out.impl.data[flat], flatValue(g, i))
	}
	return out
}

// AvgPool2d is 2-D average pooling over [N,C,H,W] (aten::avg_pool2d).
// countIncludePad divides by the full kernel area (padding counted as zero);
// otherwise it divides by the number of in-bounds positions.
func AvgPool2d[T DType](x *Tensor[T], kernel, stride []int, padding, dilation int, countIncludePad bool) (*Tensor[T], error) {
	pm, err := newPool2dParams(x.impl.sizes, kernel, stride, padding, dilation)
	if err != nil {
		return nil, err
	}
	src := x.impl.sizes
	var divs []int
	return record("AvgPool2d", []*Tensor[T]{x},
		func() (*Tensor[T], error) {
			out, d, err := avgPoolForward(x, pm, countIncludePad)
			divs = d
			return out, err
		},
		func(g, _ *Tensor[T]) ([]*Tensor[T], error) {
			return []*Tensor[T]{avgPoolBackward(g, pm, divs, src)}, nil
		})
}

// AvgPool2d is the method form of AvgPool2d.
func (x *Tensor[T]) AvgPool2d(kernel, stride []int, padding, dilation int, countIncludePad bool) (*Tensor[T], error) {
	return AvgPool2d(x, kernel, stride, padding, dilation, countIncludePad)
}

// avgPoolForward returns the averaged output and per-output divisor.
func avgPoolForward[T DType](x *Tensor[T], pm pool2dParams, countIncludePad bool) (*Tensor[T], []int, error) {
	outNum := pm.n * pm.c * pm.outH * pm.outW
	data := make([]T, outNum)
	divs := make([]int, outNum)
	sh, sw := x.impl.strides[2], x.impl.strides[3]
	on := 0
	for ni := range pm.n {
		for ci := range pm.c {
			base := x.impl.offset + ni*x.impl.strides[0] + ci*x.impl.strides[1]
			for oh := range pm.outH {
				for ow := range pm.outW {
					sum, count := 0.0, 0
					forEachPoolPos(pm, oh, ow, func(ih, iw int) {
						sum += asFloat64(x.impl.data[base+ih*sh+iw*sw])
						count++
					})
					div := count
					if countIncludePad {
						div = pm.kH * pm.kW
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
	out, err := tensorFrom(data, []int{pm.n, pm.c, pm.outH, pm.outW})
	return out, divs, err
}

// avgPoolBackward spreads each output gradient evenly over its window.
func avgPoolBackward[T DType](g *Tensor[T], pm pool2dParams, divs, src []int) *Tensor[T] {
	out := &Tensor[T]{impl: &tensorImpl[T]{data: make([]T, product(src))}}
	_ = out.impl.setSizesAndStrides(src, nil)
	add := arith[T]().add
	sh, sw := out.impl.strides[2], out.impl.strides[3]
	on := 0
	for ni := range pm.n {
		for ci := range pm.c {
			base := ni*out.impl.strides[0] + ci*out.impl.strides[1]
			for oh := range pm.outH {
				for ow := range pm.outW {
					gv := scaleFloat(flatValue(g, on), 1/float64(divs[on]))
					forEachPoolPos(pm, oh, ow, func(ih, iw int) {
						off := base + ih*sh + iw*sw
						out.impl.data[off] = add(out.impl.data[off], gv)
					})
					on++
				}
			}
		}
	}
	return out
}

// adaptiveBounds returns the half-open [start,end) input range pooled into
// output position i (PyTorch adaptive pooling: floor start, ceil end).
func adaptiveBounds(i, inSize, outSize int) (int, int) {
	start := i * inSize / outSize
	end := ((i+1)*inSize + outSize - 1) / outSize
	return start, min(end, inSize)
}

// AdaptiveAvgPool2d pools [N,C,H,W] to (oH,oW) by averaging each adaptive
// region (aten::adaptive_avg_pool2d). Backward spreads the gradient evenly.
func AdaptiveAvgPool2d[T DType](x *Tensor[T], oH, oW int) (*Tensor[T], error) {
	if len(x.impl.sizes) != 4 {
		return nil, fmt.Errorf("%w: adaptive_avg_pool2d expects [N,C,H,W], got %v", ErrShapeMismatch, x.impl.sizes)
	}
	if oH <= 0 || oW <= 0 {
		return nil, fmt.Errorf("%w: adaptive_avg_pool2d output %dx%d", ErrShapeMismatch, oH, oW)
	}
	src := x.impl.sizes
	return record("AdaptiveAvgPool2d", []*Tensor[T]{x},
		func() (*Tensor[T], error) { return adaptiveAvgPoolForward(x, oH, oW) },
		func(g, _ *Tensor[T]) ([]*Tensor[T], error) {
			return []*Tensor[T]{adaptiveAvgPoolBackward(g, src, oH, oW)}, nil
		})
}

// AdaptiveAvgPool2d is the method form of AdaptiveAvgPool2d.
func (x *Tensor[T]) AdaptiveAvgPool2d(oH, oW int) (*Tensor[T], error) {
	return AdaptiveAvgPool2d(x, oH, oW)
}

// adaptiveAvgPoolForward averages each adaptive region.
func adaptiveAvgPoolForward[T DType](x *Tensor[T], oH, oW int) (*Tensor[T], error) {
	n, c, h, w := x.impl.sizes[0], x.impl.sizes[1], x.impl.sizes[2], x.impl.sizes[3]
	data := make([]T, n*c*oH*oW)
	sh, sw := x.impl.strides[2], x.impl.strides[3]
	on := 0
	for ni := range n {
		for ci := range c {
			base := x.impl.offset + ni*x.impl.strides[0] + ci*x.impl.strides[1]
			for oh := range oH {
				hs, he := adaptiveBounds(oh, h, oH)
				for ow := range oW {
					ws, we := adaptiveBounds(ow, w, oW)
					sum, count := 0.0, 0
					for ih := hs; ih < he; ih++ {
						for iw := ws; iw < we; iw++ {
							sum += asFloat64(x.impl.data[base+ih*sh+iw*sw])
							count++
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
	return tensorFrom(data, []int{n, c, oH, oW})
}

// adaptiveAvgPoolBackward spreads the gradient over each adaptive region.
func adaptiveAvgPoolBackward[T DType](g *Tensor[T], src []int, oH, oW int) *Tensor[T] {
	n, c, h, w := src[0], src[1], src[2], src[3]
	out := &Tensor[T]{impl: &tensorImpl[T]{data: make([]T, product(src))}}
	_ = out.impl.setSizesAndStrides(src, nil)
	sh, sw := out.impl.strides[2], out.impl.strides[3]
	add := arith[T]().add
	on := 0
	for ni := range n {
		for ci := range c {
			base := ni*out.impl.strides[0] + ci*out.impl.strides[1]
			for oh := range oH {
				hs, he := adaptiveBounds(oh, h, oH)
				for ow := range oW {
					ws, we := adaptiveBounds(ow, w, oW)
					div := float64((he - hs) * (we - ws))
					gv := scaleFloat(flatValue(g, on), 1/div)
					for ih := hs; ih < he; ih++ {
						for iw := ws; iw < we; iw++ {
							off := base + ih*sh + iw*sw
							out.impl.data[off] = add(out.impl.data[off], gv)
						}
					}
					on++
				}
			}
		}
	}
	return out
}

// AdaptiveMaxPool2d pools [N,C,H,W] to (oH,oW) taking the max of each
// adaptive region (aten::adaptive_max_pool2d). Backward scatters to the
// first-seen argmax.
func AdaptiveMaxPool2d[T DType](x *Tensor[T], oH, oW int) (*Tensor[T], error) {
	if len(x.impl.sizes) != 4 {
		return nil, fmt.Errorf("%w: adaptive_max_pool2d expects [N,C,H,W], got %v", ErrShapeMismatch, x.impl.sizes)
	}
	if oH <= 0 || oW <= 0 {
		return nil, fmt.Errorf("%w: adaptive_max_pool2d output %dx%d", ErrShapeMismatch, oH, oW)
	}
	src := x.impl.sizes
	var arg []int
	return record("AdaptiveMaxPool2d", []*Tensor[T]{x},
		func() (*Tensor[T], error) {
			out, a, err := adaptiveMaxPoolForward(x, oH, oW)
			arg = a
			return out, err
		},
		func(g, _ *Tensor[T]) ([]*Tensor[T], error) {
			return []*Tensor[T]{scatterPoolGrad(arg, src, g)}, nil
		})
}

// AdaptiveMaxPool2d is the method form of AdaptiveMaxPool2d.
func (x *Tensor[T]) AdaptiveMaxPool2d(oH, oW int) (*Tensor[T], error) {
	return AdaptiveMaxPool2d(x, oH, oW)
}

// adaptiveMaxPoolForward returns the max pooled output and argmax indices.
func adaptiveMaxPoolForward[T DType](x *Tensor[T], oH, oW int) (*Tensor[T], []int, error) {
	n, c, h, w := x.impl.sizes[0], x.impl.sizes[1], x.impl.sizes[2], x.impl.sizes[3]
	data := make([]T, n*c*oH*oW)
	arg := make([]int, len(data))
	sh, sw := x.impl.strides[2], x.impl.strides[3]
	on := 0
	for ni := range n {
		for ci := range c {
			base := x.impl.offset + ni*x.impl.strides[0] + ci*x.impl.strides[1]
			for oh := range oH {
				hs, he := adaptiveBounds(oh, h, oH)
				for ow := range oW {
					ws, we := adaptiveBounds(ow, w, oW)
					var best T
					bestFlat := -1
					seen := false
					for ih := hs; ih < he; ih++ {
						for iw := ws; iw < we; iw++ {
							v := x.impl.data[base+ih*sh+iw*sw]
							if !seen || gtAny(any(v), any(best)) {
								best, bestFlat, seen = v, ((ni*c+ci)*h+ih)*w+iw, true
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
	out, err := tensorFrom(data, []int{n, c, oH, oW})
	return out, arg, err
}

// lpNorm validates the LPPool norm type (only p=1 and p=2 are supported).
func lpNorm(p float64) error {
	if p != 1 && p != 2 {
		return fmt.Errorf("%w: lp_pool norm_type %v, want 1 or 2", ErrShapeMismatch, p)
	}
	return nil
}

// lpGeometry validates one LP pool call: rank, kernel/stride arity, p, and
// divisibility of the unpooled remainder (torch lp_pool floors the output
// size and requires kernel ≤ input and stride > 0).
func lpGeometry[T DType](x *Tensor[T], p float64, kernel, stride []int, dims int, name string) error {
	if err := lpNorm(p); err != nil {
		return err
	}
	if len(x.impl.sizes) != dims {
		return fmt.Errorf("%w: %s expects rank %d, got %v", ErrShapeMismatch, name, dims, x.impl.sizes)
	}
	if len(kernel) != dims-2 {
		return fmt.Errorf("%w: %s kernel %v", ErrShapeMismatch, name, kernel)
	}
	if len(stride) > dims-2 {
		return fmt.Errorf("%w: %s stride %v", ErrShapeMismatch, name, stride)
	}
	st := stride
	if len(st) == 0 {
		st = kernel
	}
	for i := range dims - 2 {
		in, k, s := x.impl.sizes[2+i], kernel[i], st[i]
		if k <= 0 || s <= 0 {
			return fmt.Errorf("%w: %s kernel/stride %v/%v", ErrShapeMismatch, name, kernel, stride)
		}
		if _, err := poolOutDim(in, k, s, 0, 1); err != nil {
			return fmt.Errorf("%w: %s", err, name)
		}
	}
	return nil
}

// LPPool1d is 1-D L_p norm pooling over [N,C,L] (aten::lp_pool1d):
// f(w) = (Σwᵢ²)^(1/2) for p=2; p=1 matches ATen's LP_POOL_P1, the signed
// window sum -Σwᵢ. stride=nil means stride=kernel (torch requires
// divisibility of the length by the kernel).
func LPPool1d[T DType](x *Tensor[T], p float64, kernel, stride []int) (*Tensor[T], error) {
	if err := lpGeometry(x, p, kernel, stride, 3, "lp_pool1d"); err != nil {
		return nil, err
	}
	var keep []lpSaved
	var saved *Tensor[T]
	st := stride
	if len(st) == 0 {
		st = kernel
	}
	out, err := record("LPPool1d", []*Tensor[T]{x},
		func() (*Tensor[T], error) {
			o, k, ferr := lpForward(x, p, kernel, st, false)
			keep, saved = k, o
			return o, ferr
		},
		func(g, _ *Tensor[T]) ([]*Tensor[T], error) {
			return []*Tensor[T]{lpBackward(g, saved, x.impl.sizes, p, keep)}, nil
		})
	return out, err
}

// LPPool1d is the method form of LPPool1d.
func (x *Tensor[T]) LPPool1d(p float64, kernel, stride []int) (*Tensor[T], error) {
	return LPPool1d(x, p, kernel, stride)
}

// LPPool2d is 2-D L_p norm pooling over [N,C,H,W] (aten::lp_pool2d),
// with the same norm convention as LPPool1d. stride=nil means stride=kernel.
func LPPool2d[T DType](x *Tensor[T], p float64, kernel, stride []int) (*Tensor[T], error) {
	if err := lpGeometry(x, p, kernel, stride, 4, "lp_pool2d"); err != nil {
		return nil, err
	}
	var keep []lpSaved
	var saved *Tensor[T]
	st := stride
	if len(st) == 0 {
		st = kernel
	}
	out, err := record("LPPool2d", []*Tensor[T]{x},
		func() (*Tensor[T], error) {
			o, k, ferr := lpForward(x, p, kernel, st, true)
			keep, saved = k, o
			return o, ferr
		},
		func(g, _ *Tensor[T]) ([]*Tensor[T], error) {
			return []*Tensor[T]{lpBackward(g, saved, x.impl.sizes, p, keep)}, nil
		})
	return out, err
}

// LPPool2d is the method form of LPPool2d.
func (x *Tensor[T]) LPPool2d(p float64, kernel, stride []int) (*Tensor[T], error) {
	return LPPool2d(x, p, kernel, stride)
}

// lpOutSizes returns the pooling output shape (floor((in-k)/s)+1 per axis).
func lpOutSizes(sizes, kernel, stride []int) []int {
	out := append([]int(nil), sizes[:2]...)
	for i, k := range kernel {
		out = append(out, (sizes[2+i]-k)/stride[i]+1)
	}
	return out
}

// lpForward computes the pooled values. It returns a flat list of
// (outIndex, inFlat, value) triples for the nonzero window elements; the
// backward folds them into per-input gradients, and zero elements drop out
// because their gradient factor (x/‖w‖₂ or any constant) is 0.
func lpForward[T DType](x *Tensor[T], p float64, kernel, stride []int, is2d bool) (*Tensor[T], []lpSaved, error) {
	outSizes := lpOutSizes(x.impl.sizes, kernel, stride)
	w := x.impl.sizes[len(x.impl.sizes)-1]
	perPlane := product(x.impl.sizes[2:])
	planeStride := x.impl.strides[0]
	cStride := x.impl.strides[1]
	// spatial strides: 1d folds the row onto the channel axes, so the last
	// stride is always the innermost spatial step
	sh := x.impl.strides[len(x.impl.strides)-1]
	sl := sh
	if is2d {
		sl = x.impl.strides[len(x.impl.strides)-2]
	}
	data := make([]T, product(outSizes))
	keep := make([]lpSaved, 0, 2*len(data))
	mul, add := arith[T]().mul, arith[T]().add
	on := 0
	for ni := range x.impl.sizes[0] {
		for ci := range x.impl.sizes[1] {
			base := x.impl.offset + ni*planeStride + ci*cStride
			for oh := range outSizes[2] {
				wOut := 1
				sW := 1
				if is2d {
					wOut = outSizes[3]
					sW = stride[1]
				}
				for ow := range wOut {
					var sum2 T
					var sgn T
					for i := range kernel[0] {
						jLen := 1
						if is2d {
							jLen = kernel[1]
						}
						for j := range jLen {
							ih := oh*stride[0] + i
							iw := ow*sW + j
							v := x.impl.data[base+ih*sl+iw*sh]
							if v == zeroTyped[T]() {
								continue
							}
							rowLen := 1 // 1d: ih is already the in-plane coordinate
							if is2d {
								rowLen = w
							}
							keep = append(keep, lpSaved{out: on, flat: (ni*x.impl.sizes[1]+ci)*perPlane + ih*rowLen + iw, v: v})
							if p == 1 {
								// ATen LP_POOL_P1: signed window sum -Σwᵢ
								sgn = add(sgn, v)
							} else {
								sum2 = add(sum2, mul(v, v))
							}
						}
					}
					if p == 1 {
						data[on] = sgn
					} else {
						data[on] = fnSqrt(sum2)
					}
					on++
				}
			}
		}
	}
	out, err := tensorFrom(data, outSizes)
	return out, keep, err
}

// lpBackward spreads g through each window element's norm derivative.
// p=1 (signed sum): ∂out/∂xᵢ = 1 — gradient scatters unchanged; p=2:
// ∂out/∂xᵢ = xᵢ/out. Elements outside any nonzero window get 0 implicitly.
func lpBackward[T DType](g, out *Tensor[T], src []int, p float64, keep []lpSaved) *Tensor[T] {
	grad := &Tensor[T]{impl: &tensorImpl[T]{data: make([]T, product(src))}}
	_ = grad.impl.setSizesAndStrides(src, nil)
	mul, div, add := arith[T]().mul, arith[T]().div, arith[T]().add
	for _, kv := range keep {
		gv := flatValue(g, kv.out)
		if p == 2 {
			// x/out; forward kept only nonzero elements so out > 0 here
			gv = mul(div(kv.v.(T), flatValue(out, kv.out)), gv)
		}
		grad.impl.data[kv.flat] = add(grad.impl.data[kv.flat], gv)
	}
	return grad
}

// lpSaved is one nonzero window element saved for the backward pass: the
// output position it fed, its input flat index, and the input value.
type lpSaved struct {
	out  int
	flat int
	v    any
}

// LPPool3d is 3-D L_p norm pooling over [N,C,D,H,W] (aten::lp_pool3d),
// with the same norm convention as LPPool1d/2d (p=1 signed window sum,
// p=2 window ‖·‖₂). stride=nil means stride=kernel.
func LPPool3d[T DType](x *Tensor[T], p float64, kernel, stride []int) (*Tensor[T], error) {
	if err := lpGeometry(x, p, kernel, stride, 5, "lp_pool3d"); err != nil {
		return nil, err
	}
	var keep []lpSaved
	var saved *Tensor[T]
	st := stride
	if len(st) == 0 {
		st = kernel
	}
	out, err := record("LPPool3d", []*Tensor[T]{x},
		func() (*Tensor[T], error) {
			o, k, ferr := lpForward3d(x, p, kernel, st)
			keep, saved = k, o
			return o, ferr
		},
		func(g, _ *Tensor[T]) ([]*Tensor[T], error) {
			return []*Tensor[T]{lpBackward(g, saved, x.impl.sizes, p, keep)}, nil
		})
	return out, err
}

// LPPool3d is the method form of LPPool3d.
func (x *Tensor[T]) LPPool3d(p float64, kernel, stride []int) (*Tensor[T], error) {
	return LPPool3d(x, p, kernel, stride)
}

// lpForward3d is lpForward for rank-5 inputs: three spatial axes (D,H,W),
// per-plane flat indices keep the (D·H·W) row-major composition.
func lpForward3d[T DType](x *Tensor[T], p float64, kernel, stride []int) (*Tensor[T], []lpSaved, error) {
	outSizes := lpOutSizes(x.impl.sizes, kernel, stride)
	h, w := x.impl.sizes[3], x.impl.sizes[4]
	perPlane := product(x.impl.sizes[2:])
	planeStride := x.impl.strides[0]
	cStride := x.impl.strides[1]
	sd, sh, sw := x.impl.strides[2], x.impl.strides[3], x.impl.strides[4]
	data := make([]T, product(outSizes))
	keep := make([]lpSaved, 0, 2*len(data))
	mul, add := arith[T]().mul, arith[T]().add
	on := 0
	for ni := range x.impl.sizes[0] {
		for ci := range x.impl.sizes[1] {
			base := x.impl.offset + ni*planeStride + ci*cStride
			for od := range outSizes[2] {
				for oh := range outSizes[3] {
					for ow := range outSizes[4] {
						var sum2 T
						var sgn T
						for i := range kernel[0] {
							for j := range kernel[1] {
								for k := range kernel[2] {
									id := od*stride[0] + i
									ih := oh*stride[1] + j
									iw := ow*stride[2] + k
									v := x.impl.data[base+id*sd+ih*sh+iw*sw]
									if v == zeroTyped[T]() {
										continue
									}
									keep = append(keep, lpSaved{out: on, flat: (ni*x.impl.sizes[1]+ci)*perPlane + id*h*w + ih*w + iw, v: v})
									if p == 1 {
										// ATen LP_POOL_P1: signed window sum -Σwᵢ
										sgn = add(sgn, v)
									} else {
										sum2 = add(sum2, mul(v, v))
									}
								}
							}
						}
						if p == 1 {
							data[on] = sgn
						} else {
							data[on] = fnSqrt(sum2)
						}
						on++
					}
				}
			}
		}
	}
	out, err := tensorFrom(data, outSizes)
	return out, keep, err
}

// MaxUnpool1d inverse of max_pool1d: scatters input back onto the flat
// positions recorded in indices (aten::max_unpool1d). outputSize is the
// spatial length of the reconstructed [N,C,L] output; uncovered positions
// are zero. Indices are plain data (no gradient), so backward gathers the
// gradient at the scattered positions.
func MaxUnpool1d[T DType](input *Tensor[T], indices *Tensor[int64], outputSize []int) (*Tensor[T], error) {
	if len(input.impl.sizes) != 3 {
		return nil, fmt.Errorf("%w: max_unpool1d expects [N,C,L], got %v", ErrShapeMismatch, input.impl.sizes)
	}
	sizes, planeLen, err := unpoolPlan(input.impl.sizes, indices.impl.sizes, outputSize, 1, "max_unpool1d")
	if err != nil {
		return nil, err
	}
	ix := indexInts(indices)
	var arg []int
	out, err := record("MaxUnpool1d", []*Tensor[T]{input},
		func() (*Tensor[T], error) {
			o, a, ferr := unpoolForward(input, ix, sizes, planeLen)
			arg = a
			return o, ferr
		},
		func(g, _ *Tensor[T]) ([]*Tensor[T], error) {
			return []*Tensor[T]{unpoolBackward(g, arg, input.impl.sizes)}, nil
		})
	return out, err
}

// MaxUnpool1d is the method form of MaxUnpool1d.
func (input *Tensor[T]) MaxUnpool1d(indices *Tensor[int64], outputSize []int) (*Tensor[T], error) {
	return MaxUnpool1d(input, indices, outputSize)
}

// MaxUnpool2d inverse of max_pool2d over [N,C,H,W] (aten::max_unpool2d),
// with the same scatter/gather convention as MaxUnpool1d.
func MaxUnpool2d[T DType](input *Tensor[T], indices *Tensor[int64], outputSize []int) (*Tensor[T], error) {
	if len(input.impl.sizes) != 4 {
		return nil, fmt.Errorf("%w: max_unpool2d expects [N,C,H,W], got %v", ErrShapeMismatch, input.impl.sizes)
	}
	sizes, planeLen, err := unpoolPlan(input.impl.sizes, indices.impl.sizes, outputSize, 2, "max_unpool2d")
	if err != nil {
		return nil, err
	}
	ix := indexInts(indices)
	var arg []int
	out, err := record("MaxUnpool2d", []*Tensor[T]{input},
		func() (*Tensor[T], error) {
			o, a, ferr := unpoolForward(input, ix, sizes, planeLen)
			arg = a
			return o, ferr
		},
		func(g, _ *Tensor[T]) ([]*Tensor[T], error) {
			return []*Tensor[T]{unpoolBackward(g, arg, input.impl.sizes)}, nil
		})
	return out, err
}

// MaxUnpool2d is the method form of MaxUnpool2d.
func (input *Tensor[T]) MaxUnpool2d(indices *Tensor[int64], outputSize []int) (*Tensor[T], error) {
	return MaxUnpool2d(input, indices, outputSize)
}

// unpoolPlan validates input/indices/outputSize for an unpool call and
// returns the output sizes and the spatial length (L or H*W) of the planes.
func unpoolPlan(inSizes, idxSizes, outputSize []int, spatial int, name string) ([]int, int, error) {
	if !slices.Equal(inSizes, idxSizes) {
		return nil, 0, fmt.Errorf("%w: %s indices %v vs input %v", ErrShapeMismatch, name, idxSizes, inSizes)
	}
	if len(outputSize) != spatial {
		return nil, 0, fmt.Errorf("%w: %s outputSize %v", ErrShapeMismatch, name, outputSize)
	}
	sizes := append([]int(nil), inSizes[:2]...)
	planeLen := 1
	for i := range spatial {
		if outputSize[i] < 1 {
			return nil, 0, fmt.Errorf("%w: %s output size %d <1", ErrShapeMismatch, name, outputSize[i])
		}
		sizes = append(sizes, outputSize[i])
		planeLen *= outputSize[i]
	}
	return sizes, planeLen, nil
}

// unpoolForward scatters input values at the recorded flat indices of each
// [n,c] plane and returns the gather map (out flat → input flat) reused by
// the backward.
func unpoolForward[T DType](input *Tensor[T], ix []int64, sizes []int, planeLen int) (*Tensor[T], []int, error) {
	data := make([]T, product(sizes))
	arg := make([]int, len(ix))
	perPlane := product(input.impl.sizes[2:])
	for p := range len(ix) {
		if ix[p] < 0 || int(ix[p]) >= planeLen {
			return nil, nil, fmt.Errorf("%w: max_unpool index %d out of plane volume %d", ErrShapeMismatch, ix[p], planeLen)
		}
		outFlat := (p/perPlane)*planeLen + int(ix[p])
		data[outFlat] = flatValue(input, p)
		arg[p] = outFlat
	}
	out, err := tensorFrom(data, sizes)
	return out, arg, err
}

// unpoolBackward gathers grad at the scattered output positions.
func unpoolBackward[T DType](g *Tensor[T], arg []int, inSizes []int) *Tensor[T] {
	out := &Tensor[T]{impl: &tensorImpl[T]{data: make([]T, product(inSizes))}}
	_ = out.impl.setSizesAndStrides(inSizes, nil)
	for flat, o := range arg {
		out.impl.data[flat] = flatValue(g, o)
	}
	return out
}
