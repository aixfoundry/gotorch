package gotorch

import (
	"fmt"
	"math"
)

// Batch-11 activations plus the spatial rearrange ops, transcribed from
// torch/nn/functional.py: glu:1737, celu:1868, softshrink:2273,
// hardshrink:2025, threshold:1660, prelu:1935, pixel_shuffle:4313,
// pixel_unshuffle:4336, channel_shuffle:4360. Go has no default arguments, so
// torch's defaults (lambd=0.5, alpha=1, threshold/value, dim=-1) are explicit.

// GLU splits t in half along dim and returns a·σ(b) (functional.py:1737).
// Backward: a-half grad·σ(b), b-half grad·a·σ(b)·(1−σ(b)).
func (t *Tensor[T]) GLU(dim int) (*Tensor[T], error) {
	n := len(t.impl.sizes)
	d := normDim(dim, n)
	if d < 0 {
		return nil, fmt.Errorf("%w: glu dim %d of rank %d", ErrDimInvalid, dim, n)
	}
	size := t.impl.sizes[d]
	if size%2 != 0 {
		return nil, fmt.Errorf("%w: glu dim %d has odd size %d (halving needs even)", ErrShapeMismatch, dim, size)
	}
	half := size / 2
	outSizes := append([]int(nil), t.impl.sizes...)
	outSizes[d] = half
	strides := t.impl.strides
	off := t.impl.offset
	return record("GLU", []*Tensor[T]{t},
		func() (*Tensor[T], error) {
			out := &Tensor[T]{impl: &tensorImpl[T]{data: make([]T, product(outSizes))}}
			if err := out.impl.setSizesAndStrides(outSizes, nil); err != nil {
				return nil, err
			}
			idx := make([]int, n)
			for p := range out.impl.numel {
				base := off
				for i := range n {
					base += idx[i] * strides[i]
				}
				af := asFloat64(t.impl.data[base])
				bf := asFloat64(t.impl.data[base+half*strides[d]])
				out.impl.data[p] = fromFloat64[T](af * sigmoidStable(bf))
				increment(idx, outSizes)
			}
			return out, nil
		},
		func(g, _ *Tensor[T]) ([]*Tensor[T], error) {
			ga, err := Zeros[T](t.impl.sizes...)
			if err != nil {
				return nil, err
			}
			idx := make([]int, n)
			for p := range g.impl.numel {
				base := off
				for i := range n {
					base += idx[i] * strides[i]
				}
				bOff := base + half*strides[d]
				gf := asFloat64(g.impl.data[g.impl.offset+p])
				af := asFloat64(t.impl.data[base])
				s := sigmoidStable(asFloat64(t.impl.data[bOff]))
				ga.impl.data[base] = fromFloat64[T](gf * s)
				ga.impl.data[bOff] = fromFloat64[T](gf * af * s * (1 - s))
				increment(idx, outSizes)
			}
			return []*Tensor[T]{ga}, nil
		})
}

// CELU returns max(0,x) + min(0, α(e^(x/α)−1)) elementwise
// (functional.py:1868, formula line 1876). The branch derivative is
// continuous at 0 (1 = e^0), so backward is g for x ≥ 0 and g·e^(x/α) below.
func (t *Tensor[T]) CELU(alpha T) (*Tensor[T], error) {
	a := asFloat64(alpha)
	if a == 0 {
		return nil, fmt.Errorf("%w: celu alpha must be non-zero", ErrDimInvalid)
	}
	return record("CELU", []*Tensor[T]{t},
		func() (*Tensor[T], error) {
			return unary(t, floatFn1[T](func(x float64) float64 {
				if x > 0 {
					return x
				}
				return a * math.Expm1(x/a)
			}))
		},
		func(g, _ *Tensor[T]) ([]*Tensor[T], error) {
			ga, err := binaryOp(nil, g, t, func(gv, x T) T {
				return floatKernel2(gv, x, func(gf, xf float64) float64 {
					if xf > 0 {
						return gf
					}
					return gf * math.Exp(xf/a)
				})
			})
			return []*Tensor[T]{ga}, err
		})
}

// Softshrink is x−lambd for x > lambd, x+lambd for x < −lambd, 0 otherwise
// (functional.py:2273; the |x| == lambd boundary maps to 0). Backward keeps
// grad only where |x| > lambd.
func (t *Tensor[T]) Softshrink(lambd T) (*Tensor[T], error) {
	l := asFloat64(lambd)
	if l < 0 {
		return nil, fmt.Errorf("%w: softshrink lambd %v must be >= 0", ErrDimInvalid, l)
	}
	return record("Softshrink", []*Tensor[T]{t},
		func() (*Tensor[T], error) {
			return unary(t, floatFn1[T](func(x float64) float64 {
				switch {
				case x > l:
					return x - l
				case x < -l:
					return x + l
				default:
					return 0
				}
			}))
		},
		func(g, _ *Tensor[T]) ([]*Tensor[T], error) {
			ga, err := binaryOp(nil, g, t, func(gv, x T) T {
				return floatKernel2(gv, x, func(gf, xf float64) float64 {
					if math.Abs(xf) > l {
						return gf
					}
					return 0
				})
			})
			return []*Tensor[T]{ga}, err
		})
}

// Hardshrink is x where |x| > lambd, 0 otherwise (functional.py:2025; the
// |x| == lambd boundary maps to 0). Backward keeps grad on the same mask.
func (t *Tensor[T]) Hardshrink(lambd T) (*Tensor[T], error) {
	l := asFloat64(lambd)
	if l < 0 {
		return nil, fmt.Errorf("%w: hardshrink lambd %v must be >= 0", ErrDimInvalid, l)
	}
	return record("Hardshrink", []*Tensor[T]{t},
		func() (*Tensor[T], error) {
			return unary(t, floatFn1[T](func(x float64) float64 {
				if math.Abs(x) > l {
					return x
				}
				return 0
			}))
		},
		func(g, _ *Tensor[T]) ([]*Tensor[T], error) {
			ga, err := binaryOp(nil, g, t, func(gv, x T) T {
				return floatKernel2(gv, x, func(gf, xf float64) float64 {
					if math.Abs(xf) > l {
						return gf
					}
					return 0
				})
			})
			return []*Tensor[T]{ga}, err
		})
}

// Threshold is x for x > threshold, value otherwise (functional.py:1660
// _threshold). Backward is piecewise: grad passes only above the threshold
// (strict, matching ClampMin/Relu conventions).
func (t *Tensor[T]) Threshold(threshold, value T) (*Tensor[T], error) {
	thf := asFloat64(threshold)
	return record("Threshold", []*Tensor[T]{t},
		func() (*Tensor[T], error) {
			return unary(t, func(v T) T {
				if asFloat64(v) > thf {
					return v
				}
				return value
			})
		},
		func(g, _ *Tensor[T]) ([]*Tensor[T], error) {
			ga, err := binaryOp(nil, g, t, func(gv, x T) T {
				if asFloat64(x) > thf {
					return gv
				}
				return zeroTyped[T]()
			})
			return []*Tensor[T]{ga}, err
		})
}

// PReLU is max(0,x) + weight·min(0,x) (functional.py:1935) in the single
// shared form: weight holds exactly one value (torch weight [1]) and is
// differentiable. Backward: x > 0 → grad, x < 0 → grad·weight, x == 0 → grad
// (torch gives 1 at the kink); weight grad = Σ grad·x over x < 0.
func (t *Tensor[T]) PReLU(weight *Tensor[T]) (*Tensor[T], error) {
	if weight == nil || weight.impl.numel != 1 {
		return nil, fmt.Errorf("%w: prelu weight must hold exactly one value (single shared form)", ErrShapeMismatch)
	}
	xs, ws := t.impl.sizes, weight.impl.sizes
	return record("PReLU", []*Tensor[T]{t, weight},
		func() (*Tensor[T], error) {
			return binaryOp(nil, t, weight, func(x, w T) T {
				if gtAny(any(zeroTyped[T]()), any(x)) {
					return scaleFloat(x, asFloat64(w))
				}
				return x
			})
		},
		func(g, _ *Tensor[T]) ([]*Tensor[T], error) {
			wf := asFloat64(weight.impl.data[weight.impl.offset])
			gx, err := binaryOp(nil, g, t, func(gv, x T) T {
				return floatKernel2(gv, x, func(gf, xf float64) float64 {
					if xf < 0 {
						return gf * wf
					}
					return gf
				})
			})
			if err != nil {
				return nil, err
			}
			gx, err = sumToShape(gx, xs)
			if err != nil {
				return nil, err
			}
			gw, err := binaryOp(nil, g, t, func(gv, x T) T {
				return floatKernel2(gv, x, func(gf, xf float64) float64 {
					if xf < 0 {
						return gf * xf
					}
					return 0
				})
			})
			if err != nil {
				return nil, err
			}
			gw, err = sumToShape(gw, ws)
			return []*Tensor[T]{gx, gw}, err
		})
}

// PixelShuffle rearranges (…, C·r², H, W) to (…, C, rH, rW)
// (functional.py:4313). Pure view algebra — Reshape → Permute → Reshape — so
// the gradient comes free from the view backwards:
// out[n,c0,h·r+r1,w·r+r2] = in[n,c0·r²+r1·r+r2,h,w].
func (t *Tensor[T]) PixelShuffle(upscaleFactor int) (*Tensor[T], error) {
	if upscaleFactor <= 0 {
		return nil, fmt.Errorf("%w: pixel_shuffle factor %d must be > 0", ErrDimInvalid, upscaleFactor)
	}
	n := len(t.impl.sizes)
	if n < 3 {
		return nil, fmt.Errorf("%w: pixel_shuffle expects rank >= 3, got %d", ErrDimInvalid, n)
	}
	c := t.impl.sizes[n-3]
	h, w := t.impl.sizes[n-2], t.impl.sizes[n-1]
	r := upscaleFactor
	if c%(r*r) != 0 {
		return nil, fmt.Errorf("%w: pixel_shuffle channel %d not divisible by r²=%d", ErrShapeMismatch, c, r*r)
	}
	lead := t.impl.sizes[:n-3]
	v, err := t.Reshape(append(append([]int(nil), lead...), c/(r*r), r, r, h, w)...)
	if err != nil {
		return nil, err
	}
	// viewed dims: …, C(n-3), r1(n-2), r2(n-1), H(n), W(n+1) → C, H, r1, W, r2
	perm := make([]int, 0, n+2)
	for i := range n - 3 {
		perm = append(perm, i)
	}
	perm = append(perm, n-3, n, n-2, n+1, n-1)
	p, err := v.Permute(perm...)
	if err != nil {
		return nil, err
	}
	return p.Reshape(append(append([]int(nil), lead...), c/(r*r), h*r, w*r)...)
}

// PixelUnshuffle reverses PixelShuffle: (…, C, rH, rW) → (…, C·r², H, W)
// (functional.py:4336). Same view algebra, the inverse permutation:
// out[n,c0·r²+r1·r+r2,h,w] = in[n,c0,h·r+r1,w·r+r2].
func (t *Tensor[T]) PixelUnshuffle(downscaleFactor int) (*Tensor[T], error) {
	if downscaleFactor <= 0 {
		return nil, fmt.Errorf("%w: pixel_unshuffle factor %d must be > 0", ErrDimInvalid, downscaleFactor)
	}
	n := len(t.impl.sizes)
	if n < 3 {
		return nil, fmt.Errorf("%w: pixel_unshuffle expects rank >= 3, got %d", ErrDimInvalid, n)
	}
	c, h, w := t.impl.sizes[n-3], t.impl.sizes[n-2], t.impl.sizes[n-1]
	r := downscaleFactor
	if h%r != 0 || w%r != 0 {
		return nil, fmt.Errorf("%w: pixel_unshuffle spatial %dx%d not divisible by r=%d", ErrShapeMismatch, h, w, r)
	}
	lead := t.impl.sizes[:n-3]
	v, err := t.Reshape(append(append([]int(nil), lead...), c, r, h/r, r, w/r)...)
	if err != nil {
		return nil, err
	}
	// viewed dims: …, C(n-3), hs(n-2), r1(n-1), ws(n), r2(n+1) → C, r1, r2, hs, ws
	perm := make([]int, 0, n+2)
	for i := range n - 3 {
		perm = append(perm, i)
	}
	perm = append(perm, n-3, n-1, n+1, n-2, n)
	p, err := v.Permute(perm...)
	if err != nil {
		return nil, err
	}
	return p.Reshape(append(append([]int(nil), lead...), c*r*r, h/r, w/r)...)
}

// ChannelShuffle splits the channel dim (dim 1, fixed per ATen) into groups
// and interleaves them (functional.py:4360): view (N, g, C/g, rest) →
// transpose(1,2) → flatten. Reshape → Permute → Reshape view algebra,
// gradient free.
func (t *Tensor[T]) ChannelShuffle(groups int) (*Tensor[T], error) {
	if groups <= 0 {
		return nil, fmt.Errorf("%w: channel_shuffle groups %d must be > 0", ErrDimInvalid, groups)
	}
	n := len(t.impl.sizes)
	if n < 3 {
		return nil, fmt.Errorf("%w: channel_shuffle expects rank >= 3, got %d", ErrDimInvalid, n)
	}
	c := t.impl.sizes[1]
	if c%groups != 0 {
		return nil, fmt.Errorf("%w: channel_shuffle channel %d not divisible by groups %d", ErrShapeMismatch, c, groups)
	}
	// view (…, g, C/g, rest…) over the flat tail; torch flattens the
	// non-channel dims into one.
	rest := product(t.impl.sizes[2:])
	v, err := t.Reshape(append([]int(nil), t.impl.sizes[0], groups, c/groups, rest)...)
	if err != nil {
		return nil, err
	}
	// viewed dims: N(0), g(1), C/g(2), rest(3) → swap 1,2; final keeps the
	// original tail dims [N, C, sizes[2]...].
	p, err := v.Permute(0, 2, 1, 3)
	if err != nil {
		return nil, err
	}
	out := append([]int(nil), t.impl.sizes[0], c)
	return p.Reshape(append(out, t.impl.sizes[2:]...)...)
}
