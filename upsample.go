package gotorch

import "fmt"

// UpsampleNearest2d resizes the last two dims of [N,C,H,W] to (oH,oW) by
// nearest-neighbor replication (aten::upsample_nearest2d). The source index
// is floor(dst·in/out); backward scatter-adds each output gradient onto its
// source position.
func UpsampleNearest2d[T DType](x *Tensor[T], oH, oW int) (*Tensor[T], error) {
	if err := checkUpsampleShape(x, oH, oW); err != nil {
		return nil, err
	}
	n, c, h, w := x.Impl.Sizes[0], x.Impl.Sizes[1], x.Impl.Sizes[2], x.Impl.Sizes[3]
	src := append([]int(nil), x.Impl.Sizes...)
	yMap, xMap := nearestMaps(h, oH), nearestMaps(w, oW)
	return record("UpsampleNearest2d", []*Tensor[T]{x},
		func() (*Tensor[T], error) {
			data := make([]T, n*c*oH*oW)
			sh, sw := x.Impl.Strides[2], x.Impl.Strides[3]
			on := 0
			for ni := range n {
				for ci := range c {
					base := x.Impl.Offset + ni*x.Impl.Strides[0] + ci*x.Impl.Strides[1]
					for oh := range oH {
						for ow := range oW {
							data[on] = x.Impl.Data[base+yMap[oh]*sh+xMap[ow]*sw]
							on++
						}
					}
				}
			}
			return tensorFrom(data, []int{n, c, oH, oW})
		},
		func(g, _ *Tensor[T]) ([]*Tensor[T], error) {
			gg := g.ContiguousInto().Impl.Data
			add := arith[T]().add
			data := make([]T, product(src))
			sN, sC, sH, sW := src[0], src[1], src[2], src[3]
			for ni := range sN {
				for ci := range sC {
					for oh := range oH {
						for ow := range oW {
							flat := ((ni*sC+ci)*oH+oh)*oW + ow
							dst := ((ni*sC+ci)*sH+yMap[oh])*sW + xMap[ow]
							data[dst] = add(data[dst], gg[flat])
						}
					}
				}
			}
			out := &Tensor[T]{Impl: &TensorImpl[T]{Data: data}}
			_ = out.Impl.SetSizesAndStrides(src, nil)
			return []*Tensor[T]{out}, nil
		})
}

// UpsampleNearest2d is the method form of UpsampleNearest2d.
func (x *Tensor[T]) UpsampleNearest2d(oH, oW int) (*Tensor[T], error) {
	return UpsampleNearest2d(x, oH, oW)
}

// nearestMaps returns src = floor(dst·in/out) for each output position.
func nearestMaps(in, out int) []int {
	m := make([]int, out)
	for d := range out {
		m[d] = d * in / out
	}
	return m
}

// checkUpsampleShape validates [N,C,H,W] and positive output sizes.
func checkUpsampleShape[T DType](x *Tensor[T], oH, oW int) error {
	if len(x.Impl.Sizes) != 4 {
		return fmt.Errorf("%w: upsample expects [N,C,H,W], got %v", ErrShapeMismatch, x.Impl.Sizes)
	}
	if oH <= 0 || oW <= 0 {
		return fmt.Errorf("%w: upsample output %dx%d", ErrShapeMismatch, oH, oW)
	}
	return nil
}

// bilinearTable precomputes the upsampling weight tables for one dim with
// alignCorners=false: src=(dst+0.5)·in/out−0.5 clamped to [0, in−1], weights
// on floor(src) and floor(src)+1. Backward reuses the same tables (scaled by
// 1/scale since the forward weights don't sum exactly to 1 under clamping —
// the weights themselves sum to 1, so the adjoint scatter is identical).
func bilinearTable(in, out int) (i0, i1 []int, w0, w1 []float64) {
	scale := float64(in) / float64(out)
	i0 = make([]int, out)
	i1 = make([]int, out)
	w0 = make([]float64, out)
	w1 = make([]float64, out)
	for d := range out {
		s := (float64(d)+0.5)*scale - 0.5
		s = min(max(s, 0), float64(in-1))
		f := int(s)
		i0[d] = f
		i1[d] = min(f+1, in-1)
		w0[d] = 1 - (s - float64(f))
		w1[d] = s - float64(f)
	}
	return i0, i1, w0, w1
}

// cornerTable precomputes the upsampling weight tables for one dim with
// alignCorners=true: src = dst·(in−1)/(out−1) (exact corner identity: the
// first and last output positions read the first and last input positions;
// out=1 maps to src 0). Weights on floor(src) and floor(src)+1.
func cornerTable(in, out int) (i0, i1 []int, w0, w1 []float64) {
	scale := 0.0
	if out > 1 {
		scale = float64(in-1) / float64(out-1)
	}
	i0 = make([]int, out)
	i1 = make([]int, out)
	w0 = make([]float64, out)
	w1 = make([]float64, out)
	for d := range out {
		s := float64(d) * scale
		f := int(s)
		i0[d] = f
		i1[d] = min(f+1, in-1)
		w0[d] = 1 - (s - float64(f))
		w1[d] = s - float64(f)
	}
	return i0, i1, w0, w1
}

// UpsampleBilinear2d resizes the last two dims of [N,C,H,W] to (oH,oW) by
// bilinear interpolation (aten::upsample_bilinear2d). alignCorners=false
// uses the half-pixel mapping src=(dst+0.5)·in/out−0.5 clamped to [0,in−1];
// alignCorners=true uses src=dst·(in−1)/(out−1) so the input corners appear
// exactly at the output corners. The per-dim weight tables are computed once
// and shared by forward and backward; backward scatter-adds with the same
// four-point weights.
func UpsampleBilinear2d[T DType](x *Tensor[T], oH, oW int, alignCorners bool) (*Tensor[T], error) {
	if err := checkUpsampleShape(x, oH, oW); err != nil {
		return nil, err
	}
	table := bilinearTable
	if alignCorners {
		table = cornerTable
	}
	n, c, h, w := x.Impl.Sizes[0], x.Impl.Sizes[1], x.Impl.Sizes[2], x.Impl.Sizes[3]
	src := append([]int(nil), x.Impl.Sizes...)
	h0, h1, hw0, hw1 := table(h, oH)
	w0, w1, ww0, ww1 := table(w, oW)
	return record("UpsampleBilinear2d", []*Tensor[T]{x},
		func() (*Tensor[T], error) {
			data := make([]T, n*c*oH*oW)
			sh, sw := x.Impl.Strides[2], x.Impl.Strides[3]
			on := 0
			for ni := range n {
				for ci := range c {
					base := x.Impl.Offset + ni*x.Impl.Strides[0] + ci*x.Impl.Strides[1]
					for oh := range oH {
						for ow := range oW {
							v := asFloat64(x.Impl.Data[base+h0[oh]*sh+w0[ow]*sw])*hw0[oh]*ww0[ow] +
								asFloat64(x.Impl.Data[base+h0[oh]*sh+w1[ow]*sw])*hw0[oh]*ww1[ow] +
								asFloat64(x.Impl.Data[base+h1[oh]*sh+w0[ow]*sw])*hw1[oh]*ww0[ow] +
								asFloat64(x.Impl.Data[base+h1[oh]*sh+w1[ow]*sw])*hw1[oh]*ww1[ow]
							data[on] = fromFloat64[T](v)
							on++
						}
					}
				}
			}
			return tensorFrom(data, []int{n, c, oH, oW})
		},
		func(g, _ *Tensor[T]) ([]*Tensor[T], error) {
			gg := g.ContiguousInto().Impl.Data
			add := arith[T]().add
			data := make([]T, product(src))
			sN, sC, sH, sW := src[0], src[1], src[2], src[3]
			for ni := range sN {
				for ci := range sC {
					for oh := range oH {
						for ow := range oW {
							// four taps with the forward weights (the transpose
							// of a weighted sum reuses the same weight table)
							r0 := gg[((ni*sC+ci)*oH+oh)*oW+ow]
							addTap(data, (ni*sC+ci)*sH*sW+h0[oh]*sW+w0[ow], scaleFloat(r0, hw0[oh]*ww0[ow]), add)
							addTap(data, (ni*sC+ci)*sH*sW+h0[oh]*sW+w1[ow], scaleFloat(r0, hw0[oh]*ww1[ow]), add)
							addTap(data, (ni*sC+ci)*sH*sW+h1[oh]*sW+w0[ow], scaleFloat(r0, hw1[oh]*ww0[ow]), add)
							addTap(data, (ni*sC+ci)*sH*sW+h1[oh]*sW+w1[ow], scaleFloat(r0, hw1[oh]*ww1[ow]), add)
						}
					}
				}
			}
			out := &Tensor[T]{Impl: &TensorImpl[T]{Data: data}}
			_ = out.Impl.SetSizesAndStrides(src, nil)
			return []*Tensor[T]{out}, nil
		})
}

// UpsampleBilinear2d is the method form of UpsampleBilinear2d.
func (x *Tensor[T]) UpsampleBilinear2d(oH, oW int, alignCorners bool) (*Tensor[T], error) {
	return UpsampleBilinear2d(x, oH, oW, alignCorners)
}

// addTap accumulates v at one flat position.
func addTap[T DType](data []T, i int, v T, add func(T, T) T) {
	data[i] = add(data[i], v)
}

// RepeatInterleave repeats each element of dim repeats times in order
// (aten::repeat_interleave.self_int). Backward scatter-adds the segments back
// onto the source positions.
func RepeatInterleave[T DType](x *Tensor[T], repeats, dim int) (*Tensor[T], error) {
	rank := len(x.Impl.Sizes)
	d := normDim(dim, rank)
	if d < 0 {
		return nil, fmt.Errorf("%w: repeat_interleave dim %d of rank %d", ErrDimInvalid, dim, rank)
	}
	if repeats <= 0 {
		return nil, fmt.Errorf("%w: repeat_interleave repeats %d", ErrShapeMismatch, repeats)
	}
	src := append([]int(nil), x.Impl.Sizes...)
	outSizes := append([]int(nil), x.Impl.Sizes...)
	outSizes[d] = src[d] * repeats
	return record("RepeatInterleave", []*Tensor[T]{x},
		func() (*Tensor[T], error) {
			// walk every source position in row-major order and copy its
			// value repeats times consecutively along dim d
			data := make([]T, product(outSizes))
			seg := product(src[d+1:]) // elements after dim d
			inOuter := product(src[:d])
			for o := range inOuter {
				inBase := o * src[d] * seg
				outBase := o * outSizes[d] * seg
				for i := range src[d] {
					v := flatValue(x, inBase+i*seg)
					for r := range repeats {
						for j := range seg {
							data[outBase+(i*repeats+r)*seg+j] = v
						}
					}
				}
			}
			return tensorFrom(data, outSizes)
		},
		func(g, _ *Tensor[T]) ([]*Tensor[T], error) {
			gg := g.ContiguousInto().Impl.Data
			add := arith[T]().add
			data := make([]T, product(src))
			seg := product(src[d+1:])
			inOuter := product(src[:d])
			for o := range inOuter {
				outBase := o * outSizes[d] * seg
				for i := range src[d] {
					acc := gg[outBase+i*repeats*seg]
					for r := 1; r < repeats; r++ {
						acc = add(acc, gg[outBase+(i*repeats+r)*seg])
					}
					for j := range seg {
						data[(o*src[d]+i)*seg+j] = acc
					}
				}
			}
			out := &Tensor[T]{Impl: &TensorImpl[T]{Data: data}}
			_ = out.Impl.SetSizesAndStrides(src, nil)
			return []*Tensor[T]{out}, nil
		})
}

// RepeatInterleave is the method form of RepeatInterleave.
func (x *Tensor[T]) RepeatInterleave(repeats, dim int) (*Tensor[T], error) {
	return RepeatInterleave(x, repeats, dim)
}
