package gotorch

import (
	"fmt"
	"math"
)

// Interpolate resizes the trailing spatial dims of x to size (or by
// scaleFactor, torch.nn.functional.interpolate). Dispatch by input rank:
//   - rank 3 [N,C,L]: nearest, nearest-exact, linear (alignCorners)
//   - rank 4 [N,C,H,W]: nearest, nearest-exact, bilinear (alignCorners)
//   - rank 5 [N,C,D,H,W]: nearest, nearest-exact, trilinear (alignCorners)
//
// Exactly one of size (len == spatial dims) / scaleFactor (one scale per
// spatial dim or a single value applied to all) must be set. alignCorners is
// only legal with linear/bilinear/trilinear, as in torch. recomputeScaleFactor
// is not implemented (torch deprecated it; passing true errors out).
func Interpolate[T DType](x *Tensor[T], mode string, size []int, scaleFactor []float64, alignCorners bool, recomputeScaleFactor bool) (*Tensor[T], error) {
	rank := len(x.Impl.Sizes)
	if rank < 3 || rank > 5 {
		return nil, fmt.Errorf("%w: interpolate expects rank 3..5, got %v", ErrShapeMismatch, x.Impl.Sizes)
	}
	spatial := rank - 2
	switch mode {
	case "nearest", "nearest-exact", "linear", "bilinear", "trilinear", "bicubic":
	default:
		return nil, fmt.Errorf("gotorch: interpolate mode %q not supported (want nearest|nearest-exact|linear|bilinear|trilinear|bicubic)", mode)
	}
	if recomputeScaleFactor {
		return nil, fmt.Errorf("gotorch: interpolate recomputeScaleFactor not supported")
	}
	if alignCorners && (mode == "nearest" || mode == "nearest-exact") {
		return nil, fmt.Errorf("gotorch: interpolate align_corners only valid with linear|bilinear|trilinear")
	}
	wantRank := 0
	switch mode {
	case "nearest", "nearest-exact":
		wantRank = 0 // any rank 3..5
	case "linear":
		wantRank = 3
	case "bilinear", "bicubic":
		wantRank = 4
	case "trilinear":
		wantRank = 5
	}
	if wantRank != 0 && rank != wantRank {
		return nil, fmt.Errorf("%w: interpolate got rank %d, but %s mode needs rank %d", ErrShapeMismatch, rank, mode, wantRank)
	}
	// resolve target size
	out := append([]int(nil), size...)
	switch {
	case len(out) == spatial && allPositiveInt(out):
	case len(size) == 0 && len(scaleFactor) > 0:
		scales := scaleFactor
		if len(scales) == 1 {
			scales = make([]float64, spatial)
			for i := range scales {
				scales[i] = scaleFactor[0]
			}
		}
		if len(scales) != spatial {
			return nil, fmt.Errorf("%w: interpolate scale %v for %d spatial dims", ErrShapeMismatch, scaleFactor, spatial)
		}
		out = make([]int, spatial)
		for i := range out {
			s := float64(x.Impl.Sizes[2+i]) * scales[i]
			if s <= 0 || s != math.Trunc(s) {
				return nil, fmt.Errorf("%w: interpolate scale %v gives non-integer output for dim %d", ErrShapeMismatch, scales[i], i)
			}
			out[i] = int(s)
		}
	default:
		return nil, fmt.Errorf("%w: interpolate size %v for rank %d input", ErrShapeMismatch, size, rank)
	}
	// dispatch to the typed kernel by rank
	switch spatial {
	case 1:
		switch mode {
		case "nearest":
			return UpsampleNearest1d(x, out[0])
		case "nearest-exact":
			return UpsampleNearestExact1d(x, out[0])
		default:
			return UpsampleLinear1d(x, out[0], alignCorners)
		}
	case 2:
		switch mode {
		case "nearest":
			return UpsampleNearest2d(x, out[0], out[1])
		case "nearest-exact":
			return UpsampleNearestExact2d(x, out[0], out[1])
		case "bicubic":
			return UpsampleBicubic2d(x, out[0], out[1], alignCorners)
		default:
			return UpsampleBilinear2d(x, out[0], out[1], alignCorners)
		}
	default:
		switch mode {
		case "nearest":
			return UpsampleNearest3d(x, out[0], out[1], out[2])
		case "nearest-exact":
			return UpsampleNearestExact3d(x, out[0], out[1], out[2])
		default:
			return UpsampleTrilinear(x, out[0], out[1], out[2], alignCorners)
		}
	}
}

// Interpolate is the method form of Interpolate.
func (x *Tensor[T]) Interpolate(mode string, size []int, scaleFactor []float64, alignCorners bool, recomputeScaleFactor bool) (*Tensor[T], error) {
	return Interpolate(x, mode, size, scaleFactor, alignCorners, recomputeScaleFactor)
}

// allPositiveInt reports whether every entry is > 0.
func allPositiveInt(s []int) bool {
	for _, v := range s {
		if v <= 0 {
			return false
		}
	}
	return len(s) > 0
}

// aaTable precomputes the antialiased interpolation table for one dim.
// Both mappings use the half-pixel form c=(d+0.5)·scale−0.5 where scale is
// in/out (alignCorners=false) or (in−1)/(out−1) (true), support =
// radius·max(scale, 1), taps clipped to [0, in−1] on
// [⌈c−sup⌉, ⌊c+sup⌋] with kernel((j−c)/sup) renormalized to sum 1. This
// matches ATen's antialias resize kernel (UpSampleMoreKernel) for
// bilinear/triangle, verified against torch 2.12.1 on up- and down-sampling.
func aaTable(in, out int, alignCorners bool, radius float64, kernel func(float64) float64) (idx [][]int, w [][]float64) {
	scale := float64(in) / float64(out)
	if alignCorners && out > 1 {
		scale = float64(in-1) / float64(out-1)
	}
	idx = make([][]int, out)
	w = make([][]float64, out)
	for d := range out {
		c := (float64(d)+0.5)*scale - 0.5
		sup := radius * max(scale, 1.0)
		lo := max(0, int(math.Ceil(c-sup)))
		hi := min(in-1, int(math.Floor(c+sup)))
		js := make([]int, 0, hi-lo+1)
		ws := make([]float64, 0, hi-lo+1)
		sum := 0.0
		for j := lo; j <= hi; j++ {
			v := kernel((float64(j) - c) / sup)
			js = append(js, j)
			ws = append(ws, v)
			sum += v
		}
		if sum <= 0 {
			j := min(max(0, int(math.Round(c))), in-1)
			idx[d] = []int{j}
			w[d] = []float64{1}
			continue
		}
		idx[d] = js
		w[d] = ws
		for k := range ws {
			w[d][k] /= sum
		}
	}
	return idx, w
}

// triKernel is the triangle (linear) filter of radius 1.
func triKernel(t float64) float64 {
	t = math.Abs(t)
	if t >= 1 {
		return 0
	}
	return 1 - t
}

// UpsampleBilinear2dAA resizes the last two dims of [N,C,H,W] to (oH,oW) by
// bilinear interpolation with antialiasing (aten::_upsample_bilinear2d_aa,
// F.interpolate(mode="bilinear", antialias=True)): the triangle kernel
// support widens by the scale factor when downsampling, so each output is a
// normalized weighted average over its support window. Backward scatter-adds
// with the same normalized weights.
func UpsampleBilinear2dAA[T DType](x *Tensor[T], oH, oW int, alignCorners bool) (*Tensor[T], error) {
	return aaUpsample2d(x, oH, oW, alignCorners, 1, triKernel, "UpsampleBilinear2dAA")
}

// UpsampleBilinear2dAA is the method form of UpsampleBilinear2dAA.
func (x *Tensor[T]) UpsampleBilinear2dAA(oH, oW int, alignCorners bool) (*Tensor[T], error) {
	return UpsampleBilinear2dAA(x, oH, oW, alignCorners)
}

// aaUpsample2d is the shared antialiased 2D resize: per-dim tables from
// aaTable, separable weighted sum forward, scatter-add backward.
func aaUpsample2d[T DType](x *Tensor[T], oH, oW int, alignCorners bool, radius float64, kernel func(float64) float64, opName string) (*Tensor[T], error) {
	if err := checkUpsampleShape(x, oH, oW); err != nil {
		return nil, err
	}
	if isHalfT[T]() {
		// torch CPU antialias 上采样未实现 half/bf16（2.4.0 探针：
		// "compute_index_ranges_weights not implemented for 'Half'/'BFloat16'"）
		// —— parity 回绝；f32/f64 零变化。
		return nil, fmt.Errorf("gotorch: compute_index_ranges_weights not implemented for %s (torch CPU parity)", halfName[T]())
	}
	src := append([]int(nil), x.Impl.Sizes...)
	hIdx, hW := aaTable(src[2], oH, alignCorners, radius, kernel)
	wIdx, wW := aaTable(src[3], oW, alignCorners, radius, kernel)
	return record(opName, []*Tensor[T]{x},
		func() (*Tensor[T], error) {
			n, c := src[0], src[1]
			sh, sw := x.Impl.Strides[2], x.Impl.Strides[3]
			data := make([]T, n*c*oH*oW)
			on := 0
			for ni := range n {
				for ci := range c {
					base := x.Impl.Offset + ni*x.Impl.Strides[0] + ci*x.Impl.Strides[1]
					for oh := range oH {
						for ow := range oW {
							v := 0.0
							for k, ih := range hIdx[oh] {
								row := base + ih*sh
								wv := hW[oh][k]
								for m, iw := range wIdx[ow] {
									v += wv * wW[ow][m] * asFloat64(x.Impl.Data[row+iw*sw])
								}
							}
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
			n, c := src[0], src[1]
			on := 0
			for ni := range n {
				for ci := range c {
					dstBase := (ni*c + ci) * src[2] * src[3]
					for oh := range oH {
						for ow := range oW {
							r := gg[on]
							for k, ih := range hIdx[oh] {
								for m, iw := range wIdx[ow] {
									addTap(data, dstBase+ih*src[3]+iw, scaleFloat(r, hW[oh][k]*wW[ow][m]), add)
								}
							}
							on++
						}
					}
				}
			}
			out := &Tensor[T]{Impl: &TensorImpl[T]{Data: data}}
			_ = out.Impl.SetSizesAndStrides(src, nil)
			return []*Tensor[T]{out}, nil
		})
}

// UpsampleInterArea2d resizes the last two dims of [N,C,H,W] to (oH,oW) by
// area interpolation (F.interpolate mode="area"), i.e. adaptive average
// pooling over the source region of each output cell. Forward and backward
// reuse the AdaptiveAvgPool2d kernels.
func UpsampleInterArea2d[T DType](x *Tensor[T], oH, oW int) (*Tensor[T], error) {
	return AdaptiveAvgPool2d(x, oH, oW)
}

// UpsampleInterArea2d is the method form of UpsampleInterArea2d.
func (x *Tensor[T]) UpsampleInterArea2d(oH, oW int) (*Tensor[T], error) {
	return UpsampleInterArea2d(x, oH, oW)
}

// resolveVecSizes maps per-dim scale factors to output sizes the way the
// aten .vec overloads do: size = floor(in·scale) per dim.
func resolveVecSizes(ins []int, scales []float64) ([]int, error) {
	if len(scales) != len(ins) {
		return nil, fmt.Errorf("%w: %d scale factors for %d dims", ErrShapeMismatch, len(scales), len(ins))
	}
	out := make([]int, len(ins))
	for i, s := range scales {
		if s <= 0 {
			return nil, fmt.Errorf("%w: scale factor %v", ErrShapeMismatch, s)
		}
		out[i] = int(float64(ins[i]) * s)
		if out[i] <= 0 {
			return nil, fmt.Errorf("%w: scale %v gives empty dim %d", ErrShapeMismatch, s, i)
		}
	}
	return out, nil
}

// UpsampleNearest1dVec resizes [N,C,L] by per-dim scale factors given as
// float64 values (aten::upsample_nearest1d.vec: scale_factors overload that
// torch's Python API reaches with tensor scales). Output size is
// floor(in·scale) per dim.
func UpsampleNearest1dVec[T DType](x *Tensor[T], scales []float64) (*Tensor[T], error) {
	if len(x.Impl.Sizes) != 3 {
		return nil, fmt.Errorf("%w: upsample expects [N,C,L], got %v", ErrShapeMismatch, x.Impl.Sizes)
	}
	out, err := resolveVecSizes(x.Impl.Sizes[2:], scales)
	if err != nil {
		return nil, err
	}
	return UpsampleNearest1d(x, out[0])
}

// UpsampleNearest1dVec is the method form of UpsampleNearest1dVec.
func (x *Tensor[T]) UpsampleNearest1dVec(scales []float64) (*Tensor[T], error) {
	return UpsampleNearest1dVec(x, scales)
}

// UpsampleNearestExact1dVec is the .vec form of UpsampleNearestExact1d
// (aten::_upsample_nearest_exact1d.vec).
func UpsampleNearestExact1dVec[T DType](x *Tensor[T], scales []float64) (*Tensor[T], error) {
	if len(x.Impl.Sizes) != 3 {
		return nil, fmt.Errorf("%w: upsample expects [N,C,L], got %v", ErrShapeMismatch, x.Impl.Sizes)
	}
	out, err := resolveVecSizes(x.Impl.Sizes[2:], scales)
	if err != nil {
		return nil, err
	}
	return UpsampleNearestExact1d(x, out[0])
}

// UpsampleNearestExact1dVec is the method form of UpsampleNearestExact1dVec.
func (x *Tensor[T]) UpsampleNearestExact1dVec(scales []float64) (*Tensor[T], error) {
	return UpsampleNearestExact1dVec(x, scales)
}

// UpsampleLinear1dVec is the .vec form of UpsampleLinear1d
// (aten::upsample_linear1d.vec).
func UpsampleLinear1dVec[T DType](x *Tensor[T], scales []float64, alignCorners bool) (*Tensor[T], error) {
	if len(x.Impl.Sizes) != 3 {
		return nil, fmt.Errorf("%w: upsample expects [N,C,L], got %v", ErrShapeMismatch, x.Impl.Sizes)
	}
	out, err := resolveVecSizes(x.Impl.Sizes[2:], scales)
	if err != nil {
		return nil, err
	}
	return UpsampleLinear1d(x, out[0], alignCorners)
}

// UpsampleLinear1dVec is the method form of UpsampleLinear1dVec.
func (x *Tensor[T]) UpsampleLinear1dVec(scales []float64, alignCorners bool) (*Tensor[T], error) {
	return UpsampleLinear1dVec(x, scales, alignCorners)
}

// UpsampleNearest2dVec is the .vec form of UpsampleNearest2d
// (aten::upsample_nearest2d.vec).
func UpsampleNearest2dVec[T DType](x *Tensor[T], scales []float64) (*Tensor[T], error) {
	if len(x.Impl.Sizes) != 4 {
		return nil, fmt.Errorf("%w: upsample expects [N,C,H,W], got %v", ErrShapeMismatch, x.Impl.Sizes)
	}
	out, err := resolveVecSizes(x.Impl.Sizes[2:], scales)
	if err != nil {
		return nil, err
	}
	return UpsampleNearest2d(x, out[0], out[1])
}

// UpsampleNearest2dVec is the method form of UpsampleNearest2dVec.
func (x *Tensor[T]) UpsampleNearest2dVec(scales []float64) (*Tensor[T], error) {
	return UpsampleNearest2dVec(x, scales)
}

// UpsampleNearestExact2dVec is the .vec form of UpsampleNearestExact2d
// (aten::_upsample_nearest_exact2d.vec).
func UpsampleNearestExact2dVec[T DType](x *Tensor[T], scales []float64) (*Tensor[T], error) {
	if len(x.Impl.Sizes) != 4 {
		return nil, fmt.Errorf("%w: upsample expects [N,C,H,W], got %v", ErrShapeMismatch, x.Impl.Sizes)
	}
	out, err := resolveVecSizes(x.Impl.Sizes[2:], scales)
	if err != nil {
		return nil, err
	}
	return UpsampleNearestExact2d(x, out[0], out[1])
}

// UpsampleNearestExact2dVec is the method form of UpsampleNearestExact2dVec.
func (x *Tensor[T]) UpsampleNearestExact2dVec(scales []float64) (*Tensor[T], error) {
	return UpsampleNearestExact2dVec(x, scales)
}

// UpsampleBilinear2dVec is the .vec form of UpsampleBilinear2d
// (aten::upsample_bilinear2d.vec).
func UpsampleBilinear2dVec[T DType](x *Tensor[T], scales []float64, alignCorners bool) (*Tensor[T], error) {
	if len(x.Impl.Sizes) != 4 {
		return nil, fmt.Errorf("%w: upsample expects [N,C,H,W], got %v", ErrShapeMismatch, x.Impl.Sizes)
	}
	out, err := resolveVecSizes(x.Impl.Sizes[2:], scales)
	if err != nil {
		return nil, err
	}
	return UpsampleBilinear2d(x, out[0], out[1], alignCorners)
}

// UpsampleBilinear2dVec is the method form of UpsampleBilinear2dVec.
func (x *Tensor[T]) UpsampleBilinear2dVec(scales []float64, alignCorners bool) (*Tensor[T], error) {
	return UpsampleBilinear2dVec(x, scales, alignCorners)
}

// UpsampleNearest3dVec is the .vec form of UpsampleNearest3d
// (aten::upsample_nearest3d.vec).
func UpsampleNearest3dVec[T DType](x *Tensor[T], scales []float64) (*Tensor[T], error) {
	if len(x.Impl.Sizes) != 5 {
		return nil, fmt.Errorf("%w: upsample expects [N,C,D,H,W], got %v", ErrShapeMismatch, x.Impl.Sizes)
	}
	out, err := resolveVecSizes(x.Impl.Sizes[2:], scales)
	if err != nil {
		return nil, err
	}
	return UpsampleNearest3d(x, out[0], out[1], out[2])
}

// UpsampleNearest3dVec is the method form of UpsampleNearest3dVec.
func (x *Tensor[T]) UpsampleNearest3dVec(scales []float64) (*Tensor[T], error) {
	return UpsampleNearest3dVec(x, scales)
}

// UpsampleNearestExact3dVec is the .vec form of UpsampleNearestExact3d
// (aten::_upsample_nearest_exact3d.vec).
func UpsampleNearestExact3dVec[T DType](x *Tensor[T], scales []float64) (*Tensor[T], error) {
	if len(x.Impl.Sizes) != 5 {
		return nil, fmt.Errorf("%w: upsample expects [N,C,D,H,W], got %v", ErrShapeMismatch, x.Impl.Sizes)
	}
	out, err := resolveVecSizes(x.Impl.Sizes[2:], scales)
	if err != nil {
		return nil, err
	}
	return UpsampleNearestExact3d(x, out[0], out[1], out[2])
}

// UpsampleNearestExact3dVec is the method form of UpsampleNearestExact3dVec.
func (x *Tensor[T]) UpsampleNearestExact3dVec(scales []float64) (*Tensor[T], error) {
	return UpsampleNearestExact3dVec(x, scales)
}

// UpsampleTrilinearVec is the .vec form of UpsampleTrilinear
// (aten::upsample_trilinear3d.vec).
func UpsampleTrilinearVec[T DType](x *Tensor[T], scales []float64, alignCorners bool) (*Tensor[T], error) {
	if len(x.Impl.Sizes) != 5 {
		return nil, fmt.Errorf("%w: upsample expects [N,C,D,H,W], got %v", ErrShapeMismatch, x.Impl.Sizes)
	}
	out, err := resolveVecSizes(x.Impl.Sizes[2:], scales)
	if err != nil {
		return nil, err
	}
	return UpsampleTrilinear(x, out[0], out[1], out[2], alignCorners)
}

// UpsampleTrilinearVec is the method form of UpsampleTrilinearVec.
func (x *Tensor[T]) UpsampleTrilinearVec(scales []float64, alignCorners bool) (*Tensor[T], error) {
	return UpsampleTrilinearVec(x, scales, alignCorners)
}

// cubicConv1/2 are the a=-0.75 cubic convolution weights of ATen's bicubic
// upsampling (upsample_cpu kernel).
func cubicConv1(x, a float64) float64 { return ((a+2)*x-(a+3))*x*x + 1 }
func cubicConv2(x, a float64) float64 { return ((a*x-5*a)*x+8*a)*x - 4*a }

// bicubicTable returns, for each output index, the 4 clamped source taps and
// their cubic weights (alignCorners per torch.upsample bicubic).
func bicubicTable(inN, outN int, alignCorners bool) ([][]int, [][]float64) {
	idx := make([][]int, outN)
	wts := make([][]float64, outN)
	const a = -0.75
	for o := range outN {
		var src float64
		if alignCorners {
			if outN == 1 {
				src = 0
			} else {
				src = float64(o) * float64(inN-1) / float64(outN-1)
			}
		} else {
			src = (float64(o)+0.5)*float64(inN)/float64(outN) - 0.5
		}
		base := int(math.Floor(src))
		idx[o] = make([]int, 4)
		wts[o] = make([]float64, 4)
		for k := range 4 {
			d := math.Abs(float64(base-1+k) - src)
			switch {
			case k == 0:
				wts[o][k] = cubicConv2(d, a)
			case k == 1 || k == 2:
				wts[o][k] = cubicConv1(d, a)
			default:
				wts[o][k] = cubicConv2(d, a)
			}
			t := min(max(base-1+k, 0), inN-1)
			idx[o][k] = t
		}
	}
	return idx, wts
}

// UpsampleBicubic2d resizes [N,C,H,W] with the a=-0.75 cubic convolution
// kernel (aten::upsample_bicubic2d, F.interpolate mode="bicubic").
func UpsampleBicubic2d[T DType](x *Tensor[T], oH, oW int, alignCorners bool) (*Tensor[T], error) {
	if err := checkUpsampleShape(x, oH, oW); err != nil {
		return nil, err
	}
	src := append([]int(nil), x.Impl.Sizes...)
	if isHalfT[T]() {
		return upsampleBicubic2dHalf(x, oH, oW, alignCorners)
	}
	hIdx, hW := bicubicTable(src[2], oH, alignCorners)
	wIdx, wW := bicubicTable(src[3], oW, alignCorners)
	return record("UpsampleBicubic2d", []*Tensor[T]{x},
		func() (*Tensor[T], error) {
			n, c := src[0], src[1]
			sh, sw := x.Impl.Strides[2], x.Impl.Strides[3]
			data := make([]T, n*c*oH*oW)
			on := 0
			for ni := range n {
				for ci := range c {
					base := x.Impl.Offset + ni*x.Impl.Strides[0] + ci*x.Impl.Strides[1]
					for oh := range oH {
						for ow := range oW {
							v := 0.0
							for k, ih := range hIdx[oh] {
								row := base + ih*sh
								wv := hW[oh][k]
								for m, iw := range wIdx[ow] {
									v += wv * wW[ow][m] * asFloat64(x.Impl.Data[row+iw*sw])
								}
							}
							data[on] = fromFloat64[T](v)
							on++
						}
					}
				}
			}
			return tensorFrom(data, []int{n, c, oH, oW})
		},
		func(g, out *Tensor[T]) ([]*Tensor[T], error) {
			n, c := src[0], src[1]
			gx := make([]float64, n*c*src[2]*src[3])
			gd := g.Impl.Data
			on := 0
			for ni := range n {
				for ci := range c {
					for oh := range oH {
						for ow := range oW {
							gv := asFloat64(gd[on])
							on++
							if gv == 0 {
								continue
							}
							for k, ih := range hIdx[oh] {
								wv := hW[oh][k]
								for m, iw := range wIdx[ow] {
									gx[(ni*c+ci)*src[2]*src[3]+ih*src[3]+iw] += gv * wv * wW[ow][m]
								}
							}
						}
					}
				}
			}
			gt := make([]T, len(gx))
			for i, v := range gx {
				gt[i] = fromFloat64[T](v)
			}
			gt2, err := tensorFrom(gt, []int{n, c, src[2], src[3]})
			if err != nil {
				return nil, err
			}
			return []*Tensor[T]{gt2}, nil
		},
		// jvp：线性算子——切线 = 同算子作用于切线（探针钉）。
		func(ins, tans []*Tensor[T], o *Tensor[T]) (*Tensor[T], error) {
			return UpsampleBicubic2d(tans[0], oH, oW, alignCorners)
		})
}

// UpsampleBicubic2d is the method form of UpsampleBicubic2d.
func (x *Tensor[T]) UpsampleBicubic2d(oH, oW int, alignCorners bool) (*Tensor[T], error) {
	return UpsampleBicubic2d(x, oH, oW, alignCorners)
}

// cubicAAKernel is the a=−0.5 Keys cubic filter of radius 2（ATen AA 路径
// 切到 PIL 系数 −0.5，非 AA 双三次才是 −0.75；探针逐位核对）。
func cubicAAKernel(t float64) float64 {
	const a = -0.5
	t = math.Abs(t)
	switch {
	case t <= 1:
		return ((a+2)*t-(a+3))*t*t + 1
	case t < 2:
		return ((a*t-5*a)*t+8*a)*t - 4*a
	default:
		return 0
	}
}

// cubicAATable builds the antialiased bicubic 1-D weight table for one dim
// (ATen UpSample AA kernel 探针公式): center = scale·(d+0.5)（AC 换
// (in−1)/(out−1) 比例），support = 2·max(scale,1)，窗口 [xmin,xmax) 截到
// 输入内，weights = cubicAA((j−center+0.5)·inv)·inv^ 归一到 Σ=1，
// inv = 1/scale（downsampling）或 1（upsampling）。
func cubicAATable(in, out int, alignCorners bool) (idx [][]int, w [][]float64) {
	scale := float64(in) / float64(out)
	if alignCorners && out > 1 {
		scale = float64(in-1) / float64(out-1)
	}
	inv := 1.0
	if scale >= 1 {
		inv = 1 / scale
	}
	idx = make([][]int, out)
	w = make([][]float64, out)
	for d := range out {
		center := scale * (float64(d) + 0.5)
		sup := 2 * max(scale, 1.0)
		xmin := max(int(center-sup+0.5), 0)
		xmax := min(int(center+sup+0.5), in)
		js := make([]int, 0, xmax-xmin)
		ws := make([]float64, 0, xmax-xmin)
		sum := 0.0
		for j := xmin; j < xmax; j++ {
			v := cubicAAKernel((float64(j) - center + 0.5) * inv)
			js = append(js, j)
			ws = append(ws, v)
			sum += v
		}
		if sum > 0 {
			for k := range ws {
				ws[k] /= sum
			}
		} else if len(js) > 0 { // 退化窗口：落最近邻
			j := min(max(0, int(math.Round(center-0.5))), in-1)
			idx[d] = []int{j}
			w[d] = []float64{1}
			continue
		}
		idx[d] = js
		w[d] = ws
	}
	return idx, w
}

// UpsampleBicubic2dAA resizes the last two dims of [N,C,H,W] by bicubic
// interpolation with antialiasing (aten::_upsample_bicubic2d_aa,
// F.interpolate(mode="bicubic", antialias=True)): separable a=−0.5 cubic
// filter, support widened by the scale factor when downsampling, per-tap
// weights renormalized（cubicAATable 探针公式）. Backward scatter-adds with
// the same normalized weights.
func UpsampleBicubic2dAA[T DType](x *Tensor[T], oH, oW int, alignCorners bool) (*Tensor[T], error) {
	if err := checkUpsampleShape(x, oH, oW); err != nil {
		return nil, err
	}
	src := append([]int(nil), x.Impl.Sizes...)
	hIdx, hW := cubicAATable(src[2], oH, alignCorners)
	wIdx, wW := cubicAATable(src[3], oW, alignCorners)
	return record("UpsampleBicubic2dAA", []*Tensor[T]{x},
		func() (*Tensor[T], error) {
			n, c := src[0], src[1]
			sh, sw := x.Impl.Strides[2], x.Impl.Strides[3]
			data := make([]T, n*c*oH*oW)
			on := 0
			for ni := range n {
				for ci := range c {
					base := x.Impl.Offset + ni*x.Impl.Strides[0] + ci*x.Impl.Strides[1]
					for oh := range oH {
						for ow := range oW {
							v := 0.0
							for k, ih := range hIdx[oh] {
								row := base + ih*sh
								wv := hW[oh][k]
								for m, iw := range wIdx[ow] {
									v += wv * wW[ow][m] * asFloat64(x.Impl.Data[row+iw*sw])
								}
							}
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
			data := make([]T, product(src))
			n, c := src[0], src[1]
			on := 0
			for ni := range n {
				for ci := range c {
					dstBase := (ni*c + ci) * src[2] * src[3]
					for oh := range oH {
						for ow := range oW {
							r := gg[on]
							on++
							for k, ih := range hIdx[oh] {
								for m, iw := range wIdx[ow] {
									slot := dstBase + ih*src[3] + iw
									data[slot] = arith[T]().add(data[slot], fromFloat64[T](asFloat64(r)*hW[oh][k]*wW[ow][m]))
								}
							}
						}
					}
				}
			}
			gt, err := tensorFrom(data, src)
			if err != nil {
				return nil, err
			}
			return []*Tensor[T]{gt}, nil
		})
}

// UpsampleBicubic2dAA is the method form of UpsampleBicubic2dAA.
func (x *Tensor[T]) UpsampleBicubic2dAA(oH, oW int, alignCorners bool) (*Tensor[T], error) {
	return UpsampleBicubic2dAA(x, oH, oW, alignCorners)
}

// upsampleBicubic2dHalf is the half-flavor UpsampleBicubic2d forward: ATen
// cubic_interp1d 形态（系数经 cubic_convolution 的 x 形式 f32 求值，行内插
// 后列内插），单次编码（2.4.0 探针 non-AC fwd 逐位；AC=true torch 内核与
// 任意 f32/f64 链存在 ~50 ulp 近抵消放大差异，容差钉单列）。backward 沿
// 既有 f64 表路径（探针 gx c32/c64 均逐位）。
func upsampleBicubic2dHalf[T DType](x *Tensor[T], oH, oW int, alignCorners bool) (*Tensor[T], error) {
	n, c := x.Impl.Sizes[0], x.Impl.Sizes[1]
	src := append([]int(nil), x.Impl.Sizes...)
	ih, iw := src[2], src[3]
	const A = float32(-0.75)
	srcIdx := func(in, out, d int) float32 {
		if alignCorners {
			if out == 1 {
				return 0
			}
			return float32(d) * float32(in-1) / float32(out-1)
		}
		// ATen area_pixel_compute_source_index：cubic 不做 <0 截断
		// （负源坐标经 access 截断，Opencv 截断仅非 cubic）。
		return (float32(d)+0.5)*float32(in)/float32(out) - 0.5
	}
	cubicConv1 := func(xx float32) float32 { return ((A+2)*xx-(A+3))*xx*xx + 1 }
	cubicConv2 := func(xx float32) float32 { return ((A*xx-5*A)*xx+8*A)*xx - 4*A }
	cubicCoeffs := func(t float32) [4]float32 {
		var cc [4]float32
		cc[0] = cubicConv2(t + 1)
		cc[1] = cubicConv1(t)
		x2 := 1 - t
		cc[2] = cubicConv1(x2)
		cc[3] = cubicConv2(x2 + 1)
		return cc
	}
	cubicInterp := func(x0, x1, x2, x3, t float32) float32 {
		cc := cubicCoeffs(t)
		return x0*cc[0] + x1*cc[1] + x2*cc[2] + x3*cc[3]
	}
	tapAt := func(base, yy, xx int) float32 {
		yy = min(max(yy, 0), ih-1)
		xx = min(max(xx, 0), iw-1)
		return float32(AsFloat64(x.Impl.Data[base+yy*x.Impl.Strides[2]+xx*x.Impl.Strides[3]]))
	}
	return record("UpsampleBicubic2d", []*Tensor[T]{x},
		func() (*Tensor[T], error) {
			data := make([]T, n*c*oH*oW)
			on := 0
			for ni := range n {
				for ci := range c {
					base := x.Impl.Offset + ni*x.Impl.Strides[0] + ci*x.Impl.Strides[1]
					for oh := range oH {
						ry := srcIdx(ih, oH, oh)
						// floor 语义：负源坐标 int() 截断 ≠ floor（cubic 不截断坐标）
						iy := int(math.Floor(float64(ry)))
						ty := ry - float32(iy)
						for ow := range oW {
							rx := srcIdx(iw, oW, ow)
							ix := int(math.Floor(float64(rx)))
							tx := rx - float32(ix)
							var co [4]float32
							for k := range 4 {
								co[k] = cubicInterp(tapAt(base, iy-1+k, ix-1), tapAt(base, iy-1+k, ix),
									tapAt(base, iy-1+k, ix+1), tapAt(base, iy-1+k, ix+2), tx)
							}
							data[on] = fromFloat64[T](float64(cubicInterp(co[0], co[1], co[2], co[3], ty)))
							on++
						}
					}
				}
			}
			return tensorFrom(data, []int{n, c, oH, oW})
		},
		func(g, _ *Tensor[T]) ([]*Tensor[T], error) {
			// backward：既有 f64 表散点路径（探针 gx c32/c64 均逐位一致）。
			hIdx, hW := bicubicTable(ih, oH, alignCorners)
			wIdx, wW := bicubicTable(iw, oW, alignCorners)
			gg := g.Impl.Data
			gx := make([]float64, n*c*ih*iw)
			on := 0
			for flat := range n * c {
				_ = flat
				for oh := range oH {
					for ow := range oW {
						gv := asFloat64(gg[on])
						on++
						if gv == 0 {
							continue
						}
						for k, ihh := range hIdx[oh] {
							wv := hW[oh][k]
							for m, iww := range wIdx[ow] {
								gx[flat*ih*iw+ihh*iw+iww] += gv * wv * wW[ow][m]
							}
						}
					}
				}
			}
			gt := make([]T, len(gx))
			for i, v := range gx {
				gt[i] = fromFloat64[T](v)
			}
			gt2, terr := tensorFrom(gt, []int{n, c, ih, iw})
			if terr != nil {
				return nil, terr
			}
			return []*Tensor[T]{gt2}, nil
		},
		// jvp：线性算子——切线 = 同算子作用于切线（half f32 内核同款）。
		func(ins, tans []*Tensor[T], o *Tensor[T]) (*Tensor[T], error) {
			return UpsampleBicubic2d(tans[0], oH, oW, alignCorners)
		})
}
