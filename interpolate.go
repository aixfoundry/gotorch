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
	rank := len(x.impl.sizes)
	if rank < 3 || rank > 5 {
		return nil, fmt.Errorf("%w: interpolate expects rank 3..5, got %v", ErrShapeMismatch, x.impl.sizes)
	}
	spatial := rank - 2
	switch mode {
	case "nearest", "nearest-exact", "linear", "bilinear", "trilinear":
	default:
		return nil, fmt.Errorf("gotorch: interpolate mode %q not supported (want nearest|nearest-exact|linear|bilinear|trilinear)", mode)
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
	case "bilinear":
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
			s := float64(x.impl.sizes[2+i]) * scales[i]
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
