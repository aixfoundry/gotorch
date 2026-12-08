package nn

import (
	"fmt"

	"github.com/aixfoundry/gotorch"
)

// Upsampling modules (torch/nn/modules/upsampling.py): thin wrappers over the
// root package's graph-aware upsample ops. torch.nn.Upsample unifies both
// modes; here the two modes are separate modules, as the task spec requires.

// UpsamplingNearest2d resizes [N,C,H,W] to Size×Size or by ScaleFactor with
// nearest-neighbor replication (upsampling.py Upsample mode="nearest").
// Exactly one of size/scaleFactor must be set.
type UpsamplingNearest2d[T gotorch.DType] struct {
	Module[T]
	Size        int     // target H=W (size=None when 0)
	ScaleFactor float64 // scale (unused when Size != 0)
}

// NewUpsamplingNearest2d builds the module; exactly one of size/scaleFactor.
func NewUpsamplingNearest2d[T gotorch.DType](size int, scaleFactor float64) (*UpsamplingNearest2d[T], error) {
	if (size <= 0) == (scaleFactor <= 0) {
		return nil, fmt.Errorf("nn: upsampling: exactly one of size (%d) / scaleFactor (%v)", size, scaleFactor)
	}
	return &UpsamplingNearest2d[T]{Size: size, ScaleFactor: scaleFactor}, nil
}

// outSize converts size/scaleFactor to target (oH,oW); scaleFactor must
// produce a positive integer target (upsampling.py checks scale is a factor).
func outSize(size int, scale float64, h, w int) (int, int, error) {
	if size > 0 {
		return size, size, nil
	}
	oH := int(float64(h) * scale)
	oW := int(float64(w) * scale)
	if oH <= 0 || oW <= 0 || float64(oH) != float64(h)*scale || float64(oW) != float64(w)*scale {
		return 0, 0, fmt.Errorf("nn: upsampling scale %v gives non-integer %dx%d output for %dx%d input", scale, oW, oH, w, h)
	}
	return oH, oW, nil
}

// Forward upsamples x with nearest-neighbor semantics.
func (u *UpsamplingNearest2d[T]) Forward(x *gotorch.Tensor[T]) (*gotorch.Tensor[T], error) {
	s := x.Shape()
	oH, oW, err := outSize(u.Size, u.ScaleFactor, s[2], s[3])
	if err != nil {
		return nil, err
	}
	return gotorch.UpsampleNearest2d(x, oH, oW)
}

// UpsamplingBilinear2d resizes [N,C,H,W] to Size×Size or by ScaleFactor with
// bilinear interpolation, alignCorners=false only (upsampling.py
// Upsample mode="bilinear"; root UpsampleBilinear2d rejects alignCorners=true).
type UpsamplingBilinear2d[T gotorch.DType] struct {
	Module[T]
	Size        int
	ScaleFactor float64
}

// NewUpsamplingBilinear2d builds the module; exactly one of size/scaleFactor.
func NewUpsamplingBilinear2d[T gotorch.DType](size int, scaleFactor float64) (*UpsamplingBilinear2d[T], error) {
	if (size <= 0) == (scaleFactor <= 0) {
		return nil, fmt.Errorf("nn: upsampling: exactly one of size (%d) / scaleFactor (%v)", size, scaleFactor)
	}
	return &UpsamplingBilinear2d[T]{Size: size, ScaleFactor: scaleFactor}, nil
}

// Forward upsamples x with bilinear semantics (alignCorners=false).
func (u *UpsamplingBilinear2d[T]) Forward(x *gotorch.Tensor[T]) (*gotorch.Tensor[T], error) {
	s := x.Shape()
	oH, oW, err := outSize(u.Size, u.ScaleFactor, s[2], s[3])
	if err != nil {
		return nil, err
	}
	return gotorch.UpsampleBilinear2d(x, oH, oW, false)
}

// Upsample is the unified upsampling module (torch/nn/modules/upsampling.py
// Upsample): mode "nearest" or "bilinear", and exactly one of size
// (target H=W) / scaleFactor, with alignCorners passed through to the
// bilinear root op (nearest ignores it, as in torch).
type Upsample[T gotorch.DType] struct {
	Module[T]
	Mode         string  // "nearest" or "bilinear"
	Size         int     // target H=W (inactive when 0)
	ScaleFactor  float64 // scale (inactive when Size != 0)
	AlignCorners bool
}

// NewUpsample builds the module; mode must be nearest/bilinear (2D) or
// nearest3d/trilinear (3D), and exactly one of size/scaleFactor must be set
// (upsampling.py checks).
func NewUpsample[T gotorch.DType](mode string, size int, scaleFactor float64, alignCorners bool) (*Upsample[T], error) {
	switch mode {
	case "nearest", "bilinear", "nearest3d", "trilinear":
	default:
		return nil, fmt.Errorf("nn: upsample mode %q (want nearest|bilinear|nearest3d|trilinear)", mode)
	}
	if (size <= 0) == (scaleFactor <= 0) {
		return nil, fmt.Errorf("nn: upsample: exactly one of size (%d) / scaleFactor (%v)", size, scaleFactor)
	}
	return &Upsample[T]{Mode: mode, Size: size, ScaleFactor: scaleFactor, AlignCorners: alignCorners}, nil
}

// Forward upsamples x with the configured mode. 2D modes take rank-4 input;
// nearest also accepts rank-5 (dispatching to the 3D nearest op), and
// trilinear requires rank-5, matching torch.nn.Upsample.
func (u *Upsample[T]) Forward(x *gotorch.Tensor[T]) (*gotorch.Tensor[T], error) {
	s := x.Shape()
	if u.Mode == "trilinear" || (u.Mode == "nearest" && len(s) == 5) || u.Mode == "nearest3d" {
		if len(s) != 5 {
			return nil, fmt.Errorf("nn: upsample mode %q expects [N,C,D,H,W], got %v", u.Mode, s)
		}
		oD, oH, oW, err := outSize3d(u.Size, u.ScaleFactor, s[2], s[3], s[4])
		if err != nil {
			return nil, err
		}
		if u.Mode == "trilinear" {
			return gotorch.UpsampleTrilinear(x, oD, oH, oW, u.AlignCorners)
		}
		return gotorch.UpsampleNearest3d(x, oD, oH, oW)
	}
	oH, oW, err := outSize(u.Size, u.ScaleFactor, s[2], s[3])
	if err != nil {
		return nil, err
	}
	switch u.Mode {
	case "nearest":
		return gotorch.UpsampleNearest2d(x, oH, oW)
	default:
		return gotorch.UpsampleBilinear2d(x, oH, oW, u.AlignCorners)
	}
}

// outSize3d converts size/scaleFactor to target (oD,oH,oW); scale must give
// integer targets (upsampling.py checks), one value or three allowed.
func outSize3d(size int, scale float64, d, h, w int) (int, int, int, error) {
	if size > 0 {
		return size, size, size, nil
	}
	mk := func(n int) (int, error) {
		o := int(float64(n) * scale)
		if o <= 0 || float64(o) != float64(n)*scale {
			return 0, fmt.Errorf("nn: upsampling scale %v gives non-integer output for dim %d", scale, n)
		}
		return o, nil
	}
	oD, err := mk(d)
	if err != nil {
		return 0, 0, 0, err
	}
	oH, err := mk(h)
	if err != nil {
		return 0, 0, 0, err
	}
	oW, err := mk(w)
	if err != nil {
		return 0, 0, 0, err
	}
	return oD, oH, oW, nil
}

// upsampleModuleCheck validates exactly-one-of size/scaleFactor for the 3D
// modules.
func upsampleModuleCheck(size int, scaleFactor float64, name string) error {
	if (size <= 0) == (scaleFactor <= 0) {
		return fmt.Errorf("nn: %s: exactly one of size (%d) / scaleFactor (%v)", name, size, scaleFactor)
	}
	return nil
}

// UpsamplingNearest3d resizes [N,C,D,H,W] to Size³ or by ScaleFactor with
// nearest-neighbor replication (torch nn.UpsamplingNearest3d).
type UpsamplingNearest3d[T gotorch.DType] struct {
	Module[T]
	Size        int     // target D=H=W (size=None when 0)
	ScaleFactor float64 // scale (unused when Size != 0)
}

// NewUpsamplingNearest3d builds the module; exactly one of size/scaleFactor.
func NewUpsamplingNearest3d[T gotorch.DType](size int, scaleFactor float64) (*UpsamplingNearest3d[T], error) {
	if err := upsampleModuleCheck(size, scaleFactor, "upsampling_nearest3d"); err != nil {
		return nil, err
	}
	return &UpsamplingNearest3d[T]{Size: size, ScaleFactor: scaleFactor}, nil
}

// Forward upsamples x with nearest-neighbor semantics.
func (u *UpsamplingNearest3d[T]) Forward(x *gotorch.Tensor[T]) (*gotorch.Tensor[T], error) {
	s := x.Shape()
	oD, oH, oW, err := outSize3d(u.Size, u.ScaleFactor, s[2], s[3], s[4])
	if err != nil {
		return nil, err
	}
	return gotorch.UpsampleNearest3d(x, oD, oH, oW)
}

// UpsamplingTrilinear3d resizes [N,C,D,H,W] to Size³ or by ScaleFactor with
// trilinear interpolation, alignCorners=false (torch nn.UpsamplingTrilinear3d).
type UpsamplingTrilinear3d[T gotorch.DType] struct {
	Module[T]
	Size        int
	ScaleFactor float64
}

// NewUpsamplingTrilinear3d builds the module; exactly one of size/scaleFactor.
func NewUpsamplingTrilinear3d[T gotorch.DType](size int, scaleFactor float64) (*UpsamplingTrilinear3d[T], error) {
	if err := upsampleModuleCheck(size, scaleFactor, "upsampling_trilinear3d"); err != nil {
		return nil, err
	}
	return &UpsamplingTrilinear3d[T]{Size: size, ScaleFactor: scaleFactor}, nil
}

// Forward upsamples x with trilinear semantics (alignCorners=false).
func (u *UpsamplingTrilinear3d[T]) Forward(x *gotorch.Tensor[T]) (*gotorch.Tensor[T], error) {
	s := x.Shape()
	oD, oH, oW, err := outSize3d(u.Size, u.ScaleFactor, s[2], s[3], s[4])
	if err != nil {
		return nil, err
	}
	return gotorch.UpsampleTrilinear(x, oD, oH, oW, false)
}
