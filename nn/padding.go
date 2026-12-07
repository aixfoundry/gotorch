package nn

import (
	"fmt"
	"slices"

	"github.com/aixfoundry/gotorch"
)

// Padding modules (torch/nn/modules/padding.py), thin wrappers over the root
// package's ConstantPadNd (graph-aware). Padding tuple semantics: torch's pad
// tuple lists amounts pairwise from the LAST dimension forward
// — pad=(left,right, top,bottom, front,back) pads dim -1 with (pad[0],pad[1]),
// dim -2 with (pad[2],pad[3]), dim -3 with (pad[4],pad[5]); unlisted leading
// dims are not padded. That tuple is passed through to ConstantPadNd verbatim,
// which implements the same right-to-left contract (pad.go).
// For ZeroPadNd the fill value is fixed at 0.

// ZeroPad1d pads/crops the last dim with zeros; padding is (left, right).
type ZeroPad1d struct {
	Module
	Padding [2]int
}

// NewZeroPad1d builds the module (padding.py ZeroPad1d, negative values crop).
func NewZeroPad1d(padding [2]int) (*ZeroPad1d, error) {
	return &ZeroPad1d{Padding: padding}, nil
}

// Forward zero-pads (or crops) x's last dim.
func (z *ZeroPad1d) Forward(x *gotorch.Tensor[float32]) (*gotorch.Tensor[float32], error) {
	return gotorch.ConstantPadNd(x, z.Padding[:], 0)
}

// ZeroPad2d pads the last two dims with zeros; padding is
// (left,right, top,bottom) — pairs go last-dim-first, so [0],[1] pad W and
// [2],[3] pad H.
type ZeroPad2d struct {
	Module
	Padding [4]int
}

// NewZeroPad2d builds the module (padding.py ZeroPad2d, negative values crop).
func NewZeroPad2d(padding [4]int) (*ZeroPad2d, error) {
	return &ZeroPad2d{Padding: padding}, nil
}

// Forward zero-pads (or crops) x's last two dims.
func (z *ZeroPad2d) Forward(x *gotorch.Tensor[float32]) (*gotorch.Tensor[float32], error) {
	return gotorch.ConstantPadNd(x, z.Padding[:], 0)
}

// ZeroPad3d pads the last three dims with zeros; padding is
// (left,right, top,bottom, front,back) — [0],[1] pad W, [2],[3] pad H,
// [4],[5] pad D.
type ZeroPad3d struct {
	Module
	Padding [6]int
}

// NewZeroPad3d builds the module (padding.py ZeroPad3d, negative values crop).
func NewZeroPad3d(padding [6]int) (*ZeroPad3d, error) {
	return &ZeroPad3d{Padding: padding}, nil
}

// Forward zero-pads (or crops) x's last three dims.
func (z *ZeroPad3d) Forward(x *gotorch.Tensor[float32]) (*gotorch.Tensor[float32], error) {
	return gotorch.ConstantPadNd(x, z.Padding[:], 0)
}

// ConstantPadNd pads the last len(padding)/2 dims with value; the padding
// tuple follows torch's last-dim-first pairwise order verbatim
// (padding.py ConstantPadNd, root ConstantPadNd).
type ConstantPadNd struct {
	Module
	Padding []int
	Value   float32
}

// NewConstantPadNd builds the module; padding must be a non-empty even-length
// tuple (padding.py __init__ checks).
func NewConstantPadNd(padding []int, value float32) (*ConstantPadNd, error) {
	if len(padding) == 0 || len(padding)%2 != 0 {
		return nil, fmt.Errorf("nn: constantpadnd padding %v must be non-empty and even-length", padding)
	}
	return &ConstantPadNd{Padding: slices.Clone(padding), Value: value}, nil
}

// Forward pads (negative amounts crop) the trailing dims.
func (c *ConstantPadNd) Forward(x *gotorch.Tensor[float32]) (*gotorch.Tensor[float32], error) {
	return gotorch.ConstantPadNd(x, c.Padding, c.Value)
}
