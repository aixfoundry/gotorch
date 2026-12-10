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
type ZeroPad1d[T gotorch.DType] struct {
	Module[T]
	Padding [2]int
}

// NewZeroPad1d builds the module (padding.py ZeroPad1d, negative values crop).
func NewZeroPad1d[T gotorch.DType](padding [2]int) (*ZeroPad1d[T], error) {
	return &ZeroPad1d[T]{Padding: padding}, nil
}

// Forward zero-pads (or crops) x's last dim.
func (z *ZeroPad1d[T]) Forward(x *gotorch.Tensor[T]) (*gotorch.Tensor[T], error) {
	return gotorch.ConstantPadNd(x, z.Padding[:], zeroT[T]())
}

// ZeroPad2d pads the last two dims with zeros; padding is
// (left,right, top,bottom) — pairs go last-dim-first, so [0],[1] pad W and
// [2],[3] pad H.
type ZeroPad2d[T gotorch.DType] struct {
	Module[T]
	Padding [4]int
}

// NewZeroPad2d builds the module (padding.py ZeroPad2d, negative values crop).
func NewZeroPad2d[T gotorch.DType](padding [4]int) (*ZeroPad2d[T], error) {
	return &ZeroPad2d[T]{Padding: padding}, nil
}

// Forward zero-pads (or crops) x's last two dims.
func (z *ZeroPad2d[T]) Forward(x *gotorch.Tensor[T]) (*gotorch.Tensor[T], error) {
	return gotorch.ConstantPadNd(x, z.Padding[:], zeroT[T]())
}

// ZeroPad3d pads the last three dims with zeros; padding is
// (left,right, top,bottom, front,back) — [0],[1] pad W, [2],[3] pad H,
// [4],[5] pad D.
type ZeroPad3d[T gotorch.DType] struct {
	Module[T]
	Padding [6]int
}

// NewZeroPad3d builds the module (padding.py ZeroPad3d, negative values crop).
func NewZeroPad3d[T gotorch.DType](padding [6]int) (*ZeroPad3d[T], error) {
	return &ZeroPad3d[T]{Padding: padding}, nil
}

// Forward zero-pads (or crops) x's last three dims.
func (z *ZeroPad3d[T]) Forward(x *gotorch.Tensor[T]) (*gotorch.Tensor[T], error) {
	return gotorch.ConstantPadNd(x, z.Padding[:], zeroT[T]())
}

// ConstantPadNd pads the last len(padding)/2 dims with value; the padding
// tuple follows torch's last-dim-first pairwise order verbatim
// (padding.py ConstantPadNd, root ConstantPadNd).
type ConstantPadNd[T gotorch.DType] struct {
	Module[T]
	Padding []int
	Value   T
}

// NewConstantPadNd builds the module; padding must be a non-empty even-length
// tuple (padding.py __init__ checks).
func NewConstantPadNd[T gotorch.DType](padding []int, value T) (*ConstantPadNd[T], error) {
	if len(padding) == 0 || len(padding)%2 != 0 {
		return nil, fmt.Errorf("nn: constantpadnd padding %v must be non-empty and even-length", padding)
	}
	return &ConstantPadNd[T]{Padding: slices.Clone(padding), Value: value}, nil
}

// Forward pads (negative amounts crop) the trailing dims.
func (c *ConstantPadNd[T]) Forward(x *gotorch.Tensor[T]) (*gotorch.Tensor[T], error) {
	return gotorch.ConstantPadNd(x, c.Padding, c.Value)
}

// ReflectionPad1d reflects the last dim with (left, right) padding
// (torch/nn/modules/padding.py ReflectionPad1d); the axis sits on the edge
// pixel, so padding must be < the dim size (validated in the root op).
type ReflectionPad1d[T gotorch.DType] struct {
	Module[T]
	Padding [2]int
}

// NewReflectionPad1d builds the module (padding.py:383).
func NewReflectionPad1d[T gotorch.DType](padding [2]int) (*ReflectionPad1d[T], error) {
	return &ReflectionPad1d[T]{Padding: padding}, nil
}

// Forward reflects x's last dim.
func (r *ReflectionPad1d[T]) Forward(x *gotorch.Tensor[T]) (*gotorch.Tensor[T], error) {
	return gotorch.ReflectionPad1d(x, r.Padding[0], r.Padding[1])
}

// ReflectionPad2d reflects the last two dims; padding is
// (left,right, top,bottom) — pairs go last-dim-first (padding.py:426).
type ReflectionPad2d[T gotorch.DType] struct {
	Module[T]
	Padding [4]int
}

// NewReflectionPad2d builds the module.
func NewReflectionPad2d[T gotorch.DType](padding [4]int) (*ReflectionPad2d[T], error) {
	return &ReflectionPad2d[T]{Padding: padding}, nil
}

// Forward reflects x's last two dims.
func (r *ReflectionPad2d[T]) Forward(x *gotorch.Tensor[T]) (*gotorch.Tensor[T], error) {
	return gotorch.ReflectionPad2d(x, r.Padding[:])
}

// ReplicationPad1d replicates the edge pixels for (left, right) padding
// (padding.py:547); any pad width works.
type ReplicationPad1d[T gotorch.DType] struct {
	Module[T]
	Padding [2]int
}

// NewReplicationPad1d builds the module.
func NewReplicationPad1d[T gotorch.DType](padding [2]int) (*ReplicationPad1d[T], error) {
	return &ReplicationPad1d[T]{Padding: padding}, nil
}

// Forward replicates x's last dim.
func (r *ReplicationPad1d[T]) Forward(x *gotorch.Tensor[T]) (*gotorch.Tensor[T], error) {
	return gotorch.ReplicationPad1d(x, r.Padding[0], r.Padding[1])
}

// ReplicationPad2d replicates the last two dims
// (left,right, top,bottom) (padding.py:590).
type ReplicationPad2d[T gotorch.DType] struct {
	Module[T]
	Padding [4]int
}

// NewReplicationPad2d builds the module.
func NewReplicationPad2d[T gotorch.DType](padding [4]int) (*ReplicationPad2d[T], error) {
	return &ReplicationPad2d[T]{Padding: padding}, nil
}

// Forward replicates x's last two dims.
func (r *ReplicationPad2d[T]) Forward(x *gotorch.Tensor[T]) (*gotorch.Tensor[T], error) {
	return gotorch.ReplicationPad2d(x, r.Padding[:])
}

// ReplicationPad3d replicates the last three dims
// (left,right, top,bottom, front,back) (padding.py:644).
type ReplicationPad3d[T gotorch.DType] struct {
	Module[T]
	Padding [6]int
}

// NewReplicationPad3d builds the module.
func NewReplicationPad3d[T gotorch.DType](padding [6]int) (*ReplicationPad3d[T], error) {
	return &ReplicationPad3d[T]{Padding: padding}, nil
}

// Forward replicates x's last three dims.
func (r *ReplicationPad3d[T]) Forward(x *gotorch.Tensor[T]) (*gotorch.Tensor[T], error) {
	return gotorch.ReplicationPad3d(x, r.Padding[:])
}

// ReflectionPad3d reflects the last three dims; padding is
// (left,right, top,bottom, front,back) — pairs go last-dim-first
// (padding.py:462). Forward reuses the root F.pad reflect kernel
// (aten::_pad_enum padReflect, graph-aware; each pad amount must be smaller
// than the corresponding dim size — validated in the kernel).
type ReflectionPad3d[T gotorch.DType] struct {
	Module[T]
	Padding [6]int
}

// NewReflectionPad3d builds the module.
func NewReflectionPad3d[T gotorch.DType](padding [6]int) (*ReflectionPad3d[T], error) {
	return &ReflectionPad3d[T]{Padding: padding}, nil
}

// Forward reflects x's last three dims.
func (r *ReflectionPad3d[T]) Forward(x *gotorch.Tensor[T]) (*gotorch.Tensor[T], error) {
	return gotorch.FPad(x, r.Padding[:], "reflect", zeroT[T]())
}

// CircularPad1d wraps the last dim circularly (padding.py CircularPad1d,
// aten::_pad_circular via the root F.pad kernel): indices wrap modulo the
// dim size, negative amounts crop. Pads ≥ the dim size error ("wrapping
// around more than once") and backward is the kernel's FD-checked scatter.
type CircularPad1d[T gotorch.DType] struct {
	Module[T]
	Padding [2]int
}

// NewCircularPad1d builds the module (padding.py:756).
func NewCircularPad1d[T gotorch.DType](padding [2]int) (*CircularPad1d[T], error) {
	return &CircularPad1d[T]{Padding: padding}, nil
}

// Forward wraps x's last dim.
func (c *CircularPad1d[T]) Forward(x *gotorch.Tensor[T]) (*gotorch.Tensor[T], error) {
	return gotorch.FPad(x, c.Padding[:], "circular", zeroT[T]())
}

// CircularPad2d wraps the last two dims; padding is (left,right, top,bottom)
// — pairs go last-dim-first (padding.py:796).
type CircularPad2d[T gotorch.DType] struct {
	Module[T]
	Padding [4]int
}

// NewCircularPad2d builds the module.
func NewCircularPad2d[T gotorch.DType](padding [4]int) (*CircularPad2d[T], error) {
	return &CircularPad2d[T]{Padding: padding}, nil
}

// Forward wraps x's last two dims.
func (c *CircularPad2d[T]) Forward(x *gotorch.Tensor[T]) (*gotorch.Tensor[T], error) {
	return gotorch.FPad(x, c.Padding[:], "circular", zeroT[T]())
}

// CircularPad3d wraps the last three dims; padding is
// (left,right, top,bottom, front,back) (padding.py:836).
type CircularPad3d[T gotorch.DType] struct {
	Module[T]
	Padding [6]int
}

// NewCircularPad3d builds the module.
func NewCircularPad3d[T gotorch.DType](padding [6]int) (*CircularPad3d[T], error) {
	return &CircularPad3d[T]{Padding: padding}, nil
}

// Forward wraps x's last three dims.
func (c *CircularPad3d[T]) Forward(x *gotorch.Tensor[T]) (*gotorch.Tensor[T], error) {
	return gotorch.FPad(x, c.Padding[:], "circular", zeroT[T]())
}
