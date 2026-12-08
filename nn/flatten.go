package nn

import (
	"errors"
	"fmt"

	"github.com/aixfoundry/gotorch"
)

// Flatten merges dims [startDim, endDim] into one (torch/nn/modules/
// flatten.py, torch.nn.Flatten; defaults 1/-1). Stateless: no parameters or
// buffers; Forward is a Reshape, so gradients flow through the root reshape
// backward.
type Flatten[T gotorch.DType] struct {
	Module[T]
	StartDim, EndDim int
}

// NewFlatten builds the flatten module (torch defaults startDim=1, endDim=-1).
func NewFlatten[T gotorch.DType](startDim, endDim int) (*Flatten[T], error) {
	return &Flatten[T]{StartDim: startDim, EndDim: endDim}, nil
}

// Forward reshapes x with dims StartDim..EndDim merged into one.
func (f *Flatten[T]) Forward(x *gotorch.Tensor[T]) (*gotorch.Tensor[T], error) {
	out, err := flattenShape(x.Shape(), f.StartDim, f.EndDim)
	if err != nil {
		return nil, fmt.Errorf("nn: flatten: %w", err)
	}
	return x.Reshape(out...)
}

// flattenShape merges sizes[start..end] (negative dims wrapped ATen-style)
// into one dim; start > end is the aten flatten TORCH_CHECK failure.
func flattenShape(sizes []int, start, end int) ([]int, error) {
	n := len(sizes)
	if start < 0 {
		start += n
	}
	if end < 0 {
		end += n
	}
	if start < 0 || start >= n || end < 0 || end >= n {
		return nil, fmt.Errorf("%w: dims [%d,%d] out of range for %d-dim tensor",
			gotorch.ErrDimInvalid, start, end, n)
	}
	if start > end {
		return nil, fmt.Errorf("%w: start dim %d greater than end dim %d",
			gotorch.ErrDimInvalid, start, end)
	}
	merged := 1
	for _, s := range sizes[start : end+1] {
		merged *= s
	}
	out := append(append(append([]int{}, sizes[:start]...), merged), sizes[end+1:]...)
	return out, nil
}

// Unflatten splits dim into Sizes (torch/nn/modules/flatten.py,
// torch.nn.Unflatten). Stateless like Flatten.
type Unflatten[T gotorch.DType] struct {
	Module[T]
	Dim   int
	Sizes []int
}

// NewUnflatten builds the unflatten module; sizes must be non-empty and
// positive (flatten.py __init__ checks).
func NewUnflatten[T gotorch.DType](dim int, sizes []int) (*Unflatten[T], error) {
	if len(sizes) == 0 {
		return nil, errors.New("nn: unflatten sizes must be non-empty")
	}
	for _, s := range sizes {
		if s <= 0 {
			return nil, fmt.Errorf("nn: unflatten sizes must be positive, got %d", s)
		}
	}
	return &Unflatten[T]{Dim: dim, Sizes: append([]int(nil), sizes...)}, nil
}

// Forward reshapes x with dim split into Sizes (the Sizes product must equal
// the dim's size, as view would enforce).
func (u *Unflatten[T]) Forward(x *gotorch.Tensor[T]) (*gotorch.Tensor[T], error) {
	sizes := x.Shape()
	n := len(sizes)
	d := u.Dim
	if d < 0 {
		d += n
	}
	if d < 0 || d >= n {
		return nil, fmt.Errorf("nn: unflatten dim %d out of range for %d-dim tensor", u.Dim, n)
	}
	prod := 1
	for _, s := range u.Sizes {
		prod *= s
	}
	if prod != sizes[d] {
		return nil, fmt.Errorf("nn: unflatten sizes %v product %d ≠ dim %d size %d of %v",
			u.Sizes, prod, u.Dim, sizes[d], sizes)
	}
	out := append(append(append([]int{}, sizes[:d]...), u.Sizes...), sizes[d+1:]...)
	return x.Reshape(out...)
}
