package nn

import (
	"fmt"

	"github.com/aixfoundry/gotorch"
)

// Dropout is inverted dropout (torch/nn/modules/dropout.py): train draws a
// Bernoulli(1-p) mask, zeroes kept-false entries and scales survivors by
// 1/(1-p); eval is identity. Built on gotorch.Custom so the saved mask rides
// the graph like PyTorch's native_dropout backward.
type Dropout[T gotorch.DType] struct {
	Module[T]
	p float64
}

// NewDropout builds dropout with zeroing probability p (0 = identity).
func NewDropout[T gotorch.DType](p float64) (*Dropout[T], error) {
	if p < 0 || p >= 1 {
		return nil, fmt.Errorf("nn: dropout probability %v outside [0,1)", p)
	}
	return &Dropout[T]{p: p}, nil
}

// Forward applies dropout per the training flag; the mask is sampled inside
// the forward closure and saved for backward.
func (d *Dropout[T]) Forward(x *gotorch.Tensor[T]) (*gotorch.Tensor[T], error) {
	if !d.Training || d.p == 0 {
		return x, nil
	}
	scale := 1 / (1 - d.p)
	var mask []bool
	return gotorch.Custom("nn.Dropout", []*gotorch.Tensor[T]{x},
		func() (*gotorch.Tensor[T], error) {
			mask = make([]bool, x.Numel())
			out := make([]T, x.Numel())
			xi := x.Data()
			for i := range out {
				mask[i] = defaultRNG.Float64() >= d.p
				if mask[i] {
					out[i] = scaleT(xi[i], scale)
				}
			}
			return gotorch.New(out, x.Shape()...)
		},
		func(g, _ *gotorch.Tensor[T]) ([]*gotorch.Tensor[T], error) {
			gd := g.Data()
			out := make([]T, len(gd))
			for i := range out {
				if mask[i] {
					out[i] = scaleT(gd[i], scale)
				}
			}
			gx, err := gotorch.New(out, x.Shape()...)
			return []*gotorch.Tensor[T]{gx}, err
		})
}
