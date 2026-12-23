package nn

import (
	"fmt"

	"github.com/aixfoundry/gotorch"
	"github.com/aixfoundry/gotorch/nn/initx"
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
	// 驻留路径：GPUHook 采样掩码 H2D 后驻留乘（反向同一掩码）。
	if xf, ok := any(x).(*gotorch.Tensor[float32]); ok && xf.Impl.Dev != nil && gotorch.GPUHook != nil && gotorch.GPUHook.DropoutTrain != nil {
		out, handled, err := gotorch.GPUHook.DropoutTrain(xf, d.p, int64(initx.DefaultRNG().Uint64()))
		if !handled {
			return nil, fmt.Errorf("nn: dropout: gpu hook declined resident input")
		}
		if err != nil {
			return nil, err
		}
		return any(out).(*gotorch.Tensor[T]), nil
	}
	scale := 1 / (1 - d.p)
	var mask []bool
	return gotorch.Custom("nn.Dropout", []*gotorch.Tensor[T]{x},
		func() (*gotorch.Tensor[T], error) {
			mask = make([]bool, x.Numel())
			out := make([]T, x.Numel())
			xi := x.Data()
			for i := range out {
				mask[i] = initx.DefaultRNG().Float64() >= d.p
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

// channelDropoutModule is the shared forward of Dropout1d/2d/3d: whole
// channels (dim-1 planes) are zeroed with probability p, survivors scaled
// 1/(1-p) (aten feature_dropout; F.dropout1d/2d/3d). Eval is identity.
func channelDropoutModule[T gotorch.DType](name string, x *gotorch.Tensor[T], p float64, train bool) (*gotorch.Tensor[T], error) {
	if !train || p == 0 {
		return x, nil
	}
	scale := 1 / (1 - p)
	plane := 1
	shape := x.Shape()
	for _, s := range shape[2:] {
		plane *= s
	}
	var drops []bool
	return gotorch.Custom(name, []*gotorch.Tensor[T]{x},
		func() (*gotorch.Tensor[T], error) {
			drops = make([]bool, x.Numel()/plane)
			out := make([]T, x.Numel())
			xi := x.Data()
			for pi := range drops {
				drops[pi] = initx.DefaultRNG().Float64() < p
			}
			for i := range out {
				if !drops[i/plane] {
					out[i] = scaleT(xi[i], scale)
				}
			}
			return gotorch.New(out, shape...)
		},
		func(g, _ *gotorch.Tensor[T]) ([]*gotorch.Tensor[T], error) {
			gd := g.Data()
			out := make([]T, len(gd))
			for i := range out {
				if !drops[i/plane] {
					out[i] = scaleT(gd[i], scale)
				}
			}
			gx, err := gotorch.New(out, shape...)
			return []*gotorch.Tensor[T]{gx}, err
		})
}

// Dropout1d zeroes entire channels of [N,C,L] in training (torch Dropout1d).
type Dropout1d[T gotorch.DType] struct {
	Module[T]
	p float64
}

// NewDropout1d builds the channel dropout.
func NewDropout1d[T gotorch.DType](p float64) (*Dropout1d[T], error) {
	if p < 0 || p >= 1 {
		return nil, fmt.Errorf("nn: dropout probability %v outside [0,1)", p)
	}
	return &Dropout1d[T]{p: p}, nil
}

// Forward applies channel dropout per the training flag.
func (d *Dropout1d[T]) Forward(x *gotorch.Tensor[T]) (*gotorch.Tensor[T], error) {
	if len(x.Shape()) != 3 {
		return nil, fmt.Errorf("nn: dropout1d expects [N,C,L], got %v", x.Shape())
	}
	return channelDropoutModule("nn.Dropout1d", x, d.p, d.Training)
}

// Dropout2d zeroes entire channels of [N,C,H,W] in training (torch Dropout2d).
type Dropout2d[T gotorch.DType] struct {
	Module[T]
	p float64
}

// NewDropout2d builds the channel dropout.
func NewDropout2d[T gotorch.DType](p float64) (*Dropout2d[T], error) {
	if p < 0 || p >= 1 {
		return nil, fmt.Errorf("nn: dropout probability %v outside [0,1)", p)
	}
	return &Dropout2d[T]{p: p}, nil
}

// Forward applies channel dropout per the training flag.
func (d *Dropout2d[T]) Forward(x *gotorch.Tensor[T]) (*gotorch.Tensor[T], error) {
	if len(x.Shape()) < 3 {
		return nil, fmt.Errorf("nn: dropout2d expects rank ≥ 3, got %v", x.Shape())
	}
	return channelDropoutModule("nn.Dropout2d", x, d.p, d.Training)
}

// Dropout3d zeroes entire channels of [N,C,D,H,W] in training (torch Dropout3d).
type Dropout3d[T gotorch.DType] struct {
	Module[T]
	p float64
}

// NewDropout3d builds the channel dropout.
func NewDropout3d[T gotorch.DType](p float64) (*Dropout3d[T], error) {
	if p < 0 || p >= 1 {
		return nil, fmt.Errorf("nn: dropout probability %v outside [0,1)", p)
	}
	return &Dropout3d[T]{p: p}, nil
}

// Forward applies channel dropout per the training flag.
func (d *Dropout3d[T]) Forward(x *gotorch.Tensor[T]) (*gotorch.Tensor[T], error) {
	if len(x.Shape()) < 4 {
		return nil, fmt.Errorf("nn: dropout3d expects rank ≥ 4, got %v", x.Shape())
	}
	return channelDropoutModule("nn.Dropout3d", x, d.p, d.Training)
}

// alphaDropoutModule is the shared forward of AlphaDropout/FeatureAlphaDropout:
// dropped positions take the SELU saturation α′ = −λ·α, the output is mapped
// through scale·y+shift (ATen alpha_dropout constants) so the train output
// preserves mean/variance. channelWise drops whole channels instead of
// elements. Eval is identity.
func alphaDropoutModule[T gotorch.DType](name string, x *gotorch.Tensor[T], p float64, train, channelWise bool) (*gotorch.Tensor[T], error) {
	if !train || p == 0 {
		return x, nil
	}
	ap, scale, shift := gotorch.AlphaDropoutTransform(p)
	plane := 1
	if channelWise {
		shape := x.Shape()
		if len(shape) < 2 {
			return nil, fmt.Errorf("nn: feature alpha dropout requires rank ≥ 2, got %v", shape)
		}
		for _, s := range shape[2:] {
			plane *= s
		}
	}
	var drops []bool
	return gotorch.Custom(name, []*gotorch.Tensor[T]{x},
		func() (*gotorch.Tensor[T], error) {
			n := x.Numel()
			drops = make([]bool, n/plane)
			out := make([]T, n)
			xi := x.Data()
			for pi := range drops {
				drops[pi] = initx.DefaultRNG().Float64() < p
			}
			for i := range out {
				if drops[i/plane] {
					out[i] = fromF64[T](scale*ap + shift)
				} else {
					out[i] = fromF64[T](scale*toF64(xi[i]) + shift)
				}
			}
			return gotorch.New(out, x.Shape()...)
		},
		func(g, _ *gotorch.Tensor[T]) ([]*gotorch.Tensor[T], error) {
			gd := g.Data()
			out := make([]T, len(gd))
			for i := range out {
				if !drops[i/plane] {
					out[i] = scaleT(gd[i], scale)
				}
			}
			gx, err := gotorch.New(out, x.Shape()...)
			return []*gotorch.Tensor[T]{gx}, err
		})
}

// AlphaDropout is SELU-native element dropout (torch AlphaDropout): keeps the
// self-normalizing statistics under train-mode dropout.
type AlphaDropout[T gotorch.DType] struct {
	Module[T]
	p float64
}

// NewAlphaDropout builds the module.
func NewAlphaDropout[T gotorch.DType](p float64) (*AlphaDropout[T], error) {
	if p < 0 || p >= 1 {
		return nil, fmt.Errorf("nn: dropout probability %v outside [0,1)", p)
	}
	return &AlphaDropout[T]{p: p}, nil
}

// Forward applies alpha dropout per the training flag.
func (d *AlphaDropout[T]) Forward(x *gotorch.Tensor[T]) (*gotorch.Tensor[T], error) {
	return alphaDropoutModule("nn.AlphaDropout", x, d.p, d.Training, false)
}

// FeatureAlphaDropout is channel-wise alpha dropout (torch
// FeatureAlphaDropout); rank ≥ 2 required (torch rejects rank-1).
type FeatureAlphaDropout[T gotorch.DType] struct {
	Module[T]
	p float64
}

// NewFeatureAlphaDropout builds the module.
func NewFeatureAlphaDropout[T gotorch.DType](p float64) (*FeatureAlphaDropout[T], error) {
	if p < 0 || p >= 1 {
		return nil, fmt.Errorf("nn: dropout probability %v outside [0,1)", p)
	}
	return &FeatureAlphaDropout[T]{p: p}, nil
}

// Forward applies channel-wise alpha dropout per the training flag.
func (d *FeatureAlphaDropout[T]) Forward(x *gotorch.Tensor[T]) (*gotorch.Tensor[T], error) {
	return alphaDropoutModule("nn.FeatureAlphaDropout", x, d.p, d.Training, true)
}
