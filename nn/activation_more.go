package nn

import (
	"fmt"
	"math"

	"github.com/aixfoundry/gotorch"
)

// Batch-14 activation / norm / container modules (torch/nn/modules/
// activation.py, normalization.py RMSNorm, container.py Container). All
// lightweight wrappers over the root package's graph-aware ops; RMSNorm keeps
// its weight as a registered parameter.

// ELU applies x for x > 0 and alpha·(eˣ−1) otherwise (root ELU; torch
// nn.ELU defaults alpha=1, inplace=false).
type ELU[T gotorch.DType] struct {
	Module[T]
	Alpha   T
	Inplace bool
}

// NewELU builds the activation (torch defaults alpha=1).
func NewELU[T gotorch.DType]() *ELU[T] { return &ELU[T]{Alpha: fromF64[T](1)} }

// Forward computes the ELU; inplace writes the result back into x.
func (e *ELU[T]) Forward(x *gotorch.Tensor[T]) (*gotorch.Tensor[T], error) {
	if e.Inplace {
		return x.ELUInplace(e.Alpha)
	}
	return x.ELU(e.Alpha)
}

// LeakyReLU returns x for x ≥ 0 and negativeSlope·x otherwise (root
// LeakyReLU; torch defaults negativeSlope=0.01, inplace=false).
type LeakyReLU[T gotorch.DType] struct {
	Module[T]
	NegativeSlope T
	Inplace       bool
}

// NewLeakyReLU builds the activation (torch default slope 0.01).
func NewLeakyReLU[T gotorch.DType]() *LeakyReLU[T] {
	return &LeakyReLU[T]{NegativeSlope: fromF64[T](0.01)}
}

// Forward applies the leaky split; inplace writes the result back into x.
func (l *LeakyReLU[T]) Forward(x *gotorch.Tensor[T]) (*gotorch.Tensor[T], error) {
	if l.Inplace {
		return x.LeakyReLUInplace(l.NegativeSlope)
	}
	return x.LeakyReLU(l.NegativeSlope)
}

// Hardtanh clamps elements to [minVal, maxVal] (root Hardtanh; torch defaults
// −1 and 1, inplace=false).
type Hardtanh[T gotorch.DType] struct {
	Module[T]
	MinVal, MaxVal T
	Inplace        bool
}

// NewHardtanh builds the activation (torch defaults −1, 1).
func NewHardtanh[T gotorch.DType]() *Hardtanh[T] {
	return &Hardtanh[T]{MinVal: fromF64[T](-1), MaxVal: fromF64[T](1)}
}

// Forward clamps to [MinVal, MaxVal]; inplace writes the result back into x.
func (h *Hardtanh[T]) Forward(x *gotorch.Tensor[T]) (*gotorch.Tensor[T], error) {
	if h.Inplace {
		return x.HardtanhInplace(h.MinVal, h.MaxVal)
	}
	return x.Hardtanh(h.MinVal, h.MaxVal)
}

// Hardsigmoid applies clamp(x/6+1/2, 0, 1) (root Hardsigmoid; torch
// inplace=false).
type Hardsigmoid[T gotorch.DType] struct {
	Module[T]
	Inplace bool
}

// NewHardsigmoid builds the activation.
func NewHardsigmoid[T gotorch.DType]() *Hardsigmoid[T] { return &Hardsigmoid[T]{} }

// Forward computes the hard sigmoid; inplace writes the result back into x.
func (h *Hardsigmoid[T]) Forward(x *gotorch.Tensor[T]) (*gotorch.Tensor[T], error) {
	if h.Inplace {
		return x.HardsigmoidInplace()
	}
	return x.Hardsigmoid()
}

// Hardswish returns x·clamp(x+3,0,6)/6 (root Hardswish; torch inplace=false).
type Hardswish[T gotorch.DType] struct {
	Module[T]
	Inplace bool
}

// NewHardswish builds the activation.
func NewHardswish[T gotorch.DType]() *Hardswish[T] { return &Hardswish[T]{} }

// Forward computes the hard swish; inplace writes the result back into x.
func (h *Hardswish[T]) Forward(x *gotorch.Tensor[T]) (*gotorch.Tensor[T], error) {
	if h.Inplace {
		return x.HardswishInplace()
	}
	return x.Hardswish()
}

// Softplus applies log(1+e^(β·x))/β switching to x above threshold (root
// Softplus is the β=1, threshold=20 slice; torch defaults β=1, threshold=20).
type Softplus[T gotorch.DType] struct {
	Module[T]
	Beta      float64
	Threshold float64
}

// NewSoftplus builds the activation (torch defaults β=1, threshold=20).
func NewSoftplus[T gotorch.DType]() *Softplus[T] {
	return &Softplus[T]{Beta: 1, Threshold: 20}
}

// Forward computes log(1+e^(β·x))/β with the threshold switch; β≠1 and
// threshold≠20 (the only kernel the root provides) fall back to a Custom node
// with the analytic backward g·σ(β·x), g above threshold.
func (s *Softplus[T]) Forward(x *gotorch.Tensor[T]) (*gotorch.Tensor[T], error) {
	if s.Beta <= 0 {
		return nil, fmt.Errorf("nn: softplus beta %v must be > 0", s.Beta)
	}
	if s.Beta == 1 && s.Threshold == 20 {
		return x.Softplus()
	}
	return gotorch.Custom("nn.Softplus", []*gotorch.Tensor[T]{x},
		func() (*gotorch.Tensor[T], error) {
			in := x.Data()
			out := make([]T, len(in))
			for i, v := range in {
				bv := s.Beta * toF64(v)
				if bv > s.Threshold {
					out[i] = v
				} else {
					out[i] = fromF64[T](math.Log1p(math.Exp(bv)) / s.Beta)
				}
			}
			return gotorch.New(out, x.Shape()...)
		},
		func(g, _ *gotorch.Tensor[T]) ([]*gotorch.Tensor[T], error) {
			gd, xd := g.Data(), x.Data()
			gx := make([]T, len(gd))
			for i, v := range xd {
				bv := s.Beta * toF64(v)
				sg := 1 / (1 + math.Exp(-bv))
				if bv > s.Threshold {
					sg = 1
				}
				gx[i] = scaleT(gd[i], sg)
			}
			gt, err := gotorch.New(gx, x.Shape()...)
			return []*gotorch.Tensor[T]{gt}, err
		})
}

// Softsign applies x/(1+|x|) (root Softsign).
type Softsign[T gotorch.DType] struct{ Module[T] }

// NewSoftsign builds the activation.
func NewSoftsign[T gotorch.DType]() *Softsign[T] { return &Softsign[T]{} }

// Forward computes x/(1+|x|).
func (s *Softsign[T]) Forward(x *gotorch.Tensor[T]) (*gotorch.Tensor[T], error) {
	return x.Softsign()
}

// Tanhshrink applies x − tanh(x) (root Tanhshrink; torch tanhshrink is
// x−tanh(x), torch 2.12.1 probe).
type Tanhshrink[T gotorch.DType] struct{ Module[T] }

// NewTanhshrink builds the activation.
func NewTanhshrink[T gotorch.DType]() *Tanhshrink[T] { return &Tanhshrink[T]{} }

// Forward computes x − tanh(x).
func (t *Tanhshrink[T]) Forward(x *gotorch.Tensor[T]) (*gotorch.Tensor[T], error) {
	return x.Tanhshrink()
}

// Mish applies x·tanh(softplus(x)) (root Mish; torch inplace=false).
type Mish[T gotorch.DType] struct {
	Module[T]
	Inplace bool
}

// NewMish builds the activation.
func NewMish[T gotorch.DType]() *Mish[T] { return &Mish[T]{} }

// Forward computes the mish; inplace writes the result back into x.
func (m *Mish[T]) Forward(x *gotorch.Tensor[T]) (*gotorch.Tensor[T], error) {
	if m.Inplace {
		return x.MishInplace()
	}
	return x.Mish()
}

// RReLU draws a uniform slope in [lower, upper] per negative element (root
// RRelu; torch defaults 1/8, 1/3, inplace=false). Train samples per element
// and keeps them differentiable; eval fixes slope (lower+upper)/2.
type RReLU[T gotorch.DType] struct {
	Module[T]
	Lower, Upper float64
	Inplace      bool
}

// NewRReLU builds the activation (torch defaults 1/8, 1/3).
func NewRReLU[T gotorch.DType]() *RReLU[T] { return &RReLU[T]{Lower: 0.125, Upper: 1.0 / 3.0} }

// Forward applies the randomized leak; inplace in train mode is unsupported
// (the root rrelu_ kernel samples-and-discards, torch rrelu_ semantics).
func (r *RReLU[T]) Forward(x *gotorch.Tensor[T]) (*gotorch.Tensor[T], error) {
	if r.Inplace && r.Training {
		return nil, fmt.Errorf("nn: RReLU inplace is only supported in eval mode")
	}
	if r.Inplace {
		return x.RReluInplace(r.Lower, r.Upper, r.Training)
	}
	return x.RRelu(r.Lower, r.Upper, r.Training)
}

// LogSigmoid applies log σ(x) = −softplus(−x) (root LogSigmoid).
type LogSigmoid[T gotorch.DType] struct{ Module[T] }

// NewLogSigmoid builds the activation.
func NewLogSigmoid[T gotorch.DType]() *LogSigmoid[T] { return &LogSigmoid[T]{} }

// Forward computes log σ(x).
func (l *LogSigmoid[T]) Forward(x *gotorch.Tensor[T]) (*gotorch.Tensor[T], error) {
	return x.LogSigmoid()
}

// Softmax2d applies softmax over the channel dim of [N, C, H, W] (torch
// nn.Softmax2d = spatial softmax along C; root Softmax(dim=1)).
type Softmax2d[T gotorch.DType] struct{ Module[T] }

// NewSoftmax2d builds the module.
func NewSoftmax2d[T gotorch.DType]() *Softmax2d[T] { return &Softmax2d[T]{} }

// Forward computes the channel-wise softmax of the 4-D input.
func (s *Softmax2d[T]) Forward(x *gotorch.Tensor[T]) (*gotorch.Tensor[T], error) {
	if len(x.Shape()) != 4 {
		return nil, fmt.Errorf("nn: Softmax2d expects a 4-D input [N, C, H, W], got shape %v", x.Shape())
	}
	return x.Softmax(1)
}

// Identity passes x through unchanged (torch nn.Identity; Sequential
// placeholder).
type Identity[T gotorch.DType] struct{ Module[T] }

// NewIdentity builds the module.
func NewIdentity[T gotorch.DType]() *Identity[T] { return &Identity[T]{} }

// Forward returns x as-is.
func (i *Identity[T]) Forward(x *gotorch.Tensor[T]) (*gotorch.Tensor[T], error) {
	return x, nil
}

// RMSNorm applies root-mean-square normalization over the trailing
// NormalizedShape dims (torch nn.RMSNorm; root RmsNorm kernel). Affine=true
// registers a ones weight; eps nil = dtype eps (torch None).
type RMSNorm[T gotorch.DType] struct {
	Module[T]
	NormalizedShape   []int
	Eps               *float64
	ElementwiseAffine bool

	weight *gotorch.Tensor[T]
}

// NewRMSNorm builds the norm; affine registers the weight (ones) under
// "weight", affine=false leaves it nil.
func NewRMSNorm[T gotorch.DType](normalizedShape []int, eps *float64, elementwiseAffine bool) (*RMSNorm[T], error) {
	if len(normalizedShape) == 0 {
		return nil, fmt.Errorf("nn: rmsnorm normalizedShape must be non-empty")
	}
	r := &RMSNorm[T]{
		NormalizedShape:   append([]int(nil), normalizedShape...),
		Eps:               eps,
		ElementwiseAffine: elementwiseAffine,
	}
	if !elementwiseAffine {
		return r, nil
	}
	w, err := gotorch.Ones[T](normalizedShape...)
	if err != nil {
		return nil, fmt.Errorf("nn: rmsnorm weight: %w", err)
	}
	if err := w.SetRequiresGrad(true); err != nil {
		return nil, err
	}
	r.weight = w
	if err := r.Module.RegisterParameter("weight", w); err != nil {
		return nil, err
	}
	return r, nil
}

// Weight exposes the affine parameter (nil when affine=false).
func (r *RMSNorm[T]) Weight() *gotorch.Tensor[T] { return r.weight }

// Forward normalizes the last len(NormalizedShape) dims of x.
func (r *RMSNorm[T]) Forward(x *gotorch.Tensor[T]) (*gotorch.Tensor[T], error) {
	var w *gotorch.Tensor[T]
	if r.ElementwiseAffine {
		w = r.weight
	}
	return gotorch.RmsNorm(x, r.NormalizedShape, w, r.Eps)
}

// Container is the torch nn.Container base: a Sequential of one stage.
// torch defines it as Module subclass holding _modules; the Sequential is the
// only module here with that registry contract, so the thin alias reuses it.
type Container[T gotorch.DType] = Sequential[T]

// NewContainer builds the container.
func NewContainer[T gotorch.DType](stages ...Forwarder[T]) (*Container[T], error) {
	return NewSequential(stages...)
}
