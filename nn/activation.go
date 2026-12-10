package nn

import (
	"fmt"
	"math"

	"github.com/aixfoundry/gotorch"
)

// Lightweight activations: thin wrappers over the root package's graph-aware
// ops (docs 04-nn.md — "轻激活直接调根包算子"). Each type embeds Module for
// composability inside Sequential.

// ReLU applies max(x, 0).
type ReLU[T gotorch.DType] struct{ Module[T] }

// NewReLU builds the activation.
func NewReLU[T gotorch.DType]() *ReLU[T] { return &ReLU[T]{} }

// Forward computes max(x,0).
func (r *ReLU[T]) Forward(x *gotorch.Tensor[T]) (*gotorch.Tensor[T], error) {
	return x.Relu()
}

// ReLU6 applies min(max(x, 0), 6) via a Custom node (no root clamp op yet).
type ReLU6[T gotorch.DType] struct{ Module[T] }

// NewReLU6 builds the activation.
func NewReLU6[T gotorch.DType]() *ReLU6[T] { return &ReLU6[T]{} }

// Forward computes min(max(x,0),6) elementwise; backward zeroes the gradient
// outside (0,6).
func (r *ReLU6[T]) Forward(x *gotorch.Tensor[T]) (*gotorch.Tensor[T], error) {
	return gotorch.Custom("nn.ReLU6", []*gotorch.Tensor[T]{x},
		func() (*gotorch.Tensor[T], error) {
			in := x.Data()
			out := make([]T, len(in))
			for i, v := range in {
				out[i] = relu6T(v)
			}
			return gotorch.New(out, x.Shape()...)
		},
		func(g, out *gotorch.Tensor[T]) ([]*gotorch.Tensor[T], error) {
			gd, od := g.Data(), out.Data()
			gx := make([]T, len(gd))
			for i := range gd {
				if gtT(od[i], zeroT[T]()) && ltT(od[i], fromF64[T](6)) {
					gx[i] = gd[i]
				}
			}
			gt, err := gotorch.New(gx, x.Shape()...)
			return []*gotorch.Tensor[T]{gt}, err
		})
}

// Tanh applies tanh(x) (root Tanh).
type Tanh[T gotorch.DType] struct{ Module[T] }

// NewTanh builds the activation.
func NewTanh[T gotorch.DType]() *Tanh[T] { return &Tanh[T]{} }

// Forward computes tanh(x).
func (a *Tanh[T]) Forward(x *gotorch.Tensor[T]) (*gotorch.Tensor[T], error) {
	return x.Tanh()
}

// GELU applies the exact (erf) GELU (root GELU).
type GELU[T gotorch.DType] struct{ Module[T] }

// NewGELU builds the activation.
func NewGELU[T gotorch.DType]() *GELU[T] { return &GELU[T]{} }

// Forward computes 0.5·x·(1+erf(x/√2)).
func (a *GELU[T]) Forward(x *gotorch.Tensor[T]) (*gotorch.Tensor[T], error) {
	return x.GELU()
}

// SiLU applies x·σ(x) as a Custom node (root Sigmoid supplies σ).
type SiLU[T gotorch.DType] struct{ Module[T] }

// NewSiLU builds the activation.
func NewSiLU[T gotorch.DType]() *SiLU[T] { return &SiLU[T]{} }

// Forward computes x·σ(x); backward = g·σ(x)·(1+x·(1−σ(x))).
func (a *SiLU[T]) Forward(x *gotorch.Tensor[T]) (*gotorch.Tensor[T], error) {
	s, err := x.Sigmoid()
	if err != nil {
		return nil, err
	}
	return x.Mul(s)
}

// Sigmoid applies 1/(1+e^-x).
type Sigmoid[T gotorch.DType] struct{ Module[T] }

// NewSigmoid builds the activation.
func NewSigmoid[T gotorch.DType]() *Sigmoid[T] { return &Sigmoid[T]{} }

// Forward computes σ(x); backward = grad·σ(x)(1-σ(x)).
func (s *Sigmoid[T]) Forward(x *gotorch.Tensor[T]) (*gotorch.Tensor[T], error) {
	return gotorch.Custom("nn.Sigmoid", []*gotorch.Tensor[T]{x},
		func() (*gotorch.Tensor[T], error) {
			in := x.Data()
			out := make([]T, len(in))
			for i, v := range in {
				out[i] = fromF64[T](1 / (1 + math.Exp(-toF64(v))))
			}
			return gotorch.New(out, x.Shape()...)
		},
		func(g, out *gotorch.Tensor[T]) ([]*gotorch.Tensor[T], error) {
			gd, od := g.Data(), out.Data()
			gx := make([]T, len(gd))
			for i := range gd {
				gx[i] = fromF64[T](toF64(gd[i]) * toF64(od[i]) * (1 - toF64(od[i])))
			}
			gt, err := gotorch.New(gx, x.Shape()...)
			return []*gotorch.Tensor[T]{gt}, err
		})
}

// Batch-11 activation / rearrange / similarity modules (torch/nn/modules/
// activation.py, pixelshuffle.py, channelshuffle.py, distance.py).
// Lightweight wrappers over the root package's graph-aware ops; PReLU keeps
// its weight as a registered parameter.

// GLU applies the gated linear unit a·σ(b) over the dim split (root GLU).
type GLU[T gotorch.DType] struct {
	Module[T]
	Dim int
}

// NewGLU builds the gate; dim defaults to -1 (torch glu).
func NewGLU[T gotorch.DType](dim int) *GLU[T] { return &GLU[T]{Dim: dim} }

// Forward computes a·σ(b) along Dim.
func (g *GLU[T]) Forward(x *gotorch.Tensor[T]) (*gotorch.Tensor[T], error) {
	return x.GLU(g.Dim)
}

// CELU applies max(0,x)+min(0,α(e^(x/α)−1)) (root CELU).
type CELU[T gotorch.DType] struct {
	Module[T]
	Alpha T
}

// NewCELU builds the activation.
func NewCELU[T gotorch.DType](alpha T) *CELU[T] { return &CELU[T]{Alpha: alpha} }

// Forward computes the CELU.
func (c *CELU[T]) Forward(x *gotorch.Tensor[T]) (*gotorch.Tensor[T], error) {
	return x.CELU(c.Alpha)
}

// Selu applies the self-normalizing scaled ELU (root Selu).
type Selu[T gotorch.DType] struct{ Module[T] }

// NewSelu builds the activation.
func NewSelu[T gotorch.DType]() *Selu[T] { return &Selu[T]{} }

// Forward computes λ·(max(0,x)+min(0,α(eˣ−1))).
func (s *Selu[T]) Forward(x *gotorch.Tensor[T]) (*gotorch.Tensor[T], error) {
	return x.Selu()
}

// Softmin applies softmax over the negated input along Dim (root Softmin).
type Softmin[T gotorch.DType] struct {
	Module[T]
	Dim int
}

// NewSoftmin builds the activation; dim defaults to -1 (torch softmin).
func NewSoftmin[T gotorch.DType](dim int) *Softmin[T] { return &Softmin[T]{Dim: dim} }

// Forward computes softmin along Dim.
func (s *Softmin[T]) Forward(x *gotorch.Tensor[T]) (*gotorch.Tensor[T], error) {
	return x.Softmin(s.Dim)
}

// Softshrink applies the soft shrinkage with the given lambd (root Softshrink).
type Softshrink[T gotorch.DType] struct {
	Module[T]
	Lambd T
}

// NewSoftshrink builds the activation.
func NewSoftshrink[T gotorch.DType](lambd T) *Softshrink[T] { return &Softshrink[T]{Lambd: lambd} }

// Forward computes the soft shrinkage.
func (s *Softshrink[T]) Forward(x *gotorch.Tensor[T]) (*gotorch.Tensor[T], error) {
	return x.Softshrink(s.Lambd)
}

// Hardshrink applies the hard shrinkage with the given lambd (root Hardshrink).
type Hardshrink[T gotorch.DType] struct {
	Module[T]
	Lambd T
}

// NewHardshrink builds the activation.
func NewHardshrink[T gotorch.DType](lambd T) *Hardshrink[T] { return &Hardshrink[T]{Lambd: lambd} }

// Forward computes the hard shrinkage.
func (h *Hardshrink[T]) Forward(x *gotorch.Tensor[T]) (*gotorch.Tensor[T], error) {
	return x.Hardshrink(h.Lambd)
}

// Threshold passes x where x > Threshold, Value otherwise (root Threshold).
type Threshold[T gotorch.DType] struct {
	Module[T]
	Threshold, Value T
}

// NewThreshold builds the activation.
func NewThreshold[T gotorch.DType](threshold, value T) *Threshold[T] {
	return &Threshold[T]{Threshold: threshold, Value: value}
}

// Forward applies the threshold.
func (t *Threshold[T]) Forward(x *gotorch.Tensor[T]) (*gotorch.Tensor[T], error) {
	return x.Threshold(t.Threshold, t.Value)
}

// PReLU is max(0,x) + w·min(0,x) (torch num_parameters=1 or C), registered
// under "weight". C > 1 时输入需 [N, C, *] 且按通道应用 a_c；C=1 为共享形。
type PReLU[T gotorch.DType] struct {
	Module[T]
	weight *gotorch.Tensor[T]
}

// NewPReLU builds the module; numParameters must be ≥ 1 (1 = shared form,
// C = channel form with weight [C], torch/nn/modules/activation.py).
func NewPReLU[T gotorch.DType](numParameters int) (*PReLU[T], error) {
	if numParameters < 1 {
		return nil, fmt.Errorf("nn: prelu numParameters %d (must be ≥ 1)", numParameters)
	}
	w, err := gotorch.Full[T](fromF64[T](0.25), numParameters) // torch default a=0.25
	if err != nil {
		return nil, err
	}
	if err := w.SetRequiresGrad(true); err != nil {
		return nil, err
	}
	p := &PReLU[T]{weight: w}
	if err := p.Module.RegisterParameter("weight", w); err != nil {
		return nil, err
	}
	return p, nil
}

// Weight exposes the [1] parameter.
func (p *PReLU[T]) Weight() *gotorch.Tensor[T] { return p.weight }

// Forward computes max(0,x)+w·min(0,x); both x and weight carry gradient.
func (p *PReLU[T]) Forward(x *gotorch.Tensor[T]) (*gotorch.Tensor[T], error) {
	return x.PReLU(p.weight)
}

// PixelShuffle rearranges [N, C·r², H, W] → [N, C, rH, rW] (root PixelShuffle).
type PixelShuffle[T gotorch.DType] struct {
	Module[T]
	UpscaleFactor int
}

// NewPixelShuffle builds the rearrange module.
func NewPixelShuffle[T gotorch.DType](upscaleFactor int) *PixelShuffle[T] {
	return &PixelShuffle[T]{UpscaleFactor: upscaleFactor}
}

// Forward rearranges the channels.
func (p *PixelShuffle[T]) Forward(x *gotorch.Tensor[T]) (*gotorch.Tensor[T], error) {
	return x.PixelShuffle(p.UpscaleFactor)
}

// PixelUnshuffle reverses PixelShuffle: [N, C, rH, rW] → [N, C·r², H, W].
type PixelUnshuffle[T gotorch.DType] struct {
	Module[T]
	DownscaleFactor int
}

// NewPixelUnshuffle builds the rearrange module.
func NewPixelUnshuffle[T gotorch.DType](downscaleFactor int) *PixelUnshuffle[T] {
	return &PixelUnshuffle[T]{DownscaleFactor: downscaleFactor}
}

// Forward undoes the channel rearrangement.
func (p *PixelUnshuffle[T]) Forward(x *gotorch.Tensor[T]) (*gotorch.Tensor[T], error) {
	return x.PixelUnshuffle(p.DownscaleFactor)
}

// ChannelShuffle splits channels into Groups groups and interleaves them.
type ChannelShuffle[T gotorch.DType] struct {
	Module[T]
	Groups int
}

// NewChannelShuffle builds the rearrange module.
func NewChannelShuffle[T gotorch.DType](groups int) *ChannelShuffle[T] {
	return &ChannelShuffle[T]{Groups: groups}
}

// Forward interleaves the channels.
func (c *ChannelShuffle[T]) Forward(x *gotorch.Tensor[T]) (*gotorch.Tensor[T], error) {
	return x.ChannelShuffle(c.Groups)
}

// CosineSimilarity computes cos(x1, x2) along Dim with the eps-clamped norms
// (torch distance.py CosineSimilarity; functional.py:5508).
type CosineSimilarity[T gotorch.DType] struct {
	Module[T]
	Dim int
	Eps T
}

// NewCosineSimilarity builds the module.
func NewCosineSimilarity[T gotorch.DType](dim int, eps T) *CosineSimilarity[T] {
	return &CosineSimilarity[T]{Dim: dim, Eps: eps}
}

// Forward returns the per-row similarity; output drops Dim.
func (c *CosineSimilarity[T]) Forward(x1, x2 *gotorch.Tensor[T]) (*gotorch.Tensor[T], error) {
	num, err := x1.Mul(x2)
	if err != nil {
		return nil, err
	}
	num, err = num.Sum(c.Dim)
	if err != nil {
		return nil, err
	}
	n1, err := x1.Norm(2, []int{c.Dim}, false)
	if err != nil {
		return nil, err
	}
	n1, err = gotorch.Custom("nn.CosineSimilarity.norm", []*gotorch.Tensor[T]{n1},
		func() (*gotorch.Tensor[T], error) { return clampMinT(n1, c.Eps) },
		func(g, _ *gotorch.Tensor[T]) ([]*gotorch.Tensor[T], error) {
			// d clamp(u,eps)/du = u > eps ? 1 : 0 (torch keeps the clamp grad mask)
			gd, nd := g.Data(), n1.Data()
			gx := make([]T, len(gd))
			for i := range gd {
				if gtT(nd[i], c.Eps) {
					gx[i] = gd[i]
				}
			}
			gt, err := gotorch.New(gx, n1.Shape()...)
			return []*gotorch.Tensor[T]{gt}, err
		})
	if err != nil {
		return nil, err
	}
	n2, err := x2.Norm(2, []int{c.Dim}, false)
	if err != nil {
		return nil, err
	}
	n2, err = gotorch.Custom("nn.CosineSimilarity.norm2", []*gotorch.Tensor[T]{n2},
		func() (*gotorch.Tensor[T], error) { return clampMinT(n2, c.Eps) },
		func(g, _ *gotorch.Tensor[T]) ([]*gotorch.Tensor[T], error) {
			gd, nd := g.Data(), n2.Data()
			gx := make([]T, len(gd))
			for i := range gd {
				if gtT(nd[i], c.Eps) {
					gx[i] = gd[i]
				}
			}
			gt, err := gotorch.New(gx, n2.Shape()...)
			return []*gotorch.Tensor[T]{gt}, err
		})
	if err != nil {
		return nil, err
	}
	den, err := n1.Mul(n2)
	if err != nil {
		return nil, err
	}
	return num.Div(den)
}

// clampMinT elementwise max(t, m) as a plain tensor helper.
func clampMinT[T gotorch.DType](t *gotorch.Tensor[T], m T) (*gotorch.Tensor[T], error) {
	td := t.Data()
	out := make([]T, len(td))
	for i, v := range td {
		out[i] = maxT(v, m)
	}
	return gotorch.New(out, t.Shape()...)
}

// PairwiseDistance computes the p-norm ‖x1−x2+eps‖ over the last dim
// (torch distance.py PairwiseDistance; functional.py:5471, p supported by
// the root Norm: 1, 2 and +Inf).
type PairwiseDistance[T gotorch.DType] struct {
	Module[T]
	P float64
}

// NewPairwiseDistance builds the module.
func NewPairwiseDistance[T gotorch.DType](p float64) *PairwiseDistance[T] {
	return &PairwiseDistance[T]{P: p}
}

// Forward returns ‖x1−x2‖_p per row pair.
func (d *PairwiseDistance[T]) Forward(x1, x2 *gotorch.Tensor[T]) (*gotorch.Tensor[T], error) {
	diff, err := x1.Sub(x2)
	if err != nil {
		return nil, err
	}
	last := len(diff.Shape()) - 1
	return diff.Norm(d.P, []int{last}, false)
}

// relu6T computes min(max(v,0),6) for any numeric T.
func relu6T[T gotorch.DType](v T) T {
	switch x := any(v).(type) {
	case float32:
		return any(min(max(x, 0), 6)).(T)
	case float64:
		return any(min(max(x, 0), 6)).(T)
	case int64:
		return any(min(max(x, 0), 6)).(T)
	default:
		return v
	}
}

// maxT is the numeric max over any numeric T (NaN-free like float32 max in
// the original code; bool is not meaningful and returns m).
func maxT[T gotorch.DType](a, b T) T {
	switch x := any(a).(type) {
	case float32:
		return any(max(x, any(b).(float32))).(T)
	case float64:
		return any(max(x, any(b).(float64))).(T)
	case int64:
		return any(max(x, any(b).(int64))).(T)
	default:
		return b
	}
}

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
