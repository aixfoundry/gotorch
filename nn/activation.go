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
