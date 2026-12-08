package nn

import (
	"fmt"

	"github.com/aixfoundry/gotorch"
)

// Batch-11 activation / rearrange / similarity modules (torch/nn/modules/
// activation.py, pixelshuffle.py, channelshuffle.py, distance.py).
// Lightweight wrappers over the root package's graph-aware ops; PReLU keeps
// its weight as a registered parameter.

// GLU applies the gated linear unit a·σ(b) over the dim split (root GLU).
type GLU struct {
	Module
	Dim int
}

// NewGLU builds the gate; dim defaults to -1 (torch glu).
func NewGLU(dim int) *GLU { return &GLU{Dim: dim} }

// Forward computes a·σ(b) along Dim.
func (g *GLU) Forward(x *gotorch.Tensor[float32]) (*gotorch.Tensor[float32], error) {
	return x.GLU(g.Dim)
}

// CELU applies max(0,x)+min(0,α(e^(x/α)−1)) (root CELU).
type CELU struct {
	Module
	Alpha float32
}

// NewCELU builds the activation.
func NewCELU(alpha float32) *CELU { return &CELU{Alpha: alpha} }

// Forward computes the CELU.
func (c *CELU) Forward(x *gotorch.Tensor[float32]) (*gotorch.Tensor[float32], error) {
	return x.CELU(c.Alpha)
}

// Softshrink applies the soft shrinkage with the given lambd (root Softshrink).
type Softshrink struct {
	Module
	Lambd float32
}

// NewSoftshrink builds the activation.
func NewSoftshrink(lambd float32) *Softshrink { return &Softshrink{Lambd: lambd} }

// Forward computes the soft shrinkage.
func (s *Softshrink) Forward(x *gotorch.Tensor[float32]) (*gotorch.Tensor[float32], error) {
	return x.Softshrink(s.Lambd)
}

// Hardshrink applies the hard shrinkage with the given lambd (root Hardshrink).
type Hardshrink struct {
	Module
	Lambd float32
}

// NewHardshrink builds the activation.
func NewHardshrink(lambd float32) *Hardshrink { return &Hardshrink{Lambd: lambd} }

// Forward computes the hard shrinkage.
func (h *Hardshrink) Forward(x *gotorch.Tensor[float32]) (*gotorch.Tensor[float32], error) {
	return x.Hardshrink(h.Lambd)
}

// Threshold passes x where x > Threshold, Value otherwise (root Threshold).
type Threshold struct {
	Module
	Threshold, Value float32
}

// NewThreshold builds the activation.
func NewThreshold(threshold, value float32) *Threshold {
	return &Threshold{Threshold: threshold, Value: value}
}

// Forward applies the threshold.
func (t *Threshold) Forward(x *gotorch.Tensor[float32]) (*gotorch.Tensor[float32], error) {
	return x.Threshold(t.Threshold, t.Value)
}

// PReLU is max(0,x) + w·min(0,x) with one shared learnable weight
// (torch num_parameters=1), registered under "weight".
type PReLU struct {
	Module
	weight *gotorch.Tensor[float32]
}

// NewPReLU builds the module; numParameters must be 1 (single shared form).
func NewPReLU(numParameters int) (*PReLU, error) {
	if numParameters != 1 {
		return nil, fmt.Errorf("nn: prelu numParameters %d (only the single shared form, 1, is supported)", numParameters)
	}
	w, err := gotorch.New([]float32{0.25}, 1) // torch default a=0.25
	if err != nil {
		return nil, err
	}
	if err := w.SetRequiresGrad(true); err != nil {
		return nil, err
	}
	p := &PReLU{weight: w}
	if err := p.Module.RegisterParameter("weight", w); err != nil {
		return nil, err
	}
	return p, nil
}

// Weight exposes the [1] parameter.
func (p *PReLU) Weight() *gotorch.Tensor[float32] { return p.weight }

// Forward computes max(0,x)+w·min(0,x); both x and weight carry gradient.
func (p *PReLU) Forward(x *gotorch.Tensor[float32]) (*gotorch.Tensor[float32], error) {
	return x.PReLU(p.weight)
}

// PixelShuffle rearranges [N, C·r², H, W] → [N, C, rH, rW] (root PixelShuffle).
type PixelShuffle struct {
	Module
	UpscaleFactor int
}

// NewPixelShuffle builds the rearrange module.
func NewPixelShuffle(upscaleFactor int) *PixelShuffle {
	return &PixelShuffle{UpscaleFactor: upscaleFactor}
}

// Forward rearranges the channels.
func (p *PixelShuffle) Forward(x *gotorch.Tensor[float32]) (*gotorch.Tensor[float32], error) {
	return x.PixelShuffle(p.UpscaleFactor)
}

// PixelUnshuffle reverses PixelShuffle: [N, C, rH, rW] → [N, C·r², H, W].
type PixelUnshuffle struct {
	Module
	DownscaleFactor int
}

// NewPixelUnshuffle builds the rearrange module.
func NewPixelUnshuffle(downscaleFactor int) *PixelUnshuffle {
	return &PixelUnshuffle{DownscaleFactor: downscaleFactor}
}

// Forward undoes the channel rearrangement.
func (p *PixelUnshuffle) Forward(x *gotorch.Tensor[float32]) (*gotorch.Tensor[float32], error) {
	return x.PixelUnshuffle(p.DownscaleFactor)
}

// ChannelShuffle splits channels into Groups groups and interleaves them.
type ChannelShuffle struct {
	Module
	Groups int
}

// NewChannelShuffle builds the rearrange module.
func NewChannelShuffle(groups int) *ChannelShuffle {
	return &ChannelShuffle{Groups: groups}
}

// Forward interleaves the channels.
func (c *ChannelShuffle) Forward(x *gotorch.Tensor[float32]) (*gotorch.Tensor[float32], error) {
	return x.ChannelShuffle(c.Groups)
}

// CosineSimilarity computes cos(x1, x2) along Dim with the eps-clamped norms
// (torch distance.py CosineSimilarity; functional.py:5508).
type CosineSimilarity struct {
	Module
	Dim int
	Eps float32
}

// NewCosineSimilarity builds the module.
func NewCosineSimilarity(dim int, eps float32) *CosineSimilarity {
	return &CosineSimilarity{Dim: dim, Eps: eps}
}

// Forward returns the per-row similarity; output drops Dim.
func (c *CosineSimilarity) Forward(x1, x2 *gotorch.Tensor[float32]) (*gotorch.Tensor[float32], error) {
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
	n1, err = gotorch.Custom("nn.CosineSimilarity.norm", []*gotorch.Tensor[float32]{n1},
		func() (*gotorch.Tensor[float32], error) { return clampMinT(n1, c.Eps) },
		func(g, _ *gotorch.Tensor[float32]) ([]*gotorch.Tensor[float32], error) {
			// d clamp(u,eps)/du = u > eps ? 1 : 0 (torch keeps the clamp grad mask)
			gd, nd := g.Data(), n1.Data()
			gx := make([]float32, len(gd))
			for i := range gd {
				if nd[i] > c.Eps {
					gx[i] = gd[i]
				}
			}
			gt, err := gotorch.New(gx, n1.Shape()...)
			return []*gotorch.Tensor[float32]{gt}, err
		})
	if err != nil {
		return nil, err
	}
	n2, err := x2.Norm(2, []int{c.Dim}, false)
	if err != nil {
		return nil, err
	}
	n2, err = gotorch.Custom("nn.CosineSimilarity.norm2", []*gotorch.Tensor[float32]{n2},
		func() (*gotorch.Tensor[float32], error) { return clampMinT(n2, c.Eps) },
		func(g, _ *gotorch.Tensor[float32]) ([]*gotorch.Tensor[float32], error) {
			gd, nd := g.Data(), n2.Data()
			gx := make([]float32, len(gd))
			for i := range gd {
				if nd[i] > c.Eps {
					gx[i] = gd[i]
				}
			}
			gt, err := gotorch.New(gx, n2.Shape()...)
			return []*gotorch.Tensor[float32]{gt}, err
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
func clampMinT(t *gotorch.Tensor[float32], m float32) (*gotorch.Tensor[float32], error) {
	td := t.Data()
	out := make([]float32, len(td))
	for i, v := range td {
		out[i] = max(v, m)
	}
	return gotorch.New(out, t.Shape()...)
}

// PairwiseDistance computes the p-norm ‖x1−x2+eps‖ over the last dim
// (torch distance.py PairwiseDistance; functional.py:5471, p supported by
// the root Norm: 1, 2 and +Inf).
type PairwiseDistance struct {
	Module
	P float64
}

// NewPairwiseDistance builds the module.
func NewPairwiseDistance(p float64) *PairwiseDistance { return &PairwiseDistance{P: p} }

// Forward returns ‖x1−x2‖_p per row pair.
func (d *PairwiseDistance) Forward(x1, x2 *gotorch.Tensor[float32]) (*gotorch.Tensor[float32], error) {
	diff, err := x1.Sub(x2)
	if err != nil {
		return nil, err
	}
	last := len(diff.Shape()) - 1
	return diff.Norm(d.P, []int{last}, false)
}
