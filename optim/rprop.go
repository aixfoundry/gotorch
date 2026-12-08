package optim

import (
	"fmt"

	"github.com/aixfoundry/gotorch"
)

// rpropState is the per-param Rprop state (rprop.py:95-110: step, prev,
// step_size — the per-coordinate step size starts at lr, not at 0).
type rpropState struct {
	Step     int
	Prev     *gotorch.Tensor[float32]
	StepSize *gotorch.Tensor[float32]
}

// Rprop is resilient backpropagation, transcribed from
// torch/optim/rprop.py (_single_tensor_rprop, rprop.py:239-291): each
// coordinate keeps its own step size, grown by etaplus on same-sign gradient
// steps, shrunk by etaminus on sign flips (with the step skipped and prev
// zeroed), and clamped to [step_size_min, step_size_max].
type Rprop struct {
	groups []ParamGroup
	State  map[*gotorch.Tensor[float32]]rpropState
}

// NewRprop wraps params into one group, overriding the rprop.py defaults
// (rprop.py:33-37: lr 1e-2, etas (0.5, 1.2), step_sizes (1e-6, 50)) with
// opts. It panics on invalid hyperparameters, mirroring PyTorch's ValueError.
func NewRprop(params []*gotorch.Tensor[float32], opts ...GroupOption) *Rprop {
	return NewRpropGroups(ParamGroup{}, []ParamGroup{Group(params, opts...)})
}

// NewRpropGroups builds Rprop over several groups with distinct
// hyperparameters.
func NewRpropGroups(defaults ParamGroup, groups []ParamGroup) *Rprop {
	base := rpropDefaults().overlay(defaults)
	o := &Rprop{State: map[*gotorch.Tensor[float32]]rpropState{}}
	for _, g := range groups {
		rg := base.overlay(g)
		rg.Params = g.Params
		checkRate("learning rate", rg.LR) // rprop.py:44-47
		if em, ep := rg.Etas[0], rg.Etas[1]; !(0 < em && em < 1 && 1 < ep) {
			panic(fmt.Sprintf("optim: invalid eta values: %v, %v", em, ep)) // rprop.py:48-49
		}
		o.groups = append(o.groups, rg)
	}
	checkGroups(o.groups)
	return o
}

// rpropDefaults returns the rprop.py constructor defaults (rprop.py:33-37).
func rpropDefaults() ParamGroup {
	return ParamGroup{LR: 1e-2, Etas: [2]float64{0.5, 1.2}, StepSizes: [2]float64{1e-6, 50}}
}

// Groups exposes the live groups (Optimizer interface).
func (o *Rprop) Groups() []ParamGroup { return o.groups }

// Step performs one update per param and returns the closure's loss
// (rprop.py:145-197).
func (o *Rprop) Step(closure func() float64) float64 {
	var loss float64
	if closure != nil {
		loss = closure()
	}
	for _, g := range o.groups {
		for _, p := range g.Params {
			o.stepParam(p, g)
		}
	}
	return loss
}

// ZeroGrad resets every optimized param's grad to nil (set_to_none=True).
func (o *Rprop) ZeroGrad() { zeroGrad(o.groups) }

// stepParam applies one _single_tensor_rprop update to p. Params without a
// grad are skipped. Rprop has no weight_decay term (rprop.py defaults).
func (o *Rprop) stepParam(p *gotorch.Tensor[float32], g ParamGroup) {
	grad := p.Grad()
	if grad == nil {
		return
	}
	param := p.Data()
	n := len(param)
	st := o.State[p]
	if st.Prev == nil {
		st.Prev = zerosLike(p) // state["prev"] = zeros_like(p) (rprop.py:102)
		// state["step_size"] = full_like(grad, lr) (rprop.py:106-110).
		full := make([]float32, n)
		for i := range full {
			full[i] = float32(g.LR)
		}
		st.StepSize = mustTensor(full, p.Shape())
	}
	st.Step++ // step += 1 (rprop.py:257)
	o.State[p] = st

	gr := make([]float32, n)
	copy(gr, grad.Data())
	if g.Maximize {
		for i := range gr { // grad = -grad (rprop.py:241)
			gr[i] = -gr[i]
		}
	}

	prev := st.Prev.Data()
	ss := st.StepSize.Data()
	em, ep := float32(g.Etas[0]), float32(g.Etas[1])
	smin, smax := float32(g.StepSizes[0]), float32(g.StepSizes[1])
	sgn := func(v float32) float32 {
		switch {
		case v > 0:
			return 1
		case v < 0:
			return -1
		default:
			return 0
		}
	}
	for i := range gr {
		// sign = sign(grad·prev); >0 → etaplus, <0 → etaminus, 0 → 1
		// (rprop.py:267, 274-276).
		prod := gr[i] * prev[i]
		var f float32
		switch {
		case prod > 0:
			f = ep
		case prod < 0:
			f = em
		default:
			f = 1
		}
		// step_size.mul_(sign).clamp_(min, max) (rprop.py:279).
		ss[i] = min(max(ss[i]*f, smin), smax)
		if f == em { // grad[sign == etaminus] = 0 (rprop.py:287)
			gr[i] = 0
		}
		param[i] -= sgn(gr[i]) * ss[i] // addcmul_(grad.sign(), step_size, -1) (rprop.py:290)
		prev[i] = gr[i]                // prev.copy_(grad) (rprop.py:291)
	}
}
