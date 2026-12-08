package optim

import (
	"math"

	"github.com/aixfoundry/gotorch"
)

// asgdState is the per-param ASGD state (asgd.py:104-122: step, eta, mu, ax).
type asgdState struct {
	Step int
	Eta  float64 // scalar copy of torch's 0-dim eta tensor
	Mu   float64 // scalar copy of torch's 0-dim mu tensor
	Ax   *gotorch.Tensor[float32]
}

// ASGD is averaged stochastic gradient descent, transcribed from
// torch/optim/asgd.py (_single_tensor_asgd, asgd.py:202-280).
type ASGD struct {
	groups []ParamGroup
	State  map[*gotorch.Tensor[float32]]asgdState
}

// NewASGD wraps params into one group, overriding the asgd.py defaults
// (asgd.py:34-38) with opts. It panics on invalid hyperparameters, mirroring
// PyTorch's ValueError.
func NewASGD(params []*gotorch.Tensor[float32], opts ...GroupOption) *ASGD {
	return NewASGDGroups(ParamGroup{}, []ParamGroup{Group(params, opts...)})
}

// NewASGDGroups builds ASGD over several groups with distinct hyperparameters.
func NewASGDGroups(defaults ParamGroup, groups []ParamGroup) *ASGD {
	base := asgdDefaults().overlay(defaults)
	o := &ASGD{State: map[*gotorch.Tensor[float32]]asgdState{}}
	for _, g := range groups {
		rg := base.overlay(g)
		rg.Params = g.Params
		checkRate("learning rate", rg.LR)               // asgd.py:46-47
		checkRate("lambd value", rg.Lambd)              // asgd.py:48-49
		checkRate("alpha value", rg.Alpha)              // asgd.py:50-51
		checkRate("weight_decay value", rg.WeightDecay) // asgd.py:52-53
		o.groups = append(o.groups, rg)
	}
	checkGroups(o.groups)
	return o
}

// asgdDefaults returns the asgd.py constructor defaults (asgd.py:34-38).
func asgdDefaults() ParamGroup {
	return ParamGroup{LR: 1e-2, Lambd: 1e-4, Alpha: 0.75, T0: 1e6}
}

// Groups exposes the live groups (Optimizer interface).
func (o *ASGD) Groups() []ParamGroup { return o.groups }

// Step performs one update per param and returns the closure's loss.
func (o *ASGD) Step(closure func() float64) float64 {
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
func (o *ASGD) ZeroGrad() { zeroGrad(o.groups) }

// stepParam applies one _single_tensor_asgd update to p. Params without a
// grad are skipped (asgd.py:95).
func (o *ASGD) stepParam(p *gotorch.Tensor[float32], g ParamGroup) {
	grad := p.Grad()
	if grad == nil {
		return
	}
	param := p.Data()
	n := len(param)
	st := o.State[p]
	if st.Ax == nil {
		// state init: eta = lr, mu = 1, ax = 0 (asgd.py:105-122).
		st.Eta = g.LR
		st.Mu = 1
		st.Ax = zerosLike(p)
	}
	st.Step++ // step_t += 1 (asgd.py:252)
	o.State[p] = st

	gr := make([]float32, n)
	copy(gr, grad.Data())
	if g.Maximize {
		for i := range gr { // grad = -grad (asgd.py:244)
			gr[i] = -gr[i]
		}
	}
	if g.WeightDecay != 0 {
		wd := float32(g.WeightDecay) // grad += wd*param (asgd.py:253-254)
		for i := range gr {
			gr[i] += wd * param[i]
		}
	}

	// eta is the lr for this step: p *= 1-lambd*eta; p -= eta*grad
	// (asgd.py:261-263).
	eta := float32(st.Eta)
	lambd := float32(g.Lambd)
	for i := range param {
		param[i] *= 1 - lambd*eta
		param[i] -= eta * gr[i]
	}
	// averaging: ax += mu*(param-ax); mu==1 short-circuits to ax = param
	// (asgd.py:65-68).
	ax := st.Ax.Data()
	if st.Mu == 1 {
		copy(ax, param)
	} else {
		mu := float32(st.Mu)
		for i := range ax {
			ax[i] += mu * (param[i] - ax[i])
		}
	}
	// new_eta = lr / (1+lambd*lr*step)^alpha (asgd.py:275-277);
	// new_mu = 1/max(1, step-t0) (asgd.py:277-279).
	st.Eta = g.LR / math.Pow(1+g.Lambd*g.LR*float64(st.Step), g.Alpha)
	st.Mu = 1 / math.Max(1, float64(st.Step)-g.T0)
	o.State[p] = st
}
