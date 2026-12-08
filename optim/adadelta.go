package optim

import (
	"math"

	"github.com/aixfoundry/gotorch"
)

// adadeltaState is the per-param Adadelta state (adadelta.py:108-120: step,
// square_avg, acc_delta).
type adadeltaState struct {
	Step      int
	SquareAvg *gotorch.Tensor[float32]
	AccDelta  *gotorch.Tensor[float32]
}

// Adadelta is the Adadelta algorithm, transcribed from
// torch/optim/adadelta.py (_single_tensor_adadelta, adadelta.py:246-303).
type Adadelta struct {
	groups []ParamGroup
	State  map[*gotorch.Tensor[float32]]adadeltaState
}

// NewAdadelta wraps params into one group, overriding the adadelta.py defaults
// (adadelta.py:33-36) with opts. It panics on invalid hyperparameters,
// mirroring PyTorch's ValueError.
func NewAdadelta(params []*gotorch.Tensor[float32], opts ...GroupOption) *Adadelta {
	return NewAdadeltaGroups(ParamGroup{}, []ParamGroup{Group(params, opts...)})
}

// NewAdadeltaGroups builds Adadelta over several groups with distinct
// hyperparameters.
func NewAdadeltaGroups(defaults ParamGroup, groups []ParamGroup) *Adadelta {
	base := adadeltaDefaults().overlay(defaults)
	o := &Adadelta{State: map[*gotorch.Tensor[float32]]adadeltaState{}}
	for _, g := range groups {
		rg := base.overlay(g)
		rg.Params = g.Params
		checkRate("learning rate", rg.LR)               // adadelta.py:45-46
		checkRate("epsilon value", rg.Eps)              // adadelta.py:49-50
		checkRate("weight_decay value", rg.WeightDecay) // adadelta.py:51-52
		if rg.Rho < 0 || rg.Rho > 1 {                   // adadelta.py:47-48
			panic("optim: invalid rho value")
		}
		o.groups = append(o.groups, rg)
	}
	checkGroups(o.groups)
	return o
}

// adadeltaDefaults returns the adadelta.py constructor defaults
// (adadelta.py:33-36).
func adadeltaDefaults() ParamGroup {
	return ParamGroup{LR: 1.0, Rho: 0.9, Eps: 1e-6}
}

// Groups exposes the live groups (Optimizer interface).
func (o *Adadelta) Groups() []ParamGroup { return o.groups }

// Step performs one update per param and returns the closure's loss
// (adadelta.py step delegates to _single_tensor_adadelta).
func (o *Adadelta) Step(closure func() float64) float64 {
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
func (o *Adadelta) ZeroGrad() { zeroGrad(o.groups) }

// stepParam applies one _single_tensor_adadelta update to p. Params without a
// grad are skipped (adadelta.py:97-98).
func (o *Adadelta) stepParam(p *gotorch.Tensor[float32], g ParamGroup) {
	grad := p.Grad()
	if grad == nil {
		return
	}
	param := p.Data()
	n := len(param)
	st := o.State[p]
	if st.SquareAvg == nil {
		st.SquareAvg = zerosLike(p) // adadelta.py:115-117
		st.AccDelta = zerosLike(p)  // adadelta.py:118-120
	}
	st.Step++ // adadelta.py:282
	o.State[p] = st

	gr := make([]float32, n)
	copy(gr, grad.Data())
	if g.Maximize {
		for i := range gr { // grad = -grad (adadelta.py:283)
			gr[i] = -gr[i]
		}
	}
	if g.WeightDecay != 0 {
		wd := float32(g.WeightDecay) // grad += wd*param (adadelta.py:285-286)
		for i := range gr {
			gr[i] += wd * param[i]
		}
	}

	rho, iRho := float32(g.Rho), float32(1-g.Rho)
	eps := float32(g.Eps)
	sq, acc := st.SquareAvg.Data(), st.AccDelta.Data()
	for i := range param {
		// square_avg = rho*square_avg + (1-rho)*g² (adadelta.py:293);
		// std = sqrt(square_avg + eps); delta = sqrt(acc_delta + eps)
		// (adadelta.py:294-295 — note eps is inside both sqrts, torch
		// add(eps).sqrt_()); delta /= std; delta *= grad (adadelta.py:298);
		// acc_delta = rho*acc_delta + (1-rho)*delta² (adadelta.py:299);
		// p -= lr*delta (adadelta.py:303).
		sq[i] = rho*sq[i] + iRho*gr[i]*gr[i]
		std := float32(math.Sqrt(float64(sq[i] + eps)))
		delta := float32(math.Sqrt(float64(acc[i]+eps))) / std * gr[i]
		acc[i] = rho*acc[i] + iRho*delta*delta
		param[i] -= float32(g.LR) * delta
	}
}
