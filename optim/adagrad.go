package optim

import (
	"math"

	"github.com/aixfoundry/gotorch"
)

// adagradState is the per-param Adagrad state (adagrad.py:83-99: step, sum).
// The sum starts at initial_accumulator_value, not 0.
type adagradState struct {
	Step int
	Sum  *gotorch.Tensor[float32]
}

// Adagrad is adaptive subgradient descent, transcribed from
// torch/optim/adagrad.py (_single_tensor_adagrad, adagrad.py:364-430).
type Adagrad struct {
	groups []ParamGroup
	State  map[*gotorch.Tensor[float32]]adagradState
}

// NewAdagrad wraps params into one group, overriding the adagrad.py defaults
// (adagrad.py:33-37) with opts. It panics on invalid hyperparameters,
// mirroring PyTorch's ValueError.
func NewAdagrad(params []*gotorch.Tensor[float32], opts ...GroupOption) *Adagrad {
	return NewAdagradGroups(ParamGroup{}, []ParamGroup{Group(params, opts...)})
}

// NewAdagradGroups builds Adagrad over several groups with distinct
// hyperparameters.
func NewAdagradGroups(defaults ParamGroup, groups []ParamGroup) *Adagrad {
	base := adagradDefaults().overlay(defaults)
	o := &Adagrad{State: map[*gotorch.Tensor[float32]]adagradState{}}
	for _, g := range groups {
		rg := base.overlay(g)
		rg.Params = g.Params
		checkRate("learning rate", rg.LR)                             // adagrad.py:46-47
		checkRate("lr_decay value", rg.LRDecay)                       // adagrad.py:48-49
		checkRate("weight_decay value", rg.WeightDecay)               // adagrad.py:50-51
		checkRate("initial_accumulator_value value", rg.InitialAccum) // adagrad.py:52-55
		checkRate("epsilon value", rg.Eps)                            // adagrad.py:56-57
		o.groups = append(o.groups, rg)
	}
	checkGroups(o.groups)
	return o
}

// adagradDefaults returns the adagrad.py constructor defaults (adagrad.py:33-37).
func adagradDefaults() ParamGroup {
	return ParamGroup{LR: 1e-2, Eps: 1e-10}
}

// Groups exposes the live groups (Optimizer interface).
func (o *Adagrad) Groups() []ParamGroup { return o.groups }

// Step performs one update per param and returns the closure's loss
// (adagrad.py:197-202).
func (o *Adagrad) Step(closure func() float64) float64 {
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
func (o *Adagrad) ZeroGrad() { zeroGrad(o.groups) }

// stepParam applies one _single_tensor_adagrad update to p. Params without a
// grad are skipped (adagrad.py:146).
func (o *Adagrad) stepParam(p *gotorch.Tensor[float32], g ParamGroup) {
	grad := p.Grad()
	if grad == nil {
		return
	}
	param := p.Data()
	n := len(param)
	st := o.State[p]
	if st.Sum == nil {
		// state["sum"] = full_like(p, initial_accumulator_value)
		// (adagrad.py:92-99, 173-183).
		sum, err := gotorch.Full[float32](float32(g.InitialAccum), p.Shape()...)
		if err != nil {
			panic("optim: " + err.Error())
		}
		st.Sum = sum
	}
	st.Step++ // step_t += 1 (adagrad.py:391)
	o.State[p] = st

	gr := make([]float32, n)
	copy(gr, grad.Data())
	if g.Maximize {
		for i := range gr { // grad = -grad (adagrad.py:393)
			gr[i] = -gr[i]
		}
	}
	if g.WeightDecay != 0 {
		wd := float32(g.WeightDecay) // grad += wd*param (adagrad.py:400)
		for i := range gr {
			gr[i] += wd * param[i]
		}
	}
	// clr = lr / (1 + (step-1)*lr_decay) (adagrad.py:402).
	clr := float32(g.LR / (1 + float64(st.Step-1)*g.LRDecay))

	sum := st.Sum.Data()
	for i := range param {
		// state_sum += g² (adagrad.py:422); std = sqrt(state_sum)+eps
		// (adagrad.py:426); p -= clr*g/std (adagrad.py:427).
		sum[i] += gr[i] * gr[i]
		param[i] -= clr * gr[i] / (float32(math.Sqrt(float64(sum[i]))) + float32(g.Eps))
	}
}
