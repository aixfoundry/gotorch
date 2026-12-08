package optim

import (
	"math"

	"github.com/aixfoundry/gotorch"
)

// adamaxState is the per-param Adamax state (adamax.py:105-114: step,
// exp_avg, exp_inf).
type adamaxState struct {
	Step   int
	ExpAvg *gotorch.Tensor[float32]
	ExpInf *gotorch.Tensor[float32]
}

// Adamax is Adam with the infinity norm, transcribed from
// torch/optim/adamax.py (_single_tensor_adamax, adamax.py:227-305).
type Adamax struct {
	groups []ParamGroup
	State  map[*gotorch.Tensor[float32]]adamaxState
}

// NewAdamax wraps params into one group, overriding the adamax.py defaults
// (adamax.py:34-37) with opts. It panics on invalid hyperparameters,
// mirroring PyTorch's ValueError.
func NewAdamax(params []*gotorch.Tensor[float32], opts ...GroupOption) *Adamax {
	return NewAdamaxGroups(ParamGroup{}, []ParamGroup{Group(params, opts...)})
}

// NewAdamaxGroups builds Adamax over several groups with distinct
// hyperparameters.
func NewAdamaxGroups(defaults ParamGroup, groups []ParamGroup) *Adamax {
	base := adamaxDefaults().overlay(defaults)
	o := &Adamax{State: map[*gotorch.Tensor[float32]]adamaxState{}}
	for _, g := range groups {
		rg := base.overlay(g)
		rg.Params = g.Params
		checkRate("learning rate", rg.LR)               // adamax.py:46-47
		checkRate("epsilon value", rg.Eps)              // adamax.py:48-49
		checkRate("weight_decay value", rg.WeightDecay) // adamax.py:54-55
		if rg.Betas[0] < 0 || rg.Betas[0] >= 1 || rg.Betas[1] < 0 || rg.Betas[1] >= 1 {
			panic("optim: betas must be in [0, 1)") // adamax.py:50-53
		}
		o.groups = append(o.groups, rg)
	}
	checkGroups(o.groups)
	return o
}

// adamaxDefaults returns the adamax.py constructor defaults
// (adamax.py:34-37).
func adamaxDefaults() ParamGroup {
	return ParamGroup{LR: 2e-3, Betas: [2]float64{0.9, 0.999}, Eps: 1e-8}
}

// Groups exposes the live groups (Optimizer interface).
func (o *Adamax) Groups() []ParamGroup { return o.groups }

// Step performs one update per param and returns the closure's loss
// (adamax.py step).
func (o *Adamax) Step(closure func() float64) float64 {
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
func (o *Adamax) ZeroGrad() { zeroGrad(o.groups) }

// stepParam applies one _single_tensor_adamax update to p. Params without a
// grad are skipped (adamax.py:93-94).
func (o *Adamax) stepParam(p *gotorch.Tensor[float32], g ParamGroup) {
	grad := p.Grad()
	if grad == nil {
		return
	}
	param := p.Data()
	n := len(param)
	st := o.State[p]
	st.Step++ // step_t += 1 (adamax.py:264)
	if st.ExpAvg == nil {
		st.ExpAvg = zerosLike(p) // adamax.py:110-112
		st.ExpInf = zerosLike(p) // adamax.py:113-114
	}
	o.State[p] = st

	gr := make([]float32, n)
	copy(gr, grad.Data())
	if g.Maximize {
		for i := range gr { // grad = -grad (adamax.py:246)
			gr[i] = -gr[i]
		}
	}
	if g.WeightDecay != 0 {
		wd := float32(g.WeightDecay) // grad += wd*param (adamax.py:267-268)
		for i := range gr {
			gr[i] += wd * param[i]
		}
	}

	b1, b2 := float32(g.Betas[0]), float32(g.Betas[1])
	mom, inf := st.ExpAvg.Data(), st.ExpInf.Data()
	for i := range gr {
		// exp_avg.lerp_(grad, 1-beta1) (adamax.py:278);
		// exp_inf = max(beta2*exp_inf, |grad|+eps) (adamax.py:280-283).
		mom[i] = b1*mom[i] + (1-b1)*gr[i]
		abs := gr[i]
		if abs < 0 {
			abs = -abs
		}
		abs += float32(g.Eps)
		v := b2 * inf[i]
		if abs > v {
			v = abs
		}
		inf[i] = v
	}
	// bias_correction = 1-beta1^step; clr = lr/bias_correction
	// (adamax.py:301-302); p -= clr*exp_avg/exp_inf (adamax.py:304).
	bc := 1 - math.Pow(float64(b1), float64(st.Step))
	clr := float32(g.LR / bc)
	for i := range param {
		param[i] -= clr * mom[i] / inf[i]
	}
}
