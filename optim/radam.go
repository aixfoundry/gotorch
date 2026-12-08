package optim

import (
	"math"

	"github.com/aixfoundry/gotorch"
)

// radamState is the per-param RAdam state (radam.py:105-125: step, exp_avg,
// exp_avg_sq).
type radamState struct {
	Step     int
	ExpAvg   *gotorch.Tensor[float32]
	ExpAvgSq *gotorch.Tensor[float32]
}

// RAdam is Adam with variance rectification, transcribed from
// torch/optim/radam.py (_single_tensor_radam, radam.py:257-361).
type RAdam struct {
	groups []ParamGroup
	State  map[*gotorch.Tensor[float32]]radamState
}

// NewRAdam wraps params into one group, overriding the radam.py defaults
// (radam.py:36-40) with opts. It panics on invalid hyperparameters, mirroring
// PyTorch's ValueError.
func NewRAdam(params []*gotorch.Tensor[float32], opts ...GroupOption) *RAdam {
	return NewRAdamGroups(ParamGroup{}, []ParamGroup{Group(params, opts...)})
}

// NewRAdamGroups builds RAdam over several groups with distinct
// hyperparameters.
func NewRAdamGroups(defaults ParamGroup, groups []ParamGroup) *RAdam {
	base := radamDefaults().overlay(defaults)
	o := &RAdam{State: map[*gotorch.Tensor[float32]]radamState{}}
	for _, g := range groups {
		rg := base.overlay(g)
		rg.Params = g.Params
		checkRate("learning rate", rg.LR)               // radam.py:48-49
		checkRate("epsilon value", rg.Eps)              // radam.py:50-51
		checkRate("weight_decay value", rg.WeightDecay) // radam.py:56-58
		if rg.Betas[0] < 0 || rg.Betas[0] >= 1 || rg.Betas[1] < 0 || rg.Betas[1] >= 1 {
			panic("optim: betas must be in [0, 1)") // radam.py:52-55
		}
		o.groups = append(o.groups, rg)
	}
	checkGroups(o.groups)
	return o
}

// radamDefaults returns the radam.py constructor defaults (radam.py:36-40).
func radamDefaults() ParamGroup {
	return ParamGroup{LR: 1e-3, Betas: [2]float64{0.9, 0.999}, Eps: 1e-8}
}

// Groups exposes the live groups (Optimizer interface).
func (o *RAdam) Groups() []ParamGroup { return o.groups }

// Step performs one update per param and returns the closure's loss.
func (o *RAdam) Step(closure func() float64) float64 {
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
func (o *RAdam) ZeroGrad() { zeroGrad(o.groups) }

// stepParam applies one _single_tensor_radam update to p. Params without a
// grad are skipped (radam.py grad collection filters on p.grad is None).
func (o *RAdam) stepParam(p *gotorch.Tensor[float32], g ParamGroup) {
	grad := p.Grad()
	if grad == nil {
		return
	}
	param := p.Data()
	n := len(param)
	st := o.State[p]
	st.Step++ // step_t += 1 (radam.py:302)
	if st.ExpAvg == nil {
		st.ExpAvg = zerosLike(p)   // radam.py:114-116
		st.ExpAvgSq = zerosLike(p) // radam.py:117-119
	}
	o.State[p] = st

	gr := make([]float32, n)
	copy(gr, grad.Data())
	if g.Maximize {
		for i := range gr { // grad = -grad (radam.py:278)
			gr[i] = -gr[i]
		}
	}
	if g.WeightDecay != 0 {
		if g.DecoupledWD {
			// p *= 1-lr*wd (radam.py:305-306).
			f := float32(1 - g.LR*g.WeightDecay)
			for i := range param {
				param[i] *= f
			}
		} else {
			wd := float32(g.WeightDecay) // grad += wd*param (radam.py:307-308)
			for i := range gr {
				gr[i] += wd * param[i]
			}
		}
	}

	b1, b2 := float32(g.Betas[0]), float32(g.Betas[1])
	step := float64(st.Step)
	mom, sq := st.ExpAvg.Data(), st.ExpAvgSq.Data()
	for i := range gr {
		// exp_avg.lerp_(grad, 1-beta1) (radam.py:311);
		// exp_avg_sq = beta2*exp_avg_sq + (1-beta2)*g² (radam.py:312).
		mom[i] = b1*mom[i] + (1-b1)*gr[i]
		sq[i] = b2*sq[i] + (1-b2)*gr[i]*gr[i]
	}

	// bias_corrected_exp_avg = exp_avg/(1-beta1^step) (radam.py:315-319).
	bc1 := 1 - math.Pow(float64(b1), step)
	bc2 := 1 - math.Pow(float64(b2), step)
	// rho_inf = 2/(1-beta2)-1; rho_t = rho_inf - 2*step*beta2^step/bc2
	// (radam.py:322-324).
	rhoInf := 2/(1-float64(b2)) - 1
	rhoT := rhoInf - 2*step*math.Pow(float64(b2), step)/bc2

	eps := float32(g.Eps)
	for i := range param {
		// variance-rectified update if rho_t > 5, plain
		// bias-corrected momentum otherwise (radam.py:345-358).
		adj := float32(1)
		if rhoT > 5 {
			rect := math.Sqrt((rhoT - 4) * (rhoT - 2) * rhoInf /
				((rhoInf - 4) * (rhoInf - 2) * rhoT))
			adaptiveLR := math.Sqrt(bc2) / (math.Sqrt(float64(sq[i])) + float64(eps))
			adj = float32(rect * adaptiveLR)
		}
		param[i] -= float32(g.LR) * adj * mom[i] / float32(bc1)
	}
}
