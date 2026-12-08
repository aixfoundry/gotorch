package optim

import (
	"math"

	"github.com/aixfoundry/gotorch"
)

// adamState is the per-param Adam state (adam.py state: step, exp_avg,
// exp_avg_sq, plus max_exp_avg_sq under AMSGrad). Step is an int because the
// tensor step counter only exists for device compatibility.
type adamState struct {
	Step        int
	ExpAvg      *gotorch.Tensor[float32]
	ExpAvgSq    *gotorch.Tensor[float32]
	MaxExpAvgSq *gotorch.Tensor[float32] // AMSGrad only, nil otherwise
}

// Adam is Adam (adam.py). AdamW reuses it with decoupled weight decay.
type Adam struct {
	groups []ParamGroup
	State  map[*gotorch.Tensor[float32]]adamState
	// decoupled selects AdamW's weight decay (adam.py:418-429).
	decoupled bool
}

// AdamW is AdamW: decoupled weight decay that does not enter the moments
// (adamw.py:20-49 constructs Adam with decoupled_weight_decay=True).
type AdamW struct{ *Adam }

// NewAdam wraps params into one group with Adam defaults (adam.py:55-68).
// It panics on invalid hyperparameters, mirroring PyTorch's ValueError.
func NewAdam(params []*gotorch.Tensor[float32], opts ...GroupOption) *Adam {
	return NewAdamGroups(ParamGroup{}, []ParamGroup{Group(params, opts...)})
}

// NewAdamGroups builds Adam over several groups with distinct hyperparameters.
func NewAdamGroups(defaults ParamGroup, groups []ParamGroup) *Adam {
	return newAdam(defaults, groups, false)
}

// NewAdamW wraps params into one group with AdamW defaults (weight_decay 1e-2,
// adamw.py:27).
func NewAdamW(params []*gotorch.Tensor[float32], opts ...GroupOption) *AdamW {
	return NewAdamWGroups(ParamGroup{}, []ParamGroup{Group(params, opts...)})
}

// NewAdamWGroups builds AdamW over several groups with distinct
// hyperparameters.
func NewAdamWGroups(defaults ParamGroup, groups []ParamGroup) *AdamW {
	return &AdamW{newAdam(defaults, groups, true)}
}

func newAdam(defaults ParamGroup, groups []ParamGroup, decoupled bool) *Adam {
	base := adamDefaults()
	if decoupled {
		base.WeightDecay = 1e-2 // AdamW default (adamw.py:27)
	}
	base = base.overlay(defaults)
	o := &Adam{State: map[*gotorch.Tensor[float32]]adamState{}, decoupled: decoupled}
	for _, g := range groups {
		rg := base.overlay(g)
		rg.Params = g.Params
		checkRate("learning rate", rg.LR)
		checkRate("epsilon value", rg.Eps)
		checkRate("weight_decay value", rg.WeightDecay)
		if rg.Betas[0] < 0 || rg.Betas[0] >= 1 || rg.Betas[1] < 0 || rg.Betas[1] >= 1 {
			panic("optim: betas must be in [0, 1)")
		}
		o.groups = append(o.groups, rg)
	}
	checkGroups(o.groups)
	return o
}

// adamDefaults returns the adam.py constructor defaults (adam.py:57-61).
func adamDefaults() ParamGroup {
	return ParamGroup{LR: 1e-3, Betas: [2]float64{0.9, 0.999}, Eps: 1e-8}
}

// Groups exposes the live groups (Optimizer interface).
func (o *Adam) Groups() []ParamGroup { return o.groups }

// Step performs one update per param and returns the closure's loss, or 0 when
// closure is nil (adam.py:216-228).
func (o *Adam) Step(closure func() float64) float64 {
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
func (o *Adam) ZeroGrad() { zeroGrad(o.groups) }

// stepParam applies one _single_tensor_adam update to p. Params without a grad
// are skipped (p.grad is None filters them out, adam.py:151-152).
func (o *Adam) stepParam(p *gotorch.Tensor[float32], g ParamGroup) {
	grad := p.Grad()
	if grad == nil {
		return
	}
	param := p.Data()
	n := len(param)
	st := o.State[p]
	st.Step++ // step_t += 1 (adam.py:415)
	if st.ExpAvg == nil {
		st.ExpAvg, st.ExpAvgSq = zerosLike(p), zerosLike(p)
		if g.Amsgrad {
			st.MaxExpAvgSq = zerosLike(p)
		}
	}
	o.State[p] = st

	gr := make([]float32, n)
	copy(gr, grad.Data())
	if g.Maximize {
		for i := range gr { // grad = -grad (adam.py:398)
			gr[i] = -gr[i]
		}
	}
	if g.WeightDecay != 0 {
		if o.decoupled {
			// p -= lr*wd*p before the moment update (adam.py:419-420).
			f := float32(1 - g.LR*g.WeightDecay)
			for i := range param {
				param[i] *= f
			}
		} else {
			// Coupled L2: g += wd*p (adam.py:427-429).
			wd := float32(g.WeightDecay)
			for i := range gr {
				gr[i] += wd * param[i]
			}
		}
	}

	b1, b2 := float32(g.Betas[0]), float32(g.Betas[1])
	mom, sq := st.ExpAvg.Data(), st.ExpAvgSq.Data()
	for i := range gr {
		// exp_avg = b1*exp_avg + (1-b1)*g (adam.py:457);
		// exp_avg_sq = b2*exp_avg_sq + (1-b2)*g² (adam.py:476).
		mom[i] = b1*mom[i] + (1-b1)*gr[i]
		sq[i] = b2*sq[i] + (1-b2)*gr[i]*gr[i]
	}

	// Bias correction from the int step (adam.py:529-536).
	bc1 := 1 - math.Pow(float64(b1), float64(st.Step))
	bc2 := 1 - math.Pow(float64(b2), float64(st.Step))
	stepSize := float32(g.LR / bc1)
	invSqrtBC2 := float32(1 / math.Sqrt(bc2))
	eps := float32(g.Eps)

	var maxSq []float32
	if g.Amsgrad {
		// max_exp_avg_sq = max(max_exp_avg_sq, exp_avg_sq) (adam.py:540).
		maxSq = st.MaxExpAvgSq.Data()
		for i := range sq {
			if sq[i] > maxSq[i] {
				maxSq[i] = sq[i]
			}
		}
	}

	for i := range param {
		v := sq[i]
		if g.Amsgrad {
			v = maxSq[i]
		}
		// denom = sqrt(v)/sqrt(bc2) + eps (adam.py:543-545);
		// p -= stepSize*m/denom (adam.py:547).
		denom := float32(math.Sqrt(float64(v)))*invSqrtBC2 + eps
		param[i] -= stepSize * mom[i] / denom
	}
}
