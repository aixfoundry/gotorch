package optim

import (
	"math"

	"github.com/aixfoundry/gotorch"
)

// radamState is the per-param RAdam state (radam.py:105-125: step, exp_avg,
// exp_avg_sq).
type radamState[T numFloat] struct {
	Step     int
	ExpAvg   *gotorch.Tensor[T]
	ExpAvgSq *gotorch.Tensor[T]
}

// RAdam is Adam with variance rectification, transcribed from
// torch/optim/radam.py (_single_tensor_radam, radam.py:257-361).
type RAdam[T numFloat] struct {
	groups []ParamGroup[T]
	State  map[*gotorch.Tensor[T]]radamState[T]
}

// NewRAdam wraps params into one group, overriding the radam.py defaults
// (radam.py:36-40) with opts. It panics on invalid hyperparameters, mirroring
// PyTorch's ValueError.
func NewRAdam[T numFloat](params []*gotorch.Tensor[T], opts ...GroupOption) *RAdam[T] {
	return NewRAdamGroups(Hyper{}, []ParamGroup[T]{Group(params, opts...)})
}

// NewRAdamGroups builds RAdam over several groups with distinct
// hyperparameters.
func NewRAdamGroups[T numFloat](defaults Hyper, groups []ParamGroup[T]) *RAdam[T] {
	base := adamDefaults().overlay(defaults)
	o := &RAdam[T]{State: map[*gotorch.Tensor[T]]radamState[T]{}}
	for _, g := range groups {
		rg := ParamGroup[T]{Hyper: base.overlay(g.Hyper), Params: g.Params}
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

// Groups exposes the live groups (Optimizer interface).
func (o *RAdam[T]) Groups() []ParamGroup[T] { return o.groups }

// Step performs one update per param and returns the closure's loss.
func (o *RAdam[T]) Step(closure func() float64) float64 {
	var loss float64
	if closure != nil {
		loss = closure()
	}
	for _, g := range o.groups {
		for _, p := range g.Params {
			o.stepParam(p, g.Hyper)
		}
	}
	return loss
}

// ZeroGrad resets every optimized param's grad to nil (set_to_none=True).
func (o *RAdam[T]) ZeroGrad() { zeroGrad(o.groups) }

// stepParam applies one _single_tensor_radam update to p. Params without a
// grad are skipped (radam.py grad collection filters on p.grad is None).
// stepParam dispatches by storage dtype: half flavors take the per-op
// decode→f32→encode kernels in optimizer_half.go (torch CPU 2.4.0 探针位级
// 对齐); float32/float64 keep the bit-identical realFloat kernel.
func (o *RAdam[T]) stepParam(p *gotorch.Tensor[T], g Hyper) {
	grad := p.Grad()
	if grad == nil {
		return
	}
	switch tp := any(p).(type) {
	case *gotorch.Tensor[gotorch.Float16]:
		radamStepHalf(any(o.State).(map[*gotorch.Tensor[gotorch.Float16]]radamState[gotorch.Float16]), tp, g)
	case *gotorch.Tensor[gotorch.BFloat16]:
		radamStepHalf(any(o.State).(map[*gotorch.Tensor[gotorch.BFloat16]]radamState[gotorch.BFloat16]), tp, g)
	case *gotorch.Tensor[float32]:
		radamStepReal(any(o.State).(map[*gotorch.Tensor[float32]]radamState[float32]), tp, g)
	case *gotorch.Tensor[float64]:
		radamStepReal(any(o.State).(map[*gotorch.Tensor[float64]]radamState[float64]), tp, g)
	default:
		panic("optim: unsupported param storage type")
	}
}

// radamStepReal is the float32/float64 storage kernel (moved verbatim from the
// former stepParam body; operators on T keep the pre-half bit behavior).
// stepParam applies one _single_tensor_radam update to p. Params without a
// grad are skipped (radam.py grad collection filters on p.grad is None).
func radamStepReal[T realFloat](stm map[*gotorch.Tensor[T]]radamState[T], p *gotorch.Tensor[T], g Hyper) {
	grad := p.Grad()
	if grad == nil {
		return
	}
	param := p.Data()
	n := len(param)
	st := stm[p]
	st.Step++ // step_t += 1 (radam.py:302)
	if st.ExpAvg == nil {
		st.ExpAvg = zerosLike[T](p)   // radam.py:114-116
		st.ExpAvgSq = zerosLike[T](p) // radam.py:117-119
	}
	stm[p] = st

	gr := make([]T, n)
	copy(gr, grad.Data())
	if g.Maximize {
		for i := range gr { // grad = -grad (radam.py:278)
			gr[i] = -gr[i]
		}
	}
	if g.WeightDecay != 0 {
		if g.DecoupledWD {
			// p *= 1-lr*wd (radam.py:305-306).
			f := T(1 - g.LR*g.WeightDecay)
			for i := range param {
				param[i] *= f
			}
		} else {
			wd := T(g.WeightDecay) // grad += wd*param (radam.py:307-308)
			for i := range gr {
				gr[i] += wd * param[i]
			}
		}
	}

	b1, b2 := T(g.Betas[0]), T(g.Betas[1])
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

	eps := T(g.Eps)
	for i := range param {
		// variance-rectified update if rho_t > 5, plain
		// bias-corrected momentum otherwise (radam.py:345-358).
		adj := T(1)
		if rhoT > 5 {
			rect := math.Sqrt((rhoT - 4) * (rhoT - 2) * rhoInf /
				((rhoInf - 4) * (rhoInf - 2) * rhoT))
			adaptiveLR := math.Sqrt(bc2) / (math.Sqrt(float64(sq[i])) + float64(eps))
			adj = T(rect * adaptiveLR)
		}
		param[i] -= T(g.LR) * adj * mom[i] / T(bc1)
	}
}
