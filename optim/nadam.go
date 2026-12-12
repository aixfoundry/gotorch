package optim

import (
	"math"

	"github.com/aixfoundry/gotorch"
)

// nadamState is the per-param NAdam state (nadam.py:130-150: step,
// mu_product, exp_avg, exp_avg_sq).
type nadamState[T numFloat] struct {
	Step      int
	MuProduct float64
	ExpAvg    *gotorch.Tensor[T]
	ExpAvgSq  *gotorch.Tensor[T]
}

// NAdam is Adam with Nesterov momentum folded into the update, transcribed
// from torch/optim/nadam.py (_single_tensor_nadam, nadam.py:282-381).
type NAdam[T numFloat] struct {
	groups []ParamGroup[T]
	State  map[*gotorch.Tensor[T]]nadamState[T]
}

// NewNAdam wraps params into one group, overriding the nadam.py defaults
// (nadam.py:37-42) with opts. It panics on invalid hyperparameters, mirroring
// PyTorch's ValueError.
func NewNAdam[T numFloat](params []*gotorch.Tensor[T], opts ...GroupOption) *NAdam[T] {
	return NewNAdamGroups(Hyper{}, []ParamGroup[T]{Group(params, opts...)})
}

// NewNAdamGroups builds NAdam over several groups with distinct
// hyperparameters.
func NewNAdamGroups[T numFloat](defaults Hyper, groups []ParamGroup[T]) *NAdam[T] {
	base := nadamDefaults().overlay(defaults)
	o := &NAdam[T]{State: map[*gotorch.Tensor[T]]nadamState[T]{}}
	for _, g := range groups {
		rg := ParamGroup[T]{Hyper: base.overlay(g.Hyper), Params: g.Params}
		checkRate("learning rate", rg.LR)                   // nadam.py:51-52
		checkRate("epsilon value", rg.Eps)                  // nadam.py:53-54
		checkRate("weight_decay value", rg.WeightDecay)     // nadam.py:59-60
		checkRate("momentum_decay value", rg.MomentumDecay) // nadam.py:61-62
		if rg.Betas[0] < 0 || rg.Betas[0] >= 1 || rg.Betas[1] < 0 || rg.Betas[1] >= 1 {
			panic("optim: betas must be in [0, 1)") // nadam.py:55-58
		}
		o.groups = append(o.groups, rg)
	}
	checkGroups(o.groups)
	return o
}

// nadamDefaults returns the nadam.py constructor defaults (nadam.py:37-42).
func nadamDefaults() Hyper {
	return Hyper{LR: 2e-3, Betas: [2]float64{0.9, 0.999}, Eps: 1e-8, MomentumDecay: 4e-3}
}

// Groups exposes the live groups (Optimizer interface).
func (o *NAdam[T]) Groups() []ParamGroup[T] { return o.groups }

// Step performs one update per param and returns the closure's loss.
func (o *NAdam[T]) Step(closure func() float64) float64 {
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
func (o *NAdam[T]) ZeroGrad() { zeroGrad(o.groups) }

// stepParam applies one _single_tensor_nadam update to p. Params without a
// grad are skipped (nadam.py grad collection filters on p.grad is None).
// stepParam dispatches by storage dtype: half flavors take the per-op
// decode→f32→encode kernels in optimizer_half.go (torch CPU 2.4.0 探针位级
// 对齐); float32/float64 keep the bit-identical realFloat kernel.
func (o *NAdam[T]) stepParam(p *gotorch.Tensor[T], g Hyper) {
	grad := p.Grad()
	if grad == nil {
		return
	}
	switch tp := any(p).(type) {
	case *gotorch.Tensor[gotorch.Float16]:
		nadamStepHalf(any(o.State).(map[*gotorch.Tensor[gotorch.Float16]]nadamState[gotorch.Float16]), tp, g)
	case *gotorch.Tensor[gotorch.BFloat16]:
		nadamStepHalf(any(o.State).(map[*gotorch.Tensor[gotorch.BFloat16]]nadamState[gotorch.BFloat16]), tp, g)
	case *gotorch.Tensor[float32]:
		nadamStepReal(any(o.State).(map[*gotorch.Tensor[float32]]nadamState[float32]), tp, g)
	case *gotorch.Tensor[float64]:
		nadamStepReal(any(o.State).(map[*gotorch.Tensor[float64]]nadamState[float64]), tp, g)
	default:
		panic("optim: unsupported param storage type")
	}
}

// nadamStepReal is the float32/float64 storage kernel (moved verbatim from the
// former stepParam body; operators on T keep the pre-half bit behavior).
// stepParam applies one _single_tensor_nadam update to p. Params without a
// grad are skipped (nadam.py grad collection filters on p.grad is None).
func nadamStepReal[T realFloat](stm map[*gotorch.Tensor[T]]nadamState[T], p *gotorch.Tensor[T], g Hyper) {
	grad := p.Grad()
	if grad == nil {
		return
	}
	param := p.Data()
	n := len(param)
	st := stm[p]
	st.Step++ // step_t += 1 (nadam.py:331)
	if st.ExpAvg == nil {
		st.ExpAvg = zerosLike[T](p)   // nadam.py:143-145
		st.ExpAvgSq = zerosLike[T](p) // nadam.py:146-148
		st.MuProduct = 1              // nadam.py:137-141: torch.tensor(1.)
	}
	stm[p] = st

	gr := make([]T, n)
	copy(gr, grad.Data())
	if g.Maximize {
		for i := range gr { // grad = -grad (nadam.py:306)
			gr[i] = -gr[i]
		}
	}
	if g.WeightDecay != 0 {
		if g.DecoupledWD {
			// p *= 1-lr*wd (nadam.py:342-343).
			f := T(1 - g.LR*g.WeightDecay)
			for i := range param {
				param[i] *= f
			}
		} else {
			wd := T(g.WeightDecay) // grad += wd*param (nadam.py:344-345)
			for i := range gr {
				gr[i] += wd * param[i]
			}
		}
	}

	b1, b2 := T(g.Betas[0]), T(g.Betas[1])
	step := float64(st.Step)
	// Momentum warmup cache mu^t, mu^{t+1} (nadam.py:348-349) and product
	// (nadam.py:352).
	mu := float64(b1) * (1.0 - 0.5*math.Pow(0.96, step*g.MomentumDecay))
	muNext := float64(b1) * (1.0 - 0.5*math.Pow(0.96, (step+1)*g.MomentumDecay))
	st.MuProduct *= mu
	stm[p] = st
	muProductNext := st.MuProduct * muNext

	bc2 := 1 - math.Pow(float64(b2), step)
	mom, sq := st.ExpAvg.Data(), st.ExpAvgSq.Data()
	for i := range gr {
		// exp_avg.lerp_(grad, 1-beta1) (nadam.py:355);
		// exp_avg_sq = beta2*exp_avg_sq + (1-beta2)*g² (nadam.py:356);
		// denom = sqrt(exp_avg_sq/bc2) + eps (nadam.py:357,360).
		mom[i] = b1*mom[i] + (1-b1)*gr[i]
		sq[i] = b2*sq[i] + (1-b2)*gr[i]*gr[i]
	}
	// p -= lr*(1-mu)/(1-mu_product) * grad/denom;
	// p -= lr*mu_next/(1-mu_product_next) * exp_avg/denom
	// (nadam.py:362-370).
	c1 := T(-g.LR * (1 - mu) / (1 - st.MuProduct))
	c2 := T(-g.LR * muNext / (1 - muProductNext))
	eps := T(g.Eps)
	for i := range param {
		denom := T(math.Sqrt(float64(sq[i])/bc2)) + eps
		param[i] += c1*gr[i]/denom + c2*mom[i]/denom
	}
}
