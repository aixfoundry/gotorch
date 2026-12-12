package optim

import (
	"math"

	"github.com/aixfoundry/gotorch"
)

// adamaxState is the per-param Adamax state (adamax.py:105-114: step,
// exp_avg, exp_inf).
type adamaxState[T numFloat] struct {
	Step   int
	ExpAvg *gotorch.Tensor[T]
	ExpInf *gotorch.Tensor[T]
}

// Adamax is Adam with the infinity norm, transcribed from
// torch/optim/adamax.py (_single_tensor_adamax, adamax.py:227-305).
type Adamax[T numFloat] struct {
	groups []ParamGroup[T]
	State  map[*gotorch.Tensor[T]]adamaxState[T]
}

// NewAdamax wraps params into one group, overriding the adamax.py defaults
// (adamax.py:34-37) with opts. It panics on invalid hyperparameters,
// mirroring PyTorch's ValueError.
func NewAdamax[T numFloat](params []*gotorch.Tensor[T], opts ...GroupOption) *Adamax[T] {
	return NewAdamaxGroups(Hyper{}, []ParamGroup[T]{Group(params, opts...)})
}

// NewAdamaxGroups builds Adamax over several groups with distinct
// hyperparameters.
func NewAdamaxGroups[T numFloat](defaults Hyper, groups []ParamGroup[T]) *Adamax[T] {
	base := adamaxDefaults().overlay(defaults)
	o := &Adamax[T]{State: map[*gotorch.Tensor[T]]adamaxState[T]{}}
	for _, g := range groups {
		rg := ParamGroup[T]{Hyper: base.overlay(g.Hyper), Params: g.Params}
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
func adamaxDefaults() Hyper {
	return Hyper{LR: 2e-3, Betas: [2]float64{0.9, 0.999}, Eps: 1e-8}
}

// Groups exposes the live groups (Optimizer interface).
func (o *Adamax[T]) Groups() []ParamGroup[T] { return o.groups }

// Step performs one update per param and returns the closure's loss
// (adamax.py step).
func (o *Adamax[T]) Step(closure func() float64) float64 {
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
func (o *Adamax[T]) ZeroGrad() { zeroGrad(o.groups) }

// stepParam applies one _single_tensor_adamax update to p. Params without a
// grad are skipped (adamax.py:93-94).
// stepParam dispatches by storage dtype: half flavors take the per-op
// decode→f32→encode kernels in optimizer_half.go (torch CPU 2.4.0 探针位级
// 对齐); float32/float64 keep the bit-identical realFloat kernel.
func (o *Adamax[T]) stepParam(p *gotorch.Tensor[T], g Hyper) {
	grad := p.Grad()
	if grad == nil {
		return
	}
	switch tp := any(p).(type) {
	case *gotorch.Tensor[gotorch.Float16]:
		adamaxStepHalf(any(o.State).(map[*gotorch.Tensor[gotorch.Float16]]adamaxState[gotorch.Float16]), tp, g)
	case *gotorch.Tensor[gotorch.BFloat16]:
		adamaxStepHalf(any(o.State).(map[*gotorch.Tensor[gotorch.BFloat16]]adamaxState[gotorch.BFloat16]), tp, g)
	case *gotorch.Tensor[float32]:
		adamaxStepReal(any(o.State).(map[*gotorch.Tensor[float32]]adamaxState[float32]), tp, g)
	case *gotorch.Tensor[float64]:
		adamaxStepReal(any(o.State).(map[*gotorch.Tensor[float64]]adamaxState[float64]), tp, g)
	default:
		panic("optim: unsupported param storage type")
	}
}

// adamaxStepReal is the float32/float64 storage kernel (moved verbatim from the
// former stepParam body; operators on T keep the pre-half bit behavior).
// stepParam applies one _single_tensor_adamax update to p. Params without a
// grad are skipped (adamax.py:93-94).
func adamaxStepReal[T realFloat](stm map[*gotorch.Tensor[T]]adamaxState[T], p *gotorch.Tensor[T], g Hyper) {
	grad := p.Grad()
	if grad == nil {
		return
	}
	param := p.Data()
	n := len(param)
	st := stm[p]
	st.Step++ // step_t += 1 (adamax.py:264)
	if st.ExpAvg == nil {
		st.ExpAvg = zerosLike[T](p) // adamax.py:110-112
		st.ExpInf = zerosLike[T](p) // adamax.py:113-114
	}
	stm[p] = st

	gr := make([]T, n)
	copy(gr, grad.Data())
	if g.Maximize {
		for i := range gr { // grad = -grad (adamax.py:246)
			gr[i] = -gr[i]
		}
	}
	if g.WeightDecay != 0 {
		wd := T(g.WeightDecay) // grad += wd*param (adamax.py:267-268)
		for i := range gr {
			gr[i] += wd * param[i]
		}
	}

	b1, b2 := T(g.Betas[0]), T(g.Betas[1])
	mom, inf := st.ExpAvg.Data(), st.ExpInf.Data()
	for i := range gr {
		// exp_avg.lerp_(grad, 1-beta1) (adamax.py:278);
		// exp_inf = max(beta2*exp_inf, |grad|+eps) (adamax.py:280-283).
		mom[i] = b1*mom[i] + (1-b1)*gr[i]
		abs := gr[i]
		if abs < 0 {
			abs = -abs
		}
		abs += T(g.Eps)
		v := b2 * inf[i]
		if abs > v {
			v = abs
		}
		inf[i] = v
	}
	// bias_correction = 1-beta1^step; clr = lr/bias_correction
	// (adamax.py:301-302); p -= clr*exp_avg/exp_inf (adamax.py:304).
	bc := 1 - math.Pow(float64(b1), float64(st.Step))
	clr := T(g.LR / bc)
	for i := range param {
		param[i] -= clr * mom[i] / inf[i]
	}
}
