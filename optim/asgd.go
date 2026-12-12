package optim

import (
	"math"

	"github.com/aixfoundry/gotorch"
)

// asgdState is the per-param ASGD state (asgd.py:104-122: step, eta, mu, ax).
type asgdState[T numFloat] struct {
	Step int
	Eta  float64 // scalar copy of torch's 0-dim eta tensor
	Mu   float64 // scalar copy of torch's 0-dim mu tensor
	Ax   *gotorch.Tensor[T]
}

// ASGD is averaged stochastic gradient descent, transcribed from
// torch/optim/asgd.py (_single_tensor_asgd, asgd.py:202-280).
type ASGD[T numFloat] struct {
	groups []ParamGroup[T]
	State  map[*gotorch.Tensor[T]]asgdState[T]
}

// NewASGD wraps params into one group, overriding the asgd.py defaults
// (asgd.py:34-38) with opts. It panics on invalid hyperparameters, mirroring
// PyTorch's ValueError.
func NewASGD[T numFloat](params []*gotorch.Tensor[T], opts ...GroupOption) *ASGD[T] {
	return NewASGDGroups(Hyper{}, []ParamGroup[T]{Group(params, opts...)})
}

// NewASGDGroups builds ASGD over several groups with distinct hyperparameters.
func NewASGDGroups[T numFloat](defaults Hyper, groups []ParamGroup[T]) *ASGD[T] {
	base := asgdDefaults().overlay(defaults)
	o := &ASGD[T]{State: map[*gotorch.Tensor[T]]asgdState[T]{}}
	for _, g := range groups {
		rg := ParamGroup[T]{Hyper: base.overlay(g.Hyper), Params: g.Params}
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
func asgdDefaults() Hyper {
	return Hyper{LR: 1e-2, Lambd: 1e-4, Alpha: 0.75, T0: 1e6}
}

// Groups exposes the live groups (Optimizer interface).
func (o *ASGD[T]) Groups() []ParamGroup[T] { return o.groups }

// Step performs one update per param and returns the closure's loss.
func (o *ASGD[T]) Step(closure func() float64) float64 {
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
func (o *ASGD[T]) ZeroGrad() { zeroGrad(o.groups) }

// stepParam applies one _single_tensor_asgd update to p. Params without a
// grad are skipped (asgd.py:95).
// stepParam dispatches by storage dtype: half flavors take the per-op
// decode→f32→encode kernels in optimizer_half.go (torch CPU 2.4.0 探针位级
// 对齐); float32/float64 keep the bit-identical realFloat kernel.
func (o *ASGD[T]) stepParam(p *gotorch.Tensor[T], g Hyper) {
	grad := p.Grad()
	if grad == nil {
		return
	}
	switch tp := any(p).(type) {
	case *gotorch.Tensor[gotorch.Float16]:
		asgdStepHalf(any(o.State).(map[*gotorch.Tensor[gotorch.Float16]]asgdState[gotorch.Float16]), tp, g)
	case *gotorch.Tensor[gotorch.BFloat16]:
		asgdStepHalf(any(o.State).(map[*gotorch.Tensor[gotorch.BFloat16]]asgdState[gotorch.BFloat16]), tp, g)
	case *gotorch.Tensor[float32]:
		asgdStepReal(any(o.State).(map[*gotorch.Tensor[float32]]asgdState[float32]), tp, g)
	case *gotorch.Tensor[float64]:
		asgdStepReal(any(o.State).(map[*gotorch.Tensor[float64]]asgdState[float64]), tp, g)
	default:
		panic("optim: unsupported param storage type")
	}
}

// asgdStepReal is the float32/float64 storage kernel (moved verbatim from the
// former stepParam body; operators on T keep the pre-half bit behavior).
// stepParam applies one _single_tensor_asgd update to p. Params without a
// grad are skipped (asgd.py:95).
func asgdStepReal[T realFloat](stm map[*gotorch.Tensor[T]]asgdState[T], p *gotorch.Tensor[T], g Hyper) {
	grad := p.Grad()
	if grad == nil {
		return
	}
	param := p.Data()
	n := len(param)
	st := stm[p]
	if st.Ax == nil {
		// state init: eta = lr, mu = 1, ax = 0 (asgd.py:105-122).
		st.Eta = g.LR
		st.Mu = 1
		st.Ax = zerosLike[T](p)
	}
	st.Step++ // step_t += 1 (asgd.py:252)
	stm[p] = st

	gr := make([]T, n)
	copy(gr, grad.Data())
	if g.Maximize {
		for i := range gr { // grad = -grad (asgd.py:244)
			gr[i] = -gr[i]
		}
	}
	if g.WeightDecay != 0 {
		wd := T(g.WeightDecay) // grad += wd*param (asgd.py:253-254)
		for i := range gr {
			gr[i] += wd * param[i]
		}
	}

	// eta is the lr for this step: p *= 1-lambd*eta; p -= eta*grad
	// (asgd.py:261-263).
	eta := T(st.Eta)
	lambd := T(g.Lambd)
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
		mu := T(st.Mu)
		for i := range ax {
			ax[i] += mu * (param[i] - ax[i])
		}
	}
	// new_eta = lr / (1+lambd*lr*step)^alpha (asgd.py:275-277);
	// new_mu = 1/max(1, step-t0) (asgd.py:277-279).
	st.Eta = g.LR / math.Pow(1+g.Lambd*g.LR*float64(st.Step), g.Alpha)
	st.Mu = 1 / math.Max(1, float64(st.Step)-g.T0)
	stm[p] = st
}
