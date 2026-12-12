package optim

import (
	"fmt"

	"github.com/aixfoundry/gotorch"
)

// rpropState is the per-param Rprop state (rprop.py:95-110: step, prev,
// step_size — the per-coordinate step size starts at lr, not at 0).
type rpropState[T numFloat] struct {
	Step     int
	Prev     *gotorch.Tensor[T]
	StepSize *gotorch.Tensor[T]
}

// Rprop is resilient backpropagation, transcribed from
// torch/optim/rprop.py (_single_tensor_rprop, rprop.py:239-291): each
// coordinate keeps its own step size, grown by etaplus on same-sign gradient
// steps, shrunk by etaminus on sign flips (with the step skipped and prev
// zeroed), and clamped to [step_size_min, step_size_max].
type Rprop[T numFloat] struct {
	groups []ParamGroup[T]
	State  map[*gotorch.Tensor[T]]rpropState[T]
}

// NewRprop wraps params into one group, overriding the rprop.py defaults
// (rprop.py:33-37: lr 1e-2, etas (0.5, 1.2), step_sizes (1e-6, 50)) with
// opts. It panics on invalid hyperparameters, mirroring PyTorch's ValueError.
func NewRprop[T numFloat](params []*gotorch.Tensor[T], opts ...GroupOption) *Rprop[T] {
	return NewRpropGroups(Hyper{}, []ParamGroup[T]{Group(params, opts...)})
}

// NewRpropGroups builds Rprop over several groups with distinct
// hyperparameters.
func NewRpropGroups[T numFloat](defaults Hyper, groups []ParamGroup[T]) *Rprop[T] {
	base := rpropDefaults().overlay(defaults)
	o := &Rprop[T]{State: map[*gotorch.Tensor[T]]rpropState[T]{}}
	for _, g := range groups {
		rg := ParamGroup[T]{Hyper: base.overlay(g.Hyper), Params: g.Params}
		checkRate("learning rate", rg.LR) // rprop.py:44-47
		if em, ep := rg.Etas[0], rg.Etas[1]; !(0 < em && em < 1 && 1 < ep) {
			panic(fmt.Sprintf("optim: invalid eta values: %v, %v", em, ep)) // rprop.py:48-49
		}
		o.groups = append(o.groups, rg)
	}
	checkGroups(o.groups)
	return o
}

// rpropDefaults returns the rprop.py constructor defaults (rprop.py:33-37).
func rpropDefaults() Hyper {
	return Hyper{LR: 1e-2, Etas: [2]float64{0.5, 1.2}, StepSizes: [2]float64{1e-6, 50}}
}

// Groups exposes the live groups (Optimizer interface).
func (o *Rprop[T]) Groups() []ParamGroup[T] { return o.groups }

// Step performs one update per param and returns the closure's loss
// (rprop.py:145-197).
func (o *Rprop[T]) Step(closure func() float64) float64 {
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
func (o *Rprop[T]) ZeroGrad() { zeroGrad(o.groups) }

// stepParam applies one _single_tensor_rprop update to p. Params without a
// grad are skipped. Rprop has no weight_decay term (rprop.py defaults).
// stepParam dispatches by storage dtype: half flavors take the per-op
// decode→f32→encode kernels in optimizer_half.go (torch CPU 2.4.0 探针位级
// 对齐); float32/float64 keep the bit-identical realFloat kernel.
func (o *Rprop[T]) stepParam(p *gotorch.Tensor[T], g Hyper) {
	grad := p.Grad()
	if grad == nil {
		return
	}
	switch tp := any(p).(type) {
	case *gotorch.Tensor[gotorch.Float16]:
		rpropStepHalf(any(o.State).(map[*gotorch.Tensor[gotorch.Float16]]rpropState[gotorch.Float16]), tp, g)
	case *gotorch.Tensor[gotorch.BFloat16]:
		rpropStepHalf(any(o.State).(map[*gotorch.Tensor[gotorch.BFloat16]]rpropState[gotorch.BFloat16]), tp, g)
	case *gotorch.Tensor[float32]:
		rpropStepReal(any(o.State).(map[*gotorch.Tensor[float32]]rpropState[float32]), tp, g)
	case *gotorch.Tensor[float64]:
		rpropStepReal(any(o.State).(map[*gotorch.Tensor[float64]]rpropState[float64]), tp, g)
	default:
		panic("optim: unsupported param storage type")
	}
}

// rpropStepReal is the float32/float64 storage kernel (moved verbatim from the
// former stepParam body; operators on T keep the pre-half bit behavior).
// stepParam applies one _single_tensor_rprop update to p. Params without a
// grad are skipped. Rprop has no weight_decay term (rprop.py defaults).
func rpropStepReal[T realFloat](stm map[*gotorch.Tensor[T]]rpropState[T], p *gotorch.Tensor[T], g Hyper) {
	grad := p.Grad()
	if grad == nil {
		return
	}
	param := p.Data()
	n := len(param)
	st := stm[p]
	if st.Prev == nil {
		st.Prev = zerosLike[T](p) // state["prev"] = zeros_like(p) (rprop.py:102)
		// state["step_size"] = full_like(grad, lr) (rprop.py:106-110).
		full := make([]T, n)
		for i := range full {
			full[i] = T(g.LR)
		}
		st.StepSize = mustTensor(full, p.Shape())
	}
	st.Step++ // step += 1 (rprop.py:257)
	stm[p] = st

	gr := make([]T, n)
	copy(gr, grad.Data())
	if g.Maximize {
		for i := range gr { // grad = -grad (rprop.py:241)
			gr[i] = -gr[i]
		}
	}

	prev := st.Prev.Data()
	ss := st.StepSize.Data()
	em, ep := T(g.Etas[0]), T(g.Etas[1])
	smin, smax := T(g.StepSizes[0]), T(g.StepSizes[1])
	sgn := func(v T) T {
		switch {
		case v > 0:
			return 1
		case v < 0:
			return -1
		default:
			return 0
		}
	}
	for i := range gr {
		// sign = sign(grad·prev); >0 → etaplus, <0 → etaminus, 0 → 1
		// (rprop.py:267, 274-276).
		prod := gr[i] * prev[i]
		var f T
		switch {
		case prod > 0:
			f = ep
		case prod < 0:
			f = em
		default:
			f = 1
		}
		// step_size.mul_(sign).clamp_(min, max) (rprop.py:279).
		ss[i] = min(max(ss[i]*f, smin), smax)
		if f == em { // grad[sign == etaminus] = 0 (rprop.py:287)
			gr[i] = 0
		}
		param[i] -= sgn(gr[i]) * ss[i] // addcmul_(grad.sign(), step_size, -1) (rprop.py:290)
		prev[i] = gr[i]                // prev.copy_(grad) (rprop.py:291)
	}
}
