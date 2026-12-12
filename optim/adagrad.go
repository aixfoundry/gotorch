package optim

import (
	"math"

	"github.com/aixfoundry/gotorch"
)

// adagradState is the per-param Adagrad state (adagrad.py:83-99: step, sum).
// The sum starts at initial_accumulator_value, not 0.
type adagradState[T numFloat] struct {
	Step int
	Sum  *gotorch.Tensor[T]
}

// Adagrad is adaptive subgradient descent, transcribed from
// torch/optim/adagrad.py (_single_tensor_adagrad, adagrad.py:364-430).
type Adagrad[T numFloat] struct {
	groups []ParamGroup[T]
	State  map[*gotorch.Tensor[T]]adagradState[T]
}

// NewAdagrad wraps params into one group, overriding the adagrad.py defaults
// (adagrad.py:33-37) with opts. It panics on invalid hyperparameters,
// mirroring PyTorch's ValueError.
func NewAdagrad[T numFloat](params []*gotorch.Tensor[T], opts ...GroupOption) *Adagrad[T] {
	return NewAdagradGroups(Hyper{}, []ParamGroup[T]{Group(params, opts...)})
}

// NewAdagradGroups builds Adagrad over several groups with distinct
// hyperparameters.
func NewAdagradGroups[T numFloat](defaults Hyper, groups []ParamGroup[T]) *Adagrad[T] {
	base := adagradDefaults().overlay(defaults)
	o := &Adagrad[T]{State: map[*gotorch.Tensor[T]]adagradState[T]{}}
	for _, g := range groups {
		rg := ParamGroup[T]{Hyper: base.overlay(g.Hyper), Params: g.Params}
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
func adagradDefaults() Hyper {
	return Hyper{LR: 1e-2, Eps: 1e-10}
}

// Groups exposes the live groups (Optimizer interface).
func (o *Adagrad[T]) Groups() []ParamGroup[T] { return o.groups }

// Step performs one update per param and returns the closure's loss
// (adagrad.py:197-202).
func (o *Adagrad[T]) Step(closure func() float64) float64 {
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
func (o *Adagrad[T]) ZeroGrad() { zeroGrad(o.groups) }

// stepParam applies one _single_tensor_adagrad update to p. Params without a
// grad are skipped (adagrad.py:146).
// stepParam dispatches by storage dtype: half flavors take the per-op
// decode→f32→encode kernels in optimizer_half.go (torch CPU 2.4.0 探针位级
// 对齐); float32/float64 keep the bit-identical realFloat kernel.
func (o *Adagrad[T]) stepParam(p *gotorch.Tensor[T], g Hyper) {
	grad := p.Grad()
	if grad == nil {
		return
	}
	switch tp := any(p).(type) {
	case *gotorch.Tensor[gotorch.Float16]:
		adagradStepHalf(any(o.State).(map[*gotorch.Tensor[gotorch.Float16]]adagradState[gotorch.Float16]), tp, g)
	case *gotorch.Tensor[gotorch.BFloat16]:
		adagradStepHalf(any(o.State).(map[*gotorch.Tensor[gotorch.BFloat16]]adagradState[gotorch.BFloat16]), tp, g)
	case *gotorch.Tensor[float32]:
		adagradStepReal(any(o.State).(map[*gotorch.Tensor[float32]]adagradState[float32]), tp, g)
	case *gotorch.Tensor[float64]:
		adagradStepReal(any(o.State).(map[*gotorch.Tensor[float64]]adagradState[float64]), tp, g)
	default:
		panic("optim: unsupported param storage type")
	}
}

// adagradStepReal is the float32/float64 storage kernel (moved verbatim from the
// former stepParam body; operators on T keep the pre-half bit behavior).
// stepParam applies one _single_tensor_adagrad update to p. Params without a
// grad are skipped (adagrad.py:146).
func adagradStepReal[T realFloat](stm map[*gotorch.Tensor[T]]adagradState[T], p *gotorch.Tensor[T], g Hyper) {
	grad := p.Grad()
	if grad == nil {
		return
	}
	param := p.Data()
	n := len(param)
	st := stm[p]
	if st.Sum == nil {
		// state["sum"] = full_like(p, initial_accumulator_value)
		// (adagrad.py:92-99, 173-183).
		sum, err := gotorch.Full[T](T(g.InitialAccum), p.Shape()...)
		if err != nil {
			panic("optim: " + err.Error())
		}
		st.Sum = sum
	}
	st.Step++ // step_t += 1 (adagrad.py:391)
	stm[p] = st

	gr := make([]T, n)
	copy(gr, grad.Data())
	if g.Maximize {
		for i := range gr { // grad = -grad (adagrad.py:393)
			gr[i] = -gr[i]
		}
	}
	if g.WeightDecay != 0 {
		wd := T(g.WeightDecay) // grad += wd*param (adagrad.py:400)
		for i := range gr {
			gr[i] += wd * param[i]
		}
	}
	// clr = lr / (1 + (step-1)*lr_decay) (adagrad.py:402).
	clr := T(g.LR / (1 + float64(st.Step-1)*g.LRDecay))

	sum := st.Sum.Data()
	for i := range param {
		// state_sum += g² (adagrad.py:422); std = sqrt(state_sum)+eps
		// (adagrad.py:426); p -= clr*g/std (adagrad.py:427).
		sum[i] += gr[i] * gr[i]
		param[i] -= clr * gr[i] / (T(math.Sqrt(float64(sum[i]))) + T(g.Eps))
	}
}
