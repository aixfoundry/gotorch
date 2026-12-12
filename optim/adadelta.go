package optim

import (
	"math"

	"github.com/aixfoundry/gotorch"
)

// adadeltaState is the per-param Adadelta state (adadelta.py:108-120: step,
// square_avg, acc_delta).
type adadeltaState[T numFloat] struct {
	Step      int
	SquareAvg *gotorch.Tensor[T]
	AccDelta  *gotorch.Tensor[T]
}

// Adadelta is the Adadelta algorithm, transcribed from
// torch/optim/adadelta.py (_single_tensor_adadelta, adadelta.py:246-303).
type Adadelta[T numFloat] struct {
	groups []ParamGroup[T]
	State  map[*gotorch.Tensor[T]]adadeltaState[T]
}

// NewAdadelta wraps params into one group, overriding the adadelta.py defaults
// (adadelta.py:33-36) with opts. It panics on invalid hyperparameters,
// mirroring PyTorch's ValueError.
func NewAdadelta[T numFloat](params []*gotorch.Tensor[T], opts ...GroupOption) *Adadelta[T] {
	return NewAdadeltaGroups(Hyper{}, []ParamGroup[T]{Group(params, opts...)})
}

// NewAdadeltaGroups builds Adadelta over several groups with distinct
// hyperparameters.
func NewAdadeltaGroups[T numFloat](defaults Hyper, groups []ParamGroup[T]) *Adadelta[T] {
	base := adadeltaDefaults().overlay(defaults)
	o := &Adadelta[T]{State: map[*gotorch.Tensor[T]]adadeltaState[T]{}}
	for _, g := range groups {
		rg := ParamGroup[T]{Hyper: base.overlay(g.Hyper), Params: g.Params}
		checkRate("learning rate", rg.LR)               // adadelta.py:45-46
		checkRate("epsilon value", rg.Eps)              // adadelta.py:49-50
		checkRate("weight_decay value", rg.WeightDecay) // adadelta.py:51-52
		if rg.Rho < 0 || rg.Rho > 1 {                   // adadelta.py:47-48
			panic("optim: invalid rho value")
		}
		o.groups = append(o.groups, rg)
	}
	checkGroups(o.groups)
	return o
}

// adadeltaDefaults returns the adadelta.py constructor defaults
// (adadelta.py:33-36).
func adadeltaDefaults() Hyper {
	return Hyper{LR: 1.0, Rho: 0.9, Eps: 1e-6}
}

// Groups exposes the live groups (Optimizer interface).
func (o *Adadelta[T]) Groups() []ParamGroup[T] { return o.groups }

// Step performs one update per param and returns the closure's loss
// (adadelta.py step delegates to _single_tensor_adadelta).
func (o *Adadelta[T]) Step(closure func() float64) float64 {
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
func (o *Adadelta[T]) ZeroGrad() { zeroGrad(o.groups) }

// stepParam applies one _single_tensor_adadelta update to p. Params without a
// grad are skipped (adadelta.py:97-98).
// stepParam dispatches by storage dtype: half flavors take the per-op
// decode→f32→encode kernels in optimizer_half.go (torch CPU 2.4.0 探针位级
// 对齐); float32/float64 keep the bit-identical realFloat kernel.
func (o *Adadelta[T]) stepParam(p *gotorch.Tensor[T], g Hyper) {
	grad := p.Grad()
	if grad == nil {
		return
	}
	switch tp := any(p).(type) {
	case *gotorch.Tensor[gotorch.Float16]:
		adadeltaStepHalf(any(o.State).(map[*gotorch.Tensor[gotorch.Float16]]adadeltaState[gotorch.Float16]), tp, g)
	case *gotorch.Tensor[gotorch.BFloat16]:
		adadeltaStepHalf(any(o.State).(map[*gotorch.Tensor[gotorch.BFloat16]]adadeltaState[gotorch.BFloat16]), tp, g)
	case *gotorch.Tensor[float32]:
		adadeltaStepReal(any(o.State).(map[*gotorch.Tensor[float32]]adadeltaState[float32]), tp, g)
	case *gotorch.Tensor[float64]:
		adadeltaStepReal(any(o.State).(map[*gotorch.Tensor[float64]]adadeltaState[float64]), tp, g)
	default:
		panic("optim: unsupported param storage type")
	}
}

// adadeltaStepReal is the float32/float64 storage kernel (moved verbatim from the
// former stepParam body; operators on T keep the pre-half bit behavior).
// stepParam applies one _single_tensor_adadelta update to p. Params without a
// grad are skipped (adadelta.py:97-98).
func adadeltaStepReal[T realFloat](stm map[*gotorch.Tensor[T]]adadeltaState[T], p *gotorch.Tensor[T], g Hyper) {
	grad := p.Grad()
	if grad == nil {
		return
	}
	param := p.Data()
	n := len(param)
	st := stm[p]
	if st.SquareAvg == nil {
		st.SquareAvg = zerosLike[T](p) // adadelta.py:115-117
		st.AccDelta = zerosLike[T](p)  // adadelta.py:118-120
	}
	st.Step++ // adadelta.py:282
	stm[p] = st

	gr := make([]T, n)
	copy(gr, grad.Data())
	if g.Maximize {
		for i := range gr { // grad = -grad (adadelta.py:283)
			gr[i] = -gr[i]
		}
	}
	if g.WeightDecay != 0 {
		wd := T(g.WeightDecay) // grad += wd*param (adadelta.py:285-286)
		for i := range gr {
			gr[i] += wd * param[i]
		}
	}

	rho, iRho := T(g.Rho), T(1-g.Rho)
	eps := T(g.Eps)
	sq, acc := st.SquareAvg.Data(), st.AccDelta.Data()
	for i := range param {
		// square_avg = rho*square_avg + (1-rho)*g² (adadelta.py:293);
		// std = sqrt(square_avg + eps); delta = sqrt(acc_delta + eps)
		// (adadelta.py:294-295 — note eps is inside both sqrts, torch
		// add(eps).sqrt_()); delta /= std; delta *= grad (adadelta.py:298);
		// acc_delta = rho*acc_delta + (1-rho)*delta² (adadelta.py:299);
		// p -= lr*delta (adadelta.py:303).
		sq[i] = rho*sq[i] + iRho*gr[i]*gr[i]
		std := T(math.Sqrt(float64(sq[i] + eps)))
		delta := T(math.Sqrt(float64(acc[i]+eps))) / std * gr[i]
		acc[i] = rho*acc[i] + iRho*delta*delta
		param[i] -= T(g.LR) * delta
	}
}
