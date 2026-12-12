package optim

import (
	"math"

	"github.com/aixfoundry/gotorch"
)

// rmspropState is the per-param RMSprop state (rmsprop.py:118-134: step,
// square_avg, plus momentum_buffer under momentum>0 and grad_avg under
// centered).
type rmspropState[T numFloat] struct {
	Step           int
	SquareAvg      *gotorch.Tensor[T]
	MomentumBuffer *gotorch.Tensor[T] // momentum > 0 only, nil otherwise
	GradAvg        *gotorch.Tensor[T] // centered only, nil otherwise
}

// RMSProp is root mean square propagation, transcribed from
// torch/optim/rmsprop.py (_single_tensor_rmsprop, rmsprop.py:266-340).
type RMSProp[T numFloat] struct {
	groups []ParamGroup[T]
	State  map[*gotorch.Tensor[T]]rmspropState[T]
}

// NewRMSProp wraps params into one group, overriding the rmsprop.py defaults
// (rmsprop.py:35-44) with opts. It panics on invalid hyperparameters,
// mirroring PyTorch's ValueError.
func NewRMSProp[T numFloat](params []*gotorch.Tensor[T], opts ...GroupOption) *RMSProp[T] {
	return NewRMSPropGroups(Hyper{}, []ParamGroup[T]{Group(params, opts...)})
}

// NewRMSPropGroups builds RMSprop over several groups with distinct
// hyperparameters.
func NewRMSPropGroups[T numFloat](defaults Hyper, groups []ParamGroup[T]) *RMSProp[T] {
	base := rmspropDefaults().overlay(defaults)
	o := &RMSProp[T]{State: map[*gotorch.Tensor[T]]rmspropState[T]{}}
	for _, g := range groups {
		rg := ParamGroup[T]{Hyper: base.overlay(g.Hyper), Params: g.Params}
		checkRate("learning rate", rg.LR)               // rmsprop.py:48-49
		checkRate("epsilon value", rg.Eps)              // rmsprop.py:50-51
		checkRate("momentum value", rg.Momentum)        // rmsprop.py:52-53
		checkRate("weight_decay value", rg.WeightDecay) // rmsprop.py:54-55
		if rg.Alpha < 0 || rg.Alpha > 1 {               // rmsprop.py:56-57
			panic("optim: invalid alpha value")
		}
		o.groups = append(o.groups, rg)
	}
	checkGroups(o.groups)
	return o
}

// rmspropDefaults returns the rmsprop.py constructor defaults
// (rmsprop.py:35-44).
func rmspropDefaults() Hyper {
	return Hyper{LR: 1e-2, Alpha: 0.99, Eps: 1e-8}
}

// Groups exposes the live groups (Optimizer interface).
func (o *RMSProp[T]) Groups() []ParamGroup[T] { return o.groups }

// Step performs one update per param and returns the closure's loss
// (rmsprop.py:155-158).
func (o *RMSProp[T]) Step(closure func() float64) float64 {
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
func (o *RMSProp[T]) ZeroGrad() { zeroGrad(o.groups) }

// stepParam applies one _single_tensor_rmsprop update to p. Params without a
// grad are skipped (rmsprop.py:106-107).
// stepParam dispatches by storage dtype: half flavors take the per-op
// decode→f32→encode kernels in optimizer_half.go (torch CPU 2.4.0 探针位级
// 对齐); float32/float64 keep the bit-identical realFloat kernel.
func (o *RMSProp[T]) stepParam(p *gotorch.Tensor[T], g Hyper) {
	grad := p.Grad()
	if grad == nil {
		return
	}
	switch tp := any(p).(type) {
	case *gotorch.Tensor[gotorch.Float16]:
		rmspropStepHalf(any(o.State).(map[*gotorch.Tensor[gotorch.Float16]]rmspropState[gotorch.Float16]), tp, g)
	case *gotorch.Tensor[gotorch.BFloat16]:
		rmspropStepHalf(any(o.State).(map[*gotorch.Tensor[gotorch.BFloat16]]rmspropState[gotorch.BFloat16]), tp, g)
	case *gotorch.Tensor[float32]:
		rmspropStepReal(any(o.State).(map[*gotorch.Tensor[float32]]rmspropState[float32]), tp, g)
	case *gotorch.Tensor[float64]:
		rmspropStepReal(any(o.State).(map[*gotorch.Tensor[float64]]rmspropState[float64]), tp, g)
	default:
		panic("optim: unsupported param storage type")
	}
}

// rmspropStepReal is the float32/float64 storage kernel (moved verbatim from the
// former stepParam body; operators on T keep the pre-half bit behavior).
// stepParam applies one _single_tensor_rmsprop update to p. Params without a
// grad are skipped (rmsprop.py:106-107).
func rmspropStepReal[T realFloat](stm map[*gotorch.Tensor[T]]rmspropState[T], p *gotorch.Tensor[T], g Hyper) {
	grad := p.Grad()
	if grad == nil {
		return
	}
	param := p.Data()
	n := len(param)
	st := stm[p]
	if st.SquareAvg == nil {
		st.SquareAvg = zerosLike[T](p) // rmsprop.py:124-126
		if g.Momentum > 0 {
			st.MomentumBuffer = zerosLike[T](p) // rmsprop.py:127-130
		}
		if g.Centered {
			st.GradAvg = zerosLike[T](p) // rmsprop.py:131-134
		}
	}
	st.Step++ // rmsprop.py:306
	stm[p] = st

	gr := make([]T, n)
	copy(gr, grad.Data())
	if g.Maximize {
		for i := range gr { // grad = -grad (rmsprop.py:303)
			gr[i] = -gr[i]
		}
	}
	if g.WeightDecay != 0 {
		wd := T(g.WeightDecay) // grad += wd*param (rmsprop.py:308-309)
		for i := range gr {
			gr[i] += wd * param[i]
		}
	}

	a, iA := T(g.Alpha), T(1-g.Alpha)
	sq := st.SquareAvg.Data()
	for i := range gr {
		sq[i] = a*sq[i] + iA*gr[i]*gr[i] // square_avg update (rmsprop.py:317)
	}

	eps := T(g.Eps)
	var ga []T
	if g.Centered {
		ga = st.GradAvg.Data()
		for i := range gr {
			ga[i] = a*ga[i] + iA*gr[i] // grad_avg.lerp_ (rmsprop.py:323)
		}
	}
	sqrtAt := func(i int) T {
		v := sq[i]
		if g.Centered {
			v -= ga[i] * ga[i] // avg = sqrt(v - grad_avg²) (rmsprop.py:324)
		}
		return T(math.Sqrt(float64(v))) + eps // +eps (rmsprop.py:331)
	}
	if g.Momentum > 0 {
		// buf = m*buf + grad/avg; p -= lr*buf (rmsprop.py:337-338).
		momentumUpdate(param, gr, st.MomentumBuffer.Data(), sqrtAt, g)
		return
	}
	for i := range gr {
		param[i] -= T(g.LR) * gr[i] / sqrtAt(i)
	}
}

// momentumUpdate applies buf = m*buf + grad/avg; p -= lr*buf
// (rmsprop.py:337-338) with avg already advanced.
func momentumUpdate[T realFloat](param, gr, buf []T, sqrtAt func(int) T, g Hyper) {
	m := T(g.Momentum)
	for i := range gr {
		buf[i] = m*buf[i] + gr[i]/sqrtAt(i)
		param[i] -= T(g.LR) * buf[i]
	}
}
