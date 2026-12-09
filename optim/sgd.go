package optim

import "github.com/aixfoundry/gotorch"

// sgdState is the per-param SGD state (sgd.py state["momentum_buffer"]).
type sgdState[T gotorch.Float] struct {
	MomentumBuffer *gotorch.Tensor[T]
}

// SGD is stochastic gradient descent with optional momentum, transcribed from
// torch/optim/sgd.py (single-tensor path, _single_tensor_sgd).
type SGD[T gotorch.Float] struct {
	groups []ParamGroup[T]
	State  map[*gotorch.Tensor[T]]sgdState[T]
}

// NewSGD wraps params into one group, overriding the sgd.py defaults with opts.
// It panics on invalid hyperparameters, mirroring PyTorch's ValueError. T is
// inferred from params at float32 call sites.
func NewSGD[T gotorch.Float](params []*gotorch.Tensor[T], opts ...GroupOption) *SGD[T] {
	return NewSGDGroups(Hyper{}, []ParamGroup[T]{Group(params, opts...)})
}

// NewSGDGroups builds SGD over several groups with distinct hyperparameters.
// An explicit field on defaults replaces the sgd.py value; each group then
// inherits whatever it leaves unset.
func NewSGDGroups[T gotorch.Float](defaults Hyper, groups []ParamGroup[T]) *SGD[T] {
	base := sgdDefaults().overlay(defaults)
	o := &SGD[T]{State: map[*gotorch.Tensor[T]]sgdState[T]{}}
	for _, g := range groups {
		rg := ParamGroup[T]{Hyper: base.overlay(g.Hyper), Params: g.Params}
		checkRate("learning rate", rg.LR)
		checkRate("momentum value", rg.Momentum)
		checkRate("weight_decay value", rg.WeightDecay)
		checkRate("dampening value", rg.Dampening)
		if rg.Dampening > 1 {
			panic("optim: dampening must be in [0, 1]")
		}
		// sgd.py:66-67: Nesterov needs momentum and zero dampening, otherwise
		// the update silently differs from the documented algorithm.
		if rg.Nesterov && (rg.Momentum <= 0 || rg.Dampening != 0) {
			panic("optim: Nesterov momentum requires a momentum and zero dampening")
		}
		o.groups = append(o.groups, rg)
	}
	checkGroups(o.groups)
	return o
}

// sgdDefaults returns the sgd.py constructor defaults (sgd.py:55-65).
func sgdDefaults() Hyper { return Hyper{LR: 1e-3} }

// Groups exposes the live groups (Optimizer interface).
func (o *SGD[T]) Groups() []ParamGroup[T] { return o.groups }

// Step performs one update per param and returns the closure's loss. closure
// re-evaluates the model before the step (sgd.py:116-119) and may be nil.
func (o *SGD[T]) Step(closure func() float64) float64 {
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
func (o *SGD[T]) ZeroGrad() { zeroGrad(o.groups) }

// stepParam applies one _single_tensor_sgd update to p. Params without a grad
// are skipped (p.grad is None filters them out, sgd.py:91).
func (o *SGD[T]) stepParam(p *gotorch.Tensor[T], g Hyper) {
	grad := p.Grad()
	if grad == nil {
		return
	}
	param := p.Data()
	n := len(param)
	// g_t = grad, then maximize (sgd.py:346) and weight decay (sgd.py:348-357).
	// Copied so the stored .grad is left untouched.
	gr := make([]T, n)
	copy(gr, grad.Data())
	if g.Maximize {
		for i := range gr {
			gr[i] = -gr[i]
		}
	}
	if g.WeightDecay != 0 {
		wd := T(g.WeightDecay)
		for i := range gr {
			gr[i] += wd * param[i]
		}
	}
	if g.Momentum != 0 {
		st := o.State[p]
		if st.MomentumBuffer == nil {
			// Lazy first step: the buffer starts as g_t and is not dampened
			// (sgd.py:362-364).
			buf := make([]T, n)
			copy(buf, gr)
			st.MomentumBuffer = mustTensor(buf, p.Shape())
		} else {
			// buf = momentum*buf + (1-dampening)*g_t (sgd.py:366).
			buf := st.MomentumBuffer.Data()
			m := T(g.Momentum)
			inv := T(1 - g.Dampening)
			for i := range buf {
				buf[i] = buf[i]*m + gr[i]*inv
			}
		}
		o.State[p] = st
		buf := st.MomentumBuffer.Data()
		if g.Nesterov {
			m := T(g.Momentum)
			for i := range gr {
				gr[i] += m * buf[i] // g_t + momentum*buf (sgd.py:369)
			}
		} else {
			copy(gr, buf) // without Nesterov the buffer is the update (sgd.py:371)
		}
	}
	lr := T(g.LR)
	for i := range param {
		param[i] -= lr * gr[i] // p -= lr*g_t (sgd.py:381)
	}
}
