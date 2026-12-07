package optim

import (
	"fmt"

	"github.com/aixfoundry/gotorch"
)

// ParamGroup is one optimizer parameter group (optimizer.py add_param_group).
// Hyperparameters the caller leaves unset inherit the optimizer defaults, as in
// Python's dict.setdefault (optimizer.py:1242-1248). The set mask records which
// fields were assigned explicitly, so a zero value means "inherit", not "zero"
// (a group asking for weight_decay 0 must be able to override a nonzero default).
// Build groups with Group/Defaults or the With* options: struct-literal field
// writes bypass the mask and are therefore treated as inherited.
type ParamGroup struct {
	Params []*gotorch.Tensor[float32]

	LR          float64    // learning rate
	Momentum    float64    // SGD momentum factor
	WeightDecay float64    // coupled L2 penalty, or decoupled decay in AdamW
	Dampening   float64    // SGD dampening
	Nesterov    bool       // SGD Nesterov momentum
	Maximize    bool       // ascend the objective instead of descending
	Betas       [2]float64 // Adam beta1, beta2
	Eps         float64    // Adam epsilon
	Amsgrad     bool       // Adam AMSGrad variant

	set fieldSet
}

type fieldSet uint16

const (
	setLR fieldSet = 1 << iota
	setMomentum
	setWeightDecay
	setDampening
	setNesterov
	setMaximize
	setBetas
	setEps
	setAmsgrad
)

// GroupOption overrides one hyperparameter of a ParamGroup.
type GroupOption func(*ParamGroup)

// WithLR sets the learning rate.
func WithLR(v float64) GroupOption { return func(g *ParamGroup) { g.LR, g.set = v, g.set|setLR } }

// WithMomentum sets the SGD momentum factor.
func WithMomentum(v float64) GroupOption {
	return func(g *ParamGroup) { g.Momentum, g.set = v, g.set|setMomentum }
}

// WithWeightDecay sets the L2 penalty (coupled) or AdamW decay strength.
func WithWeightDecay(v float64) GroupOption {
	return func(g *ParamGroup) { g.WeightDecay, g.set = v, g.set|setWeightDecay }
}

// WithDampening sets SGD momentum dampening.
func WithDampening(v float64) GroupOption {
	return func(g *ParamGroup) { g.Dampening, g.set = v, g.set|setDampening }
}

// WithNesterov enables or disables Nesterov momentum.
func WithNesterov(v bool) GroupOption {
	return func(g *ParamGroup) { g.Nesterov, g.set = v, g.set|setNesterov }
}

// WithMaximize ascends the objective instead of descending it.
func WithMaximize(v bool) GroupOption {
	return func(g *ParamGroup) { g.Maximize, g.set = v, g.set|setMaximize }
}

// WithBetas sets the Adam exponential decay rates.
func WithBetas(beta1, beta2 float64) GroupOption {
	return func(g *ParamGroup) { g.Betas, g.set = [2]float64{beta1, beta2}, g.set|setBetas }
}

// WithEps sets the Adam epsilon added to the denominator.
func WithEps(v float64) GroupOption { return func(g *ParamGroup) { g.Eps, g.set = v, g.set|setEps } }

// WithAmsgrad enables or disables the Adam AMSGrad variant.
func WithAmsgrad(v bool) GroupOption {
	return func(g *ParamGroup) { g.Amsgrad, g.set = v, g.set|setAmsgrad }
}

// Defaults builds an optimizer-defaults bag (a ParamGroup without params).
func Defaults(opts ...GroupOption) ParamGroup {
	var g ParamGroup
	for _, o := range opts {
		o(&g)
	}
	return g
}

// Group wraps params into a single group, overriding only opts.
func Group(params []*gotorch.Tensor[float32], opts ...GroupOption) ParamGroup {
	g := Defaults(opts...)
	g.Params = params
	return g
}

// overlay copies o's explicitly-set hyperparameters onto g.
func (g ParamGroup) overlay(o ParamGroup) ParamGroup {
	if o.set&setLR != 0 {
		g.LR = o.LR
	}
	if o.set&setMomentum != 0 {
		g.Momentum = o.Momentum
	}
	if o.set&setWeightDecay != 0 {
		g.WeightDecay = o.WeightDecay
	}
	if o.set&setDampening != 0 {
		g.Dampening = o.Dampening
	}
	if o.set&setNesterov != 0 {
		g.Nesterov = o.Nesterov
	}
	if o.set&setMaximize != 0 {
		g.Maximize = o.Maximize
	}
	if o.set&setBetas != 0 {
		g.Betas = o.Betas
	}
	if o.set&setEps != 0 {
		g.Eps = o.Eps
	}
	if o.set&setAmsgrad != 0 {
		g.Amsgrad = o.Amsgrad
	}
	return g
}

// zeroGrad resets every group's gradients to nil (optimizer.py:1109-1113,
// set_to_none=True is the default).
func zeroGrad(groups []ParamGroup) {
	for _, g := range groups {
		for _, p := range g.Params {
			p.ZeroGrad()
		}
	}
}

// checkGroups rejects a param appearing in more than one group
// (optimizer.py:1271-1272), which would otherwise be stepped twice.
func checkGroups(groups []ParamGroup) {
	seen := map[*gotorch.Tensor[float32]]bool{}
	for _, g := range groups {
		for _, p := range g.Params {
			if seen[p] {
				panic("optim: some parameters appear in more than one parameter group")
			}
			seen[p] = true
		}
	}
}

// mustTensor wraps gotorch.New for a shape taken from a live tensor, where the
// only possible error is a length bug.
func mustTensor(data []float32, shape []int) *gotorch.Tensor[float32] {
	t, err := gotorch.New(data, shape...)
	if err != nil {
		panic("optim: " + err.Error())
	}
	return t
}

func zerosLike(p *gotorch.Tensor[float32]) *gotorch.Tensor[float32] {
	t, err := gotorch.Zeros[float32](p.Shape()...)
	if err != nil {
		panic("optim: " + err.Error())
	}
	return t
}

// checkRate mirrors the scalar ValueError checks in sgd.py:46-53 and
// adam.py:59-68.
func checkRate(what string, v float64) {
	if v < 0 {
		panic(fmt.Sprintf("optim: invalid %s: %v", what, v))
	}
}
