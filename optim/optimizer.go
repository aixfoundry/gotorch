package optim

import (
	"fmt"

	"github.com/aixfoundry/gotorch"
)

// Optimizer is the uniform surface over the eleven group-based optimizers
// (optimizer.py Optimizer: step/zero_grad/state_dict/load_state_dict, plus a
// Groups accessor for schedulers and introspection). LBFGS deliberately does
// not implement it: its Step requires a closure (lbfgs.py:348-355 — closure
// is a positional, mandatory argument; lbfgs.go panics on nil), so the
// interface's "closure may be nil, loss 0" convention (sgd.py:116-119,
// adam.py:216-228) does not hold for it. Drive LBFGS through its concrete
// type.
type Optimizer interface {
	// Step performs one update and returns the closure's loss, or 0 when
	// closure is nil.
	Step(closure func() float64) float64
	// ZeroGrad resets every optimized param's grad to nil.
	ZeroGrad()
	// Groups exposes the live parameter groups (schedulers write LR here).
	Groups() []ParamGroup
	// StateDict serializes the optimizer state (tensor entries only).
	StateDict() StateDict
	// LoadStateDict replaces state from sd, strictly validating names,
	// types and shapes.
	LoadStateDict(StateDict) error
}

// ParamGroup is one optimizer parameter group (optimizer.py add_param_group).
// Hyperparameters the caller leaves unset inherit the optimizer defaults, as in
// Python's dict.setdefault (optimizer.py:1242-1248). The set mask records which
// fields were assigned explicitly, so a zero value means "inherit", not "zero"
// (a group asking for weight_decay 0 must be able to override a nonzero default).
// Build groups with Group/Defaults or the With* options: struct-literal field
// writes bypass the mask and are therefore treated as inherited.
type ParamGroup struct {
	Params []*gotorch.Tensor[float32]

	LR            float64    // learning rate
	Momentum      float64    // SGD momentum factor
	WeightDecay   float64    // coupled L2 penalty, or decoupled decay in AdamW
	Dampening     float64    // SGD dampening
	Nesterov      bool       // SGD Nesterov momentum
	Maximize      bool       // ascend the objective instead of descending
	Betas         [2]float64 // Adam-family beta1, beta2
	Eps           float64    // Adam-family epsilon
	Amsgrad       bool       // Adam AMSGrad variant
	LRDecay       float64    // Adagrad learning-rate decay
	InitialAccum  float64    // Adagrad initial accumulator value
	Alpha         float64    // RMSprop / ASGD smoothing constant
	Rho           float64    // Adadelta decay rate
	Lambd         float64    // ASGD decay term
	T0            float64    // ASGD start of the mu schedule
	Centered      bool       // RMSprop centered variant
	MomentumDecay float64    // NAdam momentum-dampening decay
	DecoupledWD   bool       // NAdam / RAdam decoupled weight decay
	Etas          [2]float64 // Rprop (etaminus, etaplus)
	StepSizes     [2]float64 // Rprop (step_size_min, step_size_max)

	set fieldSet
}

type fieldSet uint32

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
	setLRDecay
	setInitialAccum
	setAlpha
	setRho
	setLambd
	setT0
	setCentered
	setMomentumDecay
	setDecoupledWD
	setEtas
	setStepSizes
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

// WithLRDecay sets the Adagrad learning-rate decay.
func WithLRDecay(v float64) GroupOption {
	return func(g *ParamGroup) { g.LRDecay, g.set = v, g.set|setLRDecay }
}

// WithInitialAccum sets the Adagrad initial accumulator value.
func WithInitialAccum(v float64) GroupOption {
	return func(g *ParamGroup) { g.InitialAccum, g.set = v, g.set|setInitialAccum }
}

// WithAlpha sets the RMSprop/ASGD smoothing constant.
func WithAlpha(v float64) GroupOption {
	return func(g *ParamGroup) { g.Alpha, g.set = v, g.set|setAlpha }
}

// WithRho sets the Adadelta decay rate.
func WithRho(v float64) GroupOption {
	return func(g *ParamGroup) { g.Rho, g.set = v, g.set|setRho }
}

// WithLambd sets the ASGD decay term.
func WithLambd(v float64) GroupOption {
	return func(g *ParamGroup) { g.Lambd, g.set = v, g.set|setLambd }
}

// WithT0 sets the ASGD schedule start point.
func WithT0(v float64) GroupOption {
	return func(g *ParamGroup) { g.T0, g.set = v, g.set|setT0 }
}

// WithCentered enables the centered RMSprop variant.
func WithCentered(v bool) GroupOption {
	return func(g *ParamGroup) { g.Centered, g.set = v, g.set|setCentered }
}

// WithMomentumDecay sets the NAdam momentum-dampening decay.
func WithMomentumDecay(v float64) GroupOption {
	return func(g *ParamGroup) { g.MomentumDecay, g.set = v, g.set|setMomentumDecay }
}

// WithDecoupledWD enables decoupled weight decay (NAdam / RAdam).
func WithDecoupledWD(v bool) GroupOption {
	return func(g *ParamGroup) { g.DecoupledWD, g.set = v, g.set|setDecoupledWD }
}

// WithEtas sets the Rprop (etaminus, etaplus) pair.
func WithEtas(etaminus, etaplus float64) GroupOption {
	return func(g *ParamGroup) { g.Etas, g.set = [2]float64{etaminus, etaplus}, g.set|setEtas }
}

// WithStepSizes sets the Rprop (step_size_min, step_size_max) pair.
func WithStepSizes(min, max float64) GroupOption {
	return func(g *ParamGroup) { g.StepSizes, g.set = [2]float64{min, max}, g.set|setStepSizes }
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
	if o.set&setLRDecay != 0 {
		g.LRDecay = o.LRDecay
	}
	if o.set&setInitialAccum != 0 {
		g.InitialAccum = o.InitialAccum
	}
	if o.set&setAlpha != 0 {
		g.Alpha = o.Alpha
	}
	if o.set&setRho != 0 {
		g.Rho = o.Rho
	}
	if o.set&setLambd != 0 {
		g.Lambd = o.Lambd
	}
	if o.set&setT0 != 0 {
		g.T0 = o.T0
	}
	if o.set&setCentered != 0 {
		g.Centered = o.Centered
	}
	if o.set&setMomentumDecay != 0 {
		g.MomentumDecay = o.MomentumDecay
	}
	if o.set&setDecoupledWD != 0 {
		g.DecoupledWD = o.DecoupledWD
	}
	if o.set&setEtas != 0 {
		g.Etas = o.Etas
	}
	if o.set&setStepSizes != 0 {
		g.StepSizes = o.StepSizes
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

// Interface conformance for the eleven group-based optimizers. LBFGS is
// intentionally absent — see the Optimizer doc comment.
var (
	_ Optimizer = (*SGD)(nil)
	_ Optimizer = (*Adam)(nil)
	_ Optimizer = (*AdamW)(nil)
	_ Optimizer = (*Adagrad)(nil)
	_ Optimizer = (*RMSProp)(nil)
	_ Optimizer = (*Adadelta)(nil)
	_ Optimizer = (*Adamax)(nil)
	_ Optimizer = (*ASGD)(nil)
	_ Optimizer = (*NAdam)(nil)
	_ Optimizer = (*RAdam)(nil)
	_ Optimizer = (*Rprop)(nil)
)
