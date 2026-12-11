package optim

import (
	"fmt"

	"github.com/aixfoundry/gotorch"
)

// realFloat constrains the raw-arithmetic optimizers (Adagrad/Adadelta step
// kernels use T operators and T conversions valid only for concrete float
// types). R2 拓宽根包 Float 约束加入 half 味道后，这两个优化器改挂本约束
// ——实例化面与 R2 之前完全一致（Float16/BFloat16 本就不满足原 Float），
// f32/f64 语义零变化。
type realFloat interface {
	~float32 | ~float64
}

// Float constrains the float dtypes optimizers operate on. It re-exports the
// root package constraint so `Optimizer[T realFloat]` reads without an
// extra import cycle concern; realFloat and optim.Float are identical
// constraint sets.
type Float = realFloat

// Optimizer is the uniform surface over the eleven group-based optimizers
// (optimizer.py Optimizer: step/zero_grad/state_dict/load_state_dict, plus a
// Groups accessor for schedulers and introspection). LBFGS deliberately does
// not implement it: its Step requires a closure (lbfgs.py:348-355 — closure
// is a positional, mandatory argument; lbfgs.go panics on nil), so the
// interface's "closure may be nil, loss 0" convention (sgd.py:116-119,
// adam.py:216-228) does not hold for it. Drive LBFGS through its concrete
// type.
type Optimizer[T realFloat] interface {
	// Step performs one update and returns the closure's loss, or 0 when
	// closure is nil.
	Step(closure func() float64) float64
	// ZeroGrad resets every optimized param's grad to nil.
	ZeroGrad()
	// Groups exposes the live parameter groups (schedulers write LR here).
	Groups() []ParamGroup[T]
	// StateDict serializes the optimizer state (tensor entries only).
	StateDict() StateDict
	// LoadStateDict replaces state from sd, strictly validating names,
	// types and shapes.
	LoadStateDict(StateDict) error
}

// Hyper holds one parameter group's hyperparameters (optimizer.py
// add_param_group). It is dtype-independent: learning rates, betas and flags
// are float64/bool regardless of the parameter dtype, which keeps the With*
// option constructors non-generic (float32 call sites pass options unchanged
// and let New* infer T from the params).
//
// Hyperparameters the caller leaves unset inherit the optimizer defaults, as
// in Python's dict.setdefault (optimizer.py:1242-1248). The set mask records
// which fields were assigned explicitly, so a zero value means "inherit", not
// "zero" (a group asking for weight_decay 0 must be able to override a
// nonzero default). Build hyperparameter bags with Defaults/Group or the
// With* options: struct-literal field writes bypass the mask and are
// therefore treated as inherited.
type Hyper struct {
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

// ParamGroup is one optimizer parameter group: the dtype-parameterized
// parameter list plus the shared hyperparameters.
type ParamGroup[T realFloat] struct {
	Params []*gotorch.Tensor[T]
	Hyper  // embedded; g.LR etc. work unchanged

	// schedBase is the group's LR at the first scheduler construction on its
	// optimizer — the Go counterpart of torch's persistent initial_lr
	// (lr_scheduler.py:128-131 setdefault), so schedulers created after one
	// that already rewrote group.LR still snapshot the pristine rate.
	schedBase *float64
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

// GroupOption overrides one hyperparameter (Hyper, dtype-independent).
type GroupOption func(*Hyper)

// WithLR sets the learning rate.
func WithLR(v float64) GroupOption { return func(h *Hyper) { h.LR, h.set = v, h.set|setLR } }

// WithMomentum sets the SGD momentum factor.
func WithMomentum(v float64) GroupOption {
	return func(h *Hyper) { h.Momentum, h.set = v, h.set|setMomentum }
}

// WithWeightDecay sets the L2 penalty (coupled) or AdamW decay strength.
func WithWeightDecay(v float64) GroupOption {
	return func(h *Hyper) { h.WeightDecay, h.set = v, h.set|setWeightDecay }
}

// WithDampening sets SGD momentum dampening.
func WithDampening(v float64) GroupOption {
	return func(h *Hyper) { h.Dampening, h.set = v, h.set|setDampening }
}

// WithNesterov enables or disables Nesterov momentum.
func WithNesterov(v bool) GroupOption {
	return func(h *Hyper) { h.Nesterov, h.set = v, h.set|setNesterov }
}

// WithMaximize ascends the objective instead of descending it.
func WithMaximize(v bool) GroupOption {
	return func(h *Hyper) { h.Maximize, h.set = v, h.set|setMaximize }
}

// WithBetas sets the Adam exponential decay rates.
func WithBetas(beta1, beta2 float64) GroupOption {
	return func(h *Hyper) { h.Betas, h.set = [2]float64{beta1, beta2}, h.set|setBetas }
}

// WithEps sets the Adam epsilon added to the denominator.
func WithEps(v float64) GroupOption { return func(h *Hyper) { h.Eps, h.set = v, h.set|setEps } }

// WithAmsgrad enables or disables the Adam AMSGrad variant.
func WithAmsgrad(v bool) GroupOption {
	return func(h *Hyper) { h.Amsgrad, h.set = v, h.set|setAmsgrad }
}

// WithLRDecay sets the Adagrad learning-rate decay.
func WithLRDecay(v float64) GroupOption {
	return func(h *Hyper) { h.LRDecay, h.set = v, h.set|setLRDecay }
}

// WithInitialAccum sets the Adagrad initial accumulator value.
func WithInitialAccum(v float64) GroupOption {
	return func(h *Hyper) { h.InitialAccum, h.set = v, h.set|setInitialAccum }
}

// WithAlpha sets the RMSprop/ASGD smoothing constant.
func WithAlpha(v float64) GroupOption {
	return func(h *Hyper) { h.Alpha, h.set = v, h.set|setAlpha }
}

// WithRho sets the Adadelta decay rate.
func WithRho(v float64) GroupOption {
	return func(h *Hyper) { h.Rho, h.set = v, h.set|setRho }
}

// WithLambd sets the ASGD decay term.
func WithLambd(v float64) GroupOption {
	return func(h *Hyper) { h.Lambd, h.set = v, h.set|setLambd }
}

// WithT0 sets the ASGD schedule start point.
func WithT0(v float64) GroupOption {
	return func(h *Hyper) { h.T0, h.set = v, h.set|setT0 }
}

// WithCentered enables the centered RMSprop variant.
func WithCentered(v bool) GroupOption {
	return func(h *Hyper) { h.Centered, h.set = v, h.set|setCentered }
}

// WithMomentumDecay sets the NAdam momentum-dampening decay.
func WithMomentumDecay(v float64) GroupOption {
	return func(h *Hyper) { h.MomentumDecay, h.set = v, h.set|setMomentumDecay }
}

// WithDecoupledWD enables decoupled weight decay (NAdam / RAdam).
func WithDecoupledWD(v bool) GroupOption {
	return func(h *Hyper) { h.DecoupledWD, h.set = v, h.set|setDecoupledWD }
}

// WithEtas sets the Rprop (etaminus, etaplus) pair.
func WithEtas(etaminus, etaplus float64) GroupOption {
	return func(h *Hyper) { h.Etas, h.set = [2]float64{etaminus, etaplus}, h.set|setEtas }
}

// WithStepSizes sets the Rprop (step_size_min, step_size_max) pair.
func WithStepSizes(min, max float64) GroupOption {
	return func(h *Hyper) { h.StepSizes, h.set = [2]float64{min, max}, h.set|setStepSizes }
}

// Defaults builds an optimizer-defaults hyperparameter bag (a Hyper without
// params). The return type keeps the historical name.
func Defaults(opts ...GroupOption) Hyper {
	var h Hyper
	for _, o := range opts {
		o(&h)
	}
	return h
}

// Group wraps params into a single group, overriding only opts.
func Group[T realFloat](params []*gotorch.Tensor[T], opts ...GroupOption) ParamGroup[T] {
	g := ParamGroup[T]{Hyper: Defaults(opts...), Params: params}
	return g
}

// overlay copies o's explicitly-set hyperparameters onto h.
func (h Hyper) overlay(o Hyper) Hyper {
	if o.set&setLR != 0 {
		h.LR = o.LR
	}
	if o.set&setMomentum != 0 {
		h.Momentum = o.Momentum
	}
	if o.set&setWeightDecay != 0 {
		h.WeightDecay = o.WeightDecay
	}
	if o.set&setDampening != 0 {
		h.Dampening = o.Dampening
	}
	if o.set&setNesterov != 0 {
		h.Nesterov = o.Nesterov
	}
	if o.set&setMaximize != 0 {
		h.Maximize = o.Maximize
	}
	if o.set&setBetas != 0 {
		h.Betas = o.Betas
	}
	if o.set&setEps != 0 {
		h.Eps = o.Eps
	}
	if o.set&setAmsgrad != 0 {
		h.Amsgrad = o.Amsgrad
	}
	if o.set&setLRDecay != 0 {
		h.LRDecay = o.LRDecay
	}
	if o.set&setInitialAccum != 0 {
		h.InitialAccum = o.InitialAccum
	}
	if o.set&setAlpha != 0 {
		h.Alpha = o.Alpha
	}
	if o.set&setRho != 0 {
		h.Rho = o.Rho
	}
	if o.set&setLambd != 0 {
		h.Lambd = o.Lambd
	}
	if o.set&setT0 != 0 {
		h.T0 = o.T0
	}
	if o.set&setCentered != 0 {
		h.Centered = o.Centered
	}
	if o.set&setMomentumDecay != 0 {
		h.MomentumDecay = o.MomentumDecay
	}
	if o.set&setDecoupledWD != 0 {
		h.DecoupledWD = o.DecoupledWD
	}
	if o.set&setEtas != 0 {
		h.Etas = o.Etas
	}
	if o.set&setStepSizes != 0 {
		h.StepSizes = o.StepSizes
	}
	return h
}

// zeroGrad resets every group's gradients to nil (optimizer.py:1109-1113,
// set_to_none=True).
func zeroGrad[T realFloat](groups []ParamGroup[T]) {
	for _, g := range groups {
		for _, p := range g.Params {
			p.ZeroGrad()
		}
	}
}

// checkGroups rejects a param appearing in more than one group
// (optimizer.py:1271-1272), which would otherwise be stepped twice.
func checkGroups[T realFloat](groups []ParamGroup[T]) {
	seen := map[*gotorch.Tensor[T]]bool{}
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
func mustTensor[T realFloat](data []T, shape []int) *gotorch.Tensor[T] {
	t, err := gotorch.New(data, shape...)
	if err != nil {
		panic("optim: " + err.Error())
	}
	return t
}

func zerosLike[T realFloat](p *gotorch.Tensor[T]) *gotorch.Tensor[T] {
	t, err := gotorch.Zeros[T](p.Shape()...)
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
	_ Optimizer[float32] = (*SGD[float32])(nil)
	_ Optimizer[float32] = (*Adam[float32])(nil)
	_ Optimizer[float32] = (*AdamW[float32])(nil)
	_ Optimizer[float32] = (*Adagrad[float32])(nil)
	_ Optimizer[float32] = (*RMSProp[float32])(nil)
	_ Optimizer[float32] = (*Adadelta[float32])(nil)
	_ Optimizer[float32] = (*Adamax[float32])(nil)
	_ Optimizer[float32] = (*ASGD[float32])(nil)
	_ Optimizer[float32] = (*NAdam[float32])(nil)
	_ Optimizer[float32] = (*RAdam[float32])(nil)
	_ Optimizer[float32] = (*Rprop[float32])(nil)
	_ Optimizer[float64] = (*SGD[float64])(nil)
	_ Optimizer[float64] = (*Adam[float64])(nil)
)
