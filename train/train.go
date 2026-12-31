package train

import (
	"errors"
	"fmt"
	"math"

	"github.com/aixfoundry/gotorch"
	"github.com/aixfoundry/gotorch/data"
	"github.com/aixfoundry/gotorch/nn"
	"github.com/aixfoundry/gotorch/optim"
)

// progressHook adapts a ProgressFunc to FitHook (WithProgress is sugar over
// WithHooks).
type progressHook[T realFloat] struct {
	fn ProgressFunc[T]
}

func (h progressHook[T]) OnStart(epoch int) error                      { return nil }
func (h progressHook[T]) OnStep(e, s int, loss float64) error          { h.fn(e, s, loss); return nil }
func (h progressHook[T]) OnEpoch(e int, tl, ev float64, he bool) error { return nil }

// ErrEmptyData is returned when a loader yields no batches.
var ErrEmptyData = errors.New("train: loader produced no batches")

// realFloat is the Fit dtype surface: the plain float flavors (optim also
// accepts half params, but half loss.Item lacks a direct float64 cast —
// half training stays manual until needed).
type realFloat interface {
	~float32 | ~float64
}

// LossFunc computes the loss tensor from a stacked (features, targets)
// batch; targets arrive as the loader's stacked target tensor.
type LossFunc[T realFloat] func(input, target *gotorch.Tensor[T]) (*gotorch.Tensor[T], error)

// MetricFunc scores one eval batch (higher = better, e.g. accuracy).
type MetricFunc[T realFloat] func(input, target *gotorch.Tensor[T]) float64

// ProgressFunc reports (epoch, global step, loss) after each optimizer step.
type ProgressFunc[T realFloat] func(epoch, step int, loss float64)

// FitResult summarizes a Fit run: per-epoch mean training loss, per-epoch
// eval metric (only with WithEval), epochs run and total optimizer steps.
type FitResult struct {
	Epochs    int
	Steps     int
	TrainLoss []float64
	Eval      []float64
}

// FitOption is one functional option of Fit.
type FitOption[T realFloat] func(*fitConfig[T])

type fitConfig[T realFloat] struct {
	loss   LossFunc[T]
	epochs int
	eval   *evalSpec[T]
	hooks  []FitHook[T]
}

type evalSpec[T realFloat] struct {
	ds     data.Dataset[T]
	metric MetricFunc[T]
}

// WithLoss sets the batch loss function (required).
func WithLoss[T realFloat](fn LossFunc[T]) FitOption[T] {
	return func(c *fitConfig[T]) { c.loss = fn }
}

// WithEpochs sets the epoch count (default 1).
func WithEpochs[T realFloat](n int) FitOption[T] {
	return func(c *fitConfig[T]) { c.epochs = n }
}

// WithEval registers a dataset + metric scored under NoGrad after each
// epoch; FitResult.Eval collects one value per epoch.
func WithEval[T realFloat](ds data.Dataset[T], metric MetricFunc[T]) FitOption[T] {
	return func(c *fitConfig[T]) { c.eval = &evalSpec[T]{ds: ds, metric: metric} }
}

// WithProgress receives (epoch, global step, loss) after every optimizer
// step — sugar over WithHooks with an OnStep-only adapter.
func WithProgress[T realFloat](fn ProgressFunc[T]) FitOption[T] {
	return func(c *fitConfig[T]) {
		c.hooks = append(c.hooks, progressHook[T]{fn: fn})
	}
}

// Fit trains model on ds via loader: the standard training loop — per batch
// opt.ZeroGrad → forward → loss → Backward → opt.Step — for WithEpochs
// rounds, WithEval scored per epoch under NoGrad, WithProgress called per
// step. It is the train.py Trainer surface reduced to the four options that
// carried their weight in the examples; checkpoint / early stop / LR
// schedules stay out (second batch).
func Fit[T realFloat](model nn.Forwarder[T], opt optim.Optimizer[T], loader *data.DataLoader[T], opts ...FitOption[T]) (FitResult, error) {
	cfg := &fitConfig[T]{epochs: 1}
	for _, o := range opts {
		o(cfg)
	}
	if cfg.loss == nil {
		return FitResult{}, errors.New("train: WithLoss is required")
	}
	if cfg.epochs < 1 {
		return FitResult{}, fmt.Errorf("train: epochs must be >= 1, got %d", cfg.epochs)
	}
	res := FitResult{Epochs: cfg.epochs}
	for epoch := 1; epoch <= cfg.epochs; epoch++ {
		if err := callHooks(cfg.hooks, func(h FitHook[T]) error { return h.OnStart(epoch) }); err != nil {
			return res, err
		}
		batches, err := loader.Batches()
		if err != nil {
			return res, err
		}
		var sum float64
		var steps int
		for x, y := range batches {
			opt.ZeroGrad()
			out, err := model.Forward(x)
			if err != nil {
				return res, fmt.Errorf("train: epoch %d step %d: forward: %w", epoch, steps+1, err)
			}
			loss, err := cfg.loss(out, y)
			if err != nil {
				return res, fmt.Errorf("train: epoch %d step %d: loss: %w", epoch, steps+1, err)
			}
			if err := loss.Backward(nil); err != nil {
				return res, fmt.Errorf("train: epoch %d step %d: backward: %w", epoch, steps+1, err)
			}
			opt.Step(nil)
			lv, err := loss.Item()
			if err != nil {
				return res, err
			}
			f := float64(lv)
			if math.IsNaN(f) || math.IsInf(f, 0) {
				return res, fmt.Errorf("train: epoch %d step %d: non-finite loss %v", epoch, steps+1, f)
			}
			sum += f
			steps++
			res.Steps++
			if err := callHooks(cfg.hooks, func(h FitHook[T]) error { return h.OnStep(epoch, res.Steps, f) }); err != nil {
				return res, err
			}
		}
		if steps == 0 {
			return res, ErrEmptyData
		}
		mean := sum / float64(steps)
		res.TrainLoss = append(res.TrainLoss, mean)
		var evalV float64
		hasEval := false
		if cfg.eval != nil {
			v, err := evaluate(model, cfg.eval, loader)
			if err != nil {
				return res, err
			}
			res.Eval = append(res.Eval, v)
			evalV, hasEval = v, true
		}
		if err := callHooks(cfg.hooks, func(h FitHook[T]) error {
			return h.OnEpoch(epoch, mean, evalV, hasEval)
		}); err != nil {
			return res, err
		}
	}
	return res, nil
}

// evaluate scores spec.ds batch by batch under NoGrad, reusing the loader
// so eval batches share the training batch geometry.
func evaluate[T realFloat](model nn.Forwarder[T], spec *evalSpec[T], loader *data.DataLoader[T]) (float64, error) {
	batches, err := loader.Batches()
	if err != nil {
		return 0, err
	}
	if mod := embeddedModule(model); mod != nil {
		mod.Train(false)
		defer mod.Train(true)
	}
	var total float64
	var n int
	for x, y := range batches {
		out := gotorch.NoGrad(func() *gotorch.Tensor[T] {
			o, ferr := model.Forward(x)
			if ferr != nil {
				return nil
			}
			return o
		})
		if out == nil {
			return 0, fmt.Errorf("train: eval forward failed")
		}
		total += spec.metric(out, y)
		n++
	}
	if n == 0 {
		return 0, ErrEmptyData
	}
	return total / float64(n), nil
}

// embeddedModule extracts the embedded *nn.Module[T] carrying the training
// flag, or nil for bare forwarders (same assertion nn containers use).
func embeddedModule[T realFloat](m nn.Forwarder[T]) *nn.Module[T] {
	ptr, ok := m.(interface{ modulePtr() *nn.Module[T] })
	if !ok {
		return nil
	}
	return ptr.modulePtr()
}
