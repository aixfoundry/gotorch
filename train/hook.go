package train

import "fmt"

// FitHook receives training-loop events. OnStep fires after every optimizer
// step — high-frequency by design; rate limiting and heavy work are the
// implementation's responsibility. OnEpoch fires after an epoch completes
// (after eval when WithEval is set); eval is NaN without WithEval.
type FitHook[T realFloat] interface {
	// OnStart fires before an epoch's first step.
	OnStart(epoch int) error
	// OnStep receives (epoch, global step, loss) after each optimizer step.
	OnStep(epoch, step int, loss float64) error
	// OnEpoch receives the epoch (1-based), its mean training loss, and the
	// eval metric when one ran.
	OnEpoch(epoch int, trainLoss, eval float64, hasEval bool) error
}

// WithHooks registers hooks called in registration order at each event.
func WithHooks[T realFloat](hs ...FitHook[T]) FitOption[T] {
	return func(c *fitConfig[T]) { c.hooks = append(c.hooks, hs...) }
}

// callHooks runs one hook method across all hooks, wrapping errors so the
// failing hook stays identifiable.
func callHooks[T realFloat](hs []FitHook[T], f func(FitHook[T]) error) error {
	for _, h := range hs {
		if err := f(h); err != nil {
			return fmt.Errorf("hook: %w", err)
		}
	}
	return nil
}
