package gotorch

import (
	"fmt"
	"math"
	"math/rand/v2"
)

// This file completes the core-domain API surface mapped from PyTorch
// (torch/__init__.py): grad-mode context helpers, root-generator state
// export/import, and the AMP loss scaler. It deliberately does not touch
// creation.go or autograd.go; the RNG wiring below re-binds the existing
// rootRand variable in place (same package) without editing its file.

// rootPCG is the concrete PCG source behind rootRand once this package's
// init runs. Holding the reference is what makes GetRNGState/SetRNGState
// possible: math/rand/v2.PCG serialises its 128-bit state via
// MarshalBinary/UnmarshalBinary (PyTorch serialises the CPU generator state
// into a ByteTensor for torch.get_rng_state).
var rootPCG = rand.NewPCG(0x5EED, 0)

// init re-binds rootRand to rootPCG with the identical seed creation.go
// used, so the sampling stream is unchanged while the source becomes
// snapshotable. init runs after every package-level variable, so this
// reliably replaces the rand.New(rand.NewPCG(0x5EED, 0)) from creation.go.
func init() { rootRand = rand.New(rootPCG) }

// EnableGrad runs fn with recording enabled and restores the previous mode
// (torch.enable_grad). Nested inside NoGrad it locally re-enables graph
// building — verified against PyTorch 2.12.1: the closure output carries a
// grad_fn. Symmetric with NoGrad.
func EnableGrad[V any](fn func() V) V {
	saved := gradMode
	gradMode = true
	defer func() { gradMode = saved }()
	return fn()
}

// ManualSeed re-seeds the root generator (torch.manual_seed). Unlike the
// legacy Seed, it routes through rootPCG so the generator stays bound to
// the snapshotable source; new code should prefer it.
func ManualSeed(seed int64) {
	rootPCG.Seed(2, uint64(seed))
	rootRand = rand.New(rootPCG)
}

// GetRNGState snapshots the root generator's full 128-bit PCG state
// (torch.get_rng_state). Feeding it to SetRNGState later resumes the stream
// bit-for-bit. The state is the 16-byte PCG payload packed into int64
// pairs (high word, low word per slot).
func GetRNGState() ([]int64, error) {
	b, err := rootPCG.AppendBinary(make([]byte, 0, 20))
	if err != nil {
		return nil, fmt.Errorf("gotorch: get_rng_state: %w", err)
	}
	if len(b) != 20 {
		return nil, fmt.Errorf("gotorch: get_rng_state: unexpected %d-byte PCG encoding", len(b))
	}
	out := make([]int64, 2)
	for i := range out {
		off := 4 + 8*i
		var u uint64
		for k := range 8 {
			u = u<<8 | uint64(b[off+k])
		}
		out[i] = int64(u)
	}
	return out, nil
}

// SetRNGState restores a snapshot taken by GetRNGState (torch.set_rng_state).
func SetRNGState(state []int64) error {
	if len(state) != 2 {
		return fmt.Errorf("gotorch: set_rng_state: want 2 int64 slots, got %d", len(state))
	}
	b := make([]byte, 0, 20)
	b = append(b, "pcg:"...)
	for _, v := range state {
		u := uint64(v)
		for k := 7; k >= 0; k-- {
			b = append(b, byte(u>>(8*uint(k))))
		}
	}
	if err := rootPCG.UnmarshalBinary(b); err != nil {
		return fmt.Errorf("gotorch: set_rng_state: %w", err)
	}
	rootRand = rand.New(rootPCG)
	return nil
}

// GradScaler implements loss scaling without half-precision support
// (torch.amp.GradScaler): Scaled multiplies the loss by the current scale
// (differentiable — the backward of mul-by-constant divides the gradient by
// the scale), Unscale divides leaf gradients back, and Step skips the
// optimizer when any unscaled gradient is non-finite, exactly like the
// torch overflow path. Because this repo has no float16 dtype there is no
// real overflow source; non-finite gradients can still appear (user-injected
// losses, divergence) and the skip logic is implemented and tested.
type GradScaler[T Float] struct {
	scale          float64
	growthFactor   float64
	backoffFactor  float64
	growthInterval int
	stepsSinceGrow int
	foundInf       bool
}

// NewGradScaler builds a scaler (torch.amp.GradScaler(init_scale=,
// growth_factor=, backoff_factor=, growth_interval=)). growthInterval <= 0
// falls back to torch's default of 100.
func NewGradScaler[T Float](initScale, growthFactor, backoffFactor float64, growthInterval int) *GradScaler[T] {
	if growthInterval <= 0 {
		growthInterval = 100
	}
	return &GradScaler[T]{
		scale:          initScale,
		growthFactor:   growthFactor,
		backoffFactor:  backoffFactor,
		growthInterval: growthInterval,
	}
}

// Scale returns the current scale (torch.amp.GradScaler.get_scale).
func (s *GradScaler[T]) Scale() float64 { return s.scale }

// Scaled multiplies loss by the current scale (scaler.scale(loss)). The
// multiply is recorded, so backward through the scaled loss produces
// scale-times gradients on leaves — the torch contract this scaler exists
// for.
func (s *GradScaler[T]) Scaled(loss *Tensor[T]) (*Tensor[T], error) {
	k, err := FullLike(loss, fromFloat64[T](s.scale))
	if err != nil {
		return nil, err
	}
	return Mul(loss, k)
}

// Unscale divides every leaf gradient by the scale in place
// (scaler.unscale_) and records whether any gradient is non-finite. Grads
// are plain buffers (no graph), so the data is rewritten directly.
func (s *GradScaler[T]) Unscale(params []*Tensor[T]) {
	s.foundInf = false
	for _, p := range params {
		g := p.Impl.Grad
		if g == nil {
			continue
		}
		d := g.Impl.Data
		inv := fromFloat64[T](1 / s.scale)
		for i := range d {
			d[i] = arith[T]().mul(d[i], inv)
		}
		if !s.foundInf {
			for _, v := range d {
				if math.IsInf(asFloat64(v), 0) || math.IsNaN(asFloat64(v)) {
					s.foundInf = true
					break
				}
			}
		}
	}
}

// Step unscales and runs one optimizer update (scaler.step). The optimizer
// is described structurally (Step/ZeroGrad) instead of via optim.Optimizer
// to avoid a root→optim import cycle; *optim.SGD[T] and friends satisfy it.
// When Unscale saw a non-finite gradient the step is skipped (weights do not
// move) and the gradients are zeroed, mirroring torch. Returns whether the
// optimizer stepped.
func (s *GradScaler[T]) Step(o interface {
	Step(closure func() float64) float64
	ZeroGrad()
}) bool {
	if s.foundInf {
		o.ZeroGrad()
		return false
	}
	o.Step(nil)
	return true
}

// Update adjusts the scale from the last Step's found_inf flag
// (scaler.update): ×growthFactor after growthInterval clean steps,
// ×backoffFactor on any non-finite step.
func (s *GradScaler[T]) Update() {
	if s.foundInf {
		s.scale *= s.backoffFactor
		s.stepsSinceGrow = 0
		return
	}
	s.stepsSinceGrow++
	if s.stepsSinceGrow >= s.growthInterval {
		s.scale *= s.growthFactor
		s.stepsSinceGrow = 0
	}
}

// Must returns t and panics on err — the (t, err) idiom compressed for
// examples, tests and REPL-style code (E5b-A: eager errors already carry
// full call-site context, so sticky-error chains buy no additional
// diagnostics here; production code should handle errors explicitly).
func Must[T DType](t *Tensor[T], err error) *Tensor[T] {
	if err != nil {
		panic(err)
	}
	return t
}

// MustErr panics on err — the error-only companion of Must (Backward/Step
// and friends). Same usage boundary as Must.
func MustErr(err error) {
	if err != nil {
		panic(err)
	}
}

// DebugSink 调试用驻留张量 dump 钩子（gpu 包 init 注入实现，nil = 无操作）。
var DebugSink func(name string, t *Tensor[float32])

// DebugDump name 非空时经 DebugSink dump（仅 float32）。
func DebugDump[T DType](name string, t *Tensor[T]) {
	if DebugSink == nil || name == "" {
		return
	}
	if f, ok := any(t).(*Tensor[float32]); ok {
		DebugSink(name, f)
	}
}
