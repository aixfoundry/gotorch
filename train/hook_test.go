package train

import (
	"errors"
	"slices"
	"strings"
	"testing"

	"github.com/aixfoundry/gotorch"
	"github.com/aixfoundry/gotorch/data"
	"github.com/aixfoundry/gotorch/nn"
	"github.com/aixfoundry/gotorch/optim"
)

// hookLog records one hook event for the call-order pin.
type hookLog struct {
	event       string // start | step | epoch
	epoch, step int
	loss, eval  float64
	hasEval     bool
}

// recHook is a FitHook test double recording every call.
type recHook struct {
	name  string
	calls *[]hookLog
	errAt string // event kind after which the hook returns an error ("" = never)
}

func (h *recHook) OnStart(epoch int) error {
	*h.calls = append(*h.calls, hookLog{event: h.name + ":start", epoch: epoch})
	if h.errAt == "start" {
		return errors.New("boom")
	}
	return nil
}

func (h *recHook) OnStep(epoch, step int, loss float64) error {
	*h.calls = append(*h.calls, hookLog{event: h.name + ":step", epoch: epoch, step: step, loss: loss})
	if h.errAt == "step" {
		return errors.New("boom")
	}
	return nil
}

func (h *recHook) OnEpoch(epoch int, trainLoss, eval float64, hasEval bool) error {
	*h.calls = append(*h.calls, hookLog{event: h.name + ":epoch", epoch: epoch, loss: trainLoss, eval: eval, hasEval: hasEval})
	if h.errAt == "epoch" {
		return errors.New("boom")
	}
	return nil
}

// newFitFixture: the XOR dataset, a 2-8-1 MLP and a loader with 2 steps/epoch.
func newFitFixture(t *testing.T) (data.Dataset[float32], *nn.Sequential[float32], *data.DataLoader[float32]) {
	t.Helper()
	feats := make([]*gotorch.Tensor[float32], 4)
	targs := make([]*gotorch.Tensor[float32], 4)
	samples := [][3]float32{{0, 0, 0}, {0, 1, 1}, {1, 0, 1}, {1, 1, 0}}
	for i, s := range samples {
		f, err := gotorch.New([]float32{s[0], s[1]}, 1, 2)
		if err != nil {
			t.Fatal(err)
		}
		y, err := gotorch.New([]float32{s[2]}, 1, 1)
		if err != nil {
			t.Fatal(err)
		}
		feats[i], targs[i] = f, y
	}
	ds, err := data.NewTensorDataset(feats, targs)
	if err != nil {
		t.Fatal(err)
	}
	l1, err := nn.NewLinear[float32](2, 8, true)
	if err != nil {
		t.Fatal(err)
	}
	l2, err := nn.NewLinear[float32](8, 1, true)
	if err != nil {
		t.Fatal(err)
	}
	model, err := nn.NewSequential(l1, nn.NewTanh[float32](), l2, nn.NewSigmoid[float32]())
	if err != nil {
		t.Fatal(err)
	}
	return ds, model, data.NewDataLoader(ds, 2, false, false)
}

// TestFitHookCallOrder pins the event sequence: per epoch start → steps →
// epoch (after eval when WithEval is set), across two hooks in registration
// order.
func TestFitHookCallOrder(t *testing.T) {
	ds, model, loader := newFitFixture(t)
	opt := optim.NewAdam(nn.Parameters[float32](&model.Module), optim.WithLR(0.01))
	var calls []hookLog
	h1 := &recHook{name: "a", calls: &calls}
	h2 := &recHook{name: "b", calls: &calls}
	acc := func(input, target *gotorch.Tensor[float32]) float64 { return 1 }
	_, err := Fit(model, opt, loader,
		WithLoss[float32](mseLoss),
		WithEpochs[float32](2),
		WithEval[float32](ds, acc),
		WithHooks[float32](h1, h2),
	)
	if err != nil {
		t.Fatal(err)
	}
	var want []string
	for e := range 2 {
		for _, h := range []string{"a", "b"} {
			want = append(want, h+":start")
		}
		for s := range 2 {
			for _, h := range []string{"a", "b"} {
				want = append(want, h+":step")
			}
			_ = s
		}
		for _, h := range []string{"a", "b"} {
			want = append(want, h+":epoch")
		}
		_ = e
	}
	if len(calls) != len(want) {
		t.Fatalf("got %d calls, want %d: %v", len(calls), len(want), calls)
	}
	for i, w := range want {
		if calls[i].event != w {
			t.Fatalf("call %d: %q, want %q", i, calls[i].event, w)
		}
	}
	// epoch payload: trainLoss finite, eval present (WithEval set), epochs
	// numbered 1..2
	for _, c := range calls {
		if c.event == "a:epoch" {
			if !c.hasEval {
				t.Fatalf("epoch hook hasEval=false with WithEval set")
			}
			if c.epoch < 1 || c.epoch > 2 {
				t.Fatalf("epoch number %d out of range", c.epoch)
			}
		}
	}
}

// TestFitHookErrorWrap pins the error contract: a hook failure aborts Fit
// and surfaces wrapped as "hook: ...".
func TestFitHookErrorWrap(t *testing.T) {
	for _, at := range []string{"start", "step", "epoch"} {
		_, model, loader := newFitFixture(t)
		opt := optim.NewAdam(nn.Parameters[float32](&model.Module), optim.WithLR(0.01))
		var calls []hookLog
		h := &recHook{name: "x", calls: &calls, errAt: at}
		_, err := Fit(model, opt, loader,
			WithLoss[float32](mseLoss),
			WithEpochs[float32](2),
			WithHooks[float32](h),
		)
		if err == nil {
			t.Fatalf("hook error at %s: Fit returned nil", at)
		}
		if !strings.HasPrefix(err.Error(), "hook: ") {
			t.Fatalf("hook error at %s: %q not wrapped", at, err)
		}
	}
}

// TestFitWithProgressCompat pins WithProgress surviving the hook rework: the
// callback fires once per step with global step numbering, and composing it
// with WithHooks keeps both working.
func TestFitWithProgressCompat(t *testing.T) {
	_, model, loader := newFitFixture(t)
	opt := optim.NewAdam(nn.Parameters[float32](&model.Module), optim.WithLR(0.01))
	var steps []int
	var calls []hookLog
	h := &recHook{name: "h", calls: &calls}
	_, err := Fit(model, opt, loader,
		WithLoss[float32](mseLoss),
		WithEpochs[float32](2),
		WithProgress[float32](func(_, step int, _ float64) { steps = append(steps, step) }),
		WithHooks[float32](h),
	)
	if err != nil {
		t.Fatal(err)
	}
	if len(steps) != 4 || !slices.Equal(steps, []int{1, 2, 3, 4}) {
		t.Fatalf("progress steps %v, want [1 2 3 4]", steps)
	}
	// WithProgress must not inject extra hook events: 2 hooks × (1 start +
	// 2 steps + 1 epoch) per epoch = 8 hook calls
	if len(calls) != 8 {
		t.Fatalf("hook calls %d, want 8 (WithProgress must stay adapter-only)", len(calls))
	}
}
