package optim

import (
	"testing"

	"github.com/aixfoundry/gotorch"
	"github.com/aixfoundry/gotorch/nn"
	"github.com/aixfoundry/gotorch/nn/initx"
)

// benchLinModel builds the y = 3x regression fixture (1×1 Linear + MSE),
// shared by the optimizer-step benches.
func benchLinModel(b *testing.B) (*nn.Linear[float32], *gotorch.Tensor[float32], *gotorch.Tensor[float32]) {
	b.Helper()
	initx.SetSeed(42)
	lin, err := nn.NewLinear[float32](1, 1, true)
	if err != nil {
		b.Fatal(err)
	}
	x, err := gotorch.New([]float32{0, 1, 2, 3}, 4, 1)
	if err != nil {
		b.Fatal(err)
	}
	tgt, err := gotorch.New([]float32{0, 3, 6, 9}, 4, 1)
	if err != nil {
		b.Fatal(err)
	}
	return lin, x, tgt
}

func benchStep(b *testing.B, opt interface {
	Step(func() float64) float64
	ZeroGrad()
}) {
	lin, x, tgt := benchLinModel(b)
	for b.Loop() {
		opt.ZeroGrad()
		out, err := lin.Forward(x)
		if err != nil {
			b.Fatal(err)
		}
		loss, err := nn.MSELoss[float32](out, tgt, nn.ReduceMean)
		if err != nil {
			b.Fatal(err)
		}
		if err := loss.Backward(nil); err != nil {
			b.Fatal(err)
		}
		opt.Step(nil)
	}
}

// BenchmarkSGDStep is one full train step (forward+loss+backward+update) on
// the 1×1 Linear regression fixture with momentum.
func BenchmarkSGDStep(b *testing.B) {
	lin, _, _ := benchLinModel(b)
	benchStep(b, NewSGD([]*gotorch.Tensor[float32]{lin.Weight(), lin.Bias()},
		WithLR(0.1), WithMomentum(0.9)))
}

// BenchmarkAdamStep is the same step under Adam(1e-3).
func BenchmarkAdamStep(b *testing.B) {
	lin, _, _ := benchLinModel(b)
	benchStep(b, NewAdam([]*gotorch.Tensor[float32]{lin.Weight(), lin.Bias()}, WithLR(1e-3)))
}
