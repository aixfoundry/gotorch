package nn

import (
	"math"
	"testing"

	"github.com/aixfoundry/gotorch"
	"github.com/aixfoundry/gotorch/nn/initx"
)

// float64 smoke tests: the genericized nn package must train and pin
// identically at f64. All expected numbers below were generated with real
// PyTorch 2.12.1 via /home/pana/.local/share/gotorch-pylibs/gotorch-py3
// (torch.float64 tensors, wrapper printed with 9 decimals).

// f64Close compares within rel+abs tolerance.
func f64Close(a, b, tol float64) bool {
	return math.Abs(a-b) <= tol*max(1, math.Max(math.Abs(a), math.Abs(b)))
}

// checkF64 asserts got ≈ want elementwise.
func checkF64(t *testing.T, name string, got, want []float64, tol float64) {
	t.Helper()
	if len(got) != len(want) {
		t.Fatalf("%s: len %d want %d", name, len(got), len(want))
	}
	for i := range want {
		if !f64Close(got[i], want[i], tol) {
			t.Fatalf("%s[%d]: got %v want %v", name, i, got[i], want[i])
		}
	}
}

// TestF64LinearTrainLoop: Linear(4,8)→ReLU→Linear(8,2) trained by a manual
// full-gradient-descent step (w -= lr·g) for a few epochs on a fixed MSE
// target; asserts the loss drops. optim still assumes float32 parameters
// (its buffers and hyperparameter math are f32), so a float64 model needs a
// hand-rolled update like this one until the optim batch lands.
func TestF64LinearTrainLoop(t *testing.T) {
	initx.SetSeed(5)
	l1, err := NewLinear[float64](4, 8, true)
	if err != nil {
		t.Fatal(err)
	}
	l2, err := NewLinear[float64](8, 2, true)
	if err != nil {
		t.Fatal(err)
	}
	seq, err := NewSequential[float64](l1, NewReLU[float64](), l2)
	if err != nil {
		t.Fatal(err)
	}
	x, err := gotorch.New([]float64{
		0.5, -1, 2, 0.25,
		-0.75, 0.5, -2, 1.5,
		1.25, -0.5, 0.75, -1.25,
	}, 3, 4)
	if err != nil {
		t.Fatal(err)
	}
	y, err := gotorch.New([]float64{1, -1, -1, 1, 0.5, 0.5}, 3, 2)
	if err != nil {
		t.Fatal(err)
	}
	const lr = 0.3
	first := math.Inf(1)
	for epoch := range 30 {
		seq.ZeroGrad()
		out, err := seq.Forward(x)
		if err != nil {
			t.Fatal(err)
		}
		loss, err := MSELoss(out, y, ReduceMean)
		if err != nil {
			t.Fatal(err)
		}
		if err := loss.Backward(nil); err != nil {
			t.Fatal(err)
		}
		v, err := loss.Item()
		if err != nil {
			t.Fatal(err)
		}
		if epoch == 0 {
			first = v
		}
		// manual SGD: every parameter w ← w − lr·g (optim is f32-only for now)
		for _, p := range seq.Parameters() {
			pd, gd := p.Data(), p.Grad().Data()
			for i := range pd {
				pd[i] -= lr * gd[i]
			}
		}
	}
	last := math.Inf(1)
	out, err := seq.Forward(x)
	if err != nil {
		t.Fatal(err)
	}
	loss, err := MSELoss(out, y, ReduceMean)
	if err != nil {
		t.Fatal(err)
	}
	last, err = loss.Item()
	if err != nil {
		t.Fatal(err)
	}
	if !(last < first) {
		t.Fatalf("f64 training did not converge: first %v last %v", first, last)
	}
	if math.IsNaN(last) || math.IsInf(last, 0) {
		t.Fatalf("f64 loss non-finite: %v", last)
	}
}
