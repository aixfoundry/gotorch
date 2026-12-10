package nn

import (
	"testing"

	"github.com/aixfoundry/gotorch"
	"github.com/aixfoundry/gotorch/nn/initx"
)

// Batch-6 nn modules: forward hand-checks, parameter registration, and the
// Sequential end-to-end wiring. float32 tol 1e-5 unless noted.

// TestSequentialEndToEnd wires Linear→GELU→Conv1d→MaxPool2d→Linear through
// view stages, runs backward and checks every parameter gradient has the
// parameter's shape (the wiring acceptance of batch 6 group A). All new
// modules compose inside Sequential (Forwarder[float32]).
func TestSequentialEndToEnd(t *testing.T) {
	initx.SetSeed(42)
	fc1, _ := NewLinear[float32](6, 40, true)                       // [N,6] → [N,40]
	gelu := NewGELU[float32]()                                      // [N,40]
	c1, _ := NewConv1d[float32](8, 4, 3, 1, 1, 1, true, 1)          // [N,8,5] → [N,4,5]
	pool, _ := NewMaxPool2d[float32]([2]int{2, 1}, [2]int{2, 1}, 0) // [N,4,5,1] → [N,4,3,1]
	fc2, _ := NewLinear[float32](8, 3, true)                        // [N,8] → [N,3]
	seq, err := NewSequential[float32](fc1, gelu,
		newViewStage(8, 5), c1, newViewStage(4, 5, 1), pool,
		newViewStage(8), fc2)
	if err != nil {
		t.Fatal(err)
	}
	x, _ := gotorch.New([]float32{
		0.1, -0.2, 0.3, 0.4, -0.5, 0.6,
		-0.7, 0.8, -0.9, 1.0, 1.1, -1.2,
	}, 2, 6)
	out, err := seq.Forward(x)
	if err != nil {
		t.Fatal(err)
	}
	if !equalShape(out.Shape(), []int{2, 3}) {
		t.Fatalf("out shape %v", out.Shape())
	}
	loss, err := out.Sum()
	if err != nil {
		t.Fatal(err)
	}
	if err := loss.Backward(nil); err != nil {
		t.Fatal(err)
	}
	// every parameter gradient exists with the parameter's own shape
	// (stages 0,3,7 carry the parameters: fc1, c1, fc2)
	for name, p := range seq.Parameters() {
		g := p.Grad()
		if g == nil {
			t.Fatalf("%s: no grad", name)
		}
		if !equalShape(g.Shape(), p.Shape()) {
			t.Fatalf("%s: grad shape %v vs param %v", name, g.Shape(), p.Shape())
		}
	}
}

// viewStage reshapes to sizes (dim 0 = batch passthrough), giving Sequential
// a 3-D/4-D bridge between Linear and Conv/Pool stages.
type viewStage struct {
	Module[float32]
	sizes []int
}

func newViewStage(sizes ...int) *viewStage {
	return &viewStage{Module: Module[float32]{}, sizes: sizes}
}

func (s *viewStage) Forward(x *gotorch.Tensor[float32]) (*gotorch.Tensor[float32], error) {
	full := append([]int{x.Shape()[0]}, s.sizes...)
	return x.View(full...)
}
