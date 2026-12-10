package nn

import (
	"slices"
	"testing"

	"github.com/aixfoundry/gotorch"
	"github.com/aixfoundry/gotorch/nn/initx"
)

// Linear hand-check with fixed weights (P3 spec: small tensors, hardcoded
// expectations, float32 tol 1e-5) and ReLU/ReLU6/Sigmoid activation values.
func TestLinearForward(t *testing.T) {
	l, err := NewLinear[float32](2, 3, true)
	if err != nil {
		t.Fatal(err)
	}
	// W = [[1,2],[3,4],[5,6]], b=[0.1,0.2,0.3]; x=[1,2] → [5.1, 11.2, 17.3]
	l.weight.Data()[0] = 1
	l.weight.Data()[1] = 2 // row0
	l.weight.Data()[2] = 3
	l.weight.Data()[3] = 4 // row1
	l.weight.Data()[4] = 5
	l.weight.Data()[5] = 6 // row2
	copy(l.bias.Data(), []float32{0.1, 0.2, 0.3})
	x, _ := gotorch.New([]float32{1, 2}, 1, 2)
	out, err := l.Forward(x)
	if err != nil {
		t.Fatal(err)
	}
	want := []float32{5.1, 11.2, 17.3}
	if !slices.Equal(out.Shape(), []int{1, 3}) {
		t.Fatalf("shape %v", out.Shape())
	}
	for i := range want {
		if absF32(out.Data()[i], want[i]) > 1e-5 {
			t.Fatalf("out[%d]=%v want %v", i, out.Data()[i], want[i])
		}
	}
}

func TestActivations(t *testing.T) {
	cases := []struct {
		name string
		x    []float32
		want []float32
		fwd  func(*gotorch.Tensor[float32]) (*gotorch.Tensor[float32], error)
	}{
		{"relu", []float32{-1, 0, 2.5}, []float32{0, 0, 2.5},
			func(x *gotorch.Tensor[float32]) (*gotorch.Tensor[float32], error) {
				return NewReLU[float32]().Forward(x)
			}},
		{"relu6", []float32{-1, 2.5, 7, 6}, []float32{0, 2.5, 6, 6},
			func(x *gotorch.Tensor[float32]) (*gotorch.Tensor[float32], error) {
				return NewReLU6[float32]().Forward(x)
			}},
		{"sigmoid", []float32{0, 2}, []float32{0.5, 0.88079708},
			func(x *gotorch.Tensor[float32]) (*gotorch.Tensor[float32], error) {
				return NewSigmoid[float32]().Forward(x)
			}},
	}
	for _, tt := range cases {
		t.Run(tt.name, func(t *testing.T) {
			x, _ := gotorch.New(tt.x, len(tt.x))
			out, err := tt.fwd(x)
			if err != nil {
				t.Fatal(err)
			}
			for i := range tt.want {
				if absF32(out.Data()[i], tt.want[i]) > 1e-5 {
					t.Fatalf("%s[%d]=%v want %v", tt.name, i, out.Data()[i], tt.want[i])
				}
			}
		})
	}
	t.Run("sigmoidGrad", func(t *testing.T) {
		// backward = σ(x)(1−σ(x)); at x=0: 0.25
		x, _ := gotorch.New([]float32{0}, 1)
		_ = x.SetRequiresGrad(true)
		out, err := NewSigmoid[float32]().Forward(x)
		if err != nil {
			t.Fatal(err)
		}
		loss, _ := out.Sum()
		if err := loss.Backward(nil); err != nil {
			t.Fatal(err)
		}
		if absF32(x.Grad().Data()[0], 0.25) > 1e-6 {
			t.Fatalf("sigmoid grad %v want 0.25", x.Grad().Data()[0])
		}
	})
}

// TestEndToEndGraph: Sequential(Linear→ReLU→Linear) + MSELoss; after
// Backward every parameter has a non-nil, correctly shaped Grad (cross-package
// graph check).
func TestEndToEndGraph(t *testing.T) {
	initx.SetSeed(5)
	fc1, _ := NewLinear[float32](3, 4, true)
	fc2, _ := NewLinear[float32](4, 2, true)
	seq, _ := NewSequential[float32](fc1, NewReLU[float32](), fc2)
	seq.Train(true)
	x, _ := gotorch.New([]float32{0.5, -1, 2}, 1, 3)
	y, _ := gotorch.New([]float32{1, 0}, 1, 2)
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
	cases := []struct {
		name  string
		p     *gotorch.Tensor[float32]
		shape []int
	}{
		{"fc1.weight", fc1.Weight(), []int{4, 3}},
		{"fc1.bias", fc1.Bias(), []int{4}},
		{"fc2.weight", fc2.Weight(), []int{2, 4}},
		{"fc2.bias", fc2.Bias(), []int{2}},
	}
	for _, c := range cases {
		g := c.p.Grad()
		if g == nil {
			t.Fatalf("%s: grad is nil after Backward", c.name)
		}
		if !slices.Equal(g.Shape(), c.shape) {
			t.Fatalf("%s: grad shape %v want %v", c.name, g.Shape(), c.shape)
		}
		for _, v := range g.Data() {
			if math32NaN(v) {
				t.Fatalf("%s: NaN in grad", c.name)
			}
		}
	}
	// second step: ZeroGrad then re-backward, grads re-accumulate
	seq.ZeroGrad()
	out2, err := seq.Forward(x)
	if err != nil {
		t.Fatal(err)
	}
	loss2, err := MSELoss(out2, y, ReduceMean)
	if err != nil {
		t.Fatal(err)
	}
	if err := loss2.Backward(nil); err != nil {
		t.Fatal(err)
	}
	if fc1.Weight().Grad() == nil {
		t.Fatal("grad missing after ZeroGrad+Backward")
	}
}

func math32NaN(v float32) bool { return v != v }
