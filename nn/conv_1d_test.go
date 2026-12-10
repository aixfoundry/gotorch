package nn

import (
	"testing"

	"github.com/aixfoundry/gotorch"
)

// Pooling/conv/pad/LRN generalization modules: torch 2.12.1 pins
// (probe scripts lp3d/munpool/cvt1d/refpad3/cmlrn/fmp3).

// TestConvTranspose1dModule: torch 2.12.1 pin — x [1,2,2]
// [[1,2],[3,4]], w [2,1,3]=[0,.5,1,1.5,2,2.5], s=2 p=1 → y=[6.5,14.5,9];
// gradients through the module land on the registered parameters.
func TestConvTranspose1dModule(t *testing.T) {
	c, err := NewConvTranspose1d[float64](2, 1, 3, 2, 1, 1, 0, 1, true)
	if err != nil {
		t.Fatal(err)
	}
	copy(c.Weight().Data(), []float64{0, 0.5, 1, 1.5, 2, 2.5})
	copy(c.Bias().Data(), []float64{0.5})
	x, _ := gotorch.New([]float64{1, 2, 3, 4}, 1, 2, 2)
	if err := x.SetRequiresGrad(true); err != nil {
		t.Fatal(err)
	}
	y, err := c.Forward(x)
	if err != nil {
		t.Fatal(err)
	}
	if !equalShape(y.Shape(), []int{1, 1, 3}) {
		t.Fatalf("shape %v", y.Shape())
	}
	if !closeVec(y.Data(), []float64{7, 15, 9.5}, 1e-9) {
		t.Fatalf("cvt1d %v want [7 15 9.5]", y.Data())
	}
	// weighted grads (torch autograd): seed [1,2,3] →
	// gx=[[2.5,1.5],[7,9]], gw=[[4,7,2],[8,15,6]], gb=[6]
	seed, _ := gotorch.New([]float64{1, 2, 3}, 1, 1, 3)
	if err := y.Backward(seed); err != nil {
		t.Fatal(err)
	}
	if !closeVec(x.Grad().Data(), []float64{2.5, 1.5, 7, 9}, 1e-9) {
		t.Fatalf("cvt1d gx %v", x.Grad().Data())
	}
	if !closeVec(c.Weight().Grad().Data(), []float64{4, 7, 2, 8, 15, 6}, 1e-9) {
		t.Fatalf("cvt1d gw %v", c.Weight().Grad().Data())
	}
	if !closeVec(c.Bias().Grad().Data(), []float64{6}, 1e-9) {
		t.Fatalf("cvt1d gb %v", c.Bias().Grad().Data())
	}
	// error paths: bad constructor args + wrong rank
	if _, err := NewConvTranspose1d[float64](2, 1, 3, 2, 1, 1, 2, 1, true); err == nil {
		t.Fatal("output_padding ≥ stride and ≥ dilation must reject")
	}
	if _, err := NewConvTranspose1d[float64](2, 1, 3, 2, 1, 0, 0, 1, true); err == nil {
		t.Fatal("dilation 0 must reject")
	}
	if _, err := c.Forward(must4d(t)); err == nil {
		t.Fatal("rank 4 input must error")
	}
}

// must4d builds a rank-4 fixture for the rank error path.
func must4d(t *testing.T) *gotorch.Tensor[float64] {
	t.Helper()
	x, err := gotorch.New(make([]float64, 8), 1, 2, 2, 2)
	if err != nil {
		t.Fatalf("fixture: %v", err)
	}
	return x
}
