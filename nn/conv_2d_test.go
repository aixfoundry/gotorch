package nn

import (
	"math"
	"testing"

	"github.com/aixfoundry/gotorch"
	"github.com/aixfoundry/gotorch/nn/initx"
)

// Conv2d forward hand-check on the spec's minimal case (2×2 input, 1 channel,
// 2×2 kernel) plus FD verification of backward. FD method: float32 central
// differences on the leaf data at eps=1e-2 (smaller eps drowns in float32
// rounding of the forward); analytic-vs-numeric relative tolerance 5e-4
// (hardcoded; measured float32 forward noise floor ≈1e-4 on this graph).
func TestConv2dForwardHand(t *testing.T) {
	c, err := NewConv2d[float32](1, 1, [2]int{2, 2}, [2]int{1, 1}, [2]int{0, 0}, [2]int{1, 1}, true, 1)
	if err != nil {
		t.Fatal(err)
	}
	// weight [[1,0],[0,1]], bias 0.5; x [[1,2],[3,4]]
	c.weight.Data()[0] = 1 // [0,0]
	c.weight.Data()[1] = 0 // [0,1]
	c.weight.Data()[2] = 0 // [1,0]
	c.weight.Data()[3] = 1 // [1,1]
	c.bias.Data()[0] = 0.5
	x, _ := gotorch.New([]float32{1, 2, 3, 4}, 1, 1, 2, 2)
	out, err := c.Forward(x)
	if err != nil {
		t.Fatal(err)
	}
	if !equalShape(out.Shape(), []int{1, 1, 1, 1}) {
		t.Fatalf("shape %v", out.Shape())
	}
	// sum = 1·1 + 4·1 = 5, + bias 0.5
	if v, _ := out.Item(); absF32(v, 5.5) > 1e-5 {
		t.Fatalf("conv out %v want 5.5", v)
	}
}

func TestConv2dStridePadding(t *testing.T) {
	c, _ := NewConv2d[float32](1, 1, [2]int{2, 2}, [2]int{2, 2}, [2]int{1, 1}, [2]int{1, 1}, false, 1)
	// all-ones kernel; x 2×2 with padding 1, stride 2 → output 2×2
	for i := range c.weight.Data() {
		c.weight.Data()[i] = 1
	}
	x, _ := gotorch.New([]float32{2, 2, 2, 2}, 1, 1, 2, 2)
	out, err := c.Forward(x)
	if err != nil {
		t.Fatal(err)
	}
	if !equalShape(out.Shape(), []int{1, 1, 2, 2}) {
		t.Fatalf("shape %v want [1,1,2,2]", out.Shape())
	}
	// stride-2 windows over the padded 4×4: every window covers exactly one
	// in-bounds cell (all-ones kernel, all-2 input) → 2 everywhere.
	want := []float32{2, 2, 2, 2}
	for i := range 4 {
		if absF32(out.Data()[i], want[i]) > 1e-5 {
			t.Fatalf("out[%d]=%v want %v", i, out.Data()[i], want[i])
		}
	}
}

// TestConv2dFD: central-difference check of gx and gw through the public
// Forward (loss = sum(out)). eps=1e-2, tol 1e-4 (relative), float32.
func TestConv2dFD(t *testing.T) {
	initx.SetSeed(9)
	c, _ := NewConv2d[float32](2, 3, [2]int{2, 2}, [2]int{1, 1}, [2]int{1, 1}, [2]int{1, 1}, true, 1)
	c.Train(true)
	xs := xConvInput()
	lossFn := func() float32 {
		out, err := c.Forward(xs)
		if err != nil {
			t.Fatal(err)
		}
		s, err := out.Sum()
		if err != nil {
			t.Fatal(err)
		}
		v, _ := s.Item()
		return v
	}
	// analytic gradients
	l := lossFn() // build once
	out := mustSum(t, c, xs)
	if err := out.Backward(nil); err != nil {
		t.Fatal(err)
	}
	const eps = 1e-2
	const tol = 5e-4
	checkFD(t, "conv.x", xs, xGrad(t, xs), eps, tol, lossFn)
	checkFD(t, "conv.w", c.weight, c.weight.Grad(), eps, tol, lossFn)
	checkFD(t, "conv.b", c.bias, c.bias.Grad(), eps, tol, lossFn)
	_ = l
}

// xConvInput builds the fixed FD probe input [1,2,3,4] with 24 elements.
func xConvInput() *gotorch.Tensor[float32] {
	x, _ := gotorch.New([]float32{
		0.5, -1, 2, 1.5,
		0.25, -0.75, -2, 1,
		0.5, 0.3, -0.6, 1.7,
		-1.2, 0.8, 2.1, -0.4,
		1.1, -1.6, 0.9, 0.2,
		-0.3, 1.4, -2.2, 0.6,
	}, 1, 2, 3, 4)
	_ = x.SetRequiresGrad(true)
	return x
}

// convForwardSum computes Σ out for FD perturbation runs.
func convForwardSum(t *testing.T, c *Conv2d[float32], x *gotorch.Tensor[float32]) float64 {
	t.Helper()
	out, err := c.Forward(x)
	if err != nil {
		t.Fatal(err)
	}
	s, err := out.Sum()
	if err != nil {
		t.Fatal(err)
	}
	v, err := s.Item()
	if err != nil {
		t.Fatal(err)
	}
	return float64(v)
}

// mustSum runs forward and returns the scalar sum output (graph attached).
func mustSum(t *testing.T, c *Conv2d[float32], x *gotorch.Tensor[float32]) *gotorch.Tensor[float32] {
	t.Helper()
	out, err := c.Forward(x)
	if err != nil {
		t.Fatal(err)
	}
	s, err := out.Sum()
	if err != nil {
		t.Fatal(err)
	}
	return s
}

// xGrad reads the analytic input gradient.
func xGrad(t *testing.T, x *gotorch.Tensor[float32]) *gotorch.Tensor[float32] {
	t.Helper()
	g := x.Grad()
	if g == nil {
		t.Fatal("no input grad")
	}
	return g
}

// checkFD compares analytic grad against central differences.
func checkFD(t *testing.T, name string, leaf, grad *gotorch.Tensor[float32], eps, tol float64, lossFn func() float32) {
	t.Helper()
	if grad == nil {
		t.Fatalf("%s: no analytic grad", name)
	}
	d := leaf.Data()
	g := grad.Data()
	for i := range d {
		saved := d[i]
		d[i] = saved + float32(eps)
		lp := float64(lossFn())
		d[i] = saved - float32(eps)
		lm := float64(lossFn())
		d[i] = saved
		num := (lp - lm) / (2 * eps)
		ana := float64(g[i])
		if denom := math.Max(math.Abs(num), math.Abs(ana)); denom > 1e-6 {
			if rel := math.Abs(num-ana) / denom; rel > tol {
				t.Fatalf("%s[%d]: analytic %v vs numeric %v (rel %v)", name, i, ana, num, rel)
			}
		} else if math.Abs(num-ana) > tol {
			t.Fatalf("%s[%d]: analytic %v vs numeric %v (abs)", name, i, ana, num)
		}
	}
}

func equalShape(a, b []int) bool {
	if len(a) != len(b) {
		return false
	}
	for i := range a {
		if a[i] != b[i] {
			return false
		}
	}
	return true
}

// TestConv2dKernelLargerThanInput pins the k>in window case (7×7 pad3 conv on
// a 2×2 map — v10 RepVGGDW at 64² smoke shapes): taps falling fully into the
// zero pad contribute nothing; im2col used to slice out of range (jLo>jHi).
func TestConv2dKernelLargerThanInput(t *testing.T) {
	c, err := NewConv2d[float32](1, 1, [2]int{7, 7}, [2]int{1, 1}, [2]int{3, 3}, [2]int{1, 1}, true, 1)
	if err != nil {
		t.Fatal(err)
	}
	for i := range c.weight.Data() {
		c.weight.Data()[i] = 1
	}
	c.bias.Data()[0] = 0.25
	x, _ := gotorch.New([]float32{1, 2, 3, 4}, 1, 1, 2, 2) // ow = oh = (2+6-7)+1 = 2
	out, err := c.Forward(x)
	if err != nil {
		t.Fatal(err)
	}
	if !equalShape(out.Shape(), []int{1, 1, 2, 2}) {
		t.Fatalf("shape %v", out.Shape())
	}
	// every 7×7 window covers all 4 in-image samples → sum 10 + bias
	for i, want := range []float32{10.25, 10.25, 10.25, 10.25} {
		if v, _ := out.Index(0, 0, i/2, i%2); absF32(v, want) > 1e-5 {
			t.Fatalf("conv[%d] %v want %v", i, v, want)
		}
	}
}
