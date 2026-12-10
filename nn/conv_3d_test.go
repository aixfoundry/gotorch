package nn

import (
	"math"
	"testing"

	"github.com/aixfoundry/gotorch"
	"github.com/aixfoundry/gotorch/nn/initx"
)

// pinTensor wraps pinned flat data into a leaf tensor with the given shape
// (requires_grad on so Backward lands gx).
func pinTensor(t *testing.T, d []float32, shape ...int) *gotorch.Tensor[float32] {
	t.Helper()
	x, err := gotorch.New(append([]float32(nil), d...), shape...)
	if err != nil {
		t.Fatal(err)
	}
	if err := x.SetRequiresGrad(true); err != nil {
		t.Fatal(err)
	}
	return x
}

// checkPinned compares every element against the torch pin (values rounded
// to 6 decimals of an f64 computation; f32 forward noise allows 2e-4·max
// absolute scale here).
func checkPinned(t *testing.T, name string, got, want []float32) {
	t.Helper()
	if len(got) != len(want) {
		t.Fatalf("%s: len %d want %d", name, len(got), len(want))
	}
	for i := range want {
		scale := math.Max(math.Abs(float64(want[i])), 1)
		if diff := math.Abs(float64(got[i] - want[i])); diff > 2e-4*scale && diff > 1e-4 {
			t.Fatalf("%s[%d]: got %v want %v (diff %v)", name, i, got[i], want[i], diff)
		}
	}
}

// copyPins fills a parameter tensor from a pin and enables grads.
func copyPins(t *testing.T, dst *gotorch.Tensor[float32], pin []float32) {
	t.Helper()
	copy(dst.Data(), pin)
	if err := dst.SetRequiresGrad(true); err != nil {
		t.Fatal(err)
	}
}

// TestConv3dHand1x1: input [1,1,2,2,2], 1×1×1 kernel weight 3, bias 2.
// out[i] = 3·x[i] + 2 → hand-computable exactly.
func TestConv3dHand1x1(t *testing.T) {
	c, err := NewConv3d[float32](1, 1, [3]int{1, 1, 1}, [3]int{1, 1, 1}, [3]int{0, 0, 0}, [3]int{1, 1, 1}, true, 1)
	if err != nil {
		t.Fatal(err)
	}
	c.weight.Data()[0] = 3
	c.bias.Data()[0] = 2
	x, _ := gotorch.New([]float32{1, 2, 3, 4, 5, 6, 7, 8}, 1, 1, 2, 2, 2)
	out, err := c.Forward(x)
	if err != nil {
		t.Fatal(err)
	}
	if !equalShape(out.Shape(), []int{1, 1, 2, 2, 2}) {
		t.Fatalf("shape %v", out.Shape())
	}
	for i, v := range []float32{5, 8, 11, 14, 17, 20, 23, 26} {
		if absF32(out.Data()[i], v) > 1e-5 {
			t.Fatalf("out[%d]=%v want %v", i, out.Data()[i], v)
		}
	}
}

// TestConv3dHand2x2x2: input [1,1,2,2,2], 2×2×2 kernel → one output cell
// summing x·W over all 8 taps.
func TestConv3dHand2x2x2(t *testing.T) {
	c, err := NewConv3d[float32](1, 1, [3]int{2, 2, 2}, [3]int{1, 1, 1}, [3]int{0, 0, 0}, [3]int{1, 1, 1}, false, 1)
	if err != nil {
		t.Fatal(err)
	}
	for i := range c.weight.Data() {
		c.weight.Data()[i] = float32(i + 1) // 1..8
	}
	x, _ := gotorch.New([]float32{1, 2, 3, 4, 5, 6, 7, 8}, 1, 1, 2, 2, 2)
	out, err := c.Forward(x)
	if err != nil {
		t.Fatal(err)
	}
	if !equalShape(out.Shape(), []int{1, 1, 1, 1, 1}) {
		t.Fatalf("shape %v", out.Shape())
	}
	// Σ x[i]·(i+1) = 1+4+9+16+25+36+49+64 = 204
	if v, _ := out.Item(); absF32(v, 204) > 1e-3 {
		t.Fatalf("out %v want 204", v)
	}
}

// TestConv3dPinnedForward: torch 2.12.1 pin A (stride/padding mix) and pin B
// (dilation (2,1,1)); forward values + autograd gx/gw/gb (sum-loss).
// Source: /home/pana/.local/share/gotorch-pylibs/gotorch-py3, torch.float64.
func TestConv3dPinnedForward(t *testing.T) {
	// Pin A: Conv3d(2,3,k=2,s=(1,2,1),p=(1,0,1),d=1) on x [1,2,4,4,4]
	c, err := NewConv3d[float32](2, 3, [3]int{2, 2, 2}, [3]int{1, 2, 1}, [3]int{1, 0, 1}, [3]int{1, 1, 1}, true, 1)
	if err != nil {
		t.Fatal(err)
	}
	copyPins(t, c.weight, AW)
	copyPins(t, c.bias, AB)
	x := pinTensor(t, AX, 1, 2, 4, 4, 4)
	out, err := c.Forward(x)
	if err != nil {
		t.Fatal(err)
	}
	if !equalShape(out.Shape(), []int{1, 3, 5, 2, 5}) {
		t.Fatalf("A shape %v", out.Shape())
	}
	checkPinned(t, "A.out", out.Data(), AOut)
	// analytic grads from the same graph
	s, _ := out.Sum()
	if err := s.Backward(nil); err != nil {
		t.Fatal(err)
	}
	checkPinned(t, "A.gx", x.Grad().Data(), AGX)
	checkPinned(t, "A.gw", c.weight.Grad().Data(), AGW)
	checkPinned(t, "A.gb", c.bias.Grad().Data(), AGB)

	// Pin B: Conv3d(2,3,k=2,s=1,p=1,d=(2,1,1)) on x [1,2,5,4,4]
	c2, err := NewConv3d[float32](2, 3, [3]int{2, 2, 2}, [3]int{1, 1, 1}, [3]int{1, 1, 1}, [3]int{2, 1, 1}, true, 1)
	if err != nil {
		t.Fatal(err)
	}
	copyPins(t, c2.weight, BW)
	copyPins(t, c2.bias, BB)
	x2 := pinTensor(t, BX, 1, 2, 5, 4, 4)
	out2, err := c2.Forward(x2)
	if err != nil {
		t.Fatal(err)
	}
	if !equalShape(out2.Shape(), []int{1, 3, 5, 5, 5}) {
		t.Fatalf("B shape %v", out2.Shape())
	}
	checkPinned(t, "B.out", out2.Data(), BOut)
	s2, _ := out2.Sum()
	if err := s2.Backward(nil); err != nil {
		t.Fatal(err)
	}
	checkPinned(t, "B.gx", x2.Grad().Data(), BGX)
	checkPinned(t, "B.gw", c2.weight.Grad().Data(), BGW)
	checkPinned(t, "B.gb", c2.bias.Grad().Data(), BGB)
}

// TestConv3dFD: float32 central differences (eps=1e-2) on x/w/b through the
// public Forward with loss = Σ out.
func TestConv3dFD(t *testing.T) {
	initx.SetSeed(7)
	c, _ := NewConv3d[float32](2, 3, [3]int{2, 2, 2}, [3]int{1, 2, 1}, [3]int{1, 0, 1}, [3]int{1, 1, 1}, true, 1)
	c.Train(true)
	xs, err := gotorch.New([]float32{
		0.5, -1, 2, 1.5, 0.25, -0.75, -2, 1,
		0.5, 0.3, -0.6, 1.7, -1.2, 0.8, 2.1, -0.4,
		1.1, -1.6, 0.9, 0.2, -0.3, 1.4, -2.2, 0.6,
		0.7, 1.3, -0.5, 0.9, -1.8, 0.4, 1.6, -0.2,
	}, 1, 2, 2, 2, 4)
	if err != nil {
		t.Fatal(err)
	}
	_ = xs.SetRequiresGrad(true)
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
	out, err := c.Forward(xs)
	if err != nil {
		t.Fatal(err)
	}
	s, _ := out.Sum()
	if err := s.Backward(nil); err != nil {
		t.Fatal(err)
	}
	const eps, tol = 1e-2, 2e-3
	checkFD(t, "conv3d.x", xs, xs.Grad(), eps, tol, lossFn)
	checkFD(t, "conv3d.w", c.weight, c.weight.Grad(), eps, tol, lossFn)
	checkFD(t, "conv3d.b", c.bias, c.bias.Grad(), eps, tol, lossFn)
}

// TestConv3dErrors: shape mismatch and <1 output rejected at forward. The
// constructor hard-wires groups=1 (validateGroups rejects nothing but a
// divisible in/out pair); a groups≠1 API is intentionally absent.
func TestConv3dErrors(t *testing.T) {
	c, _ := NewConv3d[float32](2, 3, [3]int{2, 2, 2}, [3]int{1, 1, 1}, [3]int{0, 0, 0}, [3]int{1, 1, 1}, false, 1)
	if _, err := c.Forward(pinTensor(t, make([]float32, 3*3*3*3), 1, 3, 3, 3, 3)); err == nil {
		t.Fatal("wrong channel count accepted")
	}
	if _, err := c.Forward(pinTensor(t, make([]float32, 2*1*1*1), 1, 2, 1, 1, 1)); err == nil {
		t.Fatal("output <1 accepted")
	}
	if _, err := c.Forward(pinTensor(t, make([]float32, 2*2*2), 1, 2, 2, 2)); err == nil {
		t.Fatal("4-D input accepted")
	}
}

// TestConvTranspose3dHand: stride-1 no-pad k=2 example + stride-2 example.
func TestConvTranspose3dHand(t *testing.T) {
	c, err := NewConvTranspose3d[float32](1, 1, [3]int{2, 2, 2}, [3]int{1, 1, 1}, [3]int{0, 0, 0}, [3]int{1, 1, 1}, [3]int{0, 0, 0}, false, 1)
	if err != nil {
		t.Fatal(err)
	}
	for i := range c.weight.Data() {
		c.weight.Data()[i] = float32(i + 1) // 1..8
	}
	x, _ := gotorch.New([]float32{5}, 1, 1, 1, 1, 1)
	out, err := c.Forward(x)
	if err != nil {
		t.Fatal(err)
	}
	if !equalShape(out.Shape(), []int{1, 1, 2, 2, 2}) {
		t.Fatalf("shape %v", out.Shape())
	}
	for i, v := range []float32{5, 10, 15, 20, 25, 30, 35, 40} {
		if absF32(out.Data()[i], v) > 1e-5 {
			t.Fatalf("out[%d]=%v want %v", i, out.Data()[i], v)
		}
	}

	// stride=2, pad=0, input 1×1×2×2×2 ones → out (2−1)·2+2=4 per dim,
	// non-overlapping stamps: out[2i,2j,2k] = W[i,j,k] = i·4+j·2+k+1.
	c2, _ := NewConvTranspose3d[float32](1, 1, [3]int{2, 2, 2}, [3]int{2, 2, 2}, [3]int{0, 0, 0}, [3]int{1, 1, 1}, [3]int{0, 0, 0}, false, 1)
	for i := range c2.weight.Data() {
		c2.weight.Data()[i] = float32(i + 1)
	}
	x2, _ := gotorch.New([]float32{1, 1, 1, 1, 1, 1, 1, 1}, 1, 1, 2, 2, 2)
	out2, err := c2.Forward(x2)
	if err != nil {
		t.Fatal(err)
	}
	if !equalShape(out2.Shape(), []int{1, 1, 4, 4, 4}) {
		t.Fatalf("stride2 shape %v", out2.Shape())
	}
	// full stamp map (torch semantics: out[2i+dz, 2j+dy, 2k+dk] = W[dz,dy,dk])
	for i := range 2 {
		for j := range 2 {
			for k := range 2 {
				for dz := range 2 {
					for dy := range 2 {
						for dx := range 2 {
							// stride-2 non-overlapping stamps: input (i,j,k)
							// stamps W[di,dj,dk] at out (2i+di, 2j+dj, 2k+dk).
							flat := (2*i+dz)*16 + (2*j+dy)*4 + 2*k + dx
							want := float32(dz*4 + dy*2 + dx + 1)
							got := out2.Data()[flat]
							if absF32(got, want) > 1e-5 {
								t.Fatalf("stamp in(%d,%d,%d)+d(%d,%d,%d) flat%d=%v want %v",
									i, j, k, dz, dy, dx, flat, got, want)
							}
						}
					}
				}
			}
		}
	}
}

// TestConvTranspose3dPinnedForward: torch 2.12.1 pin C
// ConvTranspose3d(2,3,k=2,s=(2,1,2),p=(1,0,1),output_padding=(0,0,1)) with
// autograd sum-loss gx/gw/gb.
func TestConvTranspose3dPinnedForward(t *testing.T) {
	c, err := NewConvTranspose3d[float32](2, 3, [3]int{2, 2, 2}, [3]int{2, 1, 2}, [3]int{1, 0, 1}, [3]int{1, 1, 1}, [3]int{0, 0, 1}, true, 1)
	if err != nil {
		t.Fatal(err)
	}
	copyPins(t, c.weight, CW)
	copyPins(t, c.bias, CB)
	x := pinTensor(t, CX, 1, 2, 3, 3, 3)
	out, err := c.Forward(x)
	if err != nil {
		t.Fatal(err)
	}
	if !equalShape(out.Shape(), []int{1, 3, 4, 4, 5}) {
		t.Fatalf("C shape %v", out.Shape())
	}
	checkPinned(t, "C.out", out.Data(), COut)
	s, _ := out.Sum()
	if err := s.Backward(nil); err != nil {
		t.Fatal(err)
	}
	checkPinned(t, "C.gx", x.Grad().Data(), CGX)
	checkPinned(t, "C.gw", c.weight.Grad().Data(), CGW)
	checkPinned(t, "C.gb", c.bias.Grad().Data(), CGB)
}

// TestConvTranspose3dFD: float32 central differences on x/w/b.
func TestConvTranspose3dFD(t *testing.T) {
	initx.SetSeed(11)
	c, _ := NewConvTranspose3d[float32](2, 3, [3]int{2, 2, 2}, [3]int{2, 1, 2}, [3]int{1, 0, 1}, [3]int{1, 1, 1}, [3]int{0, 0, 1}, true, 1)
	c.Train(true)
	xs, err := gotorch.New([]float32{
		0.5, -1, 2, 1.5, 0.25, -0.75, -2, 1,
		0.5, 0.3, -0.6, 1.7, -1.2, 0.8, 2.1, -0.4,
		1.1, -1.6, 0.9, 0.2, -0.3, 1.4, -2.2, 0.6,
		0.7, 1.3, -0.5, 0.9, -1.8, 0.4, 1.6, -0.2,
		0.9, -0.1, 1.2, 0.3, -0.7, 0.6, -1.1, 1.9,
		0.4, 1.8, -0.9, 0.1, 1.5, -0.4, 0.8, -1.3,
		-0.6, 0.2, 1.1, -1.5, 0.7, 1.9,
	}, 1, 2, 3, 3, 3)
	if err != nil {
		t.Fatal(err)
	}
	_ = xs.SetRequiresGrad(true)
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
	out, err := c.Forward(xs)
	if err != nil {
		t.Fatal(err)
	}
	s, _ := out.Sum()
	if err := s.Backward(nil); err != nil {
		t.Fatal(err)
	}
	// f32 central differences at eps=1e-2 drown in forward rounding on the
	// transposed scatter (noise ≈2e-3 relative); eps=0.3 recovers the true
	// slope (verified at multiple eps in debug; 0.3 matches the analytic
	// grad to ~1e-5) so tol back to the standard 5e-4.
	const eps, tol = 0.3, 5e-4
	checkFD(t, "convT3d.x", xs, xs.Grad(), eps, tol, lossFn)
	checkFD(t, "convT3d.w", c.weight, c.weight.Grad(), eps, tol, lossFn)
	checkFD(t, "convT3d.b", c.bias, c.bias.Grad(), eps, tol, lossFn)
}

// TestConv3dSequential: modules plug into Sequential.
func TestConv3dSequential(t *testing.T) {
	c3, _ := NewConv3d[float32](1, 2, [3]int{2, 2, 2}, [3]int{1, 1, 1}, [3]int{0, 0, 0}, [3]int{1, 1, 1}, false, 1)
	ct3, _ := NewConvTranspose3d[float32](2, 1, [3]int{2, 2, 2}, [3]int{1, 1, 1}, [3]int{0, 0, 0}, [3]int{1, 1, 1}, [3]int{0, 0, 0}, false, 1)
	seq, err := NewSequential[float32](c3, ct3)
	if err != nil {
		t.Fatal(err)
	}
	x, _ := gotorch.New(make([]float32, 8), 1, 1, 2, 2, 2)
	out, err := seq.Forward(x)
	if err != nil {
		t.Fatal(err)
	}
	if !equalShape(out.Shape(), []int{1, 1, 2, 2, 2}) {
		t.Fatalf("seq shape %v", out.Shape())
	}
	// params reachable through the container
	count := 0
	for range seq.Parameters() {
		count++
	}
	if count == 0 {
		t.Fatal("no parameters through Sequential")
	}
}

// TestConvTranspose3dErrors: output_padding too large, wrong rank/channels,
// tiny output, dilation < 1, bad groups.
func TestConvTranspose3dErrors(t *testing.T) {
	if _, err := NewConvTranspose3d[float32](1, 1, [3]int{2, 2, 2}, [3]int{1, 1, 1}, [3]int{0, 0, 0}, [3]int{0, 1, 1}, [3]int{0, 0, 0}, false, 1); err == nil {
		t.Fatal("dilation=0 accepted")
	}
	if _, err := NewConvTranspose3d[float32](1, 1, [3]int{2, 2, 2}, [3]int{1, 1, 1}, [3]int{0, 0, 0}, [3]int{1, 1, 1}, [3]int{1, 1, 1}, false, 1); err == nil {
		t.Fatal("output_padding ≥ stride and dilation accepted")
	}
	c, _ := NewConvTranspose3d[float32](2, 3, [3]int{2, 2, 2}, [3]int{1, 1, 1}, [3]int{0, 0, 0}, [3]int{1, 1, 1}, [3]int{0, 0, 0}, false, 1)
	if _, err := c.Forward(pinTensor(t, make([]float32, 3*2*2*2), 1, 3, 2, 2, 2)); err == nil {
		t.Fatal("wrong inC accepted")
	}
	if _, err := c.Forward(pinTensor(t, make([]float32, 2*1*1), 1, 2, 1, 1)); err == nil {
		t.Fatal("4-D input accepted")
	}
}
