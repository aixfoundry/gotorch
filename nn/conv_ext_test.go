package nn

import (
	"testing"

	"github.com/aixfoundry/gotorch"
	"github.com/aixfoundry/gotorch/nn/initx"
)

// Conv1d: hand-checked small example + float32 central-difference FD (the
// conv2d_test.go style, eps=1e-2 tol 5e-4).
func TestConv1dHand(t *testing.T) {
	c, err := NewConv1d[float32](1, 1, 3, 1, 0, 1, false, 1)
	if err != nil {
		t.Fatal(err)
	}
	// weight [1,2,0]; x [1,0,2,3]
	c.weight.Data()[0], c.weight.Data()[1], c.weight.Data()[2] = 1, 2, 0
	x, _ := gotorch.New([]float32{1, 0, 2, 3}, 1, 1, 4)
	out, err := c.Forward(x)
	if err != nil {
		t.Fatal(err)
	}
	if !equalShape(out.Shape(), []int{1, 1, 2}) {
		t.Fatalf("shape %v", out.Shape())
	}
	// o0 = 1·1+0·2+2·0 = 1; o1 = 0·1+2·2+3·0 = 4
	if absF32(out.Data()[0], 1) > 1e-5 || absF32(out.Data()[1], 4) > 1e-5 {
		t.Fatalf("conv1d %v want [1 4]", out.Data())
	}
}

// TestConv1dFD: full gx/gw/gb FD through Forward.
func TestConv1dFD(t *testing.T) {
	initx.SetSeed(7)
	c, _ := NewConv1d[float32](2, 3, 3, 2, 1, 1, true, 1)
	xs, _ := gotorch.New([]float32{
		0.5, -1, 2, 1.5, 0.25,
		-0.75, -2, 1, 0.5, 0.3,
		-0.6, 1.7, -1.2, 0.8, 2.1,
		-0.4, 1.1, -1.6, 0.9, 0.2,
	}, 1, 2, 10)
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
	out, _ := c.Forward(xs)
	s, _ := out.Sum()
	if err := s.Backward(nil); err != nil {
		t.Fatal(err)
	}
	const eps, tol = 1e-2, 5e-4
	checkFD(t, "conv1d.x", xs, xs.Grad(), eps, tol, lossFn)
	checkFD(t, "conv1d.w", c.weight, c.weight.Grad(), eps, tol, lossFn)
	checkFD(t, "conv1d.b", c.bias, c.bias.Grad(), eps, tol, lossFn)
}

// TestConvTranspose2dHand: stride-1 no-pad 2×2 example + stride-2 example.
func TestConvTranspose2dHand(t *testing.T) {
	c, err := NewConvTranspose2d[float32](1, 1, [2]int{2, 2}, [2]int{1, 1}, [2]int{0, 0}, [2]int{1, 1}, [2]int{0, 0}, false)
	if err != nil {
		t.Fatal(err)
	}
	// weight [inC=1, outC=1, 2,2] = [[1,2],[3,4]]; x 1×1 [[5]]
	c.weight.Data()[0], c.weight.Data()[1] = 1, 2
	c.weight.Data()[2], c.weight.Data()[3] = 3, 4
	x, _ := gotorch.New([]float32{5}, 1, 1, 1, 1)
	out, err := c.Forward(x)
	if err != nil {
		t.Fatal(err)
	}
	if !equalShape(out.Shape(), []int{1, 1, 2, 2}) {
		t.Fatalf("shape %v", out.Shape())
	}
	// out[y,x] = 5·W[y,x]
	want := []float32{5, 10, 15, 20}
	for i := range want {
		if absF32(out.Data()[i], want[i]) > 1e-5 {
			t.Fatalf("transposed[%d]=%v want %v", i, out.Data()[i], want[i])
		}
	}

	// stride=2, pad=0, input 2×2 ones → output 4×4 = sum of kernel stamps
	c2, _ := NewConvTranspose2d[float32](1, 1, [2]int{2, 2}, [2]int{2, 2}, [2]int{0, 0}, [2]int{1, 1}, [2]int{0, 0}, false)
	for i := range c2.weight.Data() {
		c2.weight.Data()[i] = float32(i + 1) // 1..4
	}
	x2, _ := gotorch.New([]float32{1, 2, 3, 4}, 1, 1, 2, 2)
	out2, err := c2.Forward(x2)
	if err != nil {
		t.Fatal(err)
	}
	// stride 2, no pad, in 2×2 → out (2−1)·2+2 = 4 per dim; stamps don't
	// overlap: out[2i,2j] = x[i,j]·W[0,0], out[2i,2j+1] = x[i,j]·W[0,1] …
	if !equalShape(out2.Shape(), []int{1, 1, 4, 4}) {
		t.Fatalf("stride2 shape %v", out2.Shape())
	}
	// stamps don't overlap: out[2i,2j] = x[i,j]·W[0,0], out[2i,2j+1] = x[i,j]·W[0,1] …
	want2 := []float32{
		1, 2, 2, 4,
		3, 4, 6, 8,
		3, 6, 4, 8,
		9, 12, 12, 16,
	}
	for i := range want2 {
		if absF32(out2.Data()[i], want2[i]) > 1e-5 {
			t.Fatalf("stride2[%d]=%v want %v", i, out2.Data()[i], want2[i])
		}
	}
}

// TestConvTranspose2dFD: float32 central-difference on x/w/b.
func TestConvTranspose2dFD(t *testing.T) {
	initx.SetSeed(5)
	c, _ := NewConvTranspose2d[float32](2, 3, [2]int{2, 2}, [2]int{2, 2}, [2]int{1, 1}, [2]int{1, 1}, [2]int{0, 0}, true)
	xs, err := gotorch.New([]float32{
		0.5, -1,
		0.25, -0.75,
		0.5, 0.3,
		-1.2, 0.8,
	}, 1, 2, 2, 2)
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
	out, _ := c.Forward(xs)
	if !equalShape(out.Shape(), []int{1, 3, 2, 2}) { // (2−1)·2−2+2 = 2
		t.Fatalf("fd shape %v", out.Shape())
	}
	s, _ := out.Sum()
	if err := s.Backward(nil); err != nil {
		t.Fatal(err)
	}
	const eps, tol = 1e-2, 5e-4
	checkFD(t, "convT.x", xs, xs.Grad(), eps, tol, lossFn)
	checkFD(t, "convT.w", c.weight, c.weight.Grad(), eps, tol, lossFn)
	checkFD(t, "convT.b", c.bias, c.bias.Grad(), eps, tol, lossFn)
}

// TestConvTranspose2dDilationHand: dilation=2, kernel 2×2, x 1×1 [[5]]。
// torch 2.12.1 ConvTranspose2d(1,1,2,stride=1,dilation=2,bias=False):
// H_out=(1−1)·1−0+2·(2−1)+0+1=3；out[y,x]=5·W[(y,kh),(x,kw)] 落在偶数位。
// 期望（torch 实测）[5,0,10, 0,0,0, 15,0,20]。
func TestConvTranspose2dDilationHand(t *testing.T) {
	c, err := NewConvTranspose2d[float32](1, 1, [2]int{2, 2}, [2]int{1, 1}, [2]int{0, 0}, [2]int{2, 2}, [2]int{0, 0}, false)
	if err != nil {
		t.Fatal(err)
	}
	c.weight.Data()[0], c.weight.Data()[1] = 1, 2
	c.weight.Data()[2], c.weight.Data()[3] = 3, 4
	x, _ := gotorch.New([]float32{5}, 1, 1, 1, 1)
	out, err := c.Forward(x)
	if err != nil {
		t.Fatal(err)
	}
	want := []float32{5, 0, 10, 0, 0, 0, 15, 0, 20}
	if !equalShape(out.Shape(), []int{1, 1, 3, 3}) {
		t.Fatalf("dilation shape %v", out.Shape())
	}
	for i := range want {
		if absF32(out.Data()[i], want[i]) > 1e-5 {
			t.Fatalf("dilation[%d]=%v want %v", i, out.Data()[i], want[i])
		}
	}
}

// TestConvTranspose2dOutputPaddingHand: stride=2, output_padding=1, in 2×2。
// torch 2.12.1 ConvTranspose2d(1,1,2,stride=2,output_padding=1): H_out=
// (2−1)·2+2+1=5；额外边带恒 0（无 tap 覆盖）。期望（torch 实测）：
// [1,2,2,4,0, 3,4,6,8,0, 3,6,4,8,0, 9,12,12,16,0, 0,0,0,0,0]。
func TestConvTranspose2dOutputPaddingHand(t *testing.T) {
	c, err := NewConvTranspose2d[float32](1, 1, [2]int{2, 2}, [2]int{2, 2}, [2]int{0, 0}, [2]int{1, 1}, [2]int{1, 1}, false)
	if err != nil {
		t.Fatal(err)
	}
	for i := range c.weight.Data() {
		c.weight.Data()[i] = float32(i + 1) // [[1,2],[3,4]]
	}
	x, _ := gotorch.New([]float32{1, 2, 3, 4}, 1, 1, 2, 2)
	out, err := c.Forward(x)
	if err != nil {
		t.Fatal(err)
	}
	want := []float32{
		1, 2, 2, 4, 0,
		3, 4, 6, 8, 0,
		3, 6, 4, 8, 0,
		9, 12, 12, 16, 0,
		0, 0, 0, 0, 0,
	}
	if !equalShape(out.Shape(), []int{1, 1, 5, 5}) {
		t.Fatalf("output_padding shape %v", out.Shape())
	}
	for i := range want {
		if absF32(out.Data()[i], want[i]) > 1e-5 {
			t.Fatalf("output_padding[%d]=%v want %v", i, out.Data()[i], want[i])
		}
	}
}

// TestConvTranspose2dDilationComboHand: stride=2, pad=1, dilation=2,
// output_padding=1, kernel 3×3, in 2×2。torch 2.12.1 实测 6×6：
// [0,0,0,0,0,0, 0,13,0,23,0,18, 0,0,0,0,0,0, 0,43,0,53,0,36,
//
//	0,0,0,0,0,0, 0,45,0,52,0,32]（weight = arange(9)）。
func TestConvTranspose2dDilationComboHand(t *testing.T) {
	c, err := NewConvTranspose2d[float32](1, 1, [2]int{3, 3}, [2]int{2, 2}, [2]int{1, 1}, [2]int{2, 2}, [2]int{1, 1}, false)
	if err != nil {
		t.Fatal(err)
	}
	for i := range c.weight.Data() {
		c.weight.Data()[i] = float32(i) // 0..8
	}
	x, _ := gotorch.New([]float32{1, 2, 3, 4}, 1, 1, 2, 2)
	out, err := c.Forward(x)
	if err != nil {
		t.Fatal(err)
	}
	want := []float32{
		0, 0, 0, 0, 0, 0,
		0, 13, 0, 23, 0, 18,
		0, 0, 0, 0, 0, 0,
		0, 43, 0, 53, 0, 36,
		0, 0, 0, 0, 0, 0,
		0, 45, 0, 52, 0, 32,
	}
	if !equalShape(out.Shape(), []int{1, 1, 6, 6}) {
		t.Fatalf("combo shape %v", out.Shape())
	}
	for i := range want {
		if absF32(out.Data()[i], want[i]) > 1e-4 {
			t.Fatalf("combo[%d]=%v want %v", i, out.Data()[i], want[i])
		}
	}
}

// TestConvTranspose2dDilationFD: gx/gw/gb FD（dilation=2）。
func TestConvTranspose2dDilationFD(t *testing.T) {
	initx.SetSeed(11)
	c, _ := NewConvTranspose2d[float32](2, 3, [2]int{2, 2}, [2]int{1, 1}, [2]int{1, 1}, [2]int{2, 2}, [2]int{0, 0}, true)
	xs, err := gotorch.New([]float32{
		0.5, -1,
		0.25, -0.75,
		0.5, 0.3,
		-1.2, 0.8,
	}, 1, 2, 2, 2)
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
	out, _ := c.Forward(xs)
	// (2−1)·1−2+2·(2−1)+0+1 = 2（torch s=1 p=1 d=2 in2x2 实测 [1,3,2,2]）
	if !equalShape(out.Shape(), []int{1, 3, 2, 2}) {
		t.Fatalf("fd shape %v", out.Shape())
	}
	s, _ := out.Sum()
	if err := s.Backward(nil); err != nil {
		t.Fatal(err)
	}
	const eps, tol = 1e-2, 5e-4
	checkFD(t, "convTdil.x", xs, xs.Grad(), eps, tol, lossFn)
	checkFD(t, "convTdil.w", c.weight, c.weight.Grad(), eps, tol, lossFn)
	checkFD(t, "convTdil.b", c.bias, c.bias.Grad(), eps, tol, lossFn)
}

// TestConvTranspose2dOutputPaddingFD: gx/gw/gb FD（stride=2 + op=1）。
func TestConvTranspose2dOutputPaddingFD(t *testing.T) {
	initx.SetSeed(13)
	c, _ := NewConvTranspose2d[float32](2, 3, [2]int{2, 2}, [2]int{2, 2}, [2]int{0, 0}, [2]int{1, 1}, [2]int{1, 1}, true)
	xs, err := gotorch.New([]float32{
		0.5, -1,
		0.25, -0.75,
		0.5, 0.3,
		-1.2, 0.8,
	}, 1, 2, 2, 2)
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
	out, _ := c.Forward(xs)
	if !equalShape(out.Shape(), []int{1, 3, 5, 5}) {
		t.Fatalf("fd shape %v", out.Shape())
	}
	s, _ := out.Sum()
	if err := s.Backward(nil); err != nil {
		t.Fatal(err)
	}
	const eps, tol = 1e-2, 5e-4
	checkFD(t, "convTop.x", xs, xs.Grad(), eps, tol, lossFn)
	checkFD(t, "convTop.w", c.weight, c.weight.Grad(), eps, tol, lossFn)
	checkFD(t, "convTop.b", c.bias, c.bias.Grad(), eps, tol, lossFn)
}

// TestConvTranspose2dOutputPaddingConstraint: op ≥ stride 且 ≥ dilation 报错
// （torch fwd "output padding must be smaller than either stride or dilation"）。
func TestConvTranspose2dOutputPaddingConstraint(t *testing.T) {
	if _, err := NewConvTranspose2d[float32](1, 1, [2]int{2, 2}, [2]int{1, 1}, [2]int{0, 0}, [2]int{1, 1}, [2]int{1, 1}, false); err == nil {
		t.Fatal("op=1 stride=1 dilation=1 must error")
	}
	if _, err := NewConvTranspose2d[float32](1, 1, [2]int{2, 2}, [2]int{2, 2}, [2]int{0, 0}, [2]int{1, 1}, [2]int{2, 2}, false); err == nil {
		t.Fatal("op=2 stride=2 dilation=1 must error")
	}
	if _, err := NewConvTranspose2d[float32](1, 1, [2]int{2, 2}, [2]int{2, 2}, [2]int{0, 0}, [2]int{1, 1}, [2]int{1, 1}, false); err != nil {
		t.Fatal("op=1 < stride=2 is legal and must pass:", err)
	}
	if _, err := NewConvTranspose2d[float32](1, 1, [2]int{2, 2}, [2]int{1, 1}, [2]int{0, 0}, [2]int{2, 2}, [2]int{1, 1}, false); err != nil {
		t.Fatal("op=1 < dilation=2 is legal and must pass:", err)
	}
}

// TestConvTransposeCompanion: conv_transpose(conv(x)) restores the input
// shape (stride 2, no pad, in 4×4: conv → 2×2, transpose → 4×4), and the
// adjoint identity holds when convT carries conv's relaid-out weights.
func TestConvTransposeCompanion(t *testing.T) {
	initx.SetSeed(3)
	conv, _ := NewConv2d[float32](2, 3, [2]int{2, 2}, [2]int{2, 2}, [2]int{0, 0}, [2]int{1, 1}, false, 1)
	tr, _ := NewConvTranspose2d[float32](3, 2, [2]int{2, 2}, [2]int{2, 2}, [2]int{0, 0}, [2]int{1, 1}, [2]int{0, 0}, false)
	x, err := gotorch.New([]float32{
		0.5, -1, 2, 1.5,
		0.25, -0.75, -2, 1,
		0.5, 0.3, -0.6, 1.7,
		-1.2, 0.8, 2.1, -0.4,
		-0.4, 1.1, -1.6, 0.9,
		0.2, -0.3, 1.4, -2.2,
		0.6, 0.1, -0.9, 1.3,
		-0.6, 0.4, 0.7, -1.1,
	}, 1, 2, 4, 4)
	if err != nil {
		t.Fatal(err)
	}
	mid, err := conv.Forward(x) // [1,3,2,2]
	if err != nil {
		t.Fatal(err)
	}
	if !equalShape(mid.Shape(), []int{1, 3, 2, 2}) {
		t.Fatalf("mid %v", mid.Shape())
	}
	back, err := tr.Forward(mid) // [1,2,4,4]
	if err != nil {
		t.Fatal(err)
	}
	if !equalShape(back.Shape(), []int{1, 2, 4, 4}) {
		t.Fatalf("restored %v want [1 2 4 4]", back.Shape())
	}
	// adjointness: ⟨conv(x), y⟩ == ⟨x, convT(y)⟩ for the transposed-weight
	// pair (minimal 1×1-kernel case; the 2×2 stride-2 backward is FD-checked
	// in TestConvTranspose2dFD)
	conv1, _ := NewConv2d[float32](2, 1, [2]int{1, 1}, [2]int{1, 1}, [2]int{0, 0}, [2]int{1, 1}, false, 1)
	tr1, _ := NewConvTranspose2d[float32](1, 2, [2]int{1, 1}, [2]int{1, 1}, [2]int{0, 0}, [2]int{1, 1}, [2]int{0, 0}, false)
	tr1.weight.Data()[0], tr1.weight.Data()[1] = conv1.weight.Data()[0], conv1.weight.Data()[1]
	x1, _ := gotorch.New([]float32{1, 2, 3, 4, 5, 6, 7, 8}, 1, 2, 2, 2)
	y1, _ := gotorch.New([]float32{1, -1, 2, 0.5}, 1, 1, 2, 2)
	cm1, _ := conv1.Forward(x1)
	tm1, _ := tr1.Forward(y1)
	d1 := dotF32(cm1.Data(), y1.Data())
	d2 := dotF32(x1.Data(), tm1.Data())
	f1, f2 := absF32(d1, 0), absF32(d2, 0)
	if f := absF32(d1, d2); f > 1e-2*max(f1, f2, 1) {
		t.Fatalf("adjoint ⟨conv(x),y⟩=%v vs ⟨x,convT(y)⟩=%v", d1, d2)
	}
}

// dotF32 sums a·b.
func dotF32(a, b []float32) float32 {
	var s float32
	for i := range a {
		s += a[i] * b[i]
	}
	return s
}
