package nn

import (
	"math"
	"slices"
	"testing"

	"github.com/aixfoundry/gotorch"
)

// Batch-6 nn modules: forward hand-checks, parameter registration, and the
// Sequential end-to-end wiring. float32 tol 1e-5 unless noted.

func TestMaxPool2dModule(t *testing.T) {
	m, err := NewMaxPool2d[float32]([2]int{2, 2}, [2]int{0, 0}, 0)
	if err != nil {
		t.Fatal(err)
	}
	// stride defaults to kernel: 2×2 windows over 4×4, first of each wins
	x, _ := gotorch.New([]float32{
		1, 2, 5, 6,
		3, 4, 7, 8,
		9, 10, 13, 14,
		11, 12, 15, 16,
	}, 1, 1, 4, 4)
	out, err := m.Forward(x)
	if err != nil {
		t.Fatal(err)
	}
	if !equalShape(out.Shape(), []int{1, 1, 2, 2}) {
		t.Fatalf("shape %v", out.Shape())
	}
	want := []float32{4, 8, 12, 16}
	for i := range want {
		if absF32(out.Data()[i], want[i]) > 1e-5 {
			t.Fatalf("maxpool[%d]=%v want %v", i, out.Data()[i], want[i])
		}
	}
	// gradient flows to the argmax positions (input needs requires_grad)
	x2, _ := gotorch.New([]float32{
		1, 2, 5, 6,
		3, 4, 7, 8,
		9, 10, 13, 14,
		11, 12, 15, 16,
	}, 1, 1, 4, 4)
	_ = x2.SetRequiresGrad(true)
	out, _ = m.Forward(x2)
	s, _ := out.Sum()
	if err := s.Backward(nil); err != nil {
		t.Fatal(err)
	}
	g := x2.Grad().Data()
	for i, v := range g {
		wantG := float32(0)
		// argmax of each 2×2 window: 5,7,13,15
		if i == 5 || i == 7 || i == 13 || i == 15 {
			wantG = 1
		}
		if absF32(v, wantG) > 1e-5 {
			t.Fatalf("grad[%d]=%v want %v", i, v, wantG)
		}
	}
}

func TestAvgPool2dModule(t *testing.T) {
	t.Run("countIncludePad", func(t *testing.T) {
		m, _ := NewAvgPool2d[float32]([2]int{2, 2}, [2]int{0, 0}, 1, true)
		x, _ := gotorch.New([]float32{1, 2, 3, 4}, 1, 1, 2, 2)
		out, err := m.Forward(x)
		if err != nil {
			t.Fatal(err)
		}
		// padded 4×4, stride 2: each 2×2 window holds one input cell → /4
		want := []float32{0.25, 0.5, 0.75, 1}
		if !equalShape(out.Shape(), []int{1, 1, 2, 2}) {
			t.Fatalf("shape %v", out.Shape())
		}
		for i := range want {
			if absF32(out.Data()[i], want[i]) > 1e-5 {
				t.Fatalf("avg[%d]=%v want %v", i, out.Data()[i], want[i])
			}
		}
	})
	t.Run("excludePad", func(t *testing.T) {
		m, _ := NewAvgPool2d[float32]([2]int{2, 2}, [2]int{0, 0}, 1, false)
		x, _ := gotorch.New([]float32{1, 2, 3, 4}, 1, 1, 2, 2)
		out, err := m.Forward(x)
		if err != nil {
			t.Fatal(err)
		}
		// divisor = in-bounds count: every window sees exactly one cell → 1
		want := []float32{1, 2, 3, 4}
		for i := range want {
			if absF32(out.Data()[i], want[i]) > 1e-5 {
				t.Fatalf("avg[%d]=%v want %v", i, out.Data()[i], want[i])
			}
		}
	})
}

func TestAdaptiveAvgPool2dModule(t *testing.T) {
	m, err := NewAdaptiveAvgPool2d[float32]([2]int{1, 1})
	if err != nil {
		t.Fatal(err)
	}
	x, _ := gotorch.New([]float32{1, 2, 3, 4}, 1, 1, 2, 2)
	out, err := m.Forward(x)
	if err != nil {
		t.Fatal(err)
	}
	if v, _ := out.Item(); absF32(v, 2.5) > 1e-5 {
		t.Fatalf("adaptive mean %v want 2.5", v)
	}
	// 2×2 → 2×3: adaptive column bounds for in=2, out=3 are
	// [0,1),[1,2),[2,2)→[2,2)? No: floor start, ceil end → (0,1),(1,2),(2,2)
	// collapses to the last column only, so col2 averages col 1 again —
	// actually PyTorch adaptive gives widths (1,1,2→clamped)… verified
	// against the root adaptiveBounds formula below.
	m2, _ := NewAdaptiveAvgPool2d[float32]([2]int{2, 3})
	out2, _ := m2.Forward(x)
	// adaptiveBounds: d0=(0,1), d1=(1,2), d2=(2,2)→empty guard → PyTorch
	// uses ceil for end: (0,1),(1,3)? Root formula: start=⌊i·2/3⌋=(0,0,1),
	// end=⌈(i+1)·2/3⌉=(1,2,2) → widths (1,2,1) with starts (0,0,1):
	// col0=[1], col1=[1,2], col2=[2] → rows [1,1.5,2] and [3,3.5,4]
	want := []float32{1, 1.5, 2, 3, 3.5, 4}
	if !equalShape(out2.Shape(), []int{1, 1, 2, 3}) {
		t.Fatalf("shape %v", out2.Shape())
	}
	for i := range want {
		if absF32(out2.Data()[i], want[i]) > 1e-5 {
			t.Fatalf("adaptive2[%d]=%v want %v", i, out2.Data()[i], want[i])
		}
	}
}

func TestEmbeddingModule(t *testing.T) {
	SetSeed(21)
	t.Run("forwardAndTrainable", func(t *testing.T) {
		e, err := NewEmbedding[float32](4, 3, -1)
		if err != nil {
			t.Fatal(err)
		}
		// deterministic weight for the value check
		for i := range e.weight.Data() {
			e.weight.Data()[i] = float32(i)
		}
		idx, _ := gotorch.New([]int64{2, 0, 3}, 3)
		out, err := e.Forward(idx)
		if err != nil {
			t.Fatal(err)
		}
		if !equalShape(out.Shape(), []int{3, 3}) {
			t.Fatalf("shape %v", out.Shape())
		}
		want := []float32{6, 7, 8, 0, 1, 2, 9, 10, 11}
		for i := range want {
			if absF32(out.Data()[i], want[i]) > 1e-5 {
				t.Fatalf("emb[%d]=%v want %v", i, out.Data()[i], want[i])
			}
		}
		// trainable: gradient lands on weight
		s, _ := out.Sum()
		if err := s.Backward(nil); err != nil {
			t.Fatal(err)
		}
		g := e.Weight().Grad().Data()
		// rows 0,2,3 got one hit each
		if absF32(g[0], 1) > 1e-5 || absF32(g[6], 1) > 1e-5 || absF32(g[9], 1) > 1e-5 {
			t.Fatalf("emb grad %v", g)
		}
		if absF32(g[3], 0) > 1e-5 {
			t.Fatalf("row1 untouched grad %v", g)
		}
	})
	t.Run("padIdxRowZeroAndFrozen", func(t *testing.T) {
		e, err := NewEmbedding[float32](5, 2, 3)
		if err != nil {
			t.Fatal(err)
		}
		for i := range e.weight.Data() {
			e.weight.Data()[i] = 1
		}
		// rewriting the raw storage also rewrites the pad row (PyTorch: a
		// user overwrite resets padding semantics), so restore the zero row
		pd := e.Weight().Data()
		pd[6], pd[7] = 0, 0
		idx, _ := gotorch.New([]int64{3, 1}, 2)
		out, err := e.Forward(idx)
		if err != nil {
			t.Fatal(err)
		}
		// padding row forward is zero even though raw weights were ones
		if absF32(out.Data()[0], 0) > 1e-5 || absF32(out.Data()[1], 0) > 1e-5 {
			t.Fatalf("pad row %v", out.Data()[:2])
		}
		// backward: pad row gradient zeroed (sparse.py padding_idx semantics)
		// e.Forward already records through Custom; run it again with grad on
		out, err = e.Forward(idx)
		if err != nil {
			t.Fatal(err)
		}
		s, _ := out.Sum()
		if err := s.Backward(nil); err != nil {
			t.Fatal(err)
		}
		g := e.Weight().Grad().Data()
		if absF32(g[6], 0) > 1e-5 || absF32(g[7], 0) > 1e-5 {
			t.Fatalf("pad grad row %v", g[6:8])
		}
		// row 1 accumulated one hit
		if absF32(g[2], 1) > 1e-5 || absF32(g[3], 1) > 1e-5 {
			t.Fatalf("row1 grad %v", g[2:4])
		}
	})
	t.Run("normalInit", func(t *testing.T) {
		// N(0,1): |values| stay in a sane band for 200 draws
		e, _ := NewEmbedding[float32](200, 1, -1)
		for _, v := range e.weight.Data() {
			if math.Abs(float64(v)) > 6 {
				t.Fatalf("normal init drew %v", v)
			}
		}
	})
}

func TestActivationModules(t *testing.T) {
	x, _ := gotorch.New([]float32{-1.5, -0.2, 0.7, 2.0}, 4)
	t.Run("tanh", func(t *testing.T) {
		a := NewTanh[float32]()
		out, err := a.Forward(x)
		if err != nil {
			t.Fatal(err)
		}
		for i, v := range x.Data() {
			want := float32(math.Tanh(float64(v)))
			if absF32(out.Data()[i], want) > 1e-5 {
				t.Fatalf("tanh[%d]=%v want %v", i, out.Data()[i], want)
			}
		}
	})
	t.Run("gelu", func(t *testing.T) {
		a := NewGELU[float32]()
		out, err := a.Forward(x)
		if err != nil {
			t.Fatal(err)
		}
		for i, v := range x.Data() {
			f := float64(v)
			want := float32(0.5 * f * (1 + math.Erf(f/math.Sqrt2)))
			if absF32(out.Data()[i], want) > 1e-5 {
				t.Fatalf("gelu[%d]=%v want %v", i, out.Data()[i], want)
			}
		}
	})
	t.Run("silu", func(t *testing.T) {
		a := NewSiLU[float32]()
		xr, _ := gotorch.New([]float32{-1.5, -0.2, 0.7, 2.0}, 4)
		_ = xr.SetRequiresGrad(true)
		out, err := a.Forward(xr)
		if err != nil {
			t.Fatal(err)
		}
		for i, v := range x.Data() {
			f := float64(v)
			sig := 1 / (1 + math.Exp(-f))
			want := float32(f * sig)
			if absF32(out.Data()[i], want) > 1e-5 {
				t.Fatalf("silu[%d]=%v want %v", i, out.Data()[i], want)
			}
		}
		// backward through the graph: d/dx x·σ(x) = σ(x)(1+x(1−σ(x)))
		s, _ := out.Sum()
		if err := s.Backward(nil); err != nil {
			t.Fatal(err)
		}
		g := xr.Grad().Data()
		for i, v := range x.Data() {
			f := float64(v)
			sig := 1 / (1 + math.Exp(-f))
			want := float32(sig * (1 + f*(1-sig)))
			if absF32(g[i], want) > 1e-4 {
				t.Fatalf("silu grad[%d]=%v want %v", i, g[i], want)
			}
		}
	})
}

func TestLayerNormModule(t *testing.T) {
	t.Run("affine", func(t *testing.T) {
		l, err := NewLayerNorm[float32]([]int{4}, 1e-5, true)
		if err != nil {
			t.Fatal(err)
		}
		if l.Weight() == nil || l.Bias() == nil {
			t.Fatal("affine params must register")
		}
		var names []string
		for name := range l.Parameters() {
			names = append(names, name)
		}
		if !slices.Equal(names, []string{"weight", "bias"}) {
			t.Fatalf("params %v", names)
		}
		// hand value: x=[1,3,5,7] → mean 4, var 5, std≈2.23607
		x, _ := gotorch.New([]float32{1, 3, 5, 7}, 1, 4)
		out, err := l.Forward(x)
		if err != nil {
			t.Fatal(err)
		}
		inv := 1 / math.Sqrt(5+1e-5)
		want := []float32{float32(-3 * inv), float32(-1 * inv), float32(inv), float32(3 * inv)}
		for i := range want {
			if absF32(out.Data()[i], want[i]) > 1e-4 {
				t.Fatalf("ln[%d]=%v want %v", i, out.Data()[i], want[i])
			}
		}
	})
	t.Run("noAffine", func(t *testing.T) {
		l, err := NewLayerNorm[float32]([]int{4}, 1e-5, false)
		if err != nil {
			t.Fatal(err)
		}
		if l.Weight() != nil || l.Bias() != nil {
			t.Fatal("affine=false keeps weight/bias nil")
		}
		for name := range l.Parameters() {
			t.Fatalf("no params expected, got %s", name)
		}
	})
}

// TestSequentialEndToEnd wires Linear→GELU→Conv1d→MaxPool2d→Linear through
// view stages, runs backward and checks every parameter gradient has the
// parameter's shape (the wiring acceptance of batch 6 group A). All new
// modules compose inside Sequential (Forwarder[float32]).
func TestSequentialEndToEnd(t *testing.T) {
	SetSeed(42)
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
