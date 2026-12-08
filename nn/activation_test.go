package nn

import (
	"math"
	"slices"
	"testing"

	"github.com/aixfoundry/gotorch"
)

// Batch-11 modules: forward hand-checks (torch 2.12.1 verified), PReLU
// parameter registration + gradient arrival, Sequential end-to-end, and the
// error paths surfaced at module construction.

func mustF32(t *testing.T, data []float32, size ...int) *gotorch.Tensor[float32] {
	t.Helper()
	x, err := gotorch.New(append([]float32{}, data...), size...)
	if err != nil {
		t.Fatal(err)
	}
	return x
}

func closeF32(a, b []float32, tol float64) bool {
	if len(a) != len(b) {
		return false
	}
	for i := range a {
		if math.Abs(float64(a[i]-b[i])) > tol {
			return false
		}
	}
	return true
}

func TestBatch11ModulesForward(t *testing.T) {
	t.Run("glu", func(t *testing.T) {
		m := NewGLU[float32](-1)
		// row split on [2,4]: a=[1,2,3,-4]/[9,8,7,6], b=[0.5,-0.5,2,1]/[-1,0,3,-2]
		y, err := m.Forward(mustF32(t, []float32{1, 2, 3, -4, 0.5, -0.5, 2, 1, 9, 8, 7, 6, -1, 0, 3, -2}, 2, 8))
		if err != nil {
			t.Fatal(err)
		}
		sig := func(v float32) float32 { return 1 / (1 + float32(math.Exp(-float64(v)))) }
		want := []float32{
			1 * sig(0.5), 2 * sig(-0.5), 3 * sig(2), -4 * sig(1),
			9 * sig(-1), 8 * sig(0), 7 * sig(3), 6 * sig(-2),
		}
		if !closeF32(y.Contiguous().Data(), want, 1e-5) {
			t.Fatalf("glu %v want %v", y.Contiguous().Data(), want)
		}
	})
	t.Run("celu", func(t *testing.T) {
		m := NewCELU[float32](1.5)
		y, err := m.Forward(mustF32(t, []float32{-3, 0, 2}, 3))
		if err != nil {
			t.Fatal(err)
		}
		want := []float32{float32(1.5 * math.Expm1(-2)), 0, 2}
		if !closeF32(y.Data(), want, 1e-5) {
			t.Fatalf("celu %v want %v", y.Data(), want)
		}
	})
	t.Run("softshrink", func(t *testing.T) {
		m := NewSoftshrink[float32](0.5)
		y, err := m.Forward(mustF32(t, []float32{-2, -0.5, 0.3, 1.5}, 4))
		if err != nil {
			t.Fatal(err)
		}
		want := []float32{-1.5, 0, 0, 1}
		if !closeF32(y.Data(), want, 1e-6) {
			t.Fatalf("softshrink %v want %v", y.Data(), want)
		}
	})
	t.Run("hardshrink", func(t *testing.T) {
		m := NewHardshrink[float32](0.5)
		y, err := m.Forward(mustF32(t, []float32{-2, -0.5, 0.3, 1.5}, 4))
		if err != nil {
			t.Fatal(err)
		}
		want := []float32{-2, 0, 0, 1.5}
		if !closeF32(y.Data(), want, 1e-6) {
			t.Fatalf("hardshrink %v want %v", y.Data(), want)
		}
	})
	t.Run("threshold", func(t *testing.T) {
		m := NewThreshold[float32](0.25, -9)
		y, err := m.Forward(mustF32(t, []float32{-1, 0.25, 0.3}, 3))
		if err != nil {
			t.Fatal(err)
		}
		want := []float32{-9, -9, 0.3}
		if !closeF32(y.Data(), want, 1e-6) {
			t.Fatalf("threshold %v want %v", y.Data(), want)
		}
	})
	t.Run("pixelShuffleUnshuffle", func(t *testing.T) {
		ps := NewPixelShuffle[float32](2)
		x := mustF32(t, []float32{0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15}, 1, 4, 2, 2)
		y, err := ps.Forward(x)
		if err != nil {
			t.Fatal(err)
		}
		if !slices.Equal(y.Shape(), []int{1, 1, 4, 4}) {
			t.Fatalf("pixel_shuffle shape %v", y.Shape())
		}
		want := []float32{0, 4, 1, 5, 8, 12, 9, 13, 2, 6, 3, 7, 10, 14, 11, 15}
		if !closeF32(y.Contiguous().Data(), want, 0) {
			t.Fatalf("pixel_shuffle %v want %v", y.Contiguous().Data(), want)
		}
		pu := NewPixelUnshuffle[float32](2)
		z, err := pu.Forward(y)
		if err != nil {
			t.Fatal(err)
		}
		if !slices.Equal(z.Shape(), []int{1, 4, 2, 2}) || !closeF32(z.Contiguous().Data(), x.Data(), 0) {
			t.Fatalf("unshuffle %v %v", z.Shape(), z.Contiguous().Data())
		}
	})
	t.Run("channelShuffle", func(t *testing.T) {
		m := NewChannelShuffle[float32](2)
		y, err := m.Forward(mustF32(t, []float32{1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16}, 1, 4, 2, 2))
		if err != nil {
			t.Fatal(err)
		}
		want := []float32{1, 2, 3, 4, 9, 10, 11, 12, 5, 6, 7, 8, 13, 14, 15, 16}
		if !closeF32(y.Contiguous().Data(), want, 0) {
			t.Fatalf("channel_shuffle %v want %v", y.Contiguous().Data(), want)
		}
	})
	t.Run("cosineSimilarity", func(t *testing.T) {
		m := NewCosineSimilarity[float32](1, 1e-8)
		// torch: rows [1,2]·[2,1]/(√5·√5)=0.8; [0,3]·[3,0]=0
		x1 := mustF32(t, []float32{1, 2, 0, 3}, 2, 2)
		x2 := mustF32(t, []float32{2, 1, 3, 0}, 2, 2)
		y, err := m.Forward(x1, x2)
		if err != nil {
			t.Fatal(err)
		}
		want := []float32{0.8, 0}
		if !closeF32(y.Data(), want, 1e-5) {
			t.Fatalf("cosine %v want %v", y.Data(), want)
		}
	})
	t.Run("pairwiseDistance", func(t *testing.T) {
		m := NewPairwiseDistance[float32](2)
		// rows: ‖[1,2]−[4,6]‖=5; ‖[0,3]−[3,-1]‖=5
		x1 := mustF32(t, []float32{1, 2, 0, 3}, 2, 2)
		x2 := mustF32(t, []float32{4, 6, 3, -1}, 2, 2)
		y, err := m.Forward(x1, x2)
		if err != nil {
			t.Fatal(err)
		}
		want := []float32{5, 5}
		if !closeF32(y.Data(), want, 1e-4) {
			t.Fatalf("pairwise %v want %v", y.Data(), want)
		}
	})
}

// TestBatch11ModuleGrad: PReLU weight registration + gradient arrival on both
// leaves; GLU grad reaches the input.
func TestBatch11ModuleGrad(t *testing.T) {
	t.Run("preluRegistrationAndGrad", func(t *testing.T) {
		p, err := NewPReLU[float32](1)
		if err != nil {
			t.Fatal(err)
		}
		names := []string{}
		for name := range p.Parameters() {
			names = append(names, name)
		}
		if len(names) != 1 || names[0] != "weight" {
			t.Fatalf("parameters %v want [weight]", names)
		}
		if got := p.Weight().Data()[0]; got != 0.25 {
			t.Fatalf("torch default a=0.25, got %v", got)
		}
		w := p.Weight()
		x := mustF32(t, []float32{-2, -0.5, 0.5, 2}, 4)
		if err := x.SetRequiresGrad(true); err != nil {
			t.Fatal(err)
		}
		y, err := p.Forward(x)
		if err != nil {
			t.Fatal(err)
		}
		s, err := y.Sum()
		if err != nil {
			t.Fatal(err)
		}
		if err := s.Backward(nil); err != nil {
			t.Fatal(err)
		}
		// gx: [0.25, 0.25, 1, 1]（x 全非 0，kink 未触及）；gw = Σ g·x over
		// x<0 = −2.5
		gx := x.Grad().Data()
		wantX := []float32{0.25, 0.25, 1, 1}
		if !closeF32(gx, wantX, 1e-6) {
			t.Fatalf("prelu gx %v want %v", gx, wantX)
		}
		if gw := w.Grad(); gw == nil || math.Abs(float64(gw.Data()[0])-2.5+5) > 1e-6 {
			t.Fatalf("prelu gw %v want -2.5", gw)
		}
	})
	t.Run("preluMultiChannel", func(t *testing.T) {
		// C=3：weight [3] 按通道；forward 钉值 torch 2.12.1
		// x=[[-1,0.5,-2],[3,-0.4,0]], w=[-0.5,0.8,1.5] → [[0.5,0.5,-3],[3,-0.32,0]]。
		p, err := NewPReLU[float32](3)
		if err != nil {
			t.Fatal(err)
		}
		w := p.Weight()
		copy(w.Data(), []float32{-0.5, 0.8, 1.5})
		x := mustF32(t, []float32{-1, 0.5, -2, 3, -0.4, 0}, 2, 3)
		if err := x.SetRequiresGrad(true); err != nil {
			t.Fatal(err)
		}
		y, err := p.Forward(x)
		if err != nil {
			t.Fatal(err)
		}
		want := []float32{0.5, 0.5, -3, 3, -0.32, 0}
		if !closeF32(y.Data(), want, 1e-6) {
			t.Fatalf("prelu C=3 forward %v want %v", y.Data(), want)
		}
		ones, err := gotorch.Ones[float32](y.Shape()...)
		if err != nil {
			t.Fatal(err)
		}
		if err := y.Backward(ones); err != nil {
			t.Fatal(err)
		}
		// gx 钉值 [-0.5,1,1.5,1,0.8,1.5]；gw [-1,-0.4,-2]。
		wantX := []float32{-0.5, 1, 1.5, 1, 0.8, 1.5}
		if !closeF32(x.Grad().Data(), wantX, 1e-6) {
			t.Fatalf("prelu C=3 gx %v want %v", x.Grad().Data(), wantX)
		}
		wantW := []float32{-1, -0.4, -2}
		if !closeF32(w.Grad().Data(), wantW, 1e-6) {
			t.Fatalf("prelu C=3 gw %v want %v", w.Grad().Data(), wantW)
		}
		// C 不匹配报错（torch "Mismatch of parameter numbers and input
		// channel size"）。
		bad := mustF32(t, make([]float32, 4), 2, 2)
		if _, err := p.Forward(bad); err == nil {
			t.Fatal("prelu C mismatch must error")
		}
	})
	t.Run("gluGradReachesInput", func(t *testing.T) {
		m := NewGLU[float32](-1)
		x := mustF32(t, []float32{1, 2, 3, -4, 0.5, -0.5, 2, 1}, 2, 4)
		if err := x.SetRequiresGrad(true); err != nil {
			t.Fatal(err)
		}
		y, err := m.Forward(x)
		if err != nil {
			t.Fatal(err)
		}
		s, _ := y.Sum()
		if err := s.Backward(nil); err != nil {
			t.Fatal(err)
		}
		g := x.Grad()
		if g == nil {
			t.Fatal("no grad at GLU input")
		}
		if !slices.Equal(g.Shape(), x.Shape()) {
			t.Fatalf("grad shape %v want %v", g.Shape(), x.Shape())
		}
	})
}

// TestBatch11Sequential wires Linear→PReLU→ChannelShuffle end-to-end and
// checks every parameter gradient exists (PixelShuffle needs a rank-4 input,
// which Linear alone does not produce; ChannelShuffle works on [N,C,·]).
func TestBatch11Sequential(t *testing.T) {
	fc, err := NewLinear[float32](6, 8, true)
	if err != nil {
		t.Fatal(err)
	}
	prelu, err := NewPReLU[float32](1)
	if err != nil {
		t.Fatal(err)
	}
	cs := NewChannelShuffle[float32](2) // after the reshape bridge: [N,8,1,1] interleaved
	seq, err := NewSequential[float32](fc, prelu, newViewStage(8, 1, 1), cs)
	if err != nil {
		t.Fatal(err)
	}
	x := mustF32(t, []float32{
		0.1, -0.2, 0.3, 0.4, -0.5, 0.6, -0.7, 0.8, -0.9, 1.0, 1.1, -1.2,
	}, 2, 6)
	out, err := seq.Forward(x)
	if err != nil {
		t.Fatal(err)
	}
	if !slices.Equal(out.Shape(), []int{2, 8, 1, 1}) {
		t.Fatalf("seq out shape %v", out.Shape())
	}
	loss, err := out.Sum()
	if err != nil {
		t.Fatal(err)
	}
	if err := loss.Backward(nil); err != nil {
		t.Fatal(err)
	}
	for name, p := range seq.Parameters() {
		if p.Grad() == nil {
			t.Fatalf("%s: no grad through the Sequential", name)
		}
		if !slices.Equal(p.Grad().Shape(), p.Shape()) {
			t.Fatalf("%s: grad shape %v vs param %v", name, p.Grad().Shape(), p.Shape())
		}
	}
}

// TestBatch11ModuleErrors module-level error paths.
func TestBatch11ModuleErrors(t *testing.T) {
	if _, err := NewPReLU[float32](0); err == nil {
		t.Fatal("numParameters 0 must error")
	}
	m := NewGLU[float32](-1)
	if _, err := m.Forward(mustF32(t, make([]float32, 6), 2, 3)); err == nil {
		t.Fatal("GLU odd dim must error")
	}
	ps := NewPixelShuffle[float32](2)
	if _, err := ps.Forward(mustF32(t, make([]float32, 12), 1, 3, 2, 2)); err == nil {
		t.Fatal("PixelShuffle 3 %% 4 must error")
	}
	cs := NewChannelShuffle[float32](3)
	if _, err := cs.Forward(mustF32(t, make([]float32, 16), 1, 4, 2, 2)); err == nil {
		t.Fatal("ChannelShuffle 4 %% 3 must error")
	}
}
