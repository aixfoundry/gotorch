package nn

import (
	"testing"

	"github.com/aixfoundry/gotorch"
	"github.com/aixfoundry/gotorch/nn/initx"
)

// TestInstanceNorm2dRunning: train updates the running buffers with the
// torch 2.12.1 instance_norm rule (per-sample means / per-sample unbiased
// variances averaged over N, momentum mix); eval normalizes with them.
// Torch pins for x={1,3,5,7} [1,2,1,2]: rm=[0.2,0.6], rv=[1.1,1.1]; eval
// out=(x−rm)/sqrt(rv+1e-5); with γ=[1.5,−0.5], β=[0.25,−0.25] the affine
// eval pin is [1.3941499064251375, 4.254524672487981, −2.3476081617794184,
// −3.3010664171336996].
func TestInstanceNorm2dRunning(t *testing.T) {
	initx.SetSeed(11)
	m, err := NewInstanceNorm2d[float64](2, 0.1, 1e-5, true, true)
	if err != nil {
		t.Fatal(err)
	}
	m.Train(true)
	x, _ := gotorch.New([]float64{1, 3, 5, 7}, 1, 2, 1, 2)
	out, err := m.Forward(x)
	if err != nil {
		t.Fatal(err)
	}
	// train output: per-sample standardize → [-1,1,-1,1], then γ/β
	if !closeVec(out.Data(), []float64{-0.9999950000374997, 0.9999950000374997, -0.9999950000374997, 0.9999950000374997}, 1e-9) {
		t.Fatalf("train out %v", out.Data())
	}
	rm, rv := m.RunningMean().Data(), m.RunningVar().Data()
	if !closeVec(rm, []float64{0.2, 0.6}, 1e-9) || !closeVec(rv, []float64{1.1, 1.1}, 1e-9) {
		t.Fatalf("running rm=%v rv=%v", rm, rv)
	}
	// eval path uses the running stats: set γ/β to the torch pin values
	w, b := m.Weight(), m.Bias()
	copy(w.Data(), []float64{1.5, -0.5})
	copy(b.Data(), []float64{0.25, -0.25})
	m.Train(false)
	outE, err := m.Forward(x)
	if err != nil {
		t.Fatal(err)
	}
	if !closeVec(outE.Data(), []float64{
		1.3941499064251375, 4.254524672487981, -2.3476081617794184, -3.3010664171336996}, 1e-9) {
		t.Fatalf("eval out %v", outE.Data())
	}
}

// TestInstanceNorm2dNoTrack: track_running_stats=false → eval errors
// (torch raises too), train still normalizes.
func TestInstanceNorm2dNoTrack(t *testing.T) {
	m, _ := NewInstanceNorm2d[float64](2, 0.1, 1e-5, false, false)
	m.Train(false)
	x, _ := gotorch.New([]float64{1, 3, 5, 7}, 1, 2, 1, 2)
	if _, err := m.Forward(x); err == nil {
		t.Fatal("eval without track_running_stats must error")
	}
	m.Train(true)
	out, err := m.Forward(x)
	if err != nil {
		t.Fatal(err)
	}
	if !closeVec(out.Data(), []float64{-0.9999950000374997, 0.9999950000374997, -0.9999950000374997, 0.9999950000374997}, 1e-9) {
		t.Fatalf("train noaffine out %v", out.Data())
	}
	// wrong shape errors
	rank1, _ := gotorch.New([]float64{1, 2}, 2)
	if _, err := m.Forward(rank1); err == nil {
		t.Fatal("rank 1 must error")
	}
	wrongC, errWC := gotorch.New(make([]float64, 12), 1, 3, 2, 2)
	if errWC != nil {
		t.Fatalf("fixture: %v", errWC)
	}
	if _, err := m.Forward(wrongC); err == nil {
		t.Fatal("C=3 vs numFeatures=2 must error")
	}
}

// TestGroupNormModule: hand case through the module + Sequential wiring.
// torch pin: group_norm([1,2,3,4] [1,4], groups=2, w=2, b=1, eps=0) =
// [-1, 3, -1, 3].
func TestGroupNormModule(t *testing.T) {
	g, err := NewGroupNorm[float64](4, 2, 0, true)
	if err != nil {
		t.Fatal(err)
	}
	w, b := g.Weight(), g.Bias()
	for i := range 4 {
		w.Data()[i] = 2
		b.Data()[i] = 1
	}
	seq, err := NewSequential(g)
	if err != nil {
		t.Fatal(err)
	}
	x, _ := gotorch.New([]float64{1, 2, 3, 4}, 1, 4)
	out, err := seq.Forward(x)
	if err != nil {
		t.Fatal(err)
	}
	if !closeVec(out.Data(), []float64{-1, 3, -1, 3}, 1e-9) {
		t.Fatalf("groupnorm module out %v", out.Data())
	}
	// bad constructor args
	if _, err := NewGroupNorm[float64](4, 3, 0, true); err == nil {
		t.Fatal("groups=3 must not divide channels=4")
	}
}

// TestInstanceNorm2dGrad: γ/β gradients flow through the root op (analytic
// group_norm backward), verified against FD via the root package harness on
// the same values (TestFDInstanceNorm); here we just assert gradients exist
// and match a hand-computed γ grad for g=1 (gw = Σ x̂ per channel = 0).
func TestInstanceNorm2dGrad(t *testing.T) {
	m, _ := NewInstanceNorm2d[float64](2, 0.1, 1e-5, true, false)
	m.Train(true)
	x, _ := gotorch.New([]float64{1, 3, 5, 7}, 1, 2, 1, 2)
	out, err := m.Forward(x)
	if err != nil {
		t.Fatal(err)
	}
	sum, err := out.Sum()
	if err != nil {
		t.Fatal(err)
	}
	if err := sum.Backward(nil); err != nil {
		t.Fatal(err)
	}
	if !closeVec(m.Weight().Grad().Data(), []float64{0, 0}, 1e-9) {
		t.Fatalf("gw %v (Σx̂=0 for g=1)", m.Weight().Grad().Data())
	}
	if !closeVec(m.Bias().Grad().Data(), []float64{2, 2}, 1e-9) {
		t.Fatalf("gb %v (2 elements per channel)", m.Bias().Grad().Data())
	}
}

// closeVec is the slice helper over closeF64.
func closeVec(a, b []float64, tol float64) bool {
	if len(a) != len(b) {
		return false
	}
	for i := range a {
		if !closeF64(a[i], b[i], tol) {
			return false
		}
	}
	return true
}
