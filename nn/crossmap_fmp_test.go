package nn

import (
	"testing"

	"github.com/aixfoundry/gotorch"
)

// CrossMapLRN2d module: torch 2.12.1 pins (probe cmlrn — the ACROSS-channel
// sliding-window kernel, distinct from LocalResponseNorm's functional
// recipe), FD-checked gradient, error paths, and Sequential wiring.

// TestCrossMapLRN2dModule: forward + weighted-gradient pins on the
// {1..5}×[1,1] channel ladder (size 3 α=.5 β=.75 k=1), plus the flat-plane
// case [1,2,3,4] with α=1e-4.
func TestCrossMapLRN2dModule(t *testing.T) {
	m, err := NewCrossMapLRN2d[float64](3, 0.5, 0.75, 1.0)
	if err != nil {
		t.Fatal(err)
	}
	x, _ := gotorch.New([]float64{1, 2, 3, 4, 5}, 1, 5, 1, 1)
	if err := x.SetRequiresGrad(true); err != nil {
		t.Fatal(err)
	}
	y, err := m.Forward(x)
	if err != nil {
		t.Fatal(err)
	}
	// torch pin: [0.634700622, 0.8107200929, 0.78254229, 0.7392090706, 1.0511205191]
	if !closeVec(y.Data(), []float64{
		0.634700622, 0.8107200929, 0.78254229, 0.7392090706, 1.0511205191}, 1e-9) {
		t.Fatalf("cmlrn out %v", y.Data())
	}
	// weighted gradient pin (torch autograd, coeff [0.5,1.5,-1,2,0.25])
	coef, _ := gotorch.New([]float64{0.5, 1.5, -1.0, 2.0, 0.25}, 1, 5, 1, 1)
	weighted, err := gotorch.Mul(y, coef)
	if err != nil {
		t.Fatal(err)
	}
	sum, err := weighted.Sum()
	if err != nil {
		t.Fatal(err)
	}
	if err := sum.Backward(nil); err != nil {
		t.Fatal(err)
	}
	if !closeVec(x.Grad().Data(), []float64{
		0.2740752686, 0.3390779639, -0.5664728023, -0.0204187537, -0.0200024284}, 1e-9) {
		t.Fatalf("cmlrn gx %v", x.Grad().Data())
	}

	// flat plane pin [1,2,3,4] C=2 H=3 W=4 α=1e-4 (torch cm3_grad probe)
	m3, _ := NewCrossMapLRN2d[float64](3, 1e-4, 0.75, 1.0)
	x3, _ := gotorch.New([]float64{
		0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11,
		12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23,
	}, 1, 2, 3, 4)
	if err := x3.SetRequiresGrad(true); err != nil {
		t.Fatal(err)
	}
	y3, err := m3.Forward(x3)
	if err != nil {
		t.Fatal(err)
	}
	coef3, _ := gotorch.New([]float64{
		0, 0.01, 0.02, 0.03, 0.04, 0.05, 0.06, 0.07, 0.08, 0.09, 0.10, 0.11,
		0.12, 0.13, 0.14, 0.15, 0.16, 0.17, 0.18, 0.19, 0.20, 0.21, 0.22, 0.23,
	}, 1, 2, 3, 4)
	w3, err := gotorch.Mul(y3, coef3)
	if err != nil {
		t.Fatal(err)
	}
	s3, err := w3.Sum()
	if err != nil {
		t.Fatal(err)
	}
	if err := s3.Backward(nil); err != nil {
		t.Fatal(err)
	}
	want3 := []float64{
		0, 0.0099572146, 0.019896626, 0.0298123716,
		0.0396986416, 0.049549689, 0.0593598395, 0.0691234999,
		0.0788351679, 0.0884894403, 0.0980810211, 0.10760473,
		0.1187130164, 0.1283560985, 0.1379202434, 0.1473971477,
		0.1567786606, 0.1660567984, 0.1752237589, 0.1842719351,
		0.1931939277, 0.2019825578, 0.2106308781, 0.2191321837,
	}
	if !closeVec(x3.Grad().Data(), want3, 1e-9) {
		t.Fatalf("cmlrn flat gx %v", x3.Grad().Data())
	}

	// error paths + Sequential wiring
	if _, err := NewCrossMapLRN2d[float64](0, 1e-4, 0.75, 1); err == nil {
		t.Fatal("size 0 must reject")
	}
	bad, _ := NewCrossMapLRN2d[float64](3, 1e-4, 0.75, 1)
	rank3, _ := gotorch.New([]float64{1, 2, 3}, 1, 3, 1)
	if _, err := bad.Forward(rank3); err == nil {
		t.Fatal("rank 3 must reject")
	}
	if _, err := NewSequential[float64](m); err != nil {
		t.Fatal(err)
	}
	// defaults fill the torch values
	md, err := NewCrossMapLRN2d[float64](5, 0, 0, 0)
	if err != nil {
		t.Fatal(err)
	}
	if md.Alpha != 1e-4 || md.Beta != 0.75 || md.K != 1 {
		t.Fatalf("defaults α=%v β=%v k=%v", md.Alpha, md.Beta, md.K)
	}
}

// TestFractionalMaxPool3dModule: torch pin with explicit _random_samples
// [0.3,0.4,0.6] — F.fractional_max_pool3d(arange(48) [1,1,4,4,3], k=(1,1,1),
// output_size=(2,3,2)) → [0,2,6,8,9,11,36,38,42,44,45,47]; seed
// reproducibility via the root RNG; error paths.
func TestFractionalMaxPool3dModule(t *testing.T) {
	f, err := NewFractionalMaxPool3d[float64]([3]int{1, 1, 1}, [3]int{2, 3, 2})
	if err != nil {
		t.Fatal(err)
	}
	rs, _ := gotorch.New([]float64{0.3, 0.4, 0.6}, 1, 1, 3)
	f.SetRandomSamples(rs)
	x, _ := gotorch.New([]float64{
		0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11,
		12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23,
		24, 25, 26, 27, 28, 29, 30, 31, 32, 33, 34, 35,
		36, 37, 38, 39, 40, 41, 42, 43, 44, 45, 46, 47,
	}, 1, 1, 4, 4, 3)
	y, err := f.Forward(x)
	if err != nil {
		t.Fatal(err)
	}
	if !equalShape(y.Shape(), []int{1, 1, 2, 3, 2}) {
		t.Fatalf("shape %v", y.Shape())
	}
	if !closeVec(y.Data(), []float64{0, 2, 6, 8, 9, 11, 36, 38, 42, 44, 45, 47}, 1e-12) {
		t.Fatalf("fmp3 %v", y.Data())
	}
	// seed reproducibility (nil samples → root RNG)
	gotorch.Seed(31)
	f2, _ := NewFractionalMaxPool3d[float64]([3]int{1, 1, 1}, [3]int{2, 3, 2})
	a, err := f2.Forward(x)
	if err != nil {
		t.Fatal(err)
	}
	gotorch.Seed(31)
	b, err := f2.Forward(x)
	if err != nil {
		t.Fatal(err)
	}
	if !closeVec(a.Data(), b.Data(), 1e-12) {
		t.Fatal("same seed must reproduce")
	}
	if _, err := NewSequential[float64](f2); err != nil {
		t.Fatal(err)
	}
	// error paths
	if _, err := NewFractionalMaxPool3d[float64]([3]int{0, 1, 1}, [3]int{1, 1, 1}); err == nil {
		t.Fatal("zero kernel must reject")
	}
	if _, err := NewFractionalMaxPool3d[float64]([3]int{1, 1, 1}, [3]int{1, 0, 1}); err == nil {
		t.Fatal("zero output must reject")
	}
}
