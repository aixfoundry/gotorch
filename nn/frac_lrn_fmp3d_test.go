package nn

import (
	"testing"

	"github.com/aixfoundry/gotorch"
)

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
