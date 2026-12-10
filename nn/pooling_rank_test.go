package nn

import (
	"slices"
	"testing"

	"github.com/aixfoundry/gotorch"
)

// Pooling/conv/pad/LRN generalization modules: torch 2.12.1 pins
// (probe scripts lp3d/munpool/cvt1d/refpad3/cmlrn/fmp3).

// TestMaxUnpool1dModule: roundtrip a MaxPool1dWithIndices output; torch
// reference [1..6] k=2 → values 2/4/6 back at flats 1/3/5.
func TestMaxUnpool1dModule(t *testing.T) {
	m, err := NewMaxUnpool1d[float32](6)
	if err != nil {
		t.Fatal(err)
	}
	x, _ := gotorch.New([]float32{1, 2, 3, 4, 5, 6}, 1, 1, 6)
	o, idx, err := gotorch.MaxPool1dWithIndices(x, []int{2}, nil, 0, 0)
	if err != nil {
		t.Fatal(err)
	}
	u, err := m.Unpool(o, idx)
	if err != nil {
		t.Fatal(err)
	}
	if !equalShape(u.Shape(), []int{1, 1, 6}) {
		t.Fatalf("shape %v", u.Shape())
	}
	want := make([]float32, 6)
	for _, p := range []int64{1, 3, 5} {
		want[p] = float32(p + 1)
	}
	if !slices.Equal(u.Data(), want) {
		t.Fatalf("unpool1d %v want %v", u.Data(), want)
	}
	// SetIndices path + Sequential wiring
	o2, idx2, _ := gotorch.MaxPool1dWithIndices(x, []int{2}, nil, 0, 0)
	m2, _ := NewMaxUnpool1d[float32](6)
	m2.SetIndices(idx2)
	if _, err := NewSequential[float32](m2); err != nil {
		t.Fatal(err)
	}
	u2, err := m2.Forward(o2)
	if err != nil {
		t.Fatal(err)
	}
	if !slices.Equal(u2.Data(), want) {
		t.Fatalf("SetIndices unpool %v", u2.Data())
	}
	if _, err := NewMaxUnpool1d[float32](0); err == nil {
		t.Fatal("zero output size must error")
	}
	m3, _ := NewMaxUnpool1d[float32](4)
	if _, err := m3.Forward(o); err == nil {
		t.Fatal("Forward without indices must error")
	}
}

// TestAdaptiveMaxPool2dModule: torch pin — adaptive max of
// arange(12) [1,1,3,4] to (2,2) = [5,7,9,11]; Sequential wiring.
func TestAdaptiveMaxPool2dModule(t *testing.T) {
	m, err := NewAdaptiveMaxPool2d[float32]([2]int{2, 2})
	if err != nil {
		t.Fatal(err)
	}
	x, _ := gotorch.New([]float32{0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11}, 1, 1, 3, 4)
	y, err := m.Forward(x)
	if err != nil {
		t.Fatal(err)
	}
	if !equalShape(y.Shape(), []int{1, 1, 2, 2}) {
		t.Fatalf("shape %v", y.Shape())
	}
	// windows: rows {0,1},{2}; cols {0,1},{2,3} → [5,7,9,11]
	want := []float32{5, 7, 9, 11}
	if !slices.Equal(y.Data(), want) {
		t.Fatalf("adaptive max2d %v want %v", y.Data(), want)
	}
	if _, err := NewSequential[float32](m); err != nil {
		t.Fatal(err)
	}
	if _, err := NewAdaptiveMaxPool2d[float32]([2]int{0, 2}); err == nil {
		t.Fatal("zero output must error")
	}
}

// TestLPPool3dModule: torch pins — p=2 k=(2,2,2) over arange(24)
// [1,1,2,3,4] → [30, 34.69870315]; p=1 k=(2,2,2) s=(1,2,2) → [68, 84].
func TestLPPool3dModule(t *testing.T) {
	m, err := NewLPPool3d[float64]([3]int{2, 2, 2}, [3]int{0, 0, 0}, 2)
	if err != nil {
		t.Fatal(err)
	}
	x, _ := gotorch.New([]float64{
		0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11,
		12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23,
	}, 1, 1, 2, 3, 4)
	y, err := m.Forward(x)
	if err != nil {
		t.Fatal(err)
	}
	if !equalShape(y.Shape(), []int{1, 1, 1, 1, 2}) {
		t.Fatalf("shape %v", y.Shape())
	}
	if !closeVec(y.Data(), []float64{30, 34.698703145794944}, 1e-9) {
		t.Fatalf("lp3d p2 %v", y.Data())
	}
	// p=1 with explicit stride
	m1, _ := NewLPPool3d[float64]([3]int{2, 2, 2}, [3]int{1, 2, 2}, 1)
	y1, err := m1.Forward(x)
	if err != nil {
		t.Fatal(err)
	}
	if !closeVec(y1.Data(), []float64{68, 84}, 1e-9) {
		t.Fatalf("lp3d p1 %v", y1.Data())
	}
	// gradient pin (torch autograd): seed [1,2] on the p=2 output
	if err := x.SetRequiresGrad(true); err != nil {
		t.Fatal(err)
	}
	yg, err := m.Forward(x)
	if err != nil {
		t.Fatal(err)
	}
	seed, _ := gotorch.New([]float64{1, 2}, 1, 1, 1, 1, 2)
	if err := yg.Backward(seed); err != nil {
		t.Fatal(err)
	}
	wantG := []float64{
		0, 0.0333333333, 0.1152780835, 0.1729171253,
		0.1333333333, 0.1666666667, 0.3458342506, 0.4034732924,
		0, 0, 0, 0,
		0.4, 0.4333333333, 0.8069465848, 0.8645856266,
		0.5333333333, 0.5666666667, 1.0375027519, 1.0951417936,
		0, 0, 0, 0,
	}
	if !closeVec(x.Grad().Data(), wantG, 1e-8) {
		t.Fatalf("lp3d gx %v", x.Grad().Data())
	}
	if _, err := NewLPPool3d[float64]([3]int{0, 2, 2}, [3]int{1, 1, 1}, 2); err == nil {
		t.Fatal("zero kernel must reject")
	}
	if _, err := NewLPPool3d[float64]([3]int{2, 2, 2}, [3]int{1, 1, 1}, 3); err == nil {
		t.Fatal("norm 3 must reject")
	}
}
