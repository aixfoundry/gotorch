package nn

import (
	"slices"
	"testing"

	"github.com/aixfoundry/gotorch"
)

// Pooling/conv/pad/LRN generalization modules: torch 2.12.1 pins
// (probe scripts lp3d/munpool/cvt1d/refpad3/cmlrn/fmp3).

// TestReflectionPad3dModule: torch pin — reflect pad 1 on arange(8)
// [1,1,2,2,2]; every output position's gradient is 8 for Σ-loss.
func TestReflectionPad3dModule(t *testing.T) {
	m, err := NewReflectionPad3d[float32]([6]int{1, 1, 1, 1, 1, 1})
	if err != nil {
		t.Fatal(err)
	}
	x, _ := gotorch.New([]float32{0, 1, 2, 3, 4, 5, 6, 7}, 1, 1, 2, 2, 2)
	y, err := m.Forward(x)
	if err != nil {
		t.Fatal(err)
	}
	if !equalShape(y.Shape(), []int{1, 1, 4, 4, 4}) {
		t.Fatalf("shape %v", y.Shape())
	}
	// torch F.pad(x, (1,)*6, 'reflect') pin
	want := []float32{
		7, 6, 7, 6, 5, 4, 5, 4, 7, 6, 7, 6, 5, 4, 5, 4,
		3, 2, 3, 2, 1, 0, 1, 0, 3, 2, 3, 2, 1, 0, 1, 0,
		7, 6, 7, 6, 5, 4, 5, 4, 7, 6, 7, 6, 5, 4, 5, 4,
		3, 2, 3, 2, 1, 0, 1, 0, 3, 2, 3, 2, 1, 0, 1, 0,
	}
	if !slices.Equal(y.Data(), want) {
		t.Fatalf("refpad3 %v", y.Data())
	}
	// gradient: every input cell reflects into 8 output positions
	if err := x.SetRequiresGrad(true); err != nil {
		t.Fatal(err)
	}
	yg, err := m.Forward(x)
	if err != nil {
		t.Fatal(err)
	}
	sum, err := yg.Sum()
	if err != nil {
		t.Fatal(err)
	}
	if err := sum.Backward(nil); err != nil {
		t.Fatal(err)
	}
	for i, g := range x.Grad().Data() {
		if absF32(g, 8) > 1e-5 {
			t.Fatalf("refpad3 grad[%d]=%v want 8", i, g)
		}
	}
	// Sequential wiring + pad-too-large error
	if _, err := NewSequential[float32](m); err != nil {
		t.Fatal(err)
	}
	big, _ := NewReflectionPad3d[float32]([6]int{2, 2, 2, 2, 2, 2})
	if _, err := big.Forward(x); err == nil {
		t.Fatal("pad 2 ≥ dim size 2 must error")
	}
}
