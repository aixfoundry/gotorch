package nn

import (
	"math"
	"slices"
	"testing"

	"github.com/aixfoundry/gotorch"
)

// Batch-6 nn modules: forward hand-checks, parameter registration, and the
// Sequential end-to-end wiring. float32 tol 1e-5 unless noted.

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
