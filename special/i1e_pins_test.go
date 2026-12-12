package special

import (
	"math"
	"testing"

	"github.com/aixfoundry/gotorch"
)

// TestI1eNegativeAxisPins: fnI1e 奇函数符号修复（torch.special.i1e 探针）。
func TestI1eNegativeAxisPins(t *testing.T) {
	xs := []float64{-12.0, -3.5, -0.3, -0.05, 0.05, 0.3, 3.5, 12.0}
	want := []float64{-0.111464299290181, -0.18739997660304997, -0.11237756063983881, -0.023788167866549567,
		0.023788167866549567, 0.11237756063983881, 0.18739997660304997, 0.111464299290181}
	x, err := gotorch.New(xs, 8)
	if err != nil {
		t.Fatal(err)
	}
	got, err := I1e(x)
	if err != nil {
		t.Fatal(err)
	}
	for i, w := range want {
		if math.Abs(got.Data()[i]-w) > 1e-6 {
			t.Fatalf("i1e[%d](x=%v)=%v want %v", i, xs[i], got.Data()[i], w)
		}
	}
}
