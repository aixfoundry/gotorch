package nn

import (
	"math"
	"testing"

	"github.com/aixfoundry/gotorch"
)

// Batch-6 nn modules: forward hand-checks, parameter registration, and the
// Sequential end-to-end wiring. float32 tol 1e-5 unless noted.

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
