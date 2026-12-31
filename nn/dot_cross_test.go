package nn

import (
	"math"
	"math/rand"
	"testing"
)

// TestDotCrossTol pins the tolerance cross-lane kernel to the scalar
// per-lane reference in tolerance (rtol 2e-5·atol 1e-5), including
// sign-alternating / catastrophic-cancellation adversarial patterns.
func TestDotCrossTol(t *testing.T) {
	rng := rand.New(rand.NewSource(11))
	cases := []struct{ cols, oc, oc0 int }{
		{1, 8, 4}, {3, 16, 0}, {64, 32, 4}, {1024, 24, 12}, {4096, 64, 16}, {10007, 40, 8},
	}
	for _, tc := range cases {
		gpt := make([]float32, tc.cols*4)
		xr := make([]float32, tc.cols)
		for i := range gpt {
			gpt[i] = float32(rng.NormFloat64())
		}
		for i := range xr {
			xr[i] = float32(rng.NormFloat64())
		}
		// adversarial: sign-alternating + strong cancellation
		for i := range xr {
			xr[i] = float32(math.Pow(-1, float64(i))) * float32(1+i%3)
			gpt[i*4] = -xr[i] * 1.0000001
		}
		want := make([]float32, 4)
		for p := range tc.cols {
			g := gpt[p*4:]
			for k := range 4 {
				want[k] += xr[p] * g[k]
			}
		}
		got := make([]float32, 4)
		if !dotCrossTol(got, gpt, xr) {
			t.Skip("dotCrossTol declined (vl<4)")
		}
		for k := range 4 {
			if math.Abs(float64(got[k]-want[k])) > 2e-5*math.Abs(float64(want[k]))+1e-5 {
				t.Fatalf("cols=%d oc=%d oc0=%d: lane%d = %v, want %v (tolerance)",
					tc.cols, tc.oc, tc.oc0, k, got[k], want[k])
			}
		}
	}
}

// TestDotTolPins dotTol vs the scalar left fold in tolerance.
func TestDotTol(t *testing.T) {
	rng := rand.New(rand.NewSource(5))
	// n below the 8·vl vector gate (vl=16 → 128) falls back to the scalar
	// fold in dotT itself; dotTol only accepts what it vectorizes.
	for _, n := range []int{128, 1000, 5776, 100003} {
		a := make([]float32, n)
		b := make([]float32, n)
		for i := range a {
			a[i] = float32(rng.NormFloat64())
			b[i] = float32(rng.NormFloat64())
		}
		var want float32
		for i := range a {
			want += a[i] * b[i]
		}
		got, ok := dotTol(a, b)
		if !ok {
			t.Fatalf("n=%d declined", n)
		}
		if math.Abs(float64(got-want)) > 2e-5*math.Abs(float64(want))+1e-5 {
			t.Fatalf("n=%d: %v, want %v (tolerance)", n, got, want)
		}
	}
}

// BenchmarkDotCross4: 4 lanes × cols contraction, p-major g — the
// tolerance dotCrossTol kernel vs the per-lane bitwise dotCross4 assembly
// vs the scalar fold.
func BenchmarkDotCross4(b *testing.B) {
	for _, cols := range []int{38 * 38, 76 * 76} {
		oc := 1024
		gp := make([]float32, cols*oc)
		gpt := make([]float32, cols*4)
		xr := make([]float32, cols)
		for i := range gp {
			gp[i] = float32(i%7) * 0.01
		}
		for p := range cols {
			for k := range 4 {
				gpt[p*4+k] = float32((p+k)%7) * 0.01
			}
		}
		for i := range xr {
			xr[i] = float32(i%13) * 0.01
		}
		acc := make([]float32, 4)
		b.Run("crossTol", func(b *testing.B) {
			for b.Loop() {
				dotCrossTol(acc, gpt, xr)
			}
		})
		b.Run("cross4-bitwise", func(b *testing.B) {
			for b.Loop() {
				dotCross4(acc, gp, xr, oc, 0)
			}
		})
		b.Run("scalar4", func(b *testing.B) {
			for b.Loop() {
				for p := range cols {
					gb := gp[p*oc:]
					for k := range 4 {
						acc[k] += xr[p] * gb[k]
					}
				}
			}
		})
	}
}
