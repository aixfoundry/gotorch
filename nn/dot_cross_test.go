package nn

import (
	"math"
	"math/rand"
	"testing"
)

// TestDotCross4Bitwise pins the cross-lane SIMD dotCross4 to the scalar
// per-lane left fold, bitwise, including adversarial sign-alternating /
// catastrophic-cancellation patterns (fastpath 条文 4).
func TestDotCross4Bitwise(t *testing.T) {
	rng := rand.New(rand.NewSource(11))
	cases := []struct{ cols, oc, oc0 int }{
		{1, 8, 4}, {3, 16, 0}, {64, 32, 4}, {1024, 24, 12}, {4096, 64, 16}, {10007, 40, 8},
	}
	for _, tc := range cases {
		gp := make([]float32, tc.cols*tc.oc)
		xr := make([]float32, tc.cols)
		for i := range gp {
			gp[i] = float32(rng.NormFloat64())
		}
		for i := range xr {
			xr[i] = float32(rng.NormFloat64())
		}
		// adversarial: sign-alternating + strong cancellation
		for i := range xr {
			xr[i] = float32(math.Pow(-1, float64(i))) * float32(1+i%3)
			gp[i*tc.oc] = -xr[i] * 1.0000001
		}
		// scalar reference: per-lane d += a[p]*b[p] in ascending p
		want := make([]float32, 4)
		for p := range tc.cols {
			gb := gp[p*tc.oc:]
			for k := range 4 {
				want[k] += xr[p] * gb[tc.oc0+k]
			}
		}
		got := make([]float32, 4)
		dotCross4(got, gp, xr, tc.oc, tc.oc0)
		for k := range 4 {
			if math.Float32bits(got[k]) != math.Float32bits(want[k]) {
				t.Fatalf("cols=%d oc=%d oc0=%d: lane%d = %v (%08x), want %v (%08x)",
					tc.cols, tc.oc, tc.oc0, k, got[k], math.Float32bits(got[k]), want[k], math.Float32bits(want[k]))
			}
		}
	}
}

// BenchmarkDotCross4: 4 lanes × cols contraction, p-major g.
func BenchmarkDotCross4(b *testing.B) {
	for _, cols := range []int{38 * 38, 76 * 76} {
		oc := 1024
		gp := make([]float32, cols*oc)
		xr := make([]float32, cols)
		for i := range gp {
			gp[i] = float32(i%7) * 0.01
		}
		for i := range xr {
			xr[i] = float32(i%13) * 0.01
		}
		acc := make([]float32, 4)
		b.Run("cross4", func(b *testing.B) {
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
