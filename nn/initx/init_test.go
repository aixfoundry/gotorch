package initx

import (
	"math"
	"slices"
	"testing"

	"github.com/aixfoundry/gotorch"
)

// init sanity: bounds and variance against the init.py formulas (P3 spec:
// large-sample mean/variance boundary assertions, fixed seed). Explicit
// float32 tolerance 1e-5 where hand-checked.
func TestInit(t *testing.T) {
	SetSeed(42)

	t.Run("kaimingUniformBound", func(t *testing.T) {
		// Linear [out=128, in=256], a=√5 (torch passes math.sqrt(5); the
		// gain squares it): gain = sqrt(2/(1+a²)) = sqrt(2/6) = 1/√3,
		// std = gain/√fan_in, bound = √3·std = sqrt(1/256) = 1/16.
		w, _ := gotorch.New(make([]float32, 128*256), 128, 256)
		if err := KaimingUniform_(w, math.Sqrt(5)); err != nil {
			t.Fatal(err)
		}
		wantBound := 1.0 / 16.0
		for _, v := range w.Data() {
			if float64(v) < -wantBound-1e-6 || float64(v) > wantBound+1e-6 {
				t.Fatalf("value %v outside ±%v", v, wantBound)
			}
		}
		// uniform variance = bound²/3 ≈ 1/(3·256)
		wantVar := wantBound * wantBound / 3
		var mean, varSum float64
		for _, v := range w.Data() {
			mean += float64(v)
		}
		mean /= float64(len(w.Data()))
		for _, v := range w.Data() {
			d := float64(v) - mean
			varSum += d * d
		}
		gotVar := varSum / float64(len(w.Data())-1)
		if math.Abs(gotVar-wantVar) > 0.15*wantVar {
			t.Fatalf("variance %v vs want %v (15%% band)", gotVar, wantVar)
		}
	})

	t.Run("xavierUniformBound", func(t *testing.T) {
		// [out=100, in=200], gain=1 → bound = sqrt(6/300) = sqrt(0.02)
		w, _ := gotorch.New(make([]float32, 100*200), 100, 200)
		if err := XavierUniform_(w, 1); err != nil {
			t.Fatal(err)
		}
		wantBound := math.Sqrt(6.0 / 300.0)
		for _, v := range w.Data() {
			if float64(v) < -wantBound-1e-6 || float64(v) > wantBound+1e-6 {
				t.Fatalf("value %v outside ±%v", v, wantBound)
			}
		}
	})

	t.Run("kaimingNormalVariance", func(t *testing.T) {
		// [64, 128]: std² = gain²/fan_in = 2/128 = 1/64
		w, _ := gotorch.New(make([]float32, 64*128), 64, 128)
		if err := KaimingNormal_(w, 0); err != nil {
			t.Fatal(err)
		}
		var mean, varSum float64
		for _, v := range w.Data() {
			mean += float64(v)
		}
		mean /= float64(len(w.Data()))
		for _, v := range w.Data() {
			d := float64(v) - mean
			varSum += d * d
		}
		gotVar := varSum / float64(len(w.Data())-1)
		if math.Abs(gotVar-1.0/64.0) > 0.15/64.0 {
			t.Fatalf("variance %v vs want %v", gotVar, 1.0/64.0)
		}
	})

	t.Run("fillHelpers", func(t *testing.T) {
		w, _ := gotorch.New(make([]float32, 8), 4, 2)
		if err := Constant_(w, 3.5); err != nil {
			t.Fatal(err)
		}
		for _, v := range w.Data() {
			if v != 3.5 {
				t.Fatalf("constant_ got %v", v)
			}
		}
		if err := Ones_(w); err != nil {
			t.Fatal(err)
		}
		if w.Data()[0] != 1 || w.Data()[7] != 1 {
			t.Fatal("ones_ failed")
		}
		if err := Zeros_(w); err != nil {
			t.Fatal(err)
		}
		if w.Data()[3] != 0 {
			t.Fatal("zeros_ failed")
		}
		if err := Normal_(w, 5, 0.01); err != nil {
			t.Fatal(err)
		}
		if math.Abs(float64(w.Data()[0])-5) > 0.1 {
			t.Fatalf("normal_ mean off: %v", w.Data()[0])
		}
	})

	t.Run("seedReproducible", func(t *testing.T) {
		SetSeed(7)
		a, _ := gotorch.New(make([]float32, 32), 32, 1)
		if err := Normal_(a, 0, 1); err != nil {
			t.Fatal(err)
		}
		SetSeed(7)
		b, _ := gotorch.New(make([]float32, 32), 32, 1)
		if err := Normal_(b, 0, 1); err != nil {
			t.Fatal(err)
		}
		if !slices.Equal(a.Data(), b.Data()) {
			t.Fatal("same seed must reproduce the same draws")
		}
	})
}
