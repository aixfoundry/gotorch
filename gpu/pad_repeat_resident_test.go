package gpu

import (
	"math/rand"
	"testing"

	"github.com/aixfoundry/gotorch"
)

// eqOrDie 逐位一致断言（驻留 round-trip 是纯搬运+宿主确定性内核）。
func eqOrDie(t *testing.T, name string, a, b []float32) {
	t.Helper()
	for i := range a {
		if a[i] != b[i] {
			t.Fatalf("%s[%d]: %v vs %v", name, i, a[i], b[i])
		}
	}
}

// TestPadRepeatResidentRoundTrip ConstantPadNd / RepeatInterleave 驻留
// round-trip：fwd+bwd 与宿主逐位一致（同 upsample 约定，见
// gpu/dispatch.go 头注释）。
func TestPadRepeatResidentRoundTrip(t *testing.T) {
	requireGPU(t)
	var padSeed, repSeed []float32
	rng := rand.New(rand.NewSource(17))
	xs := randnF32(rng, 2*3*4*5)

	t.Run("pad", func(t *testing.T) {
		run := func(device bool) (out, dx []float32) {
			xt, err := gotorch.New(append([]float32(nil), xs...), 2, 3, 4, 5)
			if err != nil {
				t.Fatal(err)
			}
			if device {
				if xt, err = Resident(xt); err != nil {
					t.Fatal(err)
				}
			}
			if err := xt.SetRequiresGrad(true); err != nil {
				t.Fatal(err)
			}
			p, err := xt.ConstantPadNd([]int{1, 2, 1, 1}, 0.5)
			if err != nil {
				t.Fatal(err)
			}
			if device {
				f, err := Fetch(p)
				if err != nil {
					t.Fatal(err)
				}
				out = f.Impl.Data
			} else {
				out = p.Data()
			}
			st, err := gotorch.New(padSeed, p.Impl.Sizes...)
			if err != nil {
				t.Fatal(err)
			}
			if err := p.Backward(st); err != nil {
				t.Fatalf("backward: %v", err)
			}
			if device {
				g, err := Fetch(xt.Grad())
				if err != nil {
					t.Fatal(err)
				}
				dx = g.Impl.Data
			} else {
				dx = xt.Grad().Data()
			}
			return out, dx
		}
		padSeed = make([]float32, 2*3*6*8) // (2,3,4,5)+(1,2,1,1) → (2,3,6,8)
		for i := range padSeed {
			padSeed[i] = float32(rng.NormFloat64())
		}
		gout, gdx := run(true)
		cout, cdx := run(false)
		eqOrDie(t, "pad out", gout, cout)
		eqOrDie(t, "pad dx", gdx, cdx)
	})

	t.Run("repeat", func(t *testing.T) {
		xs2 := xs[:20]
		run := func(device bool) (out, dx []float32) {
			xt, err := gotorch.New(append([]float32(nil), xs2...), 4, 5)
			if err != nil {
				t.Fatal(err)
			}
			if device {
				if xt, err = Resident(xt); err != nil {
					t.Fatal(err)
				}
			}
			if err := xt.SetRequiresGrad(true); err != nil {
				t.Fatal(err)
			}
			r, err := xt.RepeatInterleave(3, 0)
			if err != nil {
				t.Fatal(err)
			}
			if device {
				f, err := Fetch(r)
				if err != nil {
					t.Fatal(err)
				}
				out = f.Impl.Data
			} else {
				out = r.Data()
			}
			st, err := gotorch.New(repSeed, r.Impl.Sizes...)
			if err != nil {
				t.Fatal(err)
			}
			if err := r.Backward(st); err != nil {
				t.Fatalf("backward: %v", err)
			}
			if device {
				g, err := Fetch(xt.Grad())
				if err != nil {
					t.Fatal(err)
				}
				dx = g.Impl.Data
			} else {
				dx = xt.Grad().Data()
			}
			return out, dx
		}
		repSeed = make([]float32, 60)
		for i := range repSeed {
			repSeed[i] = float32(rng.NormFloat64())
		}
		gout, gdx := run(true)
		cout, cdx := run(false)
		eqOrDie(t, "repeat out", gout, cout)
		eqOrDie(t, "repeat dx", gdx, cdx)
	})
}
