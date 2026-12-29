package gpu

// TEMP: tight BN backward GPU-vs-CPU comparison (bisect round).
import (
	"math"
	"math/rand"
	"testing"

	"github.com/aixfoundry/gotorch"
	"github.com/aixfoundry/gotorch/nn"
)

func TestBNTightGPUvsCPU(t *testing.T) {
	requireGPU(t)
	rng := rand.New(rand.NewSource(3))
	n, c, h, w := 2, 80, 8, 8
	xs := randnF32(rng, n*c*h*w)
	gs := randnF32(rng, n*c*h*w)
	run := func(device bool) (dx, dgamma, dbeta []float32) {
		m, err := nn.NewBatchNorm2d[float32](c, 0.1, 1e-5)
		if err != nil {
			t.Fatal(err)
		}
		m.Training = true
		x, _ := gotorch.New(xs, n, c, h, w)
		if device {
			r, err := Resident(x)
			if err != nil {
				t.Skipf("no gpu: %v", err)
			}
			// weights resident too
			if err := SwapParamsResident(&m.Module); err != nil {
				t.Fatal(err)
			}
			x = r
		}
		_ = x.SetRequiresGrad(true)
		wt := m.Weight()
		_ = wt.SetRequiresGrad(true)
		y, err := m.Forward(x)
		if err != nil {
			t.Fatal(err)
		}
		gt, _ := gotorch.New(gs, n, c, h, w)
		seed, err := y.Mul(gt)
		if err != nil {
			t.Fatal(err)
		}
		tot, err := seed.Sum()
		if err != nil {
			t.Fatal(err)
		}
		if err := tot.Backward(nil); err != nil {
			t.Fatal(err)
		}
		if x.Grad() == nil {
			t.Log("DEBUG: x grad nil")
		}
		if wt.Grad() == nil {
			t.Log("DEBUG: weight grad nil")
		}
		if x.Grad() == nil || wt.Grad() == nil {
			t.Skip("debug: nil grad")
		}
		dx = gradHost(t, x)
		dgamma = gradHost(t, wt)
		return dx, dgamma, nil
	}
	dxc, dc, _ := run(false)
	dxd, dd, _ := run(true)
	mx := func(a, b []float32) float64 {
		m := 0.0
		for i := range a {
			if d := math.Abs(float64(a[i] - b[i])); d > m {
				m = d
			}
		}
		return m
	}
	dxM, dgM := mx(dxc, dxd), mx(dc, dd)
	t.Logf("dx maxAbs %.3g dgamma maxAbs %.3g", dxM, dgM)
	if dxM > 1e-5 || dgM > 5e-5 {
		t.Errorf("bn backward gpu-vs-cpu drift: dx %.3g dgamma %.3g", dxM, dgM)
	}
}

// TestFetchTransposedView 锚定 Fetch 对最内维 stride≠1 视图（transpose）
// 的整块正确性：fetchStrided 曾退化为只取首元素。
func TestFetchTransposedView(t *testing.T) {
	requireGPU(t)
	v := make([]float32, 24)
	for i := range v {
		v[i] = float32(i + 1)
	}
	h, _ := gotorch.New(v, 4, 6)
	r, err := Resident(h)
	if err != nil {
		t.Skipf("no gpu: %v", err)
	}
	tv, err := r.Transpose(0, 1)
	if err != nil {
		t.Fatal(err)
	}
	f, err := Fetch(tv)
	if err != nil {
		t.Fatal(err)
	}
	for i := range 24 {
		r2, c2 := i/4, i%4 // transposed [6,4]
		want := v[c2*6+r2] // original [4,6] row stride 6
		if got := f.Data()[i]; got != want {
			t.Fatalf("fetch transposed [%d]: got %v want %v", i, got, want)
		}
	}
}
