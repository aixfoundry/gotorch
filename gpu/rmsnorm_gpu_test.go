package gpu

import (
	"math"
	"math/rand"
	"testing"

	"github.com/aixfoundry/gotorch"
)

// TestRMSNormGPUVsCPU 前向驻留 + 反向（宿主 H2D）vs CPU。
func TestRMSNormGPUVsCPU(t *testing.T) {
	requireGPU(t)
	rng := rand.New(rand.NewSource(51))
	xs := randnF32(rng, 48)
	gs := randnF32(rng, 48)
	ws := randnF32(rng, 8)
	run := func(device bool) (out, gx, gw []float32) {
		x, _ := gotorch.New(xs, 6, 8)
		w, _ := gotorch.New(ws, 8)
		if device {
			wr, err := Resident(w)
			if err != nil {
				t.Fatal(err)
			}
			w = wr
			xr, err := Resident(x)
			if err != nil {
				t.Fatal(err)
			}
			x = xr
		}
		if err := x.SetRequiresGrad(true); err != nil {
			t.Fatal(err)
		}
		if err := w.SetRequiresGrad(true); err != nil {
			t.Fatal(err)
		}
		o, err := gotorch.RMSNorm(x, []int{8}, w, 1e-5)
		if err != nil {
			t.Fatal(err)
		}
		r, _ := gotorch.New(gs, 6, 8)
		if err := o.Backward(r); err != nil {
			t.Fatal(err)
		}
		if device {
			of, _ := Fetch(o)
			out = of.Impl.Data[of.Impl.Offset : of.Impl.Offset+of.Impl.Numel]
		} else {
			out = o.Impl.Data[o.Impl.Offset : o.Impl.Offset+o.Impl.Numel]
		}
		gx = gradHost(t, x)
		gw = gradHost(t, w)
		return
	}
	co, cgx, cgw := run(false)
	gof, ggx, ggw := run(true)
	tol := 2e-4
	for i := range co {
		if math.Abs(float64(co[i]-gof[i])) > tol {
			t.Fatalf("out[%d]: gpu %v vs cpu %v", i, gof[i], co[i])
		}
		if math.Abs(float64(cgx[i]-ggx[i])) > tol*math.Max(1, math.Abs(float64(cgx[i]))) {
			t.Fatalf("gx[%d]: gpu %v vs cpu %v", i, ggx[i], cgx[i])
		}
	}
	for j := range cgw {
		if math.Abs(float64(cgw[j]-ggw[j])) > tol*math.Max(1, math.Abs(float64(cgw[j]))) {
			t.Fatalf("gw[%d]: gpu %v vs cpu %v", j, ggw[j], cgw[j])
		}
	}
}
