package gpu

import (
	"math"
	"math/rand"
	"testing"

	"github.com/aixfoundry/gotorch"
	"github.com/aixfoundry/gotorch/nn"
)

// TestGroupNormGPUVsCPU GN 前向驻留 + 反向 vs CPU（(N,C,H,W) NCHW）。
func TestGroupNormGPUVsCPU(t *testing.T) {
	requireGPU(t)
	rng := rand.New(rand.NewSource(31))
	xs := randnF32(rng, 2*4*3*3)
	gs := randnF32(rng, 2*4*3*3)
	ws := randnF32(rng, 4)
	bs := randnF32(rng, 4)
	for _, tc := range []struct {
		name   string
		groups int
	}{{"g2", 2}, {"g4", 4}, {"instance", 4}} {
		t.Run(tc.name, func(t *testing.T) {
			gn, err := nn.NewGroupNorm[float32](4, tc.groups, 1e-5, true)
			if err != nil {
				t.Fatal(err)
			}
			copy(gn.Weight().Impl.Data, ws)
			copy(gn.Bias().Impl.Data, bs)
			run := func(device bool) (out, gx, gw, gb []float32) {
				gn.Weight().ZeroGrad()
				gn.Bias().ZeroGrad()
				x, _ := gotorch.New(xs, 2, 4, 3, 3)
				if device {
					if err := ToDevice(&gn.Module); err != nil {
						t.Fatal(err)
					}
					xr, err := Resident(x)
					if err != nil {
						t.Fatal(err)
					}
					x = xr
				}
				if err := x.SetRequiresGrad(true); err != nil {
					t.Fatal(err)
				}
				o, err := gn.Forward(x)
				if err != nil {
					t.Fatal(err)
				}
				r, _ := gotorch.New(gs, 2, 4, 3, 3)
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
				gw = gradHost(t, gn.Weight())
				gb = gradHost(t, gn.Bias())
				return
			}
			co, cgx, cgw, cgb := run(false)
			gof, ggx, ggw, ggb := run(true)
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
				if math.Abs(float64(cgb[j]-ggb[j])) > tol*math.Max(1, math.Abs(float64(cgb[j]))) {
					t.Fatalf("gb[%d]: gpu %v vs cpu %v", j, ggb[j], cgb[j])
				}
			}
		})
	}
}
