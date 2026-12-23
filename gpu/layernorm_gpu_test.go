package gpu

import (
	"math"
	"math/rand"
	"testing"

	"github.com/aixfoundry/gotorch"
	"github.com/aixfoundry/gotorch/nn"
)

// TestLayerNormGPUVsCPU LN 前向驻留 + 反向（宿主计算 H2D）vs CPU：
// 前向逐元素、dx/dγ/dβ 对拍。
func TestLayerNormGPUVsCPU(t *testing.T) {
	requireGPU(t)
	rng := rand.New(rand.NewSource(21))
	xs := randnF32(rng, 48)
	gs := randnF32(rng, 48)
	ws := randnF32(rng, 8)
	bs := randnF32(rng, 8)
	for _, affine := range []bool{true, false} {
		t.Run(map[bool]string{true: "affine", false: "noaffine"}[affine], func(t *testing.T) {
			run := func(device bool) (out, gx, gw, gb []float32) {
				ln, err := nn.NewLayerNorm[float32]([]int{8}, 1e-5, affine)
				if err != nil {
					t.Fatal(err)
				}
				if affine {
					copy(ln.Weight().Impl.Data, ws)
					copy(ln.Bias().Impl.Data, bs)
				}
				x, _ := gotorch.New(xs, 6, 8)
				if device {
					if err := ToDevice(&ln.Module); err != nil {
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
				o, err := ln.Forward(x)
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
				if affine {
					gw = gradHost(t, ln.Weight())
					gb = gradHost(t, ln.Bias())
				}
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
			if affine {
				for j := range cgw {
					if math.Abs(float64(cgw[j]-ggw[j])) > tol*math.Max(1, math.Abs(float64(cgw[j]))) {
						t.Fatalf("gw[%d]: gpu %v vs cpu %v", j, ggw[j], cgw[j])
					}
					if math.Abs(float64(cgb[j]-ggb[j])) > tol*math.Max(1, math.Abs(float64(cgb[j]))) {
						t.Fatalf("gb[%d]: gpu %v vs cpu %v", j, ggb[j], cgb[j])
					}
				}
			}
		})
	}
}
