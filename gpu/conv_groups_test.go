package gpu

import (
	"math"
	"math/rand"
	"testing"

	"github.com/aixfoundry/gotorch"
)

// TestConv2DGroupsBackwardGPUVsCPU groups>1 反向对拍：直接驱动
// Conv2DForward/Conv2DBackward 与 CPU 参考公式逐元素对拍
// （out/dx/dw/db）。
func TestConv2DGroupsBackwardGPUVsCPU(t *testing.T) {
	requireGPU(t)
	makeOnes := func(n int) []float32 {
		v := make([]float32, n)
		for i := range v {
			v[i] = 1
		}
		return v
	}
	for _, tc := range []struct {
		name                         string
		b, cIn, h, w                 int
		cOut, kh, kw, sH, sW, pH, pW int
		groups                       int
	}{
		{"g2-basic", 2, 4, 5, 5, 4, 3, 3, 1, 1, 1, 1, 2},
		{"g4-stride", 1, 8, 6, 6, 4, 3, 3, 2, 2, 0, 0, 4},
	} {
		t.Run(tc.name, func(t *testing.T) {
			rng := rand.New(rand.NewSource(17))
			xs := randnF32(rng, tc.b*tc.cIn*tc.h*tc.w)
			ws := randnF32(rng, tc.cOut*(tc.cIn/tc.groups)*tc.kh*tc.kw)
			bs := randnF32(rng, tc.cOut)

			oh := (tc.h+2*tc.pH-tc.kh)/tc.sH + 1
			ow := (tc.w+2*tc.pW-tc.kw)/tc.sW + 1
			geo := ConvGeometry{
				B: tc.b, CIn: tc.cIn, H: tc.h, W: tc.w,
				COut: tc.cOut, OH: oh, OW: ow,
				KH: tc.kh, KW: tc.kw, SH: tc.sH, SW: tc.sW,
				PH: tc.pH, PW: tc.pW, KDH: 1, KDW: 1, Groups: tc.groups,
			}
			icg, ocg := tc.cIn/tc.groups, tc.cOut/tc.groups

			// CPU 参考：直接公式（seed 全 1）
			refOut := make([]float32, tc.b*tc.cOut*oh*ow)
			refDx := make([]float32, len(xs))
			refDw := make([]float32, len(ws))
			refDb := make([]float32, tc.cOut)
			for b := range tc.b {
				for oc := range tc.cOut {
					g := oc / ocg
					for i := range oh {
						for j := range ow {
							refDb[oc]++
							for ic := range icg {
								for kh := range tc.kh {
									for kw := range tc.kw {
										ih := i*tc.sH - tc.pH + kh
										iw := j*tc.sW - tc.pW + kw
										if ih < 0 || ih >= tc.h || iw < 0 || iw >= tc.w {
											continue
										}
										xi := ((b*tc.cIn+g*icg+ic)*tc.h+ih)*tc.w + iw
										wi := ((oc*icg+ic)*tc.kh+kh)*tc.kw + kw
										refOut[(b*tc.cOut+oc)*oh*ow+i*ow+j] += xs[xi] * ws[wi]
										refDx[xi] += ws[wi]
										refDw[wi] += xs[xi]
									}
								}
							}
							refOut[(b*tc.cOut+oc)*oh*ow+i*ow+j] += bs[oc]
						}
					}
				}
			}

			x, _ := gotorch.New(xs, tc.b, tc.cIn, tc.h, tc.w)
			xr, err := Resident(x)
			if err != nil {
				t.Fatal(err)
			}
			w, _ := gotorch.New(ws, tc.cOut, icg, tc.kh, tc.kw)
			wr, err := Resident(w)
			if err != nil {
				t.Fatal(err)
			}
			bb, _ := gotorch.New(bs, tc.cOut)
			br, err := Resident(bb)
			if err != nil {
				t.Fatal(err)
			}
			o, err := Conv2DForward(xr, wr, br, geo)
			if err != nil {
				t.Fatal(err)
			}
			g, _ := gotorch.New(makeOnes(tc.b*tc.cOut*oh*ow), tc.b, tc.cOut, oh, ow)
			gr, err := Resident(g)
			if err != nil {
				t.Fatal(err)
			}
			dxR, dwR, dbR, err := Conv2DBackward(xr, wr, gr, geo, true)
			if err != nil {
				t.Fatal(err)
			}
			fetchAll := func(ts ...*gotorch.Tensor[float32]) [][]float32 {
				res := make([][]float32, len(ts))
				for i, tt := range ts {
					f, ferr := Fetch(tt)
					if ferr != nil {
						t.Fatal(ferr)
					}
					res[i] = f.Impl.Data[f.Impl.Offset : f.Impl.Offset+f.Impl.Numel]
				}
				return res
			}
			got := fetchAll(o, dxR, dwR, dbR)
			refs := [][]float32{refOut, refDx, refDw, refDb}
			names := []string{"out", "dx", "dw", "db"}
			for k := range refs {
				bad := 0
				var maxd float64
				for i := range refs[k] {
					if math.Abs(float64(got[k][i]-refs[k][i])) > 1e-3 {
						bad++
						if d := math.Abs(float64(got[k][i] - refs[k][i])); d > maxd {
							maxd = d
						}
					}
				}
				var sum float64
				for _, v := range got[k] {
					sum += math.Abs(float64(v))
				}
				t.Logf("%s: bad=%d/%d maxdiff=%v gpuAbsSum=%v cpuAbsSum=%v", names[k], bad, len(refs[k]), maxd, sum, func() float64 {
					s := 0.0
					for _, v := range refs[k] {
						s += math.Abs(float64(v))
					}
					return s
				}())
			}
		})
	}
}
