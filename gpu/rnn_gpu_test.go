package gpu

import (
	"fmt"
	"math"
	"math/rand"
	"testing"

	"github.com/aixfoundry/gotorch"
	"github.com/aixfoundry/gotorch/nn"
	"github.com/aixfoundry/gotorch/nn/initx"
)

// TestRNNGPUVsCPU RNN 端到端驻留对拍：序列循环由 narrow/MM/Add/tanh
// （或 relu）+ Cat 组合，全部经已接线的 GPU 算子自动分发。
// 覆盖 tanh/relu × 无 h0（内部零值）/给 h0；反向对比 x 梯度。
func TestRNNGPUVsCPU(t *testing.T) {
	requireGPU(t)
	rng := rand.New(rand.NewSource(71))
	B, S, E, H := 2, 4, 6, 4
	xs := randnF32(rng, B*S*E)
	h0s := randnF32(rng, B*H)

	cases := []struct {
		name  string
		nl    string
		useH0 bool
	}{
		{"tanh-noh0", "tanh", false},
		{"relu-h0", "relu", true},
	}

	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			run := func(device bool) (out, gx []float32) {
				gotorch.ManualSeed(1)
				initx.SetSeed(1)
				rnn, err := nn.NewRNN[float32](E, H, 1, tc.nl, true, true, 0, false, 0)
				if err != nil {
					t.Fatal(err)
				}
				x, _ := gotorch.New(xs, B, S, E)
				var h0 *gotorch.Tensor[float32]
				if tc.useH0 {
					h0, _ = gotorch.New(h0s, 1, B, H)
				}
				if device {
					if err := ToDevice(&rnn.Module); err != nil {
						t.Fatal(err)
					}
					xr, err := Resident(x)
					if err != nil {
						t.Fatal(err)
					}
					x = xr
					if h0 != nil {
						hr, err := Resident(h0)
						if err != nil {
							t.Fatal(err)
						}
						h0 = hr
					}
				}
				if err := x.SetRequiresGrad(true); err != nil {
					t.Fatal(err)
				}
				o, _, err := rnn.Forward(x, h0)
				if err != nil {
					t.Fatal(err)
				}
				seedData := make([]float32, B*S*H)
				for i := range seedData {
					seedData[i] = 1
				}
				seed, _ := gotorch.New(seedData, B, S, H)
				if err := o.Backward(seed); err != nil {
					t.Fatal(err)
				}
				g := x.Grad()
				if g == nil {
					t.Fatal("x grad is nil")
				}
				oc := o.Contiguous()
				gc := g.Contiguous()
				if device {
					of, ferr := Fetch(oc)
					if ferr != nil {
						t.Fatal(ferr)
					}
					gf, ferr := Fetch(gc)
					if ferr != nil {
						t.Fatal(ferr)
					}
					out = of.Impl.Data[of.Impl.Offset : of.Impl.Offset+of.Impl.Numel]
					gx = gf.Impl.Data[gf.Impl.Offset : gf.Impl.Offset+gf.Impl.Numel]
					return out, gx
				}
				out = oc.Impl.Data[oc.Impl.Offset : oc.Impl.Offset+oc.Impl.Numel]
				gx = gc.Impl.Data[gc.Impl.Offset : gc.Impl.Offset+gc.Impl.Numel]
				fmt.Println("CPU-RNN8", out[:8])
				return out, gx
			}
			co, cg := run(false)
			gof, gg := run(true)
			for i := range co {
				if math.Abs(float64(co[i]-gof[i])) > 1e-3 {
					t.Fatalf("out[%d]: gpu %v vs cpu %v", i, gof[i], co[i])
				}
			}
			for i := range cg {
				if math.Abs(float64(cg[i]-gg[i])) > 1e-3 {
					t.Fatalf("gx[%d]: gpu %v vs cpu %v", i, gg[i], cg[i])
				}
			}
		})
	}
}
