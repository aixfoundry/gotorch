package gpu

import (
	"math"
	"math/rand"
	"testing"

	"github.com/aixfoundry/gotorch"
	"github.com/aixfoundry/gotorch/nn"
)

// TestDWConvFwdBwdGPUVsCPU depthwise 专用内核链路对拍（fwd 融合内核
// scale=1/shift=bias、bwd dx/dW 直连内核）：k3/k5/k7 × stride1/2 ×
// {带,无} bias × {infer, train}。v10n RepVGGDW 7×7 实靶覆盖。
func TestDWConvFwdBwdGPUVsCPU(t *testing.T) {
	requireGPU(t)
	rng := rand.New(rand.NewSource(151))
	cases := []struct {
		name       string
		n, c, h, w int
		k, s, p    int
		bias       bool
		train      bool
	}{
		{"k3s1_b", 2, 8, 9, 9, 3, 1, 1, true, false},
		{"k3s2_b", 2, 8, 10, 10, 3, 2, 1, true, false},
		{"k5s1_nob", 1, 6, 8, 8, 5, 1, 2, false, false},
		{"k7s1_b", 2, 16, 7, 7, 7, 1, 3, true, false},
		{"k7s2_nob", 1, 512, 6, 6, 7, 2, 3, false, false}, // v10n RepVGGDW 形状
		{"k3s1_train", 2, 8, 9, 9, 3, 1, 1, true, true},
		{"k7s1_train", 1, 12, 7, 7, 7, 1, 3, true, true},
		{"k3s2_train", 2, 8, 10, 10, 3, 2, 1, false, true},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			xh := randnF32(rng, tc.n*tc.c*tc.h*tc.w)
			wh := randnF32(rng, tc.c*tc.k*tc.k)
			var bh []float32
			if tc.bias {
				bh = randnF32(rng, tc.c)
			}
			build := func() *nn.Conv2d[float32] {
				conv, err := nn.NewConv2d[float32](tc.c, tc.c, [2]int{tc.k, tc.k},
					[2]int{tc.s, tc.s}, [2]int{tc.p, tc.p}, [2]int{1, 1}, tc.bias, tc.c)
				if err != nil {
					t.Fatal(err)
				}
				if err := setParam(conv.Weight(), wh); err != nil {
					t.Fatal(err)
				}
				if conv.Bias() != nil && bh != nil {
					if err := setParam(conv.Bias(), bh); err != nil {
						t.Fatal(err)
					}
				}
				conv.Train(tc.train)
				return conv
			}
			run := func(device bool) ([]float32, []float32, []float32) {
				conv := build()
				x, err := gotorch.New(append([]float32(nil), xh...), tc.n, tc.c, tc.h, tc.w)
				if err != nil {
					t.Fatal(err)
				}
				if device {
					if err := ToDevice(&conv.Module); err != nil {
						t.Fatal(err)
					}
					if x, err = Resident(x); err != nil {
						t.Fatal(err)
					}
					if tc.train {
						// 训练链：叶子须保 requires_grad（ToDevice 保留；
						// SwapParamsResident 会剥离）。
						if err := conv.Weight().SetRequiresGrad(true); err != nil {
							t.Fatal(err)
						}
						if conv.Bias() != nil {
							if err := conv.Bias().SetRequiresGrad(true); err != nil {
								t.Fatal(err)
							}
						}
					}
				}
				var out []float32
				if !tc.train {
					o, err := conv.Forward(x)
					if err != nil {
						t.Fatal(err)
					}
					out = fetchLocal(t, o)
					return out, nil, nil
				}
				if err := x.SetRequiresGrad(true); err != nil {
					t.Fatal(err)
				}
				o, err := conv.Forward(x)
				if err != nil {
					t.Fatal(err)
				}
				var seed *gotorch.Tensor[float32]
				seed, _ = gotorch.Ones[float32](o.Shape()...)
				if device {
					if seed, err = Resident(seed); err != nil {
						t.Fatal(err)
					}
				}
				if err := o.Backward(seed); err != nil {
					t.Fatal(err)
				}
				out = fetchLocal(t, o)
				gx := fetchLocal(t, x.Grad())
				gw := fetchLocal(t, conv.Weight().Grad())
				return out, gx, gw
			}
			want, wgx, wgw := run(false)
			got, ggx, ggw := run(true)
			for i := range want {
				if math.Abs(float64(want[i]-got[i])) > 2e-4*math.Max(1, math.Abs(float64(want[i]))) {
					t.Fatalf("out[%d]: gpu %v vs cpu %v", i, got[i], want[i])
				}
			}
			if tc.train {
				for i := range wgx {
					if math.Abs(float64(wgx[i]-ggx[i])) > 2e-4*math.Max(1, math.Abs(float64(wgx[i]))) {
						t.Fatalf("gx[%d]: gpu %v vs cpu %v", i, ggx[i], wgx[i])
					}
				}
				for i := range wgw {
					if math.Abs(float64(wgw[i]-ggw[i])) > 2e-4*math.Max(1, math.Abs(float64(wgw[i]))) {
						t.Fatalf("gw[%d]: gpu %v vs cpu %v", i, ggw[i], wgw[i])
					}
				}
			}
		})
	}
}
