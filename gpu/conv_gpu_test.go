package gpu

import (
	"math"
	"math/rand"
	"testing"

	"github.com/aixfoundry/gotorch"
	"github.com/aixfoundry/gotorch/nn"
	"github.com/aixfoundry/gotorch/nn/initx"
)

// TestConv2DGPUVsCPU GPU conv（im2col→GEMM→bias）vs CPU nn.Conv2d：
// 同权重同输入前向逐元素对拍，反向 dW/dx/db 对拍。
// 覆盖 pad/stride/1×1 组合（NCHW f32、groups=1、dilation=1）。
func TestConv2DGPUVsCPU(t *testing.T) {
	requireGPU(t)
	for _, tc := range []struct {
		name                         string
		b, cIn, h, w                 int
		cOut, kh, kw, sH, sW, pH, pW int
		dh, dw                       int
		groups                       int
	}{
		{"basic", 2, 3, 6, 6, 4, 3, 3, 1, 1, 0, 0, 1, 1, 1},
		{"pad1", 2, 2, 5, 5, 3, 3, 3, 1, 1, 1, 1, 1, 1, 1},
		{"stride2", 2, 3, 7, 7, 4, 3, 3, 2, 2, 1, 1, 1, 1, 1},
		{"pointwise", 2, 3, 5, 5, 4, 1, 1, 1, 1, 0, 0, 1, 1, 1},
		{"grouped", 2, 4, 6, 6, 6, 3, 3, 1, 1, 1, 1, 1, 1, 2},
	} {
		t.Run(tc.name, func(t *testing.T) {
			rng := rand.New(rand.NewSource(13))
			xs := randnF32(rng, tc.b*tc.cIn*tc.h*tc.w)
			ws := randnF32(rng, tc.cOut*tc.cIn*tc.kh*tc.kw)
			bs := randnF32(rng, tc.cOut)
			k := [2]int{tc.kh, tc.kw}
			s := [2]int{tc.sH, tc.sW}
			p := [2]int{tc.pH, tc.pW}
			d := [2]int{tc.dh, tc.dw}

			build := func(device bool) (*nn.Sequential[float32], *nn.Conv2d[float32]) {
				gotorch.ManualSeed(1)
				initx.SetSeed(1)
				l, err := nn.NewConv2d[float32](tc.cIn, tc.cOut, k, s, p, d, true, tc.groups)
				if err != nil {
					t.Fatal(err)
				}
				copy(l.Weight().Impl.Data, ws)
				copy(l.Bias().Impl.Data, bs)
				model, err := nn.NewSequential(l)
				if err != nil {
					t.Fatal(err)
				}
				if device {
					if err := ToDevice(&model.Module); err != nil {
						t.Fatal(err)
					}
				}
				return model, l
			}
			run := func(device bool) (out, dw, dx, db []float32) {
				model, l := build(device)
				xt, err := gotorch.New(xs, tc.b, tc.cIn, tc.h, tc.w)
				if err != nil {
					t.Fatal(err)
				}
				if device {
					// 驻留叶子输入（真实 CNN 训练形态：数据驻留不建图，
					// 参数建图；dx 经驻留叶子梯度取回）
					xt, err = Resident(xt)
					if err != nil {
						t.Fatal(err)
					}
				}
				if err := xt.SetRequiresGrad(true); err != nil {
					t.Fatal(err)
				}
				outT, err := model.Forward(xt)
				if err != nil {
					t.Fatal(err)
				}
				seed, err := gotorch.New(oneF32(outT.Impl.Numel), outT.Shape()...)
				if err != nil {
					t.Fatal(err)
				}
				if device {
					seed, err = Resident(seed)
					if err != nil {
						t.Fatal(err)
					}
				}
				if err := outT.Backward(seed); err != nil {
					t.Fatal(err)
				}
				out = fetchLocal(t, outT)
				dw = fetchLocal(t, l.Weight().Grad())
				db = fetchLocal(t, l.Bias().Grad())
				dx = fetchLocal(t, xt.Grad())
				return
			}
			gOut, gDW, gDX, gDB := run(true)
			cOut2, cDW, cDX, cDB := run(false)
			checkSlice(t, "out", gOut, cOut2)
			checkSlice(t, "dW", gDW, cDW)
			checkSlice(t, "dx", gDX, cDX)
			checkSlice(t, "db", gDB, cDB)
		})
	}
}

func oneF32(n int) []float32 {
	v := make([]float32, n)
	for i := range v {
		v[i] = 1
	}
	return v
}

func checkSlice(t *testing.T, what string, g, c []float32) {
	t.Helper()
	if len(g) != len(c) {
		t.Fatalf("%s: len %d vs %d", what, len(g), len(c))
	}
	for i := range g {
		d := math.Abs(float64(g[i] - c[i]))
		if d > 1e-4*math.Max(math.Abs(float64(c[i])), 1) && d > 1e-5 {
			t.Fatalf("%s[%d]: gpu %v vs cpu %v", what, i, g[i], c[i])
		}
	}
}
