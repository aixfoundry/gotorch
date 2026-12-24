package gpu

import (
	"math"
	"math/rand"
	"testing"

	"github.com/aixfoundry/gotorch"
	"github.com/aixfoundry/gotorch/nn"
	"github.com/aixfoundry/gotorch/nn/initx"
)

// TestConvTranspose2DGPUVsCPU ConvTranspose2d GPU vs CPU 全链对拍：
// 同权重同输入下前向 + 驻留梯度反向（out/dx/dw/db 逐元素）。
// 形状族覆盖 v6 实际 neck 形状（256→128 k2 s2 13→26）、k 2/3/4、
// stride 1/2、pad 0/1、batch 1/2、带/不带 bias、output_padding。
// fp32 容差 2e-5（前向 gather 与 CPU GEMM 求和序不同，cuBLAS 累加序
// 不同——对拍按相对容差）。
func TestConvTranspose2DGPUVsCPU(t *testing.T) {
	requireGPU(t)
	for _, tc := range []struct {
		name                         string
		b, cIn, h, w                 int
		cOut, kh, kw, sH, sW, pH, pW int
		opH, opW                     int
		bias                         bool
	}{
		{"v6-neck", 1, 256, 13, 13, 128, 2, 2, 2, 2, 0, 0, 0, 0, true},
		{"v6-neck-b2", 2, 64, 8, 11, 32, 2, 2, 2, 2, 0, 0, 0, 0, true},
		{"k3s2p1", 1, 16, 7, 9, 12, 3, 3, 2, 2, 1, 1, 0, 0, true},
		{"k4s2", 2, 8, 6, 6, 8, 4, 4, 2, 2, 0, 0, 0, 0, false},
		{"k3s1p1", 2, 4, 5, 7, 6, 3, 3, 1, 1, 1, 1, 0, 0, true},
		{"k2s2-op1", 1, 8, 5, 5, 4, 2, 2, 2, 2, 0, 0, 1, 0, true},
		{"k3s1p0-b2", 2, 3, 6, 5, 5, 3, 3, 1, 1, 0, 0, 0, 0, false},
	} {
		t.Run(tc.name, func(t *testing.T) {
			rng := rand.New(rand.NewSource(21))
			xs := randnF32(rng, tc.b*tc.cIn*tc.h*tc.w)
			ws := randnF32(rng, tc.cIn*tc.cOut*tc.kh*tc.kw)
			var bs []float32
			if tc.bias {
				bs = randnF32(rng, tc.cOut)
			}
			build := func(device bool) (*nn.Sequential[float32], *nn.ConvTranspose2d[float32]) {
				gotorch.ManualSeed(1)
				initx.SetSeed(1)
				l, err := nn.NewConvTranspose2d[float32](tc.cIn, tc.cOut,
					[2]int{tc.kh, tc.kw}, [2]int{tc.sH, tc.sW}, [2]int{tc.pH, tc.pW},
					[2]int{1, 1}, [2]int{tc.opH, tc.opW}, tc.bias)
				if err != nil {
					t.Fatal(err)
				}
				copy(l.Weight().Impl.Data, ws)
				if tc.bias {
					copy(l.Bias().Impl.Data, bs)
				}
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
					// 驻留叶子输入（真实训练形态：数据驻留不建图）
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
				if l.Bias() != nil {
					db = fetchLocal(t, l.Bias().Grad())
				}
				if xt.Grad() == nil {
					// 驻留叶子输入的 dx 梯度：叶子不接受梯度（数据侧
					// 不建图）——与 Conv2d 对拍不同，这里取 Custom 节点
					// 入口的驻留 dx 不可达；叶子 grad 缺失即 GPU 反向
					// 已把 dx 记到图上但叶子非 requiresGrad 场景。跳过。
					t.Log("no input grad (resident leaf)")
				} else {
					dx = fetchLocal(t, xt.Grad())
				}
				return
			}
			gOut, gDW, gDX, gDB := run(true)
			cOut2, cDW, cDX, cDB := run(false)
			checkSliceTol(t, "out", gOut, cOut2, 2e-5)
			checkSliceTol(t, "dW", gDW, cDW, 2e-5)
			checkSliceTol(t, "dx", gDX, cDX, 2e-5)
			if tc.bias {
				checkSliceTol(t, "db", gDB, cDB, 2e-5)
			}
		})
	}
}

// checkSliceTol 相对容差对拍（fp32 求和序差异；CPU 侧为准）。
func checkSliceTol(t *testing.T, what string, g, c []float32, tol float64) {
	t.Helper()
	if len(g) != len(c) {
		t.Fatalf("%s: len %d vs %d", what, len(g), len(c))
	}
	var maxd float64
	for i := range g {
		d := math.Abs(float64(g[i] - c[i]))
		if d > tol*math.Max(math.Abs(float64(c[i])), 1) {
			t.Fatalf("%s[%d]: gpu %v vs cpu %v (d=%v)", what, i, g[i], c[i], d)
		}
		if d > maxd {
			maxd = d
		}
	}
	t.Logf("%s: %d elems ok (maxdiff %g)", what, len(g), maxd)
}
