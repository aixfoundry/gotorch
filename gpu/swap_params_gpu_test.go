package gpu

import (
	"math"
	"math/rand"
	"testing"

	"github.com/aixfoundry/gotorch"
	"github.com/aixfoundry/gotorch/nn"
	"github.com/aixfoundry/gotorch/nn/initx"
)

// TestSwapParamsResidentAssembled 装配模型（Conv2d+Linear）驻留推理端到端：
// SwapParamsResident 后驻留输入 Forward 与宿主路径一致（conv GPU 走
// im2col+cuBLAS、CPU 走 axpy 块内核，累加序不同，容差 1e-4 相对）。
// 两轮各自以同 seed 重建模型——SwapParamsResident 会把权重永久换成
// 驻留副本，不能复用同一实例。
func TestSwapParamsResidentAssembled(t *testing.T) {
	requireGPU(t)
	const b, cIn, hw, cOut = 2, 1, 6, 2
	rng := rand.New(rand.NewSource(5))
	xs := randnF32(rng, b*cIn*hw*hw)
	build := func() *nn.Sequential[float32] {
		initx.SetSeed(42)
		conv, err := nn.NewConv2d[float32](cIn, 2, [2]int{3, 3}, [2]int{1, 1}, [2]int{1, 1}, [2]int{1, 1}, true, 1)
		if err != nil {
			t.Fatal(err)
		}
		fc, err := nn.NewLinear[float32](2*hw*hw, cOut, true)
		if err != nil {
			t.Fatal(err)
		}
		fl, err := nn.NewFlatten[float32](1, -1)
		if err != nil {
			t.Fatal(err)
		}
		model, err := nn.NewSequential(conv, fl, fc)
		if err != nil {
			t.Fatal(err)
		}
		return model
	}
	run := func(device bool) []float32 {
		model := build()
		xt, err := gotorch.New(append([]float32(nil), xs...), b, cIn, hw, hw)
		if err != nil {
			t.Fatal(err)
		}
		if device {
			if err := SwapParamsResident(&model.Module); err != nil {
				t.Fatal(err)
			}
			if xt, err = Resident(xt); err != nil {
				t.Fatal(err)
			}
		}
		out, err := model.Forward(xt)
		if err != nil {
			t.Fatal(err)
		}
		if device {
			f, err := Fetch(out)
			if err != nil {
				t.Fatal(err)
			}
			return f.Impl.Data
		}
		return out.Data()
	}
	gd := run(true)
	cd := run(false)
	for i := range gd {
		d := gd[i] - cd[i]
		if d < 0 {
			d = -d
		}
		lim := 1e-4 * math.Max(1, math.Abs(float64(cd[i])))
		if float64(d) > lim {
			t.Fatalf("out[%d]: gpu %v vs cpu %v", i, gd[i], cd[i])
		}
	}
}
