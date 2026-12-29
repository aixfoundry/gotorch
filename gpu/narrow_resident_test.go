package gpu

import (
	"math/rand"
	"testing"

	"github.com/aixfoundry/gotorch"
)

// TestNarrowBackwardResident 驻留链上的 Narrow 反向保持梯度驻留（v10 训练
// 链断点：Narrow 反向宿主 Zeros 使驻留 g 落宿主，下游驻留 BN 反向撞
// x.Data() panic）。对拍宿主路径（fp32 2e-5）。
func TestNarrowBackwardResident(t *testing.T) {
	requireGPU(t)
	rng := rand.New(rand.NewSource(11))
	xs := randnF32(rng, 2*3*4*5)
	run := func(device bool) (dx []float32, gradDev int) {
		xt, err := gotorch.New(append([]float32(nil), xs...), 2, 3, 4, 5)
		if err != nil {
			t.Fatal(err)
		}
		if device {
			if xt, err = Resident(xt); err != nil {
				t.Fatal(err)
			}
		}
		if err := xt.SetRequiresGrad(true); err != nil {
			t.Fatal(err)
		}
		y, err := xt.Narrow(2, 1, 2)
		if err != nil {
			t.Fatal(err)
		}
		seed, err := gotorch.New(oneF32(60), y.Shape()...)
		if err != nil {
			t.Fatal(err)
		}
		if device {
			if seed, err = Resident(seed); err != nil {
				t.Fatal(err)
			}
		}
		if err := y.Backward(seed); err != nil {
			t.Fatal(err)
		}
		if device && xt.Grad() != nil {
			if xt.Grad().Impl.Dev != nil {
				gradDev = 1
			}
		}
		return fetchLocal(t, xt.Grad()), gradDev
	}
	dxG, dev := run(true)
	dxC, _ := run(false)
	if dev != 1 {
		t.Fatalf("resident Narrow backward dropped gradient to host")
	}
	checkSlice(t, "narrow dx", dxG, dxC)
}
