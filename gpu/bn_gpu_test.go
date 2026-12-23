package gpu

import (
	"math/rand"
	"testing"

	"github.com/aixfoundry/gotorch"
	"github.com/aixfoundry/gotorch/nn"
	"github.com/aixfoundry/gotorch/nn/initx"
)

// TestBatchNormGPUVsCPU BN GPU（4 内核组合）vs CPU：train 前向/eval 前向/
// 反向 dX/dγ/dβ 对拍；running stats 更新语义一致。
func TestBatchNormGPUVsCPU(t *testing.T) {
	requireGPU(t)
	const b, c, h, w = 8, 4, 3, 3
	rng := rand.New(rand.NewSource(23))
	xs := randnF32(rng, b*c*h*w)
	xs[0] = 10 // 打破对称

	build := func(device bool) *nn.BatchNorm2d[float32] {
		gotorch.ManualSeed(1)
		initx.SetSeed(1)
		bn, err := nn.NewBatchNorm2d[float32](c, 0, 0)
		if err != nil {
			t.Fatal(err)
		}
		model, err := nn.NewSequential(bn)
		if err != nil {
			t.Fatal(err)
		}
		if device {
			// ToDevice 只驻留 Parameters（affine）；running buffers 留宿主
			if err := ToDevice(&model.Module); err != nil {
				t.Fatal(err)
			}
		}
		return bn
	}
	run := func(device bool) (outTrain, outEval, dx, dg, db []float32, rmAfter, rvAfter []float32) {
		bn := build(device)
		xt, err := gotorch.New(xs, b, c, h, w)
		if err != nil {
			t.Fatal(err)
		}
		if device {
			xt, err = Resident(xt)
			if err != nil {
				t.Fatal(err)
			}
		}
		if err := xt.SetRequiresGrad(true); err != nil {
			t.Fatal(err)
		}
		bn.Training = true // 显式训练模式（Module 默认 eval）
		// train 前向
		outT, err := bn.Forward(xt)
		if err != nil {
			t.Fatal(err)
		}
		outTrain = fetchLocal(t, outT)
		rmAfter = bn.RunningMean().Data()
		rvAfter = bn.RunningVar().Data()
		// 反向（seed ones）
		seed, _ := gotorch.New(oneF32(outT.Impl.Numel), outT.Shape()...)
		if device {
			seed, err = Resident(seed)
			if err != nil {
				t.Fatal(err)
			}
		}
		if err := outT.Backward(seed); err != nil {
			t.Fatal(err)
		}
		dx = fetchLocal(t, xt.Grad())
		dg = fetchLocal(t, bn.Weight().Grad())
		db = fetchLocal(t, bn.Bias().Grad())
		// eval 前向 + eval 反向（running 视为常量，dx=γ·invstd·g）。
		// 多次 backward 的驻留梯度累加走 CPU Add 不支持——先清 leaf Grad
		// 使 eval 梯度独立落地。
		xt.Impl.Grad = nil
		bn.Weight().Impl.Grad = nil
		bn.Bias().Impl.Grad = nil
		bn.Training = false
		outE, err := bn.Forward(xt)
		if err != nil {
			t.Fatal(err)
		}
		outEval = fetchLocal(t, outE)
		if err := outE.Backward(seed); err != nil {
			t.Fatal(err)
		}
		dx = fetchLocal(t, xt.Grad())
		return
	}
	gT, gE, gdx, gdg, gdb, grm, grv := run(true)
	cT, cE, cdx, cdg, cdb, crm, crv := run(false)
	checkSlice(t, "running_mean", grm, crm)
	checkSlice(t, "running_var", grv, crv)
	println("RUNMINGPU", grm[0], grv[0])
	println("RUNMICPU", crm[0], crv[0])
	checkSlice(t, "train out", gT, cT)
	checkSlice(t, "eval out", gE, cE)
	checkSlice(t, "dx", gdx, cdx)
	checkSlice(t, "dγ", gdg, cdg)
	checkSlice(t, "dβ", gdb, cdb)
}
