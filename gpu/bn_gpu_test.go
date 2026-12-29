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

// TestBatchNormBackwardMixedResidency 混合驻留 BN 反向：x/g 任一驻留即走
// GPU 分发、宿主侧自动 stage（gpu 二元算子 stage(g) 同约定）。双向
// （驻留 x + 宿主 g；宿主 x + 驻留 g）× train/eval 四象限，对拍纯 CPU
// 路径（fp32 2e-5）。v10 训练链断点：驻留 x + 宿主 g 旧版落宿主路径
// x.Data() panic。
func TestBatchNormBackwardMixedResidency(t *testing.T) {
	requireGPU(t)
	const b, c, h, w = 2, 3, 2, 2
	rng := rand.New(rand.NewSource(7))
	xs := randnF32(rng, b*c*h*w)
	gs := randnF32(rng, b*c*h*w)

	// xhost-gres：宿主 x 不可带 grad 轨（驻留参数前向按设计拒绝
	// grad-tracked 宿主输入）——真实可达形态是无轨宿主输入（驻留模型
	// 推理段），dx 无处落地，对拍 dγ/dβ。
	run := func(device, resX, resG, training bool) (dx, dg, db []float32) {
		gotorch.ManualSeed(1)
		initx.SetSeed(1)
		bn, err := nn.NewBatchNorm2d[float32](c, 0, 0)
		if err != nil {
			t.Fatal(err)
		}
		if device {
			// 参数驻留先行（SwapParamsResident 同规；running 留宿主）
			seq, err := nn.NewSequential(bn)
			if err != nil {
				t.Fatal(err)
			}
			if err := ToDevice(&seq.Module); err != nil {
				t.Fatal(err)
			}
		}
		xt, err := gotorch.New(xs, b, c, h, w)
		if err != nil {
			t.Fatal(err)
		}
		if resX {
			if xt, err = Resident(xt); err != nil {
				t.Fatal(err)
			}
		}
		if !resG || resX {
			if err := xt.SetRequiresGrad(true); err != nil {
				t.Fatal(err)
			}
		}
		bn.Training = training
		out, err := bn.Forward(xt)
		if err != nil {
			t.Fatal(err)
		}
		seed, err := gotorch.New(gs, out.Shape()...)
		if err != nil {
			t.Fatal(err)
		}
		if resG {
			if seed, err = Resident(seed); err != nil {
				t.Fatal(err)
			}
		}
		if err := out.Backward(seed); err != nil {
			t.Fatal(err)
		}
		if xt.Grad() != nil {
			dx = fetchLocal(t, xt.Grad())
		}
		// eval GPU 反向 dγ/dβ 为 nil（affine 常量语义）
		if bn.Weight().Grad() != nil {
			dg = fetchLocal(t, bn.Weight().Grad())
		}
		if bn.Bias().Grad() != nil {
			db = fetchLocal(t, bn.Bias().Grad())
		}
		return
	}
	for _, training := range []bool{true, false} {
		mode := "train"
		if !training {
			mode = "eval"
		}
		cdx, cdg, cdb := run(false, false, false, training)
		gdx, gdg, gdb := run(true, true, false, training) // 驻留 x + 宿主 g
		checkSliceTol(t, "dx "+mode+" xres-ghost", gdx, cdx, 2e-5)
		// eval GPU 反向按内核语义不产 dγ/dβ（affine 视为常量）——仅 train 对拍
		if training {
			checkSliceTol(t, "dγ "+mode+" xres-ghost", gdg, cdg, 2e-5)
			checkSliceTol(t, "dβ "+mode+" xres-ghost", gdb, cdb, 2e-5)
		}
		_, gdg, gdb = run(true, false, true, training) // 宿主 x + 驻留 g
		if training {
			checkSliceTol(t, "dγ "+mode+" xhost-gres", gdg, cdg, 2e-5)
			checkSliceTol(t, "dβ "+mode+" xhost-gres", gdb, cdb, 2e-5)
		}
	}
}

// TestBNRunningStatsRegistry 驻留训练链回归：BN running 统计必须落到模块
// 注册表（checkpoint/save 路径读取的就是它）。回归背景：perChannelStats
// .forward 曾用值接收者——闭包对 running 的更新写进副本，Forward 的字段/
// 注册表同步永不触发，长训练链 checkpoint 携带冻结的初始统计（推理输出
// 全废）。CPU 路径同函数断言不回归。
func TestBNRunningStatsRegistry(t *testing.T) {
	bn, err := nn.NewBatchNorm2d[float32](4, 0.1, 1e-5)
	if err != nil {
		t.Fatal(err)
	}
	model, err := nn.NewSequential(bn)
	if err != nil {
		t.Fatal(err)
	}
	before := append([]float32(nil), bn.RunningMean().Data()...)
	if err := ToDevice(&model.Module); err != nil {
		t.Skipf("no GPU: %v", err)
	}
	model.Train(true)
	for i := 0; i < 2; i++ {
		x, _ := gotorch.New([]float32{
			1, 2, 3, 4,
			-1, 5, -3, 2,
		}, 2, 4, 1, 1)
		xr, err := Resident(x)
		if err != nil {
			t.Skipf("no GPU: %v", err)
		}
		if _, err = bn.Forward(xr); err != nil {
			t.Fatal(err)
		}
	}
	hm, err := Fetch(bn.RunningMean())
	if err != nil {
		t.Fatal(err)
	}
	got := hm.Data()
	same := true
	for i := range before {
		if got[i] != before[i] {
			same = false
			break
		}
	}
	if same {
		t.Fatalf("registry running_mean unchanged after training forwards: %v", got)
	}
}
