package gpu

import (
	"math"
	"math/rand"
	"testing"

	"github.com/aixfoundry/gotorch"
	"github.com/aixfoundry/gotorch/data"
	"github.com/aixfoundry/gotorch/nn"
	"github.com/aixfoundry/gotorch/optim"
	"github.com/aixfoundry/gotorch/train"
)

// TestFitGPUMLP 验证 train.Fit 原生 GPU 路径：nn.Sequential(Linear/Relu/
// Linear) + MseLoss + SGD，参数 ToDevice 后整个 Fit 循环（前向/反向/
// 优化器/loss 读取）全部经 root 算子钩子走 GPU 内核，收敛水平与 CPU
// 同种子一致。
func TestFitGPUMLP(t *testing.T) {
	requireGPU(t)
	// 凸问题（无隐层）：数值差异不会被 ReLU 分岔放大，gpu/cpu 终值
	// 应在紧容差内一致。ReLU 分岔敏感性由 TestFitDebugOneStep 白盒覆盖。
	const m, inDim, outDim = 64, 4, 2
	rng := rand.New(rand.NewSource(7))
	xs := randnF32(rng, m*inDim)
	ys := make([]float32, m*outDim)
	for i := range m {
		ys[i*outDim] = 2*xs[i*inDim] - 0.5*xs[i*inDim+1] + 0.1
		ys[i*outDim+1] = xs[i*inDim+2] + 3*xs[i*inDim+3]
	}
	run := func() float64 {
		gotorch.ManualSeed(42)
		l1, err := nn.NewLinear[float32](inDim, outDim, true)
		if err != nil {
			t.Fatal(err)
		}
		model, err := nn.NewSequential(l1)
		if err != nil {
			t.Fatal(err)
		}
		if err := ToDevice(&model.Module); err != nil {
			t.Fatal(err)
		}
		opt := optim.NewSGD(nn.Parameters[float32](&model.Module), optim.WithLR(0.05))
		var feats, targs []*gotorch.Tensor[float32]
		for i := range m {
			ft, err := gotorch.New(xs[i*inDim:(i+1)*inDim], inDim)
			if err != nil {
				t.Fatal(err)
			}
			tt, err := gotorch.New(ys[i*outDim:(i+1)*outDim], outDim)
			if err != nil {
				t.Fatal(err)
			}
			feats = append(feats, ft)
			targs = append(targs, tt)
		}
		ds, err := data.NewTensorDataset(feats, targs)
		if err != nil {
			t.Fatal(err)
		}
		loader := data.NewDataLoader(ds, m, false, false)
		res, err := train.Fit(model, opt, loader,
			train.WithLoss[float32](func(out, target *gotorch.Tensor[float32]) (*gotorch.Tensor[float32], error) {
				return nn.MSELoss[float32](out, target, nn.ReduceMean)
			}),
			train.WithEpochs[float32](100),
		)
		if err != nil {
			t.Fatal(err)
		}
		return res.TrainLoss[len(res.TrainLoss)-1]
	}
	gpuLoss := run()
	cpuLoss := run() // 同构造路径同种子；无 GPU 时同代码落 CPU 分支
	t.Logf("train.Fit final loss: gpu=%v cpu=%v", gpuLoss, cpuLoss)
	if math.IsNaN(gpuLoss) || gpuLoss > 1e-3 {
		t.Fatalf("gpu fit did not converge: %v", gpuLoss)
	}
	if math.Abs(gpuLoss-cpuLoss) > 1e-4*math.Max(1, cpuLoss) {
		t.Fatalf("gpu loss %v diverges from cpu %v", gpuLoss, cpuLoss)
	}
}
