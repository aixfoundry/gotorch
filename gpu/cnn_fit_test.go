package gpu

import (
	"math"
	"math/rand"
	"testing"

	"github.com/aixfoundry/gotorch"
	"github.com/aixfoundry/gotorch/data"
	"github.com/aixfoundry/gotorch/nn"
	"github.com/aixfoundry/gotorch/nn/initx"
	"github.com/aixfoundry/gotorch/optim"
	"github.com/aixfoundry/gotorch/train"
)

// TestFitGPUCNN 端到端验收：train.Fit + Sequential(Conv2d→ReLU→Flatten→
// Linear) + MseLoss + SGD，全循环（conv im2col/GEMM/scatter 反向、
// 逐元素、GEMM、优化器）GPU 执行。判据：同种子 gpu/cpu 最终 loss 一致
// （凸性不保证，长链浮点差会放大——用 5% 相对容差 + 双侧收敛阈值）。
func TestFitGPUCNN(t *testing.T) {
	requireGPU(t)
	const b, cIn, h, w, cOut = 16, 1, 6, 6, 4
	rng := rand.New(rand.NewSource(21))
	// 目标：空间均值特征（conv 可达的线性函数）
	xs := randnF32(rng, b*cIn*h*w)
	ys := make([]float32, b)
	for i := range b {
		var s float32
		for j := range h * w {
			s += xs[i*h*w+j]
		}
		ys[i] = s / float32(h*w)
	}
	run := func(device bool) float64 {
		gotorch.ManualSeed(42)
		initx.SetSeed(42)
		conv, err := nn.NewConv2d[float32](cIn, cOut, [2]int{3, 3}, [2]int{1, 1}, [2]int{1, 1}, [2]int{1, 1}, true, 1)
		if err != nil {
			t.Fatal(err)
		}
		lc, err := nn.NewLinear[float32](cOut*h*w, 1, true)
		if err != nil {
			t.Fatal(err)
		}
		flat, err := nn.NewFlatten[float32](1, -1)
		if err != nil {
			t.Fatal(err)
		}
		model, err := nn.NewSequential(conv, nn.NewReLU[float32](), flat, lc)
		if err != nil {
			t.Fatal(err)
		}
		if device {
			if err := ToDevice(&model.Module); err != nil {
				t.Fatal(err)
			}
		}
		opt := optim.NewSGD(nn.Parameters[float32](&model.Module), optim.WithLR(0.05))
		var feats, targs []*gotorch.Tensor[float32]
		for i := range b {
			ft, err := gotorch.New(xs[i*cIn*h*w:(i+1)*cIn*h*w], cIn, h, w)
			if err != nil {
				t.Fatal(err)
			}
			tt, err := gotorch.New(ys[i:i+1], 1)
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
		loader := data.NewDataLoader(ds, b, false, false)
		res, err := train.Fit(model, opt, loader,
			train.WithLoss[float32](func(o, tg *gotorch.Tensor[float32]) (*gotorch.Tensor[float32], error) {
				return nn.MSELoss[float32](o, tg, nn.ReduceMean)
			}),
			train.WithEpochs[float32](60),
		)
		if err != nil {
			t.Fatal(err)
		}
		return res.TrainLoss[len(res.TrainLoss)-1]
	}
	gl := run(true)
	cl := run(false)
	t.Logf("cnn fit final loss: gpu=%v cpu=%v", gl, cl)
	if math.IsNaN(gl) || gl > 1e-3 {
		t.Fatalf("gpu cnn fit did not converge: %v", gl)
	}
	if math.Abs(gl-cl) > 0.05*math.Max(gl, cl) {
		t.Fatalf("gpu loss %v diverges from cpu %v", gl, cl)
	}
}
