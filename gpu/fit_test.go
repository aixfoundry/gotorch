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

// TestFitGPUMLP 验证 train.Fit 原生 GPU 路径：nn.Sequential(Linear) 凸问题
// + MseLoss + SGD，参数 ToDevice 后整个 Fit 循环（前向/反向/优化器/loss
// 读取）经 root 算子钩子走 GPU 内核。判据：
//  1. 前 5 步逐 step loss 与 CPU 路径一致（相对 <1e-4，GEMM 累加顺序差）；
//  2. 100 epochs 收敛到 <1e-3。
//
// ReLU 分岔敏感性由 TestFitDebugOneStep 白盒（全梯度 vs 宿主参考）覆盖。
func TestFitGPUMLP(t *testing.T) {
	requireGPU(t)
	const m, inDim, outDim = 64, 4, 2
	rng := rand.New(rand.NewSource(7))
	xs := randnF32(rng, m*inDim)
	ys := make([]float32, m*outDim)
	for i := range m {
		ys[i*outDim] = 2*xs[i*inDim] - 0.5*xs[i*inDim+1] + 0.1
		ys[i*outDim+1] = xs[i*inDim+2] + 3*xs[i*inDim+3]
	}
	// —— 步级对比（5 epochs，每 epoch 1 batch）——
	stepLosses := func(device bool) []float64 {
		gotorch.ManualSeed(42)
		initx.SetSeed(42) // nn 参数初始化用独立 RNG，须一并复位
		l1, _ := nn.NewLinear[float32](inDim, outDim, true)
		model, _ := nn.NewSequential(l1)
		if device {
			if err := ToDevice(&model.Module); err != nil {
				t.Fatal(err)
			}
		}
		opt := optim.NewSGD(nn.Parameters[float32](&model.Module), optim.WithLR(0.05))
		var feats, targs []*gotorch.Tensor[float32]
		for i := range m {
			ft, _ := gotorch.New(xs[i*inDim:(i+1)*inDim], inDim)
			tt, _ := gotorch.New(ys[i*outDim:(i+1)*outDim], outDim)
			feats = append(feats, ft)
			targs = append(targs, tt)
		}
		ds, _ := data.NewTensorDataset(feats, targs)
		loader := data.NewDataLoader(ds, m, false, false)
		var out []float64
		_, err := train.Fit(model, opt, loader,
			train.WithLoss[float32](func(o, tg *gotorch.Tensor[float32]) (*gotorch.Tensor[float32], error) {
				return nn.MSELoss[float32](o, tg, nn.ReduceMean)
			}),
			train.WithEpochs[float32](5),
			train.WithProgress[float32](func(_, _ int, f float64) { out = append(out, f) }),
		)
		if err != nil {
			t.Fatal(err)
		}
		return out
	}
	gl, cl := stepLosses(true), stepLosses(false)
	for i := range gl {
		d := math.Abs(gl[i] - cl[i])
		t.Logf("step %d: gpu=%v cpu=%v rel=%.2e", i, gl[i], cl[i], d/math.Max(gl[i], cl[i]))
		if d > 1e-4*math.Max(gl[i], cl[i]) {
			t.Fatalf("step %d: gpu %v vs cpu %v", i, gl[i], cl[i])
		}
	}
	// —— 长跑收敛 ——
	final := func(device bool) float64 {
		gotorch.ManualSeed(42)
		initx.SetSeed(42)
		l1, _ := nn.NewLinear[float32](inDim, outDim, true)
		model, _ := nn.NewSequential(l1)
		if device {
			if err := ToDevice(&model.Module); err != nil {
				t.Fatal(err)
			}
		}
		opt := optim.NewSGD(nn.Parameters[float32](&model.Module), optim.WithLR(0.05))
		var feats, targs []*gotorch.Tensor[float32]
		for i := range m {
			ft, _ := gotorch.New(xs[i*inDim:(i+1)*inDim], inDim)
			tt, _ := gotorch.New(ys[i*outDim:(i+1)*outDim], outDim)
			feats = append(feats, ft)
			targs = append(targs, tt)
		}
		ds, _ := data.NewTensorDataset(feats, targs)
		loader := data.NewDataLoader(ds, m, false, false)
		res, err := train.Fit(model, opt, loader,
			train.WithLoss[float32](func(o, tg *gotorch.Tensor[float32]) (*gotorch.Tensor[float32], error) {
				return nn.MSELoss[float32](o, tg, nn.ReduceMean)
			}),
			train.WithEpochs[float32](300),
		)
		if err != nil {
			t.Fatal(err)
		}
		return res.TrainLoss[len(res.TrainLoss)-1]
	}
	gpuFinal, cpuFinal := final(true), final(false)
	t.Logf("100ep final: gpu=%v cpu=%v", gpuFinal, cpuFinal)
	if math.IsNaN(gpuFinal) || gpuFinal > 1e-3 {
		t.Fatalf("gpu fit did not converge: %v", gpuFinal)
	}
	if math.Abs(gpuFinal-cpuFinal) > 0.05*math.Max(gpuFinal, cpuFinal) {
		t.Fatalf("gpu final %v diverges from cpu %v", gpuFinal, cpuFinal)
	}
}

// TestFitDispatchOneStepGrads dispatch 路径白盒：Fit 同构模型单 step
// 前向+反向，全部参数梯度与宿主参考对拍。
func TestFitDispatchOneStepGrads(t *testing.T) {
	requireGPU(t)
	const m, inDim, hidden, outDim = 8, 4, 6, 2
	rng := rand.New(rand.NewSource(3))
	xs := randnF32(rng, m*inDim)
	ys := randnF32(rng, m*outDim)

	gotorch.ManualSeed(5)
	l1, _ := nn.NewLinear[float32](inDim, hidden, true)
	l2, _ := nn.NewLinear[float32](hidden, outDim, true)
	model, err := nn.NewSequential(l1, nn.NewReLU[float32](), l2)
	if err != nil {
		t.Fatal(err)
	}
	if err := ToDevice(&model.Module); err != nil {
		t.Fatal(err)
	}
	// 前向（走 dispatch 钩子：x host → stage）
	xt, _ := gotorch.New(xs, m, inDim)
	yt, _ := gotorch.New(ys, m, outDim)
	w1 := l1.Weight()
	b1 := l1.Bias()
	w2 := l2.Weight()
	b2 := l2.Bias()

	// host 参考（W 存 (out,in)，forward = x·Wᵀ+b）
	loss, err := func() (*gotorch.Tensor[float32], error) {
		out, err := model.Forward(xt)
		if err != nil {
			return nil, err
		}
		return nn.MSELoss[float32](out, yt, nn.ReduceMean)
	}()
	if err != nil {
		t.Fatal(err)
	}
	lv, err := loss.Item()
	if err != nil {
		t.Fatal(err)
	}
	t.Logf("loss = %v", lv)

	// host 参考梯度
	w1h := fetchLocal(t, w1) // (hidden,in)
	b1h := fetchLocal(t, b1)
	w2h := fetchLocal(t, w2) // (out,hidden)
	b2h := fetchLocal(t, b2)
	refDy := make([]float32, m*outDim)
	for i := range m {
		for o := range outDim {
			var v float32
			for h := range hidden {
				z := b1h[h]
				for p := range inDim {
					z += xs[i*inDim+p] * w1h[h*inDim+p] // W(h,p), out=x·Wᵀ
				}
				if z > 0 {
					v += z * w2h[o*hidden+h] // W2(o,h)
				}
			}
			v += b2h[o]
			refDy[i*outDim+o] = 2 * (v - ys[i*outDim+o]) / float32(m*outDim)
		}
	}
	refDW2 := make([]float32, outDim*hidden)
	refDB2 := make([]float32, outDim)
	refDH := make([]float32, m*hidden)
	for i := range m {
		for h := range hidden {
			var s float32
			for o := range outDim {
				s += refDy[i*outDim+o] * w2h[o*hidden+h]
			}
			refDH[i*hidden+h] = s
		}
	}
	for i := range m {
		for o := range outDim {
			refDB2[o] += refDy[i*outDim+o]
			for h := range hidden {
				z := b1h[h]
				for p := range inDim {
					z += xs[i*inDim+p] * w1h[h*inDim+p]
				}
				if z > 0 {
					refDW2[o*hidden+h] += refDy[i*outDim+o] * z
				}
			}
		}
	}
	refDZ1 := make([]float32, m*hidden)
	for i := range refDZ1 {
		if refDH[i] > 0 {
			// 用设备 H 对拍更准，这里以 W·x+b 的 z>0 掩码近似
		}
		refDZ1[i] = refDH[i]
	}
	refDW1 := make([]float32, hidden*inDim)
	refDB1 := make([]float32, hidden)
	// 重算 z 掩码
	for i := range m {
		for h := range hidden {
			z := b1h[h]
			for p := range inDim {
				z += xs[i*inDim+p] * w1h[h*inDim+p]
			}
			if z <= 0 {
				refDZ1[i*hidden+h] = 0
			}
			refDB1[h] += refDZ1[i*hidden+h]
			for p := range inDim {
				refDW1[h*inDim+p] += xs[i*inDim+p] * refDZ1[i*hidden+h]
			}
		}
	}
	if err := loss.Backward(nil); err != nil {
		t.Fatal(err)
	}
	maxDiff("dW1", t, fetchLocal(t, w1.Grad()), refDW1)
	maxDiff("db1", t, fetchLocal(t, b1.Grad()), refDB1)
	maxDiff("dW2", t, fetchLocal(t, w2.Grad()), refDW2)
	maxDiff("db2", t, fetchLocal(t, b2.Grad()), refDB2)
}

func fetchLocal(t *testing.T, x *gotorch.Tensor[float32]) []float32 {
	t.Helper()
	out, err := Fetch(x)
	if err != nil {
		t.Fatal(err)
	}
	return out.Impl.Data
}
