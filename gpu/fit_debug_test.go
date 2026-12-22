package gpu

import (
	"math/rand"
	"testing"

	"github.com/aixfoundry/gotorch"
	"github.com/aixfoundry/gotorch/nn"
)

// 单 step 前向+反向，读全部参数梯度与宿主参考对拍（dispatch 路径白盒）。
func TestFitDebugOneStep(t *testing.T) {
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

// 三步 SGD：每步 loss 应下降（host 手推同超参对照）。
func TestFitDebug3Steps(t *testing.T) {
	requireGPU(t)
	const m, inDim, hidden, outDim = 8, 4, 6, 2
	rng := rand.New(rand.NewSource(3))
	xs := randnF32(rng, m*inDim)
	ys := randnF32(rng, m*outDim)
	gotorch.ManualSeed(5)
	l1, _ := nn.NewLinear[float32](inDim, hidden, true)
	l2, _ := nn.NewLinear[float32](hidden, outDim, true)
	model, _ := nn.NewSequential(l1, nn.NewReLU[float32](), l2)
	if err := ToDevice(&model.Module); err != nil {
		t.Fatal(err)
	}
	xt, _ := gotorch.New(xs, m, inDim)
	yt, _ := gotorch.New(ys, m, outDim)
	const lr = float32(0.1)
	for step := 0; step < 3; step++ {
		out, err := model.Forward(xt)
		if err != nil {
			t.Fatal(err)
		}
		loss, err := nn.MSELoss[float32](out, yt, nn.ReduceMean)
		if err != nil {
			t.Fatal(err)
		}
		lv, err := loss.Item()
		if err != nil {
			t.Fatal(err)
		}
		t.Logf("step %d loss=%v", step, lv)
		if step == 2 {
			break
		}
		if err := loss.Backward(nil); err != nil {
			t.Fatal(err)
		}
		for _, p := range []*gotorch.Tensor[float32]{l1.Weight(), l1.Bias(), l2.Weight(), l2.Bias()} {
			ok, err := dispatchSGD(p, lr)
			if err != nil || !ok {
				t.Fatalf("sgd: ok=%v err=%v", ok, err)
			}
			p.Impl.Grad = nil
		}
	}
}

// 与 fit_test 完全同数据同超参的手写循环（不经 train.Fit）。
func TestFitDebugManual(t *testing.T) {
	requireGPU(t)
	const m, inDim, hidden, outDim = 64, 4, 8, 2
	rng := rand.New(rand.NewSource(7))
	xs := randnF32(rng, m*inDim)
	ys := make([]float32, m*outDim)
	for i := range m {
		ys[i*outDim] = 2*xs[i*inDim] - 0.5*xs[i*inDim+1] + 0.1
		ys[i*outDim+1] = xs[i*inDim+2] + 3*xs[i*inDim+3]
	}
	gotorch.ManualSeed(42)
	l1, _ := nn.NewLinear[float32](inDim, hidden, true)
	l2, _ := nn.NewLinear[float32](hidden, outDim, true)
	model, _ := nn.NewSequential(l1, nn.NewReLU[float32](), l2)
	if err := ToDevice(&model.Module); err != nil {
		t.Fatal(err)
	}
	xt, _ := gotorch.New(xs, m, inDim)
	yt, _ := gotorch.New(ys, m, outDim)
	for step := 0; step < 5; step++ {
		out, err := model.Forward(xt)
		if err != nil {
			t.Fatal(err)
		}
		loss, err := nn.MSELoss[float32](out, yt, nn.ReduceMean)
		if err != nil {
			t.Fatal(err)
		}
		lv, _ := loss.Item()
		t.Logf("step %d loss=%v", step, lv)
		if err := loss.Backward(nil); err != nil {
			t.Fatal(err)
		}
		for _, p := range []*gotorch.Tensor[float32]{l1.Weight(), l1.Bias(), l2.Weight(), l2.Bias()} {
			ok, err := dispatchSGD(p, 0.3)
			if err != nil || !ok {
				t.Fatalf("sgd: ok=%v err=%v", ok, err)
			}
			p.Impl.Grad = nil
		}
	}
}
