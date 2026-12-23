package gpu

import (
	"math"
	"math/rand"
	"testing"

	"github.com/aixfoundry/gotorch"
	"github.com/aixfoundry/gotorch/nn"
	"github.com/aixfoundry/gotorch/nn/initx"
	"github.com/aixfoundry/gotorch/optim"
)

// TestAdamGPUVsCPU Adam GPU 融合内核 vs CPU 引擎：同种子同数据逐步对拍
// （步级 loss 相对差 <1e-4，GEMM 累加序差），最终参数一致。
func TestAdamGPUVsCPU(t *testing.T) {
	requireGPU(t)
	const m, inDim, outDim = 32, 4, 2
	rng := rand.New(rand.NewSource(11))
	xs := randnF32(rng, m*inDim)
	ys := make([]float32, m*outDim)
	for i := range m {
		ys[i*outDim] = 2*xs[i*inDim] - 0.5*xs[i*inDim+1] + 0.1
		ys[i*outDim+1] = xs[i*inDim+2] + 3*xs[i*inDim+3]
	}
	run := func(device bool) ([]float64, *gotorch.Tensor[float32]) {
		gotorch.ManualSeed(42)
		initx.SetSeed(42) // nn 参数初始化用独立 RNG
		l1, err := nn.NewLinear[float32](inDim, outDim, true)
		if err != nil {
			t.Fatal(err)
		}
		model, err := nn.NewSequential(l1)
		if err != nil {
			t.Fatal(err)
		}
		if device {
			if err := ToDevice(&model.Module); err != nil {
				t.Fatal(err)
			}
		}
		opt := optim.NewAdam(nn.Parameters[float32](&model.Module), optim.WithLR(0.1))
		xt, _ := gotorch.New(xs, m, inDim)
		yt, _ := gotorch.New(ys, m, outDim)
		var curve []float64
		for step := 0; step < 20; step++ {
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
			curve = append(curve, float64(lv))
			if err := loss.Backward(nil); err != nil {
				t.Fatal(err)
			}
			opt.Step(nil)
			opt.ZeroGrad()
			if step == 0 {
				w0, err := Fetch(l1.Weight())
				if err != nil {
					t.Fatal(err)
				}
				t.Logf("after step0: w[:3]=%v", w0.Impl.Data[:3])
			}
		}
		w, err := Fetch(l1.Weight())
		if err != nil {
			t.Fatal(err)
		}
		return curve, w
	}
	gc, gw := run(true)
	cc, cw := run(false)
	for i := range gc {
		d := math.Abs(gc[i] - cc[i])
		if d > 1e-4*math.Max(gc[i], cc[i]) {
			t.Fatalf("step %d: gpu loss %v vs cpu %v", i, gc[i], cc[i])
		}
	}
	maxDiff("adam weights", t, gw.Impl.Data, cw.Impl.Data)
	t.Logf("adam: loss %v→%v (gpu) vs %v (cpu)", gc[0], gc[len(gc)-1], cc[len(cc)-1])
}

// TestAdamGPUGuard 非朴素超参（weight_decay）驻留参数必须显式失败。
func TestAdamGPUGuard(t *testing.T) {
	requireGPU(t)
	gotorch.ManualSeed(1)
	initx.SetSeed(1)
	l1, _ := nn.NewLinear[float32](4, 2, true)
	model, _ := nn.NewSequential(l1)
	if err := ToDevice(&model.Module); err != nil {
		t.Fatal(err)
	}
	opt := optim.NewAdam(nn.Parameters[float32](&model.Module), optim.WithLR(0.1), optim.WithWeightDecay(0.01))
	xt, _ := gotorch.New(make([]float32, 32), 8, 4)
	yt, _ := gotorch.New(make([]float32, 16), 8, 2)
	out, err := model.Forward(xt)
	if err != nil {
		t.Fatal(err)
	}
	loss, err := nn.MSELoss[float32](out, yt, nn.ReduceMean)
	if err != nil {
		t.Fatal(err)
	}
	if err := loss.Backward(nil); err != nil {
		t.Fatal(err)
	}
	defer func() {
		if recover() == nil {
			t.Fatal("expected panic for weight_decay on resident params")
		}
	}()
	opt.Step(nil)
}

// TestDataResidentGuard 驻留张量 Data() 必须 panic（杜绝 CPU 侧静默 no-op）。
func TestDataResidentGuard(t *testing.T) {
	requireGPU(t)
	p, err := NewLeafParam([]float32{1, 2, 3}, 3)
	if err != nil {
		t.Fatal(err)
	}
	defer func() {
		if recover() == nil {
			t.Fatal("expected panic on Data() of resident tensor")
		}
	}()
	_ = p.Data()
}
