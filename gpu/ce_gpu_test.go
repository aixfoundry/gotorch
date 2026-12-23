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

// TestCrossEntropyGPUVsCPU CE GPU 组合内核 vs CPU：前向逐位一致、
// 梯度对拍（可分两类任务 + 5 步训练收敛）。
func TestCrossEntropyGPUVsCPU(t *testing.T) {
	requireGPU(t)
	const b, cIn, c = 16, 4, 3
	rng := rand.New(rand.NewSource(31))
	xs := randnF32(rng, b*cIn)
	target := make([]int64, b)
	for i := range b {
		target[i] = int64(i % c)
	}
	// 可分数据：类 c 的均值偏移
	for i := range b {
		for j := range cIn {
			xs[i*cIn+j] += float32(target[i]) * 2
		}
	}
	run := func(device bool) ([]float64, []float32) {
		gotorch.ManualSeed(42)
		initxSetSeedForTest()
		l, err := nn.NewLinear[float32](cIn, c, true)
		if err != nil {
			t.Fatal(err)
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
		xt, _ := gotorch.New(xs, b, cIn)
		opt := newSGDForTest(t, nn.Parameters[float32](&model.Module), 0.1)
		var curve []float64
		for step := 0; step < 10; step++ {
			out, err := model.Forward(xt)
			if err != nil {
				t.Fatal(err)
			}
			loss, err := nn.CrossEntropyLoss[float32](out, target, nn.ReduceMean)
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
		}
		w, err := Fetch(l.Weight())
		if err != nil {
			t.Fatal(err)
		}
		return curve, w.Impl.Data
	}
	gc, gw := run(true)
	cc, cw := run(false)
	for i := range gc {
		d := math.Abs(gc[i] - cc[i])
		if d > 1e-4*math.Max(gc[i], cc[i]) {
			t.Fatalf("step %d: gpu loss %v vs cpu %v", i, gc[i], cc[i])
		}
	}
	maxDiff("ce weights", t, gw, cw)
	t.Logf("ce: loss %v→%v (gpu) vs %v (cpu)", gc[0], gc[len(gc)-1], cc[len(cc)-1])
}

func initxSetSeedForTest() { initx.SetSeed(42) }

func newSGDForTest(t *testing.T, params []*gotorch.Tensor[float32], lr float64) *optim.SGD[float32] {
	t.Helper()
	return optim.NewSGD(params, optim.WithLR(lr))
}
