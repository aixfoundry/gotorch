package gpu

import (
	"fmt"
	"math/rand"
	"testing"

	"github.com/aixfoundry/gotorch"
	"github.com/aixfoundry/gotorch/nn"
	"github.com/aixfoundry/gotorch/optim"
)

// 最小复现：Linear+MSE CaptureTrainGraph 双窗 + SGD——参数更新断言钉。
// param sum 逐 iter 变化 = Step 生效；恒定 = 零更新（回归钉，强口径：
// 验收必须含图链参数真实更新断言——loss 恒定可以是零更新的完美同带）。
func TestTrainGraphStepMinimal(t *testing.T) {
	requireGPU(t)
	gotorch.SetTrace(gotorch.AreaTrainGraph | gotorch.AreaCapture)
	t.Cleanup(func() { gotorch.SetTrace(0) })
	build := func(device bool) (*nn.Sequential[float32], []*gotorch.Tensor[float32]) {
		l1, err := nn.NewLinear[float32](16, 8, true)
		if err != nil {
			t.Fatal(err)
		}
		l2, err := nn.NewLinear[float32](8, 4, true)
		if err != nil {
			t.Fatal(err)
		}
		m, err := nn.NewSequential(l1, l2)
		if err != nil {
			t.Fatal(err)
		}
		m.Train(true)
		if device {
			if err := SwapParamsResident(&m.Module); err != nil {
				t.Fatal(err)
			}
		}
		var ps []*gotorch.Tensor[float32]
		for _, p := range m.Parameters() {
			if pt, ok := any(p).(*gotorch.Tensor[float32]); ok {
				if err := pt.SetRequiresGrad(true); err != nil {
					t.Fatal(err)
				}
				ps = append(ps, pt)
			}
		}
		return m, ps
	}
	rng := rand.New(rand.NewSource(3))
	xh := make([]float32, 4*16)
	for i := range xh {
		xh[i] = float32(rng.NormFloat64())
	}
	xhT, err := gotorch.New(xh, 4, 16)
	if err != nil {
		t.Fatal(err)
	}
	lossOf := func(out *gotorch.Tensor[float32]) (*gotorch.Tensor[float32], error) {
		tgt, err := gotorch.New(make([]float32, out.Impl.Numel), out.Shape()...)
		if err != nil {
			return nil, err
		}
		return gotorch.MseLoss(out, tgt, -1)
	}
	// --- device：CaptureTrainGraph 双窗 ---
	mD, psD := build(true)
	xD, err := Resident(xhT)
	if err != nil {
		t.Fatal(err)
	}
	optD := optim.NewSGD(psD, optim.WithLR(0.01), optim.WithMomentum(0))
	var sums []float64
	psum := func() float64 {
		s := 0.0
		for _, p := range psD {
			pf, err := Fetch(p)
			if err != nil {
				t.Fatal(err)
			}
			for _, v := range pf.Impl.Data[pf.Impl.Offset : pf.Impl.Offset+pf.Impl.Numel] {
				s += float64(v)
			}
		}
		return s
	}
	// host 对照：同链同参数 host Backward 后 Grad 是否落地
	{
		mH, psH := build(false)
		xH, _ := gotorch.New(xh, 4, 16)
		out, err := mH.Forward(xH)
		if err != nil {
			t.Fatal(err)
		}
		lossH, err := lossOf(out)
		if err != nil {
			t.Fatal(err)
		}
		if err := lossH.Backward(nil); err != nil {
			t.Fatal(err)
		}
		gnil := psH[0].Grad() == nil
		t.Logf("host chain: psH[0].Grad nil=%v", gnil)
		if gnil {
			t.Fatal("host chain also lacks grad — chain construction broken")
		}
	}

	tg, err := CaptureTrainGraph(xD,
		func(xx *gotorch.Tensor[float32]) ([]*gotorch.Tensor[float32], error) {
			o, err := mD.Forward(xx)
			if err != nil {
				return nil, err
			}
			return []*gotorch.Tensor[float32]{o}, nil
		},
		func(outs []*gotorch.Tensor[float32]) (*gotorch.Tensor[float32], error) {
			loss, err := lossOf(outs[0])
			if err != nil {
				return nil, err
			}
			if err := loss.Backward(nil); err != nil {
				return nil, err
			}
			return loss, nil
		}, psD)
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { _ = tg.Free() })
	for it := 0; it < 8; it++ {
		if _, err := tg.StepFwd(xD); err != nil {
			t.Fatal(err)
		}
		if err := tg.StepBwd(); err != nil {
			t.Fatal(err)
		}
		if err := tg.SyncGrads(); err != nil {
			t.Fatal(err)
		}
		p0, g0 := psD[0], psD[0].Grad()
		pf, err := Fetch(p0)
		if err != nil {
			t.Fatal(err)
		}
		ginfo := "nil"
		if g0 != nil {
			gf, err := Fetch(g0)
			if err != nil {
				t.Fatal(err)
			}
			ginfo = fmt.Sprintf("%v", gf.Impl.Data[:4])
		}
		t.Logf("it%d pre-step p0[:4]=%v grad=%s", it, pf.Impl.Data[:4], ginfo)
		optD.Step(nil)
		pf2, err := Fetch(p0)
		if err != nil {
			t.Fatal(err)
		}
		t.Logf("it%d post-step p0[:4]=%v grad-nil=%v", it, pf2.Impl.Data[:4], psD[0].Grad() == nil)
		// 图路径禁 ZeroGrad：leaf.Grad 恒指向常驻槽，回放 Copy 覆盖槽=零累积 acc=1；
		// ZeroGrad 置 nil 切断引用，Step 遇 nil 静默跳过=参数零更新（本钉所防）。
		sums = append(sums, psum())
	}
	_ = psD
	t.Logf("device sums %v", sums)
	seen := map[float64]bool{}
	for _, s := range sums {
		seen[s] = true
	}
	if len(seen) < 3 {
		t.Fatalf("REPRO: graph-chain param sum not evolving: %v — SGD Step had no effect", sums)
	}
}
