package gpu

import (
	"math/rand"
	"strings"
	"testing"

	"github.com/aixfoundry/gotorch"
	"github.com/aixfoundry/gotorch/nn"
	"github.com/aixfoundry/gotorch/optim"
)

// nil-Grad 叶子守卫钉：默认 fail-fast（错误含定位信息）、豁免开关语义、
// 豁免下其余叶子梯度正常。

// mseZero out 与全零 target 的 MSE loss（标量）。
func mseZero(out *gotorch.Tensor[float32]) (*gotorch.Tensor[float32], error) {
	tgt, err := gotorch.New(make([]float32, out.Impl.Numel), out.Shape()...)
	if err != nil {
		return nil, err
	}
	return gotorch.MseLoss(out, tgt, -1)
}

// build2Linear 独立双 Linear 链（l1 参与链，l2【不参与 loss】——人为
// 构造 drop leaf：l2 输出不进 loss）。
func build2Linear(t *testing.T, device bool) (*nn.Sequential[float32], []*gotorch.Tensor[float32]) {
	t.Helper()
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

// TestTrainGraphNilLeafGuard 默认（fail-fast）：某 leaf 梯度 nil 时
// CaptureTrainGraph 显式报错（错误含 leaf idx/shape 与豁免提示）。
func TestTrainGraphNilLeafGuard(t *testing.T) {
	requireGPU(t)
	rng := rand.New(rand.NewSource(3))
	xh := make([]float32, 4*16)
	for i := range xh {
		xh[i] = float32(rng.NormFloat64())
	}
	xhT, err := gotorch.New(xh, 4, 16)
	if err != nil {
		t.Fatal(err)
	}
	xD, err := Resident(xhT)
	if err != nil {
		t.Fatal(err)
	}
	AllowMissingLeaves(false)
	t.Cleanup(func() { AllowMissingLeaves(false) })

	// 构造一个【bwdSeg 只 backward l1 分支】的链：l2 参数 requiresGrad
	// 但其输出不进 loss → l2 的 leaf Grad=nil（人为 drop leaf）。
	m, ps := build2Linear(t, true)
	l2Only := ps[len(ps)-4:] // l2 的 weight/bias（Parameters 尾部）
	_ = l2Only
	tg, err := CaptureTrainGraph(xD,
		func(xx *gotorch.Tensor[float32]) ([]*gotorch.Tensor[float32], error) {
			o, err := m.Forward(xx)
			if err != nil {
				return nil, err
			}
			return []*gotorch.Tensor[float32]{o}, nil
		},
		func(outs []*gotorch.Tensor[float32]) (*gotorch.Tensor[float32], error) {
			return mseZero(outs[0])
		},
		ps)
	if err == nil {
		_ = tg.Free()
		t.Fatal("expected missing-leaf error, got nil")
	}
	if !strings.Contains(err.Error(), "has no grad after backward") ||
		!strings.Contains(err.Error(), "AllowMissingLeaves") {
		t.Fatalf("error text missing guard fields: %v", err)
	}
}

// TestTrainGraphNilLeafExempt 豁免开关：AllowMissingLeaves(true) 时
// drop leaf 不报错，其余叶子梯度槽正常（SyncGrads 挂钩、Step 更新）。
func TestTrainGraphNilLeafExempt(t *testing.T) {
	requireGPU(t)
	AllowMissingLeaves(true)
	t.Cleanup(func() { AllowMissingLeaves(false) })
	rng := rand.New(rand.NewSource(3))
	xh := make([]float32, 4*16)
	for i := range xh {
		xh[i] = float32(rng.NormFloat64())
	}
	xhT, err := gotorch.New(xh, 4, 16)
	if err != nil {
		t.Fatal(err)
	}
	xD, err := Resident(xhT)
	if err != nil {
		t.Fatal(err)
	}
	m, ps := build2Linear(t, true)
	opt := optim.NewSGD(ps, optim.WithLR(0.01), optim.WithMomentum(0))
	tg, err := CaptureTrainGraph(xD,
		func(xx *gotorch.Tensor[float32]) ([]*gotorch.Tensor[float32], error) {
			o, err := m.Forward(xx)
			if err != nil {
				return nil, err
			}
			return []*gotorch.Tensor[float32]{o}, nil
		},
		func(outs []*gotorch.Tensor[float32]) (*gotorch.Tensor[float32], error) {
			loss, err := mseZero(outs[0])
			if err != nil {
				return nil, err
			}
			if err := loss.Backward(nil); err != nil {
				return nil, err
			}
			return loss, nil
		},
		ps)
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { _ = tg.Free() })
	if _, err := tg.StepFwd(xD); err != nil {
		t.Fatal(err)
	}
	if err := tg.StepBwd(); err != nil {
		t.Fatal(err)
	}
	tg.SyncGrads()
	opt.Step(nil)
	// 强口径（部分叶豁免）：非豁免叶的 param sum 逐 iter 变化
	prev := psumOf(t, ps)
	for it := 0; it < 3; it++ {
		if _, err := tg.StepFwd(xD); err != nil {
			t.Fatal(err)
		}
		if err := tg.StepBwd(); err != nil {
			t.Fatal(err)
		}
		tg.SyncGrads()
		opt.Step(nil)
		cur := psumOf(t, ps)
		if cur == prev {
			t.Fatalf("iter %d: param sum unchanged (%v) — Step had no effect", it, cur)
		}
		prev = cur
	}
}

func psumOf(t *testing.T, ps []*gotorch.Tensor[float32]) float64 {
	t.Helper()
	s := 0.0
	for _, p := range ps {
		pf, err := Fetch(p)
		if err != nil {
			t.Fatal(err)
		}
		for _, v := range pf.Impl.Data {
			s += float64(v)
		}
	}
	return s
}
