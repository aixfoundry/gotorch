package optim

import (
	"math"

	"github.com/aixfoundry/gotorch"
)

// adamState is the per-param Adam state (adam.py state: step, exp_avg,
// exp_avg_sq, plus max_exp_avg_sq under AMSGrad). Step is an int because the
// tensor step counter only exists for device compatibility.
type adamState[T numFloat] struct {
	Step        int
	ExpAvg      *gotorch.Tensor[T]
	ExpAvgSq    *gotorch.Tensor[T]
	MaxExpAvgSq *gotorch.Tensor[T] // AMSGrad only, nil otherwise
}

// Adam is Adam (adam.py). AdamW reuses it with decoupled weight decay.
type Adam[T numFloat] struct {
	groups []ParamGroup[T]
	State  map[*gotorch.Tensor[T]]adamState[T]
	// decoupled selects AdamW's weight decay (adam.py:418-429).
	decoupled bool
}

// AdamW is AdamW: decoupled weight decay that does not enter the moments
// (adamw.py:20-49 constructs Adam with decoupled_weight_decay=True).
type AdamW[T numFloat] struct{ *Adam[T] }

// NewAdam wraps params into one group with Adam defaults (adam.py:55-68).
// It panics on invalid hyperparameters, mirroring PyTorch's ValueError.
func NewAdam[T numFloat](params []*gotorch.Tensor[T], opts ...GroupOption) *Adam[T] {
	return NewAdamGroups(Hyper{}, []ParamGroup[T]{Group(params, opts...)})
}

// NewAdamGroups builds Adam over several groups with distinct hyperparameters.
func NewAdamGroups[T numFloat](defaults Hyper, groups []ParamGroup[T]) *Adam[T] {
	return newAdam[T](defaults, groups, false)
}

// NewAdamW wraps params into one group with AdamW defaults (weight_decay 1e-2,
// adamw.py:27).
func NewAdamW[T numFloat](params []*gotorch.Tensor[T], opts ...GroupOption) *AdamW[T] {
	return NewAdamWGroups(Hyper{}, []ParamGroup[T]{Group(params, opts...)})
}

// NewAdamWGroups builds AdamW over several groups with distinct
// hyperparameters.
func NewAdamWGroups[T numFloat](defaults Hyper, groups []ParamGroup[T]) *AdamW[T] {
	return &AdamW[T]{newAdam[T](defaults, groups, true)}
}

func newAdam[T numFloat](defaults Hyper, groups []ParamGroup[T], decoupled bool) *Adam[T] {
	base := adamDefaults()
	if decoupled {
		base.WeightDecay = 1e-2 // AdamW default (adamw.py:27)
	}
	base = base.overlay(defaults)
	o := &Adam[T]{State: map[*gotorch.Tensor[T]]adamState[T]{}, decoupled: decoupled}
	for _, g := range groups {
		rg := ParamGroup[T]{Hyper: base.overlay(g.Hyper), Params: g.Params}
		checkRate("learning rate", rg.LR)
		checkRate("epsilon value", rg.Eps)
		checkRate("weight_decay value", rg.WeightDecay)
		if rg.Betas[0] < 0 || rg.Betas[0] >= 1 || rg.Betas[1] < 0 || rg.Betas[1] >= 1 {
			panic("optim: betas must be in [0, 1)")
		}
		o.groups = append(o.groups, rg)
	}
	checkGroups(o.groups)
	return o
}

// adamDefaults returns the adam.py constructor defaults (adam.py:57-61).
// radam.py:36-40 and nadam.py share LR/Betas/Eps; only nadamDefaults differs.
func adamDefaults() Hyper {
	return Hyper{LR: 1e-3, Betas: [2]float64{0.9, 0.999}, Eps: 1e-8}
}

// Groups exposes the live groups (Optimizer interface).
func (o *Adam[T]) Groups() []ParamGroup[T] { return o.groups }

// Step performs one update per param and returns the closure's loss, or 0 when
// closure is nil (adam.py:216-228).
func (o *Adam[T]) Step(closure func() float64) float64 {
	var loss float64
	if closure != nil {
		loss = closure()
	}
	for _, g := range o.groups {
		for _, p := range g.Params {
			o.stepParam(p, g.Hyper)
		}
	}
	return loss
}

// ZeroGrad resets every optimized param's grad to nil (set_to_none=True).
func (o *Adam[T]) ZeroGrad() { zeroGrad(o.groups) }

// stepParam applies one _single_tensor_adam update to p. Params without a grad
// are skipped (p.grad is None filters them out, adam.py:151-152).
// stepParam dispatches by storage dtype: half flavors take the per-op
// decode→f32→encode kernels in optimizer_half.go (torch CPU 2.4.0 探针位级
// 对齐); float32/float64 keep the bit-identical realFloat kernel.
func (o *Adam[T]) stepParam(p *gotorch.Tensor[T], g Hyper) {
	grad := p.Grad()
	if grad == nil {
		return
	}
	switch tp := any(p).(type) {
	case *gotorch.Tensor[gotorch.Float16]:
		adamStepHalf(any(o.State).(map[*gotorch.Tensor[gotorch.Float16]]adamState[gotorch.Float16]), tp, g, o.decoupled)
	case *gotorch.Tensor[gotorch.BFloat16]:
		adamStepHalf(any(o.State).(map[*gotorch.Tensor[gotorch.BFloat16]]adamState[gotorch.BFloat16]), tp, g, o.decoupled)
	case *gotorch.Tensor[float32]:
		stm := any(o.State).(map[*gotorch.Tensor[float32]]adamState[float32])
		if tp.Impl.Dev != nil {
			// 设备驻留参数走 GPU 融合 Adam：vanilla 或 AdamW decoupled wd。
			// coupled L2/amsgrad/maximize 无设备路径，显式 panic。
			if g.Amsgrad || g.Maximize || (g.WeightDecay != 0 && !o.decoupled) {
				panic("optim: gpu adam supports vanilla adam and AdamW decoupled weight decay only")
			}
			if gotorch.GPUHook == nil || gotorch.GPUHook.AdamStep == nil || gotorch.GPUHook.ZerosResident == nil {
				panic("optim: device-resident param requires the gotorch/gpu package (GPUHook unregistered)")
			}
			st := stm[tp]
			st.Step++
			if st.ExpAvg == nil {
				m, err := gotorch.GPUHook.ZerosResident(tp.Shape())
				if err != nil {
					panic("optim: gpu adam state: " + err.Error())
				}
				v, err := gotorch.GPUHook.ZerosResident(tp.Shape())
				if err != nil {
					panic("optim: gpu adam state: " + err.Error())
				}
				st.ExpAvg, st.ExpAvgSq = m, v
			}
			stm[tp] = st
			wd := g.WeightDecay
			if !o.decoupled {
				wd = 0
			}
			if _, err := gotorch.GPUHook.AdamStep(tp, st.ExpAvg, st.ExpAvgSq, g.LR, g.Betas[0], g.Betas[1], g.Eps, wd, int64(st.Step)); err != nil {
				panic("optim: gpu adam step: " + err.Error())
			}
			return
		}
		adamStepReal(any(o.State).(map[*gotorch.Tensor[float32]]adamState[float32]), tp, g, o.decoupled)
	case *gotorch.Tensor[float64]:
		adamStepReal(any(o.State).(map[*gotorch.Tensor[float64]]adamState[float64]), tp, g, o.decoupled)
	default:
		panic("optim: unsupported param storage type")
	}
}

// adamStepReal is the float32/float64 storage kernel (moved verbatim from the
// former stepParam body; operators on T keep the pre-half bit behavior).
// stepParam applies one _single_tensor_adam update to p. Params without a grad
// are skipped (p.grad is None filters them out, adam.py:151-152).
func adamStepReal[T realFloat](stm map[*gotorch.Tensor[T]]adamState[T], p *gotorch.Tensor[T], g Hyper, decoupled bool) {
	grad := p.Grad()
	if grad == nil {
		return
	}
	param := p.Data()
	n := len(param)
	st := stm[p]
	st.Step++ // step_t += 1 (adam.py:415)
	if st.ExpAvg == nil {
		st.ExpAvg, st.ExpAvgSq = zerosLike[T](p), zerosLike[T](p)
		if g.Amsgrad {
			st.MaxExpAvgSq = zerosLike[T](p)
		}
	}
	stm[p] = st

	gr := make([]T, n)
	copy(gr, grad.Data())
	if g.Maximize {
		for i := range gr { // grad = -grad (adam.py:398)
			gr[i] = -gr[i]
		}
	}
	if g.WeightDecay != 0 {
		if decoupled {
			// p -= lr*wd*p before the moment update (adam.py:419-420).
			f := T(1 - g.LR*g.WeightDecay)
			for i := range param {
				param[i] *= f
			}
		} else {
			// Coupled L2: g += wd*p (adam.py:427-429).
			wd := T(g.WeightDecay)
			for i := range gr {
				gr[i] += wd * param[i]
			}
		}
	}

	b1, b2 := T(g.Betas[0]), T(g.Betas[1])
	mom, sq := st.ExpAvg.Data(), st.ExpAvgSq.Data()
	for i := range gr {
		// exp_avg = b1*exp_avg + (1-b1)*g (adam.py:457);
		// exp_avg_sq = b2*exp_avg_sq + (1-b2)*g² (adam.py:476).
		mom[i] = b1*mom[i] + (1-b1)*gr[i]
		sq[i] = b2*sq[i] + (1-b2)*gr[i]*gr[i]
	}

	// Bias correction from the int step (adam.py:529-536).
	bc1 := 1 - math.Pow(float64(b1), float64(st.Step))
	bc2 := 1 - math.Pow(float64(b2), float64(st.Step))
	stepSize := T(g.LR / bc1)
	invSqrtBC2 := T(1 / math.Sqrt(bc2))
	eps := T(g.Eps)

	var maxSq []T
	if g.Amsgrad {
		// max_exp_avg_sq = max(max_exp_avg_sq, exp_avg_sq) (adam.py:540).
		maxSq = st.MaxExpAvgSq.Data()
		for i := range sq {
			if sq[i] > maxSq[i] {
				maxSq[i] = sq[i]
			}
		}
	}

	for i := range param {
		v := sq[i]
		if g.Amsgrad {
			v = maxSq[i]
		}
		// denom = sqrt(v)/sqrt(bc2) + eps (adam.py:543-545);
		// p -= stepSize*m/denom (adam.py:547).
		denom := T(math.Sqrt(float64(v)))*invSqrtBC2 + eps
		param[i] -= stepSize * mom[i] / denom
	}
}
