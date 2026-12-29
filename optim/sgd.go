package optim

import (
	"fmt"
	"math"

	"github.com/aixfoundry/gotorch"
)

// sgdState is the per-param SGD state (sgd.py state["momentum_buffer"]).
type sgdState[T numFloat] struct {
	MomentumBuffer *gotorch.Tensor[T]
}

// SGD is stochastic gradient descent with optional momentum, transcribed from
// torch/optim/sgd.py (single-tensor path, _single_tensor_sgd).
type SGD[T numFloat] struct {
	groups []ParamGroup[T]
	State  map[*gotorch.Tensor[T]]sgdState[T]
	// gradScale is the deferred grad pre-scale set by ClipGradNorm when
	// grads are device-resident (applied to the g term inside the fused
	// GPU kernel; torch clip_grad_norm_ scales .grad in place before SGD).
	// Step consumes and resets it.
	gradScale float64
}

// NewSGD wraps params into one group, overriding the sgd.py defaults with opts.
// It panics on invalid hyperparameters, mirroring PyTorch's ValueError. T is
// inferred from params at float32 call sites.
func NewSGD[T numFloat](params []*gotorch.Tensor[T], opts ...GroupOption) *SGD[T] {
	return NewSGDGroups(Hyper{}, []ParamGroup[T]{Group(params, opts...)})
}

// NewSGDGroups builds SGD over several groups with distinct hyperparameters.
// An explicit field on defaults replaces the sgd.py value; each group then
// inherits whatever it leaves unset.
func NewSGDGroups[T numFloat](defaults Hyper, groups []ParamGroup[T]) *SGD[T] {
	base := sgdDefaults().overlay(defaults)
	o := &SGD[T]{State: map[*gotorch.Tensor[T]]sgdState[T]{}, gradScale: 1}
	for _, g := range groups {
		rg := ParamGroup[T]{Hyper: base.overlay(g.Hyper), Params: g.Params}
		checkRate("learning rate", rg.LR)
		checkRate("momentum value", rg.Momentum)
		checkRate("weight_decay value", rg.WeightDecay)
		checkRate("dampening value", rg.Dampening)
		if rg.Dampening > 1 {
			panic("optim: dampening must be in [0, 1]")
		}
		// sgd.py:66-67: Nesterov needs momentum and zero dampening, otherwise
		// the update silently differs from the documented algorithm.
		if rg.Nesterov && (rg.Momentum <= 0 || rg.Dampening != 0) {
			panic("optim: Nesterov momentum requires a momentum and zero dampening")
		}
		o.groups = append(o.groups, rg)
	}
	checkGroups(o.groups)
	return o
}

// sgdDefaults returns the sgd.py constructor defaults (sgd.py:55-65).
func sgdDefaults() Hyper { return Hyper{LR: 1e-3} }

// ClipGradNorm is torch clip_grad_norm_ (utils/clip_grad.py) over this
// optimizer's parameter grads: global L2 norm, and when it exceeds maxNorm
// every grad is scaled by maxNorm/(norm+1e-6) (torch clips clip_coef at 1.0,
// i.e. only ever shrinks). Returns the pre-clip total norm.
//
// Device-resident grads are fetched (D2H) for the norm — once per optimizer
// step, not per batch; the rescale rides the fused SGD kernel's gradScale
// term (SGDStep). Host grads are rescaled in place here.
func (o *SGD[T]) ClipGradNorm(maxNorm float64) float64 {
	sum := 0.0
	hostGrads, devGrads := false, false
	var hostList []*gotorch.Tensor[T]
	add := func(xs []float32) {
		for _, x := range xs {
			sum += float64(x) * float64(x)
		}
	}
	for _, g := range o.groups {
		for _, p := range g.Params {
			grad := p.Grad()
			if grad == nil {
				continue
			}
			switch tp := any(grad).(type) {
			case *gotorch.Tensor[float32]:
				if grad.Impl.Dev != nil {
					devGrads = true
					if gotorch.GPUHook == nil || gotorch.GPUHook.FetchToHost == nil {
						panic("optim: resident grad requires the gotorch/gpu package (GPUHook unregistered)")
					}
					h, err := gotorch.GPUHook.FetchToHost(tp)
					if err != nil {
						panic("optim: clip grad fetch: " + err.Error())
					}
					add(h.Data())
					continue
				}
				hostGrads = true
				hostList = append(hostList, grad)
				add(tp.Data())
			case *gotorch.Tensor[float64]:
				if grad.Impl.Dev != nil {
					panic("optim: ClipGradNorm: f64 grads have no device path")
				}
				hostGrads = true
				hostList = append(hostList, grad)
				for _, x := range tp.Data() {
					sum += x * x
				}
			default:
				panic("optim: ClipGradNorm unsupported for half storage")
			}
		}
	}
	if !hostGrads && !devGrads {
		return 0
	}
	norm := math.Sqrt(sum)
	if norm > maxNorm {
		s := maxNorm / (norm + 1e-6)
		if devGrads {
			o.gradScale = s // SGDStep 内核逐参数应用（本 step 内消费）
		}
		if hostGrads {
			for _, g := range hostList {
				if err := scaleGrad(g, s); err != nil {
					panic("optim: clip grad scale: " + err.Error())
				}
			}
		}
	}
	return norm
}

// Groups exposes the live groups (Optimizer interface).
func (o *SGD[T]) Groups() []ParamGroup[T] { return o.groups }

// Step performs one update per param and returns the closure's loss. closure
// re-evaluates the model before the step (sgd.py:116-119) and may be nil.
func (o *SGD[T]) Step(closure func() float64) float64 {
	var loss float64
	if closure != nil {
		loss = closure()
	}
	for _, g := range o.groups {
		for _, p := range g.Params {
			o.stepParam(p, g.Hyper)
		}
	}
	o.gradScale = 1 // 消费即复位：ClipGradNorm 每个 step 显式重设
	return loss
}

// ZeroGrad resets every optimized param's grad to nil (set_to_none=True).
func (o *SGD[T]) ZeroGrad() { zeroGrad(o.groups) }

// stepParam applies one _single_tensor_sgd update to p. Params without a grad
// are skipped (p.grad is None filters them out, sgd.py:91).
// stepParam dispatches by storage dtype: half flavors take the per-op
// decode→f32→encode kernels in optimizer_half.go (torch CPU 2.4.0 探针位级
// 对齐); float32/float64 keep the bit-identical realFloat kernel.
func (o *SGD[T]) stepParam(p *gotorch.Tensor[T], g Hyper) {
	grad := p.Grad()
	if grad == nil {
		return
	}
	if o.gradScale != 1 && grad.Impl.Dev == nil {
		// 宿主梯度：clip 的预缩放就地回写（设备梯度由 SGDStep 内核的
		// gradScale 项承担，见 dispatchSGD）
		if err := scaleGrad(grad, o.gradScale); err != nil {
			panic("optim: sgd grad pre-scale: " + err.Error())
		}
	}
	switch tp := any(p).(type) {
	case *gotorch.Tensor[gotorch.Float16]:
		sgdStepHalf(any(o.State).(map[*gotorch.Tensor[gotorch.Float16]]sgdState[gotorch.Float16]), tp, g)
	case *gotorch.Tensor[gotorch.BFloat16]:
		sgdStepHalf(any(o.State).(map[*gotorch.Tensor[gotorch.BFloat16]]sgdState[gotorch.BFloat16]), tp, g)
	case *gotorch.Tensor[float32]:
		// 设备驻留参数走 GPU 分发：vanilla / momentum（dampening=0），
		// 含 wd 缩放与 nesterov 修正（均为一般逐元素规则）。
		// maximize 无设备路径，显式 panic（无 CPU 回落）。
		if tp.Impl.Dev != nil {
			// dampening≠0/maximize 无设备路径：显式 panic，绝不静默错值
			if g.Maximize || g.Dampening != 0 {
				panic("optim: gpu sgd does not support maximize or dampening")
			}
			if gotorch.GPUHook == nil || gotorch.GPUHook.SGDStep == nil {
				panic("optim: device-resident param requires the gotorch/gpu package (GPUHook unregistered)")
			}
			var buf *gotorch.Tensor[float32]
			if g.Momentum != 0 {
				stm := any(o.State).(map[*gotorch.Tensor[float32]]sgdState[float32])
				st := stm[tp]
				if st.MomentumBuffer == nil {
					z, err := gotorch.GPUHook.ZerosResident(tp.Shape())
					if err != nil {
						panic("optim: gpu sgd state: " + err.Error())
					}
					st.MomentumBuffer = z
					stm[tp] = st
				}
				buf = st.MomentumBuffer
			}
			if _, err := gotorch.GPUHook.SGDStep(tp, buf, g.LR, g.Momentum, g.WeightDecay, g.Nesterov, o.gradScale); err != nil {
				panic("optim: gpu sgd step: " + err.Error())
			}
			return
		}
		sgdStepReal(any(o.State).(map[*gotorch.Tensor[float32]]sgdState[float32]), tp, g)
	case *gotorch.Tensor[float64]:
		sgdStepReal(any(o.State).(map[*gotorch.Tensor[float64]]sgdState[float64]), tp, g)
	default:
		panic("optim: unsupported param storage type")
	}
}

// sgdStepReal is the float32/float64 storage kernel (moved verbatim from the
// former stepParam body; operators on T keep the pre-half bit behavior).
// stepParam applies one _single_tensor_sgd update to p. Params without a grad
// are skipped (p.grad is None filters them out, sgd.py:91).
func sgdStepReal[T realFloat](stm map[*gotorch.Tensor[T]]sgdState[T], p *gotorch.Tensor[T], g Hyper) {
	grad := p.Grad()
	if grad == nil {
		return
	}
	param := p.Data()
	n := len(param)
	// g_t = grad, then maximize (sgd.py:346) and weight decay (sgd.py:348-357).
	// Copied so the stored .grad is left untouched.
	gr := make([]T, n)
	copy(gr, grad.Data())
	if g.Maximize {
		for i := range gr {
			gr[i] = -gr[i]
		}
	}
	if g.WeightDecay != 0 {
		wd := T(g.WeightDecay)
		for i := range gr {
			gr[i] += wd * param[i]
		}
	}
	if g.Momentum != 0 {
		st := stm[p]
		if st.MomentumBuffer == nil {
			// Lazy first step: the buffer starts as g_t and is not dampened
			// (sgd.py:362-364).
			buf := make([]T, n)
			copy(buf, gr)
			st.MomentumBuffer = mustTensor(buf, p.Shape())
		} else {
			// buf = momentum*buf + (1-dampening)*g_t (sgd.py:366).
			buf := st.MomentumBuffer.Data()
			m := T(g.Momentum)
			inv := T(1 - g.Dampening)
			for i := range buf {
				buf[i] = buf[i]*m + gr[i]*inv
			}
		}
		stm[p] = st
		buf := st.MomentumBuffer.Data()
		if g.Nesterov {
			m := T(g.Momentum)
			for i := range gr {
				gr[i] += m * buf[i] // g_t + momentum*buf (sgd.py:369)
			}
		} else {
			copy(gr, buf) // without Nesterov the buffer is the update (sgd.py:371)
		}
	}
	lr := T(g.LR)
	for i := range param {
		param[i] -= lr * gr[i] // p -= lr*g_t (sgd.py:381)
	}
}

// scaleGrad multiplies a host grad tensor in place by s (torch clip_grad
// 的 .grad 缩放；half 梯度无该内核，显式红线)。
func scaleGrad[T numFloat](g *gotorch.Tensor[T], s float64) error {
	switch tp := any(g).(type) {
	case *gotorch.Tensor[float32]:
		_, err := gotorch.MulSInplace(tp, float32(s))
		return err
	case *gotorch.Tensor[float64]:
		_, err := gotorch.MulSInplace(tp, s)
		return err
	default:
		return fmt.Errorf("optim: grad pre-scale unsupported for %T", g)
	}
}
