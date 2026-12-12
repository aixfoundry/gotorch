package optim

// optimizer_half.go：half 参数（Float16/BFloat16）步进内核。
//
// 计算形态以真 torch 2.4.0 CPU 探针逐位钉值（52 case = 11 优化器 ×
// {f16, bf16} × 多超参态 × 3 步演化，模型 mismatch=0）：
//   - 逐 op 语义 = f32 域计算 + RNE 编码回写存储位；其中 add/add_ 带 alpha
//     时 α 先落存储位、乘积 α·t 再落存储位、和再落存储位（双舍入，D2）；
//     lerp_ 为 FMA 单舍入（fma(w, end-start, start)，f32 入参在 f64 精确）；
//     addcmul_/addcdiv_ 为 (v·t1)·t2 / (v·t1)/t2 的 f32 链单舍入；
//     mul_/div_/sub/sqrt_ 单舍入；maximum/sign/abs/neg/clamp 在解码值上精确。
//   - 状态张量（momentum_buffer/exp_avg/exp_avg_sq/sum/square_avg/grad_avg/
//     acc_delta/exp_inf/ax/prev/step_size）跟参数 dtype；标量状态
//     step/mu_product/eta/mu 为 f32（ASGD eta/mu 与 NAdam mu_product 每步
//     f32 舍入）；rprop step_size 初值 = lr（落存储位）。
//   - 调度标量（bias correction、clr、mu、rho_t、new_eta）按 python double
//     计算，逐个使用处再转 f32（进入 add_/masked 写时落存储位）。
// 实践口径：torch half 优化器是逐 op 混合形态（f32 算术、half 存储），
// 本实现与之位级对齐；f32/f64 路径不经此文件（位级零变化）。

import (
	"math"

	"github.com/aixfoundry/gotorch"
)

// decF32 widens a half storage value to float32 (exact).
func decF32[T halfLike](v T) float32 {
	switch x := any(v).(type) {
	case gotorch.Float16:
		return x.Float32()
	default:
		return any(v).(gotorch.BFloat16).Float32()
	}
}

// encF32 narrows float32 to the half storage flavor with RNE.
func encF32[T halfLike](f float32) T {
	var z T
	switch any(z).(type) {
	case gotorch.Float16:
		return any(gotorch.F16(f)).(T)
	default:
		return any(gotorch.BF16(f)).(T)
	}
}

// halfStoredScalar narrows a hyperparameter scalar through the storage flavor
// (torch 把进入 add_/masked 写的标量先 cast 到存储 dtype)。
func halfStoredScalar[T halfLike](s float64) float32 {
	return decF32(encF32[T](float32(s)))
}

// halfAddScaled applies dst[i] += α·src[i] in the torch add_/add alpha form:
// α → storage, product → storage, sum → storage (per-op double rounding).
func halfAddScaled[T halfLike](dst, src []T, a float64) {
	af := halfStoredScalar[T](a)
	for i := range dst {
		prod := decF32(encF32[T](af * decF32(src[i]))) // 积 → 存储位
		dst[i] = encF32[T](decF32(dst[i]) + prod)      // 和 → 存储位
	}
}

// halfMulScalar applies dst[i] *= s in the torch mul_ scalar form (single
// f32 rounding per op).
func halfMulScalar[T halfLike](dst []T, s float64) {
	sf := float32(s)
	for i := range dst {
		dst[i] = encF32[T](decF32(dst[i]) * sf)
	}
}

// halfLerpFMA applies dst[i] += w·(end[i]-dst[i]) in the torch lerp_ form:
// FMA single rounding.
func halfLerpFMA[T halfLike](dst, end []T, w float64) {
	wf := float32(w)
	for i := range dst {
		s, e := decF32(dst[i]), decF32(end[i])
		dst[i] = encF32[T](float32(math.FMA(float64(wf), float64(e)-float64(s), float64(s))))
	}
}

// halfAddcmul applies dst[i] += v·t1[i]·t2[i] in the torch addcmul_ form:
// ((v·t1)·t2) f32 chain, single storage rounding.
func halfAddcmul[T halfLike](dst, t1, t2 []T, v float64) {
	vf := float32(v)
	for i := range dst {
		dst[i] = encF32[T](decF32(dst[i]) + (vf*decF32(t1[i]))*decF32(t2[i]))
	}
}

// halfSqrtAt returns √src[i] with a single f32 rounding (torch sqrt op).
func halfSqrtAt[T halfLike](src []T, i int) T {
	return encF32[T](float32(math.Sqrt(float64(decF32(src[i])))))
}

// halfAddScalar applies dst[i] += s with the scalar first stored to the half
// flavor (torch add_ scalar path；α=1 时乘积步精确退化).
func halfAddScalar[T halfLike](dst []T, s float64) {
	sf := halfStoredScalar[T](s)
	for i := range dst {
		dst[i] = encF32[T](decF32(dst[i]) + sf)
	}
}

// halfNegate applies dst[i] = -dst[i] (exact under RNE).
func halfNegate[T halfLike](dst []T) {
	for i := range dst {
		dst[i] = encF32[T](-decF32(dst[i]))
	}
}

// halfGradFor returns the (maximize/wd-adjusted) working gradient in the
// torch op form shared by every optimizer: grad = ±grad; then (coupled wd)
// grad = grad.add(param, alpha=wd)（out-of-place，D2）。decoupledWD 时跳过
// coupled 项（AdamW/NAdam/RAdam 的 decoupled 形态走 param.mul_）。
func halfGradFor[T halfLike](p *gotorch.Tensor[T], g Hyper, decoupledWD bool) []T {
	gr := make([]T, len(p.Data()))
	copy(gr, p.Grad().Data())
	if g.Maximize {
		halfNegate(gr)
	}
	if g.WeightDecay != 0 && !decoupledWD {
		halfAddScaled(gr, p.Data(), g.WeightDecay)
	}
	return gr
}

// ---------- SGD ----------

func sgdStepHalf[T halfLike](st map[*gotorch.Tensor[T]]sgdState[T], p *gotorch.Tensor[T], g Hyper) {
	param := p.Data()
	gr := halfGradFor(p, g, false)
	if g.Momentum != 0 {
		s := st[p]
		if s.MomentumBuffer == nil {
			// buf = grad.clone()（首步，逐位复制）(sgd.py:362-364)。
			buf := make([]T, len(gr))
			copy(buf, gr)
			s.MomentumBuffer = mustTensor(buf, p.Shape())
		} else {
			// buf.mul_(momentum).add_(grad, alpha=1-dampening) (sgd.py:366)。
			buf := s.MomentumBuffer.Data()
			halfMulScalar(buf, g.Momentum)
			halfAddScaled(buf, gr, 1-g.Dampening)
		}
		st[p] = s
		if g.Nesterov {
			// grad = grad.add(buf, alpha=momentum)（out-of-place，D2）。
			halfAddScaled(gr, s.MomentumBuffer.Data(), g.Momentum)
		} else {
			copy(gr, s.MomentumBuffer.Data())
		}
	}
	halfAddScaled(param, gr, -g.LR) // param.add_(grad, alpha=-lr) (sgd.py:381)
}

// ---------- Adam / AdamW ----------

func adamStepHalf[T halfLike](st map[*gotorch.Tensor[T]]adamState[T], p *gotorch.Tensor[T], g Hyper, decoupled bool) {
	param := p.Data()
	as := st[p]
	as.Step++ // step_t += 1 (adam.py:415)
	if as.ExpAvg == nil {
		as.ExpAvg, as.ExpAvgSq = zerosLike[T](p), zerosLike[T](p)
		if g.Amsgrad {
			as.MaxExpAvgSq = zerosLike[T](p)
		}
	}
	st[p] = as
	gr := halfGradFor(p, g, decoupled)
	if decoupled {
		// AdamW: param.mul_(1 - lr*weight_decay)（无条件，单舍入）。
		halfMulScalar(param, 1-g.LR*g.WeightDecay)
	}
	mom, sq := as.ExpAvg.Data(), as.ExpAvgSq.Data()
	// exp_avg.lerp_(grad, 1-beta1)：FMA 单舍入；
	// exp_avg_sq.mul_(beta2).addcmul_(grad, grad, value=1-beta2)。
	halfLerpFMA(mom, gr, 1-g.Betas[0])
	halfMulScalar(sq, g.Betas[1])
	halfAddcmul(sq, gr, gr, 1-g.Betas[1])
	// bias corrections（python double）；denom = (v.sqrt()/bcs2).add_(eps)。
	bc1 := 1 - math.Pow(g.Betas[0], float64(as.Step))
	bcs2 := float32(math.Sqrt(1 - math.Pow(g.Betas[1], float64(as.Step))))
	stepSize := float32(g.LR / bc1)
	epsS := halfStoredScalar[T](g.Eps)
	var maxSq []T
	if g.Amsgrad {
		maxSq = as.MaxExpAvgSq.Data()
	}
	for i := range param {
		v := sq[i]
		if g.Amsgrad {
			// torch.maximum(max_exp_avg_sq, exp_avg_sq, out=…)（解码值精确）。
			if decF32(sq[i]) > decF32(maxSq[i]) {
				maxSq[i] = sq[i]
			}
			v = maxSq[i]
		}
		d := encF32[T](float32(math.Sqrt(float64(decF32(v))))) // sqrt 落存储位
		d = encF32[T](decF32(d) / bcs2)                        // div_ 单舍入
		d = encF32[T](decF32(d) + epsS)                        // add_ 标量
		// param.addcdiv_(exp_avg, denom, value=-step_size)：((v·t1)/t2) f32 链单舍入。
		param[i] = encF32[T](decF32(param[i]) + (-stepSize*decF32(mom[i]))/decF32(d))
	}
}

// ---------- Adagrad ----------

func adagradStepHalf[T halfLike](st map[*gotorch.Tensor[T]]adagradState[T], p *gotorch.Tensor[T], g Hyper) {
	param := p.Data()
	s := st[p]
	if s.Sum == nil {
		// state["sum"] = full_like(p, initial_accumulator_value)（落存储位）。
		sum, err := gotorch.Full[T](encF32[T](float32(g.InitialAccum)), p.Shape()...)
		if err != nil {
			panic("optim: " + err.Error())
		}
		s.Sum = sum
	}
	s.Step++ // step_t += 1
	st[p] = s
	gr := halfGradFor(p, g, false)
	// clr = lr / (1 + (step-1)*lr_decay)（python double → f32）。
	clr := float32(g.LR / (1 + float64(s.Step-1)*g.LRDecay))
	sum := s.Sum.Data()
	epsS := halfStoredScalar[T](g.Eps)
	for i := range param {
		// state_sum.addcmul_(grad, grad, value=1)（单舍入）。
		halfAddcmulAt(sum, gr, gr, i, 1)
		// std = state_sum.sqrt().add_(eps)（各落存储位）。
		std := halfSqrtAt(sum, i)
		std = encF32[T](decF32(std) + epsS)
		// param.addcdiv_(grad, std, value=-clr)（f32 链单舍入）。
		param[i] = encF32[T](decF32(param[i]) + (-clr*decF32(gr[i]))/decF32(std))
	}
}

// halfAddcmulAt is halfAddcmul at a single index.
func halfAddcmulAt[T halfLike](dst, t1, t2 []T, i int, v float64) {
	dst[i] = encF32[T](decF32(dst[i]) + (float32(v)*decF32(t1[i]))*decF32(t2[i]))
}

// ---------- RMSProp ----------

func rmspropStepHalf[T halfLike](st map[*gotorch.Tensor[T]]rmspropState[T], p *gotorch.Tensor[T], g Hyper) {
	param := p.Data()
	s := st[p]
	if s.SquareAvg == nil {
		s.SquareAvg = zerosLike[T](p)
		if g.Momentum > 0 {
			s.MomentumBuffer = zerosLike[T](p)
		}
		if g.Centered {
			s.GradAvg = zerosLike[T](p)
		}
	}
	s.Step++ // rmsprop.py:306
	st[p] = s
	gr := halfGradFor(p, g, false)
	sq := s.SquareAvg.Data()
	// square_avg.mul_(alpha).addcmul_(grad, grad, value=1-alpha)。
	halfMulScalar(sq, g.Alpha)
	halfAddcmul(sq, gr, gr, 1-g.Alpha)
	var ga []T
	if g.Centered {
		// grad_avg.lerp_(grad, 1-alpha)（FMA 单舍入）。
		ga = s.GradAvg.Data()
		halfLerpFMA(ga, gr, 1-g.Alpha)
	}
	epsS := halfStoredScalar[T](g.Eps)
	avgAt := func(i int) T {
		// avg = (square_avg [- grad_avg²]).sqrt().add_(eps)。
		var v T
		if g.Centered {
			pd := encF32[T](float32(-1) * decF32(ga[i])) // v·t1（v=-1）
			v = encF32[T](decF32(sq[i]) + decF32(pd)*decF32(ga[i]))
		} else {
			v = sq[i]
		}
		v = halfSqrtAt([]T{v}, 0)
		return encF32[T](decF32(v) + epsS)
	}
	if g.Momentum > 0 {
		buf := s.MomentumBuffer.Data()
		for i := range param {
			// buf.mul_(momentum).addcdiv_(grad, avg)（value=1）。
			buf[i] = encF32[T](decF32(buf[i]) * float32(g.Momentum))
			buf[i] = encF32[T](decF32(buf[i]) + decF32(gr[i])/decF32(avgAt(i))) // value=1: v·t1=t1
			// param.add_(buf, alpha=-lr)（D2）。
			prod := decF32(encF32[T](halfStoredScalar[T](-g.LR) * decF32(buf[i])))
			param[i] = encF32[T](decF32(param[i]) + prod)
		}
		return
	}
	for i := range param {
		// param.addcdiv_(grad, avg, value=-lr)（f32 链单舍入）。
		param[i] = encF32[T](decF32(param[i]) + (-float32(g.LR)*decF32(gr[i]))/decF32(avgAt(i)))
	}
}

// ---------- Adadelta ----------

func adadeltaStepHalf[T halfLike](st map[*gotorch.Tensor[T]]adadeltaState[T], p *gotorch.Tensor[T], g Hyper) {
	param := p.Data()
	s := st[p]
	if s.SquareAvg == nil {
		s.SquareAvg = zerosLike[T](p)
		s.AccDelta = zerosLike[T](p)
	}
	s.Step++ // adadelta.py:282
	st[p] = s
	gr := halfGradFor(p, g, false)
	rho := float32(g.Rho)
	sq, acc := s.SquareAvg.Data(), s.AccDelta.Data()
	// square_avg.mul_(rho).addcmul_(grad, grad, value=1-rho)。
	halfMulScalar(sq, g.Rho)
	halfAddcmul(sq, gr, gr, 1-g.Rho)
	epsS := halfStoredScalar[T](g.Eps)
	for i := range param {
		// std = square_avg.add(eps).sqrt_()；delta = acc_delta.add(eps).sqrt_()。
		std := encF32[T](decF32(sq[i]) + epsS)
		std = halfSqrtAt([]T{std}, 0)
		delta := encF32[T](decF32(acc[i]) + epsS)
		delta = halfSqrtAt([]T{delta}, 0)
		// delta.div_(std).mul_(grad)。
		delta = encF32[T](decF32(delta) / decF32(std))
		delta = encF32[T](decF32(delta) * decF32(gr[i]))
		// acc_delta.mul_(rho)（落存储位）.addcmul_(delta, delta, value=1-rho)（单舍入）。
		acc[i] = encF32[T](decF32(acc[i]) * rho)
		dd := decF32(delta)
		acc[i] = encF32[T](decF32(acc[i]) + (float32(1-g.Rho)*dd)*dd)
		// param.add_(delta, alpha=-lr)（D2）。
		halfAddScaled(param[i:i+1], []T{delta}, -g.LR)
	}
}

// ---------- Adamax ----------

func adamaxStepHalf[T halfLike](st map[*gotorch.Tensor[T]]adamaxState[T], p *gotorch.Tensor[T], g Hyper) {
	param := p.Data()
	s := st[p]
	s.Step++ // step_t += 1 (adamax.py:264)
	if s.ExpAvg == nil {
		s.ExpAvg = zerosLike[T](p)
		s.ExpInf = zerosLike[T](p)
	}
	st[p] = s
	gr := halfGradFor(p, g, false)
	mom, inf := s.ExpAvg.Data(), s.ExpInf.Data()
	// exp_avg.lerp_(grad, 1-beta1)（FMA 单舍入）。
	halfLerpFMA(mom, gr, 1-g.Betas[0])
	b2f := float32(g.Betas[1])
	epsS := halfStoredScalar[T](g.Eps)
	for i := range inf {
		// exp_inf.mul_(beta2)（单舍入）；|grad|.add_(eps)（标量落存储位）；
		// maximum（解码值精确）(adamax.py:280-283)。
		t1 := encF32[T](decF32(inf[i]) * b2f)
		t2 := encF32[T](float32(math.Abs(float64(decF32(gr[i])))))
		t2 = encF32[T](decF32(t2) + epsS)
		if decF32(t1) >= decF32(t2) {
			inf[i] = t1
		} else {
			inf[i] = t2
		}
	}
	// clr = lr / (1-beta1^step)（python double → f32）。
	bc := 1 - math.Pow(g.Betas[0], float64(s.Step))
	clr := float32(g.LR / bc)
	for i := range param {
		// param.addcdiv_(exp_avg, exp_inf, value=-clr)（f32 链单舍入）。
		param[i] = encF32[T](decF32(param[i]) + (-clr*decF32(mom[i]))/decF32(inf[i]))
	}
}

// ---------- ASGD ----------

func asgdStepHalf[T halfLike](st map[*gotorch.Tensor[T]]asgdState[T], p *gotorch.Tensor[T], g Hyper) {
	param := p.Data()
	s := st[p]
	if s.Ax == nil {
		// eta = lr, mu = 1, ax = 0（eta/mu 是 f32 标量张量）(asgd.py:105-122)。
		s.Eta = g.LR
		s.Mu = 1
		s.Ax = zerosLike[T](p)
	}
	s.Step++ // step_t += 1
	st[p] = s
	gr := halfGradFor(p, g, false)
	// eta_value / mu_value = 标量张量读回（f32 精度）。
	etaV := float64(float32(s.Eta))
	muV := float64(float32(s.Mu))
	// param.mul_(1 - lambd*eta_value)（单舍入标量）。
	halfMulScalar(param, 1-g.Lambd*etaV)
	// param.add_(grad, alpha=-eta_value)（D2）。
	halfAddScaled(param, gr, -etaV)
	// ax.add_(param.sub(ax).mul_(mu))：sub 单舍入、mul 单舍入、add 单舍入。
	ax := s.Ax.Data()
	for i := range ax {
		t := encF32[T](decF32(param[i]) - decF32(ax[i]))
		t = encF32[T](decF32(t) * float32(muV))
		ax[i] = encF32[T](decF32(ax[i]) + decF32(t))
	}
	// eta/mu 调度（python double → f32 标量张量 copy_）。
	s.Eta = float64(float32(g.LR / math.Pow(1+g.Lambd*g.LR*float64(s.Step), g.Alpha)))
	s.Mu = float64(float32(1 / math.Max(1, float64(s.Step)-g.T0)))
	st[p] = s
}

// ---------- NAdam ----------

func nadamStepHalf[T halfLike](st map[*gotorch.Tensor[T]]nadamState[T], p *gotorch.Tensor[T], g Hyper) {
	param := p.Data()
	s := st[p]
	s.Step++ // step_t += 1
	if s.ExpAvg == nil {
		s.ExpAvg = zerosLike[T](p)
		s.ExpAvgSq = zerosLike[T](p)
		s.MuProduct = 1
	}
	st[p] = s
	gr := halfGradFor(p, g, g.DecoupledWD)
	if g.WeightDecay != 0 && g.DecoupledWD {
		// p.mul_(1 - lr*wd)（单舍入）。
		halfMulScalar(param, 1-g.LR*g.WeightDecay)
	}
	b2f := float32(g.Betas[1])
	step := float64(s.Step)
	// mu / mu_next / mu_product（mu_product 为 f32 标量张量，每步 f32 舍入）。
	mu := g.Betas[0] * (1.0 - 0.5*math.Pow(0.96, step*g.MomentumDecay))
	muNext := g.Betas[0] * (1.0 - 0.5*math.Pow(0.96, (step+1)*g.MomentumDecay))
	s.MuProduct = float64(float32(s.MuProduct) * float32(mu))
	st[p] = s
	mom, sq := s.ExpAvg.Data(), s.ExpAvgSq.Data()
	for i := range param {
		// exp_avg.lerp_(grad, 1-beta1)（FMA）；exp_avg_sq 更新。
		halfLerpFMAAt(mom, gr, i, 1-g.Betas[0])
		sq[i] = encF32[T](decF32(sq[i]) * b2f)
		halfAddcmulAt(sq, gr, gr, i, 1-g.Betas[1])
	}
	// denom = exp_avg_sq.div(bc2).sqrt().add_(eps)（先除后根，各落存储位）。
	bc2 := 1 - math.Pow(g.Betas[1], step)
	bc2f := float32(bc2)
	epsS := halfStoredScalar[T](g.Eps)
	// v1（python double → f32）；v2 按 numpy 标量 f32 语义（分子分母先各自 f32 再除）。
	v1 := float32(-g.LR * (1 - mu) / (1 - s.MuProduct))
	den2 := float32(1 - float64(float32(s.MuProduct))*float64(float32(muNext)))
	v2 := float32(-g.LR*muNext) / den2
	for i := range param {
		d := encF32[T](decF32(sq[i]) / bc2f)
		d = halfSqrtAt([]T{d}, 0)
		d = encF32[T](decF32(d) + epsS)
		// param.addcdiv_(grad, denom, value=v1)；param.addcdiv_(exp_avg, denom, value=v2)。
		param[i] = encF32[T](decF32(param[i]) + (v1*decF32(gr[i]))/decF32(d))
		param[i] = encF32[T](decF32(param[i]) + (v2*decF32(mom[i]))/decF32(d))
	}
}

// halfLerpFMAAt is halfLerpFMA at a single index.
func halfLerpFMAAt[T halfLike](dst, end []T, i int, w float64) {
	s, e := decF32(dst[i]), decF32(end[i])
	dst[i] = encF32[T](float32(math.FMA(float64(float32(w)), float64(e)-float64(s), float64(s))))
}

// ---------- RAdam ----------

func radamStepHalf[T halfLike](st map[*gotorch.Tensor[T]]radamState[T], p *gotorch.Tensor[T], g Hyper) {
	param := p.Data()
	s := st[p]
	s.Step++ // step_t += 1
	if s.ExpAvg == nil {
		s.ExpAvg = zerosLike[T](p)
		s.ExpAvgSq = zerosLike[T](p)
	}
	st[p] = s
	gr := halfGradFor(p, g, g.DecoupledWD)
	if g.WeightDecay != 0 && g.DecoupledWD {
		halfMulScalar(param, 1-g.LR*g.WeightDecay)
	}
	b2f := float32(g.Betas[1])
	step := float64(s.Step)
	mom, sq := s.ExpAvg.Data(), s.ExpAvgSq.Data()
	for i := range param {
		halfLerpFMAAt(mom, gr, i, 1-g.Betas[0])
		sq[i] = encF32[T](decF32(sq[i]) * b2f)
		halfAddcmulAt(sq, gr, gr, i, 1-g.Betas[1])
	}
	// bias_corrected_exp_avg = exp_avg / bc1（div 标量单舍入）。
	bc1 := 1 - math.Pow(g.Betas[0], step)
	bc2 := 1 - math.Pow(g.Betas[1], step)
	bc1f := float32(bc1)
	epsS := halfStoredScalar[T](g.Eps)
	// rho_inf / rho_t（python double 阈值比较）。
	rhoInf := 2/(1-g.Betas[1]) - 1
	rhoT := rhoInf - 2*step*math.Pow(g.Betas[1], step)/bc2
	rect := float32(math.Sqrt((rhoT - 4) * (rhoT - 2) * rhoInf /
		((rhoInf - 4) * (rhoInf - 2) * rhoT)))
	bcsF := float32(math.Sqrt(bc2))
	for i := range param {
		bcea := encF32[T](decF32(mom[i]) / bc1f)
		if rhoT > 5.0 {
			// adaptive_lr = bc2^0.5 / (exp_avg_sq.sqrt().add_(eps))。
			sqs := halfSqrtAt(sq, i)
			sqs = encF32[T](decF32(sqs) + epsS)
			alr := encF32[T](bcsF / decF32(sqs))
			// update = bcea * lr * alr * rect（逐乘单舍入）。
			t := encF32[T](float32(g.LR) * decF32(bcea))
			t = encF32[T](decF32(t) * decF32(alr))
			t = encF32[T](decF32(t) * rect)
			// param.add_(update, alpha=-1)（α=-1 退化单舍入）。
			param[i] = encF32[T](decF32(param[i]) - decF32(t))
		} else {
			// param.add_(bias_corrected_exp_avg, alpha=-lr)（D2）。
			halfAddScaled(param[i:i+1], []T{bcea}, -g.LR)
		}
	}
}

// ---------- Rprop ----------

func rpropStepHalf[T halfLike](st map[*gotorch.Tensor[T]]rpropState[T], p *gotorch.Tensor[T], g Hyper) {
	param := p.Data()
	s := st[p]
	if s.Prev == nil {
		s.Prev = zerosLike[T](p)
		// state["step_size"] = full_like(grad, lr)（初值 = lr，落存储位）。
		full := make([]T, len(param))
		v := encF32[T](float32(g.LR))
		for i := range full {
			full[i] = v
		}
		s.StepSize = mustTensor(full, p.Shape())
	}
	s.Step++ // step += 1
	st[p] = s
	gr := make([]T, len(param))
	copy(gr, p.Grad().Data())
	if g.Maximize {
		halfNegate(gr)
	}
	prev := s.Prev.Data()
	ss := s.StepSize.Data()
	// etas / step_sizes 落存储位（masked 标量写）；clamp 边界 f32（不落存储位）。
	em := decF32(encF32[T](float32(g.Etas[0])))
	ep := decF32(encF32[T](float32(g.Etas[1])))
	smin := float32(g.StepSizes[0])
	smax := float32(g.StepSizes[1])
	for i := range gr {
		// sign = sign(grad.mul(prev))：乘积先落存储位再取符号。
		prod := decF32(encF32[T](decF32(gr[i]) * decF32(prev[i])))
		var f float32
		switch {
		case prod > 0:
			f = ep
		case prod < 0:
			f = em
		default:
			f = 1
		}
		// step_size.mul_(sign).clamp_(min, max)（乘积落存储位；边界 f32）。
		x := decF32(encF32[T](decF32(ss[i]) * f))
		if x < smin {
			x = smin
		} else if x > smax {
			x = smax
		}
		ss[i] = encF32[T](x)
		if f == em { // grad[sign == etaminus] = 0
			gr[i] = encF32[T](0)
		}
		// param.addcmul_(grad.sign(), step_size, value=-1)（单舍入）。
		sg := signF32(decF32(gr[i]))
		param[i] = encF32[T](decF32(param[i]) + (-decF32(encF32[T](sg)))*decF32(ss[i]))
		prev[i] = gr[i] // prev.copy_(grad)
	}
}

// signF32 returns ±1/0 for a decoded value (torch sign 精确).
func signF32(v float32) float32 {
	switch {
	case v > 0:
		return 1
	case v < 0:
		return -1
	default:
		return 0
	}
}
