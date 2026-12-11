package gotorch

import (
	"fmt"
	"math"
)

// backward_loss.go (W84): 显式 backward 公式算子根包函数态 — torch 的
// *_backward aten 原语（给定上游梯度种子，直接返回输入梯度，不建图）。
// 全部数值对照 torch 2.12.1 autograd.grad 探针钉值（值内嵌测试文件）。
//
// reduction 语义（探针钉）：mean 种子 = grad/N（BCE/Huber/SmoothL1/MSE/
// SoftMargin/MultiMargin 为元素总数 N；MultilabelMargin/NLL 为批大小或
// totalWeight）；sum = grad；none = 逐元素 grad。ignoreIndex 槽位零。

// lossSeedAndCount resolves the per-element seed of a reduced grad_output:
// mean → grad[0]/count, sum → grad[0], none → grad[i] 逐元素（count=1 占位）。
// 返回 (perElementSeed, perElementGrad)。
func lossSeed[T DType](g *Tensor[T], count int, reduction Reduction) (func(i int) float64, error) {
	gf := logicalFloats(g)
	switch reduction {
	case ReduceMean:
		if count <= 0 {
			return nil, fmt.Errorf("%w: mean reduction over %d elements", ErrShapeMismatch, count)
		}
		seed := gf[0] / float64(count)
		return func(int) float64 { return seed }, nil
	case ReduceSum:
		seed := gf[0]
		return func(int) float64 { return seed }, nil
	default:
		return func(i int) float64 { return gf[i] }, nil
	}
}

// BinaryCrossEntropyBackward computes d/dx of −[y·log x + (1−y)·log(1−x)]
// (aten::binary_cross_entropy_backward): per element seed·w_i·(x−y)/
// max(x(1−x), eps)；mean 种子 = grad/numel（探针：÷N 不含 Σw）。weight 可空。
func BinaryCrossEntropyBackward[T DType](grad, self, target, weight *Tensor[T], reduction Reduction) (*Tensor[T], error) {
	if !shapeEq(self.Impl.Sizes, target.Impl.Sizes) {
		return nil, fmt.Errorf("%w: bce backward %v vs target %v", ErrShapeMismatch, self.Impl.Sizes, target.Impl.Sizes)
	}
	if weight != nil && !shapeEq(weight.Impl.Sizes, self.Impl.Sizes) {
		return nil, fmt.Errorf("%w: bce backward weight %v vs %v", ErrShapeMismatch, weight.Impl.Sizes, self.Impl.Sizes)
	}
	n := self.Impl.Numel
	seedOf, err := lossSeed(grad, n, reduction)
	if err != nil {
		return nil, err
	}
	xf := logicalFloats(self)
	tf := logicalFloats(target)
	var wf []float64
	if weight != nil {
		wf = logicalFloats(weight)
	}
	gx := make([]float64, n)
	for i := range n {
		x, y := xf[i], tf[i]
		v := seedOf(i) * (x - y) / math.Max(x*(1-x), 1e-12)
		if wf != nil {
			v *= wf[i]
		}
		gx[i] = v
	}
	return tensorFrom(floatsAsT[T](gx), self.Impl.Sizes)
}

// MseLossBackward computes d/dx of (x−y)² (aten::mse_loss_backward):
// per element 2·seed·(x−y)；mean 种子 = grad/numel.
func MseLossBackward[T DType](grad, self, target *Tensor[T], reduction Reduction) (*Tensor[T], error) {
	if !shapeEq(self.Impl.Sizes, target.Impl.Sizes) {
		return nil, fmt.Errorf("%w: mse backward %v vs target %v", ErrShapeMismatch, self.Impl.Sizes, target.Impl.Sizes)
	}
	n := self.Impl.Numel
	seedOf, err := lossSeed(grad, n, reduction)
	if err != nil {
		return nil, err
	}
	xf := logicalFloats(self)
	tf := logicalFloats(target)
	gx := make([]float64, n)
	for i := range n {
		gx[i] = 2 * seedOf(i) * (xf[i] - tf[i])
	}
	return tensorFrom(floatsAsT[T](gx), self.Impl.Sizes)
}

// HuberLossBackward computes d/dx of huber(input, target, delta)
// (aten::huber_loss_backward): |d| ≤ delta → seed·d，否则 seed·delta·sign(d).
func HuberLossBackward[T DType](grad, self, target *Tensor[T], delta float64, reduction Reduction) (*Tensor[T], error) {
	return huberSmoothL1Backward("huber backward", grad, self, target, delta, reduction, false)
}

// SmoothL1LossBackward computes d/dx of smooth_l1(input, target, beta)
// (aten::smooth_l1_loss_backward): |d| < beta → seed·d/beta，beta=0 或
// |d| ≥ beta → seed·sign(d)（|d|=beta 处 torch 给 sign(d) — 探针钉）.
func SmoothL1LossBackward[T DType](grad, self, target *Tensor[T], beta float64, reduction Reduction) (*Tensor[T], error) {
	if _, isF16 := any(*new(T)).(Float16); isF16 {
		// torch CPU 拒绝 f16 smooth_l1 backward（"smooth_l1_backward_cpu_out"
		// not implemented for Half，2.4.0 探针）——parity 回绝；与 record 路径一致。
		return nil, fmt.Errorf("gotorch: smooth_l1_backward_cpu_out not implemented for Half (torch CPU parity)")
	}
	return huberSmoothL1Backward("smooth l1 backward", grad, self, target, beta, reduction, true)
}

// huberSmoothL1Backward is the shared kernel: Huber 在 |d| ≤ delta 二次
// （含等号），SmoothL1 严格 < beta；边界处 Huber 取二次支、SmoothL1 取符号
// 支（torch 探针 |d| = beta 值钉位一致）。
func huberSmoothL1Backward[T DType](name string, grad, self, target *Tensor[T], delta float64, reduction Reduction, smoothL1 bool) (*Tensor[T], error) {
	if !shapeEq(self.Impl.Sizes, target.Impl.Sizes) {
		return nil, fmt.Errorf("%w: %s %v vs target %v", ErrShapeMismatch, name, self.Impl.Sizes, target.Impl.Sizes)
	}
	n := self.Impl.Numel
	seedOf, err := lossSeed(grad, n, reduction)
	if err != nil {
		return nil, err
	}
	xf := logicalFloats(self)
	tf := logicalFloats(target)
	if isHalfT[T]() && !smoothL1 {
		// huber half backward：where(|d|<δ, enc(d), enc(sign·δ))·seed per-op
		// 编码（2.4.0 探针逐位）；mean 末尾 f32 ÷n——与 record 路径同链。
		gx := make([]T, n)
		for i := range gx {
			dx := float32(xf[i] - tf[i])
			var b float32
			if float32(math.Abs(float64(dx))) < float32(delta) {
				b = dx
			} else if dx < 0 {
				b = -float32(delta)
			} else {
				b = float32(delta)
			}
			t1 := fromFloat64[T](float64(float32(seedOf(i)) * b))
			if reduction == ReduceMean {
				gx[i] = fromFloat64[T](float64(float32(asFloat64(t1)) / float32(n)))
			} else {
				gx[i] = t1
			}
		}
		return tensorFrom(gx, self.Impl.Sizes)
	}
	gx := make([]float64, n)
	for i := range n {
		d := xf[i] - tf[i]
		ad := math.Abs(d)
		var v float64
		switch {
		case smoothL1 && delta == 0:
			v = signOfF(ad, d)
		case smoothL1 && ad < delta:
			v = d / delta
		case !smoothL1 && ad <= delta:
			v = d
		default:
			v = delta * signOfF(ad, d)
		}
		gx[i] = seedOf(i) * v
	}
	return tensorFrom(floatsAsT[T](gx), self.Impl.Sizes)
}

// signOfF returns ±1 for nonzero magnitude (0 at 0, torch 探针 d=0 → 0).
func signOfF(ad, d float64) float64 {
	if d > 0 {
		return 1
	}
	if d < 0 {
		return -1
	}
	return 0
}

// SoftMarginLossBackward computes d/dx of log(1 + exp(−t·x))
// (aten::soft_margin_loss_backward): seed·(−t·σ(−t·x)).
func SoftMarginLossBackward[T DType](grad, self, target *Tensor[T], reduction Reduction) (*Tensor[T], error) {
	if !shapeEq(self.Impl.Sizes, target.Impl.Sizes) {
		return nil, fmt.Errorf("%w: soft margin backward %v vs target %v", ErrShapeMismatch, self.Impl.Sizes, target.Impl.Sizes)
	}
	n := self.Impl.Numel
	seedOf, err := lossSeed(grad, n, reduction)
	if err != nil {
		return nil, err
	}
	xf := logicalFloats(self)
	tf := logicalFloats(target)
	gx := make([]float64, n)
	for i := range n {
		z := -tf[i] * xf[i]
		var s float64
		if z >= 0 {
			s = 1 / (1 + math.Exp(-z))
		} else {
			e := math.Exp(z)
			s = e / (1 + e)
		}
		gx[i] = -seedOf(i) * tf[i] * s
	}
	return tensorFrom(floatsAsT[T](gx), self.Impl.Sizes)
}

// MultiMarginLossBackward computes d/dx of Σ_{j≠y} max(0, margin − x[y]^p +
// x[j]^p)·w[y] / C (aten::multi_margin_loss_backward)：活跃项 dz = p·z^{p−1}，
// d/dx[y] = −seed·w[y]·dz/C、d/dx[j] = +seed·w[y]·dz/C。target 是 [N] 类号
// （torch 后向原语的 int 形；非 [N,C] 目标矩阵）。
func MultiMarginLossBackward[T DType](grad, self, target *Tensor[T], p int, margin float64, weight *Tensor[T], reduction Reduction) (*Tensor[T], error) {
	is := self.Impl.Sizes
	if len(is) != 2 {
		return nil, fmt.Errorf("%w: multi margin backward expects [N,C], got %v", ErrShapeMismatch, is)
	}
	n, c := is[0], is[1]
	if target.Impl.Numel != n {
		return nil, fmt.Errorf("%w: multi margin backward %d targets for batch %d", ErrShapeMismatch, target.Impl.Numel, n)
	}
	if p != 1 && p != 2 {
		return nil, fmt.Errorf("%w: multi margin backward p=%d (only 1 and 2)", ErrDimInvalid, p)
	}
	seedOf, err := lossSeed(grad, n, reduction)
	if err != nil {
		return nil, err
	}
	xf := logicalFloats(self)
	tf := logicalFloats(target)
	var wf []float64
	if weight != nil {
		if weight.Impl.Numel != c {
			return nil, fmt.Errorf("%w: multi margin backward weight %d vs classes %d", ErrShapeMismatch, weight.Impl.Numel, c)
		}
		wf = logicalFloats(weight)
	}
	gx := make([]float64, n*c)
	for i := range n {
		y := int(tf[i])
		if y < 0 || y >= c {
			return nil, fmt.Errorf("%w: multi margin backward target %d outside [0,%d)", ErrDimInvalid, y, c)
		}
		wy := 1.0
		if wf != nil {
			wy = wf[y]
		}
		seed := seedOf(i)
		for j := range c {
			if j == y {
				continue
			}
			z := margin - xf[i*c+y] + xf[i*c+j]
			if z <= 0 {
				continue
			}
			dz := 1.0
			if p == 2 {
				dz = 2 * z
			}
			gx[i*c+y] -= seed * wy * dz / float64(c)
			gx[i*c+j] += seed * wy * dz / float64(c)
		}
	}
	return tensorFrom(floatsAsT[T](gx), is)
}

// MultilabelMarginLossBackward computes d/dx of the multi-label margin hinge
// (aten::multilabel_margin_loss_backward)：非 −1 前缀标签集 Y，活跃项
// (1 − x[y] + x[j] > 0) 处 d/dx[y] = −seed/C、d/dx[j] = +seed/C。isTarget 是
// multilabel_margin_loss_forward 的第二返回值（torch 后向原语必需）。
func MultilabelMarginLossBackward[T DType](grad, self, target *Tensor[T], reduction Reduction, isTarget *Tensor[T]) (*Tensor[T], error) {
	is := self.Impl.Sizes
	if len(is) != 2 || !shapeEq(target.Impl.Sizes, is) {
		return nil, fmt.Errorf("%w: multilabel margin backward expects [N,C] self/target, got %v / %v", ErrShapeMismatch, self.Impl.Sizes, target.Impl.Sizes)
	}
	if isTarget != nil && !shapeEq(isTarget.Impl.Sizes, is) {
		return nil, fmt.Errorf("%w: multilabel margin backward is_target %v vs %v", ErrShapeMismatch, isTarget.Impl.Sizes, is)
	}
	n, c := is[0], is[1]
	seedOf, err := lossSeed(grad, n, reduction)
	if err != nil {
		return nil, err
	}
	xf := logicalFloats(self)
	tf := logicalFloats(target)
	var itf []float64
	if isTarget != nil {
		itf = logicalFloats(isTarget)
	}
	invC := 1.0 / float64(c)
	gx := make([]float64, n*c)
	for i := range n {
		seed := seedOf(i / c)
		if seed == 0 {
			continue
		}
		// 标签集 Y：非 −1 前缀；is_target 缺省时按前缀重建（torch 后向原语
		// 只用 is_target 的非零位）。
		var active func(j int) bool
		if itf != nil {
			active = func(j int) bool { return itf[i*c+j] != 0 }
		} else {
			set := map[int]bool{}
			for k := range c {
				v := int(tf[i*c+k])
				if v == -1 {
					break
				}
				set[v] = true
			}
			active = func(j int) bool { return set[j] }
		}
		for y := range c {
			if !active(y) {
				continue
			}
			for j := range c {
				if active(j) {
					continue
				}
				if 1-xf[i*c+y]+xf[i*c+j] > 0 {
					gx[i*c+y] -= seed * invC
					gx[i*c+j] += seed * invC
				}
			}
		}
	}
	return tensorFrom(floatsAsT[T](gx), is)
}

// NllLossBackward scatters −seed·w[c] onto the class slots of counted
// positions (aten::nll_loss_backward)：mean 种子 = grad/totalWeight、sum =
// grad、none = grad[i]；ignoreIndex 槽位零。totalWeight 是 forward 的副产物
// （探针：mean 梯度 = −w[c]/totalWeight）。
func NllLossBackward[T DType](grad, self, target, weight *Tensor[T], reduction Reduction, ignoreIndex int64, totalWeight *Tensor[T]) (*Tensor[T], error) {
	return nllBackwardCore("nll_loss_backward", grad, self, target, weight, reduction, ignoreIndex, totalWeight)
}

// NllLoss2dBackward is the spatial [N,C,H,W] form (aten::nll_loss2d_backward).
func NllLoss2dBackward[T DType](grad, self, target, weight *Tensor[T], reduction Reduction, ignoreIndex int64, totalWeight *Tensor[T]) (*Tensor[T], error) {
	return nllBackwardCore("nll_loss2d_backward", grad, self, target, weight, reduction, ignoreIndex, totalWeight)
}

// NllLossNdBackward is the general-rank form (aten::nll_loss_nd 的后向
// 原语在 aten 未单列 — 沿 2d 内核，语义探针钉一致).
func NllLossNdBackward[T DType](grad, self, target, weight *Tensor[T], reduction Reduction, ignoreIndex int64, totalWeight *Tensor[T]) (*Tensor[T], error) {
	return nllBackwardCore("nll_loss_nd_backward", grad, self, target, weight, reduction, ignoreIndex, totalWeight)
}

// nllBackwardCore is the shared NLL scatter: counted 位置 → −seed·w[c]。
// mean 种子 = grad[0]/totalWeight（torch 探针：grad = −w[c]/totalWeight）。
func nllBackwardCore[T DType](name string, grad, self, target, weight *Tensor[T], reduction Reduction, ignoreIndex int64, totalWeight *Tensor[T]) (*Tensor[T], error) {
	_, c, perr := nllPlan(self, target, name)
	if perr != nil {
		return nil, perr
	}
	w, werr := nllWeights(weight, c, name)
	if werr != nil {
		return nil, werr
	}
	tf := logicalFloats(target)
	if len(tf) == 0 {
		return tensorFrom(make([]T, self.Impl.Numel), self.Impl.Sizes)
	}
	gf := logicalFloats(grad)
	if reduction == ReduceNone && len(gf) != len(tf) {
		return nil, fmt.Errorf("%w: %s none grad %d vs positions %d", ErrShapeMismatch, name, len(gf), len(tf))
	}
	tw := 1.0
	if totalWeight != nil {
		tw = logicalFloats(totalWeight)[0]
	}
	gx := make([]float64, self.Impl.Numel)
	spatial := product(target.Impl.Sizes[1:])
	for i, cls := range tf {
		if int64(cls) == ignoreIndex {
			continue
		}
		if cls < 0 || int(cls) >= c {
			return nil, fmt.Errorf("%w: %s target %d outside [0,%d)", ErrDimInvalid, name, int(cls), c)
		}
		wv := 1.0
		if w != nil {
			wv = w[int(cls)]
		}
		switch reduction {
		case ReduceMean:
			gx[nllInputFlat(i, c, spatial, int(cls))] -= gf[0] * wv / tw
		case ReduceSum:
			gx[nllInputFlat(i, c, spatial, int(cls))] -= gf[0] * wv
		default:
			gx[nllInputFlat(i, c, spatial, int(cls))] -= gf[i] * wv
		}
	}
	return tensorFrom(floatsAsT[T](gx), self.Impl.Sizes)
}

// SoftmaxBackwardData computes the softmax input gradient from the saved
// output (aten::_softmax_backward_data): dx = out·(g − Σ(out·g)) per slice.
func SoftmaxBackwardData[T DType](gradOut, output *Tensor[T], dim int) (*Tensor[T], error) {
	return softmaxLogBackward("softmax backward", gradOut, output, dim, false)
}

// LogSoftmaxBackwardData computes the log_softmax input gradient from the
// saved output (aten::_log_softmax_backward_data): dx = g − exp(output)·Σ g
// per slice.
func LogSoftmaxBackwardData[T DType](gradOut, output *Tensor[T], dim int) (*Tensor[T], error) {
	return softmaxLogBackward("log softmax backward", gradOut, output, dim, true)
}

// softmaxLogBackward is the shared per-slice kernel over dim.
func softmaxLogBackward[T DType](name string, gradOut, output *Tensor[T], dim int, logForm bool) (*Tensor[T], error) {
	sizes := output.Impl.Sizes
	n := len(sizes)
	d := normDim(dim, n)
	if d < 0 {
		return nil, fmt.Errorf("%w: %s: dim %d of rank %d", ErrDimInvalid, name, dim, n)
	}
	if !shapeEq(gradOut.Impl.Sizes, sizes) {
		return nil, fmt.Errorf("%w: %s: grad %v vs output %v", ErrShapeMismatch, name, gradOut.Impl.Sizes, sizes)
	}
	dn := sizes[d]
	inner := product(sizes[d+1:])
	gf := logicalFloats(gradOut)
	of := logicalFloats(output)
	gx := make([]float64, len(gf))
	for o := range product(sizes[:d]) {
		for i := range inner {
			base := o*dn*inner + i
			if logForm {
				// dx = g − exp(output)·Σ g
				var sum float64
				for j := range dn {
					sum += gf[base+j*inner]
				}
				for j := range dn {
					p := base + j*inner
					gx[p] = gf[p] - math.Exp(of[p])*sum
				}
			} else {
				// dx = out·(g − Σ(out·g))
				var dot float64
				for j := range dn {
					dot += of[base+j*inner] * gf[base+j*inner]
				}
				for j := range dn {
					p := base + j*inner
					gx[p] = of[p] * (gf[p] - dot)
				}
			}
		}
	}
	return tensorFrom(floatsAsT[T](gx), sizes)
}

// MaskedSoftmaxBackward computes the masked-softmax input gradient
// (aten::_masked_softmax_backward, mask=true 为有效位): dx = out·(g −
// Σ_valid(out·g)) per slice；mask=false 槽位 dx = 0（torch 探针钉）。
func MaskedSoftmaxBackward[T DType](gradOut, result *Tensor[T], mask *Tensor[bool], dim int) (*Tensor[T], error) {
	sizes := result.Impl.Sizes
	n := len(sizes)
	d := normDim(dim, n)
	if d < 0 {
		return nil, fmt.Errorf("%w: masked softmax backward dim %d of rank %d", ErrDimInvalid, dim, n)
	}
	if !shapeEq(gradOut.Impl.Sizes, sizes) || !shapeEq(mask.Impl.Sizes, sizes) {
		return nil, fmt.Errorf("%w: masked softmax backward grad %v / mask %v vs output %v", ErrShapeMismatch, gradOut.Impl.Sizes, mask.Impl.Sizes, sizes)
	}
	dn := sizes[d]
	inner := product(sizes[d+1:])
	gf := logicalFloats(gradOut)
	of := logicalFloats(result)
	mf := mask.Data()
	gx := make([]float64, len(gf))
	for o := range product(sizes[:d]) {
		for i := range inner {
			base := o*dn*inner + i
			var dot float64
			for j := range dn {
				p := base + j*inner
				if mf[p] {
					dot += of[p] * gf[p]
				}
			}
			for j := range dn {
				p := base + j*inner
				if mf[p] {
					gx[p] = of[p] * (gf[p] - dot)
				}
			}
		}
	}
	return tensorFrom(floatsAsT[T](gx), sizes)
}

// NativeBatchNormBackward computes batch_norm input/weight/bias gradients
// from the saved stats (aten::native_batch_norm_backward). train uses the
// per-channel batch stats (saveMean/saveInvstd) with the standard closed
// form；eval 用 runningMean/runningVar（saveInvstd = 1/sqrt(rv+eps)），gx =
// g·w·invstd、gw = Σ g·x̂。outputMask false 的槽返回 nil（探针钉）。
func NativeBatchNormBackward[T DType](gradOut, input, weight, runningMean, runningVar, saveMean, saveInvstd *Tensor[T], train bool, eps float64, outputMask [3]bool) ([]*Tensor[T], error) {
	is := input.Impl.Sizes
	if len(is) < 2 {
		return nil, fmt.Errorf("%w: batch_norm backward expects rank ≥ 2, got %v", ErrShapeMismatch, is)
	}
	c := is[1]
	mPerC := input.Impl.Numel / c // N·spatial
	xf := logicalFloats(input)
	gf := logicalFloats(gradOut)
	smf := logicalFloats(saveMean)
	siv := logicalFloats(saveInvstd)
	var wf []float64
	if weight != nil {
		if weight.Impl.Numel != c {
			return nil, fmt.Errorf("%w: batch_norm backward weight %d vs channels %d", ErrShapeMismatch, weight.Impl.Numel, c)
		}
		wf = logicalFloats(weight)
	}
	// 通道均值（train 模式 = saveMean；eval 模式 = runningMean）
	mean := smf
	if !train {
		if runningMean == nil || runningVar == nil {
			return nil, fmt.Errorf("%w: eval batch_norm backward needs running stats", ErrShapeMismatch)
		}
		mean = logicalFloats(runningMean)
		siv = make([]float64, c)
		for i := range c {
			siv[i] = 1 / math.Sqrt(logicalFloats(runningVar)[i]+eps)
		}
	}
	gx := make([]float64, len(gf))
	S := product(is[2:])
	for ch := range c {
		if train {
			// gx = invstd·(g − mean(g) − x̂·mean(g·x̂)) per channel；通道
			// 元素位于 (n·C+ch)·S+i（跨步收集）。
			var sumG, sumGX float64
			for n := range is[0] {
				for i := range S {
					f := (n*c+ch)*S + i
					xhat := (xf[f] - mean[ch]) * siv[ch]
					sumG += gf[f]
					sumGX += gf[f] * xhat
				}
			}
			meanG := sumG / float64(mPerC)
			meanGX := sumGX / float64(mPerC)
			for n := range is[0] {
				for i := range S {
					f := (n*c+ch)*S + i
					xhat := (xf[f] - mean[ch]) * siv[ch]
					gx[f] = siv[ch] * (gf[f] - meanG - xhat*meanGX)
				}
			}
		} else {
			scale := siv[ch]
			if wf != nil {
				scale *= wf[ch]
			}
			for n := range is[0] {
				for i := range S {
					f := (n*c+ch)*S + i
					gx[f] = gf[f] * scale
				}
			}
		}
	}
	var gw, gb *Tensor[T]
	var err error
	if outputMask[1] {
		acc := make([]float64, c)
		for ch := range c {
			var s float64
			for n := range is[0] {
				for i := range S {
					f := (n*c+ch)*S + i
					s += gf[f] * (xf[f] - mean[ch]) * siv[ch]
				}
			}
			acc[ch] = s
		}
		gw, err = tensorFrom(floatsAsT[T](acc), []int{c})
		if err != nil {
			return nil, err
		}
	}
	if outputMask[2] {
		acc := make([]float64, c)
		for ch := range c {
			var s float64
			for n := range is[0] {
				for i := range S {
					s += gf[(n*c+ch)*S+i]
				}
			}
			acc[ch] = s
		}
		gb, err = tensorFrom(floatsAsT[T](acc), []int{c})
		if err != nil {
			return nil, err
		}
	}
	var gxt *Tensor[T]
	if outputMask[0] {
		t, terr := tensorFrom(floatsAsT[T](gx), is)
		if terr != nil {
			return nil, terr
		}
		gxt = t
	}
	return []*Tensor[T]{gxt, gw, gb}, nil
}

// NativeGroupNormBackward computes group_norm gradients from the saved
// per-(n,group) mean/rstd (aten::native_group_norm_backward):
// gx = rstd/gs·(gs·ĝ − Σĝ − x̂·Σ(ĝ·x̂)) per (n,group)（ĝ = g·γ），
// gw = Σ g·x̂ per channel、gb = Σ g per channel（探针钉三向）。
func NativeGroupNormBackward[T DType](gradOut, input, mean, rstd, weight *Tensor[T], nC, cC, hxW int, outputMask [3]bool) ([]*Tensor[T], error) {
	is := input.Impl.Sizes
	if len(is) < 2 || is[0] != nC || is[1] != cC {
		return nil, fmt.Errorf("%w: group_norm backward input %v vs N=%d C=%d", ErrShapeMismatch, is, nC, cC)
	}
	if product(is[2:]) != hxW {
		return nil, fmt.Errorf("%w: group_norm backward HxW %d vs %v", ErrShapeMismatch, hxW, is[2:])
	}
	// mean/rstd 形状 [N, groups]：groups = mean.numel()/N。
	if mean == nil || rstd == nil || mean.Impl.Numel != rstd.Impl.Numel || mean.Impl.Numel%nC != 0 {
		return nil, fmt.Errorf("%w: group_norm backward mean/rstd need [N,groups]", ErrShapeMismatch)
	}
	groups := mean.Impl.Numel / nC
	gs := cC / groups * hxW
	if gs == 0 || cC%groups != 0 {
		return nil, fmt.Errorf("%w: group_norm backward groups %d vs C %d", ErrShapeMismatch, groups, cC)
	}
	gf0 := logicalFloats(gradOut)
	gf := gf0
	var wf []float64
	if weight != nil {
		if weight.Impl.Numel != cC {
			return nil, fmt.Errorf("%w: group_norm backward weight %d vs channels %d", ErrShapeMismatch, weight.Impl.Numel, cC)
		}
		wf = logicalFloats(weight)
		gf = make([]float64, len(gf0))
		for i := range gf {
			gf[i] = gf0[i] * wf[i/hxW%cC]
		}
	}
	xf := logicalFloats(input)
	meanF := logicalFloats(mean)
	rstdF := logicalFloats(rstd)
	// 组归一化核：gi(i) 将扁平下标映射到 (n,group) 统计槽；通道跨步
	// ([N,C,HxW] row-major)，组统计按 (n, ch/cpG) 索引。
	cpG := cC / groups
	gOf := func(i int) int { return (i/hxW/cC)*groups + (i/hxW%cC)/cpG }
	gx := make([]float64, len(gf))
	sumG := make([]float64, nC*groups)
	sumGX := make([]float64, nC*groups)
	for i := range gf {
		gi := gOf(i)
		xhat := (xf[i] - meanF[gi]) * rstdF[gi]
		sumG[gi] += gf[i]
		sumGX[gi] += gf[i] * xhat
	}
	for i := range gf {
		gi := gOf(i)
		xhat := (xf[i] - meanF[gi]) * rstdF[gi]
		gx[i] = rstdF[gi] / float64(gs) * (float64(gs)*gf[i] - sumG[gi] - xhat*sumGX[gi])
	}
	var gxt *Tensor[T]
	if outputMask[0] {
		t, terr := tensorFrom(floatsAsT[T](gx), is)
		if terr != nil {
			return nil, terr
		}
		gxt = t
	}
	var gw, gb *Tensor[T]
	var err error
	if outputMask[1] {
		acc := make([]float64, cC)
		for i := range gf0 {
			gi := gOf(i)
			xhat := (xf[i] - meanF[gi]) * rstdF[gi]
			acc[i/hxW%cC] += gf0[i] * xhat
		}
		gw, err = tensorFrom(floatsAsT[T](acc), []int{cC})
		if err != nil {
			return nil, err
		}
	}
	if outputMask[2] {
		acc := make([]float64, cC)
		for i := range gf0 {
			acc[i/hxW%cC] += gf0[i]
		}
		gb, err = tensorFrom(floatsAsT[T](acc), []int{cC})
		if err != nil {
			return nil, err
		}
	}
	return []*Tensor[T]{gxt, gw, gb}, nil
}

// NativeLayerNormBackward computes layer_norm gradients from the saved
// mean/rstd (aten::native_layer_norm_backward)：
// dx = (ĝ − mean(ĝ) − x̂·mean(ĝ·x̂))·rstd per row（ĝ = g·γ），
// gw = Σ g·x̂ over batch rows per feature、gb = Σ g per feature（探针钉）。
func NativeLayerNormBackward[T DType](gradOut, input *Tensor[T], normalizedShape []int, mean, rstd *Tensor[T], weight, bias *Tensor[T], outputMask [3]bool) ([]*Tensor[T], error) {
	is := input.Impl.Sizes
	r := len(is)
	k := len(normalizedShape)
	if k == 0 || k > r || !shapeEq(is[r-k:], normalizedShape) {
		return nil, fmt.Errorf("%w: layer_norm backward normalizedShape %v vs %v", ErrShapeMismatch, normalizedShape, is)
	}
	M := product(is[:r-k])
	N := product(normalizedShape)
	if mean.Impl.Numel != M || rstd.Impl.Numel != M {
		return nil, fmt.Errorf("%w: layer_norm backward mean/rstd %d/%d vs rows %d", ErrShapeMismatch, mean.Impl.Numel, rstd.Impl.Numel, M)
	}
	if weight != nil && weight.Impl.Numel != N {
		return nil, fmt.Errorf("%w: layer_norm backward weight %d vs %d", ErrShapeMismatch, weight.Impl.Numel, N)
	}
	gf := logicalFloats(gradOut)
	xf := logicalFloats(input)
	meanF := logicalFloats(mean)
	rstdF := logicalFloats(rstd)
	var wf []float64
	if weight != nil {
		wf = logicalFloats(weight)
	}
	gx := make([]float64, len(gf))
	var gwAcc, gbAcc []float64
	if outputMask[1] && weight != nil {
		gwAcc = make([]float64, N)
	}
	if outputMask[2] {
		gbAcc = make([]float64, N)
	}
	dxhat := make([]float64, N)
	for m := range M {
		base := m * N
		var s1, s2 float64
		for i := range N {
			dh := gf[base+i]
			if wf != nil {
				dh *= wf[i]
			}
			dxhat[i] = dh
			s1 += dh
			xh := (xf[base+i] - meanF[m]) * rstdF[m]
			s2 += dh * xh
			if gwAcc != nil {
				gwAcc[i] += gf[base+i] * xh
			}
			if gbAcc != nil {
				gbAcc[i] += gf[base+i]
			}
		}
		m1 := s1 / float64(N)
		m2 := s2 / float64(N)
		for i := range N {
			xh := (xf[base+i] - meanF[m]) * rstdF[m]
			gx[base+i] = (dxhat[i] - m1 - xh*m2) * rstdF[m]
		}
	}
	var gw, gb *Tensor[T]
	var err error
	if gwAcc != nil {
		gw, err = tensorFrom(floatsAsT[T](gwAcc), normalizedShape)
		if err != nil {
			return nil, err
		}
	}
	if gbAcc != nil {
		gb, err = tensorFrom(floatsAsT[T](gbAcc), normalizedShape)
		if err != nil {
			return nil, err
		}
	}
	gxt, err := tensorFrom(floatsAsT[T](gx), is)
	if err != nil {
		return nil, err
	}
	if !outputMask[0] {
		gxt = nil
	}
	return []*Tensor[T]{gxt, gw, gb}, nil
}

// NativeDropoutBackward routes the seed gradient through the saved dropout
// mask (aten::native_dropout_backward)：幸存位 grad·scale（scale = 1/(1−p)），
// 丢弃位置 0。
func NativeDropoutBackward[T DType](gradOut *Tensor[T], mask *Tensor[bool], scale float64) (*Tensor[T], error) {
	if !shapeEq(gradOut.Impl.Sizes, mask.Impl.Sizes) {
		return nil, fmt.Errorf("%w: dropout backward grad %v vs mask %v", ErrShapeMismatch, gradOut.Impl.Sizes, mask.Impl.Sizes)
	}
	gf := logicalFloats(gradOut)
	mf := mask.Data()
	gx := make([]float64, len(gf))
	for i := range gf {
		if mf[i] {
			gx[i] = gf[i] * scale
		}
	}
	return tensorFrom(floatsAsT[T](gx), gradOut.Impl.Sizes)
}

// PreluKernelBackward computes PReLU gradients for both leaves
// (aten::prelu_backward)：x < 0 → gx = g·w_c、gw_c = Σ g·x；x > 0 → gx = g；
// kink x = 0 → gx = g·w_c（torch 2.12.1 探针钉 kink 处乘 w_c）。
func PreluKernelBackward[T DType](gradOut, self, weight *Tensor[T]) ([]*Tensor[T], error) {
	if weight == nil || weight.Impl.Numel == 0 {
		return nil, fmt.Errorf("%w: prelu backward weight must be non-empty", ErrShapeMismatch)
	}
	ws := weight.Impl.Sizes
	chForm := weight.Impl.Numel > 1
	is := self.Impl.Sizes
	if chForm {
		if len(is) < 2 || is[1] != weight.Impl.Numel {
			return nil, fmt.Errorf("%w: prelu backward input %v mismatches %d channels", ErrShapeMismatch, is, weight.Impl.Numel)
		}
	}
	gc := gradOut.ContiguousInto()
	tc := self.ContiguousInto()
	wd := logicalFloats(weight)
	chanOf := func(i int) int {
		if !chForm {
			return 0
		}
		// dim1 坐标：row-major，通道维在 rank-2+ 的第 1 位。
		return (i / product(is[2:])) % is[1]
	}
	gx := make([]T, self.Impl.Numel)
	gw := make([]float64, weight.Impl.Numel)
	for i := range gx {
		gv := asFloat64(gc.Impl.Data[i])
		xv := asFloat64(tc.Impl.Data[i])
		ci := chanOf(i)
		wf := wd[ci]
		if xv < 0 {
			gx[i] = scaleFloat(gc.Impl.Data[i], wf)
			gw[ci] += gv * xv
		} else if xv == 0 {
			gx[i] = scaleFloat(gc.Impl.Data[i], wf)
		} else {
			gx[i] = gc.Impl.Data[i]
		}
	}
	gxt, err := tensorFrom(gx, is)
	if err != nil {
		return nil, err
	}
	gwt, err := tensorFrom(floatsAsT[T](gw), ws)
	if err != nil {
		return nil, err
	}
	return []*Tensor[T]{gxt, gwt}, nil
}

// EmbeddingBagBackward scatters bag gradients onto the weight rows
// (aten::_embedding_bag_backward；内核复用 embeddingBagBackward): sum 按
// per-sample weight 缩放、mean 除以袋内有效计数、max 路由到 argmax 行；
// per_sample_weights 的梯度 = g[bag]·embedding[idx]（sum 模式）。返回
// (weightGrad, perSampleWeightsGrad)。
func EmbeddingBagBackward[T DType](grad, weight, perSampleWeights *Tensor[T], input *Tensor[int64], offsets *Tensor[int64], mode EmbeddingBagMode, paddingIdx int) (*Tensor[T], *Tensor[T], error) {
	if perSampleWeights != nil && mode != EmbeddingBagSum {
		return nil, nil, fmt.Errorf("embedding_bag backward: per_sample_weights only in sum mode (got %d)", mode)
	}
	var offs []int64
	bags := 0
	switch len(input.Impl.Sizes) {
	case 2:
		if offsets != nil {
			return nil, nil, fmt.Errorf("embedding_bag backward: 2-D input takes no offsets")
		}
		bags = input.Impl.Sizes[0]
		nn := int64(input.Impl.Sizes[1])
		offs = make([]int64, bags)
		for b := range int64(bags) {
			offs[b] = b * nn
		}
	case 1:
		if offsets == nil {
			return nil, nil, fmt.Errorf("embedding_bag backward: offsets required for 1-D input")
		}
		offs = offsets.Data()
		bags = len(offs)
	default:
		return nil, nil, fmt.Errorf("%w: embedding_bag backward input rank %d", ErrShapeMismatch, len(input.Impl.Sizes))
	}
	if grad.Impl.Numel != bags*weight.Impl.Sizes[1] {
		return nil, nil, fmt.Errorf("%w: embedding_bag backward grad %d vs bags %d × dim %d", ErrShapeMismatch, grad.Impl.Numel, bags, weight.Impl.Sizes[1])
	}
	ws := weight.Impl.Sizes
	gs, err := embeddingBagBackward(weight, ws, input, offs, bags, mode, perSampleWeights, paddingIdx, grad)
	if err != nil {
		return nil, nil, err
	}
	if perSampleWeights == nil {
		return gs[0], nil, nil
	}
	return gs[0], gs[1], nil
}

// EmbeddingDenseBackward scatter-adds each output row gradient onto its
// weight row (aten::embedding_dense_backward；内核复用 embeddingBackward)，
// paddingIdx 行不收梯度（torch 探针钉）。
func EmbeddingDenseBackward[T DType](gradOut *Tensor[T], indices *Tensor[int64], numWeights, paddingIdx int) (*Tensor[T], error) {
	if len(indices.Impl.Sizes) == 0 {
		return nil, fmt.Errorf("%w: embedding_dense_backward needs non-scalar indices", ErrShapeMismatch)
	}
	rows := indices.Impl.Numel
	dim := gradOut.Impl.Numel / max(rows, 1)
	gc := gradOut.ContiguousInto()
	data := make([]T, numWeights*dim)
	add := arith[T]().add
	ri := 0
	for v := range indices.IterSeq() {
		if v < 0 || int(v) >= numWeights || int(v) == paddingIdx {
			ri++
			continue
		}
		for j := range dim {
			data[int(v)*dim+j] = add(data[int(v)*dim+j], gc.Impl.Data[ri*dim+j])
		}
		ri++
	}
	out := &Tensor[T]{Impl: contigImpl(data, []int{numWeights, dim})}
	return out, nil
}

// CtcLossBackward is provided by the nn/loss_ctc.go kernel (ctcDP 已含 β
// 后向合并)；根包薄壳不重复实现 — N/A（见报告）。

// CdistBackward computes the cdist input gradients from (x1, x2) and the
// seed (aten::cdist_backward 的链式闭包，复用 Cdist backward 公式)：
// p ≥ 1：di = g·D^{1−p}·|d|^{p−1}·sign(d)；Inf 范数散射符号到并列最大差。
func CdistBackward[T DType](grad, x1, x2 *Tensor[T], p float64) ([]*Tensor[T], error) {
	if p < 1 && !math.IsInf(p, 1) || math.IsNaN(p) {
		return nil, fmt.Errorf("%w: cdist backward p %v: only p >= 1 or +Inf", ErrShapeMismatch, p)
	}
	if len(x1.Impl.Sizes) < 2 || len(x2.Impl.Sizes) < 2 {
		return nil, fmt.Errorf("%w: cdist backward expects ≥ 2-D inputs", ErrShapeMismatch)
	}
	M, P := x1.Impl.Sizes[len(x1.Impl.Sizes)-2], x1.Impl.Sizes[len(x1.Impl.Sizes)-1]
	N, P2 := x2.Impl.Sizes[len(x2.Impl.Sizes)-2], x2.Impl.Sizes[len(x2.Impl.Sizes)-1]
	if P != P2 {
		return nil, fmt.Errorf("%w: cdist backward x1 P %d != x2 P %d", ErrShapeMismatch, P, P2)
	}
	bShape, err := broadcastShapes(x1.Impl.Sizes[:len(x1.Impl.Sizes)-2], x2.Impl.Sizes[:len(x2.Impl.Sizes)-2])
	if err != nil {
		return nil, fmt.Errorf("cdist backward: %w", err)
	}
	full := append(append([]int{}, bShape...), M, N)
	if !shapeEq(grad.Impl.Sizes, full) {
		return nil, fmt.Errorf("%w: cdist backward grad %v vs %v", ErrShapeMismatch, grad.Impl.Sizes, full)
	}
	pInf := math.IsInf(p, 1)
	g1 := make([]T, x1.Impl.Numel)
	g2 := make([]T, x2.Impl.Numel)
	r1, r2 := x1.Impl, x2.Impl
	m1s, m2s := r1.Sizes[len(r1.Sizes)-2], r2.Sizes[len(r2.Sizes)-2]
	k1s, k2s := r1.Strides[len(r1.Strides)-2], r2.Strides[len(r2.Strides)-2]
	p1s, p2s := r1.Strides[len(r1.Strides)-1], r2.Strides[len(r2.Strides)-1]
	b1, b2 := x1.Impl.Sizes[:len(x1.Impl.Sizes)-2], x2.Impl.Sizes[:len(x2.Impl.Sizes)-2]
	idx := make([]int, len(bShape))
	og := 0
	for range product(bShape) {
		batch1 := cdistBatchFlat(b1, bShape, idx)
		batch2 := cdistBatchFlat(b2, bShape, idx)
		for m := range M {
			for n := range N {
				gOf := asFloat64(grad.Impl.Data[grad.Impl.Offset+og])
				og++
				diffs := make([]float64, P)
				var dnorm float64
				for k := range P {
					diffs[k] = asFloat64(r1.Data[r1.Offset+batch1*m1s*k1s+m*k1s+k*p1s]) -
						asFloat64(r2.Data[r2.Offset+batch2*m2s*k2s+n*k2s+k*p2s])
					ad := math.Abs(diffs[k])
					if pInf {
						dnorm = max(dnorm, ad)
					} else {
						dnorm += math.Pow(ad, p)
					}
				}
				if !pInf {
					dnorm = math.Pow(dnorm, 1/p)
				}
				for k := range P {
					d := diffs[k]
					ad := math.Abs(d)
					var di float64
					switch {
					case pInf:
						if ad == dnorm && ad > 0 {
							di = gOf * math.Copysign(1, d)
						}
					case dnorm == 0 || ad == 0:
						// zero pair: no gradient
					default:
						di = gOf * math.Pow(dnorm, 1-p) * math.Pow(ad, p-1) * math.Copysign(1, d)
					}
					i1 := batch1*m1s*k1s + m*k1s + k*p1s
					i2 := batch2*m2s*k2s + n*k2s + k*p2s
					g1[i1] = fromFloat64[T](asFloat64(g1[i1]) + di)
					g2[i2] = fromFloat64[T](asFloat64(g2[i2]) - di)
				}
			}
		}
		odometer(idx, bShape)
	}
	g1t := contigLike(x1, g1)
	return []*Tensor[T]{g1t, contigLike(x2, g2)}, nil
}

// PdistBackward computes the pdist input gradient from x and the seed
// (aten::pdist_backward 闭包，复用 Pdist backward 公式)：p ≥ 1 链式，
// Inf 范数散射到并列最大差（对称累加 ±di）。
func PdistBackward[T DType](grad, self *Tensor[T], p float64) (*Tensor[T], error) {
	if len(self.Impl.Sizes) != 2 {
		return nil, fmt.Errorf("%w: pdist backward expects 2-D input", ErrShapeMismatch)
	}
	rows, cols := self.Impl.Sizes[0], self.Impl.Sizes[1]
	pairs := rows * (rows - 1) / 2
	if grad.Impl.Numel != pairs {
		return nil, fmt.Errorf("%w: pdist backward grad %d vs pairs %d", ErrShapeMismatch, grad.Impl.Numel, pairs)
	}
	pInf := math.IsInf(p, 1)
	at := func(i, k int) float64 {
		return asFloat64(self.Impl.Data[self.Impl.Offset+i*self.Impl.Strides[0]+k*self.Impl.Strides[1]])
	}
	ga := make([]T, self.Impl.Numel)
	pi := 0
	for i := range rows {
		for j := i + 1; j < rows; j++ {
			gOf := asFloat64(grad.Impl.Data[grad.Impl.Offset+pi])
			var sum float64
			var norm float64
			if pInf {
				for k := range cols {
					norm = max(norm, math.Abs(at(i, k)-at(j, k)))
				}
			} else {
				for k := range cols {
					sum += math.Pow(math.Abs(at(i, k)-at(j, k)), p)
				}
				norm = math.Pow(sum, 1/p)
			}
			for k := range cols {
				d := at(i, k) - at(j, k)
				ad := math.Abs(d)
				var di float64
				switch {
				case pInf:
					if ad == norm {
						di = gOf * math.Copysign(1, d)
					}
				case norm == 0 || ad == 0:
					// zero pair: no gradient
				default:
					di = gOf * math.Pow(sum, 1/p-1) * math.Pow(ad, p-1) * math.Copysign(1, d)
				}
				ga[i*cols+k] = fromFloat64[T](asFloat64(ga[i*cols+k]) + di)
				ga[j*cols+k] = fromFloat64[T](asFloat64(ga[j*cols+k]) - di)
			}
			pi++
		}
	}
	return contigLike(self, ga), nil
}

// MatmulBackward computes both matmul gradients (aten::matmul backward，
// 内核复用 matmulGrad)：self: g@otherᵀ、other: selfᵀ@g（含 1-D 虚批处理）。
func MatmulBackward[T DType](grad, self, other *Tensor[T]) ([]*Tensor[T], error) {
	return matmulGrad(grad, self, other)
}

// TraceBackward scatters the scalar seed onto the diagonal
// (aten::trace_backward 的对角散射；内核复用 diagScatter)。
func TraceBackward[T DType](grad, self *Tensor[T]) (*Tensor[T], error) {
	if len(self.Impl.Sizes) != 2 {
		return nil, fmt.Errorf("%w: trace backward expects 2-D, got rank %d", ErrDimInvalid, len(self.Impl.Sizes))
	}
	rows, cols := self.Impl.Sizes[0], self.Impl.Sizes[1]
	n := min(rows, cols)
	gv := asFloat64(grad.Impl.Data[grad.Impl.Offset])
	gd := make([]T, n)
	for i := range gd {
		gd[i] = fromFloat64[T](gv)
	}
	g1, err := tensorFrom(gd, []int{n})
	if err != nil {
		return nil, err
	}
	return diagScatter(g1, rows, cols, 0)
}

// MatrixExpBackward computes d/dA of exp(A) (aten::matrix_exp_backward)：
// dA = L(Aᵀ, G) = expm([[Aᵀ, G], [0, Aᵀ]]) 右上块（Fréchet 导数的 2n 块
// 恒等式；torch 2.12.1 FD 钉含非对称矩阵 — 谱商公式对非正规矩阵不成立，
// 块公式与 torch 逐位一致）。expm 走本仓 Padé 13 缩放平方法（f64 直算，
// 不建图）。
func MatrixExpBackward[T DType](self, gradOut *Tensor[T]) (*Tensor[T], error) {
	n, _, batch, err := lastMatDims(self, "matrix_exp backward", true)
	if err != nil {
		return nil, err
	}
	gf := logicalFloats(gradOut)
	gx := make([]float64, len(gf))
	sr := self.Impl.Strides[len(self.Impl.Sizes)-2]
	sc := self.Impl.Strides[len(self.Impl.Sizes)-1]
	gr := gradOut.Impl.Strides[len(gradOut.Impl.Sizes)-2]
	gc := gradOut.Impl.Strides[len(gradOut.Impl.Sizes)-1]
	for bi := range batch {
		off := bi * n * n
		at := make([]float64, n*n)
		g := make([]float64, n*n)
		for i := range n {
			for j := range n {
				at[i*n+j] = asFloat64(self.Impl.Data[self.Impl.Offset+off+j*sr+i*sc])
				g[i*n+j] = gf[gradOut.Impl.Offset+off+i*gr+j*gc]
			}
		}
		// 2n 块 [[Aᵀ, G], [0, Aᵀ]]。
		m2 := 2 * n
		block := make([]float64, m2*m2)
		for i := range n {
			copy(block[i*m2:i*m2+n], at[i*n:(i+1)*n])            // 左上 Aᵀ
			copy(block[i*m2+n:i*m2+m2], g[i*n:(i+1)*n])          // 右上 G
			copy(block[(i+n)*m2+n:(i+n)*m2+m2], at[i*n:(i+1)*n]) // 右下 Aᵀ
		}
		eb := padeExpmF64(block, m2)
		for i := range n {
			copy(gx[off+i*n:off+(i+1)*n], eb[i*m2+n:i*m2+m2])
		}
	}
	return tensorFrom(floatsAsT[T](gx), self.Impl.Sizes)
}

// padeExpmF64 evaluates exp(M) by Padé [13/13] + scaling-squaring on raw
// f64 rows（MatrixExp 前向的同核 — 不建图版本）。
func padeExpmF64(m []float64, n int) []float64 {
	coeffs := pade13()
	const theta13 = 5.371920351148152
	nrm := 0.0
	for j := range n {
		col := 0.0
		for i := range n {
			col += math.Abs(m[i*n+j])
		}
		nrm = math.Max(nrm, col)
	}
	s := 0
	if nrm > theta13 {
		s = int(math.Ceil(math.Log2(nrm / theta13)))
	}
	a := make([]float64, n*n)
	scale := math.Pow(2, float64(s))
	for i := range a {
		a[i] = m[i] / scale
	}
	ident := make([]float64, n*n)
	for i := range n {
		ident[i*n+i] = 1
	}
	add := func(x, y []float64) []float64 {
		out := make([]float64, n*n)
		for i := range out {
			out[i] = x[i] + y[i]
		}
		return out
	}
	mul := func(x, y []float64) []float64 {
		out := make([]float64, n*n)
		for i := range n {
			for k := range n {
				xik := x[i*n+k]
				for j := range n {
					out[i*n+j] += xik * y[k*n+j]
				}
			}
		}
		return out
	}
	mulS := func(x []float64, s float64) []float64 {
		out := make([]float64, n*n)
		for i := range out {
			out[i] = x[i] * s
		}
		return out
	}
	num := mulS(ident, coeffs[0])
	den := append([]float64(nil), num...)
	aPow := ident
	for k := 1; k <= 13; k++ {
		aPow = mul(aPow, a)
		num = add(num, mulS(aPow, coeffs[k]))
		// q(A) = Σ (−1)ᵏ bₖ Aᵏ（奇数次幂取负）。
		den = add(den, mulS(aPow, -coeffs[k]*(float64(k%2)*2-1)))
	}
	denInv := gaussInvF64(den, n)
	out := mul(denInv, num)
	// 缩放平方法：R = q(A/2^s)⁻¹p(A/2^s)，squaring s 次还原 e^A。
	for range s {
		out = mul(out, out)
	}
	return out
}

// gaussInvF64 inverts an n×n f64 matrix by Gauss–Jordan（列主元）。
func gaussInvF64(a []float64, n int) []float64 {
	m := make([]float64, n*2*n)
	for i := range n {
		copy(m[i*2*n:i*2*n+n], a[i*n:(i+1)*n])
		m[i*2*n+n+i] = 1
	}
	for col := range n {
		piv := col
		best := math.Abs(m[col*2*n+col])
		for r := col + 1; r < n; r++ {
			if v := math.Abs(m[r*2*n+col]); v > best {
				best = v
				piv = r
			}
		}
		if best == 0 {
			continue
		}
		if piv != col {
			for k := range 2 * n {
				m[col*2*n+k], m[piv*2*n+k] = m[piv*2*n+k], m[col*2*n+k]
			}
		}
		d := m[col*2*n+col]
		for k := range 2 * n {
			m[col*2*n+k] /= d
		}
		for r := range n {
			if r == col {
				continue
			}
			f := m[r*2*n+col]
			if f == 0 {
				continue
			}
			for k := range 2 * n {
				m[r*2*n+k] -= f * m[col*2*n+k]
			}
		}
	}
	out := make([]float64, n*n)
	for i := range n {
		copy(out[i*n:(i+1)*n], m[i*2*n+n:i*2*n+2*n])
	}
	return out
}

// cAbsC / cExpC are small complex helpers.
func cAbsC(z complex128) float64 { return math.Hypot(real(z), imag(z)) }
func cExpC(z complex128) complex128 {
	e := math.Exp(real(z))
	return complex(e*math.Cos(imag(z)), e*math.Sin(imag(z)))
}

// invCmplxN inverts an n×n complex matrix by Gauss–Jordan（列主元）。
func invCmplxN(a []complex128, n int) []complex128 {
	m := make([]complex128, n*2*n)
	for i := range n {
		copy(m[i*2*n:i*2*n+n], a[i*n:(i+1)*n])
		m[i*2*n+n+i] = 1
	}
	for col := range n {
		piv := col
		best := cAbsC(m[col*2*n+col])
		for r := col + 1; r < n; r++ {
			if v := cAbsC(m[r*2*n+col]); v > best {
				best = v
				piv = r
			}
		}
		if best == 0 {
			continue
		}
		if piv != col {
			for k := range 2 * n {
				m[col*2*n+k], m[piv*2*n+k] = m[piv*2*n+k], m[col*2*n+k]
			}
		}
		d := m[col*2*n+col]
		for k := range 2 * n {
			m[col*2*n+k] /= d
		}
		for r := range n {
			if r == col {
				continue
			}
			f := m[r*2*n+col]
			if f == 0 {
				continue
			}
			for k := range 2 * n {
				m[r*2*n+k] -= f * m[col*2*n+k]
			}
		}
	}
	out := make([]complex128, n*n)
	for i := range n {
		copy(out[i*n:(i+1)*n], m[i*2*n+n:i*2*n+2*n])
	}
	return out
}

// EmbeddingBackward maps to the dense embedding gradient (aten::
// embedding_dense_backward 的具名映射；稀疏变体 N/A——见报告).
func EmbeddingBackward[T DType](gradOut *Tensor[T], indices *Tensor[int64], numWeights, paddingIdx int) (*Tensor[T], error) {
	return EmbeddingDenseBackward(gradOut, indices, numWeights, paddingIdx)
}

// EmbeddingBackward is the method form (receiver gradOut).
func (gradOut *Tensor[T]) EmbeddingBackward(indices *Tensor[int64], numWeights, paddingIdx int) (*Tensor[T], error) {
	return EmbeddingBackward(gradOut, indices, numWeights, paddingIdx)
}
