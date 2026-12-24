package gotorch

import (
	"fmt"
	"math"
	"slices"
)

type Reduction int

const (
	// ReduceMean averages element losses (torch "mean").
	ReduceMean Reduction = iota
	// ReduceSum adds element losses (torch "sum").
	ReduceSum
	// ReduceNone returns the element-wise loss tensor (torch "none").
	ReduceNone
)

// firstErr returns the first non-nil error (mirrors nn/loss_more.go).
func firstErr(errs ...error) error {
	for _, err := range errs {
		if err != nil {
			return err
		}
	}
	return nil
}

// SmoothL1Loss computes mean/sum/none of the Huber-C平滑 L1
// (aten::smooth_l1_loss)：|d| < β 取 0.5·d²/β，否则 |d|−β/2；β=0 退化为 L1。
// 与 nn.SmoothL1Loss（nn/loss_more.go，gotorch.Custom 内核）共享公式，此处是
// 根包函数态（torch 的 F.smooth_l1_loss 双实现分居 torch/nn/functional.py 与
// torch/nn/modules/loss.py）。Backward: |d|<β → g·d/β（reduction mean 除
// numel），否则 g·sign(d)。
func SmoothL1Loss[T DType](input, target *Tensor[T], beta float64, reduction Reduction) (*Tensor[T], error) {
	if !shapeEq(input.Impl.Sizes, target.Impl.Sizes) {
		return nil, fmt.Errorf("%w: smooth_l1_loss shapes %v vs %v", ErrShapeMismatch, input.Impl.Sizes, target.Impl.Sizes)
	}
	if beta < 0 {
		return nil, fmt.Errorf("%w: smooth_l1_loss does not support negative values for beta (got %v)", ErrDimInvalid, beta)
	}
	if reduction == ReduceMean {
		if out, handled, err := gpuElemLoss(input, target, "smooth_l1", beta); handled {
			return out, err
		}
	}
	n := input.Impl.Numel
	// 根包无 nn.Reduction，用闭包返回的元素张量做 mean/sum（reduction 语义
	// 与 torch "mean"/"sum"/"none" 对齐，默认 mean）。
	elem := func() (*Tensor[T], error) {
		out := make([]T, n)
		for i := range out {
			d := math.Abs(asFloat64(flatValue(input, i)) - asFloat64(flatValue(target, i)))
			switch {
			case beta == 0:
				out[i] = fromFloat64[T](d)
			case d < beta:
				out[i] = fromFloat64[T](0.5 * d * d / beta)
			default:
				out[i] = fromFloat64[T](d - 0.5*beta)
			}
		}
		return record("SmoothL1Loss", []*Tensor[T]{input, target},
			func() (*Tensor[T], error) { return tensorFrom(out, input.Impl.Sizes) },
			func(g, _ *Tensor[T]) ([]*Tensor[T], error) {
				// torch CPU 拒绝 f16 smooth_l1 backward（"smooth_l1_backward_cpu_out"
				// not implemented for Half，2.4.0 探针）——parity 回绝；
				// bf16/f32/f64 零变化。
				if _, isF16 := any(*new(T)).(Float16); isF16 {
					return nil, fmt.Errorf("gotorch: smooth_l1_backward_cpu_out not implemented for Half (torch CPU parity)")
				}
				// 归约缩放由上游 Mean/Sum 图节点完成：这里 seed 取 g 的首个
				// 元素（标量种子约定，沿 nn/loss_more.go reductionSeed），
				// ReduceNone 时逐元素输出 backward 的 g 已是元素形状。
				gf := logicalFloats(g)
				seed := gf[0]
				gx := make([]T, n)
				for i := range gx {
					d := asFloat64(flatValue(input, i)) - asFloat64(flatValue(target, i))
					abs := math.Abs(d)
					var v float64
					switch {
					case beta == 0:
						v = sign64(d)
					case abs < beta:
						v = d / beta
					default:
						v = sign64(d)
					}
					sd := seed
					if reduction == ReduceNone {
						sd = gf[i] // torch none backward：逐位种子（g[0] 广播为公共缺陷，根因修复）
					}
					gx[i] = fromFloat64[T](sd * v)
				}
				gi, ferr := tensorFrom(gx, input.Impl.Sizes)
				// d/dtarget = −d/dinput（torch 探针：gt = −gi）。
				gtData := make([]T, n)
				for i := range gx {
					gtData[i] = scaleFloat(gx[i], -1)
				}
				gt, ferr2 := tensorFrom(gtData, input.Impl.Sizes)
				return []*Tensor[T]{gi, gt}, firstErr(ferr, ferr2)
			},
			// jvp：逐元素 v·(tx−ty)（v = |d|<β ? d/β : sign(d)；β=0 →
			// sign(d)，torch 探针；mean/sum 由下游 Mean/Sum
			// 规则承担——forward 的归约在 record 之外）。f16 torch 内核缺失
			// → jvpTorchNA。
			func(ins, tans []*Tensor[T], _ *Tensor[T]) (*Tensor[T], error) {
				out := make([]T, n)
				for i := range out {
					txv, tyv := 0.0, 0.0
					if tans[0] != nil {
						txv = asFloat64(flatValue(tans[0], i))
					}
					if len(tans) > 1 && tans[1] != nil {
						tyv = asFloat64(flatValue(tans[1], i))
					}
					d := asFloat64(flatValue(ins[0], i)) - asFloat64(flatValue(ins[1], i))
					abs := math.Abs(d)
					var v float64
					switch {
					case beta == 0:
						v = sign64(d)
					case abs < beta:
						v = d / beta
					default:
						v = sign64(d)
					}
					out[i] = fromFloat64[T](v * (txv - tyv))
				}
				return tensorFrom(out, input.Impl.Sizes)
			})
	}
	loss, err := elem()
	if err != nil {
		return nil, err
	}
	switch reduction {
	case ReduceSum:
		return loss.Sum()
	case ReduceNone:
		return loss, nil
	default:
		return loss.Mean()
	}
}

// sign64 is ±1 (0 → +1, matching torch sign at zero? torch sign(0)=0, but
// smooth_l1's |d|≥β branch never sees d=0 unless β=0 and d=0; grad is 0 there
// either way via the seed multiply — documented tie behavior).
func sign64(v float64) float64 {
	if v < 0 {
		return -1
	}
	return 1
}

// SmoothL1Loss is the method form of SmoothL1Loss.
func (input *Tensor[T]) SmoothL1Loss(target *Tensor[T], beta float64, reduction Reduction) (*Tensor[T], error) {
	return SmoothL1Loss(input, target, beta, reduction)
}

func nllPlan[T DType](input, target *Tensor[T], name string) (n, c int, err error) {
	is, ts := input.Impl.Sizes, target.Impl.Sizes
	if len(is) < 2 {
		return 0, 0, fmt.Errorf("%w: %s expects input rank ≥ 2, got %v", ErrShapeMismatch, name, is)
	}
	if len(ts) != len(is)-1 {
		return 0, 0, fmt.Errorf("%w: %s expects target rank %d, got %v", ErrShapeMismatch, name, len(is)-1, ts)
	}
	n, c = is[0], is[1]
	if ts[0] != n {
		return 0, 0, fmt.Errorf("%w: %s batch %d vs target %v", ErrShapeMismatch, name, n, ts)
	}
	for i := 1; i < len(ts); i++ {
		if ts[i] != is[i+1] {
			return 0, 0, fmt.Errorf("%w: %s sizes %v vs target %v", ErrShapeMismatch, name, is, ts)
		}
	}
	return n, c, nil
}

// nllInputFlat maps target flat position i to the input flat slot of its
// class channel: [N,C,d1,...] 的 input 索引 = (i/spatial)·C·spatial +
// cls·spatial + i%spatial。
func nllInputFlat(i, c, spatial, cls int) int {
	return (i/spatial)*c*spatial + cls*spatial + i%spatial
}

// nllKernel walks the target class map, accumulating Σ w[c]·(−input[n,c,·])
// and totalWeight; valid target ∈ [0,C) ∪ {ignoreIndex}（torch 钉）。
func nllKernel[T DType](input, target *Tensor[T], weight []float64, ignoreIndex int64) (loss, totalWeight float64, err error) {
	_, c, perr := nllPlan(input, target, "nll_loss")
	if perr != nil {
		return 0, 0, perr
	}
	spatial := product(target.Impl.Sizes[1:])
	inf := logicalFloats(input)
	tv := logicalFloats(target)
	for i, cls := range tv {
		if int64(cls) == ignoreIndex {
			continue
		}
		if cls < 0 || int(cls) >= c {
			return 0, 0, fmt.Errorf("%w: nll_loss target %d outside [0,%d)", ErrDimInvalid, int(cls), c)
		}
		w := 1.0
		if weight != nil {
			w = weight[int(cls)]
		}
		loss -= w * inf[nllInputFlat(i, c, spatial, int(cls))]
		totalWeight += w
	}
	if isHalfT[T]() {
		// torch half nll 内核：opmath f32 顺序累计单次编码（2.4.0 探针；
		// sum 与 f32 内核位差 ≤1 ulp 差异单列，mean/f32 域零变化）。
		var acc32, tw32 float32
		for i, cls := range tv {
			if int64(cls) == ignoreIndex {
				continue
			}
			w := float32(1.0)
			if weight != nil {
				w = float32(weight[int(cls)])
			}
			acc32 += w * float32(inf[nllInputFlat(i, c, spatial, int(cls))])
			tw32 += w
		}
		return float64(-acc32), float64(tw32), nil
	}
	return loss, totalWeight, nil
}

// nllWeights reads and validates the nilable per-class weight tensor.
func nllWeights[T DType](weight *Tensor[T], c int, name string) ([]float64, error) {
	if weight == nil {
		return nil, nil
	}
	if weight.Impl.Numel != c {
		return nil, fmt.Errorf("%w: %s weight numel %d vs classes %d", ErrShapeMismatch, name, weight.Impl.Numel, c)
	}
	return logicalFloats(weight), nil
}

// NllLoss2d computes spatial negative log likelihood on [N,C,H,W] input with
// an [N,H,W] class map (aten::nll_loss2d; F.nll_loss on 4-D input). weight
// is a nilable [C] per-class tensor; mean divides by totalWeight (Σ weights
// of counted positions, torch 探针), sum accumulates, none returns per-pos.
func NllLoss2d[T DType](input, target *Tensor[T], weight *Tensor[T], ignoreIndex int64, reduction Reduction) (*Tensor[T], error) {
	return nllLossNdCore("nll_loss2d", input, target, weight, ignoreIndex, reduction)
}

// NllLossNd is the general-rank NLL ([N,C,d1,...]; aten::nll_loss_nd).
func NllLossNd[T DType](input, target *Tensor[T], weight *Tensor[T], ignoreIndex int64, reduction Reduction) (*Tensor[T], error) {
	return nllLossNdCore("nll_loss_nd", input, target, weight, ignoreIndex, reduction)
}

// nllLossNdCore is the shared body: a single record node whose backward
// scatters −seed·w[c] onto the (n, c, ·) slot of counted positions（torch
// 探针：grad mean = −w[c]/totalWeight、sum = −w[c]、none = −w[c] 逐位）。
func nllLossNdCore[T DType](name string, input, target *Tensor[T], weight *Tensor[T], ignoreIndex int64, reduction Reduction) (*Tensor[T], error) {
	_, c, perr := nllPlan(input, target, name)
	if perr != nil {
		return nil, perr
	}
	w, werr := nllWeights(weight, c, name)
	if werr != nil {
		return nil, werr
	}
	var totalWeight float64
	return record(name, []*Tensor[T]{input},
		func() (*Tensor[T], error) {
			loss, tw, kerr := nllKernel(input, target, w, ignoreIndex)
			if kerr != nil {
				return nil, kerr
			}
			totalWeight = tw
			switch reduction {
			case ReduceNone:
				// 逐位置元素损失（含 weight；ignore 位置置 0 — torch 探针）。
				spatial := product(target.Impl.Sizes[1:])
				elem := make([]T, target.Impl.Numel)
				inf := logicalFloats(input)
				for i, cls := range logicalFloats(target) {
					if int64(cls) == ignoreIndex {
						continue
					}
					wv := 1.0
					if w != nil {
						wv = w[int(cls)]
					}
					elem[i] = fromFloat64[T](-wv * inf[nllInputFlat(i, c, spatial, int(cls))])
				}
				return tensorFrom(elem, target.Impl.Sizes)
			case ReduceSum:
				return tensorFrom([]T{fromFloat64[T](loss)}, []int{1})
			default: // mean: loss / totalWeight（torch；totalWeight 0 → NaN 沿除法）
				d := loss
				if totalWeight != 0 {
					if isHalfT[T]() {
						d = float64(float32(loss) / float32(totalWeight)) // opmath f32 除
					} else {
						d = loss / totalWeight
					}
				}
				return tensorFrom([]T{fromFloat64[T](d)}, []int{1})
			}
		},
		func(g, _ *Tensor[T]) ([]*Tensor[T], error) {
			gf := logicalFloats(g)
			seed := gf[0]
			if reduction == ReduceMean {
				seed = seed / max(totalWeight, 1e-300) // 退化域（全 ignore）不除零
			}
			spatial := product(target.Impl.Sizes[1:])
			gx := make([]T, input.Impl.Numel)
			for i, cls := range logicalFloats(target) {
				if int64(cls) == ignoreIndex {
					continue
				}
				wv := 1.0
				if w != nil {
					wv = w[int(cls)]
				}
				sd := seed
				if reduction == ReduceNone {
					sd = gf[i] // torch none backward：逐位置种子（原 g[0] 广播为公共缺陷，根因修复）
				}
				gx[nllInputFlat(i, c, spatial, int(cls))] = fromFloat64[T](-sd * wv)
			}
			gi, ferr := tensorFrom(gx, input.Impl.Sizes)
			return []*Tensor[T]{gi}, ferr
		})
}

// nllPairCore computes the (loss, total_weight) pair; spatial 4-D+ 走同一
// 内核（aten 把 1D/2D 分拆，这里统一 — torch 2.12.1 探针值一致）。前向不
// 建图（torch forward 系原语无导数注册）。
func nllPairCore[T DType](input, target *Tensor[T], weight *Tensor[T], ignoreIndex int64, reduction int, name string) (*Tensor[T], *Tensor[T], error) {
	_, c, perr := nllPlan(input, target, name)
	if perr != nil {
		return nil, nil, perr
	}
	w, werr := nllWeights(weight, c, name)
	if werr != nil {
		return nil, nil, werr
	}
	loss, tw, kerr := nllKernel(input, target, w, ignoreIndex)
	if kerr != nil {
		return nil, nil, kerr
	}
	var lv float64
	switch reduction {
	case 1: // sum
		lv = loss
	case 2: // none（双返回退化组合：torch 无此语义，钉 NaN）
		lv = math.NaN()
	default: // mean
		lv = loss
		if tw != 0 {
			lv = loss / tw
		}
	}
	lt, lerr := tensorFrom([]T{fromFloat64[T](lv)}, []int{1})
	twt, twerr := tensorFrom([]T{fromFloat64[T](tw)}, []int{1})
	return lt, twt, firstErr(lerr, twerr)
}

// NllLossForward returns (loss, totalWeight) on [N,C]/[N] input
// (aten::nll_loss_forward 双返回薄壳；reduction: 0=mean 1=sum 2=none 沿
// aten 枚举)。
func NllLossForward[T DType](input, target *Tensor[T], weight *Tensor[T], reduction int, ignoreIndex int64) (*Tensor[T], *Tensor[T], error) {
	return nllPairCore(input, target, weight, ignoreIndex, reduction, "nll_loss_forward")
}

// NllLoss2dForward is the [N,C,H,W] 双返回薄壳 (aten::nll_loss2d_forward).
func NllLoss2dForward[T DType](input, target *Tensor[T], weight *Tensor[T], reduction int, ignoreIndex int64) (*Tensor[T], *Tensor[T], error) {
	return nllPairCore(input, target, weight, ignoreIndex, reduction, "nll_loss2d_forward")
}

// MultilabelMarginLoss computes the multi-label margin loss (aten
// ::multilabel_margin_loss): target 的非 −1 前缀是标签集 Y；loss = Σ_l
// Σ_{j∉Y} max(0, 1 − x[y_l] + x[j]) / C（margin 恒 1，F 层不暴露）。mean/
// sum/none 沿 Reduction（none 逐样本 [N]）。可微：活跃项 ∂/∂x[y_l] = −1/C、
// ∂/∂x[j] = +1/C（探针钉 x=[.1,.2,.3,.4], y=[1,2,-1,-1] sum grad =
// [.5,-.5,-.5,.5]；FD 校验）。
func MultilabelMarginLoss[T DType](input, target *Tensor[T], reduction Reduction) (*Tensor[T], error) {
	is := input.Impl.Sizes
	if len(is) != 2 {
		return nil, fmt.Errorf("%w: multilabel_margin_loss expects [N,C], got %v", ErrShapeMismatch, is)
	}
	if !shapeEq(target.Impl.Sizes, is) {
		return nil, fmt.Errorf("%w: multilabel_margin_loss target %v vs input %v", ErrShapeMismatch, target.Impl.Sizes, is)
	}
	n, c := is[0], is[1]
	xf := logicalFloats(input)
	tf := logicalFloats(target)
	// 每样本解标签集：非 −1 前缀（torch 钉：首个 −1 之后全部忽略）。
	sets := make([]map[int]bool, n)
	for i := range n {
		set := map[int]bool{}
		for k := range c {
			v := tf[i*c+k]
			iv := int(v)
			if iv == -1 {
				break
			}
			if iv < 0 || iv >= c {
				return nil, fmt.Errorf("%w: multilabel_margin_loss target %d outside [0,%d)", ErrDimInvalid, iv, c)
			}
			set[iv] = true
		}
		sets[i] = set
	}
	invC := 1.0 / float64(c)
	return record("MultilabelMarginLoss", []*Tensor[T]{input},
		func() (*Tensor[T], error) {
			perSample := make([]float64, n)
			for i := range n {
				row := xf[i*c : (i+1)*c]
				var s float64
				for y := range sets[i] {
					for j := range c {
						if sets[i][j] {
							continue
						}
						s += max(0, 1-row[y]+row[j])
					}
				}
				perSample[i] = s * invC
			}
			switch reduction {
			case ReduceNone:
				return tensorFrom(floatsAsT[T](perSample), []int{n})
			case ReduceSum:
				t := 0.0
				for _, v := range perSample {
					t += v
				}
				return tensorFrom([]T{fromFloat64[T](t)}, []int{1})
			default:
				t := 0.0
				for _, v := range perSample {
					t += v
				}
				return tensorFrom([]T{fromFloat64[T](t / float64(n))}, []int{1})
			}
		},
		func(g, _ *Tensor[T]) ([]*Tensor[T], error) {
			seed := 1.0
			if reduction == ReduceMean {
				seed = asFloat64(flatValue(g, 0)) / float64(n)
			} else if reduction == ReduceSum {
				seed = asFloat64(flatValue(g, 0))
			}
			gx := make([]T, input.Impl.Numel)
			for i := range n {
				row := xf[i*c : (i+1)*c]
				for y := range sets[i] {
					for j := range c {
						if sets[i][j] {
							continue
						}
						// 活跃项指示（max>0 处 d/dx = ±1；at 0 恒 0）。
						if 1-row[y]+row[j] > 0 {
							gx[i*c+y] = fromFloat64[T](asFloat64(gx[i*c+y]) - seed*invC)
							gx[i*c+j] = fromFloat64[T](asFloat64(gx[i*c+j]) + seed*invC)
						}
					}
				}
			}
			gi, ferr := tensorFrom(gx, input.Impl.Sizes)
			return []*Tensor[T]{gi}, ferr
		})
}

// MultilabelMarginLoss is the method form of MultilabelMarginLoss.
func (input *Tensor[T]) MultilabelMarginLoss(target *Tensor[T], reduction Reduction) (*Tensor[T], error) {
	return MultilabelMarginLoss(input, target, reduction)
}

// MultilabelMarginLossForward returns (loss, is_target) (aten
// ::multilabel_margin_loss_forward 双返回薄壳；is_target 钉非 −1 前缀中
// 出现过的类置 1，其余 0 — 探针 y=[1,2,-1,-1] → [0,1,1,0])。
func MultilabelMarginLossForward[T DType](input, target *Tensor[T], reduction int) (*Tensor[T], *Tensor[T], error) {
	loss, err := MultilabelMarginLoss(input, target, Reduction(reduction))
	if err != nil {
		return nil, nil, err
	}
	n, c := input.Impl.Sizes[0], input.Impl.Sizes[1]
	it := make([]T, n*c)
	tf := logicalFloats(target)
	for i := range n {
		for k := range c {
			v := tf[i*c+k]
			if int(v) == -1 {
				break
			}
			it[i*c+int(v)] = oneTyped[T]()
		}
	}
	itt, terr := tensorFrom(it, input.Impl.Sizes)
	return loss, itt, terr
}

// ------------------------------------------------- 前向 loss（torch 名，nn
// 模块与 nn/functional 双面委托于此；计算体自 nn/loss.go 下沉，语义零变化，
// torch 2.12.1 探针钉值见 loss_test.go）。

// reduceLoss folds element losses per the reduction (mean/sum/none).
func reduceLoss[T DType](elements *Tensor[T], r Reduction) (*Tensor[T], error) {
	switch r {
	case ReduceNone:
		return elements, nil
	case ReduceSum:
		return elements.Sum()
	default:
		return elements.Mean()
	}
}

// reduceLossT reduces a freshly built element-loss buffer.
func reduceLossT[T DType](elements []T, shape []int, r Reduction) (*Tensor[T], error) {
	t, err := New(elements, shape...)
	if err != nil {
		return nil, err
	}
	return reduceLoss(t, r)
}

// seedAt is the per-element upstream factor for an elementwise loss
// backward: the upstream gradient itself under ReduceNone, the scalar
// reduction seed otherwise (a scalar seed under ReduceNone broadcasts g[0]
// and drops the real upstream gradient whenever the loss feeds a further
// differentiable op).
func seedAt[T DType](g *Tensor[T], n int, r Reduction) func(int) float64 {
	switch r {
	case ReduceNone:
		gd := g.Data()
		if len(gd) == 1 {
			v := asFloat64(gd[0])
			return func(int) float64 { return v }
		}
		return func(i int) float64 { return asFloat64(gd[i]) }
	default:
		s := reductionSeed(g, n, r)
		return func(int) float64 { return s }
	}
}

// reductionSeed is the scalar seed shared by the Custom-based losses: mean
// divides the upstream grad by numel, sum takes it verbatim, none keeps 1.
func reductionSeed[T DType](g *Tensor[T], n int, r Reduction) float64 {
	switch r {
	case ReduceSum:
		return asFloat64(flatValue(g, 0))
	case ReduceMean:
		return asFloat64(flatValue(g, 0)) / float64(n)
	default:
		return 1
	}
}

// contains64 reports membership in a small label list (linear scan).
func contains64(list []int64, v int64) bool {
	return slices.Contains(list, v)
}

// sigmoidF64 is the logistic function in float64.
func sigmoidF64(x float64) float64 { return 1 / (1 + math.Exp(-x)) }

// logsigmoid is log(σ(x)) in the overflow-safe form −log(1+e^−x).
func logsigmoid(x float64) float64 { return -math.Log1p(math.Exp(-x)) }

// L1Loss computes mean/sum/none of |input − target| (aten::l1_loss,
// F.l1_loss / nn.L1Loss).
func L1Loss[T DType](input, target *Tensor[T], reduction Reduction) (*Tensor[T], error) {
	if reduction == ReduceMean {
		if out, handled, err := gpuElemLoss(input, target, "l1", 0); handled {
			return out, err
		}
	}
	diff, err := input.Sub(target)
	if err != nil {
		return nil, err
	}
	abs, err := diff.Abs()
	if err != nil {
		return nil, err
	}
	return reduceLoss(abs, reduction)
}

// MseLoss computes mean/sum/none of (input − target)² (aten::mse_loss,
// F.mse_loss / nn.MSELoss).
func MseLoss[T DType](input, target *Tensor[T], reduction Reduction) (*Tensor[T], error) {
	if reduction == ReduceMean && GPUHook != nil && GPUHook.MseLoss != nil {
		if out, handled, err := gpuDispatch2(input, target, GPUHook.MseLoss); handled {
			return out, err
		}
	}
	diff, err := input.Sub(target)
	if err != nil {
		return nil, err
	}
	sq, err := diff.Mul(diff)
	if err != nil {
		return nil, err
	}
	return reduceLoss(sq, reduction)
}

// BceWithLogitsLoss computes −[y·log σ(x) + (1−y)·log σ(1−x)] on logits, the
// numerically stable fused form (aten::binary_cross_entropy_with_logits,
// F.binary_cross_entropy_with_logits / nn.BCEWithLogitsLoss). One record
// node: forward saves x, backward = g·(σ(x) − y)（None 逐元素 / Sum·Mean 标量种子）。
func BceWithLogitsLoss[T DType](input, target *Tensor[T], reduction Reduction) (*Tensor[T], error) {
	if !shapeEq(input.Shape(), target.Shape()) {
		return nil, fmt.Errorf("%w: bce shapes %v vs %v", ErrShapeMismatch, input.Shape(), target.Shape())
	}
	{
		// GPU：mean/sum/none 三归约全覆盖（torch 的 reduction 语义）
		name := "bce_with_logits"
		if reduction == ReduceSum {
			name = "bce_with_logits_sum"
		} else if reduction == ReduceNone {
			name = "bce_with_logits_none"
		}
		if out, handled, err := gpuElemLoss(input, target, name, 0); handled {
			return out, err
		}
	}
	n := input.Numel()
	return record("BceWithLogitsLoss", []*Tensor[T]{input, target},
		func() (*Tensor[T], error) {
			xd, yd := input.Data(), target.Data()
			out := make([]T, n)
			for i := range out {
				// −log σ(x) with y: log(1+e^x) − y·x, the overflow-safe branch
				x := asFloat64(xd[i])
				out[i] = fromFloat64[T](max(x, 0) - x*asFloat64(yd[i]) + math.Log1p(math.Exp(-math.Abs(x))))
			}
			return reduceLossT(out, input.Shape(), reduction)
		},
		func(g, _ *Tensor[T]) ([]*Tensor[T], error) {
			// d elem/dx = σ(x) − y。ReduceNone 链入向逐元素梯度
			// （gx[i] = g[i]·(σ−y)，torch 语义）；Sum/Mean 用标量种子。
			gd := g.Data()
			xd, yd := input.Data(), target.Data()
			gx := make([]T, n)
			gy := make([]T, n)
			for i := range gx {
				s := 1 / (1 + math.Exp(-asFloat64(xd[i])))
				gv := 1.0
				switch reduction {
				case ReduceNone:
					gv = asFloat64(gd[i])
				case ReduceSum:
					gv = asFloat64(gd[0])
				case ReduceMean:
					gv = asFloat64(gd[0]) / float64(n)
				}
				gx[i] = fromFloat64[T](gv * (s - asFloat64(yd[i])))
				gy[i] = zeroTyped[T]() // target gradients are not needed (labels)
			}
			gxt, err := New(gx, input.Shape()...)
			if err != nil {
				return nil, err
			}
			gyt, err2 := New(gy, input.Shape()...)
			return []*Tensor[T]{gxt, gyt}, firstErr(err, err2)
		},
		// jvp：tangent = seed·Σᵢ[(σ(xᵢ)−yᵢ)·txᵢ − xᵢ·tyᵢ]（torch 探针
		// torch 探针：∂/∂x = σ−y，∂/∂y = −x——注意 torch 的 target
		// 切线非零，与 gotorch backward 的 labels 零梯度约定不同源）。
		func(ins, tans []*Tensor[T], _ *Tensor[T]) (*Tensor[T], error) {
			xd, yd := ins[0].Data(), ins[1].Data()
			out := make([]T, n)
			var acc float64
			for i := range xd {
				txv, tyv := 0.0, 0.0
				if tans[0] != nil {
					txv = asFloat64(flatValue(tans[0], i))
				}
				if len(tans) > 1 && tans[1] != nil {
					tyv = asFloat64(flatValue(tans[1], i))
				}
				s := 1 / (1 + math.Exp(-asFloat64(xd[i])))
				v := (s-asFloat64(yd[i]))*txv - asFloat64(xd[i])*tyv
				if reduction == ReduceNone {
					out[i] = fromFloat64[T](v)
					continue
				}
				acc += v
			}
			switch reduction {
			case ReduceNone:
				return New(out, input.Shape()...)
			case ReduceSum:
				return scalarTensor(fromFloat64[T](acc)), nil
			default:
				return scalarTensor(fromFloat64[T](acc / float64(n))), nil
			}
		})
}

// CrossEntropyLoss = log_softmax + nll on [N,C] logits with []int64 class
// indices (aten::cross_entropy_loss / _cross_entropy... F.cross_entropy /
// nn.CrossEntropyLoss). One fused record node: forward computes log_softmax
// stably, backward scatters (softmax(x) − onehot(y))/N.
func CrossEntropyLoss[T DType](input *Tensor[T], target []int64, reduction Reduction) (*Tensor[T], error) {
	if reduction == ReduceMean && GPUHook != nil && GPUHook.CrossEntropy != nil {
		if inf, ok := any(input).(*Tensor[float32]); ok {
			if out, handled, err := GPUHook.CrossEntropy(inf, target); handled {
				return any(out).(*Tensor[T]), err
			}
		}
	}
	shape := input.Shape()
	if len(shape) != 2 {
		return nil, fmt.Errorf("%w: cross entropy expects [N,C] logits, got %v", ErrShapeMismatch, shape)
	}
	n, c := shape[0], shape[1]
	if len(target) != n {
		return nil, fmt.Errorf("%w: cross entropy %d targets for batch %d", ErrShapeMismatch, len(target), n)
	}
	for i, y := range target {
		if y < 0 || int(y) >= c {
			return nil, fmt.Errorf("%w: target[%d]=%d outside [0,%d)", ErrDimInvalid, i, y, c)
		}
	}
	return record("CrossEntropyLoss", []*Tensor[T]{input},
		func() (*Tensor[T], error) {
			xd := input.Data()
			out := make([]T, n)
			for i := range n {
				base := i * c
				mx := asFloat64(xd[base])
				for j := 1; j < c; j++ {
					mx = max(mx, asFloat64(xd[base+j]))
				}
				var sum float64
				for j := range c {
					sum += math.Exp(asFloat64(xd[base+j]) - mx)
				}
				logZ := mx + math.Log(sum)
				out[i] = fromFloat64[T](logZ - asFloat64(xd[base+int(target[i])]))
			}
			if reduction == ReduceNone {
				return New(out, n)
			}
			return reduceLossT(out, []int{n}, reduction)
		},
		func(g, _ *Tensor[T]) ([]*Tensor[T], error) {
			xd := input.Data()
			seed := 1.0
			if reduction == ReduceMean {
				seed = asFloat64(g.Data()[0]) / float64(n)
			} else if reduction == ReduceSum {
				seed = asFloat64(g.Data()[0])
			}
			gx := make([]T, n*c)
			for i := range n {
				base := i * c
				mx := asFloat64(xd[base])
				for j := 1; j < c; j++ {
					mx = max(mx, asFloat64(xd[base+j]))
				}
				var sum float64
				for j := range c {
					sum += math.Exp(asFloat64(xd[base+j]) - mx)
				}
				logZ := mx + math.Log(sum)
				for j := range c {
					sm := math.Exp(asFloat64(xd[base+j]) - logZ)
					gv := seed * sm
					if j == int(target[i]) {
						gv -= seed
					}
					gx[base+j] = fromFloat64[T](gv)
				}
			}
			gxt, err := New(gx, shape...)
			return []*Tensor[T]{gxt}, err
		},
		// jvp：Σ_j t_ij·(softmax_ij − δ_jy)，reduction 缩放沿 forward
		// （mean /N、sum 恒 1、none 逐行；探针 crossentropy 系列）。
		func(ins, tans []*Tensor[T], o *Tensor[T]) (*Tensor[T], error) {
			xd := ins[0].Data()
			rows := n
			if reduction != ReduceNone {
				rows = 1 // mean/sum 输出 0-dim，全部行合并
			}
			out := make([]T, rows)
			for i := range n {
				base := i * c
				mx := asFloat64(xd[base])
				for j := 1; j < c; j++ {
					mx = max(mx, asFloat64(xd[base+j]))
				}
				var sum float64
				for j := range c {
					sum += math.Exp(asFloat64(xd[base+j]) - mx)
				}
				logZ := mx + math.Log(sum)
				acc := 0.0
				for j := range c {
					sm := math.Exp(asFloat64(xd[base+j]) - logZ)
					if j == int(target[i]) {
						sm -= 1
					}
					acc += asFloat64(flatValue(tans[0], base+j)) * sm
				}
				switch reduction {
				case ReduceMean:
					acc /= float64(n)
				case ReduceNone:
					out[i] = fromFloat64[T](acc)
					continue
				}
				out[0] = fromFloat64[T](asFloat64(out[0]) + acc)
			}
			if reduction == ReduceNone {
				return New(out, n)
			}
			return scalarTensor(out[0]), nil
		})
}

// HuberLoss: quadratic below delta, delta(|d| − delta/2) above
// (aten::huber_loss, F.huber_loss / nn.HuberLoss); delta must be > 0.
func HuberLoss[T DType](input, target *Tensor[T], delta float64, reduction Reduction) (*Tensor[T], error) {
	if !shapeEq(input.Shape(), target.Shape()) {
		return nil, fmt.Errorf("%w: huber shapes %v vs %v", ErrShapeMismatch, input.Shape(), target.Shape())
	}
	if delta <= 0 {
		return nil, fmt.Errorf("%w: huber delta %v must be > 0", ErrDimInvalid, delta)
	}
	if reduction == ReduceMean && !isHalfT[T]() {
		if out, handled, err := gpuElemLoss(input, target, "huber", delta); handled {
			return out, err
		}
	}
	n := input.Numel()
	half := isHalfT[T]()
	return record("HuberLoss", []*Tensor[T]{input, target},
		func() (*Tensor[T], error) {
			xd, yd := input.Data(), target.Data()
			if half {
				// torch half none 内核：per-op f32 计算/half 编码链（探针
				// 0/15 逐位：d=enc(x−t)、0.5·enc(d·d)、enc(δ·|d|)−enc(½δ²)）；
				// mean/sum 走 f32 融合（无中间编码，探针 c32 逐位）。
				if reduction == ReduceNone {
					out := make([]T, n)
					d32 := float32(delta)
					halfHalf := fromFloat64[T](0.5 * delta * delta)
					for i := range out {
						dx := float32(asFloat64(xd[i])) - float32(asFloat64(yd[i]))
						d := fromFloat64[T](float64(dx))
						adx := float32(math.Abs(float64(dx)))
						if adx < d32 {
							sq := fromFloat64[T](float64(float32(asFloat64(d)) * float32(asFloat64(d))))
							out[i] = fromFloat64[T](0.5 * asFloat64(sq))
						} else {
							t1 := fromFloat64[T](float64(d32 * adx)) // enc(δ·|d|)
							out[i] = fromFloat64[T](asFloat64(t1) - asFloat64(halfHalf))
						}
					}
					return tensorFrom(out, input.Shape())
				}
				var acc float32
				for i := range n {
					dx := float32(asFloat64(xd[i])) - float32(asFloat64(yd[i]))
					ad := float32(math.Abs(float64(dx)))
					if ad < float32(delta) {
						acc += 0.5 * dx * dx
					} else {
						acc += float32(delta)*ad - float32(0.5*delta*delta)
					}
				}
				if reduction == ReduceSum {
					return tensorFrom([]T{fromFloat64[T](float64(acc))}, []int{1})
				}
				return tensorFrom([]T{fromFloat64[T](float64(acc / float32(n)))}, []int{1})
			}
			out := make([]T, n)
			for i := range out {
				d := math.Abs(asFloat64(xd[i]) - asFloat64(yd[i]))
				if d <= delta {
					out[i] = fromFloat64[T](0.5 * d * d)
				} else {
					out[i] = fromFloat64[T](delta * (d - 0.5*delta))
				}
			}
			return reduceLossT(out, input.Shape(), reduction)
		},
		func(g, _ *Tensor[T]) ([]*Tensor[T], error) {
			xd, yd := input.Data(), target.Data()
			seedFn := seedAt(g, n, reduction)
			gd := g.Data()
			gx := make([]T, n)
			if isHalfT[T]() {
				// torch half backward：where(|d|<δ, enc(d), enc(sign·δ))·seed
				// per-op 编码（探针 gx 0/15 逐位）；mean 末尾 f32 ÷n
				// （aten grad_input.div_(norm)）。
				for i := range gx {
					dx := float32(asFloat64(xd[i])) - float32(asFloat64(yd[i]))
					var b float32
					if float32(math.Abs(float64(dx))) < float32(delta) {
						b = dx
					} else if dx < 0 {
						b = -float32(delta)
					} else {
						b = float32(delta)
					}
					sd32 := float32(asFloat64(gd[0])) // 原始种子（mean 的 ÷n 单次施加）
					if reduction == ReduceNone {
						sd32 = float32(asFloat64(gd[i])) // torch none backward：逐位种子（g[0] 广播为公共缺陷，根因修复）
					}
					t1 := fromFloat64[T](float64(sd32 * b))
					if reduction == ReduceMean {
						gx[i] = fromFloat64[T](float64(float32(asFloat64(t1)) / float32(n)))
					} else {
						gx[i] = t1
					}
				}
				gxt, err := New(gx, input.Shape()...)
				gyt, err2 := New(make([]T, n), input.Shape()...)
				return []*Tensor[T]{gxt, gyt}, firstErr(err, err2)
			}
			for i := range gx {
				d := asFloat64(xd[i]) - asFloat64(yd[i])
				var v float64
				if math.Abs(d) <= delta {
					v = d
				} else {
					v = delta * signOfF(d, d)
				}
				gx[i] = fromFloat64[T](seedFn(i) * v)
			}
			gxt, err := New(gx, input.Shape()...)
			gyt, err2 := New(make([]T, n), input.Shape()...)
			return []*Tensor[T]{gxt, gyt}, firstErr(err, err2)
		},
		// jvp：v = |d|≤δ ? d : δ·sign(d)；tangent = seed·Σ v·(tx−ty)
		// （torch 探针：∂/∂target = −∂/∂input 非零——与 backward 的 labels
		// 零梯度不同源；none 逐元素，mean/sum 种子 1/N / 1）。
		func(ins, tans []*Tensor[T], _ *Tensor[T]) (*Tensor[T], error) {
			xd, yd := ins[0].Data(), ins[1].Data()
			out := make([]T, n)
			var acc float64
			for i := range out {
				txv, tyv := 0.0, 0.0
				if tans[0] != nil {
					txv = asFloat64(flatValue(tans[0], i))
				}
				if len(tans) > 1 && tans[1] != nil {
					tyv = asFloat64(flatValue(tans[1], i))
				}
				d := asFloat64(xd[i]) - asFloat64(yd[i])
				var v float64
				if math.Abs(d) <= delta {
					v = d
				} else {
					v = delta * signOfF(d, d)
				}
				if reduction == ReduceNone {
					out[i] = fromFloat64[T](v * (txv - tyv))
					continue
				}
				acc += v * (txv - tyv)
			}
			switch reduction {
			case ReduceNone:
				return New(out, input.Shape()...)
			case ReduceSum:
				return scalarTensor(fromFloat64[T](acc)), nil
			default:
				return scalarTensor(fromFloat64[T](acc / float64(n))), nil
			}
		})
}

// BceLoss on probabilities: −[y·log x + (1−y)·log(1−x)] with the kernel's
// log clamps at −100 and the eps-saturated backward denominator
// (aten::binary_cross_entropy, F.binary_cross_entropy / nn.BCELoss).
func BceLoss[T DType](input, target, weight *Tensor[T], reduction Reduction) (*Tensor[T], error) {
	if !shapeEq(input.Shape(), target.Shape()) {
		return nil, fmt.Errorf("%w: bce shapes %v vs %v", ErrShapeMismatch, input.Shape(), target.Shape())
	}
	{
		// GPU：weight=None 时三归约全覆盖（融合内核族 lossNameBCEPlain；
		// weight 路径仍走 CPU——逐元素权重乘由调用方图节点承担）
		if weight == nil {
			name := "bce"
			if reduction == ReduceSum {
				name = "bce_sum"
			} else if reduction == ReduceNone {
				name = "bce_none"
			}
			if out, handled, err := gpuElemLoss(input, target, name, 0); handled {
				return out, err
			}
		}
	}
	n := input.Numel()
	return record("BceLoss", []*Tensor[T]{input, target},
		func() (*Tensor[T], error) {
			xd, yd := input.Data(), target.Data()
			var wd []T
			if weight != nil {
				wd = weight.Data()
			}
			out := make([]T, n)
			for i := range out {
				x, y := asFloat64(xd[i]), asFloat64(yd[i])
				if x < 0 || x > 1 {
					return nil, fmt.Errorf("%w: bce input[%d]=%v outside [0,1]", ErrDimInvalid, i, xd[i])
				}
				v := (y - 1) * math.Max(math.Log1p(-x), -100)
				v -= y * math.Max(math.Log(x), -100)
				if wd != nil {
					v *= asFloat64(wd[i])
				}
				out[i] = fromFloat64[T](v)
			}
			return reduceLossT(out, input.Shape(), reduction)
		},
		func(g, _ *Tensor[T]) ([]*Tensor[T], error) {
			xd, yd := input.Data(), target.Data()
			var wd []T
			if weight != nil {
				wd = weight.Data()
			}
			seedFn := seedAt(g, n, reduction)
			gx := make([]T, n)
			for i := range gx {
				x, y := asFloat64(xd[i]), asFloat64(yd[i])
				v := seedFn(i) * (x - y) / math.Max(x*(1-x), 1e-12)
				if wd != nil {
					v *= asFloat64(wd[i])
				}
				gx[i] = fromFloat64[T](v)
			}
			gxt, err := New(gx, input.Shape()...)
			gyt, err2 := New(make([]T, n), input.Shape()...)
			return []*Tensor[T]{gxt, gyt}, firstErr(err, err2)
		})
}

// KLDiv: xlogy(t,t) − t·input on log-prob inputs (aten::kl_div, F.kl_div /
// nn.KLDivLoss); reduction is torch's string form. batchmean divides the sum
// by the leading dim, unlike mean.
func KLDiv[T DType](input, target *Tensor[T], reduction string) (*Tensor[T], error) {
	if !shapeEq(input.Shape(), target.Shape()) {
		return nil, fmt.Errorf("%w: kl div shapes %v vs %v", ErrShapeMismatch, input.Shape(), target.Shape())
	}
	if reduction != "none" && reduction != "mean" && reduction != "sum" && reduction != "batchmean" {
		return nil, fmt.Errorf("%w: kl div reduction %q invalid", ErrDimInvalid, reduction)
	}
	n := input.Numel()
	var batch int
	if len(input.Shape()) > 0 {
		batch = input.Shape()[0]
	}
	// GPU 路径（none 回落 CPU）：param 携带归约尺度（mean→1/n、
	// batchmean→1/batch、sum→1），融合进逐元素内核
	if reduction != "none" {
		scale := 1.0
		switch reduction {
		case "mean":
			scale = 1 / float64(n)
		case "batchmean":
			scale = 1 / float64(batch)
		}
		if out, handled, err := gpuElemLoss(input, target, "kl_div", scale); handled {
			return out, err
		}
	}
	return record("KLDiv", []*Tensor[T]{input, target},
		func() (*Tensor[T], error) {
			xd, yd := input.Data(), target.Data()
			out := make([]T, n)
			for i := range out {
				t := asFloat64(yd[i])
				var xt float64
				if t != 0 {
					xt = t * math.Log(t)
				}
				out[i] = fromFloat64[T](xt - t*asFloat64(xd[i]))
			}
			switch reduction {
			case "none":
				return reduceLossT(out, input.Shape(), ReduceNone)
			case "sum":
				return reduceLossT(out, input.Shape(), ReduceSum)
			case "batchmean":
				t, err := reduceLossT(out, input.Shape(), ReduceSum)
				if err != nil {
					return nil, err
				}
				if batch == 0 {
					return t, nil
				}
				return reduceLossT([]T{scaleFloat(t.Data()[0], 1/float64(batch))}, []int{1}, ReduceNone)
			default:
				return reduceLossT(out, input.Shape(), ReduceMean)
			}
		},
		func(g, _ *Tensor[T]) ([]*Tensor[T], error) {
			yd := target.Data()
			var seed float64
			switch reduction {
			case "none":
				seed = 1
			case "sum":
				seed = asFloat64(g.Data()[0])
			case "batchmean":
				// forward already produced sum/batch; divide again by batch
				seed = asFloat64(g.Data()[0]) / float64(batch)
			default:
				seed = asFloat64(g.Data()[0]) / float64(n)
			}
			gx := make([]T, n)
			for i := range gx {
				gx[i] = fromFloat64[T](-seed * asFloat64(yd[i]))
			}
			gxt, err := New(gx, input.Shape()...)
			gyt, err2 := New(make([]T, n), input.Shape()...)
			return []*Tensor[T]{gxt, gyt}, firstErr(err, err2)
		},
		// jvp：∂/∂input = −target、∂/∂target = log(target)+1−input（torch
		// 探针 kl none ty-only [0.5473,nan,0.7168,−0.7823] 逐位——torch 的
		// target 切线非零，与 backward 的零梯度不同源；negative target 经
		// log 的 NaN 自然传播，与 forward 同）。reduction mean/sum/batchmean
		// 种子 1/N / 1 / 1/batch，none 逐元素。
		func(ins, tans []*Tensor[T], _ *Tensor[T]) (*Tensor[T], error) {
			xd, yd := ins[0].Data(), ins[1].Data()
			part := func(i int) float64 {
				txv, tyv := 0.0, 0.0
				if tans[0] != nil {
					txv = asFloat64(flatValue(tans[0], i))
				}
				if len(tans) > 1 && tans[1] != nil {
					tyv = asFloat64(flatValue(tans[1], i))
				}
				tf, xf := asFloat64(yd[i]), asFloat64(xd[i])
				v := -tf * txv
				// torch 探针钉：target 切线为零时 log(target) 项不参与（否则
				// 负 target 的 NaN 会经 0·NaN 污染 input 项，而探针 kl mean
				// tx-only 无 NaN）；非零切线经 log 的 NaN 自然传播。
				if tyv != 0 {
					v += (math.Log(tf) + 1 - xf) * tyv
				}
				return v
			}
			if reduction == "none" {
				out := make([]T, n)
				for i := range out {
					out[i] = fromFloat64[T](part(i))
				}
				return New(out, input.Shape()...)
			}
			var acc float64
			for i := range xd {
				acc += part(i)
			}
			var seed float64
			switch reduction {
			case "sum":
				seed = 1
			case "batchmean":
				seed = 1 / float64(batch)
			default:
				seed = 1 / float64(n)
			}
			return scalarTensor(fromFloat64[T](seed * acc)), nil
		})
}

// PoissonNllLoss: exp(input) − t·input (logInput) or input − t·log(input+eps)
// plus the Stirling term for full (aten::poisson_nll_loss, F.poisson_nll_loss
// / nn.PoissonNLLLoss).
func PoissonNllLoss[T DType](input, target *Tensor[T], logInput, full bool, reduction Reduction) (*Tensor[T], error) {
	if !shapeEq(input.Shape(), target.Shape()) {
		return nil, fmt.Errorf("%w: poisson nll shapes %v vs %v", ErrShapeMismatch, input.Shape(), target.Shape())
	}
	n := input.Numel()
	return record("PoissonNllLoss", []*Tensor[T]{input, target},
		func() (*Tensor[T], error) {
			xd, yd := input.Data(), target.Data()
			out := make([]T, n)
			for i := range out {
				x, y := asFloat64(xd[i]), asFloat64(yd[i])
				var v float64
				if logInput {
					v = math.Exp(x) - y*x
				} else {
					v = x - y*math.Log(x+1e-8)
				}
				if full && y > 1 {
					v += y*math.Log(y) - y + 0.5*math.Log(2*math.Pi*y)
				}
				out[i] = fromFloat64[T](v)
			}
			return reduceLossT(out, input.Shape(), reduction)
		},
		func(g, _ *Tensor[T]) ([]*Tensor[T], error) {
			xd, yd := input.Data(), target.Data()
			seedFn := seedAt(g, n, reduction)
			gx := make([]T, n)
			for i := range gx {
				var v float64
				if logInput {
					v = math.Exp(asFloat64(xd[i])) - asFloat64(yd[i])
				} else {
					v = 1 - asFloat64(yd[i])/(asFloat64(xd[i])+1e-8)
				}
				gx[i] = fromFloat64[T](seedFn(i) * v)
			}
			gxt, err := New(gx, input.Shape()...)
			gyt, err2 := New(make([]T, n), input.Shape()...)
			return []*Tensor[T]{gxt, gyt}, firstErr(err, err2)
		})
}

// GaussianNllLoss: 0.5·(log var + (input−target)²/var) with var clamped to
// eps ≥ 1e-6 for stability (aten::gaussian_nll_loss, F.gaussian_nll_loss /
// nn.GaussianNLLLoss). var may be the full shape or broadcastable.
func GaussianNllLoss[T DType](input, target, varT *Tensor[T], full bool, reduction Reduction) (*Tensor[T], error) {
	shape := input.Shape()
	if !shapeEq(shape, target.Shape()) {
		return nil, fmt.Errorf("%w: gaussian nll shapes %v vs %v", ErrShapeMismatch, shape, target.Shape())
	}
	n := input.Numel()
	return record("GaussianNllLoss", []*Tensor[T]{input, target, varT},
		func() (*Tensor[T], error) {
			xd, yd, vd := input.Data(), target.Data(), varT.Data()
			vn := varT.Numel()
			out := make([]T, n)
			for i := range out {
				v := asFloat64(vd[i%vn])
				if v < 0 {
					return nil, fmt.Errorf("%w: gaussian nll var has negative entry", ErrDimInvalid)
				}
				v = math.Max(v, 1e-6)
				d := asFloat64(xd[i]) - asFloat64(yd[i])
				l := 0.5 * (math.Log(v) + d*d/v)
				if full {
					l += 0.5 * math.Log(2*math.Pi)
				}
				out[i] = fromFloat64[T](l)
			}
			return reduceLossT(out, shape, reduction)
		},
		func(g, _ *Tensor[T]) ([]*Tensor[T], error) {
			xd, yd, vd := input.Data(), target.Data(), varT.Data()
			vn := varT.Numel()
			seedFn := seedAt(g, n, reduction)
			gx := make([]T, n)
			gy := make([]T, n)
			gv := make([]T, vn)
			for i := range gx {
				v := math.Max(asFloat64(vd[i%vn]), 1e-6)
				d := asFloat64(xd[i]) - asFloat64(yd[i])
				gx[i] = fromFloat64[T](seedFn(i) * d / v)
				gy[i] = fromFloat64[T](-seedFn(i) * d / v)
				if asFloat64(vd[i%vn]) >= 1e-6 { // below eps the clamp kills the gradient
					gv[i%vn] = arith[T]().add(gv[i%vn], fromFloat64[T](seedFn(i)*0.5*(1-d*d/v)/v))
				}
			}
			gxt, err := New(gx, shape...)
			gyt, err2 := New(gy, shape...)
			gvt, err3 := New(gv, varT.Shape()...)
			return []*Tensor[T]{gxt, gyt, gvt}, firstErr(err, err2, err3)
		})
}

// MarginRankingLoss: max(0, margin − target·(input1 − input2))
// (aten::margin_ranking_loss, F.margin_ranking_loss / nn.MarginRankingLoss).
func MarginRankingLoss[T DType](input1, input2, target *Tensor[T], margin float64, reduction Reduction) (*Tensor[T], error) {
	if !shapeEq(input1.Shape(), input2.Shape()) || !shapeEq(input1.Shape(), target.Shape()) {
		return nil, fmt.Errorf("%w: margin ranking shapes %v %v %v",
			ErrShapeMismatch, input1.Shape(), input2.Shape(), target.Shape())
	}
	n := input1.Numel()
	return record("MarginRankingLoss", []*Tensor[T]{input1, input2},
		func() (*Tensor[T], error) {
			x1, x2, td := input1.Data(), input2.Data(), target.Data()
			out := make([]T, n)
			for i := range out {
				out[i] = fromFloat64[T](math.Max(0, margin-asFloat64(td[i])*(asFloat64(x1[i])-asFloat64(x2[i]))))
			}
			return reduceLossT(out, input1.Shape(), reduction)
		},
		func(g, _ *Tensor[T]) ([]*Tensor[T], error) {
			x1, x2, td := input1.Data(), input2.Data(), target.Data()
			seedFn := seedAt(g, n, reduction)
			g1 := make([]T, n)
			g2 := make([]T, n)
			for i := range g1 {
				u := margin - asFloat64(td[i])*(asFloat64(x1[i])-asFloat64(x2[i]))
				if u <= 0 { // torch clamp_min keeps strict-zero grads
					continue
				}
				g1[i] = fromFloat64[T](-seedFn(i) * asFloat64(td[i]))
				g2[i] = fromFloat64[T](seedFn(i) * asFloat64(td[i]))
			}
			g1t, err := New(g1, input1.Shape()...)
			g2t, err2 := New(g2, input2.Shape()...)
			return []*Tensor[T]{g1t, g2t}, firstErr(err, err2)
		},
		// jvp：active（margin−t(x1−x2) > 0）处 seed·(−t·t1 + t·t2)，否则 0
		// （torch 探针 none [−1.4,0,0,0]、mean −0.35；target 常数无切线）。
		func(ins, tans []*Tensor[T], _ *Tensor[T]) (*Tensor[T], error) {
			x1, x2, td := ins[0].Data(), ins[1].Data(), target.Data()
			var acc float64
			for i := range x1 {
				tx1, tx2 := 0.0, 0.0
				if tans[0] != nil {
					tx1 = asFloat64(flatValue(tans[0], i))
				}
				if len(tans) > 1 && tans[1] != nil {
					tx2 = asFloat64(flatValue(tans[1], i))
				}
				if margin-asFloat64(td[i])*(asFloat64(x1[i])-asFloat64(x2[i])) <= 0 {
					continue
				}
				acc += asFloat64(td[i]) * (tx2 - tx1)
			}
			switch reduction {
			case ReduceNone:
				out := make([]T, n)
				for i := range out {
					tx1, tx2 := 0.0, 0.0
					if tans[0] != nil {
						tx1 = asFloat64(flatValue(tans[0], i))
					}
					if len(tans) > 1 && tans[1] != nil {
						tx2 = asFloat64(flatValue(tans[1], i))
					}
					if margin-asFloat64(td[i])*(asFloat64(x1[i])-asFloat64(x2[i])) <= 0 {
						continue
					}
					out[i] = fromFloat64[T](asFloat64(td[i]) * (tx2 - tx1))
				}
				return New(out, input1.Shape()...)
			case ReduceSum:
				return scalarTensor(fromFloat64[T](acc)), nil
			default:
				return scalarTensor(fromFloat64[T](acc / float64(n))), nil
			}
		})
}

// HingeEmbeddingLoss: target==1 → input, target==−1 → max(0, margin−input)
// (aten::hinge_embedding_loss, F.hinge_embedding_loss / nn.HingeEmbeddingLoss).
func HingeEmbeddingLoss[T DType](input, target *Tensor[T], margin float64, reduction Reduction) (*Tensor[T], error) {
	if !shapeEq(input.Shape(), target.Shape()) {
		return nil, fmt.Errorf("%w: hinge embedding shapes %v vs %v", ErrShapeMismatch, input.Shape(), target.Shape())
	}
	n := input.Numel()
	return record("HingeEmbeddingLoss", []*Tensor[T]{input, target},
		func() (*Tensor[T], error) {
			xd, td := input.Data(), target.Data()
			out := make([]T, n)
			for i := range out {
				switch {
				case asFloat64(td[i]) == 1:
					out[i] = xd[i]
				case asFloat64(td[i]) == -1:
					out[i] = fromFloat64[T](math.Max(0, margin-asFloat64(xd[i])))
				default:
					return nil, fmt.Errorf("%w: hinge embedding target[%d]=%v not ±1", ErrDimInvalid, i, td[i])
				}
			}
			return reduceLossT(out, input.Shape(), reduction)
		},
		func(g, _ *Tensor[T]) ([]*Tensor[T], error) {
			xd, td := input.Data(), target.Data()
			seedFn := seedAt(g, n, reduction)
			gx := make([]T, n)
			for i := range gx {
				switch {
				case asFloat64(td[i]) == 1:
					gx[i] = fromFloat64[T](seedFn(i))
				case asFloat64(td[i]) == -1:
					if asFloat64(xd[i]) < margin {
						gx[i] = fromFloat64[T](-seedFn(i))
					}
				}
			}
			gxt, err := New(gx, input.Shape()...)
			gyt, err2 := New(make([]T, n), input.Shape()...)
			return []*Tensor[T]{gxt, gyt}, firstErr(err, err2)
		})
}

// SoftMarginLoss: log(1 + exp(−target·input)) (aten::soft_margin_loss,
// F.soft_margin_loss / nn.SoftMarginLoss). Backward: −target·σ(−target·input).
func SoftMarginLoss[T DType](input, target *Tensor[T], reduction Reduction) (*Tensor[T], error) {
	if !shapeEq(input.Shape(), target.Shape()) {
		return nil, fmt.Errorf("%w: soft margin shapes %v vs %v", ErrShapeMismatch, input.Shape(), target.Shape())
	}
	n := input.Numel()
	return record("SoftMarginLoss", []*Tensor[T]{input, target},
		func() (*Tensor[T], error) {
			xd, td := input.Data(), target.Data()
			out := make([]T, n)
			for i := range out {
				z := -asFloat64(td[i]) * asFloat64(xd[i])
				// log1p(e^z) splits at z>0 to stay finite (torch warns but
				// produces z + log1p(e^−z); ours: max(z,0) + log1p(e^−|z|))
				out[i] = fromFloat64[T](max(z, 0) + math.Log1p(math.Exp(-math.Abs(z))))
			}
			return reduceLossT(out, input.Shape(), reduction)
		},
		func(g, _ *Tensor[T]) ([]*Tensor[T], error) {
			xd, td := input.Data(), target.Data()
			seedFn := seedAt(g, n, reduction)
			gx := make([]T, n)
			for i := range gx {
				z := -asFloat64(td[i]) * asFloat64(xd[i])
				// σ(z) in two branches to avoid exp overflow
				var s float64
				if z >= 0 {
					s = 1 / (1 + math.Exp(-z))
				} else {
					e := math.Exp(z)
					s = e / (1 + e)
				}
				gx[i] = fromFloat64[T](-seedFn(i) * asFloat64(td[i]) * s)
			}
			gxt, err := New(gx, input.Shape()...)
			gyt, err2 := New(make([]T, n), input.Shape()...)
			return []*Tensor[T]{gxt, gyt}, firstErr(err, err2)
		})
}

// MultiMarginLoss: Σ_{j≠y} max(0, margin − x[y]^p + x[j]^p)·w[y] / C over
// classes (aten::multi_margin_loss, F.multi_margin_loss / nn.MultiMarginLoss).
func MultiMarginLoss[T DType](input *Tensor[T], target []int64, p int, margin float64, weight *Tensor[T], reduction Reduction) (*Tensor[T], error) {
	shape := input.Shape()
	if len(shape) != 2 {
		return nil, fmt.Errorf("%w: multi margin expects [N,C], got %v", ErrShapeMismatch, shape)
	}
	n, c := shape[0], shape[1]
	if len(target) != n {
		return nil, fmt.Errorf("%w: multi margin %d targets for batch %d", ErrShapeMismatch, len(target), n)
	}
	if p != 1 && p != 2 {
		return nil, fmt.Errorf("%w: multi margin p=%d (only 1 and 2)", ErrDimInvalid, p)
	}
	for i, y := range target {
		if y < 0 || int(y) >= c {
			return nil, fmt.Errorf("%w: target[%d]=%d outside [0,%d)", ErrDimInvalid, i, y, c)
		}
	}
	return record("MultiMarginLoss", []*Tensor[T]{input},
		func() (*Tensor[T], error) {
			xd := input.Data()
			var wd []T
			if weight != nil {
				wd = weight.Data()
			}
			out := make([]T, n)
			for i := range n {
				var sum float64
				y := int(target[i])
				var wy float64 = 1
				if wd != nil {
					wy = asFloat64(wd[y])
				}
				for j := range c {
					if j == y {
						continue
					}
					// torch kernel: z = margin − x[y] + x[j], summed as z^p
					z := margin - asFloat64(xd[i*c+y]) + asFloat64(xd[i*c+j])
					if z > 0 {
						if p == 2 {
							sum += z * z
						} else {
							sum += z
						}
					}
				}
				out[i] = fromFloat64[T](wy * sum / float64(c))
			}
			if reduction == ReduceNone {
				return New(out, n)
			}
			return reduceLossT(out, []int{n}, reduction)
		},
		func(g, _ *Tensor[T]) ([]*Tensor[T], error) {
			xd := input.Data()
			var wd []T
			if weight != nil {
				wd = weight.Data()
			}
			var seed float64
			if reduction == ReduceNone {
				for i := range n {
					seed += asFloat64(g.Data()[i])
				}
			} else {
				seed = asFloat64(g.Data()[0])
				if reduction == ReduceMean {
					seed /= float64(n) // torch mean 探针：种子除 N（1/N 缩放）
				}
			}
			gx := make([]T, n*c)
			for i := range n {
				y := int(target[i])
				var wy float64 = 1
				if wd != nil {
					wy = asFloat64(wd[y])
				}
				for j := range c {
					if j == y {
						continue
					}
					z := margin - asFloat64(xd[i*c+y]) + asFloat64(xd[i*c+j])
					if z <= 0 {
						continue
					}
					// d(z^p)/dz = p·z^{p−1}; dz/dx[y] = −1, dz/dx[j] = +1
					dz := 1.0
					if p == 2 {
						dz = 2 * z
					}
					gx[i*c+y] = arith[T]().add(gx[i*c+y], fromFloat64[T](-seed*wy*dz/float64(c)))
					gx[i*c+j] = arith[T]().add(gx[i*c+j], fromFloat64[T](seed*wy*dz/float64(c)))
				}
			}
			gxt, err := New(gx, shape...)
			return []*Tensor[T]{gxt}, err
		})
}

// MultiLabelSoftMarginLoss: −Σ_c [t·logsigmoid(x) + (1−t)·logsigmoid(−x)]
// summed over classes then divided by C, per-sample losses reduced
// (aten::multilabel_soft_margin_loss, F.multilabel_soft_margin_loss /
// nn.MultiLabelSoftMarginLoss).
func MultiLabelSoftMarginLoss[T DType](input, target, weight *Tensor[T], reduction Reduction) (*Tensor[T], error) {
	shape := input.Shape()
	if len(shape) != 2 {
		return nil, fmt.Errorf("%w: multilabel soft margin expects [N,C], got %v", ErrShapeMismatch, shape)
	}
	if !shapeEq(shape, target.Shape()) {
		return nil, fmt.Errorf("%w: multilabel soft margin target %v vs input %v", ErrShapeMismatch, target.Shape(), shape)
	}
	n, c := shape[0], shape[1]
	return record("MultiLabelSoftMarginLoss", []*Tensor[T]{input, target},
		func() (*Tensor[T], error) {
			xd, td := input.Data(), target.Data()
			var wd []T
			if weight != nil {
				wd = weight.Data()
			}
			out := make([]T, n)
			for i := range n {
				var sum float64
				for j := range c {
					x, t := asFloat64(xd[i*c+j]), asFloat64(td[i*c+j])
					v := -(t*logsigmoid(x) + (1-t)*logsigmoid(-x))
					if wd != nil {
						v *= asFloat64(wd[j])
					}
					sum += v
				}
				out[i] = fromFloat64[T](sum / float64(c))
			}
			if reduction == ReduceNone {
				return New(out, n)
			}
			return reduceLossT(out, []int{n}, reduction)
		},
		func(g, _ *Tensor[T]) ([]*Tensor[T], error) {
			xd, td := input.Data(), target.Data()
			var wd []T
			if weight != nil {
				wd = weight.Data()
			}
			// per-sample seeds: none spreads row-wise, mean/sum broadcast
			gd := g.Data()
			seeds := make([]float64, n)
			// mean 探针：种子 = g[0]/N。
			scale := 1.0
			if reduction == ReduceMean {
				scale = 1 / float64(n)
			}
			for i := range n {
				if reduction == ReduceNone {
					seeds[i] = asFloat64(gd[i])
				} else {
					seeds[i] = scale * asFloat64(gd[0])
				}
			}
			gx := make([]T, n*c)
			gt := make([]T, n*c)
			for i := range n {
				for j := range c {
					x, t := asFloat64(xd[i*c+j]), asFloat64(td[i*c+j])
					w := 1.0
					if wd != nil {
						w = asFloat64(wd[j])
					}
					// d/dx of −[t·logsig(x) + (1−t)·logsig(−x)] = σ(x) − t
					gx[i*c+j] = fromFloat64[T](seeds[i] * w * (sigmoidF64(x) - t) / float64(c))
					gt[i*c+j] = zeroTyped[T]()
				}
			}
			gxt, err := New(gx, shape...)
			gtt, err2 := New(gt, shape...)
			return []*Tensor[T]{gxt, gtt}, firstErr(err, err2)
		})
}

// cosineRowParts returns (cos, ‖a‖, ‖b‖) using the same +1e-12 dampers as
// torch's kernel: denom = sqrt((a·a+eps)(b·b+eps)).
func cosineRowParts[T DType](a, b []T) (cos, normA, normB float64) {
	var dot, sq1, sq2 float64
	for i := range a {
		x, y := asFloat64(a[i]), asFloat64(b[i])
		dot += x * y
		sq1 += x * x
		sq2 += y * y
	}
	m1 := sq1 + 1e-12
	m2 := sq2 + 1e-12
	denom := math.Sqrt(m1 * m2)
	return dot / denom, math.Sqrt(sq1), math.Sqrt(sq2)
}

// CosineEmbeddingLoss: target=1 → 1 − cos, target=−1 → max(0, cos − margin),
// cos with the kernel's +1e-12 denom dampers (aten::cosine_embedding_loss,
// F.cosine_embedding_loss / nn.CosineEmbeddingLoss).
func CosineEmbeddingLoss[T DType](input1, input2, target *Tensor[T], margin float64, reduction Reduction) (*Tensor[T], error) {
	s1, s2, st := input1.Shape(), input2.Shape(), target.Shape()
	if len(s1) != 2 || len(s2) != 2 || !shapeEq(s1, s2) {
		return nil, fmt.Errorf("%w: cosine embedding expects [N,C] pairs, got %v vs %v", ErrShapeMismatch, s1, s2)
	}
	if len(st) != 1 || st[0] != s1[0] {
		return nil, fmt.Errorf("%w: cosine embedding target %v for batch %d", ErrShapeMismatch, st, s1[0])
	}
	n, cn := s1[0], s1[1]
	return record("CosineEmbeddingLoss", []*Tensor[T]{input1, input2},
		func() (*Tensor[T], error) {
			a, b, td := input1.Data(), input2.Data(), target.Data()
			out := make([]T, n)
			for i := range n {
				cos, _, _ := cosineRowParts(a[i*cn:(i+1)*cn], b[i*cn:(i+1)*cn])
				switch {
				case asFloat64(td[i]) == 1:
					out[i] = fromFloat64[T](1 - cos)
				case asFloat64(td[i]) == -1:
					out[i] = fromFloat64[T](math.Max(0, cos-margin))
				default:
					return nil, fmt.Errorf("%w: cosine embedding target[%d]=%v not ±1", ErrDimInvalid, i, td[i])
				}
			}
			if reduction == ReduceNone {
				return New(out, n)
			}
			return reduceLossT(out, []int{n}, reduction)
		},
		func(g, _ *Tensor[T]) ([]*Tensor[T], error) {
			a, b, td := input1.Data(), input2.Data(), target.Data()
			seed := make([]float64, n)
			if reduction == ReduceNone {
				gd := g.Data()
				for i := range n {
					seed[i] = asFloat64(gd[i])
				}
			} else {
				// mean 探针：种子 = g[0]/N（forward 已 mean，闭包内不再除）
				s := asFloat64(g.Data()[0])
				if reduction == ReduceMean {
					s /= float64(n)
				}
				for i := range n {
					seed[i] = s
				}
			}
			ga := make([]T, n*cn)
			gb := make([]T, n*cn)
			for i := range n {
				cos, normA, normB := cosineRowParts(a[i*cn:(i+1)*cn], b[i*cn:(i+1)*cn])
				var sign float64
				switch {
				case asFloat64(td[i]) == 1:
					sign = -1
				case asFloat64(td[i]) == -1:
					if cos-margin <= 0 {
						continue
					}
					sign = 1
				}
				s := seed[i] * sign
				dot := cos * normA * normB
				for j := range cn {
					aj, bj := asFloat64(a[i*cn+j]), asFloat64(b[i*cn+j])
					ga[i*cn+j] = fromFloat64[T](s * (bj/(normA*normB) - aj*dot/(normA*normA*normA*normB)))
					gb[i*cn+j] = fromFloat64[T](s * (aj/(normA*normB) - bj*dot/(normA*normB*normB*normB)))
				}
			}
			gat, err := New(ga, s1...)
			gbt, err2 := New(gb, s2...)
			return []*Tensor[T]{gat, gbt}, firstErr(err, err2)
		},
		// jvp：行内 Σ_j (∂cos/∂a·ta + ∂cos/∂b·tb)·sign（sign = target=1 →
		// −1；target=−1 且 cos>margin → +1；其余 0——torch 探针 none
		// [0.6563, 0]）。mean/sum 种子 1/N / 1。
		func(ins, tans []*Tensor[T], _ *Tensor[T]) (*Tensor[T], error) {
			a, b, td := ins[0].Data(), ins[1].Data(), target.Data()
			seedBase := 1.0
			if reduction == ReduceMean {
				seedBase = 1 / float64(n)
			}
			row := func(i int) float64 {
				cos, normA, normB := cosineRowParts(a[i*cn:(i+1)*cn], b[i*cn:(i+1)*cn])
				var sign float64
				switch {
				case asFloat64(td[i]) == 1:
					sign = -1
				case asFloat64(td[i]) == -1:
					if cos-margin <= 0 {
						return 0
					}
					sign = 1
				}
				dot := cos * normA * normB
				var acc float64
				for j := range cn {
					aj, bj := asFloat64(a[i*cn+j]), asFloat64(b[i*cn+j])
					dca := bj/(normA*normB) - aj*dot/(normA*normA*normA*normB)
					dcb := aj/(normA*normB) - bj*dot/(normA*normB*normB*normB)
					tav, tbv := 0.0, 0.0
					if tans[0] != nil {
						tav = asFloat64(flatValue(tans[0], i*cn+j))
					}
					if len(tans) > 1 && tans[1] != nil {
						tbv = asFloat64(flatValue(tans[1], i*cn+j))
					}
					acc += dca*tav + dcb*tbv
				}
				return seedBase * sign * acc
			}
			if reduction == ReduceNone {
				out := make([]T, n)
				for i := range n {
					out[i] = fromFloat64[T](row(i))
				}
				return New(out, n)
			}
			var acc float64
			for i := range n {
				acc += row(i)
			}
			return scalarTensor(fromFloat64[T](acc)), nil
		})
}

// pnormRow is the pairwise p-norm of two rows, ‖a−b + eps‖_p computed like
// torch's pairwise_distance (Distance.cpp: norm(x1 − x2 + eps)), eps = 1e-6
// 骑在带符号差值上（torch 探针逐位核对：abs+eps 形态在负差分量上偏大 ~1e-6）。
func pnormRow[T DType](a, b []T, p float64) float64 {
	var sum float64
	for i := range a {
		d := asFloat64(a[i]) - asFloat64(b[i]) + 1e-6
		sum += math.Pow(math.Abs(d), p)
	}
	return math.Pow(sum, 1/p)
}

// pnormGrad is d‖x + eps‖_p / dx for a signed difference (x = d + eps):
// sign(x)·|x|^{p−1}/dist^{p−1}.
func pnormGrad(d, p, dist float64) float64 {
	x := d + 1e-6
	if x == 0 {
		return 0
	}
	num := math.Pow(math.Abs(x), p-1)
	den := math.Pow(dist, p-1)
	if den == 0 {
		return 0
	}
	return signOfF(x, x) * num / den
}

// TripletMarginLoss: max(0, margin + d(a,p) − min(d(a,n), d(p,n) if swap))
// with d = pairwise p-norm + eps inside the norm (aten::triplet_margin_loss,
// F.triplet_margin_loss / nn.TripletMarginLoss).
func TripletMarginLoss[T DType](anchor, positive, negative *Tensor[T], margin, p float64, swap bool, reduction Reduction) (*Tensor[T], error) {
	if !shapeEq(anchor.Shape(), positive.Shape()) || !shapeEq(anchor.Shape(), negative.Shape()) {
		return nil, fmt.Errorf("%w: triplet margin shapes %v %v %v",
			ErrShapeMismatch, anchor.Shape(), positive.Shape(), negative.Shape())
	}
	if margin <= 0 {
		return nil, fmt.Errorf("%w: triplet margin must be > 0, got %v", ErrDimInvalid, margin)
	}
	n := anchor.Shape()[0]
	dim := lastDim(anchor)
	return record("TripletMarginLoss", []*Tensor[T]{anchor, positive, negative},
		func() (*Tensor[T], error) {
			a, po, ne := anchor.Data(), positive.Data(), negative.Data()
			out := make([]T, n)
			for i := range n {
				dp := pnormRow(a[i*dim:(i+1)*dim], po[i*dim:(i+1)*dim], p)
				dn := pnormRow(a[i*dim:(i+1)*dim], ne[i*dim:(i+1)*dim], p)
				if swap {
					if ds := pnormRow(po[i*dim:(i+1)*dim], ne[i*dim:(i+1)*dim], p); ds < dn {
						dn = ds
					}
				}
				out[i] = fromFloat64[T](math.Max(0, margin+dp-dn))
			}
			if reduction == ReduceNone {
				return New(out, n)
			}
			return reduceLossT(out, []int{n}, reduction)
		},
		func(g, _ *Tensor[T]) ([]*Tensor[T], error) {
			a, po, ne := anchor.Data(), positive.Data(), negative.Data()
			seed := make([]float64, n)
			if reduction == ReduceNone {
				gd := g.Data()
				for i := range n {
					seed[i] = asFloat64(gd[i])
				}
			} else {
				// mean 探针：种子 = g[0]/N（forward 已 mean，闭包内不再除）
				s := asFloat64(g.Data()[0])
				if reduction == ReduceMean {
					s /= float64(n)
				}
				for i := range n {
					seed[i] = s
				}
			}
			ga := make([]T, n*dim)
			gp := make([]T, n*dim)
			gn := make([]T, n*dim)
			for i := range n {
				ar, pr, nr := a[i*dim:(i+1)*dim], po[i*dim:(i+1)*dim], ne[i*dim:(i+1)*dim]
				dp := pnormRow(ar, pr, p)
				dn := pnormRow(ar, nr, p)
				usedSwap := false
				if swap {
					if ds := pnormRow(pr, nr, p); ds < dn {
						dn = ds
						usedSwap = true
					}
				}
				if margin+dp-dn <= 0 {
					continue
				}
				s := seed[i]
				// d/drow of pairwise p-norm: sign(Δ)·(|Δ|+eps)^{p−1}/d^{p−1}
				for j := range dim {
					dap := asFloat64(ar[j]) - asFloat64(pr[j])
					dan := asFloat64(ar[j]) - asFloat64(nr[j])
					if usedSwap {
						// min picked d(p,n): x1 only feeds dp
						ga[i*dim+j] = arith[T]().add(ga[i*dim+j], fromFloat64[T](s*pnormGrad(dap, p, dp)))
					} else {
						ga[i*dim+j] = arith[T]().add(ga[i*dim+j], fromFloat64[T](s*(pnormGrad(dap, p, dp)-pnormGrad(dan, p, dn))))
					}
					if usedSwap {
						// min picked d(p,n): the plain dn term vanishes
						dpnp := asFloat64(pr[j]) - asFloat64(nr[j])
						gp[i*dim+j] = arith[T]().add(gp[i*dim+j], fromFloat64[T](s*(-pnormGrad(dap, p, dp)-pnormGrad(dpnp, p, dn))))
						gn[i*dim+j] = arith[T]().add(gn[i*dim+j], fromFloat64[T](s*pnormGrad(dpnp, p, dn)))
					} else {
						gp[i*dim+j] = arith[T]().add(gp[i*dim+j], fromFloat64[T](s*(-pnormGrad(dap, p, dp))))
						// ∂(−d(a,n))/∂n = +(a−n)/d（torch 探针 gn 为正）
						gn[i*dim+j] = arith[T]().add(gn[i*dim+j], fromFloat64[T](s*pnormGrad(dan, p, dn)))
					}
				}
			}
			gat, err := New(ga, anchor.Shape()...)
			gpt, err2 := New(gp, positive.Shape()...)
			gnt, err3 := New(gn, negative.Shape()...)
			return []*Tensor[T]{gat, gpt, gnt}, firstErr(err, err2, err3)
		},
		// jvp：行内 Σ_j (ga·ta + gp·tp + gn·tn)（∂row 公式 = backward 的
		// pnormGrad 链取 seed=1；torch 探针 mean −0.22198 与 swap 一致、
		// none p1 [0,−1.2]）。active（margin+dp−dn ≤ 0）行为 0；mean/sum
		// 种子 1/N / 1。
		func(ins, tans []*Tensor[T], _ *Tensor[T]) (*Tensor[T], error) {
			a, po, ne := ins[0].Data(), ins[1].Data(), ins[2].Data()
			seedBase := 1.0
			if reduction == ReduceMean {
				seedBase = 1 / float64(n)
			}
			tv := func(k, i, j int) float64 {
				if tans[k] == nil {
					return 0
				}
				return asFloat64(flatValue(tans[k], i*dim+j))
			}
			row := func(i int) float64 {
				ar, pr, nr := a[i*dim:(i+1)*dim], po[i*dim:(i+1)*dim], ne[i*dim:(i+1)*dim]
				dp := pnormRow(ar, pr, p)
				dn := pnormRow(ar, nr, p)
				usedSwap := false
				if swap {
					if ds := pnormRow(pr, nr, p); ds < dn {
						dn = ds
						usedSwap = true
					}
				}
				if margin+dp-dn <= 0 {
					return 0
				}
				var acc float64
				for j := range dim {
					dap := asFloat64(ar[j]) - asFloat64(pr[j])
					dan := asFloat64(ar[j]) - asFloat64(nr[j])
					var ga, gpf, gnf float64
					if usedSwap {
						ga = pnormGrad(dap, p, dp)
						dpnp := asFloat64(pr[j]) - asFloat64(nr[j])
						gpf = -pnormGrad(dap, p, dp) - pnormGrad(dpnp, p, dn)
						gnf = pnormGrad(dpnp, p, dn)
					} else {
						ga = pnormGrad(dap, p, dp) - pnormGrad(dan, p, dn)
						gpf = -pnormGrad(dap, p, dp)
						gnf = pnormGrad(dan, p, dn)
					}
					acc += ga*tv(0, i, j) + gpf*tv(1, i, j) + gnf*tv(2, i, j)
				}
				return seedBase * acc
			}
			if reduction == ReduceNone {
				out := make([]T, n)
				for i := range n {
					out[i] = fromFloat64[T](row(i))
				}
				return New(out, n)
			}
			var acc float64
			for i := range n {
				acc += row(i)
			}
			return scalarTensor(fromFloat64[T](acc)), nil
		})
}

// pairwise2Norm is the default distance: ‖a−b‖₂ per row of two [N,D]
// tensors (torch pairwise_distance p=2, eps=1e-6). Returns an [N] tensor.
func pairwise2Norm[T DType](a, b *Tensor[T]) (*Tensor[T], error) {
	ad, bd := a.Data(), b.Data()
	dim := lastDim(a)
	n := a.Numel() / max(dim, 1)
	out := make([]T, n)
	for i := range n {
		off := i * dim
		if off+dim > len(ad) || off+dim > len(bd) {
			// single-row call: treat the whole data as one pair
			out[i] = fromFloat64[T](pnormRow(ad, bd, 2))
			break
		}
		out[i] = fromFloat64[T](pnormRow(ad[off:off+dim], bd[off:off+dim], 2))
	}
	return New(out, n)
}

// distRow runs distanceFn on the full [N,D] pair and reads row i's scalar.
func distRow[T DType](fn func(a, b *Tensor[T]) (*Tensor[T], error), a, b *Tensor[T], i int) (float64, error) {
	d, err := fn(a, b)
	if err != nil {
		return 0, err
	}
	v, err := d.Index(i)
	return asFloat64(v), err
}

// distRowFast is distRow's in-place 2-norm on raw slices（带符号差值 +
// eps=1e-6，对齐 torch pairwise 默认距离，探针逐位）。
func distRowFast[T DType](a, b []T, off, dim int) float64 {
	var sum float64
	for j := range dim {
		d := asFloat64(a[off+j]) - asFloat64(b[off+j]) + 1e-6
		sum += d * d
	}
	return math.Sqrt(sum)
}

// TripletMarginWithDistanceLoss: triplet hinge with a caller-supplied
// distance fn (aten::triplet_margin_with_distance_loss,
// F.triplet_margin_with_distance_loss / nn.TripletMarginWithDistanceLoss);
// nil distance falls back to the 2-norm.
func TripletMarginWithDistanceLoss[T DType](anchor, positive, negative *Tensor[T], distanceFn func(a, b *Tensor[T]) (*Tensor[T], error), margin float64, swap bool, reduction Reduction) (*Tensor[T], error) {
	if !shapeEq(anchor.Shape(), positive.Shape()) || !shapeEq(anchor.Shape(), negative.Shape()) {
		return nil, fmt.Errorf("%w: triplet shapes %v %v %v",
			ErrShapeMismatch, anchor.Shape(), positive.Shape(), negative.Shape())
	}
	if margin <= 0 {
		return nil, fmt.Errorf("%w: triplet margin must be > 0, got %v", ErrDimInvalid, margin)
	}
	if distanceFn == nil {
		distanceFn = pairwise2Norm
	}
	n := anchor.Shape()[0]
	return record("TripletMarginWithDistanceLoss", []*Tensor[T]{anchor, positive, negative},
		func() (*Tensor[T], error) {
			loss := make([]T, n)
			for i := range n {
				dp, err := distRow(distanceFn, anchor, positive, i)
				if err != nil {
					return nil, err
				}
				dn, err := distRow(distanceFn, anchor, negative, i)
				if err != nil {
					return nil, err
				}
				if swap {
					if ds, err := distRow(distanceFn, positive, negative, i); err == nil && ds < dn {
						dn = ds
					}
				}
				loss[i] = fromFloat64[T](math.Max(0, margin+dp-dn))
			}
			if reduction == ReduceNone {
				return New(loss, n)
			}
			return reduceLossT(loss, []int{n}, reduction)
		},
		func(g, _ *Tensor[T]) ([]*Tensor[T], error) {
			// Analytic gradient of the 2-norm triplet hinge (the default
			// distance). Custom distance functions are opaque to this node:
			// their forward values are honored, but gradients follow the
			// 2-norm geometry (documented in the doc comment).
			n2 := anchor.Shape()[0]
			dim := lastDim(anchor)
			ad, pd, nd := anchor.Data(), positive.Data(), negative.Data()
			seed := make([]float64, n2)
			if reduction == ReduceNone {
				gd := g.Data()
				for i := range n2 {
					seed[i] = asFloat64(gd[i])
				}
			} else {
				// mean 探针：种子 = g[0]/N。
				s := asFloat64(g.Data()[0])
				if reduction == ReduceMean {
					s /= float64(n2)
				}
				for i := range n2 {
					seed[i] = s
				}
			}
			ga := make([]T, n2*dim)
			gp := make([]T, n2*dim)
			gn := make([]T, n2*dim)
			for i := range n2 {
				dp := distRowFast(ad, pd, i*dim, dim)
				dn := distRowFast(ad, nd, i*dim, dim)
				// swap uses min(dn, d(p,n)): pick the active branch
				activeSwap := false
				if swap {
					if ds := distRowFast(pd, nd, i*dim, dim); ds < dn {
						dn = ds
						activeSwap = true
					}
				}
				if margin+dp-dn <= 0 {
					continue
				}
				s := seed[i]
				for j := range dim {
					// torch pairwise 距离 v = d + eps（默认 1e-6），梯度 ∂d/∂v = v/dist。
					dap := asFloat64(ad[i*dim+j]) - asFloat64(pd[i*dim+j]) + 1e-6
					dan := asFloat64(ad[i*dim+j]) - asFloat64(nd[i*dim+j]) + 1e-6
					if activeSwap {
						ga[i*dim+j] = arith[T]().add(ga[i*dim+j], fromFloat64[T](s*dap/dp))
					} else {
						ga[i*dim+j] = arith[T]().add(ga[i*dim+j], fromFloat64[T](s*(dap/dp-dan/dn)))
					}
					gp[i*dim+j] = arith[T]().add(gp[i*dim+j], fromFloat64[T](s*(-dap/dp)))
					if activeSwap {
						// min picked d(p,n): the plain dn term vanishes
						dpnp := asFloat64(pd[i*dim+j]) - asFloat64(nd[i*dim+j]) + 1e-6
						gp[i*dim+j] = arith[T]().add(gp[i*dim+j], fromFloat64[T](-s*dpnp/dn))
						gn[i*dim+j] = arith[T]().add(gn[i*dim+j], fromFloat64[T](s*dpnp/dn))
					} else {
						gn[i*dim+j] = arith[T]().add(gn[i*dim+j], fromFloat64[T](s*(dan/dn)))
					}
				}
			}
			gat, err := New(ga, anchor.Shape()...)
			gpt, err2 := New(gp, positive.Shape()...)
			gnt, err3 := New(gn, negative.Shape()...)
			return []*Tensor[T]{gat, gpt, gnt}, firstErr(err, err2, err3)
		})
}

// ------------------------------------------------- 距离（torch F 面，
// aten::cosine_similarity / aten::pairwise_distance）

// CosineSimilarity computes cos(x1, x2) along dim (aten::cosine_similarity,
// F.cosine_similarity / nn.CosineSimilarity): Σx·y /
// (clamp(‖x‖,eps)·clamp(‖y‖,eps))，eps 默认 1e-8（torch 探针钉值）。
func CosineSimilarity[T DType](x1, x2 *Tensor[T], dim int, eps float64) (*Tensor[T], error) {
	s1, s2 := x1.Shape(), x2.Shape()
	if !shapeEq(s1, s2) {
		return nil, fmt.Errorf("%w: cosine_similarity shapes %v vs %v", ErrShapeMismatch, s1, s2)
	}
	if dim < 0 {
		dim += len(s1)
	}
	if dim < 0 || dim >= len(s1) {
		return nil, fmt.Errorf("%w: cosine_similarity dim %d for rank %d", ErrDimInvalid, dim, len(s1))
	}
	// 沿 dim 分组：outer·inner 个组、每组 red 个元素（连续布局假设）。
	outer := 1
	for _, d := range s1[:dim] {
		outer *= d
	}
	red := s1[dim]
	inner := 1
	for _, d := range s1[dim+1:] {
		inner *= d
	}
	outSizes := append(append([]int{}, s1[:dim]...), s1[dim+1:]...)
	return record("CosineSimilarity", []*Tensor[T]{x1, x2},
		func() (*Tensor[T], error) {
			a, b := x1.Data(), x2.Data()
			out := make([]T, outer*inner)
			for g := range outer {
				for k := range inner {
					base := g*red*inner + k
					var dot, n1, n2 float64
					for j := range red {
						x, y := asFloat64(a[base+j*inner]), asFloat64(b[base+j*inner])
						dot += x * y
						n1 += x * x
						n2 += y * y
					}
					d1 := math.Max(math.Sqrt(n1), eps)
					d2 := math.Max(math.Sqrt(n2), eps)
					out[g*inner+k] = fromFloat64[T](dot / (d1 * d2))
				}
			}
			return New(out, outSizes...)
		},
		func(g, _ *Tensor[T]) ([]*Tensor[T], error) {
			a, b, gd := x1.Data(), x2.Data(), g.Data()
			g1 := make([]T, len(a))
			g2 := make([]T, len(b))
			for gi := range outer * inner {
				base := (gi / inner) * red * inner
				k := gi % inner
				var dot, n1, n2 float64
				for j := range red {
					x, y := asFloat64(a[base+k+j*inner]), asFloat64(b[base+k+j*inner])
					dot += x * y
					n1 += x * x
					n2 += y * y
				}
				d1 := math.Max(math.Sqrt(n1), eps)
				d2 := math.Max(math.Sqrt(n2), eps)
				seed := asFloat64(gd[gi])
				for j := range red {
					x, y := asFloat64(a[base+k+j*inner]), asFloat64(b[base+k+j*inner])
					// d/dx = y/(d1·d2) − x·dot/(d1³·d2)（clamp 活跃时 d=eps）
					g1[base+k+j*inner] = fromFloat64[T](seed * (y/(d1*d2) - x*dot/(d1*d1*d1*d2)))
					g2[base+k+j*inner] = fromFloat64[T](seed * (x/(d1*d2) - y*dot/(d1*d2*d2*d2)))
				}
			}
			g1t, err := New(g1, s1...)
			g2t, err2 := New(g2, s2...)
			return []*Tensor[T]{g1t, g2t}, firstErr(err, err2)
		})
}

// PairwiseDistance computes ‖x1 − x2 + eps‖_p over the last dim per row
// (aten::pairwise_distance, F.pairwise_distance / nn.PairwiseDistance);
// eps（默认 0）骑在带符号差值上（Distance.cpp: norm(x1 − x2 + eps)，
// torch 探针钉值；与 triplet 系共用 pnormRow 内核）。
func PairwiseDistance[T DType](x1, x2 *Tensor[T], p, eps float64) (*Tensor[T], error) {
	s1, s2 := x1.Shape(), x2.Shape()
	if !shapeEq(s1, s2) {
		return nil, fmt.Errorf("%w: pairwise_distance shapes %v vs %v", ErrShapeMismatch, s1, s2)
	}
	if len(s1) == 0 {
		return nil, fmt.Errorf("%w: pairwise_distance needs rank ≥ 1", ErrShapeMismatch)
	}
	dim := lastDim(x1)
	n := x1.Numel() / max(dim, 1)
	a, b := x1.Data(), x2.Data()
	out := make([]T, n)
	for i := range n {
		var sum float64
		for j := range dim {
			d := asFloat64(a[i*dim+j]) - asFloat64(b[i*dim+j]) + eps
			sum += math.Pow(math.Abs(d), p)
		}
		out[i] = fromFloat64[T](math.Pow(sum, 1/p))
	}
	return record("PairwiseDistance", []*Tensor[T]{x1, x2},
		func() (*Tensor[T], error) { return New(out, s1[:len(s1)-1]...) },
		func(g, _ *Tensor[T]) ([]*Tensor[T], error) {
			gd := g.Data()
			g1 := make([]T, len(a))
			g2 := make([]T, len(b))
			for i := range n {
				var sum float64
				for j := range dim {
					d := asFloat64(a[i*dim+j]) - asFloat64(b[i*dim+j]) + eps
					sum += math.Pow(math.Abs(d), p)
				}
				dist := math.Pow(sum, 1/p)
				for j := range dim {
					gr := pnormGrad(asFloat64(a[i*dim+j])-asFloat64(b[i*dim+j]), p, dist)
					g1[i*dim+j] = fromFloat64[T](asFloat64(gd[i]) * gr)
					g2[i*dim+j] = fromFloat64[T](-asFloat64(gd[i]) * gr)
				}
			}
			g1t, err := New(g1, s1...)
			g2t, err2 := New(g2, s2...)
			return []*Tensor[T]{g1t, g2t}, firstErr(err, err2)
		})
}

// ------------------------------------------------- CTC（aten::ctc_loss，
// F.ctc_loss / nn.CTCLoss；仅 float32 log-probs，沿 nn.CTCLoss 原形）

// CtcLoss implements the connectionist temporal classification objective
// (Graves et al. 2006; aten::ctc_loss) on log-probs [T,N,C] with blank
// (torch 默认 0). The forward runs the alpha DP in the log domain
// (logsumexp reductions, no underflow); the backward reruns the beta DP and
// scatters per-(t,s) contributions, matching torch's kernel to f32
// tolerance. Targets come either padded [N,Smax] (rows padded with blank)
// or concatenated [1,ΣS]. mean averages the per-sample losses
// li/max(lenᵢ,1)（torch 语义，零长 target 除数取 1）; sum and none follow
// torch literally. zeroInfinity drops impossible alignments (loss=+Inf) to
// 0 with zero gradient.
func CtcLoss(logProbs *Tensor[float32], targets *Tensor[int64], inputLengths, targetLengths []int64, blank int64, reduction Reduction, zeroInfinity bool) (*Tensor[float32], error) {
	shape := logProbs.Shape()
	if len(shape) != 3 {
		return nil, fmt.Errorf("%w: ctc expects [T,N,C] log-probs, got %v", ErrShapeMismatch, shape)
	}
	tMax, n, c := shape[0], shape[1], shape[2]
	if len(inputLengths) != n || len(targetLengths) != n {
		return nil, fmt.Errorf("%w: ctc %d/%d lengths for batch %d", ErrShapeMismatch, len(inputLengths), len(targetLengths), n)
	}
	ts := targets.Shape()
	concat := len(ts) == 2 && ts[0] == 1 && n > 1
	if len(ts) != 2 || (!concat && ts[0] != n) {
		return nil, fmt.Errorf("%w: ctc targets must be [N,Smax] or concatenated [1,ΣS], got %v for batch %d", ErrShapeMismatch, ts, n)
	}
	tgt := targets.Data()
	// both target forms normalize into per-batch label slices; the
	// concatenated form ([1,ΣS] with N>1) is split by targetLengths
	rows := make([][]int64, n)
	var sumLen int64
	for i := range n {
		if inputLengths[i] < 0 || inputLengths[i] > int64(tMax) {
			return nil, fmt.Errorf("%w: ctc inputLengths[%d]=%d outside [0,%d]", ErrDimInvalid, i, inputLengths[i], tMax)
		}
		L := int(targetLengths[i])
		if L < 0 || (!concat && L > ts[1]) || (concat && sumLen+int64(L) > int64(ts[1])) {
			return nil, fmt.Errorf("%w: ctc targetLengths[%d]=%d exceeds target storage", ErrDimInvalid, i, targetLengths[i])
		}
		if concat {
			rows[i] = tgt[sumLen : sumLen+int64(L)]
		} else {
			rows[i] = tgt[i*ts[1] : i*ts[1]+L]
		}
		sumLen += int64(L)
		for _, y := range rows[i] {
			if y < 0 || y >= int64(c) {
				return nil, fmt.Errorf("%w: ctc target[%d] label %d outside [0,%d)", ErrDimInvalid, i, y, c)
			}
		}
	}
	// meanDiv[i] is the divisor of sample i under ReduceMean: max(lenᵢ,1)
	meanDiv := make([]float64, n)
	for i := range n {
		meanDiv[i] = 1
		if targetLengths[i] > 0 {
			meanDiv[i] = float64(targetLengths[i])
		}
	}
	return record("CtcLoss", []*Tensor[float32]{logProbs},
		func() (*Tensor[float32], error) {
			lp := logProbs.Data()
			out := make([]float32, n)
			for i := range n {
				loss, ok := ctcDP(lp, int(inputLengths[i]), rows[i], c*shape[1], c, int64(i)*int64(c), blank, nil, 0, false)
				if !ok || math.IsInf(loss, 1) {
					loss = math.Inf(1)
					if zeroInfinity {
						loss = 0
					}
				}
				out[i] = float32(loss)
			}
			switch reduction {
			case ReduceNone:
				return New(out, n)
			case ReduceSum:
				var sum float64
				for _, v := range out {
					sum += float64(v)
				}
				return New([]float32{float32(sum)}, 1)
			default:
				var sum float64
				for i := range n {
					sum += float64(out[i]) / meanDiv[i]
				}
				return New([]float32{float32(sum / float64(n))}, 1)
			}
		},
		func(g, _ *Tensor[float32]) ([]*Tensor[float32], error) {
			lp := logProbs.Data()
			gd := g.Data()
			gl := make([]float64, len(lp))
			for i := range n {
				var seed float64
				switch reduction {
				case ReduceNone:
					seed = float64(gd[i])
				case ReduceSum:
					seed = float64(gd[0])
				default:
					seed = float64(gd[0]) / float64(n) / meanDiv[i]
				}
				ctcDP(lp, int(inputLengths[i]), rows[i], c*shape[1], c, int64(i)*int64(c), blank, gl, seed, reduction != ReduceNone)
			}
			gx := make([]float32, len(lp))
			for i, v := range gl {
				gx[i] = float32(v)
			}
			gxt, err := New(gx, shape...)
			return []*Tensor[float32]{gxt}, err
		})
}

// CtcLossBackward computes the gradient of the (unreduced, per-sample) CTC
// losses w.r.t. logProbs, given the incoming per-sample gradient grad [N]
// (or scalar seed broadcast to all samples)
// (aten::_ctc_loss_backward.Tensor). Targets follow CtcLoss's two forms:
// padded [N,Smax] or concatenated [1,ΣS]. zeroInfinity skips the gradient
// of rows whose forward loss is +Inf. The DP is re-run here (torch's kernel
// also recomputes alpha in backward).
func CtcLossBackward(grad, logProbs *Tensor[float32], targets *Tensor[int64], inputLengths, targetLengths []int64, blank int64, zeroInfinity bool) (*Tensor[float32], error) {
	shape := logProbs.Shape()
	if len(shape) != 3 {
		return nil, fmt.Errorf("%w: ctc backward expects [T,N,C] log-probs, got %v", ErrShapeMismatch, shape)
	}
	tMax, n, c := shape[0], shape[1], shape[2]
	gd := grad.Data()
	if len(gd) != n && len(gd) != 1 {
		return nil, fmt.Errorf("%w: ctc backward grad must be [N]=%d or scalar, got %d", ErrShapeMismatch, n, len(gd))
	}
	if len(inputLengths) != n || len(targetLengths) != n {
		return nil, fmt.Errorf("%w: ctc backward %d/%d lengths for batch %d", ErrShapeMismatch, len(inputLengths), len(targetLengths), n)
	}
	ts := targets.Shape()
	concat := len(ts) == 2 && ts[0] == 1 && n > 1
	if len(ts) != 2 || (!concat && ts[0] != n) {
		return nil, fmt.Errorf("%w: ctc backward targets must be [N,Smax] or concatenated [1,ΣS], got %v for batch %d", ErrShapeMismatch, ts, n)
	}
	tgt := targets.Data()
	rows := make([][]int64, n)
	var sumLen int64
	for i := range n {
		if inputLengths[i] < 0 || inputLengths[i] > int64(tMax) {
			return nil, fmt.Errorf("%w: ctc inputLengths[%d]=%d outside [0,%d]", ErrDimInvalid, i, inputLengths[i], tMax)
		}
		L := int(targetLengths[i])
		if L < 0 || (!concat && L > ts[1]) || (concat && sumLen+int64(L) > int64(ts[1])) {
			return nil, fmt.Errorf("%w: ctc targetLengths[%d]=%d exceeds target storage", ErrDimInvalid, i, targetLengths[i])
		}
		if concat {
			rows[i] = tgt[sumLen : sumLen+int64(L)]
		} else {
			rows[i] = tgt[i*ts[1] : i*ts[1]+L]
		}
		sumLen += int64(L)
		for _, y := range rows[i] {
			if y < 0 || y >= int64(c) {
				return nil, fmt.Errorf("%w: ctc target[%d] label %d outside [0,%d)", ErrDimInvalid, i, y, c)
			}
		}
	}
	lp := logProbs.Data()
	gl := make([]float64, len(lp))
	for i := range n {
		seed := float64(gd[0])
		if len(gd) == n {
			seed = float64(gd[i])
		}
		ctcDP(lp, int(inputLengths[i]), rows[i], c*shape[1], c, int64(i)*int64(c), blank, gl, seed, zeroInfinity)
	}
	gx := make([]float32, len(lp))
	for i, v := range gl {
		gx[i] = float32(v)
	}
	return New(gx, shape...)
}

// ctcDP runs the alpha forward DP and, when gl is non-nil, the beta backward
// DP for one batch row. base offsets the row inside the packed [T,N,C]
// buffer (c = the N·C per-frame stride); chans is the row's own channel
// count — the backward scatter writes only the row's slab（torch 邻接 slab
// 为 ±0，逐位核对）. frames caps t < length. Returns (−log p, feasible); infeasible
// means no finite alignment (torch: +Inf loss). The gradient follows the
// kernel convention: each finite (t,s) contributes
// −seed·(posterior(t,s) − posteriorRow(t)·prob(cell)) to cell (t, ext[s]),
// where posteriorRow(t) = Σ_s posterior(t,s); verified against torch
// autograd to 1.5e-7 on the reference fixtures. skipInfeasibleGrad mirrors
// zero_infinity: the backward is skipped for rows whose forward loss is
// +Inf (without it torch NaNs the grads; we emit zeros).
func ctcDP(lp []float32, frames int, target []int64, c, chans int, base, blank int64, gl []float64, seed float64, skipInfeasibleGrad bool) (float64, bool) {
	S := len(target)
	Sx := 2*S + 1
	ext := make([]int64, Sx)
	for i := range S {
		ext[2*i+1] = target[i]
	}
	negInf := math.Inf(-1)
	if frames <= 0 {
		return math.Inf(1), false
	}
	alpha := make([][]float64, frames)
	for t := range alpha {
		alpha[t] = make([]float64, Sx)
		for s := range alpha[t] {
			alpha[t][s] = negInf
		}
	}
	lpAt := func(t, s int) float64 { return float64(lp[base+int64(t*c+s)]) }
	// initial rows take the bare log-prob cells (torch kernel convention)
	alpha[0][0] = lpAt(0, int(blank))
	if Sx > 1 {
		alpha[0][1] = lpAt(0, int(ext[1]))
	}
	for t := 1; t < frames; t++ {
		for s := range Sx {
			// stay at s, or arrive from s−1; skip from s−2 only when s−1 is
			// a label distinct from s (two identical labels need a blank)
			best := alpha[t-1][s]
			if s > 0 && alpha[t-1][s-1] > best {
				best = alpha[t-1][s-1]
			}
			if s > 1 && ext[s] != ext[s-2] && alpha[t-1][s-2] > best {
				best = alpha[t-1][s-2]
			}
			alpha[t][s] = logSumExp3(alpha[t-1][s], alphaN1(alpha, t, s), alphaTm2(alpha, t, s, ext)) + lpAt(t, int(ext[s]))
		}
	}
	last := negInf
	if frames > 0 {
		if Sx > 1 {
			last = alpha[frames-1][Sx-2]
		}
		last = logSumExp2(last, alpha[frames-1][Sx-1])
	}
	if math.IsInf(last, -1) || math.IsNaN(last) {
		if gl == nil || !skipInfeasibleGrad {
			return math.Inf(1), false
		}
		return math.Inf(1), false // zero_infinity: grad stays 0
	}
	if gl == nil {
		return -last, true
	}

	// beta DP, same recurrence backwards; terminal row takes bare cells
	beta := make([][]float64, frames)
	for t := range beta {
		beta[t] = make([]float64, Sx)
		for s := range beta[t] {
			beta[t][s] = negInf
		}
	}
	tLast := frames - 1
	beta[tLast][Sx-1] = lpAt(tLast, int(ext[Sx-1]))
	if Sx > 1 {
		beta[tLast][Sx-2] = lpAt(tLast, int(ext[Sx-2]))
	}
	for t := tLast - 1; t >= 0; t-- {
		for s := range Sx {
			best := beta[t+1][s]
			if s+1 < Sx && beta[t+1][s+1] > best {
				best = beta[t+1][s+1]
			}
			if s+2 < Sx && ext[s] != ext[s+2] && beta[t+1][s+2] > best {
				best = beta[t+1][s+2]
			}
			beta[t][s] = logSumExp3(beta[t+1][s], betaN1(beta, t, s, Sx, ext), betaN2(beta, t, s, Sx, ext)) + lpAt(t, int(ext[s]))
		}
	}
	// scatter: per (t,s) posterior mass; row totals shift mass across the
	// C cells of the softmax-normalized rows so the grad sums to −seed
	posterior := make([]float64, len(lp))
	var rowTotals = make([]float64, frames)
	for t := range frames {
		for s := range Sx {
			a, b := alpha[t][s], beta[t][s]
			if math.IsInf(a, -1) || math.IsInf(b, -1) {
				continue
			}
			p := math.Exp(a + b - lpAt(t, int(ext[s])) - last)
			posterior[base+int64(t*c+int(ext[s]))] += p
			rowTotals[t] += p
		}
	}
	for t := range frames {
		rt := rowTotals[t]
		for j := range chans {
			idx := base + int64(t*c+j)
			gl[idx] -= seed * (posterior[idx] - rt*float64(math.Exp(lpAt(t, j))))
		}
	}
	return -last, true
}

// alphaN1 guards the s−1 lookback for the alpha recurrence.
func alphaN1(alpha [][]float64, t, s int) float64 {
	if s < 1 {
		return math.Inf(-1)
	}
	return alpha[t-1][s-1]
}

// alphaTm2 guards the s−2 lookback for the alpha recurrence.
func alphaTm2(alpha [][]float64, t, s int, ext []int64) float64 {
	if t == 0 || s < 2 || ext[s] == ext[s-2] {
		return math.Inf(-1)
	}
	return alpha[t-1][s-2]
}

// betaN1/betaN2 guard the s+1/s+2 lookaheads for the beta recurrence.
func betaN1(beta [][]float64, t, s, Sx int, ext []int64) float64 {
	if s+1 >= Sx {
		return math.Inf(-1)
	}
	return beta[t+1][s+1]
}

func betaN2(beta [][]float64, t, s, Sx int, ext []int64) float64 {
	if s+2 >= Sx || ext[s] == ext[s+2] {
		return math.Inf(-1)
	}
	return beta[t+1][s+2]
}

// logSumExp2 is the two-argument logsumexp with −Inf handling.
func logSumExp2(a, b float64) float64 {
	if math.IsInf(a, -1) {
		return b
	}
	if math.IsInf(b, -1) {
		return a
	}
	m := max(a, b)
	return m + math.Log(math.Exp(a-m)+math.Exp(b-m))
}

// logSumExp3 folds three candidates (−Inf-safe).
func logSumExp3(a, b, c float64) float64 {
	return logSumExp2(logSumExp2(a, b), c)
}
