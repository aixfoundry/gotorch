package gotorch

import (
	"fmt"
	"math"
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
				// 归约缩放由上游 Mean/Sum 图节点完成：这里 seed 取 g 的首个
				// 元素（标量种子约定，沿 nn/loss_more.go reductionSeed），
				// ReduceNone 时逐元素输出 backward 的 g 已是元素形状。
				seed := asFloat64(flatValue(g, 0))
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
					gx[i] = fromFloat64[T](seed * v)
				}
				gi, ferr := tensorFrom(gx, input.Impl.Sizes)
				// d/dtarget = −d/dinput（torch 探针：gt = −gi）。
				gtData := make([]T, n)
				for i := range gx {
					gtData[i] = scaleFloat(gx[i], -1)
				}
				gt, ferr2 := tensorFrom(gtData, input.Impl.Sizes)
				return []*Tensor[T]{gi, gt}, firstErr(ferr, ferr2)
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
					d = loss / totalWeight
				}
				return tensorFrom([]T{fromFloat64[T](d)}, []int{1})
			}
		},
		func(g, _ *Tensor[T]) ([]*Tensor[T], error) {
			seed := asFloat64(flatValue(g, 0))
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
				gx[nllInputFlat(i, c, spatial, int(cls))] = fromFloat64[T](-seed * wv)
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
