package gotorch

import (
	"fmt"
	"math"
)

// loss_misc.go (W67): loss 补全根包函数态（nn/loss.go 只调用其模式不动）。
// NllLoss2d/NllLossNd 空间 NLL、NllLossForward/NllLoss2dForward 双返回薄壳、
// MultilabelMarginLoss(+Forward)。全部 torch 2.12.1 探针钉值 + 可微者 FD。
//
// NLL 语义（探针钉）：input [N,C,...] log-probs，target [N,...] class map；
// 元素损失 = −input[n, c(n), ...]；weight[c] 加权后 mean 按 totalWeight
// 归一（weight 和），sum 直接累加（total_weight 副产物）；ignoreIndex 位置
// 剔除。torch nll_loss2d mean 的 grad = −w[c]/totalWeight 探针核对。
//
// MultilabelMarginLoss 语义（探针钉 + 公式反推）：target 的非 −1 前缀是
// 标签集 Y；对每个标签 y_l 累加 Σ_{j∉Y} max(0, 1 − x[y_l] + x[j])，除以 C；
// margin 恒 1（F 层不暴露 margin）。is_target 副产物（forward 双返回）钉
// multilabel_margin_loss_forward。

// nllPlan validates [N,C,...] input vs [N,...] target and the class map.
func nllPlan[T DType](input, target *Tensor[T], name string) (n, c int, err error) {
	is, ts := input.impl.sizes, target.impl.sizes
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
	spatial := product(target.impl.sizes[1:])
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
	if weight.impl.numel != c {
		return nil, fmt.Errorf("%w: %s weight numel %d vs classes %d", ErrShapeMismatch, name, weight.impl.numel, c)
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
				spatial := product(target.impl.sizes[1:])
				elem := make([]T, target.impl.numel)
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
				return tensorFrom(elem, target.impl.sizes)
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
			spatial := product(target.impl.sizes[1:])
			gx := make([]T, input.impl.numel)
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
			gi, ferr := tensorFrom(gx, input.impl.sizes)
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
	is := input.impl.sizes
	if len(is) != 2 {
		return nil, fmt.Errorf("%w: multilabel_margin_loss expects [N,C], got %v", ErrShapeMismatch, is)
	}
	if !shapeEq(target.impl.sizes, is) {
		return nil, fmt.Errorf("%w: multilabel_margin_loss target %v vs input %v", ErrShapeMismatch, target.impl.sizes, is)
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
			gx := make([]T, input.impl.numel)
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
			gi, ferr := tensorFrom(gx, input.impl.sizes)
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
	n, c := input.impl.sizes[0], input.impl.sizes[1]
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
	itt, terr := tensorFrom(it, input.impl.sizes)
	return loss, itt, terr
}
