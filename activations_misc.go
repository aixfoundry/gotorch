package gotorch

import (
	"fmt"
	"math"
)

// Reduction selects the loss reduction (torch "mean" default, "sum",
// "none"); the root-package function form of nn.Reduction (nn/loss.go).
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

// W58 非图 in-place 补缺（根包函数态）：Dropout（逐元素，aten::dropout，
// F.dropout functional 形态——nn.Dropout 模块已有，根包函数态缺）、
// FeatureDropout（aten::feature_dropout 的 [N,C,...] 通道形态函数态）。
// 钉值与常数对齐 torch 2.12.1；掩码经 record 进图（native_dropout backward
// 同构：幸存位置 grad×1/(1−p)）。

// Dropout applies inverted dropout per element (aten::dropout, F.dropout):
// train draws a Bernoulli(1−p) mask, zeroes dropped entries and scales
// survivors by 1/(1−p); eval is identity (torch returns self). Backward
// routes gradients through the saved mask. p ∈ [0,1]（torch 探针钉 p=1 全零
// 合法——F.dropout 接受 p=1；nn.Dropout 模块的 [0,1) 约定更严，函数态从宽）。
func (t *Tensor[T]) Dropout(p float64, train bool) (*Tensor[T], error) {
	if err := dropoutPlan("dropout", t, p, 0); err != nil {
		return nil, err
	}
	if !train || p == 0 {
		return t, nil
	}
	scale := 1 / (1 - p)
	var keep []bool
	return record("Dropout", []*Tensor[T]{t},
		func() (*Tensor[T], error) {
			keep = make([]bool, t.impl.numel)
			out := make([]T, t.impl.numel)
			for i := range out {
				keep[i] = rootRand.Float64() >= p
				if keep[i] {
					out[i] = scaleFloat(flatValue(t, i), scale)
				}
			}
			return tensorFrom(out, t.impl.sizes)
		},
		func(g, _ *Tensor[T]) ([]*Tensor[T], error) {
			gx := make([]T, g.impl.numel)
			for i := range gx {
				if keep[i] {
					gx[i] = scaleFloat(flatValue(g, i), scale)
				}
			}
			o, ferr := tensorFrom(gx, t.impl.sizes)
			return []*Tensor[T]{o}, ferr
		})
}

// Dropout is the function form of (*Tensor[T]).Dropout.
func Dropout[T DType](x *Tensor[T], p float64, train bool) (*Tensor[T], error) {
	return x.Dropout(p, train)
}

// FeatureDropout zeroes whole (n,c) planes (aten::feature_dropout, the
// functional form behind F.dropout1d/2d/3d): one Bernoulli(1−p) draw per
// plane, survivors scaled 1/(1−p); eval is identity. rank ≥ 2（torch 探针钉
// "Feature dropout requires at least 2 dimensions"）。内核沿 dropout_more.go
// channelDropout 的平面划分（dim-1 通道轴）。
func (t *Tensor[T]) FeatureDropout(p float64, train bool) (*Tensor[T], error) {
	if err := dropoutPlan("feature_dropout", t, p, 2); err != nil {
		return nil, err
	}
	if !train || p == 0 {
		return t, nil
	}
	scale := 1 / (1 - p)
	plane := product(t.impl.sizes[2:])
	var keep []bool
	return record("FeatureDropout", []*Tensor[T]{t},
		func() (*Tensor[T], error) {
			keep = make([]bool, t.impl.numel)
			out := make([]T, t.impl.numel)
			nPlanes := t.impl.numel / plane
			drops := make([]bool, nPlanes)
			for pi := range drops {
				drops[pi] = rootRand.Float64() < p
			}
			for i := range out {
				if drops[i/plane] {
					continue
				}
				keep[i] = true
				out[i] = scaleFloat(flatValue(t, i), scale)
			}
			return tensorFrom(out, t.impl.sizes)
		},
		func(g, _ *Tensor[T]) ([]*Tensor[T], error) {
			gx := make([]T, g.impl.numel)
			for i := range gx {
				if keep[i] {
					gx[i] = scaleFloat(flatValue(g, i), scale)
				}
			}
			o, ferr := tensorFrom(gx, t.impl.sizes)
			return []*Tensor[T]{o}, ferr
		})
}

// FeatureDropout is the function form of (*Tensor[T]).FeatureDropout.
func FeatureDropout[T DType](x *Tensor[T], p float64, train bool) (*Tensor[T], error) {
	return x.FeatureDropout(p, train)
}

// dropoutPlan validates a functional dropout call: p ∈ [0,1] and the rank
// floor (0 = element-wise, 2 = channel-wise feature dropout).
func dropoutPlan[T DType](name string, x *Tensor[T], p float64, minRank int) error {
	if p < 0 || p > 1 {
		return fmt.Errorf("%w: %s probability has to be between 0 and 1, but got %v", ErrDimInvalid, name, p)
	}
	if len(x.impl.sizes) < minRank {
		return fmt.Errorf("%w: %s requires at least %d dimensions in the input, got %v", ErrShapeMismatch, name, minRank, x.impl.sizes)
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
	if !shapeEq(input.impl.sizes, target.impl.sizes) {
		return nil, fmt.Errorf("%w: smooth_l1_loss shapes %v vs %v", ErrShapeMismatch, input.impl.sizes, target.impl.sizes)
	}
	if beta < 0 {
		return nil, fmt.Errorf("%w: smooth_l1_loss does not support negative values for beta (got %v)", ErrDimInvalid, beta)
	}
	n := input.impl.numel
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
			func() (*Tensor[T], error) { return tensorFrom(out, input.impl.sizes) },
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
				gi, ferr := tensorFrom(gx, input.impl.sizes)
				// d/dtarget = −d/dinput（torch 探针：gt = −gi）。
				gtData := make([]T, n)
				for i := range gx {
					gtData[i] = scaleFloat(gx[i], -1)
				}
				gt, ferr2 := tensorFrom(gtData, input.impl.sizes)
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
