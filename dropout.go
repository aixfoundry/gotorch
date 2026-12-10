package gotorch

import (
	"fmt"
	"math"
)

// Dropout family completion over the root RNG (creation.go rootRand): the
// spatial channel dropouts Dropout1d/2d/3d (aten::feature_dropout — one
// Bernoulli draw per (n,c) plane, whole plane zeroed) and the SELU-native
// AlphaDropout / FeatureAlphaDropout (aten::alpha_dropout /
// feature_alpha_dropout). Formulas verified against torch 2.12.1.

// dropoutChannelPlan validates a channel dropout call: input rank must let
// dim 1 be the channel axis (rank ≥ 2) and each plane needs ≥ 1 element.
func dropoutChannelPlan[T DType](x *Tensor[T], p float64, rank int, name string) error {
	if p < 0 || p >= 1 {
		return fmt.Errorf("%w: %s probability %v outside [0,1)", ErrDimInvalid, name, p)
	}
	if len(x.impl.sizes) < rank {
		return fmt.Errorf("%w: %s expects rank ≥ %d, got %v", ErrShapeMismatch, name, rank, x.impl.sizes)
	}
	return nil
}

// channelDropoutForward draws one Bernoulli(1-p) per (n,c) plane and zeroes
// the dropped planes; backward scales surviving planes' gradients by 1/(1-p).
// planFactor 1 = Dropout1d ([N,C,L] only), 2 = Dropout2d (rank ≥ 3
// interpreted as [N,C,H,W]), 3 = Dropout3d (rank ≥ 4 as [N,C,D,H,W]) —
// torch applies feature_dropout to the flattened channel tail.
func channelDropout[T DType](name string, x *Tensor[T], p float64, minRank int) (*Tensor[T], error) {
	if err := dropoutChannelPlan(x, p, minRank, name); err != nil {
		return nil, err
	}
	if p == 0 {
		return x, nil
	}
	scale := 1 / (1 - p)
	plane := product(x.impl.sizes[2:])
	var keep []bool
	return record(name, []*Tensor[T]{x},
		func() (*Tensor[T], error) {
			keep = make([]bool, x.impl.numel)
			out := make([]T, x.impl.numel)
			drops := make([]bool, x.impl.numel/plane)
			for pi := range drops {
				drops[pi] = rootRand.Float64() < p
			}
			for i := range out {
				pi := i / plane
				if drops[pi] {
					continue
				}
				keep[i] = true
				out[i] = scaleFloat(x.impl.data[x.impl.offset+i], scale)
			}
			return tensorFrom(out, x.impl.sizes)
		},
		func(g, _ *Tensor[T]) ([]*Tensor[T], error) {
			gx := make([]T, g.impl.numel)
			for i := range gx {
				if keep[i] {
					gx[i] = scaleFloat(flatValue(g, i), scale)
				}
			}
			o, ferr := tensorFrom(gx, x.impl.sizes)
			return []*Tensor[T]{o}, ferr
		})
}

// Dropout1d zeroes entire channels of [N,C,L] in training (aten
// feature_dropout; F.dropout1d) with probability p per channel, scaling the
// survivors by 1/(1-p). Eval is identity. Backward routes each gradient
// element through the saved channel mask.
func Dropout1d[T DType](x *Tensor[T], p float64) (*Tensor[T], error) {
	if len(x.impl.sizes) != 3 {
		return nil, fmt.Errorf("%w: dropout1d expects [N,C,L], got %v", ErrShapeMismatch, x.impl.sizes)
	}
	return channelDropout("Dropout1d", x, p, 3)
}

// Dropout1d is the method form of Dropout1d.
func (x *Tensor[T]) Dropout1d(p float64) (*Tensor[T], error) { return Dropout1d(x, p) }

// Dropout2d is the [N,C,H,W] channel dropout (aten feature_dropout,
// F.dropout2d): whole (n,c) planes zeroed with probability p, survivors
// scaled 1/(1-p). Rank ≥ 3 inputs flatten the tail like torch.
func Dropout2d[T DType](x *Tensor[T], p float64) (*Tensor[T], error) {
	if len(x.impl.sizes) < 3 {
		return nil, fmt.Errorf("%w: dropout2d expects rank ≥ 3 [N,C,H,W], got %v", ErrShapeMismatch, x.impl.sizes)
	}
	return channelDropout("Dropout2d", x, p, 3)
}

// Dropout2d is the method form of Dropout2d.
func (x *Tensor[T]) Dropout2d(p float64) (*Tensor[T], error) { return Dropout2d(x, p) }

// Dropout3d is the [N,C,D,H,W] channel dropout (aten feature_dropout,
// F.dropout3d): whole (n,c) volumes zeroed with probability p.
func Dropout3d[T DType](x *Tensor[T], p float64) (*Tensor[T], error) {
	if len(x.impl.sizes) < 4 {
		return nil, fmt.Errorf("%w: dropout3d expects rank ≥ 4 [N,C,D,H,W], got %v", ErrShapeMismatch, x.impl.sizes)
	}
	return channelDropout("Dropout3d", x, p, 4)
}

// Dropout3d is the method form of Dropout3d.
func (x *Tensor[T]) Dropout3d(p float64) (*Tensor[T], error) { return Dropout3d(x, p) }

// SELU constants shared by AlphaDropout/FeatureAlphaDropout (torch/nn/
// functional.py alpha_dropout docs): α = 1.6732632423543772 (selu negative
// slope), λ = 1.0507009873554805 (selu scale), α′ = −λ·α ≈ −1.7580993408.
// vars, not consts: untyped-constant folding rounds −λ·α once in arbitrary
// precision and lands 1 ulp off ATen's runtime float64 multiply.
var (
	seluAlpha  = 1.6732632423543772
	seluLambda = 1.0507009873554805
)

// AlphaDropoutTransform returns the ATen alpha_dropout affine constants for
// drop probability p: (α′, scale, shift) with α′ = −λ·α the SELU saturation,
// scale = 1/√((1−p)(1+p·α′²)) and shift = −scale·p·α′. Exposed so nn dropout
// modules reuse the exact constants (verified against torch 2.12.1).
func AlphaDropoutTransform(p float64) (ap, scale, shift float64) {
	return alphaDropoutTransform(p)
}

// alphaDropoutTransform computes the ATen alpha_dropout affine map for drop
// probability p: dropped positions take α′, the whole output is scaled by
// a = 1/√((1−p)(1+p·α′²)) and shifted by −a·p·α′ so train output keeps the
// input's mean/variance. Both AlphaDropout and FeatureAlphaDropout share
// these constants (verified against torch 2.12.1 outputs).
func alphaDropoutTransform(p float64) (ap, scale, shift float64) {
	ap = -seluLambda * seluAlpha
	scale = 1 / math.Sqrt((1-p)*(1+p*ap*ap))
	shift = -scale * p * ap
	return ap, scale, shift
}

// alphaDropoutCore runs the shared alpha-dropout forward/backward over a
// per-element (elementWise) or per-channel (channelWise) keep mask and pins
// the saved mask for backward. Backward rides the same affine (torch keeps
// the transform linear in x on kept positions: grad = scale·mask·grad).
func alphaDropoutCore[T DType](name string, x *Tensor[T], p float64, channelWise bool) (*Tensor[T], error) {
	if p < 0 || p >= 1 {
		return nil, fmt.Errorf("%w: %s probability %v outside [0,1)", ErrDimInvalid, name, p)
	}
	if channelWise && len(x.impl.sizes) < 2 {
		return nil, fmt.Errorf("%w: %s requires rank ≥ 2, got %v", ErrShapeMismatch, name, x.impl.sizes)
	}
	ap, scale, shift := alphaDropoutTransform(p)
	plane := 1
	if channelWise {
		plane = product(x.impl.sizes[2:])
	}
	var keep []bool
	return record(name, []*Tensor[T]{x},
		func() (*Tensor[T], error) {
			keep = make([]bool, x.impl.numel)
			out := make([]T, x.impl.numel)
			// mask draws: one per element (AlphaDropout) or per channel
			// (FeatureAlphaDropout; the whole plane shares the draw)
			nDraw := x.impl.numel / plane
			drops := make([]bool, nDraw)
			for i := range drops {
				drops[i] = rootRand.Float64() < p
			}
			for i := range out {
				if drops[i/plane] {
					out[i] = fromFloat64[T](scale*ap + shift)
					continue
				}
				keep[i] = true
				out[i] = fromFloat64[T](scale*asFloat64(x.impl.data[x.impl.offset+i]) + shift)
			}
			return tensorFrom(out, x.impl.sizes)
		},
		func(g, _ *Tensor[T]) ([]*Tensor[T], error) {
			gx := make([]T, g.impl.numel)
			for i := range gx {
				if keep[i] {
					gx[i] = scaleFloat(flatValue(g, i), scale)
				}
			}
			o, ferr := tensorFrom(gx, x.impl.sizes)
			return []*Tensor[T]{o}, ferr
		})
}

// AlphaDropout is SELU-native dropout (aten::alpha_dropout, F.alpha_dropout):
// each element is independently dropped with probability p, replaced by the
// SELU negative saturation α′ = −λ·α, then the whole tensor is mapped through
// scale·y+shift so the train output preserves the input mean/variance. Eval
// is identity (callers gate on the training flag).
func AlphaDropout[T DType](x *Tensor[T], p float64) (*Tensor[T], error) {
	return alphaDropoutCore("AlphaDropout", x, p, false)
}

// AlphaDropout is the method form of AlphaDropout.
func (x *Tensor[T]) AlphaDropout(p float64) (*Tensor[T], error) { return AlphaDropout(x, p) }

// FeatureAlphaDropout is channel-wise alpha dropout (aten
// feature_alpha_dropout, F.feature_alpha_dropout): whole channels are
// dropped to the scaled α′ saturation with the same scale/shift affine as
// AlphaDropout. Rank ≥ 2 required (torch rejects rank-1).
func FeatureAlphaDropout[T DType](x *Tensor[T], p float64) (*Tensor[T], error) {
	return alphaDropoutCore("FeatureAlphaDropout", x, p, true)
}

// FeatureAlphaDropout is the method form of FeatureAlphaDropout.
func (x *Tensor[T]) FeatureAlphaDropout(p float64) (*Tensor[T], error) {
	return FeatureAlphaDropout(x, p)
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
