package nn

import (
	"fmt"

	"github.com/aixfoundry/gotorch"
)

// out_loss.go：nn 包 loss/归一化层/转置卷积的 out= 写入变体（前批跳过项——
// 基础算子在 nn 包，根包不可反向导入，落地于此）。约定沿根包 out_*：XxxOut
// (dst, <基础算子参数>) error；写回经 gotorch.CopyFrom（形状一致校验
// ErrShapeMismatch、连续性校验 + 拷入），dst nil 惰性直接返回结果。仅包级
// 函数（out= 缓冲写入变体，双形态豁免沿根包 out_math.go 裁量）。torch
// 2.12.1 探针钉值随各条注明。

// outIntoN validates dst and copies src into it (root outInto contract:
// nil/shape/contiguity then copy; src nil-safe passthrough for lazy call).
func outIntoN[T gotorch.DType](dst, src *gotorch.Tensor[T]) (*gotorch.Tensor[T], error) {
	if dst == nil {
		return src, nil
	}
	if !src.IsContiguous() {
		return nil, fmt.Errorf("nn: out src must be contiguous")
	}
	if !dst.IsContiguous() {
		return nil, fmt.Errorf("nn: out dst must be contiguous (out= supports contiguous dst only)")
	}
	return dst.CopyFrom(src)
}

// BCEOut writes the binary cross entropy into dst
// (aten::binary_cross_entropy.out；torch 钉 bce([0.2,0.7],[0,1]|[0.1,0.9]
// mean) = 1.2962).
func BCEOut[T gotorch.DType](dst, input, target, weight *gotorch.Tensor[T], reduction Reduction) error {
	out, err := BCELoss(input, target, weight, reduction)
	if err != nil {
		return err
	}
	_, err = outIntoN(dst, out)
	return err
}

// BCEWithLogitsOut writes the fused stable BCE-on-logits into dst
// (aten::binary_cross_entropy_with_logits.out；torch 钉 mean = 0.5251).
func BCEWithLogitsOut[T gotorch.DType](dst, input, target *gotorch.Tensor[T], reduction Reduction) error {
	out, err := BCEWithLogitsLoss(input, target, reduction)
	if err != nil {
		return err
	}
	_, err = outIntoN(dst, out)
	return err
}

// MultiMarginOut writes the multi-class margin loss into dst
// (aten::multi_margin_loss.out；torch 钉 p=1 margin=1 mean = 0.8167).
func MultiMarginOut[T gotorch.DType](dst, input *gotorch.Tensor[T], target []int64, p int, margin float64, weight *gotorch.Tensor[T], reduction Reduction) error {
	out, err := MultiMarginLoss(input, target, p, margin, weight, reduction)
	if err != nil {
		return err
	}
	_, err = outIntoN(dst, out)
	return err
}

// SoftMarginOut writes the soft margin loss into dst
// (aten::soft_margin_loss.out；torch 钉 mean = 0.4422、sum = 1.7686).
func SoftMarginOut[T gotorch.DType](dst, input, target *gotorch.Tensor[T], reduction Reduction) error {
	out, err := SoftMarginLoss(input, target, reduction)
	if err != nil {
		return err
	}
	_, err = outIntoN(dst, out)
	return err
}

// NativeBatchNormOut writes the batch-norm output into dst
// (aten::native_batch_norm.out 单输出形态)。统计量显式传入（out= 语义：用
// 传入 buffer/权重计算，模块零随机初始化）；train=true 时 runningMean/
// runningVar/numBatchesTracked 就地更新（沿 BatchNorm2d.Forward 模块态）。
// torch 钉：x=[1..8][1,2,2,2] γ=[1,2] β=[0.5,−0.5] train momentum=0.1 →
// out 前 4 元 [−0.8416, 0.0528, 0.9472, 1.8416]、runningMean=[0.25,0.65]。
func NativeBatchNormOut[T gotorch.DType](dst, x, weight, bias, runningMean, runningVar *gotorch.Tensor[T], train bool, momentum, eps float64) error {
	b, err := batchNormFromStats(weight, bias, runningMean, runningVar, momentum, eps)
	if err != nil {
		return err
	}
	b.Training = train
	out, err := b.Forward(x)
	if err != nil {
		return err
	}
	_, err = outIntoN(dst, out)
	return err
}

// batchNormFromStats assembles a BatchNorm2d shell around explicit stats
// (no random init: weight/bias passed through verbatim; running buffers may
// be nil → zeros/ones；momentum/eps 沿 NewBatchNorm2d 的 0 → 默认约定).
func batchNormFromStats[T gotorch.DType](weight, bias, runningMean, runningVar *gotorch.Tensor[T], momentum, eps float64) (*BatchNorm2d[T], error) {
	if weight == nil {
		return nil, fmt.Errorf("nn: native_batch_norm weight must not be nil")
	}
	c := weight.Shape()[0]
	if momentum == 0 {
		momentum = 0.1
	}
	if eps == 0 {
		eps = 1e-5
	}
	b := &BatchNorm2d[T]{numFeatures: c, momentum: momentum, eps: eps}
	b.numBatchesTracked, _ = gotorch.Zeros[T]()
	if runningMean != nil {
		b.runningMean = runningMean
	} else {
		b.runningMean, _ = gotorch.Zeros[T](c)
	}
	if runningVar != nil {
		b.runningVar = runningVar
	} else {
		b.runningVar, _ = gotorch.Ones[T](c)
	}
	b.weight = weight
	if bias != nil {
		b.bias = bias
	}
	return b, nil
}

// SlowConvTranspose2dOut writes the transposed 2-D convolution into dst
// (aten::slow_conv_transpose2d.out；根包函数态 ConvTranspose2d 内核——模块
// 态持随机初始化权重，out= 语义要求显式权重入参，故函数态随本批在根包
// conv_funcs.go 落地)。torch 钉（x[1,2,2,2]/4, w[2,2,2,2]/7, b=[0.1,−0.2],
// stride=[2,1] padding=[1,0] output_padding=[0,1] dilation=[1,2]）：out[0,0,0,0]
// = 1.5286。
func SlowConvTranspose2dOut[T gotorch.DType](dst, x, weight, bias *gotorch.Tensor[T], stride, padding, outputPadding, dilation [2]int, groups int) error {
	s, p, op, d := dims2ToInts(stride), dims2ToInts(padding), dims2ToInts(outputPadding), dims2ToInts(dilation)
	out, err := gotorch.ConvTranspose2d(x, weight, bias, s, p, op, d, groups)
	if err != nil {
		return err
	}
	_, err = outIntoN(dst, out)
	return err
}

// SlowConvTranspose3dOut writes the transposed 3-D convolution into dst
// (aten::slow_conv_transpose3d.out；根包函数态 ConvTranspose3d 内核，groups
// 支持). torch 钉（x[1,2,2,2,2]/16, w[2,1,2,2,2]/16, groups=2, 全 stride/
// padding/output_padding/dilation=1）：out[0,0,2,2,2] = 0.19140625。
func SlowConvTranspose3dOut[T gotorch.DType](dst, x, weight, bias *gotorch.Tensor[T], stride, padding, outputPadding, dilation [3]int, groups int) error {
	out, err := gotorch.ConvTranspose3d(x, weight, bias, dims3ToInts(stride), dims3ToInts(padding), dims3ToInts(outputPadding), dims3ToInts(dilation), groups)
	if err != nil {
		return err
	}
	_, err = outIntoN(dst, out)
	return err
}

// dims2ToInts flattens a [2]int.
func dims2ToInts(v [2]int) []int { return []int{v[0], v[1]} }

// dims3ToInts flattens a [3]int.
func dims3ToInts(v [3]int) []int { return []int{v[0], v[1], v[2]} }
