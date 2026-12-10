package functional

import "github.com/aixfoundry/gotorch"

// ---------------------------------------------------------------- 激活

// Relu is F.relu (torch.nn.functional.relu, aten::relu).
func Relu[T gotorch.DType](t *gotorch.Tensor[T]) (*gotorch.Tensor[T], error) {
	return gotorch.Relu(t)
}

// Relu6 is F.relu6 (torch.nn.functional.relu6, aten::relu6).
func Relu6[T gotorch.DType](t *gotorch.Tensor[T]) (*gotorch.Tensor[T], error) {
	return gotorch.Relu6(t)
}

// Gelu is F.gelu (torch.nn.functional.gelu, aten::gelu)；root 导出名 GELU。
func Gelu[T gotorch.DType](t *gotorch.Tensor[T]) (*gotorch.Tensor[T], error) {
	return gotorch.GELU(t)
}

// Silu is F.silu (torch.nn.functional.silu, aten::silu)；root 导出名 SiLU。
func Silu[T gotorch.DType](t *gotorch.Tensor[T]) (*gotorch.Tensor[T], error) {
	return gotorch.SiLU(t)
}

// Elu is F.elu (torch.nn.functional.elu, aten::elu)；root 导出名 ELU。
func Elu[T gotorch.DType](t *gotorch.Tensor[T], alpha T) (*gotorch.Tensor[T], error) {
	return gotorch.ELU(t, alpha)
}

// Celu is F.celu (torch.nn.functional.celu, aten::celu)；root 导出名 CELU。
func Celu[T gotorch.DType](t *gotorch.Tensor[T], alpha T) (*gotorch.Tensor[T], error) {
	return gotorch.CELU(t, alpha)
}

// Selu is F.selu (torch.nn.functional.selu, aten::selu).
func Selu[T gotorch.DType](t *gotorch.Tensor[T]) (*gotorch.Tensor[T], error) {
	return gotorch.Selu(t)
}

// Mish is F.mish (torch.nn.functional.mish, aten::softshrink 之外的自定义核).
func Mish[T gotorch.DType](t *gotorch.Tensor[T]) (*gotorch.Tensor[T], error) {
	return gotorch.Mish(t)
}

// Softplus is F.softplus (torch.nn.functional.softplus, aten::softplus)；
// torch 的 beta/threshold 参数 root 未建模，仅默认形态。
func Softplus[T gotorch.DType](t *gotorch.Tensor[T]) (*gotorch.Tensor[T], error) {
	return gotorch.Softplus(t)
}

// Softshrink is F.softshrink (torch.nn.functional.softshrink, aten::softshrink).
func Softshrink[T gotorch.DType](t *gotorch.Tensor[T], lambd T) (*gotorch.Tensor[T], error) {
	return gotorch.Softshrink(t, lambd)
}

// Softsign is F.softsign (torch.nn.functional.softsign, aten::softsign).
func Softsign[T gotorch.DType](t *gotorch.Tensor[T]) (*gotorch.Tensor[T], error) {
	return gotorch.Softsign(t)
}

// Hardshrink is F.hardshrink (torch.nn.functional.hardshrink, aten::hardshrink).
func Hardshrink[T gotorch.DType](t *gotorch.Tensor[T], lambd T) (*gotorch.Tensor[T], error) {
	return gotorch.Hardshrink(t, lambd)
}

// Hardtanh is F.hardtanh (torch.nn.functional.hardtanh, aten::hardtanh).
func Hardtanh[T gotorch.DType](t *gotorch.Tensor[T], minVal, maxVal T) (*gotorch.Tensor[T], error) {
	return gotorch.Hardtanh(t, minVal, maxVal)
}

// Hardswish is F.hardswish (torch.nn.functional.hardswish, aten::hardswish).
func Hardswish[T gotorch.DType](t *gotorch.Tensor[T]) (*gotorch.Tensor[T], error) {
	return gotorch.Hardswish(t)
}

// Hardsigmoid is F.hardsigmoid (torch.nn.functional.hardsigmoid, aten::hardsigmoid).
func Hardsigmoid[T gotorch.DType](t *gotorch.Tensor[T]) (*gotorch.Tensor[T], error) {
	return gotorch.Hardsigmoid(t)
}

// LeakyRelu is F.leaky_relu (torch.nn.functional.leaky_relu, aten::leaky_relu)；
// root 导出名 LeakyReLU。
func LeakyRelu[T gotorch.DType](t *gotorch.Tensor[T], negativeSlope T) (*gotorch.Tensor[T], error) {
	return gotorch.LeakyReLU(t, negativeSlope)
}

// LogSigmoid is F.logsigmoid (torch.nn.functional.logsigmoid, aten::log_sigmoid).
func LogSigmoid[T gotorch.DType](t *gotorch.Tensor[T]) (*gotorch.Tensor[T], error) {
	return gotorch.LogSigmoid(t)
}

// Prelu is F.prelu (torch.nn.functional.prelu, aten::prelu)；root 导出名 PReLU。
func Prelu[T gotorch.DType](t, weight *gotorch.Tensor[T]) (*gotorch.Tensor[T], error) {
	return gotorch.PReLU(t, weight)
}

// Rrelu is F.rrelu (torch.nn.functional.rrelu, aten::rrelu)；root 导出名 RRelu。
func Rrelu[T gotorch.DType](t *gotorch.Tensor[T], lower, upper float64, train bool) (*gotorch.Tensor[T], error) {
	return gotorch.RRelu(t, lower, upper, train)
}

// Tanhshrink is F.tanhshrink (torch.nn.functional.tanhshrink, aten::tanhshrink).
func Tanhshrink[T gotorch.DType](t *gotorch.Tensor[T]) (*gotorch.Tensor[T], error) {
	return gotorch.Tanhshrink(t)
}

// Tanh is F.tanh (torch.nn.functional.tanh, aten::tanh).
func Tanh[T gotorch.DType](t *gotorch.Tensor[T]) (*gotorch.Tensor[T], error) {
	return gotorch.Tanh(t)
}

// Sigmoid is F.sigmoid (torch.nn.functional.sigmoid, aten::sigmoid).
func Sigmoid[T gotorch.DType](t *gotorch.Tensor[T]) (*gotorch.Tensor[T], error) {
	return gotorch.Sigmoid(t)
}

// Threshold is F.threshold (torch.nn.functional.threshold, aten::threshold).
func Threshold[T gotorch.DType](t *gotorch.Tensor[T], threshold, value T) (*gotorch.Tensor[T], error) {
	return gotorch.Threshold(t, threshold, value)
}

// Glu is F.glu (torch.nn.functional.glu, aten::glu)；root 导出名 GLU。
func Glu[T gotorch.DType](t *gotorch.Tensor[T], dim int) (*gotorch.Tensor[T], error) {
	return gotorch.GLU(t, dim)
}

// Softmax is F.softmax (torch.nn.functional.softmax, aten::softmax).
func Softmax[T gotorch.DType](t *gotorch.Tensor[T], dim int) (*gotorch.Tensor[T], error) {
	return gotorch.Softmax(t, dim)
}

// LogSoftmax is F.log_softmax (torch.nn.functional.log_softmax, aten::log_softmax).
func LogSoftmax[T gotorch.DType](t *gotorch.Tensor[T], dim int) (*gotorch.Tensor[T], error) {
	return gotorch.LogSoftmax(t, dim)
}

// Softmin is F.softmin (torch.nn.functional.softmin, aten::softmax 负输入).
func Softmin[T gotorch.DType](t *gotorch.Tensor[T], dim int) (*gotorch.Tensor[T], error) {
	return gotorch.Softmin(t, dim)
}

// GumbelSoftmax is F.gumbel_softmax (torch.nn.functional.gumbel_softmax).
func GumbelSoftmax[T gotorch.DType](logits *gotorch.Tensor[T], tau float64, hard bool, dim int) (*gotorch.Tensor[T], error) {
	return gotorch.GumbelSoftmax(logits, tau, hard, dim)
}

// AddRelu 是融合激活 add+relu（root 扩展，torch 无公开 F 对应，aten::_add_relu 同核）.
func AddRelu[T gotorch.DType](t, b *gotorch.Tensor[T]) (*gotorch.Tensor[T], error) {
	return gotorch.AddRelu(t, b)
}

// AddReluS 是 add+relu 的标量加数形态（root 扩展，同 AddRelu）.
func AddReluS[T gotorch.DType](t *gotorch.Tensor[T], s T) (*gotorch.Tensor[T], error) {
	return gotorch.AddReluS(t, s)
}

// --- 原地激活（F.relu_ / F.elu_ / … 下划线变体）---

// ReluInplace is F.relu_ (torch.nn.functional.relu_, aten::relu_).
func ReluInplace[T gotorch.DType](t *gotorch.Tensor[T]) (*gotorch.Tensor[T], error) {
	return gotorch.ReluInplace(t)
}

// EluInplace is F.elu_ (torch.nn.functional.elu_, aten::elu_)；root 导出名 ELUInplace。
func EluInplace[T gotorch.DType](t *gotorch.Tensor[T], alpha T) (*gotorch.Tensor[T], error) {
	return gotorch.ELUInplace(t, alpha)
}

// CeluInplace is F.celu_ (torch.nn.functional.celu_, aten::celu_)；root 导出名 CELUInplace。
func CeluInplace[T gotorch.DType](t *gotorch.Tensor[T], alpha T) (*gotorch.Tensor[T], error) {
	return gotorch.CeluInplace(t, alpha)
}

// LeakyReluInplace is F.leaky_relu_ (aten::leaky_relu_)；root 导出名 LeakyReLUInplace。
func LeakyReluInplace[T gotorch.DType](t *gotorch.Tensor[T], negativeSlope T) (*gotorch.Tensor[T], error) {
	return gotorch.LeakyReLUInplace(t, negativeSlope)
}

// HardtanhInplace is F.hardtanh_ (aten::hardtanh_).
func HardtanhInplace[T gotorch.DType](t *gotorch.Tensor[T], minVal, maxVal T) (*gotorch.Tensor[T], error) {
	return gotorch.HardtanhInplace(t, minVal, maxVal)
}

// HardswishInplace is F.hardswish_ (aten::hardswish_).
func HardswishInplace[T gotorch.DType](t *gotorch.Tensor[T]) (*gotorch.Tensor[T], error) {
	return gotorch.HardswishInplace(t)
}

// MishInplace is F.mish_ (aten::mish_).
func MishInplace[T gotorch.DType](t *gotorch.Tensor[T]) (*gotorch.Tensor[T], error) {
	return gotorch.MishInplace(t)
}

// SeluInplace is F.selu_ (aten::selu_).
func SeluInplace[T gotorch.DType](t *gotorch.Tensor[T]) (*gotorch.Tensor[T], error) {
	return gotorch.SeluInplace(t)
}

// SiluInplace is F.silu_ (aten::silu_).
func SiluInplace[T gotorch.DType](t *gotorch.Tensor[T]) (*gotorch.Tensor[T], error) {
	return gotorch.SiluInplace(t)
}

// ---------------------------------------------------------------- 卷积

// Conv1d is F.conv1d (torch.nn.functional.conv1d, aten::conv1d).
func Conv1d[T gotorch.DType](x, w, b *gotorch.Tensor[T], stride, padding, dilation, groups int) (*gotorch.Tensor[T], error) {
	return gotorch.Conv1d(x, w, b, stride, padding, dilation, groups)
}

// Conv2d is F.conv2d (torch.nn.functional.conv2d, aten::conv2d).
func Conv2d[T gotorch.DType](x, w, b *gotorch.Tensor[T], strides, paddings, dilations []int, groups int) (*gotorch.Tensor[T], error) {
	return gotorch.Conv2d(x, w, b, strides, paddings, dilations, groups)
}

// Conv3d is F.conv3d (torch.nn.functional.conv3d, aten::conv3d).
func Conv3d[T gotorch.DType](x, w, b *gotorch.Tensor[T], strides, paddings, dilations []int, groups int) (*gotorch.Tensor[T], error) {
	return gotorch.Conv3d(x, w, b, strides, paddings, dilations, groups)
}

// ConvTranspose1d is F.conv_transpose1d (torch.nn.functional.conv_transpose1d, aten::conv_transpose1d).
func ConvTranspose1d[T gotorch.DType](x, w, b *gotorch.Tensor[T], stride, padding, dilation, outputPadding, groups int) (*gotorch.Tensor[T], error) {
	return gotorch.ConvTranspose1d(x, w, b, stride, padding, dilation, outputPadding, groups)
}

// ConvTranspose2d is F.conv_transpose2d (aten::conv_transpose2d).
func ConvTranspose2d[T gotorch.DType](x, w, b *gotorch.Tensor[T], strides, paddings, outputPaddings, dilations []int, groups int) (*gotorch.Tensor[T], error) {
	return gotorch.ConvTranspose2d(x, w, b, strides, paddings, outputPaddings, dilations, groups)
}

// ConvTranspose3d is F.conv_transpose3d (aten::conv_transpose3d).
func ConvTranspose3d[T gotorch.DType](x, w, b *gotorch.Tensor[T], strides, paddings, outputPaddings, dilations []int, groups int) (*gotorch.Tensor[T], error) {
	return gotorch.ConvTranspose3d(x, w, b, strides, paddings, outputPaddings, dilations, groups)
}

// Conv1dPaddingMode 是 F.conv1d 的 padding 字符串形态（"same"/"valid"，torch
// F.conv1d padding 参数取 str 时走此路）；root 独立导出。
func Conv1dPaddingMode[T gotorch.DType](x, w, b *gotorch.Tensor[T], stride int, padding string, dilation, groups int) (*gotorch.Tensor[T], error) {
	return gotorch.Conv1dPaddingMode(x, w, b, stride, padding, dilation, groups)
}

// Conv2dPaddingMode 是 F.conv2d 的 padding 字符串形态（同 Conv1dPaddingMode）。
func Conv2dPaddingMode[T gotorch.DType](x, w, b *gotorch.Tensor[T], strides []int, padding string, dilations []int, groups int) (*gotorch.Tensor[T], error) {
	return gotorch.Conv2dPaddingMode(x, w, b, strides, padding, dilations, groups)
}

// Fold is F.fold (torch.nn.functional.fold, aten::col2im).
func Fold[T gotorch.DType](input *gotorch.Tensor[T], outputSize, kernelSize, stride, padding, dilation []int) (*gotorch.Tensor[T], error) {
	return gotorch.Fold(input, outputSize, kernelSize, stride, padding, dilation)
}

// Col2im 是 F.fold 的 aten 原名（aten::col2im，与 Fold 同核）。
func Col2im[T gotorch.DType](input *gotorch.Tensor[T], outputSize, kernelSize, stride, padding, dilation []int) (*gotorch.Tensor[T], error) {
	return gotorch.Col2im(input, outputSize, kernelSize, stride, padding, dilation)
}

// Im2col is F.unfold (torch.nn.functional.unfold, aten::im2col)。注意与
// aten::unfold（沿维滑窗视图）不同名同形——root 的 Unfold 是后者。
func Im2col[T gotorch.DType](input *gotorch.Tensor[T], kernelSize, stride, padding, dilation []int) (*gotorch.Tensor[T], error) {
	return gotorch.Im2col(input, kernelSize, stride, padding, dilation)
}

// ---------------------------------------------------------------- 池化

// AvgPool1d is F.avg_pool1d (torch.nn.functional.avg_pool1d, aten::avg_pool1d).
func AvgPool1d[T gotorch.DType](x *gotorch.Tensor[T], kernel, stride []int, padding int, countIncludePad, ceilMode bool) (*gotorch.Tensor[T], error) {
	return gotorch.AvgPool1d(x, kernel, stride, padding, countIncludePad, ceilMode)
}

// AvgPool2d is F.avg_pool2d (aten::avg_pool2d).
func AvgPool2d[T gotorch.DType](x *gotorch.Tensor[T], kernel, stride []int, padding, dilation int, countIncludePad bool) (*gotorch.Tensor[T], error) {
	return gotorch.AvgPool2d(x, kernel, stride, padding, dilation, countIncludePad)
}

// AvgPool3d is F.avg_pool3d (aten::avg_pool3d).
func AvgPool3d[T gotorch.DType](x *gotorch.Tensor[T], kernel, stride []int, padding, dilation int, countIncludePad bool) (*gotorch.Tensor[T], error) {
	return gotorch.AvgPool3d(x, kernel, stride, padding, dilation, countIncludePad)
}

// MaxPool1d is F.max_pool1d (torch.nn.functional.max_pool1d, aten::max_pool1d).
func MaxPool1d[T gotorch.DType](x *gotorch.Tensor[T], kernel, stride []int, padding, dilation int) (*gotorch.Tensor[T], error) {
	return gotorch.MaxPool1d(x, kernel, stride, padding, dilation)
}

// MaxPool2d is F.max_pool2d (aten::max_pool2d).
func MaxPool2d[T gotorch.DType](x *gotorch.Tensor[T], kernel, stride []int, padding, dilation int) (*gotorch.Tensor[T], error) {
	return gotorch.MaxPool2d(x, kernel, stride, padding, dilation)
}

// MaxPool3d is F.max_pool3d (aten::max_pool3d).
func MaxPool3d[T gotorch.DType](x *gotorch.Tensor[T], kernel, stride []int, padding, dilation int) (*gotorch.Tensor[T], error) {
	return gotorch.MaxPool3d(x, kernel, stride, padding, dilation)
}

// MaxPool1dWithIndices is F.max_pool1d_with_indices (aten::max_pool1d_with_indices).
func MaxPool1dWithIndices[T gotorch.DType](x *gotorch.Tensor[T], kernel, stride []int, padding, dilation int) (*gotorch.Tensor[T], *gotorch.Tensor[int64], error) {
	return gotorch.MaxPool1dWithIndices(x, kernel, stride, padding, dilation)
}

// MaxPool2dWithIndices is F.max_pool2d_with_indices (aten::max_pool2d_with_indices).
func MaxPool2dWithIndices[T gotorch.DType](x *gotorch.Tensor[T], kernel, stride []int, padding, dilation int) (*gotorch.Tensor[T], *gotorch.Tensor[int64], error) {
	return gotorch.MaxPool2dWithIndices(x, kernel, stride, padding, dilation)
}

// MaxPool3dWithIndices is F.max_pool3d_with_indices (aten::max_pool3d_with_indices).
func MaxPool3dWithIndices[T gotorch.DType](x *gotorch.Tensor[T], kernel, stride []int, padding, dilation int) (*gotorch.Tensor[T], *gotorch.Tensor[int64], error) {
	return gotorch.MaxPool3dWithIndices(x, kernel, stride, padding, dilation)
}

// MaxUnpool1d is F.max_unpool1d (torch.nn.functional.max_unpool1d, aten::max_unpool1d).
func MaxUnpool1d[T gotorch.DType](input *gotorch.Tensor[T], indices *gotorch.Tensor[int64], outputSize []int) (*gotorch.Tensor[T], error) {
	return gotorch.MaxUnpool1d(input, indices, outputSize)
}

// MaxUnpool2d is F.max_unpool2d (aten::max_unpool2d).
func MaxUnpool2d[T gotorch.DType](input *gotorch.Tensor[T], indices *gotorch.Tensor[int64], outputSize []int) (*gotorch.Tensor[T], error) {
	return gotorch.MaxUnpool2d(input, indices, outputSize)
}

// MaxUnpool3d is F.max_unpool3d (aten::max_unpool3d).
func MaxUnpool3d[T gotorch.DType](input *gotorch.Tensor[T], indices *gotorch.Tensor[int64], outputSize []int) (*gotorch.Tensor[T], error) {
	return gotorch.MaxUnpool3d(input, indices, outputSize)
}

// AdaptiveAvgPool1d is F.adaptive_avg_pool1d (aten::adaptive_avg_pool1d).
func AdaptiveAvgPool1d[T gotorch.DType](x *gotorch.Tensor[T], oL int) (*gotorch.Tensor[T], error) {
	return gotorch.AdaptiveAvgPool1d(x, oL)
}

// AdaptiveAvgPool2d is F.adaptive_avg_pool2d (aten::adaptive_avg_pool2d).
func AdaptiveAvgPool2d[T gotorch.DType](x *gotorch.Tensor[T], oH, oW int) (*gotorch.Tensor[T], error) {
	return gotorch.AdaptiveAvgPool2d(x, oH, oW)
}

// AdaptiveAvgPool3d is F.adaptive_avg_pool3d (aten::adaptive_avg_pool3d).
func AdaptiveAvgPool3d[T gotorch.DType](x *gotorch.Tensor[T], oD, oH, oW int) (*gotorch.Tensor[T], error) {
	return gotorch.AdaptiveAvgPool3d(x, oD, oH, oW)
}

// AdaptiveMaxPool1d is F.adaptive_max_pool1d (aten::adaptive_max_pool1d).
func AdaptiveMaxPool1d[T gotorch.DType](x *gotorch.Tensor[T], oL int) (*gotorch.Tensor[T], error) {
	return gotorch.AdaptiveMaxPool1d(x, oL)
}

// AdaptiveMaxPool2d is F.adaptive_max_pool2d (aten::adaptive_max_pool2d).
func AdaptiveMaxPool2d[T gotorch.DType](x *gotorch.Tensor[T], oH, oW int) (*gotorch.Tensor[T], error) {
	return gotorch.AdaptiveMaxPool2d(x, oH, oW)
}

// AdaptiveMaxPool3d is F.adaptive_max_pool3d (aten::adaptive_max_pool3d).
func AdaptiveMaxPool3d[T gotorch.DType](x *gotorch.Tensor[T], oD, oH, oW int) (*gotorch.Tensor[T], error) {
	return gotorch.AdaptiveMaxPool3d(x, oD, oH, oW)
}

// AdaptiveMaxPool1dWithIndices is F.adaptive_max_pool1d_with_indices.
func AdaptiveMaxPool1dWithIndices[T gotorch.DType](x *gotorch.Tensor[T], oL int) (*gotorch.Tensor[T], *gotorch.Tensor[int64], error) {
	return gotorch.AdaptiveMaxPool1dWithIndices(x, oL)
}

// AdaptiveMaxPool2dWithIndices is F.adaptive_max_pool2d_with_indices.
func AdaptiveMaxPool2dWithIndices[T gotorch.DType](x *gotorch.Tensor[T], oH, oW int) (*gotorch.Tensor[T], *gotorch.Tensor[int64], error) {
	return gotorch.AdaptiveMaxPool2dWithIndices(x, oH, oW)
}

// AdaptiveMaxPool3dWithIndices is F.adaptive_max_pool3d_with_indices.
func AdaptiveMaxPool3dWithIndices[T gotorch.DType](x *gotorch.Tensor[T], oD, oH, oW int) (*gotorch.Tensor[T], *gotorch.Tensor[int64], error) {
	return gotorch.AdaptiveMaxPool3dWithIndices(x, oD, oH, oW)
}

// FractionalMaxPool2d is F.fractional_max_pool2d (aten::fractional_max_pool2d).
func FractionalMaxPool2d[T gotorch.DType](x *gotorch.Tensor[T], kernel, outputSize []int, randomSamples *gotorch.Tensor[T]) (*gotorch.Tensor[T], error) {
	return gotorch.FractionalMaxPool2d(x, kernel, outputSize, randomSamples)
}

// FractionalMaxPool3d is F.fractional_max_pool3d (aten::fractional_max_pool3d).
func FractionalMaxPool3d[T gotorch.DType](x *gotorch.Tensor[T], kernel, outputSize []int, randomSamples *gotorch.Tensor[T]) (*gotorch.Tensor[T], error) {
	return gotorch.FractionalMaxPool3d(x, kernel, outputSize, randomSamples)
}

// FractionalMaxPool2dWithIndices is F.fractional_max_pool2d_with_indices.
func FractionalMaxPool2dWithIndices[T gotorch.DType](x *gotorch.Tensor[T], kernel, outputSize []int, randomSamples *gotorch.Tensor[T]) (*gotorch.Tensor[T], *gotorch.Tensor[int64], error) {
	return gotorch.FractionalMaxPool2dWithIndices(x, kernel, outputSize, randomSamples)
}

// FractionalMaxPool3dWithIndices is F.fractional_max_pool3d_with_indices.
func FractionalMaxPool3dWithIndices[T gotorch.DType](x *gotorch.Tensor[T], kernel, outputSize []int, randomSamples *gotorch.Tensor[T]) (*gotorch.Tensor[T], *gotorch.Tensor[int64], error) {
	return gotorch.FractionalMaxPool3dWithIndices(x, kernel, outputSize, randomSamples)
}

// LPPool1d is F.lp_pool1d (torch.nn.functional.lp_pool1d).
func LPPool1d[T gotorch.DType](x *gotorch.Tensor[T], p float64, kernel, stride []int) (*gotorch.Tensor[T], error) {
	return gotorch.LPPool1d(x, p, kernel, stride)
}

// LPPool2d is F.lp_pool2d (torch.nn.functional.lp_pool2d).
func LPPool2d[T gotorch.DType](x *gotorch.Tensor[T], p float64, kernel, stride []int) (*gotorch.Tensor[T], error) {
	return gotorch.LPPool2d(x, p, kernel, stride)
}

// LPPool3d is F.lp_pool3d (torch.nn.functional.lp_pool3d).
func LPPool3d[T gotorch.DType](x *gotorch.Tensor[T], p float64, kernel, stride []int) (*gotorch.Tensor[T], error) {
	return gotorch.LPPool3d(x, p, kernel, stride)
}

// ---------------------------------------------------------------- padding

// FPad is F.pad (torch.nn.functional.pad)：constant/reflect/replicate/circular
// 各模式与 1..3 个尾维填充统一入口。
func FPad[T gotorch.DType](x *gotorch.Tensor[T], pad []int, mode string, value T) (*gotorch.Tensor[T], error) {
	return gotorch.FPad(x, pad, mode, value)
}

// ConstantPadNd is F.constant_pad_nd (aten::constant_pad_nd)；F.pad 的 constant 路径。
func ConstantPadNd[T gotorch.DType](x *gotorch.Tensor[T], pad []int, value T) (*gotorch.Tensor[T], error) {
	return gotorch.ConstantPadNd(x, pad, value)
}

// ReflectionPad1d is F.reflection_pad1d (aten::reflection_pad1d).
func ReflectionPad1d[T gotorch.DType](x *gotorch.Tensor[T], left, right int) (*gotorch.Tensor[T], error) {
	return gotorch.ReflectionPad1d(x, left, right)
}

// ReflectionPad2d is F.reflection_pad2d (aten::reflection_pad2d).
func ReflectionPad2d[T gotorch.DType](x *gotorch.Tensor[T], padding []int) (*gotorch.Tensor[T], error) {
	return gotorch.ReflectionPad2d(x, padding)
}

// ReflectionPad3d is F.reflection_pad3d (aten::reflection_pad3d)；padding
// 6 值 last-dim-first。ZeroPad 无独立函数——F.pad(FPad) mode="zeros" 与
// ConstantPadNd 同核覆盖（torch zero pad 即 constant 0 填充）。
func ReflectionPad3d[T gotorch.DType](x *gotorch.Tensor[T], padding []int) (*gotorch.Tensor[T], error) {
	return gotorch.ReflectionPad3d(x, padding)
}

// ReplicationPad1d is F.replication_pad1d (aten::replication_pad1d).
func ReplicationPad1d[T gotorch.DType](x *gotorch.Tensor[T], left, right int) (*gotorch.Tensor[T], error) {
	return gotorch.ReplicationPad1d(x, left, right)
}

// ReplicationPad2d is F.replication_pad2d (aten::replication_pad2d).
func ReplicationPad2d[T gotorch.DType](x *gotorch.Tensor[T], padding []int) (*gotorch.Tensor[T], error) {
	return gotorch.ReplicationPad2d(x, padding)
}

// ReplicationPad3d is F.replication_pad3d (aten::replication_pad3d).
func ReplicationPad3d[T gotorch.DType](x *gotorch.Tensor[T], padding []int) (*gotorch.Tensor[T], error) {
	return gotorch.ReplicationPad3d(x, padding)
}

// ---------------------------------------------------------------- 归一化

// LayerNorm is F.layer_norm (torch.nn.functional.layer_norm, aten::layer_norm).
func LayerNorm[T gotorch.DType](x *gotorch.Tensor[T], normalizedShape []int, weight, bias *gotorch.Tensor[T], eps float64) (*gotorch.Tensor[T], error) {
	return gotorch.LayerNorm(x, normalizedShape, weight, bias, eps)
}

// GroupNorm is F.group_norm (aten::group_norm).
func GroupNorm[T gotorch.DType](x *gotorch.Tensor[T], groups int, weight, bias *gotorch.Tensor[T], eps float64) (*gotorch.Tensor[T], error) {
	return gotorch.GroupNorm(x, groups, weight, bias, eps)
}

// InstanceNorm is F.instance_norm (aten::instance_norm).
func InstanceNorm[T gotorch.DType](x, weight, bias, runningMean, runningVar *gotorch.Tensor[T], momentum, eps float64) (*gotorch.Tensor[T], error) {
	return gotorch.InstanceNorm(x, weight, bias, runningMean, runningVar, momentum, eps)
}

// BatchNorm is F.batch_norm (torch.nn.functional.batch_norm,
// aten::native_batch_norm)；weight/bias 与 running 统计均可 nil（eval 需要
// running 统计）。
func BatchNorm[T gotorch.DType](x, runningMean, runningVar, weight, bias *gotorch.Tensor[T], training bool, momentum, eps float64) (*gotorch.Tensor[T], error) {
	return gotorch.BatchNorm(x, runningMean, runningVar, weight, bias, training, momentum, eps)
}

// LocalResponseNorm is F.local_response_norm (aten::local_response_norm).
func LocalResponseNorm[T gotorch.DType](x *gotorch.Tensor[T], size int, alpha, beta, k float64) (*gotorch.Tensor[T], error) {
	return gotorch.LocalResponseNorm(x, size, alpha, beta, k)
}

// Normalize is F.normalize (torch.nn.functional.normalize).
func Normalize[T gotorch.DType](x *gotorch.Tensor[T], p float64, dim int, eps float64) (*gotorch.Tensor[T], error) {
	return gotorch.Normalize(x, p, dim, eps)
}

// RmsNorm is F.rms_norm (torch.nn.functional.rms_norm)。
func RmsNorm[T gotorch.DType](x *gotorch.Tensor[T], normalizedShape []int, weight *gotorch.Tensor[T], eps *float64) (*gotorch.Tensor[T], error) {
	return gotorch.RmsNorm(x, normalizedShape, weight, eps)
}

// ---------------------------------------------------------------- dropout

// Dropout is F.dropout (torch.nn.functional.dropout, aten::dropout)；
// train 对应 torch 的 training。
func Dropout[T gotorch.DType](x *gotorch.Tensor[T], p float64, train bool) (*gotorch.Tensor[T], error) {
	return gotorch.Dropout(x, p, train)
}

// Dropout1d is F.dropout1d (aten::feature_dropout 的通道形态).
func Dropout1d[T gotorch.DType](x *gotorch.Tensor[T], p float64) (*gotorch.Tensor[T], error) {
	return gotorch.Dropout1d(x, p)
}

// Dropout2d is F.dropout2d (torch.nn.functional.dropout2d).
func Dropout2d[T gotorch.DType](x *gotorch.Tensor[T], p float64) (*gotorch.Tensor[T], error) {
	return gotorch.Dropout2d(x, p)
}

// Dropout3d is F.dropout3d (torch.nn.functional.dropout3d).
func Dropout3d[T gotorch.DType](x *gotorch.Tensor[T], p float64) (*gotorch.Tensor[T], error) {
	return gotorch.Dropout3d(x, p)
}

// AlphaDropout is F.alpha_dropout (torch.nn.functional.alpha_dropout).
func AlphaDropout[T gotorch.DType](x *gotorch.Tensor[T], p float64) (*gotorch.Tensor[T], error) {
	return gotorch.AlphaDropout(x, p)
}

// FeatureAlphaDropout is F.feature_alpha_dropout (torch.nn.functional.feature_alpha_dropout).
func FeatureAlphaDropout[T gotorch.DType](x *gotorch.Tensor[T], p float64) (*gotorch.Tensor[T], error) {
	return gotorch.FeatureAlphaDropout(x, p)
}

// FeatureDropout is F.feature_dropout (torch.nn.functional.feature_dropout).
func FeatureDropout[T gotorch.DType](x *gotorch.Tensor[T], p float64, train bool) (*gotorch.Tensor[T], error) {
	return gotorch.FeatureDropout(x, p, train)
}

// ---------------------------------------------------------------- loss

// SmoothL1Loss is F.smooth_l1_loss (torch.nn.functional.smooth_l1_loss, aten::smooth_l1_loss).
func SmoothL1Loss[T gotorch.DType](input, target *gotorch.Tensor[T], beta float64, reduction gotorch.Reduction) (*gotorch.Tensor[T], error) {
	return gotorch.SmoothL1Loss(input, target, beta, reduction)
}

// NllLossNd is F.nll_loss（rank≥3 通用形态，aten::nll_loss_forward；
// root 按秩拆成 Nd/2d 两个导出）.
func NllLossNd[T gotorch.DType](input, target, weight *gotorch.Tensor[T], ignoreIndex int64, reduction gotorch.Reduction) (*gotorch.Tensor[T], error) {
	return gotorch.NllLossNd(input, target, weight, ignoreIndex, reduction)
}

// NllLoss2d is F.nll_loss（4-D 空间形态，aten::nll_loss2d_forward）。
func NllLoss2d[T gotorch.DType](input, target, weight *gotorch.Tensor[T], ignoreIndex int64, reduction gotorch.Reduction) (*gotorch.Tensor[T], error) {
	return gotorch.NllLoss2d(input, target, weight, ignoreIndex, reduction)
}

// MultilabelMarginLoss is F.multilabel_margin_loss (aten::multilabel_margin_loss_forward).
func MultilabelMarginLoss[T gotorch.DType](input, target *gotorch.Tensor[T], reduction gotorch.Reduction) (*gotorch.Tensor[T], error) {
	return gotorch.MultilabelMarginLoss(input, target, reduction)
}

// L1Loss is F.l1_loss (torch.nn.functional.l1_loss, aten::l1_loss).
func L1Loss[T gotorch.DType](input, target *gotorch.Tensor[T], reduction gotorch.Reduction) (*gotorch.Tensor[T], error) {
	return gotorch.L1Loss(input, target, reduction)
}

// MseLoss is F.mse_loss (aten::mse_loss)。
func MseLoss[T gotorch.DType](input, target *gotorch.Tensor[T], reduction gotorch.Reduction) (*gotorch.Tensor[T], error) {
	return gotorch.MseLoss(input, target, reduction)
}

// HuberLoss is F.huber_loss (aten::huber_loss)。
func HuberLoss[T gotorch.DType](input, target *gotorch.Tensor[T], delta float64, reduction gotorch.Reduction) (*gotorch.Tensor[T], error) {
	return gotorch.HuberLoss(input, target, delta, reduction)
}

// BceLoss is F.binary_cross_entropy (aten::binary_cross_entropy)。
func BceLoss[T gotorch.DType](input, target, weight *gotorch.Tensor[T], reduction gotorch.Reduction) (*gotorch.Tensor[T], error) {
	return gotorch.BceLoss(input, target, weight, reduction)
}

// BceWithLogitsLoss is F.binary_cross_entropy_with_logits
// (aten::binary_cross_entropy_with_logits)。
func BceWithLogitsLoss[T gotorch.DType](input, target *gotorch.Tensor[T], reduction gotorch.Reduction) (*gotorch.Tensor[T], error) {
	return gotorch.BceWithLogitsLoss(input, target, reduction)
}

// CrossEntropyLoss is F.cross_entropy (aten::cross_entropy_loss)。
func CrossEntropyLoss[T gotorch.DType](input *gotorch.Tensor[T], target []int64, reduction gotorch.Reduction) (*gotorch.Tensor[T], error) {
	return gotorch.CrossEntropyLoss(input, target, reduction)
}

// KLDiv is F.kl_div (aten::kl_div)；reduction 沿 torch 字符串形态。
func KLDiv[T gotorch.DType](input, target *gotorch.Tensor[T], reduction string) (*gotorch.Tensor[T], error) {
	return gotorch.KLDiv(input, target, reduction)
}

// PoissonNllLoss is F.poisson_nll_loss (aten::poisson_nll_loss)。
func PoissonNllLoss[T gotorch.DType](input, target *gotorch.Tensor[T], logInput, full bool, reduction gotorch.Reduction) (*gotorch.Tensor[T], error) {
	return gotorch.PoissonNllLoss(input, target, logInput, full, reduction)
}

// GaussianNllLoss is F.gaussian_nll_loss (aten::gaussian_nll_loss)。
func GaussianNllLoss[T gotorch.DType](input, target, varT *gotorch.Tensor[T], full bool, reduction gotorch.Reduction) (*gotorch.Tensor[T], error) {
	return gotorch.GaussianNllLoss(input, target, varT, full, reduction)
}

// MarginRankingLoss is F.margin_ranking_loss (aten::margin_ranking_loss)。
func MarginRankingLoss[T gotorch.DType](input1, input2, target *gotorch.Tensor[T], margin float64, reduction gotorch.Reduction) (*gotorch.Tensor[T], error) {
	return gotorch.MarginRankingLoss(input1, input2, target, margin, reduction)
}

// HingeEmbeddingLoss is F.hinge_embedding_loss (aten::hinge_embedding_loss)。
func HingeEmbeddingLoss[T gotorch.DType](input, target *gotorch.Tensor[T], margin float64, reduction gotorch.Reduction) (*gotorch.Tensor[T], error) {
	return gotorch.HingeEmbeddingLoss(input, target, margin, reduction)
}

// SoftMarginLoss is F.soft_margin_loss (aten::soft_margin_loss)。
func SoftMarginLoss[T gotorch.DType](input, target *gotorch.Tensor[T], reduction gotorch.Reduction) (*gotorch.Tensor[T], error) {
	return gotorch.SoftMarginLoss(input, target, reduction)
}

// MultiMarginLoss is F.multi_margin_loss (aten::multi_margin_loss)。
func MultiMarginLoss[T gotorch.DType](input *gotorch.Tensor[T], target []int64, p int, margin float64, weight *gotorch.Tensor[T], reduction gotorch.Reduction) (*gotorch.Tensor[T], error) {
	return gotorch.MultiMarginLoss(input, target, p, margin, weight, reduction)
}

// MultiLabelSoftMarginLoss is F.multilabel_soft_margin_loss
// (aten::multilabel_soft_margin_loss)。
func MultiLabelSoftMarginLoss[T gotorch.DType](input, target, weight *gotorch.Tensor[T], reduction gotorch.Reduction) (*gotorch.Tensor[T], error) {
	return gotorch.MultiLabelSoftMarginLoss(input, target, weight, reduction)
}

// CosineEmbeddingLoss is F.cosine_embedding_loss
// (aten::cosine_embedding_loss)。
func CosineEmbeddingLoss[T gotorch.DType](input1, input2, target *gotorch.Tensor[T], margin float64, reduction gotorch.Reduction) (*gotorch.Tensor[T], error) {
	return gotorch.CosineEmbeddingLoss(input1, input2, target, margin, reduction)
}

// TripletMarginLoss is F.triplet_margin_loss (aten::triplet_margin_loss)。
func TripletMarginLoss[T gotorch.DType](anchor, positive, negative *gotorch.Tensor[T], margin, p float64, swap bool, reduction gotorch.Reduction) (*gotorch.Tensor[T], error) {
	return gotorch.TripletMarginLoss(anchor, positive, negative, margin, p, swap, reduction)
}

// TripletMarginWithDistanceLoss is F.triplet_margin_with_distance_loss
// (aten::triplet_margin_with_distance_loss)；distanceFn 可 nil（2-范数默认）。
func TripletMarginWithDistanceLoss[T gotorch.DType](anchor, positive, negative *gotorch.Tensor[T], distanceFn func(a, b *gotorch.Tensor[T]) (*gotorch.Tensor[T], error), margin float64, swap bool, reduction gotorch.Reduction) (*gotorch.Tensor[T], error) {
	return gotorch.TripletMarginWithDistanceLoss(anchor, positive, negative, distanceFn, margin, swap, reduction)
}

// CtcLoss is F.ctc_loss (aten::ctc_loss)；仅 float32 log-probs。
func CtcLoss(logProbs *gotorch.Tensor[float32], targets *gotorch.Tensor[int64], inputLengths, targetLengths []int64, blank int64, reduction gotorch.Reduction, zeroInfinity bool) (*gotorch.Tensor[float32], error) {
	return gotorch.CtcLoss(logProbs, targets, inputLengths, targetLengths, blank, reduction, zeroInfinity)
}

// CosineSimilarity is F.cosine_similarity (aten::cosine_similarity)。
func CosineSimilarity[T gotorch.DType](x1, x2 *gotorch.Tensor[T], dim int, eps float64) (*gotorch.Tensor[T], error) {
	return gotorch.CosineSimilarity(x1, x2, dim, eps)
}

// PairwiseDistance is F.pairwise_distance (aten::pairwise_distance)。
func PairwiseDistance[T gotorch.DType](x1, x2 *gotorch.Tensor[T], p, eps float64) (*gotorch.Tensor[T], error) {
	return gotorch.PairwiseDistance(x1, x2, p, eps)
}

// ------------------------------------------------- 线性 / 嵌入 / 距离

// Linear is F.linear (torch.nn.functional.linear, aten::linear)；bias 可 nil。
func Linear[T gotorch.DType](input, weight, bias *gotorch.Tensor[T]) (*gotorch.Tensor[T], error) {
	return gotorch.Linear(input, weight, bias)
}

// Bilinear is F.bilinear (torch.nn.functional.bilinear, aten::bilinear).
func Bilinear[T gotorch.DType](x1, x2, w, b *gotorch.Tensor[T]) (*gotorch.Tensor[T], error) {
	return gotorch.Bilinear(x1, x2, w, b)
}

// Embedding is F.embedding (torch.nn.functional.embedding, aten::embedding)。
func Embedding[T gotorch.DType](weight *gotorch.Tensor[T], indices *gotorch.Tensor[int64]) (*gotorch.Tensor[T], error) {
	return gotorch.Embedding(weight, indices)
}

// EmbeddingBag is F.embedding_bag (aten::embedding_bag).
func EmbeddingBag[T gotorch.DType](weight *gotorch.Tensor[T], input, offsets *gotorch.Tensor[int64], mode gotorch.EmbeddingBagMode, perSampleWeights *gotorch.Tensor[T], paddingIdx int) (*gotorch.Tensor[T], error) {
	return gotorch.EmbeddingBag(weight, input, offsets, mode, perSampleWeights, paddingIdx)
}

// EmbeddingRenorm_ is F.embedding_renorm_ (torch.nn.functional.embedding_renorm_，
// 原地 renorm，签名沿 root 导出).
func EmbeddingRenorm_[T gotorch.DType](weight *gotorch.Tensor[T], indices *gotorch.Tensor[int64], maxNorm, normType float64) (*gotorch.Tensor[T], error) {
	return gotorch.EmbeddingRenorm_(weight, indices, maxNorm, normType)
}

// OneHot is F.one_hot (torch.nn.functional.one_hot, aten::one_hot)。
func OneHot(x *gotorch.Tensor[int64], numClasses int) (*gotorch.Tensor[int64], error) {
	return gotorch.OneHot(x, numClasses)
}

// Pdist is F.pdist (torch.nn.functional.pdist, aten::pdist).
func Pdist[T gotorch.DType](x *gotorch.Tensor[T], p float64) (*gotorch.Tensor[T], error) {
	return gotorch.Pdist(x, p)
}

// Cdist is F.cdist (torch.nn.functional.cdist, aten::cdist).
func Cdist[T gotorch.DType](x1, x2 *gotorch.Tensor[T], p float64) (*gotorch.Tensor[T], error) {
	return gotorch.Cdist(x1, x2, p)
}

// ------------------------------------------------- 上采样 / 几何

// Interpolate is F.interpolate (torch.nn.functional.interpolate)；mode 取
// root 的字符串约定（nearest/linear/bilinear/bicubic/trilinear/area…）。
func Interpolate[T gotorch.DType](x *gotorch.Tensor[T], mode string, size []int, scaleFactor []float64, alignCorners, recomputeScaleFactor bool) (*gotorch.Tensor[T], error) {
	return gotorch.Interpolate(x, mode, size, scaleFactor, alignCorners, recomputeScaleFactor)
}

// UpsampleNearest1d is aten::upsample_nearest1d（F.interpolate nearest 1-D 内核）。
func UpsampleNearest1d[T gotorch.DType](x *gotorch.Tensor[T], oL int) (*gotorch.Tensor[T], error) {
	return gotorch.UpsampleNearest1d(x, oL)
}

// UpsampleNearest2d is aten::upsample_nearest2d.
func UpsampleNearest2d[T gotorch.DType](x *gotorch.Tensor[T], oH, oW int) (*gotorch.Tensor[T], error) {
	return gotorch.UpsampleNearest2d(x, oH, oW)
}

// UpsampleNearest3d is aten::upsample_nearest3d.
func UpsampleNearest3d[T gotorch.DType](x *gotorch.Tensor[T], oD, oH, oW int) (*gotorch.Tensor[T], error) {
	return gotorch.UpsampleNearest3d(x, oD, oH, oW)
}

// UpsampleNearestExact1d is aten::upsample_nearest_exact1d.
func UpsampleNearestExact1d[T gotorch.DType](x *gotorch.Tensor[T], oL int) (*gotorch.Tensor[T], error) {
	return gotorch.UpsampleNearestExact1d(x, oL)
}

// UpsampleNearestExact2d is aten::upsample_nearest_exact2d.
func UpsampleNearestExact2d[T gotorch.DType](x *gotorch.Tensor[T], oH, oW int) (*gotorch.Tensor[T], error) {
	return gotorch.UpsampleNearestExact2d(x, oH, oW)
}

// UpsampleNearestExact3d is aten::upsample_nearest_exact3d.
func UpsampleNearestExact3d[T gotorch.DType](x *gotorch.Tensor[T], oD, oH, oW int) (*gotorch.Tensor[T], error) {
	return gotorch.UpsampleNearestExact3d(x, oD, oH, oW)
}

// UpsampleLinear1d is aten::upsample_linear1d.
func UpsampleLinear1d[T gotorch.DType](x *gotorch.Tensor[T], oL int, alignCorners bool) (*gotorch.Tensor[T], error) {
	return gotorch.UpsampleLinear1d(x, oL, alignCorners)
}

// UpsampleBilinear2d is aten::upsample_bilinear2d.
func UpsampleBilinear2d[T gotorch.DType](x *gotorch.Tensor[T], oH, oW int, alignCorners bool) (*gotorch.Tensor[T], error) {
	return gotorch.UpsampleBilinear2d(x, oH, oW, alignCorners)
}

// UpsampleBilinear2dAA is aten::upsample_bilinear2d 的 antialias=true 形态。
func UpsampleBilinear2dAA[T gotorch.DType](x *gotorch.Tensor[T], oH, oW int, alignCorners bool) (*gotorch.Tensor[T], error) {
	return gotorch.UpsampleBilinear2dAA(x, oH, oW, alignCorners)
}

// UpsampleBicubic2d is aten::upsample_bicubic2d.
func UpsampleBicubic2d[T gotorch.DType](x *gotorch.Tensor[T], oH, oW int, alignCorners bool) (*gotorch.Tensor[T], error) {
	return gotorch.UpsampleBicubic2d(x, oH, oW, alignCorners)
}

// UpsampleBicubic2dAA is aten::_upsample_bicubic2d_aa 的 antialias=true 形态。
func UpsampleBicubic2dAA[T gotorch.DType](x *gotorch.Tensor[T], oH, oW int, alignCorners bool) (*gotorch.Tensor[T], error) {
	return gotorch.UpsampleBicubic2dAA(x, oH, oW, alignCorners)
}

// UpsampleTrilinear3d is aten::upsample_trilinear3d；root 导出名 UpsampleTrilinear。
func UpsampleTrilinear3d[T gotorch.DType](x *gotorch.Tensor[T], oD, oH, oW int, alignCorners bool) (*gotorch.Tensor[T], error) {
	return gotorch.UpsampleTrilinear(x, oD, oH, oW, alignCorners)
}

// --- Vec 形态（scale factor 入参版本，aten 同名内核的 vec 侧）---

// UpsampleNearest1dVec 是 UpsampleNearest1d 的 scales 形态.
func UpsampleNearest1dVec[T gotorch.DType](x *gotorch.Tensor[T], scales []float64) (*gotorch.Tensor[T], error) {
	return gotorch.UpsampleNearest1dVec(x, scales)
}

// UpsampleNearest2dVec 是 UpsampleNearest2d 的 scales 形态.
func UpsampleNearest2dVec[T gotorch.DType](x *gotorch.Tensor[T], scales []float64) (*gotorch.Tensor[T], error) {
	return gotorch.UpsampleNearest2dVec(x, scales)
}

// UpsampleNearest3dVec 是 UpsampleNearest3d 的 scales 形态.
func UpsampleNearest3dVec[T gotorch.DType](x *gotorch.Tensor[T], scales []float64) (*gotorch.Tensor[T], error) {
	return gotorch.UpsampleNearest3dVec(x, scales)
}

// UpsampleNearestExact1dVec 是 UpsampleNearestExact1d 的 scales 形态.
func UpsampleNearestExact1dVec[T gotorch.DType](x *gotorch.Tensor[T], scales []float64) (*gotorch.Tensor[T], error) {
	return gotorch.UpsampleNearestExact1dVec(x, scales)
}

// UpsampleNearestExact2dVec 是 UpsampleNearestExact2d 的 scales 形态.
func UpsampleNearestExact2dVec[T gotorch.DType](x *gotorch.Tensor[T], scales []float64) (*gotorch.Tensor[T], error) {
	return gotorch.UpsampleNearestExact2dVec(x, scales)
}

// UpsampleNearestExact3dVec 是 UpsampleNearestExact3d 的 scales 形态.
func UpsampleNearestExact3dVec[T gotorch.DType](x *gotorch.Tensor[T], scales []float64) (*gotorch.Tensor[T], error) {
	return gotorch.UpsampleNearestExact3dVec(x, scales)
}

// UpsampleLinear1dVec 是 UpsampleLinear1d 的 scales 形态.
func UpsampleLinear1dVec[T gotorch.DType](x *gotorch.Tensor[T], scales []float64, alignCorners bool) (*gotorch.Tensor[T], error) {
	return gotorch.UpsampleLinear1dVec(x, scales, alignCorners)
}

// UpsampleBilinear2dVec 是 UpsampleBilinear2d 的 scales 形态.
func UpsampleBilinear2dVec[T gotorch.DType](x *gotorch.Tensor[T], scales []float64, alignCorners bool) (*gotorch.Tensor[T], error) {
	return gotorch.UpsampleBilinear2dVec(x, scales, alignCorners)
}

// UpsampleTrilinearVec 是 UpsampleTrilinear3d 的 scales 形态.
func UpsampleTrilinearVec[T gotorch.DType](x *gotorch.Tensor[T], scales []float64, alignCorners bool) (*gotorch.Tensor[T], error) {
	return gotorch.UpsampleTrilinearVec(x, scales, alignCorners)
}

// AffineGrid is F.affine_grid (torch.nn.functional.affine_grid,
// aten::affine_grid_generator)；root 的 size 取 [H, W]（不含 N/C，与 torch
// 的完整 [N,C,H,W] 入参不同）.
func AffineGrid[T gotorch.DType](theta *gotorch.Tensor[T], size []int, alignCorners bool) (*gotorch.Tensor[T], error) {
	return gotorch.AffineGrid(theta, size, alignCorners)
}

// GridSample is F.grid_sample (torch.nn.functional.grid_sample, aten::grid_sampler)。
func GridSample[T gotorch.DType](x, grid *gotorch.Tensor[T], paddingMode string, alignCorners bool) (*gotorch.Tensor[T], error) {
	return gotorch.GridSample(x, grid, paddingMode, alignCorners)
}

// GridSampler3d 是 F.grid_sample 的 5-D（3-D 空间）形态（aten::grid_sampler）。
func GridSampler3d[T gotorch.DType](x, grid *gotorch.Tensor[T], paddingMode string, alignCorners bool) (*gotorch.Tensor[T], error) {
	return gotorch.GridSampler3d(x, grid, paddingMode, alignCorners)
}

// ChannelShuffle is F.channel_shuffle (torch.nn.functional.channel_shuffle, aten::channel_shuffle).
func ChannelShuffle[T gotorch.DType](t *gotorch.Tensor[T], groups int) (*gotorch.Tensor[T], error) {
	return gotorch.ChannelShuffle(t, groups)
}
