package gotorch

import "fmt"

// autocast.go：torch.amp.autocast("cpu", dtype=…) 的 CPU 混合精度模式。
// 语义逐项钉 PyTorch CPU 探针（torch 2.4.0+cu121，CPU 后端）：
//
//   - cast-to-lower 清单（区内输入 cast 到目标 lower dtype，计算与输出都
//     在 lower dtype）：matmul / mm / bmm / addmm / addbmm / baddbmm /
//     linear / conv1d / conv2d / conv3d / conv_transpose1d / conv_transpose2d /
//     conv_transpose3d。探针钉 mv、bilinear、embedding **不在** CPU cast
//     清单（区内保持 f32），故不提供 autocast 入口。
//   - 输入 dtype 策略：f32/f16/bf16 输入一律 cast 到目标 dtype（f16 输入
//     进 bf16 区 → 输出 bf16，探针 mm_f16_in）；f64 输入永不 cast（探针
//     linear_f64 → float64）。
//   - fp32 清单（softmax/log_softmax/layer_norm/loss/norm）与非清单算子
//     不受模式影响（区内保持原 dtype）；add/mul 混合精度 promote 在
//     gotorch 无混合 dtype 算术入口，N/A。
//   - 区内 mm 逐位等于显式 cast+mm（探针 torch.equal=True）；backward 经
//     cast 节点回传，梯度 dtype 转换回源 dtype（探针 grad_a f32，数值逐
//     位等于显式 bf16 图反向）。
//   - 嵌套区域内层赢、退出恢复；NoGrad 与 autocast 正交（区内输出 bf16
//     且无 grad_fn）。CPU bf16 区不需要 GradScaler（bf16 指数域与 f32
//     同宽，无 overflow→inf 风险）。
//
// Go 泛型是静态的，没有动态输出 dtype：cast 清单入口以双类型参数 [C, T]
// 表达 —— 区内 C 取区域 dtype 时输入 cast 到 C、输出 *Tensor[C]（torch
// 对齐）；区外（或 f64 输入）要求 C==T，走与原 op 相同内核的原生直通，
// 否则报错。模式关闭时本文件对全仓零影响：新状态只被 AutocastXxx 入口读。

// autocast 目标 dtype 类别（包级模式变量沿 gradMode 先例，单 goroutine 设计）。
const (
	acOff uint8 = iota
	acFloat16
	acBFloat16
)

var (
	autocastEnabled bool
	// autocastTargetK 是区域的 lower 目标 dtype；torch CPU 默认目标即
	// bfloat16（autocast(device_type="cpu") 的 dtype=None 默认）。
	autocastTargetK uint8 = acBFloat16
)

// IsAutocastEnabled reports whether an autocast region is active
// (torch.is_autocast_enabled).
func IsAutocastEnabled() bool { return autocastEnabled }

// SetAutocastEnabled toggles the autocast region imperatively
// (torch.set_autocast_enabled); the target dtype keeps its previous value.
func SetAutocastEnabled(v bool) { autocastEnabled = v }

// AutocastDtype is the autocast lower-precision target (torch CPU autocast
// supports exactly bfloat16/float16 — probe-pinned; anything else is not
// expressible as an enum value).
type AutocastDtype uint8

const (
	AutocastBFloat16 AutocastDtype = iota // torch CPU 默认目标
	AutocastFloat16
)

// SetAutocastDtype sets the region's lower target dtype
// (torch.set_autocast_dtype); an out-of-range value disables the region,
// mirroring the probe-pinned torch warn-and-disable behavior.
func SetAutocastDtype(dtype AutocastDtype) {
	switch dtype {
	case AutocastFloat16:
		autocastTargetK = acFloat16
	case AutocastBFloat16:
		autocastTargetK = acBFloat16
	default:
		autocastEnabled = false
	}
}

// Autocast runs fn inside an autocast region (torch.autocast("cpu",
// dtype=…)): covered ops cast their float inputs to the region dtype,
// compute and return it. Regions nest with the innermost winning; the
// previous state is restored on exit.
func Autocast[V any](fn func() V, dtype AutocastDtype) V {
	savedOn, savedK := autocastEnabled, autocastTargetK
	switch dtype {
	case AutocastFloat16:
		autocastEnabled, autocastTargetK = true, acFloat16
	case AutocastBFloat16:
		autocastEnabled, autocastTargetK = true, acBFloat16
	default:
		autocastEnabled = false
	}
	defer func() { autocastEnabled, autocastTargetK = savedOn, savedK }()
	return fn()
}

// autocastTargetKOf maps C to its autocast target class (only the two lower
// dtypes are targets; acOff for anything else).
func autocastTargetKOf[C DType]() uint8 {
	var z C
	switch any(z).(type) {
	case Float16:
		return acFloat16
	case BFloat16:
		return acBFloat16
	}
	return acOff
}

// autocastCastable reports whether inputs of dtype T are cast by the
// cast-list policy: float32/float16/bfloat16 yes, float64 never (probe:
// linear_f64 stays float64 inside the region).
func autocastCastable[T DType]() bool {
	var z T
	switch any(z).(type) {
	case float32, Float16, BFloat16:
		return true
	}
	return false
}

// autocastIn casts one tensor input to the active lower dtype C. Outside an
// active region — or for f64 inputs — the call is inert: the tensor passes
// through unchanged, which requires C == T (the plain op's own dtype, the
// mode-off path being byte-identical to it).
func autocastIn[C, T DType](t *Tensor[T], op string) (*Tensor[C], error) {
	if autocastEnabled && autocastCastable[T]() {
		if autocastTargetKOf[C]() != autocastTargetK {
			return nil, fmt.Errorf("gotorch: autocast %s: region target dtype differs; instantiate C as the region dtype (C must be the active lower dtype)", op)
		}
		return CastTo[T, C](t)
	}
	o, ok := any(t).(*Tensor[C])
	if !ok {
		return nil, fmt.Errorf("gotorch: autocast %s: region inactive (or float64 input): C must equal the input dtype; use the plain %s instead", op, op)
	}
	return o, nil
}

// autocastInOpt casts an optional input (conv bias), passing nil through.
func autocastInOpt[C, T DType](t *Tensor[T], op string) (*Tensor[C], error) {
	if t == nil {
		return nil, nil
	}
	return autocastIn[C](t, op)
}

// ---- cast 清单入口：matmul 族 ----

// AutocastMatMul is the cast-list autocast form of MatMul (aten::matmul is
// on the CPU cast-to-lower list; probe: bf16 region → bf16 output, bitwise
// equal to explicit cast+matmul).
func AutocastMatMul[C, T DType](a, b *Tensor[T]) (*Tensor[C], error) {
	a2, err := autocastIn[C](a, "matmul")
	if err != nil {
		return nil, err
	}
	b2, err := autocastIn[C](b, "matmul")
	if err != nil {
		return nil, err
	}
	return MatMul(a2, b2)
}

// AutocastMatMul is the method form of AutocastMatMul.
func (a *Tensor[T]) AutocastMatMul[C DType](b *Tensor[T]) (*Tensor[C], error) {
	return AutocastMatMul[C](a, b)
}

// AutocastMm is the cast-list autocast form of MM (aten::mm).
func AutocastMm[C, T DType](a, b *Tensor[T]) (*Tensor[C], error) {
	a2, err := autocastIn[C](a, "mm")
	if err != nil {
		return nil, err
	}
	b2, err := autocastIn[C](b, "mm")
	if err != nil {
		return nil, err
	}
	return MM(a2, b2)
}

// AutocastMm is the method form of AutocastMm.
func (a *Tensor[T]) AutocastMm[C DType](b *Tensor[T]) (*Tensor[C], error) {
	return AutocastMm[C](a, b)
}

// AutocastBmm is the cast-list autocast form of Bmm (aten::bmm).
func AutocastBmm[C, T DType](a, b *Tensor[T]) (*Tensor[C], error) {
	a2, err := autocastIn[C](a, "bmm")
	if err != nil {
		return nil, err
	}
	b2, err := autocastIn[C](b, "bmm")
	if err != nil {
		return nil, err
	}
	return Bmm(a2, b2)
}

// AutocastBmm is the method form of AutocastBmm.
func (a *Tensor[T]) AutocastBmm[C DType](b *Tensor[T]) (*Tensor[C], error) {
	return AutocastBmm[C](a, b)
}

// AutocastAddmm is the cast-list autocast form of Addmm (aten::addmm); the
// beta/alpha scalars travel with the inputs into C (probe: addmm in region
// == 2·input + 0.5·(a@b) all in bf16).
func AutocastAddmm[C, T DType](input, m1, m2 *Tensor[T], beta, alpha T) (*Tensor[C], error) {
	in2, err := autocastIn[C](input, "addmm")
	if err != nil {
		return nil, err
	}
	a2, err := autocastIn[C](m1, "addmm")
	if err != nil {
		return nil, err
	}
	b2, err := autocastIn[C](m2, "addmm")
	if err != nil {
		return nil, err
	}
	return Addmm(in2, a2, b2, castVal[T, C](beta), castVal[T, C](alpha))
}

// AutocastAddmm is the method form of AutocastAddmm.
func (input *Tensor[T]) AutocastAddmm[C DType](m1, m2 *Tensor[T], beta, alpha T) (*Tensor[C], error) {
	return AutocastAddmm[C](input, m1, m2, beta, alpha)
}

// AutocastAddbmm is the cast-list autocast form of Addbmm (aten::addbmm).
func AutocastAddbmm[C, T DType](input, b1, b2 *Tensor[T], beta, alpha T) (*Tensor[C], error) {
	in2, err := autocastIn[C](input, "addbmm")
	if err != nil {
		return nil, err
	}
	x2, err := autocastIn[C](b1, "addbmm")
	if err != nil {
		return nil, err
	}
	y2, err := autocastIn[C](b2, "addbmm")
	if err != nil {
		return nil, err
	}
	return Addbmm(in2, x2, y2, castVal[T, C](beta), castVal[T, C](alpha))
}

// AutocastAddbmm is the method form of AutocastAddbmm.
func (input *Tensor[T]) AutocastAddbmm[C DType](b1, b2 *Tensor[T], beta, alpha T) (*Tensor[C], error) {
	return AutocastAddbmm[C](input, b1, b2, beta, alpha)
}

// AutocastBaddbmm is the cast-list autocast form of Baddbmm (aten::baddbmm).
func AutocastBaddbmm[C, T DType](input, b1, b2 *Tensor[T], beta, alpha T) (*Tensor[C], error) {
	in2, err := autocastIn[C](input, "baddbmm")
	if err != nil {
		return nil, err
	}
	x2, err := autocastIn[C](b1, "baddbmm")
	if err != nil {
		return nil, err
	}
	y2, err := autocastIn[C](b2, "baddbmm")
	if err != nil {
		return nil, err
	}
	return Baddbmm(in2, x2, y2, castVal[T, C](beta), castVal[T, C](alpha))
}

// AutocastBaddbmm is the method form of AutocastBaddbmm.
func (input *Tensor[T]) AutocastBaddbmm[C DType](b1, b2 *Tensor[T], beta, alpha T) (*Tensor[C], error) {
	return AutocastBaddbmm[C](input, b1, b2, beta, alpha)
}

// AutocastLinear is the cast-list autocast form of Linear (aten::linear):
// y = x @ Wᵀ + b computed via Addmm after the cast, matching torch's
// linear→addmm dispatch; bias nil falls back to MatMul.
func AutocastLinear[C, T DType](input, weight, bias *Tensor[T]) (*Tensor[C], error) {
	x2, err := autocastIn[C](input, "linear")
	if err != nil {
		return nil, err
	}
	w2, err := autocastIn[C](weight, "linear")
	if err != nil {
		return nil, err
	}
	if bias == nil {
		wt, err := w2.T()
		if err != nil {
			return nil, err
		}
		return MatMul(x2, wt)
	}
	b2, err := autocastIn[C](bias, "linear")
	if err != nil {
		return nil, err
	}
	wt, err := w2.T()
	if err != nil {
		return nil, err
	}
	return Addmm(b2, x2, wt, fromFloat64[C](1), fromFloat64[C](1))
}

// AutocastLinear is the method form of AutocastLinear.
func (input *Tensor[T]) AutocastLinear[C DType](weight, bias *Tensor[T]) (*Tensor[C], error) {
	return AutocastLinear[C](input, weight, bias)
}

// ---- cast 清单入口：conv 族 ----

// AutocastConv1d is the cast-list autocast form of Conv1d.
func AutocastConv1d[C, T DType](x, w, b *Tensor[T], stride, padding, dilation, groups int) (*Tensor[C], error) {
	x2, err := autocastIn[C](x, "conv1d")
	if err != nil {
		return nil, err
	}
	w2, err := autocastIn[C](w, "conv1d")
	if err != nil {
		return nil, err
	}
	b2, err := autocastInOpt[C](b, "conv1d")
	if err != nil {
		return nil, err
	}
	return Conv1d(x2, w2, b2, stride, padding, dilation, groups)
}

// AutocastConv1d is the method form of AutocastConv1d.
func (x *Tensor[T]) AutocastConv1d[C DType](w, b *Tensor[T], stride, padding, dilation, groups int) (*Tensor[C], error) {
	return AutocastConv1d[C](x, w, b, stride, padding, dilation, groups)
}

// AutocastConv2d is the cast-list autocast form of Conv2d.
func AutocastConv2d[C, T DType](x, w, b *Tensor[T], strides, paddings, dilations []int, groups int) (*Tensor[C], error) {
	x2, err := autocastIn[C](x, "conv2d")
	if err != nil {
		return nil, err
	}
	w2, err := autocastIn[C](w, "conv2d")
	if err != nil {
		return nil, err
	}
	b2, err := autocastInOpt[C](b, "conv2d")
	if err != nil {
		return nil, err
	}
	return Conv2d(x2, w2, b2, strides, paddings, dilations, groups)
}

// AutocastConv2d is the method form of AutocastConv2d.
func (x *Tensor[T]) AutocastConv2d[C DType](w, b *Tensor[T], strides, paddings, dilations []int, groups int) (*Tensor[C], error) {
	return AutocastConv2d[C](x, w, b, strides, paddings, dilations, groups)
}

// AutocastConv3d is the cast-list autocast form of Conv3d.
func AutocastConv3d[C, T DType](x, w, b *Tensor[T], strides, paddings, dilations []int, groups int) (*Tensor[C], error) {
	x2, err := autocastIn[C](x, "conv3d")
	if err != nil {
		return nil, err
	}
	w2, err := autocastIn[C](w, "conv3d")
	if err != nil {
		return nil, err
	}
	b2, err := autocastInOpt[C](b, "conv3d")
	if err != nil {
		return nil, err
	}
	return Conv3d(x2, w2, b2, strides, paddings, dilations, groups)
}

// AutocastConv3d is the method form of AutocastConv3d.
func (x *Tensor[T]) AutocastConv3d[C DType](w, b *Tensor[T], strides, paddings, dilations []int, groups int) (*Tensor[C], error) {
	return AutocastConv3d[C](x, w, b, strides, paddings, dilations, groups)
}

// AutocastConvTranspose1d is the cast-list autocast form of ConvTranspose1d.
func AutocastConvTranspose1d[C, T DType](x, w, b *Tensor[T], stride, padding, dilation, outputPadding, groups int) (*Tensor[C], error) {
	x2, err := autocastIn[C](x, "conv_transpose1d")
	if err != nil {
		return nil, err
	}
	w2, err := autocastIn[C](w, "conv_transpose1d")
	if err != nil {
		return nil, err
	}
	b2, err := autocastInOpt[C](b, "conv_transpose1d")
	if err != nil {
		return nil, err
	}
	return ConvTranspose1d(x2, w2, b2, stride, padding, dilation, outputPadding, groups)
}

// AutocastConvTranspose1d is the method form of AutocastConvTranspose1d.
func (x *Tensor[T]) AutocastConvTranspose1d[C DType](w, b *Tensor[T], stride, padding, dilation, outputPadding, groups int) (*Tensor[C], error) {
	return AutocastConvTranspose1d[C](x, w, b, stride, padding, dilation, outputPadding, groups)
}

// AutocastConvTranspose2d is the cast-list autocast form of ConvTranspose2d.
func AutocastConvTranspose2d[C, T DType](x, w, b *Tensor[T], strides, paddings, outputPaddings, dilations []int, groups int) (*Tensor[C], error) {
	x2, err := autocastIn[C](x, "conv_transpose2d")
	if err != nil {
		return nil, err
	}
	w2, err := autocastIn[C](w, "conv_transpose2d")
	if err != nil {
		return nil, err
	}
	b2, err := autocastInOpt[C](b, "conv_transpose2d")
	if err != nil {
		return nil, err
	}
	return ConvTranspose2d(x2, w2, b2, strides, paddings, outputPaddings, dilations, groups)
}

// AutocastConvTranspose2d is the method form of AutocastConvTranspose2d.
func (x *Tensor[T]) AutocastConvTranspose2d[C DType](w, b *Tensor[T], strides, paddings, outputPaddings, dilations []int, groups int) (*Tensor[C], error) {
	return AutocastConvTranspose2d[C](x, w, b, strides, paddings, outputPaddings, dilations, groups)
}

// AutocastConvTranspose3d is the cast-list autocast form of ConvTranspose3d.
func AutocastConvTranspose3d[C, T DType](x, w, b *Tensor[T], strides, paddings, outputPaddings, dilations []int, groups int) (*Tensor[C], error) {
	x2, err := autocastIn[C](x, "conv_transpose3d")
	if err != nil {
		return nil, err
	}
	w2, err := autocastIn[C](w, "conv_transpose3d")
	if err != nil {
		return nil, err
	}
	b2, err := autocastInOpt[C](b, "conv_transpose3d")
	if err != nil {
		return nil, err
	}
	return ConvTranspose3d(x2, w2, b2, strides, paddings, outputPaddings, dilations, groups)
}

// AutocastConvTranspose3d is the method form of AutocastConvTranspose3d.
func (x *Tensor[T]) AutocastConvTranspose3d[C DType](w, b *Tensor[T], strides, paddings, outputPaddings, dilations []int, groups int) (*Tensor[C], error) {
	return AutocastConvTranspose3d[C](x, w, b, strides, paddings, outputPaddings, dilations, groups)
}
