package gotorch

import (
	"fmt"
	"math"
	"slices"
)

// backward_act.go：激活/pad 的显式 backward 公式算子——ATen 把反向公式暴露
// 为公开算子（aten::xxx_backward），供自定义 autograd 组合使用；这不是新的
// AD 通道，只是把既有 forward 内核的导数公式以独立函数形态提供。每个函数
// 的公式与参数表先探针钉 torch 2.12.1（wrapper
// /home/pana/.local/share/gotorch-pylibs/gotorch-py3），测试与
// torch.autograd.grad(正向, self, grad_output) 逐位对照。
//
// `.grad_input` 变体（elu/hardtanh/tanh/log_sigmoid/logit/threshold/glu/
// reflection_*/replication_*）只把结果写进调用方提供的缓冲，核心公式相同；
// out 形态算子按仓库 out_* 惯例另行落地，这里只交付纯函数态（返回新张量）。

// EluBackward is the explicit ELU backward formula (aten::elu_backward).
// 参数序（探针钉）：grad, alpha, scale, inputScale, isResult, self。
// isResult=false 时 self 是正向输入：x>0 → grad·scale，否则
// grad·α·scale·inputScale·exp(inputScale·x)（三系数连乘，s/i 探针钉）；
// isResult=true 时 self 保存的是 ELU 输出（out=scale·α·(exp(inputScale·x)−1)
// 当 x≤0），负支改用 grad·inputScale·(out+α·scale)。x==0 落负支（探针钉：
// x=0, α=1.5 → α）。torch 默认 scale=inputScale=1；F.elu 只露 alpha，
// scale/inputScale 为 aten 全参数形态。
func EluBackward[T DType](grad *Tensor[T], alpha, scale, inputScale float64, isResult bool, self *Tensor[T]) (*Tensor[T], error) {
	return binaryOp(nil, grad, self, func(gv, x T) T {
		return floatKernel2(gv, x, func(gf, xf float64) float64 {
			if isResult {
				if xf > 0 {
					return gf * scale
				}
				return gf * inputScale * (xf + alpha*scale)
			}
			if xf > 0 {
				return gf * scale
			}
			return gf * alpha * scale * inputScale * math.Exp(inputScale*xf)
		})
	})
}

// EluBackward is the method form of EluBackward (receiver grad).
func (grad *Tensor[T]) EluBackward(alpha, scale, inputScale float64, isResult bool, self *Tensor[T]) (*Tensor[T], error) {
	return EluBackward(grad, alpha, scale, inputScale, isResult, self)
}

// HardswishBackward is the explicit hardswish backward (aten::hardswish_backward):
// grad·0 below −3, grad·(x/3+1/2) in the band, grad above 3. torch 边界：
// x<−3 → 0，x≤3 → 带，其余 1（x=±3 的取值探针钉：−3→x/3+½=−½，3→带=1½）。
func HardswishBackward[T DType](grad, self *Tensor[T]) (*Tensor[T], error) {
	return binaryOp(nil, grad, self, func(gv, x T) T {
		return floatKernel2(gv, x, func(gf, xf float64) float64 {
			switch {
			case xf < -3:
				return 0
			case xf <= 3:
				return gf * (xf/3 + 0.5)
			default:
				return gf
			}
		})
	})
}

// HardswishBackward is the method form of HardswishBackward (receiver grad).
func (grad *Tensor[T]) HardswishBackward(self *Tensor[T]) (*Tensor[T], error) {
	return HardswishBackward(grad, self)
}

// HardtanhBackward is the clamp mask (aten::hardtanh_backward): grad strictly
// inside (minVal, maxVal)，边界值排除（探针钉 x=±1 → 0，与 clamp 的
// 闭区间梯度不同——hardtanh 核用 x<=min || x>=max 判零）。
func HardtanhBackward[T DType](grad, self *Tensor[T], minVal, maxVal T) (*Tensor[T], error) {
	return binaryOp(nil, grad, self, func(gv, x T) T {
		if gtAny(any(minVal), any(x)) || geAny(any(minVal), any(x)) ||
			gtAny(any(x), any(maxVal)) || geAny(any(x), any(maxVal)) {
			return zeroTyped[T]()
		}
		return gv
	})
}

// HardtanhBackward is the method form of HardtanhBackward (receiver grad).
func (grad *Tensor[T]) HardtanhBackward(self *Tensor[T], minVal, maxVal T) (*Tensor[T], error) {
	return HardtanhBackward(grad, self, minVal, maxVal)
}

// TanhBackward is 1−tanh² evaluated on the saved forward OUTPUT
// (aten::tanh_backward; 探针钉第二参数是 output 而非 self:
// torch.ops.aten.tanh_backward(grad, output) 与 autograd.grad(tanh(x))
// 逐位一致)。
func TanhBackward[T DType](grad, output *Tensor[T]) (*Tensor[T], error) {
	return binaryOp(nil, grad, output, func(gv, o T) T {
		th := asFloat64(o)
		return fromFloat64[T](asFloat64(gv) * (1 - th*th))
	})
}

// TanhBackward is the method form of TanhBackward (receiver grad).
func (grad *Tensor[T]) TanhBackward(output *Tensor[T]) (*Tensor[T], error) {
	return TanhBackward(grad, output)
}

// LogSigmoidBackward is grad·σ(−x) (aten::log_sigmoid_backward). buffer 是
// forward 保存的 z=exp(−|x|) 斜率缓冲（探针钉：内容参与计算——buffer[0] 时
// 结果全错、正确 z 时与 σ(−x)·grad 逐位一致）；公式用 self 重推 z，buffer
// 只参与形状校验，函数态调用传 Zeros 即可（torch 外部组合也这样用）。
func LogSigmoidBackward[T DType](grad, self, buffer *Tensor[T]) (*Tensor[T], error) {
	if buffer != nil && !slices.Equal(buffer.Impl.Sizes, self.Impl.Sizes) {
		return nil, fmt.Errorf("%w: log_sigmoid_backward buffer %v vs self %v", ErrShapeMismatch, buffer.Impl.Sizes, self.Impl.Sizes)
	}
	return binaryOp(nil, grad, self, func(gv, x T) T {
		return floatKernel2(gv, x, func(gf, xf float64) float64 {
			var s float64
			if xf <= 0 {
				s = 1 / (1 + math.Exp(xf))
			} else {
				e := math.Exp(-xf)
				s = e / (1 + e)
			}
			return gf * s
		})
	})
}

// LogSigmoidBackward is the method form of LogSigmoidBackward (receiver grad).
func (grad *Tensor[T]) LogSigmoidBackward(self, buffer *Tensor[T]) (*Tensor[T], error) {
	return LogSigmoidBackward(grad, self, buffer)
}

// LogitBackward is grad/(x·(1−x)) with the eps clamp mask
// (aten::logit_backward): eps=nil → 域外饱和传播（x≤0→NaN(x<0)/Inf(0)、
// x≥1→Inf(1)/NaN(>1)，探针钉）；eps>0 → 钳出带梯度 0（torch clamp 语义，
// 探针钉 eps=0.05 端点 0）；eps>0.5 退化分支全 0（探针钉）。eps=0 与
// nil 等价，除 x<0/ x>1 位取 0（探针钉）。
func LogitBackward[T DType](grad, self *Tensor[T], eps *float64) (*Tensor[T], error) {
	return binaryOp(nil, grad, self, func(gv, x T) T {
		return floatKernel2(gv, x, func(gf, xf float64) float64 {
			if eps != nil && *eps > 0 {
				lo, hi := *eps, 1-*eps
				if lo > hi {
					// eps>0.5: torch 的 clamp 区间塌缩，任何 x 都在钳出带 → 0
					return 0
				}
				if xf < lo || xf > hi {
					return 0
				}
				return gf / (xf * (1 - xf))
			}
			// eps=nil（或 0）：log(x/(1−x)) 链式法则的自然饱和传播
			if math.IsNaN(xf) {
				return math.NaN()
			}
			if xf < 0 || xf > 1 {
				return math.NaN()
			}
			if xf == 0 || xf == 1 {
				return math.Inf(1)
			}
			return gf / (xf * (1 - xf))
		})
	})
}

// LogitBackward is the method form of LogitBackward (receiver grad).
func (grad *Tensor[T]) LogitBackward(self *Tensor[T], eps *float64) (*Tensor[T], error) {
	return LogitBackward(grad, self, eps)
}

// ThresholdBackward is the threshold mask (aten::threshold_backward): grad
// where x > threshold（x==threshold → 0，负 threshold 探针钉 x=−0.5 → 0），
// else 0。
func ThresholdBackward[T DType](grad, self *Tensor[T], threshold T) (*Tensor[T], error) {
	return binaryOp(nil, grad, self, func(gv, x T) T {
		if gtAny(any(threshold), any(x)) || eqAny(any(threshold), any(x)) {
			return zeroTyped[T]()
		}
		return gv
	})
}

// ThresholdBackward is the method form of ThresholdBackward (receiver grad).
func (grad *Tensor[T]) ThresholdBackward(self *Tensor[T], threshold T) (*Tensor[T], error) {
	return ThresholdBackward(grad, self, threshold)
}

// GluBackward re-derives the GLU gradient onto the full input
// (aten::glu_backward): a-half grad·σ(b)，b-half grad·a·σ(b)·(1−σ(b))；
// 公式与 GLU 的 autograd 闭包同核（GLU backward 分支），这里以独立函数形态
// 提供。dim 归一化与奇数半分错误信息沿用 GLU。
func GluBackward[T DType](grad, self *Tensor[T], dim int) (*Tensor[T], error) {
	n := len(self.Impl.Sizes)
	d := normDim(dim, n)
	if d < 0 {
		return nil, fmt.Errorf("%w: glu dim %d of rank %d", ErrDimInvalid, dim, n)
	}
	size := self.Impl.Sizes[d]
	if size%2 != 0 {
		return nil, fmt.Errorf("%w: glu dim %d has odd size %d (halving needs even)", ErrShapeMismatch, dim, size)
	}
	half := size / 2
	outSizes := append([]int(nil), self.Impl.Sizes...)
	outSizes[d] = half
	strides := self.Impl.Strides
	off := self.Impl.Offset
	gg := grad.ContiguousInto()
	ga, err := Zeros[T](self.Impl.Sizes...)
	if err != nil {
		return nil, err
	}
	idx := make([]int, n)
	for p := range gg.Impl.Numel {
		base := off
		for i := range n {
			base += idx[i] * strides[i]
		}
		bOff := base + half*strides[d]
		gf := asFloat64(gg.Impl.Data[p])
		a := asFloat64(self.Impl.Data[base])
		s := sigmoidStable(asFloat64(self.Impl.Data[bOff]))
		ga.Impl.Data[base] = fromFloat64[T](gf * s)
		ga.Impl.Data[bOff] = fromFloat64[T](gf * a * s * (1 - s))
		increment(idx, outSizes)
	}
	return ga, nil
}

// GluBackward is the method form of GluBackward (receiver grad).
func (grad *Tensor[T]) GluBackward(self *Tensor[T], dim int) (*Tensor[T], error) {
	return GluBackward(grad, self, dim)
}

// RReluWithNoiseBackward is the RReLU gradient (aten::rrelu_with_noise_backward):
// x<0 → grad·slope，else grad。slope 来源（探针钉）：train=true 读 noise
// 缓冲的已存采样斜率（rrelu_with_noise forward 在 x<0 位写 slope、x≥0 位
// 写 1，backward 结果恰好等于 noise·grad）；train=false 用中点
// (lower+upper)/2（noise 内容不参与）。x==0 落正支（探针钉）。
// selfIsResult 为 aten 全参数形态（反向公式不读它），这里保留参数位。
func RReluWithNoiseBackward[T DType](grad, self, noise *Tensor[T], lower, upper float64, training, selfIsResult bool) (*Tensor[T], error) {
	if lower < 0 || upper > 1 || lower > upper {
		return nil, fmt.Errorf("%w: rrelu expects lower <= upper and in [0,1], got [%v,%v]", ErrDimInvalid, lower, upper)
	}
	if noise == nil || !slices.Equal(noise.Impl.Sizes, self.Impl.Sizes) {
		return nil, fmt.Errorf("%w: rrelu_with_noise noise %v vs self %v", ErrShapeMismatch, noiseImplSizes(noise), self.Impl.Sizes)
	}
	if grad.Impl.Numel != self.Impl.Numel {
		return nil, fmt.Errorf("%w: rrelu backward grad %v vs self %v", ErrShapeMismatch, grad.Impl.Sizes, self.Impl.Sizes)
	}
	out := make([]T, self.Impl.Numel)
	for i := range out {
		gf := asFloat64(flatValue(grad, i))
		v := asFloat64(flatValue(self, i))
		if v < 0 {
			slope := (lower + upper) / 2
			if training {
				slope = asFloat64(flatValue(noise, i))
			}
			out[i] = fromFloat64[T](gf * slope)
		} else {
			out[i] = flatValue(grad, i)
		}
	}
	return tensorFrom(out, self.Impl.Sizes)
}

// RReluWithNoiseBackward is the method form of RReluWithNoiseBackward
// (receiver grad).
func (grad *Tensor[T]) RReluWithNoiseBackward(self, noise *Tensor[T], lower, upper float64, training, selfIsResult bool) (*Tensor[T], error) {
	return RReluWithNoiseBackward(grad, self, noise, lower, upper, training, selfIsResult)
}

// --- pad 族显式 backward（aten::reflection_pad{1,2,3}d_backward /
// replication_pad{1,2,3}d_backward）：grad_input = 前向 gather 的对称散射。
// 核与 reflectReplicatePad / _PadEnum 的 backward 闭包同源（mapIndex /
// enumSource 索引映射复用），这里绕过 autograd 录制、按 padding 重推散射。
// pad 语义沿 torch：2 值只 pad 最后维，4/6 值自最后一维向前取 2/3 个维度，
// 顺序 last-dim-first；反射内核要求 pad < 对应维大小，负 pad 仅 replicate
// 支持（裁剪）。`.grad_input` 变体同核（torch 仅写回缓冲差异）。---

// padBackwardFromPad 是 pad 族 backward 的共享入口：按给定模式把 grad 对称
// 散射回 self 形状（自 padding 重推 before/after，再走既有 rrPadBackward /
// enumPadBackward 散射核）。
func padBackwardFromPad[T DType](grad, self *Tensor[T], pad []int, reflect bool) (*Tensor[T], error) {
	mode := padReplicate
	if reflect {
		mode = padReflect
	}
	// 复用 _PadEnum 的形状/合法性检查路径：构造 forward 的 before/after。
	rank := len(self.Impl.Sizes)
	if rank == 0 || len(pad) == 0 || len(pad) > 2*rank || len(pad)%2 != 0 {
		return nil, fmt.Errorf("%w: pad %v for rank %d", ErrShapeMismatch, pad, rank)
	}
	before := make([]int, rank)
	after := make([]int, rank)
	outSizes := append([]int(nil), self.Impl.Sizes...)
	for k := range len(pad) / 2 {
		d := rank - 1 - k
		b, a := pad[2*k], pad[2*k+1]
		size := self.Impl.Sizes[d]
		if reflect && (b >= size || a >= size) {
			return nil, fmt.Errorf("pad %v: reflection pad size must be less than the corresponding input dimension %d (dim %d)", pad, size, d)
		}
		if size+b+a <= 0 {
			return nil, fmt.Errorf("%w: pad %v empties dim %d (size %d)", ErrShapeMismatch, pad, d, size)
		}
		before[d], after[d] = b, a
		outSizes[d] = size + b + a
	}
	if !slices.Equal(grad.Impl.Sizes, outSizes) {
		return nil, fmt.Errorf("%w: pad backward grad %v vs padded %v", ErrShapeMismatch, grad.Impl.Sizes, outSizes)
	}
	src := append([]int(nil), self.Impl.Sizes...)
	return enumPadBackward(grad, src, before, after, outSizes, mode), nil
}

// ReflectionPad1dBackward scatters grad back over (left, right) reflection
// padding (aten::reflection_pad1d_backward).
func ReflectionPad1dBackward[T DType](grad, self *Tensor[T], left, right int) (*Tensor[T], error) {
	return padBackwardFromPad(grad, self, []int{left, right}, true)
}

// ReflectionPad1dBackward is the method form (receiver grad).
func (grad *Tensor[T]) ReflectionPad1dBackward(self *Tensor[T], left, right int) (*Tensor[T], error) {
	return ReflectionPad1dBackward(grad, self, left, right)
}

// ReflectionPad2dBackward scatters grad back over (left, right, top, bottom)
// reflection padding (aten::reflection_pad2d_backward).
func ReflectionPad2dBackward[T DType](grad, self *Tensor[T], padding []int) (*Tensor[T], error) {
	if len(padding) != 4 {
		return nil, fmt.Errorf("%w: reflection_pad2d_backward padding %v must be 4 values", ErrShapeMismatch, padding)
	}
	return padBackwardFromPad(grad, self, padding, true)
}

// ReflectionPad2dBackward is the method form (receiver grad).
func (grad *Tensor[T]) ReflectionPad2dBackward(self *Tensor[T], padding []int) (*Tensor[T], error) {
	return ReflectionPad2dBackward(grad, self, padding)
}

// ReflectionPad3dBackward scatters grad back over 3 trailing dims
// (aten::reflection_pad3d_backward; padding holds 6 last-dim-first values).
func ReflectionPad3dBackward[T DType](grad, self *Tensor[T], padding []int) (*Tensor[T], error) {
	if len(padding) != 6 {
		return nil, fmt.Errorf("%w: reflection_pad3d_backward padding %v must be 6 values", ErrShapeMismatch, padding)
	}
	return padBackwardFromPad(grad, self, padding, true)
}

// ReflectionPad3dBackward is the method form (receiver grad).
func (grad *Tensor[T]) ReflectionPad3dBackward(self *Tensor[T], padding []int) (*Tensor[T], error) {
	return ReflectionPad3dBackward(grad, self, padding)
}

// ReplicationPad1dBackward scatters grad back over (left, right) edge
// replication (aten::replication_pad1d_backward); negative pads crop.
func ReplicationPad1dBackward[T DType](grad, self *Tensor[T], left, right int) (*Tensor[T], error) {
	return padBackwardFromPad(grad, self, []int{left, right}, false)
}

// ReplicationPad1dBackward is the method form (receiver grad).
func (grad *Tensor[T]) ReplicationPad1dBackward(self *Tensor[T], left, right int) (*Tensor[T], error) {
	return ReplicationPad1dBackward(grad, self, left, right)
}

// ReplicationPad2dBackward scatters grad back over (left, right, top, bottom)
// edge replication (aten::replication_pad2d_backward).
func ReplicationPad2dBackward[T DType](grad, self *Tensor[T], padding []int) (*Tensor[T], error) {
	if len(padding) != 4 {
		return nil, fmt.Errorf("%w: replication_pad2d_backward padding %v must be 4 values", ErrShapeMismatch, padding)
	}
	return padBackwardFromPad(grad, self, padding, false)
}

// ReplicationPad2dBackward is the method form (receiver grad).
func (grad *Tensor[T]) ReplicationPad2dBackward(self *Tensor[T], padding []int) (*Tensor[T], error) {
	return ReplicationPad2dBackward(grad, self, padding)
}

// ReplicationPad3dBackward scatters grad back over 3 trailing dims
// (aten::replication_pad3d_backward; padding holds 6 last-dim-first values).
func ReplicationPad3dBackward[T DType](grad, self *Tensor[T], padding []int) (*Tensor[T], error) {
	if len(padding) != 6 {
		return nil, fmt.Errorf("%w: replication_pad3d_backward padding %v must be 6 values", ErrShapeMismatch, padding)
	}
	return padBackwardFromPad(grad, self, padding, false)
}

// ReplicationPad3dBackward is the method form (receiver grad).
func (grad *Tensor[T]) ReplicationPad3dBackward(self *Tensor[T], padding []int) (*Tensor[T], error) {
	return ReplicationPad3dBackward(grad, self, padding)
}

// AffineGridGeneratorBackward is the θ gradient of affine_grid
// (aten::affine_grid_generator_backward): grid 坐标 (x,y) 对 θ 行的偏导
// ∂x/∂(a,b,c)=（ac 时 (x_n,y_n,1)，半像素网格时同表）——直接复用
// affineGridAxes 归一化坐标表与 AffineGrid autograd 闭包的同一累加公式。
// size 支持 4D（[N,C,H,W]，θ [N,2,3]）与 5D（[N,C,D,H,W]，θ [N,3,4]）。
func AffineGridGeneratorBackward[T DType](grad *Tensor[T], size []int, alignCorners bool) (*Tensor[T], error) {
	var theta *Tensor[T]
	switch {
	case len(size) == 4:
		n, h, w := size[0], size[2], size[3]
		if grad.Impl.Numel != n*h*w*2 {
			return nil, fmt.Errorf("%w: affine_grid backward grad %v vs grid %v", ErrShapeMismatch, grad.Impl.Sizes, []int{n, h, w, 2})
		}
		return affineGridBackward4d(grad, n, h, w, alignCorners)
	case len(size) == 5:
		n, d, h, w := size[0], size[1], size[2], size[3]
		if grad.Impl.Numel != n*d*h*w*3 {
			return nil, fmt.Errorf("%w: affine_grid backward grad %v vs grid %v", ErrShapeMismatch, grad.Impl.Sizes, []int{n, d, h, w, 3})
		}
		return affineGridBackward5d(grad, n, d, h, w, alignCorners)
	default:
		_ = theta
		return nil, fmt.Errorf("%w: affine_grid backward expects 4D/5D size, got %v", ErrShapeMismatch, size)
	}
}

// affineGridBackward4d sums gx·x, gx·y, gx and gy·x, gy·y, gy over the grid
// (the AffineGrid autograd closure's θ accumulation, standalone).
func affineGridBackward4d[T DType](grad *Tensor[T], n, h, w int, alignCorners bool) (*Tensor[T], error) {
	gd := grad.ContiguousInto().Impl.Data
	xn, yn := affineGridAxes[T](w, h, alignCorners)
	gt := make([]T, n*6)
	for ni := range n {
		for i := range h {
			for j := range w {
				o := ((ni*h+i)*w + j) * 2
				gx, gy := asFloat64(gd[o]), asFloat64(gd[o+1])
				x, y := asFloat64(xn[j]), asFloat64(yn[i])
				gt[ni*6] = fromFloat64[T](asFloat64(gt[ni*6]) + gx*x)
				gt[ni*6+1] = fromFloat64[T](asFloat64(gt[ni*6+1]) + gx*y)
				gt[ni*6+2] = fromFloat64[T](asFloat64(gt[ni*6+2]) + gx)
				gt[ni*6+3] = fromFloat64[T](asFloat64(gt[ni*6+3]) + gy*x)
				gt[ni*6+4] = fromFloat64[T](asFloat64(gt[ni*6+4]) + gy*y)
				gt[ni*6+5] = fromFloat64[T](asFloat64(gt[ni*6+5]) + gy)
			}
		}
	}
	return tensorFrom(gt, []int{n, 2, 3})
}

// affineGridBackward5d is the 5D (volumetric) θ gradient: grid (x,y,z) rows
// against the [x_n,y_n,z_n,1] coordinate vector.
func affineGridBackward5d[T DType](grad *Tensor[T], n, d, h, w int, alignCorners bool) (*Tensor[T], error) {
	gd := grad.ContiguousInto().Impl.Data
	zt := make([]T, d)
	for k := range d {
		zt[k] = fromFloat64[T](gridNormCoord(k, d, alignCorners))
	}
	xn, yn := affineGridAxes[T](w, h, alignCorners)
	gt := make([]T, n*12)
	for ni := range n {
		for k := range d {
			z := asFloat64(zt[k])
			for i := range h {
				y := asFloat64(yn[i])
				for j := range w {
					o := (((ni*d+k)*h+i)*w + j) * 3
					gx, gy, gz := asFloat64(gd[o]), asFloat64(gd[o+1]), asFloat64(gd[o+2])
					x := asFloat64(xn[j])
					gt[ni*12] = fromFloat64[T](asFloat64(gt[ni*12]) + gx*x)
					gt[ni*12+1] = fromFloat64[T](asFloat64(gt[ni*12+1]) + gx*y)
					gt[ni*12+2] = fromFloat64[T](asFloat64(gt[ni*12+2]) + gx*z)
					gt[ni*12+3] = fromFloat64[T](asFloat64(gt[ni*12+3]) + gx)
					gt[ni*12+4] = fromFloat64[T](asFloat64(gt[ni*12+4]) + gy*x)
					gt[ni*12+5] = fromFloat64[T](asFloat64(gt[ni*12+5]) + gy*y)
					gt[ni*12+6] = fromFloat64[T](asFloat64(gt[ni*12+6]) + gy*z)
					gt[ni*12+7] = fromFloat64[T](asFloat64(gt[ni*12+7]) + gy)
					gt[ni*12+8] = fromFloat64[T](asFloat64(gt[ni*12+8]) + gz*x)
					gt[ni*12+9] = fromFloat64[T](asFloat64(gt[ni*12+9]) + gz*y)
					gt[ni*12+10] = fromFloat64[T](asFloat64(gt[ni*12+10]) + gz*z)
					gt[ni*12+11] = fromFloat64[T](asFloat64(gt[ni*12+11]) + gz)
				}
			}
		}
	}
	return tensorFrom(gt, []int{n, 3, 4})
}

// AffineGridGeneratorBackward is the method form (receiver grad).
func (grad *Tensor[T]) AffineGridGeneratorBackward(size []int, alignCorners bool) (*Tensor[T], error) {
	return AffineGridGeneratorBackward(grad, size, alignCorners)
}

// GeluBackward is the explicit GELU backward formula (aten::gelu_backward,
// 探针钉 approximate 默认 "none"=精确 erf；"tanh" 为 tanh 逼近；其余值报
// torch 同文案错).
func GeluBackward[T DType](grad, self *Tensor[T], approximate string) (*Tensor[T], error) {
	switch approximate {
	case "none", "tanh":
	default:
		return nil, fmt.Errorf("%w: gelu_backward approximate %q: approximate argument must be either none or tanh.", ErrDimInvalid, approximate)
	}
	tanh := approximate == "tanh"
	return binaryOp(nil, grad, self, func(gv, x T) T {
		return floatKernel2(gv, x, func(gf, xf float64) float64 {
			if tanh {
				const c = math.Sqrt2 / math.SqrtPi
				inner := c * (xf + 0.044715*xf*xf*xf)
				t := math.Tanh(inner)
				return gf * (0.5*(1+t) + xf*0.5*c*(1+3*0.044715*xf*xf)*(1-t*t))
			}
			cdf := 0.5 * (1 + math.Erf(xf/math.Sqrt2))
			pdf := math.Exp(-xf*xf/2) / math.Sqrt(2*math.Pi)
			return gf * (cdf + xf*pdf)
		})
	})
}

// GeluBackward is the method form of GeluBackward (receiver grad).
func (grad *Tensor[T]) GeluBackward(self *Tensor[T], approximate string) (*Tensor[T], error) {
	return GeluBackward(grad, self, approximate)
}

// HardshrinkBackward is grad where |x| > lambd, 0 otherwise
// (aten::hardshrink_backward；边界 |x| = lambd 不传).
func HardshrinkBackward[T DType](grad, self *Tensor[T], lambd T) (*Tensor[T], error) {
	l := asFloat64(lambd)
	if l < 0 {
		return nil, fmt.Errorf("%w: hardshrink_backward lambd %v must be >= 0", ErrDimInvalid, l)
	}
	return binaryOp(nil, grad, self, func(gv, x T) T {
		return floatKernel2(gv, x, func(gf, xf float64) float64 {
			if math.Abs(xf) > l {
				return gf
			}
			return 0
		})
	})
}

// HardshrinkBackward is the method form of HardshrinkBackward (receiver grad).
func (grad *Tensor[T]) HardshrinkBackward(self *Tensor[T], lambd T) (*Tensor[T], error) {
	return HardshrinkBackward(grad, self, lambd)
}

// HardsigmoidBackward is grad/6 for |x| < 3, 0 otherwise
// (aten::hardsigmoid_backward；边界排除).
func HardsigmoidBackward[T DType](grad, self *Tensor[T]) (*Tensor[T], error) {
	return binaryOp(nil, grad, self, func(gv, x T) T {
		return floatKernel2(gv, x, func(gf, xf float64) float64 {
			if xf > -3 && xf < 3 {
				return gf / 6
			}
			return 0
		})
	})
}

// HardsigmoidBackward is the method form of HardsigmoidBackward.
func (grad *Tensor[T]) HardsigmoidBackward(self *Tensor[T]) (*Tensor[T], error) {
	return HardsigmoidBackward(grad, self)
}

// LeakyReluBackward is grad·slope below 0, grad otherwise
// (aten::leaky_relu_backward)。selfIsResult=true 时 self 是正向输出（x<0 支
// 等价 out/slope；x=0 落直传支——探针钉斜率不乘）。
func LeakyReluBackward[T DType](grad, self *Tensor[T], negativeSlope float64, selfIsResult bool) (*Tensor[T], error) {
	return binaryOp(nil, grad, self, func(gv, x T) T {
		return floatKernel2(gv, x, func(gf, xf float64) float64 {
			neg := xf < 0
			if selfIsResult && neg {
				return gf / negativeSlope
			}
			if neg {
				return gf * negativeSlope
			}
			return gf
		})
	})
}

// LeakyReluBackward is the method form of LeakyReluBackward (receiver grad).
func (grad *Tensor[T]) LeakyReluBackward(self *Tensor[T], negativeSlope float64, selfIsResult bool) (*Tensor[T], error) {
	return LeakyReluBackward(grad, self, negativeSlope, selfIsResult)
}

// MishBackward is the closed form of d/dx x·tanh(softplus(x))
// (aten::mish_backward): g·(tanh(sp) + x·σ(x)·(1−tanh²(sp))).
func MishBackward[T DType](grad, self *Tensor[T]) (*Tensor[T], error) {
	return binaryOp(nil, grad, self, func(gv, x T) T {
		return floatKernel2(gv, x, func(gf, xf float64) float64 {
			sp := softplusStable(xf)
			t := math.Tanh(sp)
			return gf * (t + xf*sigmoidStable(xf)*(1-t*t))
		})
	})
}

// MishBackward is the method form of MishBackward (receiver grad).
func (grad *Tensor[T]) MishBackward(self *Tensor[T]) (*Tensor[T], error) {
	return MishBackward(grad, self)
}

// SigmoidBackward is grad·out·(1−out) evaluated on the saved forward OUTPUT
// (aten::sigmoid_backward；探针钉第二参数吃 output 而非 self).
func SigmoidBackward[T DType](grad, output *Tensor[T]) (*Tensor[T], error) {
	return binaryOp(nil, grad, output, func(gv, o T) T {
		return floatKernel2(gv, o, func(gf, of float64) float64 {
			return gf * of * (1 - of)
		})
	})
}

// SigmoidBackward is the method form of SigmoidBackward (receiver grad).
func (grad *Tensor[T]) SigmoidBackward(output *Tensor[T]) (*Tensor[T], error) {
	return SigmoidBackward(grad, output)
}

// SiluBackward is g·σ(x)·(1 + x·(1−σ(x))) (aten::silu_backward).
func SiluBackward[T DType](grad, self *Tensor[T]) (*Tensor[T], error) {
	return binaryOp(nil, grad, self, func(gv, x T) T {
		return floatKernel2(gv, x, func(gf, xf float64) float64 {
			s := sigmoidStable(xf)
			return gf * s * (1 + xf*(1-s))
		})
	})
}

// SiluBackward is the method form of SiluBackward (receiver grad).
func (grad *Tensor[T]) SiluBackward(self *Tensor[T]) (*Tensor[T], error) {
	return SiluBackward(grad, self)
}

// SoftplusBackward is g·σ(β·x) below the linear region β·x > threshold → g
// (aten::softplus_backward；边界 β·x = threshold 落 σ 支——探针钉).
func SoftplusBackward[T DType](grad, self *Tensor[T], beta, threshold float64) (*Tensor[T], error) {
	return binaryOp(nil, grad, self, func(gv, x T) T {
		return floatKernel2(gv, x, func(gf, xf float64) float64 {
			if beta*xf > threshold {
				return gf
			}
			return gf * sigmoidF(beta*xf)
		})
	})
}

// SoftplusBackward is the method form of SoftplusBackward (receiver grad).
func (grad *Tensor[T]) SoftplusBackward(self *Tensor[T], beta, threshold float64) (*Tensor[T], error) {
	return SoftplusBackward(grad, self, beta, threshold)
}

// SoftshrinkBackward computes the gradient of softshrink: |x| > lambd passes
// grad, else 0 (aten::softshrink_backward).
func SoftshrinkBackward[T DType](grad, self *Tensor[T], lambd T) (*Tensor[T], error) {
	return record("SoftshrinkBackward", []*Tensor[T]{grad},
		func() (*Tensor[T], error) {
			out := make([]T, self.Impl.Numel)
			for i := range self.Impl.Numel {
				v := asFloat64(self.Impl.Data[self.Impl.Offset+i])
				if math.Abs(v) > asFloat64(lambd) {
					out[i] = grad.Impl.Data[grad.Impl.Offset+i]
				}
			}
			return tensorFrom(out, self.Impl.Sizes)
		},
		func(g, _ *Tensor[T]) ([]*Tensor[T], error) {
			z := make([]T, self.Impl.Numel)
			z2, err := tensorFrom(z, self.Impl.Sizes)
			if err != nil {
				return nil, err
			}
			return []*Tensor[T]{z2}, nil
		})
}

// SoftshrinkBackward is the method form of SoftshrinkBackward.
func (g *Tensor[T]) SoftshrinkBackward(self *Tensor[T], lambd T) (*Tensor[T], error) {
	return SoftshrinkBackward(g, self, lambd)
}

// gluJvpCheck validates dim/tangent for the glu jvp pair: dim must halve an
// even axis of primal, tangent must match primal's shape. Returns
// (dim, half, inner, outer): inner/outer are the flattened strides around
// the split axis (row-major): outer·inner·2·half = numel.
func gluJvpCheck[T DType](primal, tangent *Tensor[T], dim int) (int, int, int, int, error) {
	n := len(primal.Impl.Sizes)
	d := normDim(dim, n)
	if d < 0 {
		return 0, 0, 0, 0, fmt.Errorf("%w: glu dim %d of rank %d", ErrDimInvalid, dim, n)
	}
	size := primal.Impl.Sizes[d]
	if size%2 != 0 {
		return 0, 0, 0, 0, fmt.Errorf("%w: glu dim %d has odd size %d (halving needs even)", ErrShapeMismatch, dim, size)
	}
	if !equalInts(tangent.Impl.Sizes, primal.Impl.Sizes) {
		return 0, 0, 0, 0, fmt.Errorf("%w: tangent %v must match primal %v", ErrShapeMismatch, tangent.Impl.Sizes, primal.Impl.Sizes)
	}
	half := size / 2
	inner := product(primal.Impl.Sizes[d:]) / size
	outer := product(primal.Impl.Sizes) / (inner * size)
	return d, half, inner, outer, nil
}

// GluJvp returns the forward-mode tangent of glu: d(a·σ(b)) =
// da·σ(b) + glu·(1−σ(b))·db, where gradPrimal is the saved forward glu
// output, primal the glu input and tangent its tangent
// (aten::glu_jvp；探针钉 torch.ops.aten.glu_jvp，f64 误差 ≤1e-16).
func GluJvp[T DType](gradPrimal, primal, tangent *Tensor[T], dim int) (*Tensor[T], error) {
	d, half, inner, outer, err := gluJvpCheck(primal, tangent, dim)
	if err != nil {
		return nil, err
	}
	outSizes := append([]int(nil), primal.Impl.Sizes...)
	outSizes[d] = half
	glu := gradPrimal.ContiguousInto().Impl.Data
	if !equalInts(gradPrimal.Impl.Sizes, outSizes) {
		return nil, fmt.Errorf("%w: glu_jvp gradPrimal %v must be glu-output shaped %v", ErrShapeMismatch, gradPrimal.Impl.Sizes, outSizes)
	}
	p := primal.ContiguousInto().Impl.Data
	dx := tangent.ContiguousInto().Impl.Data
	add, mul, sub := arith[T]().add, arith[T]().mul, arith[T]().sub
	one := oneTyped[T]()
	data := make([]T, product(outSizes))
	on := 0
	for o := range outer {
		obase := o * inner * 2 * half
		for i := range inner {
			for j := range half {
				// 展平位置：obase + j·inner + i（j 沿 dim 轴），配对
				// (a_j, b_j) = (j, j+half)；glu 行主序输出位置逐个推进。
				bOff := obase + (j+half)*inner + i
				s := sigmoidStable(asFloat64(p[bOff]))
				sig := fromFloat64[T](s)
				// da·σ(b) + glu·(1−σ(b))·db
				v := mul(dx[obase+j*inner+i], sig)
				data[on] = add(v, mul(glu[on], mul(mul(sub(one, sig), dx[bOff]), one)))
				on++
			}
		}
	}
	out := &Tensor[T]{Impl: &TensorImpl[T]{Data: data}}
	if err := out.Impl.SetSizesAndStrides(outSizes, nil); err != nil {
		return nil, err
	}
	return out, nil
}

// GluBackwardJvp returns the forward-mode tangent of the glu backward
// d[go·σ(b), go·a·σ(b)·(1−σ(b))] along (gradTangent for gradPrimal, tangent
// for primal): first half dgo·σ(b) + go·σ(1−σ)·db, second half
// dgo·a·σ(1−σ) + go·da·σ(1−σ) + go·a·σ(1−σ)(1−2σ)·db. Pinned against torch
// fwad (dual_level around aten glu_backward, err 1e-16). Note: aten's raw
// glu_backward_jvp kernel deviates from this mathematical rule (reads only
// grad_x[:half], ignores grad_glu — it encodes derivatives.yaml's glu_jvp
// backward, not a general tangent rule).
func GluBackwardJvp[T DType](gradPrimal, gradTangent, primal, tangent *Tensor[T], dim int) (*Tensor[T], error) {
	if !equalInts(gradPrimal.Impl.Sizes, gradTangent.Impl.Sizes) {
		return nil, fmt.Errorf("%w: glu_backward_jvp gradTangent %v must match gradPrimal %v", ErrShapeMismatch, gradTangent.Impl.Sizes, gradPrimal.Impl.Sizes)
	}
	_, half, inner, outer, err := gluJvpCheck(primal, tangent, dim)
	if err != nil {
		return nil, err
	}
	g := gradPrimal.ContiguousInto().Impl.Data
	dg := gradTangent.ContiguousInto().Impl.Data
	p := primal.ContiguousInto().Impl.Data
	dx := tangent.ContiguousInto().Impl.Data
	add, mul := arith[T]().add, arith[T]().mul
	data := make([]T, product(primal.Impl.Sizes))
	on := 0
	for o := range outer {
		obase := o * inner * 2 * half
		for i := range inner {
			for j := range half {
				aOff := obase + j*inner + i
				bOff := aOff + half*inner
				a := asFloat64(p[aOff])
				s := sigmoidStable(asFloat64(p[bOff]))
				da, db := asFloat64(dx[aOff]), asFloat64(dx[bOff])
				ss := s * (1 - s) // σ(1−σ)
				// dgo·σ(b) + go·σ(1−σ)·db
				data[aOff] = mul(dg[on], fromFloat64[T](s))
				data[aOff] = add(data[aOff], mul(g[on], fromFloat64[T](ss*db)))
				// dgo·a·σ(1−σ) + go·[da·σ(1−σ) + a·σ(1−σ)(1−2σ)·db]
				data[bOff] = mul(dg[on], fromFloat64[T](a*ss))
				data[bOff] = add(data[bOff], mul(g[on], fromFloat64[T](ss*(da+a*(1-2*s)*db))))
				on++
			}
		}
	}
	out := &Tensor[T]{Impl: &TensorImpl[T]{Data: data}}
	if err := out.Impl.SetSizesAndStrides(primal.Impl.Sizes, nil); err != nil {
		return nil, err
	}
	return out, nil
}

// GluJvp is the method form of GluJvp (receiver = saved forward output).
func (t *Tensor[T]) GluJvp(primal, tangent *Tensor[T], dim int) (*Tensor[T], error) {
	return GluJvp(t, primal, tangent, dim)
}

// GluBackwardJvp is the method form of GluBackwardJvp (receiver = gradPrimal).
func (t *Tensor[T]) GluBackwardJvp(gradTangent, primal, tangent *Tensor[T], dim int) (*Tensor[T], error) {
	return GluBackwardJvp(t, gradTangent, primal, tangent, dim)
}
