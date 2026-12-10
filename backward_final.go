package gotorch

import (
	"fmt"
	"math"
)

// backward_final.go：W86 残余 backward 公式收官（激活/上采样线性族/
// index-scatter-select 族/cum 族）。签名全部探针钉 torch（wrapper
// gotorch-py3，实测解析 torch 2.4.0+cu121，aten CPU 内核同源）：
//   - gelu_backward(grad, self, approximate="none"|"tanh")
//   - hardshrink_backward(grad, self, lambd)
//   - hardsigmoid_backward(grad, self)
//   - leaky_relu_backward(grad, self, negative_slope, self_is_result)
//   - mish_backward(grad, self)、sigmoid_backward(grad, OUTPUT)、
//     silu_backward(grad, self)、softplus_backward(grad, self, beta, threshold)
//   - upsample_linear1d/bilinear2d/trilinear3d/bicubic2d_backward(grad_output,
//     output_size, input_size, align_corners, scales?...)——非 AA 线性插值
//     散射（AA 版在 backward_pool.go W83）
//   - gather/index_select/select/slice/unfold/diagonal/masked_select/
//     masked_scatter backward、cumprod_backward、cummaxmin_backward
//   - linear_backward：aten 无 CPU 内核（探针：Meta 后端才有）→ 本实现按
//     derivatives.yaml linear 公式（matmul 系组合）薄壳落地，autograd 钉值
// 测试：torch.autograd.grad / aten op 逐位对照（backward_final_test.go）。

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

// ---------------------------------------------------------------------------
// 线性插值上采样 backward（非 AA；同前向 bilinearTable/cornerTable/bicubicTable
// 权重散射——权重和恒为 1，正向 weight = 反向 scatter weight）
// ---------------------------------------------------------------------------

// linBackwardOut resolves output_size vs scales for a linear backward.
func linBackwardOut(srcDims []int, outputSize []int, scales []float64, name string) ([]int, error) {
	if len(outputSize) == 0 {
		if len(scales) == 0 {
			return nil, fmt.Errorf("%w: %s needs output_size or scales", ErrShapeMismatch, name)
		}
		return resolveVecSizes(srcDims, scales)
	}
	if len(outputSize) != len(srcDims) {
		return nil, fmt.Errorf("%w: %s output_size %v for %d spatial dims", ErrShapeMismatch, name, outputSize, len(srcDims))
	}
	return outputSize, nil
}

// UpsampleLinear1dBackward scatter-adds grad onto [N,C,L] with the same
// two-tap table as UpsampleLinear1d (aten::upsample_linear1d_backward).
func UpsampleLinear1dBackward[T DType](grad, self *Tensor[T], outputSize []int, alignCorners bool, scales []float64) (*Tensor[T], error) {
	src := self.impl.sizes
	if len(src) != 3 || len(grad.impl.sizes) != 3 {
		return nil, fmt.Errorf("%w: upsample_linear1d_backward expects [N,C,L], got %v and %v", ErrShapeMismatch, grad.impl.sizes, src)
	}
	out, err := linBackwardOut(src[2:], outputSize, scales, "upsample_linear1d_backward")
	if err != nil {
		return nil, err
	}
	if grad.impl.sizes[2] != out[0] {
		return nil, fmt.Errorf("%w: upsample_linear1d_backward grad %v for output %v", ErrShapeMismatch, grad.impl.sizes, out)
	}
	i0, i1, w0, w1 := linearTable(src[2], out[0], alignCorners)
	return linScatter1d(grad, src, out[0], i0, i1, w0, w1), nil
}

// UpsampleLinear1dBackward is the method form (receiver self).
func (x *Tensor[T]) UpsampleLinear1dBackward(grad *Tensor[T], outputSize []int, alignCorners bool, scales []float64) (*Tensor[T], error) {
	return UpsampleLinear1dBackward(grad, x, outputSize, alignCorners, scales)
}

// linScatter1d scatter-adds the two-tap weights per output position.
func linScatter1d[T DType](grad *Tensor[T], src []int, oL int, i0, i1 []int, w0, w1 []float64) *Tensor[T] {
	gg := grad.contiguousInto().impl.data
	add := arith[T]().add
	data := make([]T, product(src))
	on := 0
	for ni := range src[0] {
		for ci := range src[1] {
			dstBase := (ni*src[1] + ci) * src[2]
			for ol := range oL {
				r := gg[on]
				data[dstBase+i0[ol]] = add(data[dstBase+i0[ol]], scaleFloat(r, w0[ol]))
				data[dstBase+i1[ol]] = add(data[dstBase+i1[ol]], scaleFloat(r, w1[ol]))
				on++
			}
		}
	}
	out := &Tensor[T]{impl: &tensorImpl[T]{data: data}}
	_ = out.impl.setSizesAndStrides(src, nil)
	return out
}

// UpsampleBilinear2dBackward scatter-adds grad onto [N,C,H,W] with the four
// taps of the bilinear tables (aten::upsample_bilinear2d_backward).
func UpsampleBilinear2dBackward[T DType](grad, self *Tensor[T], outputSize []int, alignCorners bool, scalesH, scalesW []float64) (*Tensor[T], error) {
	return linBicubic2dBackward(grad, self, outputSize, alignCorners, scalesH, scalesW, false, "upsample_bilinear2d_backward")
}

// UpsampleBilinear2dBackward is the method form (receiver self).
func (x *Tensor[T]) UpsampleBilinear2dBackward(grad *Tensor[T], outputSize []int, alignCorners bool, scalesH, scalesW []float64) (*Tensor[T], error) {
	return UpsampleBilinear2dBackward(grad, x, outputSize, alignCorners, scalesH, scalesW)
}

// UpsampleBicubic2dBackward scatter-adds grad onto [N,C,H,W] with the a=−0.75
// cubic convolution 4-tap tables (aten::upsample_bicubic2d_backward；非 AA，
// torch 探针钉同前向 bicubicTable 权重).
func UpsampleBicubic2dBackward[T DType](grad, self *Tensor[T], outputSize []int, alignCorners bool, scalesH, scalesW []float64) (*Tensor[T], error) {
	return linBicubic2dBackward(grad, self, outputSize, alignCorners, scalesH, scalesW, true, "upsample_bicubic2d_backward")
}

// UpsampleBicubic2dBackward is the method form (receiver self).
func (x *Tensor[T]) UpsampleBicubic2dBackward(grad *Tensor[T], outputSize []int, alignCorners bool, scalesH, scalesW []float64) (*Tensor[T], error) {
	return UpsampleBicubic2dBackward(grad, x, outputSize, alignCorners, scalesH, scalesW)
}

// linBicubic2dBackward is the shared 2-D linear/cubic backward body.
func linBicubic2dBackward[T DType](grad, self *Tensor[T], outputSize []int, alignCorners bool, scalesH, scalesW []float64, cubic bool, name string) (*Tensor[T], error) {
	src := self.impl.sizes
	if len(src) != 4 || len(grad.impl.sizes) != 4 {
		return nil, fmt.Errorf("%w: %s expects [N,C,H,W], got %v and %v", ErrShapeMismatch, name, grad.impl.sizes, src)
	}
	var scales []float64
	if len(outputSize) == 0 {
		scales = append(append(scales, scalesH...), scalesW...)
	}
	out, err := linBackwardOut(src[2:], outputSize, scales, name)
	if err != nil {
		return nil, err
	}
	if grad.impl.sizes[2] != out[0] || grad.impl.sizes[3] != out[1] {
		return nil, fmt.Errorf("%w: %s grad %v for output %v", ErrShapeMismatch, name, grad.impl.sizes, out)
	}
	var hIdx, wIdx [][]int
	var hW, wW [][]float64
	if cubic {
		hIdx, hW = bicubicTable(src[2], out[0], alignCorners)
		wIdx, wW = bicubicTable(src[3], out[1], alignCorners)
	} else {
		h0, h1, hw0, hw1 := linearTable(src[2], out[0], alignCorners)
		w0, w1, ww0, ww1 := linearTable(src[3], out[1], alignCorners)
		hIdx = [][]int{h0, h1}
		hW = [][]float64{hw0, hw1}
		wIdx = [][]int{w0, w1}
		wW = [][]float64{ww0, ww1}
	}
	gg := grad.contiguousInto().impl.data
	add := arith[T]().add
	data := make([]T, product(src))
	on := 0
	for ni := range src[0] {
		for ci := range src[1] {
			for oh := range out[0] {
				for ow := range out[1] {
					gv := gg[on]
					on++
					if cubic {
						for k, ih := range hIdx[oh] {
							wv := hW[oh][k]
							for m, iw := range wIdx[ow] {
								dst := (ni*src[1]+ci)*src[2]*src[3] + ih*src[3] + iw
								data[dst] = add(data[dst], scaleFloat(gv, wv*wW[ow][m]))
							}
						}
						continue
					}
					r0 := scaleFloat(gv, hW[0][oh]*wW[0][ow])
					r1 := scaleFloat(gv, hW[0][oh]*wW[1][ow])
					r2 := scaleFloat(gv, hW[1][oh]*wW[0][ow])
					r3 := scaleFloat(gv, hW[1][oh]*wW[1][ow])
					dst := (ni*src[1]+ci)*src[2]*src[3] + hIdx[0][oh]*src[3]
					data[dst+wIdx[0][ow]] = add(data[dst+wIdx[0][ow]], r0)
					data[dst+wIdx[1][ow]] = add(data[dst+wIdx[1][ow]], r1)
					dst1 := (ni*src[1]+ci)*src[2]*src[3] + hIdx[1][oh]*src[3]
					data[dst1+wIdx[0][ow]] = add(data[dst1+wIdx[0][ow]], r2)
					data[dst1+wIdx[1][ow]] = add(data[dst1+wIdx[1][ow]], r3)
				}
			}
		}
	}
	outT := &Tensor[T]{impl: &tensorImpl[T]{data: data}}
	_ = outT.impl.setSizesAndStrides(src, nil)
	return outT, nil
}

// UpsampleTrilinear3dBackward scatter-adds grad onto [N,C,D,H,W] with the
// eight taps of the trilinear tables (aten::upsample_trilinear3d_backward).
func UpsampleTrilinear3dBackward[T DType](grad, self *Tensor[T], outputSize []int, alignCorners bool, scalesD, scalesH, scalesW []float64) (*Tensor[T], error) {
	src := self.impl.sizes
	if len(src) != 5 || len(grad.impl.sizes) != 5 {
		return nil, fmt.Errorf("%w: upsample_trilinear3d_backward expects [N,C,D,H,W], got %v and %v", ErrShapeMismatch, grad.impl.sizes, src)
	}
	var scales []float64
	if len(outputSize) == 0 {
		scales = append(append(append(scales, scalesD...), scalesH...), scalesW...)
	}
	out, err := linBackwardOut(src[2:], outputSize, scales, "upsample_trilinear3d_backward")
	if err != nil {
		return nil, err
	}
	if grad.impl.sizes[2] != out[0] || grad.impl.sizes[3] != out[1] || grad.impl.sizes[4] != out[2] {
		return nil, fmt.Errorf("%w: upsample_trilinear3d_backward grad %v for output %v", ErrShapeMismatch, grad.impl.sizes, out)
	}
	d0, d1, dw0, dw1 := linearTable(src[2], out[0], alignCorners)
	h0, h1, hw0, hw1 := linearTable(src[3], out[1], alignCorners)
	w0, w1, ww0, ww1 := linearTable(src[4], out[2], alignCorners)
	gg := grad.contiguousInto().impl.data
	add := arith[T]().add
	data := make([]T, product(src))
	on := 0
	for ni := range src[0] {
		for ci := range src[1] {
			for od := range out[0] {
				for oh := range out[1] {
					for ow := range out[2] {
						r := gg[on]
						on++
						// eight taps: one per input corner of the cell
						for k := range 8 {
							dd, hd, wd := d0[od], h0[oh], w0[ow]
							wgt := 1.0
							if k&1 != 0 {
								wd = w1[ow]
								wgt *= ww1[ow]
							} else {
								wgt *= ww0[ow]
							}
							if k&2 != 0 {
								hd = h1[oh]
								wgt *= hw1[oh]
							} else {
								wgt *= hw0[oh]
							}
							if k&4 != 0 {
								dd = d1[od]
								wgt *= dw1[od]
							} else {
								wgt *= dw0[od]
							}
							dst := ((ni*src[1]+ci)*src[2]+dd)*src[3]*src[4] + hd*src[4] + wd
							data[dst] = add(data[dst], scaleFloat(r, wgt))
						}
					}
				}
			}
		}
	}
	outT := &Tensor[T]{impl: &tensorImpl[T]{data: data}}
	_ = outT.impl.setSizesAndStrides(src, nil)
	return outT, nil
}

// UpsampleTrilinear3dBackward is the method form (receiver self).
func (x *Tensor[T]) UpsampleTrilinear3dBackward(grad *Tensor[T], outputSize []int, alignCorners bool, scalesD, scalesH, scalesW []float64) (*Tensor[T], error) {
	return UpsampleTrilinear3dBackward(grad, x, outputSize, alignCorners, scalesD, scalesH, scalesW)
}

// ---------------------------------------------------------------------------
// index / scatter / select 族
// ---------------------------------------------------------------------------

// GatherBackward scatter-adds grad back to x at the gather positions
// (aten::gather_backward；sparseGrad=true 走 embedding_dense 散射——indices
// 收敛为 [N] 后复用 EmbeddingDenseBackward；非 d 维 size-1 广播不合法时报
// gather 前向同款错).
func GatherBackward[T DType](grad, self *Tensor[T], dim int, index *Tensor[int64], sparseGrad bool) (*Tensor[T], error) {
	n := len(self.impl.sizes)
	d := normDim(dim, n)
	if d < 0 {
		return nil, fmt.Errorf("%w: gather_backward dim %d of rank %d", ErrDimInvalid, dim, n)
	}
	if len(index.impl.sizes) != n {
		return nil, fmt.Errorf("%w: gather_backward index rank %d for self rank %d", ErrShapeMismatch, len(index.impl.sizes), n)
	}
	size := self.impl.sizes[d]
	for _, v := range indexInts(index) {
		if v < 0 || int(v) >= size {
			return nil, fmt.Errorf("%w: gather_backward index %d out of range %d", ErrDimInvalid, v, size)
		}
	}
	if !shapeEq(grad.impl.sizes, index.impl.sizes) {
		return nil, fmt.Errorf("%w: gather_backward grad %v vs index %v", ErrShapeMismatch, grad.impl.sizes, index.impl.sizes)
	}
	if sparseGrad {
		// torch 稀疏形态 = COO(indices=展开坐标, values=grad)；to_dense 等
		// 价于把 grad 值散射到 self 的扁平坐标（dup 求和）——本仓无稀疏存储，
		// 落密集散射（报告 N/A SPARSE 存储档，稠密值同 COO.to_dense）。
		entry, _ := gatherSparseRows(index, self.impl.sizes, d)
		gc := grad.contiguousInto().impl.data
		data := make([]T, self.impl.numel)
		add := arith[T]().add
		for f, pos := range entry {
			data[pos] = add(data[pos], gc[f])
		}
		return &Tensor[T]{impl: contigImpl(data, self.impl.sizes)}, nil
	}
	return gatherBackward(grad, d, indexInts(index), self.impl.sizes, index.impl.sizes), nil
}

// GatherBackward is the method form of GatherBackward (receiver self).
func (x *Tensor[T]) GatherBackward(grad *Tensor[T], dim int, index *Tensor[int64], sparseGrad bool) (*Tensor[T], error) {
	return GatherBackward(grad, x, dim, index, sparseGrad)
}

// gatherSparseRows reduces the [·.., L] gather index over all non-d dims into
// flat row ids (broadcast row-major order) for the sparse path.
func gatherSparseRows(index *Tensor[int64], selfSizes []int, d int) ([]int64, int) {
	n := len(selfSizes)
	rows := index.impl.numel
	dim := selfSizes[d]
	iv := indexInts(index)
	// stride over d in element units of self, one entry per index element
	entry := make([]int64, rows)
	idx := make([]int, n)
	sizes := index.impl.sizes
	for f := range rows {
		mul := 1
		off := 0
		for i := n - 1; i >= 0; i-- {
			di := idx[i]
			if i == d {
				di = int(iv[f])
			}
			off += di * mul
			mul *= selfSizes[i]
		}
		entry[f] = int64(off)
		increment(idx, sizes)
	}
	return entry, dim
}

// IndexSelectBackward scatter-adds grad onto the selected positions of a
// self_sizes-shaped zero tensor (aten::index_select_backward).
func IndexSelectBackward[T DType](grad *Tensor[T], selfSizes []int, dim int, index *Tensor[int64]) (*Tensor[T], error) {
	n := len(selfSizes)
	d := normDim(dim, n)
	if d < 0 {
		return nil, fmt.Errorf("%w: index_select_backward dim %d of rank %d", ErrDimInvalid, dim, n)
	}
	if len(index.impl.sizes) != 1 {
		return nil, fmt.Errorf("%w: index_select_backward indices rank %d", ErrShapeMismatch, len(index.impl.sizes))
	}
	outSizes := append([]int(nil), selfSizes...)
	outSizes[d] = index.impl.sizes[0]
	if !shapeEq(grad.impl.sizes, outSizes) {
		return nil, fmt.Errorf("%w: index_select_backward grad %v for %v", ErrShapeMismatch, grad.impl.sizes, outSizes)
	}
	for _, iv := range indexInts(index) {
		if iv < 0 || int(iv) >= selfSizes[d] {
			return nil, fmt.Errorf("%w: index_select_backward index %d out of range %d", ErrDimInvalid, iv, selfSizes[d])
		}
	}
	return indexScatterAdd(grad, d, indexInts(index), selfSizes, outSizes), nil
}

// IndexSelectBackward is the method form (receiver grad).
func (grad *Tensor[T]) IndexSelectBackward(selfSizes []int, dim int, index *Tensor[int64]) (*Tensor[T], error) {
	return IndexSelectBackward(grad, selfSizes, dim, index)
}

// SelectBackward scatters the removed-dim gradient back into an input_sizes
// zero tensor at dim=index (aten::select_backward；负 index 折叠——探针钉).
func SelectBackward[T DType](gradOutput *Tensor[T], inputSizes []int, dim, index int) (*Tensor[T], error) {
	n := len(inputSizes)
	d := normDim(dim, n)
	if d < 0 {
		return nil, fmt.Errorf("%w: select_backward dim %d of rank %d", ErrDimInvalid, dim, n)
	}
	idx := index
	if idx < 0 {
		idx += inputSizes[d]
	}
	if idx < 0 || idx >= inputSizes[d] {
		return nil, fmt.Errorf("%w: select_backward index %d out of range %d", ErrDimInvalid, index, inputSizes[d])
	}
	// grad_output 是 dim 已移除的形状（探针钉 torch 接受 squeezed grad）。
	outSizes := append([]int(nil), inputSizes...)
	outSizes = append(outSizes[:d], outSizes[d+1:]...)
	if !shapeEq(gradOutput.impl.sizes, outSizes) {
		return nil, fmt.Errorf("%w: select_backward grad %v for %v", ErrShapeMismatch, gradOutput.impl.sizes, outSizes)
	}
	// 沿 d 的 size-1 广播散射。
	bcast := append([]int(nil), inputSizes...)
	bcast[d] = 1
	one, err := gradOutput.Reshape(bcast...)
	if err != nil {
		return nil, err
	}
	return indexScatterAdd(one, d, []int64{int64(idx)}, inputSizes, bcast), nil
}

// SelectBackward is the method form (receiver gradOutput).
func (gradOutput *Tensor[T]) SelectBackward(inputSizes []int, dim, index int) (*Tensor[T], error) {
	return SelectBackward(gradOutput, inputSizes, dim, index)
}

// SliceBackward scatters grad into the dim slice [start,end) step of an
// input_sizes zero tensor (aten::slice_backward；负 start/end 折叠、step ≥ 1、
// 空区间全零——探针钉).
func SliceBackward[T DType](gradOutput *Tensor[T], inputSizes []int, dim, start, end, step int) (*Tensor[T], error) {
	n := len(inputSizes)
	d := normDim(dim, n)
	if d < 0 {
		return nil, fmt.Errorf("%w: slice_backward dim %d of rank %d", ErrDimInvalid, dim, n)
	}
	if step < 1 {
		return nil, fmt.Errorf("slice step must be positive, got %d", step)
	}
	st, e := sliceStartEnd(inputSizes[d], start, end)
	win := (e - st + step - 1) / step
	outSizes := append([]int(nil), inputSizes...)
	outSizes[d] = win
	if !shapeEq(gradOutput.impl.sizes, outSizes) {
		return nil, fmt.Errorf("%w: slice_backward grad %v for %v", ErrShapeMismatch, gradOutput.impl.sizes, outSizes)
	}
	data := make([]T, product(inputSizes))
	gg := gradOutput.contiguousInto()
	add := arith[T]().add
	seg := product(inputSizes[d+1:])
	dimLen := inputSizes[d]
	on := 0
	for o := range product(inputSizes[:d]) {
		for k := range win {
			base := o*dimLen*seg + (st+k*step)*seg
			for j := range seg {
				data[base+j] = add(data[base+j], gg.impl.data[gg.impl.offset+on])
				on++
			}
		}
	}
	out := &Tensor[T]{impl: contigImpl(data, inputSizes)}
	return out, nil
}

// SliceBackward is the method form (receiver gradOutput).
func (gradOutput *Tensor[T]) SliceBackward(inputSizes []int, dim, start, end, step int) (*Tensor[T], error) {
	return SliceBackward(gradOutput, inputSizes, dim, start, end, step)
}

// UnfoldBackward scatter-adds the window gradients back to the source
// positions (aten::unfold_backward；重叠窗口沿 dim 累加，同 Unfold 前向链路
// 的反向核).
func UnfoldBackward[T DType](gradIn *Tensor[T], inputSizes []int, dim, size, step int) (*Tensor[T], error) {
	n := len(inputSizes)
	d := normDim(dim, n)
	if d < 0 {
		return nil, fmt.Errorf("%w: unfold_backward dim %d of rank %d", ErrDimInvalid, dim, n)
	}
	if size <= 0 || step <= 0 {
		return nil, fmt.Errorf("%w: unfold_backward size %d step %d", ErrShapeMismatch, size, step)
	}
	if inputSizes[d] < size {
		return nil, fmt.Errorf("%w: unfold_backward window %d > dim size %d", ErrShapeMismatch, size, inputSizes[d])
	}
	windows := (inputSizes[d]-size)/step + 1
	outSizes := append([]int(nil), inputSizes...)
	outSizes[d] = windows
	outSizes = append(outSizes, size)
	if !shapeEq(gradIn.impl.sizes, outSizes) {
		return nil, fmt.Errorf("%w: unfold_backward grad %v for %v", ErrShapeMismatch, gradIn.impl.sizes, outSizes)
	}
	gc := gradIn.contiguousInto()
	gn := n + 1
	add := arith[T]().add
	data := make([]T, product(inputSizes))
	idx := make([]int, gn)
	for v := range gc.iterSeq() {
		off := 0
		mul := 1
		for i := n - 1; i >= 0; i-- {
			di := idx[i]
			if i == d {
				di = idx[i]*step + idx[n]
			}
			off += di * mul
			mul *= inputSizes[i]
		}
		data[off] = add(data[off], v)
		increment(idx, gc.impl.sizes)
	}
	return &Tensor[T]{impl: contigImpl(data, inputSizes)}, nil
}

// UnfoldBackward is the method form (receiver gradIn).
func (gradIn *Tensor[T]) UnfoldBackward(inputSizes []int, dim, size, step int) (*Tensor[T], error) {
	return UnfoldBackward(gradIn, inputSizes, dim, size, step)
}

// DiagonalBackward scatters the diagonal gradient back into an input_sizes
// zero tensor (aten::diagonal_backward；offset 正负折叠同前向 Diagonal).
func DiagonalBackward[T DType](gradOutput *Tensor[T], inputSizes []int, offset, dim1, dim2 int) (*Tensor[T], error) {
	n := len(inputSizes)
	d1, d2 := normDim(dim1, n), normDim(dim2, n)
	if d1 < 0 || d2 < 0 {
		return nil, fmt.Errorf("%w: diagonal_backward dims %d,%d of rank %d", ErrDimInvalid, dim1, dim2, n)
	}
	if d1 == d2 {
		return nil, fmt.Errorf("%w: diagonal_backward dims %d and %d identical", ErrDimInvalid, dim1, dim2)
	}
	rowOff, colOff := 0, 0
	if offset >= 0 {
		colOff = offset
	} else {
		rowOff = -offset
	}
	diagLen := min(inputSizes[d1]-rowOff, inputSizes[d2]-colOff)
	if diagLen < 0 {
		diagLen = 0
	}
	kept := make([]int, 0, n-2)
	for i := range n {
		if i != d1 && i != d2 {
			kept = append(kept, i)
		}
	}
	outSizes := make([]int, 0, n-1)
	for _, k := range kept {
		outSizes = append(outSizes, inputSizes[k])
	}
	outSizes = append(outSizes, diagLen)
	if !shapeEq(gradOutput.impl.sizes, outSizes) {
		return nil, fmt.Errorf("%w: diagonal_backward grad %v for %v", ErrShapeMismatch, gradOutput.impl.sizes, outSizes)
	}
	data := make([]T, product(inputSizes))
	cs := contigStrides(inputSizes)
	keptSizes := make([]int, len(kept))
	keptStrides := make([]int, len(kept))
	for j, k := range kept {
		keptSizes[j] = inputSizes[k]
		keptStrides[j] = cs[k]
	}
	gg := gradOutput.contiguousInto()
	diagEnumerate(keptSizes, keptStrides, diagLen, func(base, i, flat int) {
		data[base+(i+rowOff)*cs[d1]+(i+colOff)*cs[d2]] = gg.impl.data[gg.impl.offset+flat]
	})
	return &Tensor[T]{impl: contigImpl(data, inputSizes)}, nil
}

// DiagonalBackward is the method form (receiver gradOutput).
func (gradOutput *Tensor[T]) DiagonalBackward(inputSizes []int, offset, dim1, dim2 int) (*Tensor[T], error) {
	return DiagonalBackward(gradOutput, inputSizes, offset, dim1, dim2)
}

// MaskedSelectBackward scatters the variable-length gradient back onto the
// selected positions of input (aten::masked_select_backward；mask 须可广播到
// input——散射位按广播后的 row-major 逻辑顺序).
func MaskedSelectBackward[T DType](grad, input *Tensor[T], mask *Tensor[bool]) (*Tensor[T], error) {
	shape, err := broadcastShapes(mask.impl.sizes, input.impl.sizes)
	if err != nil {
		return nil, fmt.Errorf("%w: masked_select_backward mask %v for %v", ErrShapeMismatch, mask.impl.sizes, input.impl.sizes)
	}
	mc := broadcastImpls(shape, mask)
	count := 0
	for _, m := range mc.data {
		if m {
			count++
		}
	}
	if grad.impl.numel != count {
		return nil, fmt.Errorf("%w: masked_select_backward grad %d elements vs %d selected", ErrShapeMismatch, grad.impl.numel, count)
	}
	rankT := len(input.impl.sizes)
	ts := make([]int, rankT)
	mul := 1
	for j := rankT - 1; j >= 0; j-- {
		ts[j] = mul
		mul *= input.impl.sizes[j]
	}
	data := make([]T, input.impl.numel)
	gc := grad.contiguousInto()
	add := arith[T]().add
	idx := make([]int, len(shape))
	sel := 0
	for k := range product(shape) {
		if mc.data[broadcastIndex(mc, shape, k)] {
			f := 0
			for j, d := range idx {
				if jw := j - (len(shape) - rankT); jw >= 0 && input.impl.sizes[jw] != 1 {
					f += d * ts[jw]
				}
			}
			data[f] = add(data[f], gc.impl.data[gc.impl.offset+sel])
			sel++
		}
		increment(idx, shape)
	}
	return &Tensor[T]{impl: contigImpl(data, input.impl.sizes)}, nil
}

// MaskedSelectBackward is the method form (receiver grad).
func (grad *Tensor[T]) MaskedSelectBackward(input *Tensor[T], mask *Tensor[bool]) (*Tensor[T], error) {
	return MaskedSelectBackward(grad, input, mask)
}

// MaskedScatterBackward is the compact-then-pad gradient of masked_scatter:
// out[j] = grad[maskedPosition[j]] for j < popcount(mask), zeros beyond
// (aten::masked_scatter_backward；探针钉 numel(grad) == numel(sizes)，B/D
// 例：g=[7,8,9] m=[F,T,F] → [8,0,0]、g=[1..6] m=[F,T,F,T,F,T] →
// [2,4,6,0,0,0]).
func MaskedScatterBackward[T DType](gradOutput *Tensor[T], mask *Tensor[bool], sizes []int) (*Tensor[T], error) {
	if product(sizes) != mask.impl.numel || gradOutput.impl.numel != mask.impl.numel {
		return nil, fmt.Errorf("%w: masked_scatter_backward grad %v mask %d sizes %v must all match", ErrShapeMismatch, gradOutput.impl.sizes, mask.impl.numel, sizes)
	}
	data := make([]T, product(sizes))
	gg := gradOutput.contiguousInto()
	k := 0
	for i, m := range mask.impl.data {
		if m {
			data[k] = gg.impl.data[gg.impl.offset+i]
			k++
		}
	}
	return &Tensor[T]{impl: contigImpl(data, sizes)}, nil
}

// MaskedScatterBackward is the method form (receiver gradOutput).
func (gradOutput *Tensor[T]) MaskedScatterBackward(mask *Tensor[bool], sizes []int) (*Tensor[T], error) {
	return MaskedScatterBackward(gradOutput, mask, sizes)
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

// ---------------------------------------------------------------------------
// cum 族
// ---------------------------------------------------------------------------

// CumprodBackward is the explicit cumprod gradient (aten::cumprod_backward)，
// 复用 CumProd 前向链路的 cumprodBackward 内核（无零 O(n) 反向 cumsum 恒等
// 式，含零 O(n²) 余因子——torch 零语义同核）.
func CumprodBackward[T DType](grad, input *Tensor[T], dim int, output *Tensor[T]) (*Tensor[T], error) {
	n := len(input.impl.sizes)
	d := normDim(dim, n)
	if d < 0 {
		return nil, fmt.Errorf("%w: cumprod_backward dim %d of rank %d", ErrDimInvalid, dim, n)
	}
	if !shapeEq(grad.impl.sizes, input.impl.sizes) {
		return nil, fmt.Errorf("%w: cumprod_backward grad %v vs input %v", ErrShapeMismatch, grad.impl.sizes, input.impl.sizes)
	}
	if !shapeEq(output.impl.sizes, input.impl.sizes) {
		return nil, fmt.Errorf("%w: cumprod_backward output %v vs input %v", ErrShapeMismatch, output.impl.sizes, input.impl.sizes)
	}
	return cumprodBackward(input, grad, output, d)
}

// CumprodBackward is the method form (receiver grad).
func (grad *Tensor[T]) CumprodBackward(input *Tensor[T], dim int, output *Tensor[T]) (*Tensor[T], error) {
	return CumprodBackward(grad, input, dim, output)
}

// CummaxminBackward scatters the value gradient through the saved cummax/
// cummin indices back onto input positions (aten::cummaxmin_backward——
// cummax 与 cummin 共用一个散射核，方向由 indices 决定).
func CummaxminBackward[T DType](grad, input *Tensor[T], indices *Tensor[int64], dim int) (*Tensor[T], error) {
	n := len(input.impl.sizes)
	d := normDim(dim, n)
	if d < 0 {
		return nil, fmt.Errorf("%w: cummaxmin_backward dim %d of rank %d", ErrDimInvalid, dim, n)
	}
	if !shapeEq(indices.impl.sizes, input.impl.sizes) {
		return nil, fmt.Errorf("%w: cummaxmin_backward indices %v vs input %v", ErrShapeMismatch, indices.impl.sizes, input.impl.sizes)
	}
	return scatterByIndices(grad, indices, input.impl.sizes, d), nil
}

// CummaxminBackward is the method form (receiver grad).
func (grad *Tensor[T]) CummaxminBackward(input *Tensor[T], indices *Tensor[int64], dim int) (*Tensor[T], error) {
	return CummaxminBackward(grad, input, indices, dim)
}

// ---------------------------------------------------------------------------
// linear_backward：aten 只有 Meta 内核（探针：CPU 报 NotImplementedError），
// 按 derivatives.yaml linear 公式组合 matmul 梯度薄壳落地
// ---------------------------------------------------------------------------

// fold2 collapses all but the last dim into one batch dim.
func fold2[T DType](t *Tensor[T]) (*Tensor[T], error) {
	s := t.impl.sizes
	return t.Reshape(product(s[:len(s)-1]), s[len(s)-1])
}

// LinearBackward computes (dInput, dWeight, dBias) for y = x\u00b7W\u1d40 (+b):
// dInput = g\u00b7W\uff08\u524d\u5bfc\u6279\u6298\u53e0 matmul \u540e\u8fd8\u539f\uff09\u3001dWeight = g\u1d40\u00b7x \u7684 2-D \u6298\u53e0
// \uff081-D \u8f93\u5165\u9000\u5316\u4e3a\u5916\u79ef g\u1d40\u00b7x\uff09\u3001dBias = g \u6cbf\u524d\u5bfc\u6279\u7ef4\u6c42\u548c\u5230 [outFeatures]
// \uff081-D \u8f93\u5165\u6052\u7b49\uff09\u3002outputMask=false \u7684\u69fd\u8fd4\u56de nil\uff08\u63a2\u9488\u9489 aten \u5f62\u6001\uff09\u3002
func LinearBackward[T DType](self, gradOutput, weight *Tensor[T], outputMask [3]bool) (*Tensor[T], *Tensor[T], *Tensor[T], error) {
	sw := weight.impl.sizes
	if len(sw) != 2 {
		return nil, nil, nil, fmt.Errorf("%w: linear_backward weight must be 2-D, got %v", ErrShapeMismatch, sw)
	}
	sx := self.impl.sizes
	sg := gradOutput.impl.sizes
	if len(sx) < 1 || len(sx) != len(sg) || sg[len(sg)-1] != sw[0] {
		return nil, nil, nil, fmt.Errorf("%w: linear_backward self %v grad %v weight %v", ErrShapeMismatch, sx, sg, sw)
	}
	oneD := len(sx) == 1
	var gx, gw2, gb *Tensor[T]
	var err error
	if outputMask[0] {
		if oneD {
			gx, err = MatMul(gradOutput, weight)
		} else {
			var g2, gx2 *Tensor[T]
			if g2, err = fold2(gradOutput); err == nil {
				if gx2, err = MatMul(g2, weight); err == nil {
					if len(sx) > 2 {
						gx, err = gx2.Reshape(append([]int(nil), sx...)...)
					} else {
						gx = gx2
					}
				}
			}
		}
		if err != nil {
			return nil, nil, nil, err
		}
	}
	if outputMask[1] {
		if oneD {
			var gt, xu *Tensor[T]
			if gt, err = gradOutput.Unsqueeze(1); err == nil {
				if xu, err = self.Unsqueeze(0); err == nil {
					gw2, err = MatMul(gt, xu)
				}
			}
		} else {
			var g2, x2, gt *Tensor[T]
			if g2, err = fold2(gradOutput); err == nil {
				if x2, err = fold2(self); err == nil {
					if gt, err = g2.Transpose(0, 1); err == nil {
						gw2, err = MatMul(gt, x2)
					}
				}
			}
		}
		if err != nil {
			return nil, nil, nil, err
		}
	}
	if outputMask[2] {
		if oneD {
			gb = gradOutput.Clone()
		} else {
			var g2 *Tensor[T]
			if g2, err = fold2(gradOutput); err == nil {
				gb, err = g2.Sum(0)
			}
		}
		if err != nil {
			return nil, nil, nil, err
		}
	}
	return gx, gw2, gb, nil
}

// SoftshrinkBackward computes the gradient of softshrink: |x| > lambd passes
// grad, else 0 (aten::softshrink_backward).
func SoftshrinkBackward[T DType](grad, self *Tensor[T], lambd T) (*Tensor[T], error) {
	return record("SoftshrinkBackward", []*Tensor[T]{grad},
		func() (*Tensor[T], error) {
			out := make([]T, self.impl.numel)
			for i := range self.impl.numel {
				v := asFloat64(self.impl.data[self.impl.offset+i])
				if math.Abs(v) > asFloat64(lambd) {
					out[i] = grad.impl.data[grad.impl.offset+i]
				}
			}
			return tensorFrom(out, self.impl.sizes)
		},
		func(g, _ *Tensor[T]) ([]*Tensor[T], error) {
			z := make([]T, self.impl.numel)
			z2, err := tensorFrom(z, self.impl.sizes)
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
