package gotorch

// backward_pool.go：W83 池化/卷积/上采样 backward 公式算子（aten::*_backward
// 具名形态）。既有前向算子（pool.go/upsample.go/conv_funcs.go 等）已把
// backward 内核藏在闭包里；本文件把它们提为独立公式函数，签名对齐探针钉住的
// aten schema（torch 2.12.1 语义，wrapper 实测解析 2.4.0+cu121，同核）：
//   - avg_pool2d/3d_backward(grad, self, kernel, stride, padding, ceil_mode,
//     count_include_pad, divisor_override?)
//   - max_pool2d/3d_with_indices_backward(grad, self, kernel, stride, padding,
//     dilation, ceil_mode, indices)
//   - fractional_max_pool2d/3d_backward(grad, self, kernel, output_size,
//     indices)（indices 散射路径）
//   - _adaptive_avg_pool2d/3d_backward(grad, self)、adaptive_max_pool2d/3d_
//     backward(grad, self, indices)（indices 显式传入版）
//   - convolution_backward(grad, input, weight, bias_sizes?, stride, padding,
//     dilation, transposed, output_padding, groups, output_mask[3]) 多返回
//     (gx, gw, gb, error)，mask=false 槽 nil；conv_tbc_backward 三向；
//     SlowConvDilated2d/3d backward == Conv2d/3d backward 同核（映射见报告）
//   - upsample nearest/exact 1d/2d/3d backward（最近邻散射，exact 索引探针钉）
//   - _upsample_bilinear2d_aa_backward / _upsample_bicubic2d_aa_backward：
//     ATen 窗口表（keys cubic a=-0.5，逐轴归一化）scatter-add
//   - grid_sampler_2d/3d_backward：双向 (gradInput, gradGrid)
// 验证：torch.autograd.grad / aten op 逐位对照（backward_pool_test.go）。

import (
	"fmt"
	"math"
)

// avgPool2dBackward is the formula form of avgPool2d's input gradient
// (aten::avg_pool2d_backward): each output cell spreads its gradient evenly
// over its in-bounds window positions, divided by divisorOverride (if given)
// or by the same divisor the forward used (countIncludePad ? kH·kW : count).
// ceilMode uses the torch ceil window plan; countIncludePad counts padding as
// zeros (window length min(start+k, L+pad)−start).
func AvgPool2dBackward[T DType](grad, self *Tensor[T], kernel, stride []int, padding, dilation int, ceilMode, countIncludePad bool, divisorOverride *Tensor[int64]) (*Tensor[T], error) {
	if len(self.impl.sizes) != 4 || len(grad.impl.sizes) != 4 {
		return nil, fmt.Errorf("%w: avg_pool2d_backward expects 4-D grad and self, got %v and %v", ErrShapeMismatch, grad.impl.sizes, self.impl.sizes)
	}
	pm, err := avgPool2dPlan(self.impl.sizes, kernel, stride, padding, dilation, ceilMode)
	if err != nil {
		return nil, err
	}
	gs := grad.impl.sizes
	if gs[2] != pm.outH || gs[3] != pm.outW || gs[0] != pm.n || gs[1] != pm.c {
		return nil, fmt.Errorf("%w: avg_pool2d_backward grad %v for output %v", ErrShapeMismatch, gs, []int{pm.n, pm.c, pm.outH, pm.outW})
	}
	src := self.impl.sizes
	out := &Tensor[T]{impl: &tensorImpl[T]{data: make([]T, product(src))}}
	_ = out.impl.setSizesAndStrides(src, nil)
	add := arith[T]().add
	// per-window divisor: override wins, else countIncludePad ? kH·kW : count
	// (ceil tail trims the window at L+pad exactly like the forward kernel).
	on := 0
	for ni := range pm.n {
		for ci := range pm.c {
			base := ni*out.impl.strides[0] + ci*out.impl.strides[1]
			for oh := range pm.outH {
				for ow := range pm.outW {
					div := 0
					if divisorOverride != nil {
						div = int(flatValue(divisorOverride, 0))
					}
					if div <= 0 {
						if countIncludePad {
							// clipped window length per spatial axis (ceil tail)
							div = avgWindowLen(pm.kH, oh*pm.sH-pm.pH, pm.h, pm.pH) * avgWindowLen(pm.kW, ow*pm.sW-pm.pW, pm.w, pm.pW)
						} else {
							forEachPoolPosCeil(pm, oh, ow, func(ih, iw int) { div++ })
						}
					}
					if div <= 0 {
						return nil, fmt.Errorf("%w: avg_pool2d_backward empty window", ErrShapeMismatch)
					}
					gv := scaleFloat(flatValue(grad, on), 1/float64(div))
					forEachPoolPosCeil(pm, oh, ow, func(ih, iw int) {
						off := base + ih*out.impl.strides[2] + iw*out.impl.strides[3]
						out.impl.data[off] = add(out.impl.data[off], gv)
					})
					on++
				}
			}
		}
	}
	return out, nil
}

// AvgPool2dBackward is the method form of AvgPool2dBackward (receiver self).
func (x *Tensor[T]) AvgPool2dBackward(grad *Tensor[T], kernel, stride []int, padding, dilation int, ceilMode, countIncludePad bool, divisorOverride *Tensor[int64]) (*Tensor[T], error) {
	return AvgPool2dBackward(grad, x, kernel, stride, padding, dilation, ceilMode, countIncludePad, divisorOverride)
}

// avgPool2dPlan validates the backward geometry; ceilMode switches the
// output-length formula to ceil semantics (poolOutDimCeil).
func avgPool2dPlan(sizes, kernel, stride []int, padding, dilation int, ceilMode bool) (pool2dParams, error) {
	pm, err := newPool2dParams(sizes, kernel, stride, padding, dilation)
	if err != nil {
		return pm, err
	}
	if !ceilMode {
		return pm, nil
	}
	if oH, err := poolOutDimCeil(pm.h, pm.kH, pm.sH, pm.pH, pm.dH); err != nil {
		return pm, err
	} else {
		pm.outH = oH
	}
	if oW, err := poolOutDimCeil(pm.w, pm.kW, pm.sW, pm.pW, pm.dW); err != nil {
		return pm, err
	} else {
		pm.outW = oW
	}
	return pm, nil
}

// avgWindowLen is the countIncludePad window length on one axis: clipped at
// the padded edge (ATen avg pool: padding counts as zeros, ceil tail trims).
func avgWindowLen(k, start, inSize, pad int) int {
	end := min(start+k, inSize+pad)
	return max(end-start, 0)
}

// forEachPoolPosCeil visits the in-bounds positions of one pooling window
// under floor output indexing (ceil windows share the same start formula).
func forEachPoolPosCeil(p pool2dParams, oh, ow int, fn func(ih, iw int)) {
	forEachPoolPos(p, oh, ow, fn)
}

// AvgPool3dBackward is the formula form of avgPool3d's input gradient
// (aten::avg_pool3d_backward); see AvgPool2dBackward for the divisor rules.
func AvgPool3dBackward[T DType](grad, self *Tensor[T], kernel, stride []int, padding, dilation int, ceilMode, countIncludePad bool, divisorOverride *Tensor[int64]) (*Tensor[T], error) {
	if len(self.impl.sizes) != 5 || len(grad.impl.sizes) != 5 {
		return nil, fmt.Errorf("%w: avg_pool3d_backward expects 5-D grad and self, got %v and %v", ErrShapeMismatch, grad.impl.sizes, self.impl.sizes)
	}
	pm, err := newPool3dParams(self.impl.sizes, kernel, stride, padding, dilation)
	if err != nil {
		return nil, err
	}
	if ceilMode {
		outs := [3]*int{&pm.outD, &pm.outH, &pm.outW}
		ins := [3]int{pm.d, pm.h, pm.w}
		ks := [3]int{pm.kD, pm.kH, pm.kW}
		ss := [3]int{pm.sD, pm.sH, pm.sW}
		ps := [3]int{pm.pD, pm.pH, pm.pW}
		for i := range 3 {
			o, err := poolOutDimCeil(ins[i], ks[i], ss[i], ps[i], 1)
			if err != nil {
				return nil, err
			}
			*outs[i] = o
		}
	}
	gs := grad.impl.sizes
	if !shapeEq(gs, []int{pm.n, pm.c, pm.outD, pm.outH, pm.outW}) {
		return nil, fmt.Errorf("%w: avg_pool3d_backward grad %v for output %v", ErrShapeMismatch, gs, []int{pm.n, pm.c, pm.outD, pm.outH, pm.outW})
	}
	src := self.impl.sizes
	out := &Tensor[T]{impl: &tensorImpl[T]{data: make([]T, product(src))}}
	_ = out.impl.setSizesAndStrides(src, nil)
	add := arith[T]().add
	on := 0
	for ni := range pm.n {
		for ci := range pm.c {
			base := ni*out.impl.strides[0] + ci*out.impl.strides[1]
			for od := range pm.outD {
				for oh := range pm.outH {
					for ow := range pm.outW {
						div := 0
						if divisorOverride != nil {
							div = int(flatValue(divisorOverride, 0))
						}
						if div <= 0 {
							if countIncludePad {
								div = avgWindowLen(pm.kD, od*pm.sD-pm.pD, pm.d, pm.pD) *
									avgWindowLen(pm.kH, oh*pm.sH-pm.pH, pm.h, pm.pH) *
									avgWindowLen(pm.kW, ow*pm.sW-pm.pW, pm.w, pm.pW)
							} else {
								forEachPool3dPos(pm, od, oh, ow, func(int, int, int) { div++ })
							}
						}
						if div <= 0 {
							return nil, fmt.Errorf("%w: avg_pool3d_backward empty window", ErrShapeMismatch)
						}
						gv := scaleFloat(flatValue(grad, on), 1/float64(div))
						forEachPool3dPos(pm, od, oh, ow, func(id, ih, iw int) {
							off := base + id*out.impl.strides[2] + ih*out.impl.strides[3] + iw*out.impl.strides[4]
							out.impl.data[off] = add(out.impl.data[off], gv)
						})
						on++
					}
				}
			}
		}
	}
	return out, nil
}

// AvgPool3dBackward is the method form of AvgPool3dBackward (receiver self).
func (x *Tensor[T]) AvgPool3dBackward(grad *Tensor[T], kernel, stride []int, padding, dilation int, ceilMode, countIncludePad bool, divisorOverride *Tensor[int64]) (*Tensor[T], error) {
	return AvgPool3dBackward(grad, x, kernel, stride, padding, dilation, ceilMode, countIncludePad, divisorOverride)
}

// MaxPool2dBackward is the formula form of max_pool2d_with_indices_backward:
// scatter-add each output gradient at the recorded per-plane argmax flat
// index. ceilMode input only validates the output shape.
func MaxPool2dBackward[T DType](grad, self *Tensor[T], kernel, stride []int, padding, dilation int, ceilMode bool, indices *Tensor[int64]) (*Tensor[T], error) {
	if len(self.impl.sizes) != 4 || len(grad.impl.sizes) != 4 {
		return nil, fmt.Errorf("%w: max_pool2d_backward expects 4-D grad and self, got %v and %v", ErrShapeMismatch, grad.impl.sizes, self.impl.sizes)
	}
	if !shapeEq(grad.impl.sizes, indices.impl.sizes) {
		return nil, fmt.Errorf("%w: max_pool2d_backward grad %v vs indices %v", ErrShapeMismatch, grad.impl.sizes, indices.impl.sizes)
	}
	src := self.impl.sizes
	arg := make([]int, indices.impl.numel)
	for i, v := range indices.impl.data {
		arg[i] = int(v)
	}
	return scatterPoolGrad(arg, src, grad), nil
}

// MaxPool2dBackward is the method form of MaxPool2dBackward (receiver self).
func (x *Tensor[T]) MaxPool2dBackward(grad *Tensor[T], kernel, stride []int, padding, dilation int, ceilMode bool, indices *Tensor[int64]) (*Tensor[T], error) {
	return MaxPool2dBackward(grad, x, kernel, stride, padding, dilation, ceilMode, indices)
}

// MaxPool3dBackward is the formula form of max_pool3d_with_indices_backward.
func MaxPool3dBackward[T DType](grad, self *Tensor[T], kernel, stride []int, padding, dilation int, ceilMode bool, indices *Tensor[int64]) (*Tensor[T], error) {
	if len(self.impl.sizes) != 5 || len(grad.impl.sizes) != 5 {
		return nil, fmt.Errorf("%w: max_pool3d_backward expects 5-D grad and self, got %v and %v", ErrShapeMismatch, grad.impl.sizes, self.impl.sizes)
	}
	if !shapeEq(grad.impl.sizes, indices.impl.sizes) {
		return nil, fmt.Errorf("%w: max_pool3d_backward grad %v vs indices %v", ErrShapeMismatch, grad.impl.sizes, indices.impl.sizes)
	}
	src := self.impl.sizes
	arg := make([]int, indices.impl.numel)
	for i, v := range indices.impl.data {
		arg[i] = int(v)
	}
	return scatterPoolGrad(arg, src, grad), nil
}

// MaxPool3dBackward is the method form of MaxPool3dBackward (receiver self).
func (x *Tensor[T]) MaxPool3dBackward(grad *Tensor[T], kernel, stride []int, padding, dilation int, ceilMode bool, indices *Tensor[int64]) (*Tensor[T], error) {
	return MaxPool3dBackward(grad, x, kernel, stride, padding, dilation, ceilMode, indices)
}

// FractionalMaxPool2dBackward is the formula form of
// fractional_max_pool2d_backward: scatter-add the gradient at the recorded
// per-plane argmax positions (overlapping windows accumulate).
func FractionalMaxPool2dBackward[T DType](grad, self *Tensor[T], kernel, outputSize []int, indices *Tensor[int64]) (*Tensor[T], error) {
	return fracMaxPoolBackward(grad, self, indices)
}

// FractionalMaxPool2dBackward is the method form (receiver self).
func (x *Tensor[T]) FractionalMaxPool2dBackward(grad *Tensor[T], kernel, outputSize []int, indices *Tensor[int64]) (*Tensor[T], error) {
	return FractionalMaxPool2dBackward(grad, x, kernel, outputSize, indices)
}

// FractionalMaxPool3dBackward is the formula form of
// fractional_max_pool3d_backward.
func FractionalMaxPool3dBackward[T DType](grad, self *Tensor[T], kernel, outputSize []int, indices *Tensor[int64]) (*Tensor[T], error) {
	return fracMaxPoolBackward(grad, self, indices)
}

// FractionalMaxPool3dBackward is the method form (receiver self).
func (x *Tensor[T]) FractionalMaxPool3dBackward(grad *Tensor[T], kernel, outputSize []int, indices *Tensor[int64]) (*Tensor[T], error) {
	return FractionalMaxPool3dBackward(grad, x, kernel, outputSize, indices)
}

// fracMaxPoolBackward shares the indices scatter of both fractional ranks.
func fracMaxPoolBackward[T DType](grad, self *Tensor[T], indices *Tensor[int64]) (*Tensor[T], error) {
	if !shapeEq(grad.impl.sizes, indices.impl.sizes) {
		return nil, fmt.Errorf("%w: fractional_max_pool_backward grad %v vs indices %v", ErrShapeMismatch, grad.impl.sizes, indices.impl.sizes)
	}
	src := self.impl.sizes
	arg := make([]int, indices.impl.numel)
	for i, v := range indices.impl.data {
		arg[i] = int(v)
	}
	return scatterPoolGrad(arg, src, grad), nil
}

// AdaptiveAvgPool2dBackward is the formula form of
// _adaptive_avg_pool2d_backward: spread each gradient over its adaptive
// region (floor start, ceil end) divided by the region size.
func AdaptiveAvgPool2dBackward[T DType](grad, self *Tensor[T]) (*Tensor[T], error) {
	gs, src := grad.impl.sizes, self.impl.sizes
	if len(src) != 4 || len(gs) != 4 {
		return nil, fmt.Errorf("%w: adaptive_avg_pool2d_backward expects 4-D grad and self, got %v and %v", ErrShapeMismatch, gs, src)
	}
	return adaptiveAvgPoolBackward(grad, src, gs[2], gs[3]), nil
}

// AdaptiveAvgPool2dBackward is the method form (receiver self).
func (x *Tensor[T]) AdaptiveAvgPool2dBackward(grad *Tensor[T]) (*Tensor[T], error) {
	return AdaptiveAvgPool2dBackward(grad, x)
}

// AdaptiveAvgPool3dBackward is the formula form of
// _adaptive_avg_pool3d_backward.
func AdaptiveAvgPool3dBackward[T DType](grad, self *Tensor[T]) (*Tensor[T], error) {
	gs, src := grad.impl.sizes, self.impl.sizes
	if len(src) != 5 || len(gs) != 5 {
		return nil, fmt.Errorf("%w: adaptive_avg_pool3d_backward expects 5-D grad and self, got %v and %v", ErrShapeMismatch, gs, src)
	}
	return adaptiveAvgPool3dBackward(grad, src, gs[2], gs[3], gs[4]), nil
}

// AdaptiveAvgPool3dBackward is the method form (receiver self).
func (x *Tensor[T]) AdaptiveAvgPool3dBackward(grad *Tensor[T]) (*Tensor[T], error) {
	return AdaptiveAvgPool3dBackward(grad, x)
}

// AdaptiveMaxPool2dBackward is the formula form of
// adaptive_max_pool2d_backward: scatter-add at the indices (explicitly
// passed, aten schema Tensor indices).
func AdaptiveMaxPool2dBackward[T DType](grad, self *Tensor[T], indices *Tensor[int64]) (*Tensor[T], error) {
	return adaptiveMaxPoolBackward(grad, self, indices)
}

// AdaptiveMaxPool2dBackward is the method form (receiver self).
func (x *Tensor[T]) AdaptiveMaxPool2dBackward(grad *Tensor[T], indices *Tensor[int64]) (*Tensor[T], error) {
	return AdaptiveMaxPool2dBackward(grad, x, indices)
}

// AdaptiveMaxPool3dBackward is the formula form of
// adaptive_max_pool3d_backward.
func AdaptiveMaxPool3dBackward[T DType](grad, self *Tensor[T], indices *Tensor[int64]) (*Tensor[T], error) {
	return adaptiveMaxPoolBackward(grad, self, indices)
}

// AdaptiveMaxPool3dBackward is the method form (receiver self).
func (x *Tensor[T]) AdaptiveMaxPool3dBackward(grad *Tensor[T], indices *Tensor[int64]) (*Tensor[T], error) {
	return AdaptiveMaxPool3dBackward(grad, x, indices)
}

// adaptiveMaxPoolBackward shares the indices scatter of both adaptive max
// ranks (indices per-plane flat, first-seen ties).
func adaptiveMaxPoolBackward[T DType](grad, self *Tensor[T], indices *Tensor[int64]) (*Tensor[T], error) {
	if !shapeEq(grad.impl.sizes, indices.impl.sizes) {
		return nil, fmt.Errorf("%w: adaptive_max_pool_backward grad %v vs indices %v", ErrShapeMismatch, grad.impl.sizes, indices.impl.sizes)
	}
	src := self.impl.sizes
	arg := make([]int, indices.impl.numel)
	for i, v := range indices.impl.data {
		arg[i] = int(v)
	}
	return scatterPoolGrad(arg, src, grad), nil
}

// graphGrad replays fn under NoGrad on contiguous clones of inputs and
// returns the gradients at positions idx of the cloned input list (a graph
// built by the existing forward ops). Contiguous copies keep convND's
// backward gw/gx packing (storage-order round trip) consistent for permute
// views: the layout mismatch is bypassed, values unchanged.
func graphGrad[T DType](fn func(ins []*Tensor[T]) (*Tensor[T], error), ins []*Tensor[T], seed *Tensor[T], want []int) ([]*Tensor[T], error) {
	clones := make([]*Tensor[T], len(ins))
	for i, in := range ins {
		c, err := tensorFrom(append([]T(nil), in.Contiguous().Data()...), in.impl.sizes)
		if err != nil {
			return nil, err
		}
		if err := c.SetRequiresGrad(true); err != nil {
			return nil, err
		}
		clones[i] = c
	}
	out, err := fn(clones)
	if err != nil {
		return nil, err
	}
	if err := out.Backward(seed); err != nil {
		return nil, err
	}
	gots := make([]*Tensor[T], 0, len(want))
	for _, i := range want {
		gots = append(gots, clones[i].Grad())
	}
	return gots, nil
}

// insertDim re-inserts a size-1 batch dim at position dim into the dropped
// dim sizes (the per-batch row shape of graphGradPerBatch).
func insertDim(sizes []int, dim int) []int {
	out := make([]int, 0, len(sizes)+1)
	out = append(out, sizes[:dim]...)
	out = append(out, 1)
	return append(out, sizes[dim:]...)
}

// batchSlice extracts the logical bI-th plane along dim 1 of a row-major
// contiguous tensor ([T,B,C] conv_tbc layouts) as a flat [T,C] row.
func batchSlice[T DType](t *Tensor[T], bI int) []T {
	B, C := t.impl.sizes[1], t.impl.sizes[2]
	Tn := t.impl.numel / (B * C)
	row := make([]T, 0, Tn*C)
	for ti := range Tn {
		base := ti*B*C + bI*C
		row = append(row, t.impl.data[base:base+C]...)
	}
	return row
}

// graphGradPerBatch decomposes a conv backward along the batch dim: convND's
// backward gg collection reinterprets the seed [n,oc,pp] flat slice as
// [oc,n·pp], which is only batch-consistent when n==1 (pre-existing conv_funcs
// limitation, verified by FD). Running the graph once per batch slice with a
// single-row seed and summing the input/weight gradients reproduces torch
// convolution_backward bit-exactly for every n.
func graphGradPerBatch[T DType](fn func(ins []*Tensor[T]) (*Tensor[T], error), ins []*Tensor[T], seed *Tensor[T], batchDim int, want []int) ([]*Tensor[T], error) {
	n := seed.impl.sizes[batchDim]
	clones := make([]*Tensor[T], len(ins))
	for i, in := range ins {
		c, err := tensorFrom(append([]T(nil), in.Contiguous().Data()...), in.impl.sizes)
		if err != nil {
			return nil, err
		}
		if err := c.SetRequiresGrad(true); err != nil {
			return nil, err
		}
		clones[i] = c
	}
	var fullGrad *Tensor[T]
	rowGrads := make(map[int]*Tensor[T])
	gd := seed.impl.data
	perRow := seed.impl.numel / n
	for bI := range n {
		var seedRow []T
		if batchDim == 0 {
			seedRow = append([]T(nil), gd[bI*perRow:(bI+1)*perRow]...)
		} else {
			seedRow = batchSlice(seed, bI)
		}
		seedSizes := dropDim(seed.impl.sizes, batchDim)
		seedSizes = insertDim(seedSizes, batchDim)
		rowSeed, err := tensorFrom(seedRow, seedSizes)
		if err != nil {
			return nil, err
		}
		rowClones := make([]*Tensor[T], len(clones))
		for i, c := range clones {
			if i == 0 && c.impl.sizes[batchDim] == n {
				// input tensor: slice its batch row along batchDim. The contiguous
				// clone is row-major; for conv batchDim 0 is the outermost plane
				// (flat slice); for conv_tbc dim 1 gather each row logically.
				plane := c.impl.numel / n
				var row []T
				if batchDim == 0 {
					row = append([]T(nil), c.impl.data[bI*plane:(bI+1)*plane]...)
				} else {
					// [T,B,C]: row gathers x[t][bI][c] per (t,c)
					Cdim := c.impl.sizes[len(c.impl.sizes)-1]
					Tdim := plane / Cdim
					row = make([]T, 0, plane)
					for t := range Tdim {
						base := t*n*Cdim + bI*Cdim
						row = append(row, c.impl.data[base:base+Cdim]...)
					}
				}
				rowSizes := dropDim(c.impl.sizes, batchDim)
				rowSizes = insertDim(rowSizes, batchDim)
				rc, err := tensorFrom(row, rowSizes)
				if err != nil {
					return nil, err
				}
				if err := rc.SetRequiresGrad(true); err != nil {
					return nil, err
				}
				rowClones[i] = rc
				continue
			}
			// fresh leaf per row: reusing one weight/bias clone across rows
			// corrupts the conv graphs' saved tensors
			if i > 0 {
				fc, ferr := tensorFrom(append([]T(nil), c.Contiguous().Data()...), c.impl.sizes)
				if ferr != nil {
					return nil, ferr
				}
				if ferr := fc.SetRequiresGrad(true); ferr != nil {
					return nil, ferr
				}
				rowClones[i] = fc
				continue
			}
			rowClones[i] = c
		}
		out, err := fn(rowClones)
		if err != nil {
			return nil, err
		}
		if err := out.Backward(rowSeed); err != nil {
			return nil, err
		}
		for k, i := range want {
			gr := rowClones[i].Grad()
			if gr == nil {
				continue
			}
			if i == 0 {
				// scatter the row grad into slot 0's full grad at the batch
				// offset (batch rows are independent for conv/conv_tbc)
				if fullGrad == nil {
					fg, terr := tensorFrom(make([]T, clones[i].impl.numel), clones[i].impl.sizes)
					if terr != nil {
						return nil, terr
					}
					fullGrad = fg
				}
				fd := gr.Contiguous().Data()
				var rowOff int
				if batchDim == 0 {
					rowOff = bI * (clones[i].impl.numel / n)
				} else {
					Cdim := clones[i].impl.sizes[len(clones[i].impl.sizes)-1]
					Tdim := clones[i].impl.numel / (n * Cdim)
					for t := range Tdim {
						base := t*n*Cdim + bI*Cdim
						copy(fullGrad.impl.data[base:base+Cdim], fd[t*Cdim:(t+1)*Cdim])
					}
					rowOff = -1 // already scattered
				}
				if rowOff >= 0 {
					copy(fullGrad.impl.data[rowOff:rowOff+len(fd)], fd)
				}
			} else {
				// weight/bias grads accumulate over batch rows
				if rowGrads[k] == nil {
					rowGrads[k] = gr
					continue
				}
				s, aerr := binaryOp(nil, rowGrads[k], gr, arith[T]().add)
				if aerr != nil {
					return nil, aerr
				}
				rowGrads[k] = s
			}
		}
	}
	gots := make([]*Tensor[T], len(want))
	for k := range want {
		if k == 0 {
			gots[k] = fullGrad
			continue
		}
		gots[k] = rowGrads[k]
	}
	return gots, nil
}

// ConvolutionBackward is the formula form of aten::convolution_backward:
// returns (gradInput, gradWeight, gradBias, error); outputMask[k] gates the
// three directions — a false slot returns nil. biasSizes is accepted and
// validated (nil means no bias gradient requested structurally; torch uses
// it only to shape gradBias). strided transposed convolutions route through
// the ConvTranspose kernels; plain convolutions through convND's im2col
// graph (torch-pinned numerics via the forward ops' own backward).
func ConvolutionBackward[T DType](grad, self, weight *Tensor[T], biasSizes []int, stride, padding, dilation []int, transposed bool, outputPadding []int, groups int, outputMask [3]bool) (*Tensor[T], *Tensor[T], *Tensor[T], error) {
	rank := len(self.impl.sizes) - 2
	if rank < 1 || rank > 3 {
		return nil, nil, nil, fmt.Errorf("%w: convolution_backward expects rank 3..5 input, got %v", ErrShapeMismatch, self.impl.sizes)
	}
	if biasSizes != nil && !shapeEq(biasSizes, []int{weight.impl.sizes[0]}) {
		return nil, nil, nil, fmt.Errorf("%w: convolution_backward bias_sizes %v vs weight %v", ErrShapeMismatch, biasSizes, weight.impl.sizes)
	}
	ins := []*Tensor[T]{self, weight}
	var seed *Tensor[T] = grad
	var gots []*Tensor[T]
	var err error
	switch {
	case transposed && rank == 1:
		s, p, d := stride[0], padding[0], dilation[0]
		gots, err = graphGradPerBatch(func(is []*Tensor[T]) (*Tensor[T], error) {
			return ConvTranspose1d(is[0], is[1], nil, s, p, d, outputPadding[0], groups)
		}, ins, seed, 0, []int{0, 1})
	case transposed && rank == 2:
		gots, err = graphGradPerBatch(func(is []*Tensor[T]) (*Tensor[T], error) {
			return ConvTranspose2d(is[0], is[1], nil, stride, padding, outputPadding, dilation, groups)
		}, ins, seed, 0, []int{0, 1})
	case transposed && rank == 3:
		gots, err = graphGradPerBatch(func(is []*Tensor[T]) (*Tensor[T], error) {
			return ConvTranspose3d(is[0], is[1], nil, stride, padding, outputPadding, dilation, groups)
		}, ins, seed, 0, []int{0, 1})
	case rank == 1:
		gots, err = graphGradPerBatch(func(is []*Tensor[T]) (*Tensor[T], error) {
			return Conv1d(is[0], is[1], nil, stride[0], padding[0], dilation[0], groups)
		}, ins, seed, 0, []int{0, 1})
	case rank == 2:
		gots, err = graphGradPerBatch(func(is []*Tensor[T]) (*Tensor[T], error) {
			return Conv2d(is[0], is[1], nil, stride, padding, dilation, groups)
		}, ins, seed, 0, []int{0, 1})
	default:
		gots, err = graphGradPerBatch(func(is []*Tensor[T]) (*Tensor[T], error) {
			return Conv3d(is[0], is[1], nil, stride, padding, dilation, groups)
		}, ins, seed, 0, []int{0, 1})
	}
	if err != nil {
		return nil, nil, nil, err
	}
	gx, gw := gots[0], gots[1]
	if !outputMask[0] {
		gx = nil
	}
	if !outputMask[1] {
		gw = nil
	}
	var gb *Tensor[T]
	if outputMask[2] {
		gb, err = convBiasGrad(grad, biasSizes)
		if err != nil {
			return nil, nil, nil, err
		}
	}
	return gx, gw, gb, nil
}

// ConvolutionBackward is the method form (receiver self).
func (x *Tensor[T]) ConvolutionBackward(grad, weight *Tensor[T], biasSizes []int, stride, padding, dilation []int, transposed bool, outputPadding []int, groups int, outputMask [3]bool) (*Tensor[T], *Tensor[T], *Tensor[T], error) {
	return ConvolutionBackward(grad, x, weight, biasSizes, stride, padding, dilation, transposed, outputPadding, groups, outputMask)
}

// convBiasGrad sums grad over batch and spatial dims into [oc] (the bias
// gradient of any convolution). grad is contiguous [N, OC, spatial...].
func convBiasGrad[T DType](grad *Tensor[T], biasSizes []int) (*Tensor[T], error) {
	if biasSizes == nil {
		return nil, nil
	}
	gd := grad.contiguousInto().impl.data
	gs := grad.impl.sizes
	oc, per := gs[1], product(gs)/gs[1]
	gb := make([]T, oc)
	add := arith[T]().add
	for i, v := range gd {
		gb[(i/per)%oc] = add(gb[(i/per)%oc], v)
	}
	return tensorFrom(gb, biasSizes)
}

// ConvTBCBackward is the formula form of aten::conv_tbc_backward: three-way
// gradients of the time-major [T,B,C] convolution via the ConvTBC graph
// (== Conv1d backward under the pinned permute mapping).
func ConvTBCBackward[T DType](grad, self, weight, bias *Tensor[T], padding int) (*Tensor[T], *Tensor[T], *Tensor[T], error) {
	if bias == nil {
		return nil, nil, nil, fmt.Errorf("%w: conv_tbc_backward requires bias (aten schema takes a defined Tensor)", ErrShapeMismatch)
	}
	ins := []*Tensor[T]{self, weight, bias}
	gots, err := graphGradPerBatch(func(is []*Tensor[T]) (*Tensor[T], error) {
		return ConvTBC(is[0], is[1], is[2], padding)
	}, ins, grad, 1, []int{0, 1, 2})
	if err != nil {
		return nil, nil, nil, err
	}
	return gots[0], gots[1], gots[2], nil
}

// ConvTBCBackward is the method form (receiver self).
func (x *Tensor[T]) ConvTBCBackward(grad, weight, bias *Tensor[T], padding int) (*Tensor[T], *Tensor[T], *Tensor[T], error) {
	return ConvTBCBackward(grad, x, weight, bias, padding)
}

// UpsampleNearest1dBackward is the formula form of
// upsample_nearest1d_backward: nearest-neighbor scatter-add (index map
// floor(dst·in/out), torch nearest_idx rule with the same-size fast path).
func UpsampleNearest1dBackward[T DType](grad, self *Tensor[T], outputSize []int, scales []float64) (*Tensor[T], error) {
	return nearestBackward(grad, self, outputSize, scales, false, "upsample_nearest1d_backward")
}

// UpsampleNearest1dBackward is the method form (receiver self).
func (x *Tensor[T]) UpsampleNearest1dBackward(grad *Tensor[T], outputSize []int, scales []float64) (*Tensor[T], error) {
	return UpsampleNearest1dBackward(grad, x, outputSize, scales)
}

// UpsampleNearest2dBackward is the formula form of
// upsample_nearest2d_backward.
func UpsampleNearest2dBackward[T DType](grad, self *Tensor[T], outputSize []int, scalesH, scalesW []float64) (*Tensor[T], error) {
	return nearestBackward2(grad, self, outputSize, scalesH, scalesW, false, "upsample_nearest2d_backward")
}

// UpsampleNearest2dBackward is the method form (receiver self).
func (x *Tensor[T]) UpsampleNearest2dBackward(grad *Tensor[T], outputSize []int, scalesH, scalesW []float64) (*Tensor[T], error) {
	return UpsampleNearest2dBackward(grad, x, outputSize, scalesH, scalesW)
}

// UpsampleNearest3dBackward is the formula form of
// upsample_nearest3d_backward.
func UpsampleNearest3dBackward[T DType](grad, self *Tensor[T], outputSize []int, scalesD, scalesH, scalesW []float64) (*Tensor[T], error) {
	return nearestBackward3(grad, self, outputSize, scalesD, scalesH, scalesW, false, "upsample_nearest3d_backward")
}

// UpsampleNearest3dBackward is the method form (receiver self).
func (x *Tensor[T]) UpsampleNearest3dBackward(grad *Tensor[T], outputSize []int, scalesD, scalesH, scalesW []float64) (*Tensor[T], error) {
	return UpsampleNearest3dBackward(grad, x, outputSize, scalesD, scalesH, scalesW)
}

// UpsampleNearestExact1dBackward is the formula form of
// _upsample_nearest_exact1d_backward: index map floor((dst+0.5)·in/out)
// (nearest_exact_idx), pinned against torch probes.
func UpsampleNearestExact1dBackward[T DType](grad, self *Tensor[T], outputSize []int, scales []float64) (*Tensor[T], error) {
	return nearestBackward(grad, self, outputSize, scales, true, "_upsample_nearest_exact1d_backward")
}

// UpsampleNearestExact1dBackward is the method form (receiver self).
func (x *Tensor[T]) UpsampleNearestExact1dBackward(grad *Tensor[T], outputSize []int, scales []float64) (*Tensor[T], error) {
	return UpsampleNearestExact1dBackward(grad, x, outputSize, scales)
}

// UpsampleNearestExact2dBackward is the formula form of
// _upsample_nearest_exact2d_backward.
func UpsampleNearestExact2dBackward[T DType](grad, self *Tensor[T], outputSize []int, scalesH, scalesW []float64) (*Tensor[T], error) {
	return nearestBackward2(grad, self, outputSize, scalesH, scalesW, true, "_upsample_nearest_exact2d_backward")
}

// UpsampleNearestExact2dBackward is the method form (receiver self).
func (x *Tensor[T]) UpsampleNearestExact2dBackward(grad *Tensor[T], outputSize []int, scalesH, scalesW []float64) (*Tensor[T], error) {
	return UpsampleNearestExact2dBackward(grad, x, outputSize, scalesH, scalesW)
}

// UpsampleNearestExact3dBackward is the formula form of
// _upsample_nearest_exact3d_backward.
func UpsampleNearestExact3dBackward[T DType](grad, self *Tensor[T], outputSize []int, scalesD, scalesH, scalesW []float64) (*Tensor[T], error) {
	return nearestBackward3(grad, self, outputSize, scalesD, scalesH, scalesW, true, "_upsample_nearest_exact3d_backward")
}

// UpsampleNearestExact3dBackward is the method form (receiver self).
func (x *Tensor[T]) UpsampleNearestExact3dBackward(grad *Tensor[T], outputSize []int, scalesD, scalesH, scalesW []float64) (*Tensor[T], error) {
	return UpsampleNearestExact3dBackward(grad, x, outputSize, scalesD, scalesH, scalesW)
}

// nearestIndexMap returns the source index table for one axis, honoring the
// torch same-size / power-of-two fast paths (nearest_idx semantics).
func nearestIndexMap(in, out int, exact bool) []int {
	if !exact {
		if out == in {
			m := make([]int, out)
			for i := range m {
				m[i] = i
			}
			return m
		}
		if out == 2*in {
			m := make([]int, out)
			for i := range m {
				m[i] = i >> 1
			}
			return m
		}
		return nearestMaps(in, out)
	}
	return nearestExactMaps(in, out)
}

// nearestBackward checks shapes and scatters grad along one spatial axis.
func nearestBackward[T DType](grad, self *Tensor[T], outputSize []int, scales []float64, exact bool, name string) (*Tensor[T], error) {
	if len(outputSize) == 0 {
		if len(scales) == 0 {
			return nil, fmt.Errorf("%w: %s needs output_size or scales", ErrShapeMismatch, name)
		}
		o, err := resolveVecSizes(self.impl.sizes[2:], scales)
		if err != nil {
			return nil, err
		}
		outputSize = o
	}
	src := self.impl.sizes
	gs := grad.impl.sizes
	if len(src) != 3 || len(gs) != 3 || gs[2] != outputSize[0] {
		return nil, fmt.Errorf("%w: %s grad %v self %v out %v", ErrShapeMismatch, name, gs, src, outputSize)
	}
	m := nearestIndexMap(src[2], outputSize[0], exact)
	return scatterNearest1d(grad, m, src, outputSize[0]), nil
}

// nearestBackward2 scatters grad along two spatial axes.
func nearestBackward2[T DType](grad, self *Tensor[T], outputSize []int, scalesH, scalesW []float64, exact bool, name string) (*Tensor[T], error) {
	if len(outputSize) == 0 && (len(scalesH) == 0 || len(scalesW) == 0) {
		return nil, fmt.Errorf("%w: %s needs output_size or scales", ErrShapeMismatch, name)
	}
	if len(outputSize) == 0 {
		o, err := resolveVecSizes(self.impl.sizes[2:], append(append([]float64(nil), scalesH...), scalesW...))
		if err != nil {
			return nil, err
		}
		outputSize = o
	}
	src := self.impl.sizes
	gs := grad.impl.sizes
	if len(src) != 4 || len(gs) != 4 || gs[2] != outputSize[0] || gs[3] != outputSize[1] {
		return nil, fmt.Errorf("%w: %s grad %v self %v out %v", ErrShapeMismatch, name, gs, src, outputSize)
	}
	hm := nearestIndexMap(src[2], outputSize[0], exact)
	wm := nearestIndexMap(src[3], outputSize[1], exact)
	return scatterNearest2d(grad, hm, wm, src, outputSize[0], outputSize[1]), nil
}

// nearestBackward3 scatters grad along three spatial axes.
func nearestBackward3[T DType](grad, self *Tensor[T], outputSize []int, scalesD, scalesH, scalesW []float64, exact bool, name string) (*Tensor[T], error) {
	if len(outputSize) == 0 && (len(scalesD) == 0 || len(scalesH) == 0 || len(scalesW) == 0) {
		return nil, fmt.Errorf("%w: %s needs output_size or scales", ErrShapeMismatch, name)
	}
	if len(outputSize) == 0 {
		o, err := resolveVecSizes(self.impl.sizes[2:], append(append(append([]float64(nil), scalesD...), scalesH...), scalesW...))
		if err != nil {
			return nil, err
		}
		outputSize = o
	}
	src := self.impl.sizes
	gs := grad.impl.sizes
	if len(src) != 5 || len(gs) != 5 || gs[2] != outputSize[0] || gs[3] != outputSize[1] || gs[4] != outputSize[2] {
		return nil, fmt.Errorf("%w: %s grad %v self %v out %v", ErrShapeMismatch, name, gs, src, outputSize)
	}
	dm := nearestIndexMap(src[2], outputSize[0], exact)
	hm := nearestIndexMap(src[3], outputSize[1], exact)
	wm := nearestIndexMap(src[4], outputSize[2], exact)
	return scatterNearest3d(grad, dm, hm, wm, src, outputSize[0], outputSize[1], outputSize[2]), nil
}

// scatterNearest1d scatter-adds grad onto its source positions [N,C,L].
func scatterNearest1d[T DType](grad *Tensor[T], m []int, src []int, outL int) *Tensor[T] {
	gg := grad.contiguousInto().impl.data
	add := arith[T]().add
	data := make([]T, product(src))
	on := 0
	for ni := range src[0] {
		for ci := range src[1] {
			base := (ni*src[1] + ci) * src[2]
			for ol := range outL {
				data[base+m[ol]] = add(data[base+m[ol]], gg[on])
				on++
			}
		}
	}
	out := &Tensor[T]{impl: &tensorImpl[T]{data: data}}
	_ = out.impl.setSizesAndStrides(src, nil)
	return out
}

// scatterNearest2d scatter-adds grad onto its source positions [N,C,H,W].
func scatterNearest2d[T DType](grad *Tensor[T], hm, wm []int, src []int, oH, oW int) *Tensor[T] {
	gg := grad.contiguousInto().impl.data
	add := arith[T]().add
	data := make([]T, product(src))
	on := 0
	for ni := range src[0] {
		for ci := range src[1] {
			for oh := range oH {
				dst := ((ni*src[1]+ci)*src[2] + hm[oh]) * src[3]
				for ow := range oW {
					data[dst+wm[ow]] = add(data[dst+wm[ow]], gg[on])
					on++
				}
			}
		}
	}
	out := &Tensor[T]{impl: &tensorImpl[T]{data: data}}
	_ = out.impl.setSizesAndStrides(src, nil)
	return out
}

// aaBackwardTable is the ATen antialiased-resize weight table for one axis
// (HelperInterpBase::_compute_indices_min_size_weights_aa): center =
// scale·(i+0.5) with scale = in/out; support = radius·max(scale, 1);
// xmin = max(int(center−support+0.5), 0); xsize = min(int(center+support+
// 0.5), in) − xmin; weight_j = kernel((j+xmin−center+0.5)·invscale) with
// invscale = 1/scale when scale ≥ 1 else 1, normalized by the row sum.
// keys-cubic uses a = −0.5 (PIL compatibility) — NOT the forward bicubic's
// a = −0.75; probed against torch 2.12.1 bilinear/bicubic AA pins.
func aaBackwardTable(in, out int, radius float64, kernel func(float64) float64) (xmin []int, w [][]float64) {
	scale := float64(in) / float64(out)
	support := radius * max(scale, 1.0)
	invscale := 1.0
	if scale >= 1.0 {
		invscale = 1.0 / scale
	}
	xmin = make([]int, out)
	w = make([][]float64, out)
	for i := range out {
		center := scale * (float64(i) + 0.5)
		xmin[i] = max(int(center-support+0.5), 0)
		xsize := min(int(center+support+0.5), in) - xmin[i]
		xsize = min(max(xsize, 0), int(math.Ceil(support))*2+1)
		ws := make([]float64, 0, xsize)
		sum := 0.0
		for j := range xsize {
			v := kernel((float64(j+xmin[i]) - center + 0.5) * invscale)
			ws = append(ws, v)
			sum += v
		}
		if sum != 0 {
			for k := range ws {
				ws[k] /= sum
			}
		}
		w[i] = ws
	}
	return xmin, w
}

// UpsampleBilinear2dAABackward is the formula form of
// _upsample_bilinear2d_aa_backward: triangle-kernel ATen window tables
// (per-axis normalized), scatter-add (cpu_upsample_genNd_backward_aa).
func UpsampleBilinear2dAABackward[T DType](grad, self *Tensor[T], outputSize []int, alignCorners bool, scalesH, scalesW []float64) (*Tensor[T], error) {
	return aaBackward2d(grad, self, outputSize, alignCorners, scalesH, scalesW, 1, triKernel, "_upsample_bilinear2d_aa_backward")
}

// UpsampleBilinear2dAABackward is the method form (receiver self).
func (x *Tensor[T]) UpsampleBilinear2dAABackward(grad *Tensor[T], outputSize []int, alignCorners bool, scalesH, scalesW []float64) (*Tensor[T], error) {
	return UpsampleBilinear2dAABackward(grad, x, outputSize, alignCorners, scalesH, scalesW)
}

// keysCubicKernel is the keys cubic convolution with a = −0.5 (the AA
// bicubic filter; distinct from the forward bicubic's cubicConv kernels).
func keysCubicKernel(t float64) float64 {
	const a = -0.5
	t = math.Abs(t)
	if t < 1 {
		return cubicConv1(t, a)
	}
	if t < 2 {
		return cubicConv2(t, a)
	}
	return 0
}

// UpsampleBicubic2dAABackward is the formula form of
// _upsample_bicubic2d_aa_backward: keys-cubic (a = −0.5) ATen window tables,
// per-axis normalized, scatter-add. Torch pins: bilinear/bicubic AA
// backward tables reproduced bit-exact (backward_pool_test.go).
func UpsampleBicubic2dAABackward[T DType](grad, self *Tensor[T], outputSize []int, alignCorners bool, scalesH, scalesW []float64) (*Tensor[T], error) {
	return aaBackward2d(grad, self, outputSize, alignCorners, scalesH, scalesW, 2, keysCubicKernel, "_upsample_bicubic2d_aa_backward")
}

// UpsampleBicubic2dAABackward is the method form (receiver self).
func (x *Tensor[T]) UpsampleBicubic2dAABackward(grad *Tensor[T], outputSize []int, alignCorners bool, scalesH, scalesW []float64) (*Tensor[T], error) {
	return UpsampleBicubic2dAABackward(grad, x, outputSize, alignCorners, scalesH, scalesW)
}

// aaBackward2d is the shared antialiased 2D backward: validate shapes, build
// ATen window tables per axis, scatter-add grad·wy·wx onto the input cells.
// alignCorners must be false (torch AA ops only support the half-pixel map).
func aaBackward2d[T DType](grad, self *Tensor[T], outputSize []int, alignCorners bool, scalesH, scalesW []float64, radius float64, kernel func(float64) float64, name string) (*Tensor[T], error) {
	if alignCorners {
		return nil, fmt.Errorf("%w: %s supports align_corners=False only (torch AA ops)", ErrDimInvalid, name)
	}
	src := self.impl.sizes
	gs := grad.impl.sizes
	if len(src) != 4 || len(gs) != 4 {
		return nil, fmt.Errorf("%w: %s expects 4-D grad and self, got %v and %v", ErrShapeMismatch, name, gs, src)
	}
	if len(outputSize) == 0 {
		if len(scalesH) == 0 || len(scalesW) == 0 {
			return nil, fmt.Errorf("%w: %s needs output_size or scales", ErrShapeMismatch, name)
		}
		o, err := resolveVecSizes(src[2:], append(append([]float64(nil), scalesH...), scalesW...))
		if err != nil {
			return nil, err
		}
		outputSize = o
	}
	oH, oW := outputSize[0], outputSize[1]
	if gs[2] != oH || gs[3] != oW {
		return nil, fmt.Errorf("%w: %s grad %v for output %v", ErrShapeMismatch, name, gs, []int{src[0], src[1], oH, oW})
	}
	hXmin, hW := aaBackwardTable(src[2], oH, radius, kernel)
	wXmin, wW := aaBackwardTable(src[3], oW, radius, kernel)
	gg := grad.contiguousInto().impl.data
	add := arith[T]().add
	data := make([]T, product(src))
	on := 0
	for ni := range src[0] {
		for ci := range src[1] {
			for oh := range oH {
				for ow := range oW {
					gv := gg[on]
					on++
					for y, k := 0, hXmin[oh]; y < len(hW[oh]); y, k = y+1, k+1 {
						wy := hW[oh][y]
						for x, m := 0, wXmin[ow]; x < len(wW[ow]); x, m = x+1, m+1 {
							wx := wW[ow][x]
							dst := (ni*src[1]+ci)*src[2]*src[3] + k*src[3] + m
							data[dst] = add(data[dst], scaleFloat(gv, wy*wx))
						}
					}
				}
			}
		}
	}
	out := &Tensor[T]{impl: &tensorImpl[T]{data: data}}
	_ = out.impl.setSizesAndStrides(src, nil)
	return out, nil
}

// UpsampleInterArea2dBackward is the formula form of
// _upsample_inter_area2d_backward: area interpolation backward == adaptive
// average pooling backward (floor start, ceil end regions). torch has no
// explicit aten op; F.interpolate(mode="area") autograd matches
// _adaptive_avg_pool2d_backward.
func UpsampleInterArea2dBackward[T DType](grad, self *Tensor[T], outputSize ...int) (*Tensor[T], error) {
	return AdaptiveAvgPool2dBackward(grad, self)
}

// UpsampleInterArea2dBackward is the method form (receiver self).
func (x *Tensor[T]) UpsampleInterArea2dBackward(grad *Tensor[T], outputSize ...int) (*Tensor[T], error) {
	return UpsampleInterArea2dBackward(grad, x, outputSize...)
}

// GridSampler2dBackward is the formula form of grid_sampler_2d_backward:
// both directions (gradInput, gradGrid) via the GridSample graph's analytic
// backward (torch-pinned corner semantics, output_mask [2]bool).
func GridSampler2dBackward[T DType](grad, self, grid *Tensor[T], interpolationMode int, paddingMode int, alignCorners bool, outputMask [2]bool) (*Tensor[T], *Tensor[T], error) {
	pm, err := gridPaddingMode(paddingMode)
	if err != nil {
		return nil, nil, err
	}
	if interpolationMode != 0 {
		return nil, nil, fmt.Errorf("%w: grid_sampler_2d_backward interpolation_mode %d (bilinear only supported)", ErrDimInvalid, interpolationMode)
	}
	gots, err := graphGrad(func(is []*Tensor[T]) (*Tensor[T], error) {
		return GridSample(is[0], is[1], pm, alignCorners)
	}, []*Tensor[T]{self, grid}, grad, []int{0, 1})
	if err != nil {
		return nil, nil, err
	}
	gx, gg := gots[0], gots[1]
	if !outputMask[0] {
		gx = nil
	}
	if !outputMask[1] {
		gg = nil
	}
	return gx, gg, nil
}

// GridSampler2dBackward is the method form (receiver self).
func (x *Tensor[T]) GridSampler2dBackward(grad, grid *Tensor[T], interpolationMode, paddingMode int, alignCorners bool, outputMask [2]bool) (*Tensor[T], *Tensor[T], error) {
	return GridSampler2dBackward(grad, x, grid, interpolationMode, paddingMode, alignCorners, outputMask)
}

// GridSampler3dBackward is the formula form of grid_sampler_3d_backward:
// trilinear both-direction gradients via the GridSampler3d graph.
func GridSampler3dBackward[T DType](grad, self, grid *Tensor[T], interpolationMode int, paddingMode int, alignCorners bool, outputMask [2]bool) (*Tensor[T], *Tensor[T], error) {
	pm, err := gridPaddingMode(paddingMode)
	if err != nil {
		return nil, nil, err
	}
	if interpolationMode != 0 {
		return nil, nil, fmt.Errorf("%w: grid_sampler_3d_backward interpolation_mode %d (bilinear only supported)", ErrDimInvalid, interpolationMode)
	}
	gots, err := graphGrad(func(is []*Tensor[T]) (*Tensor[T], error) {
		return GridSampler3d(is[0], is[1], pm, alignCorners)
	}, []*Tensor[T]{self, grid}, grad, []int{0, 1})
	if err != nil {
		return nil, nil, err
	}
	gx, gg := gots[0], gots[1]
	if !outputMask[0] {
		gx = nil
	}
	if !outputMask[1] {
		gg = nil
	}
	return gx, gg, nil
}

// GridSampler3dBackward is the method form (receiver self).
func (x *Tensor[T]) GridSampler3dBackward(grad, grid *Tensor[T], interpolationMode, paddingMode int, alignCorners bool, outputMask [2]bool) (*Tensor[T], *Tensor[T], error) {
	return GridSampler3dBackward(grad, x, grid, interpolationMode, paddingMode, alignCorners, outputMask)
}

// gridPaddingMode maps the aten int padding_mode to the gotorch mode string
// (0 zeros, 1 border, 2 reflection).
func gridPaddingMode(paddingMode int) (string, error) {
	switch paddingMode {
	case 0:
		return "zeros", nil
	case 1:
		return "border", nil
	case 2:
		return "reflection", nil
	default:
		return "", fmt.Errorf("%w: grid_sampler padding_mode %d", ErrDimInvalid, paddingMode)
	}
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
