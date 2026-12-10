package gotorch

import "fmt"

// ---------------------------------------------------------------------------
// index / scatter / select 族
// ---------------------------------------------------------------------------

// GatherBackward scatter-adds grad back to x at the gather positions
// (aten::gather_backward；sparseGrad=true 走 embedding_dense 散射——indices
// 收敛为 [N] 后复用 EmbeddingDenseBackward；非 d 维 size-1 广播不合法时报
// gather 前向同款错).
func GatherBackward[T DType](grad, self *Tensor[T], dim int, index *Tensor[int64], sparseGrad bool) (*Tensor[T], error) {
	n := len(self.Impl.Sizes)
	d := normDim(dim, n)
	if d < 0 {
		return nil, fmt.Errorf("%w: gather_backward dim %d of rank %d", ErrDimInvalid, dim, n)
	}
	if len(index.Impl.Sizes) != n {
		return nil, fmt.Errorf("%w: gather_backward index rank %d for self rank %d", ErrShapeMismatch, len(index.Impl.Sizes), n)
	}
	size := self.Impl.Sizes[d]
	for _, v := range indexInts(index) {
		if v < 0 || int(v) >= size {
			return nil, fmt.Errorf("%w: gather_backward index %d out of range %d", ErrDimInvalid, v, size)
		}
	}
	if !shapeEq(grad.Impl.Sizes, index.Impl.Sizes) {
		return nil, fmt.Errorf("%w: gather_backward grad %v vs index %v", ErrShapeMismatch, grad.Impl.Sizes, index.Impl.Sizes)
	}
	if sparseGrad {
		// torch 稀疏形态 = COO(indices=展开坐标, values=grad)；to_dense 等
		// 价于把 grad 值散射到 self 的扁平坐标（dup 求和）——本仓无稀疏存储，
		// 落密集散射（报告 N/A SPARSE 存储档，稠密值同 COO.to_dense）。
		entry, _ := gatherSparseRows(index, self.Impl.Sizes, d)
		gc := grad.ContiguousInto().Impl.Data
		data := make([]T, self.Impl.Numel)
		add := arith[T]().add
		for f, pos := range entry {
			data[pos] = add(data[pos], gc[f])
		}
		return &Tensor[T]{Impl: contigImpl(data, self.Impl.Sizes)}, nil
	}
	return gatherBackward(grad, d, indexInts(index), self.Impl.Sizes, index.Impl.Sizes), nil
}

// GatherBackward is the method form of GatherBackward (receiver self).
func (x *Tensor[T]) GatherBackward(grad *Tensor[T], dim int, index *Tensor[int64], sparseGrad bool) (*Tensor[T], error) {
	return GatherBackward(grad, x, dim, index, sparseGrad)
}

// gatherSparseRows reduces the [·.., L] gather index over all non-d dims into
// flat row ids (broadcast row-major order) for the sparse path.
func gatherSparseRows(index *Tensor[int64], selfSizes []int, d int) ([]int64, int) {
	n := len(selfSizes)
	rows := index.Impl.Numel
	dim := selfSizes[d]
	iv := indexInts(index)
	// stride over d in element units of self, one entry per index element
	entry := make([]int64, rows)
	idx := make([]int, n)
	sizes := index.Impl.Sizes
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
	if len(index.Impl.Sizes) != 1 {
		return nil, fmt.Errorf("%w: index_select_backward indices rank %d", ErrShapeMismatch, len(index.Impl.Sizes))
	}
	outSizes := append([]int(nil), selfSizes...)
	outSizes[d] = index.Impl.Sizes[0]
	if !shapeEq(grad.Impl.Sizes, outSizes) {
		return nil, fmt.Errorf("%w: index_select_backward grad %v for %v", ErrShapeMismatch, grad.Impl.Sizes, outSizes)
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
	if !shapeEq(gradOutput.Impl.Sizes, outSizes) {
		return nil, fmt.Errorf("%w: select_backward grad %v for %v", ErrShapeMismatch, gradOutput.Impl.Sizes, outSizes)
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
	if !shapeEq(gradOutput.Impl.Sizes, outSizes) {
		return nil, fmt.Errorf("%w: slice_backward grad %v for %v", ErrShapeMismatch, gradOutput.Impl.Sizes, outSizes)
	}
	data := make([]T, product(inputSizes))
	gg := gradOutput.ContiguousInto()
	add := arith[T]().add
	seg := product(inputSizes[d+1:])
	dimLen := inputSizes[d]
	on := 0
	for o := range product(inputSizes[:d]) {
		for k := range win {
			base := o*dimLen*seg + (st+k*step)*seg
			for j := range seg {
				data[base+j] = add(data[base+j], gg.Impl.Data[gg.Impl.Offset+on])
				on++
			}
		}
	}
	out := &Tensor[T]{Impl: contigImpl(data, inputSizes)}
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
	if !shapeEq(gradIn.Impl.Sizes, outSizes) {
		return nil, fmt.Errorf("%w: unfold_backward grad %v for %v", ErrShapeMismatch, gradIn.Impl.Sizes, outSizes)
	}
	gc := gradIn.ContiguousInto()
	gn := n + 1
	add := arith[T]().add
	data := make([]T, product(inputSizes))
	idx := make([]int, gn)
	for v := range gc.IterSeq() {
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
		increment(idx, gc.Impl.Sizes)
	}
	return &Tensor[T]{Impl: contigImpl(data, inputSizes)}, nil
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
	if !shapeEq(gradOutput.Impl.Sizes, outSizes) {
		return nil, fmt.Errorf("%w: diagonal_backward grad %v for %v", ErrShapeMismatch, gradOutput.Impl.Sizes, outSizes)
	}
	data := make([]T, product(inputSizes))
	cs := contigStrides(inputSizes)
	keptSizes := make([]int, len(kept))
	keptStrides := make([]int, len(kept))
	for j, k := range kept {
		keptSizes[j] = inputSizes[k]
		keptStrides[j] = cs[k]
	}
	gg := gradOutput.ContiguousInto()
	diagEnumerate(keptSizes, keptStrides, diagLen, func(base, i, flat int) {
		data[base+(i+rowOff)*cs[d1]+(i+colOff)*cs[d2]] = gg.Impl.Data[gg.Impl.Offset+flat]
	})
	return &Tensor[T]{Impl: contigImpl(data, inputSizes)}, nil
}

// DiagonalBackward is the method form (receiver gradOutput).
func (gradOutput *Tensor[T]) DiagonalBackward(inputSizes []int, offset, dim1, dim2 int) (*Tensor[T], error) {
	return DiagonalBackward(gradOutput, inputSizes, offset, dim1, dim2)
}

// MaskedSelectBackward scatters the variable-length gradient back onto the
// selected positions of input (aten::masked_select_backward；mask 须可广播到
// input——散射位按广播后的 row-major 逻辑顺序).
func MaskedSelectBackward[T DType](grad, input *Tensor[T], mask *Tensor[bool]) (*Tensor[T], error) {
	shape, err := broadcastShapes(mask.Impl.Sizes, input.Impl.Sizes)
	if err != nil {
		return nil, fmt.Errorf("%w: masked_select_backward mask %v for %v", ErrShapeMismatch, mask.Impl.Sizes, input.Impl.Sizes)
	}
	mc := broadcastImpls(shape, mask)
	count := 0
	for _, m := range mc.Data {
		if m {
			count++
		}
	}
	if grad.Impl.Numel != count {
		return nil, fmt.Errorf("%w: masked_select_backward grad %d elements vs %d selected", ErrShapeMismatch, grad.Impl.Numel, count)
	}
	rankT := len(input.Impl.Sizes)
	ts := make([]int, rankT)
	mul := 1
	for j := rankT - 1; j >= 0; j-- {
		ts[j] = mul
		mul *= input.Impl.Sizes[j]
	}
	data := make([]T, input.Impl.Numel)
	gc := grad.ContiguousInto()
	add := arith[T]().add
	idx := make([]int, len(shape))
	sel := 0
	for k := range product(shape) {
		if mc.Data[broadcastIndex(mc, shape, k)] {
			f := 0
			for j, d := range idx {
				if jw := j - (len(shape) - rankT); jw >= 0 && input.Impl.Sizes[jw] != 1 {
					f += d * ts[jw]
				}
			}
			data[f] = add(data[f], gc.Impl.Data[gc.Impl.Offset+sel])
			sel++
		}
		increment(idx, shape)
	}
	return &Tensor[T]{Impl: contigImpl(data, input.Impl.Sizes)}, nil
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
	if product(sizes) != mask.Impl.Numel || gradOutput.Impl.Numel != mask.Impl.Numel {
		return nil, fmt.Errorf("%w: masked_scatter_backward grad %v mask %d sizes %v must all match", ErrShapeMismatch, gradOutput.Impl.Sizes, mask.Impl.Numel, sizes)
	}
	data := make([]T, product(sizes))
	gg := gradOutput.ContiguousInto()
	k := 0
	for i, m := range mask.Impl.Data {
		if m {
			data[k] = gg.Impl.Data[gg.Impl.Offset+i]
			k++
		}
	}
	return &Tensor[T]{Impl: contigImpl(data, sizes)}, nil
}

// MaskedScatterBackward is the method form (receiver gradOutput).
func (gradOutput *Tensor[T]) MaskedScatterBackward(mask *Tensor[bool], sizes []int) (*Tensor[T], error) {
	return MaskedScatterBackward(gradOutput, mask, sizes)
}

// ---------------------------------------------------------------------------
// cum 族
// ---------------------------------------------------------------------------

// CumprodBackward is the explicit cumprod gradient (aten::cumprod_backward)，
// 复用 CumProd 前向链路的 cumprodBackward 内核（无零 O(n) 反向 cumsum 恒等
// 式，含零 O(n²) 余因子——torch 零语义同核）.
func CumprodBackward[T DType](grad, input *Tensor[T], dim int, output *Tensor[T]) (*Tensor[T], error) {
	n := len(input.Impl.Sizes)
	d := normDim(dim, n)
	if d < 0 {
		return nil, fmt.Errorf("%w: cumprod_backward dim %d of rank %d", ErrDimInvalid, dim, n)
	}
	if !shapeEq(grad.Impl.Sizes, input.Impl.Sizes) {
		return nil, fmt.Errorf("%w: cumprod_backward grad %v vs input %v", ErrShapeMismatch, grad.Impl.Sizes, input.Impl.Sizes)
	}
	if !shapeEq(output.Impl.Sizes, input.Impl.Sizes) {
		return nil, fmt.Errorf("%w: cumprod_backward output %v vs input %v", ErrShapeMismatch, output.Impl.Sizes, input.Impl.Sizes)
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
	n := len(input.Impl.Sizes)
	d := normDim(dim, n)
	if d < 0 {
		return nil, fmt.Errorf("%w: cummaxmin_backward dim %d of rank %d", ErrDimInvalid, dim, n)
	}
	if !shapeEq(indices.Impl.Sizes, input.Impl.Sizes) {
		return nil, fmt.Errorf("%w: cummaxmin_backward indices %v vs input %v", ErrShapeMismatch, indices.Impl.Sizes, input.Impl.Sizes)
	}
	return scatterByIndices(grad, indices, input.Impl.Sizes, d), nil
}

// CummaxminBackward is the method form (receiver grad).
func (grad *Tensor[T]) CummaxminBackward(input *Tensor[T], indices *Tensor[int64], dim int) (*Tensor[T], error) {
	return CummaxminBackward(grad, input, indices, dim)
}
