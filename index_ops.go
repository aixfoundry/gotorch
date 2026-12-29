package gotorch

import "fmt"

// indexInts collects an int64 index tensor in row-major logical order.
func IndexInts(t *Tensor[int64]) []int64 {
	out := make([]int64, 0, t.Impl.Numel)
	for v := range t.IterSeq() {
		out = append(out, v)
	}
	return out
}

// IndexSelect gathers slices of x along dim using the 1-D int64 indices
// (aten::index_select). Output shape matches x with dim resized to
// len(indices). Backward scatter-adds g back onto the selected positions, so
// repeated indices accumulate.
func IndexSelect[T DType](x *Tensor[T], dim int, indices *Tensor[int64]) (*Tensor[T], error) {
	n := len(x.Impl.Sizes)
	d := normDim(dim, n)
	if d < 0 {
		return nil, fmt.Errorf("%w: index_select dim %d of rank %d", ErrDimInvalid, dim, n)
	}
	if len(indices.Impl.Sizes) != 1 {
		return nil, fmt.Errorf("%w: index_select indices rank %d", ErrShapeMismatch, len(indices.Impl.Sizes))
	}
	size := x.Impl.Sizes[d]
	for _, iv := range indexInts(indices) {
		if iv < 0 || int(iv) >= size {
			return nil, fmt.Errorf("%w: index_select index %d out of range %d", ErrDimInvalid, iv, size)
		}
	}
	outSizes := append([]int(nil), x.Impl.Sizes...)
	outSizes[d] = indices.Impl.Sizes[0]
	// 驻留 x：设备 gather 内核（fwd gather + 反向确定性 scatter-add）；
	// hook 缺席时回落宿主 round-trip（fwd+bwd 对称，见 gpu/dispatch.go
	// 头注释约定）。
	if x.Impl.Dev != nil {
		if xf, ok := any(x).(*Tensor[float32]); ok {
			if GPUHook != nil && GPUHook.IndexSelect != nil {
				out, handled, err := GPUHook.IndexSelect(xf, d, indices)
				if handled {
					if err != nil {
						return nil, err
					}
					if out != nil {
						return any(out).(*Tensor[T]), nil
					}
				}
			}
			out, err := indexHostRoundTrip(xf, outSizes,
				func(hx *Tensor[float32], os []int) *Tensor[float32] {
					return indexSelectForward(hx, d, indexInts(indices), os)
				},
				func(hg *Tensor[float32]) *Tensor[float32] {
					return indexScatterAdd(hg, d, indexInts(indices), x.Impl.Sizes, outSizes)
				},
				"IndexSelect")
			if err != nil {
				return nil, err
			}
			if out != nil {
				return any(out).(*Tensor[T]), nil
			}
		}
	}
	return record("IndexSelect", []*Tensor[T]{x},
		func() (*Tensor[T], error) { return indexSelectForward(x, d, indexInts(indices), outSizes), nil },
		func(g, _ *Tensor[T]) ([]*Tensor[T], error) {
			return []*Tensor[T]{indexScatterAdd(g, d, indexInts(indices), x.Impl.Sizes, outSizes)}, nil
		},
		// jvp：同 gather 作用于切线（线性，重复索引不累加——直通 gather）。
		func(ins, tans []*Tensor[T], o *Tensor[T]) (*Tensor[T], error) {
			return indexSelectForward(tans[0], d, indexInts(indices), outSizes), nil
		})
}

// IndexSelect is the method form of IndexSelect.
func (x *Tensor[T]) IndexSelect(dim int, indices *Tensor[int64]) (*Tensor[T], error) {
	return IndexSelect(x, dim, indices)
}

// indexHostRoundTrip 索引算子驻留宿主回环（fwd+bwd 对称，见
// gpu/dispatch.go 头注释约定）；hook 不可用返回 (nil, nil) 走原 CPU
// 路径（驻留由 Data 守卫显式报错）。f32 专用。
func indexHostRoundTrip(x *Tensor[float32], outSizes []int,
	fwd func(hx *Tensor[float32], os []int) *Tensor[float32],
	bwd func(hg *Tensor[float32]) *Tensor[float32], op string) (*Tensor[float32], error) {
	if GPUHook == nil || GPUHook.FetchToHost == nil || GPUHook.ResidentFromHost == nil {
		return nil, nil
	}
	hx, err := GPUHook.FetchToHost(x)
	if err != nil {
		return nil, err
	}
	return record(op+"RT", []*Tensor[float32]{x},
		func() (*Tensor[float32], error) {
			up := fwd(hx, outSizes)
			return GPUHook.ResidentFromHost(up)
		},
		func(g *Tensor[float32], _ *Tensor[float32]) ([]*Tensor[float32], error) {
			hg, err := gradToHost(g)
			if err != nil {
				return nil, err
			}
			ga := bwd(hg)
			rf, err := GPUHook.ResidentFromHost(ga)
			if err != nil {
				return nil, err
			}
			return []*Tensor[float32]{rf}, nil
		})
}

// indexSelectForward gathers rows along d from x.
func indexSelectForward[T DType](x *Tensor[T], d int, ind []int64, outSizes []int) *Tensor[T] {
	n := len(x.Impl.Sizes)
	data := make([]T, product(outSizes))
	idx := make([]int, n)
	for flat := range data {
		off := x.Impl.Offset
		for i := range n {
			di := idx[i]
			if i == d {
				di = int(ind[idx[i]])
			}
			off += di * x.Impl.Strides[i]
		}
		data[flat] = x.Impl.Data[off]
		increment(idx, outSizes)
	}
	res := &Tensor[T]{Impl: &TensorImpl[T]{Data: data}}
	_ = res.Impl.SetSizesAndStrides(outSizes, nil)
	return res
}

// indexScatterAdd scatters g onto a zero tensor of xSizes; positions along d
// are replaced by the indices, and repeated indices add.
func indexScatterAdd[T DType](g *Tensor[T], d int, ind []int64, xSizes, outSizes []int) *Tensor[T] {
	n := len(xSizes)
	add := arith[T]().add
	data := make([]T, product(xSizes))
	idx := make([]int, n)
	for gv := range g.IterSeq() {
		off := 0
		mul := 1
		for i := n - 1; i >= 0; i-- {
			di := idx[i]
			if i == d {
				di = int(ind[idx[i]])
			}
			off += di * mul
			mul *= xSizes[i]
		}
		data[off] = add(data[off], gv)
		increment(idx, outSizes)
	}
	res := &Tensor[T]{Impl: &TensorImpl[T]{Data: data}}
	_ = res.Impl.SetSizesAndStrides(xSizes, nil)
	return res
}

// Gather gathers values along dim using an int64 index of the same rank as x
// (aten::gather). Output has index's shape. Backward scatters g back to x;
// index is non-differentiable.
func Gather[T DType](x *Tensor[T], dim int, index *Tensor[int64]) (*Tensor[T], error) {
	n := len(x.Impl.Sizes)
	d := normDim(dim, n)
	if d < 0 {
		return nil, fmt.Errorf("%w: gather dim %d of rank %d", ErrDimInvalid, dim, n)
	}
	if len(index.Impl.Sizes) != n {
		return nil, fmt.Errorf("%w: gather index rank %d for x rank %d", ErrShapeMismatch, len(index.Impl.Sizes), n)
	}
	for i := range n {
		if i != d && index.Impl.Sizes[i] > x.Impl.Sizes[i] {
			return nil, fmt.Errorf("%w: gather index dim %d size %d > %d", ErrShapeMismatch, i, index.Impl.Sizes[i], x.Impl.Sizes[i])
		}
	}
	size := x.Impl.Sizes[d]
	iv := indexInts(index)
	for _, v := range iv {
		if v < 0 || int(v) >= size {
			return nil, fmt.Errorf("%w: gather index %d out of range %d", ErrDimInvalid, v, size)
		}
	}
	idxSizes := append([]int(nil), index.Impl.Sizes...)
	// 驻留 x：宿主 round-trip（同 IndexSelect）
	if x.Impl.Dev != nil {
		if xf, ok := any(x).(*Tensor[float32]); ok {
			out, err := indexHostRoundTrip(xf, idxSizes,
				func(hx *Tensor[float32], os []int) *Tensor[float32] {
					return gatherForward(hx, d, indexInts(index), os)
				},
				func(hg *Tensor[float32]) *Tensor[float32] {
					return gatherBackward(hg, d, indexInts(index), x.Impl.Sizes, idxSizes)
				},
				"Gather")
			if err != nil {
				return nil, err
			}
			if out != nil {
				return any(out).(*Tensor[T]), nil
			}
		}
	}
	return record("Gather", []*Tensor[T]{x},
		func() (*Tensor[T], error) { return gatherForward(x, d, iv, idxSizes), nil },
		func(g, _ *Tensor[T]) ([]*Tensor[T], error) {
			return []*Tensor[T]{gatherBackward(g, d, iv, x.Impl.Sizes, idxSizes)}, nil
		},
		// jvp：同 gather 作用于切线（index 槽 int64 无切线）。
		func(ins, tans []*Tensor[T], o *Tensor[T]) (*Tensor[T], error) {
			return gatherForward(tans[0], d, iv, idxSizes), nil
		})
}

// Gather is the method form of Gather.
func (x *Tensor[T]) Gather(dim int, index *Tensor[int64]) (*Tensor[T], error) {
	return Gather(x, dim, index)
}

// gatherForward reads x at the positions named by the index.
func gatherForward[T DType](x *Tensor[T], d int, iv []int64, idxSizes []int) *Tensor[T] {
	n := len(idxSizes)
	data := make([]T, product(idxSizes))
	idx := make([]int, n)
	for flat := range data {
		off := x.Impl.Offset
		for i := range n {
			di := idx[i]
			if i == d {
				di = int(iv[flat])
			}
			off += di * x.Impl.Strides[i]
		}
		data[flat] = x.Impl.Data[off]
		increment(idx, idxSizes)
	}
	res := &Tensor[T]{Impl: &TensorImpl[T]{Data: data}}
	_ = res.Impl.SetSizesAndStrides(idxSizes, nil)
	return res
}

// gatherBackward scatter-adds g back to a zero tensor of xSizes.
func gatherBackward[T DType](g *Tensor[T], d int, iv []int64, xSizes, idxSizes []int) *Tensor[T] {
	n := len(xSizes)
	add := arith[T]().add
	data := make([]T, product(xSizes))
	idx := make([]int, n)
	flat := 0
	for gv := range g.IterSeq() {
		off := 0
		mul := 1
		for i := n - 1; i >= 0; i-- {
			di := idx[i]
			if i == d {
				di = int(iv[flat])
			}
			off += di * mul
			mul *= xSizes[i]
		}
		data[off] = add(data[off], gv)
		increment(idx, idxSizes)
		flat++
	}
	res := &Tensor[T]{Impl: &TensorImpl[T]{Data: data}}
	_ = res.Impl.SetSizesAndStrides(xSizes, nil)
	return res
}

// TakeAlongDim gathers x along dim at index (aten::take_along_dim). index
// is int64 with x's rank; the d-th dim sizes freely, every other dim is x's
// size or 1 (broadcast, torch semantics). Backward scatter-adds g at the indexed
// positions along d (duplicates accumulate, matching the aten gather
// convention; index is non-differentiable).
func TakeAlongDim[T DType](x *Tensor[T], index *Tensor[int64], dim int) (*Tensor[T], error) {
	n := len(x.Impl.Sizes)
	d := normDim(dim, n)
	if d < 0 {
		return nil, fmt.Errorf("%w: take_along_dim dim %d of rank %d", ErrDimInvalid, dim, n)
	}
	if len(index.Impl.Sizes) != n {
		return nil, fmt.Errorf("%w: take_along_dim index rank %d for x rank %d", ErrShapeMismatch, len(index.Impl.Sizes), n)
	}
	for i := range n {
		if i != d && index.Impl.Sizes[i] != x.Impl.Sizes[i] && index.Impl.Sizes[i] != 1 {
			return nil, fmt.Errorf("%w: take_along_dim index dim %d size %d (want %d or 1)", ErrShapeMismatch, i, index.Impl.Sizes[i], x.Impl.Sizes[i])
		}
	}
	size := x.Impl.Sizes[d]
	iv := indexInts(index)
	for _, v := range iv {
		if v < 0 || int(v) >= size {
			return nil, fmt.Errorf("%w: take_along_dim index %d out of range %d", ErrDimInvalid, v, size)
		}
	}
	// 输出形状 = 广播(index, x)：非 d 维扩到 x 的大小，d 维取 index 的
	// 大小（torch take_along_dim 的 expand_as 语义）。
	idxSizes := append([]int(nil), x.Impl.Sizes...)
	idxSizes[d] = index.Impl.Sizes[d]
	return record("TakeAlongDim", []*Tensor[T]{x},
		func() (*Tensor[T], error) {
			// x 的非 d 维 size-1 时按 stride-0 读取（广播）；d 维恢复 x 的
			// 步长。index 先广播到输出形状（expand_as 语义）再按坐标读取：
			// 输出坐标 ix 处的 index 值 = index 存储在 iStrides 寻址下的
			// 值（size-1 广播维 stride 0，自然重复）。
			xImpl := broadcastImpls(idxSizes, x)
			xImpl.Strides[d] = x.Impl.Strides[d]
			iStrides := mapStrides(idxSizes, index.Impl.Sizes, index.Impl.Strides)
			data := make([]T, product(idxSizes))
			ix := make([]int, n)
			for flat := range data {
				ioff := 0
				for i := range n {
					ioff += ix[i] * iStrides[i]
				}
				di := int(index.Impl.Data[index.Impl.Offset+ioff])
				off := 0
				for i := range n {
					if i == d {
						off += di * xImpl.Strides[i]
					} else {
						off += ix[i] * xImpl.Strides[i]
					}
				}
				data[flat] = xImpl.Data[off]
				increment(ix, idxSizes)
			}
			res := &Tensor[T]{Impl: &TensorImpl[T]{Data: data}}
			_ = res.Impl.SetSizesAndStrides(idxSizes, nil)
			return res, nil
		},
		func(g, _ *Tensor[T]) ([]*Tensor[T], error) {
			return []*Tensor[T]{gatherAtDim(g, d, iv, x.Impl.Sizes, n)}, nil
		})
}

// TakeAlongDim is the method form of TakeAlongDim.
func (x *Tensor[T]) TakeAlongDim(index *Tensor[int64], dim int) (*Tensor[T], error) {
	return TakeAlongDim(x, index, dim)
}

// CountNonzero counts non-zero elements over dims (aten::count_nonzero and
// .dim_IntList); empty/omitted dims reduce everything to a 0-dim tensor.
// The int64 result carries no gradient (aten marks count_nonzero
// non-differentiable; there is no float backward to record).

// --- scatter.value 家族（aten::scatter.value / .value_reduce / scatter_add_
// / scatter_.src）。torch 探针钉（2.12.1 CPU）：value 形态 index 与 x 同
// rank，非 d 维可广播（size-1 沿非 d 维展开）、d 维可与 x.d 不等；沿 d 的
// 重复 index 对标量值而言结果相同（同值写）。value_reduce 仅 "add"/
// "multiply"（其余 reduce 报错），且无 include_self 形态（TypeError 探针）；
// add ≡ ScatterReduce(sum, inc_self=true)、multiply ≡ ScatterReduce(prod,
// inc_self=true)（torch 探针 torch.equal 真值）。torch 对 scatter.value 不
// 提供梯度（derivative for aten::scatter is not implemented——src 版才有），
// 但 value 形态标量为常量，x 的梯度可微：未覆盖位恒等直传、覆盖位置 0，
// 本仓库照 Scatter 的 x 侧语义建图（记录的加法增强，FD 验证）。

// ScatterValue writes a scalar value into index positions of x along dim
// (aten::scatter.value). Untouched positions keep x; duplicated indices
// write the same value so order is irrelevant.
func ScatterValue[T DType](x *Tensor[T], dim int, index *Tensor[int64], value T) (*Tensor[T], error) {
	d, outSizes, ind, err := scatterValueIndex("scatter", x, dim, index)
	if err != nil {
		return nil, err
	}
	return record("ScatterValue", []*Tensor[T]{x},
		func() (*Tensor[T], error) { return scatterValueForward(x, d, outSizes, ind, value), nil },
		func(g, _ *Tensor[T]) ([]*Tensor[T], error) {
			// x 侧：被写位置梯度置 0（value 是常量），未写位直传。
			gc := g.ContiguousInto()
			gx := make([]T, product(outSizes))
			copy(gx, gc.Impl.Data[gc.Impl.Offset:])
			for _, pos := range scatterValueTargets[T](outSizes, ind, d) {
				gx[pos] = zeroTyped[T]()
			}
			return []*Tensor[T]{&Tensor[T]{Impl: contigImpl(gx, outSizes)}}, nil
		})
}

// ScatterValue is the method form of ScatterValue.
func (x *Tensor[T]) ScatterValue(dim int, index *Tensor[int64], value T) (*Tensor[T], error) {
	return ScatterValue(x, dim, index, value)
}

// ScatterValueReduce combines the scalar value into x at index positions
// along dim with add or multiply (aten::scatter.value_reduce；torch 探针：
// 只允许 add/multiply，无 include_self 形态)。add/multiply 分为与
// ScatterAdd / ScatterReduce(prod, include_self=true) 的单 src 元素版本
// 探针等价；梯度照对应 reduce：x 未写位直传、被写位乘法走 prod 链。
func ScatterValueReduce[T DType](x *Tensor[T], dim int, index *Tensor[int64], value T, reduce string) (*Tensor[T], error) {
	d, outSizes, ind, err := scatterValueIndex("scatter_reduce", x, dim, index)
	if err != nil {
		return nil, err
	}
	if reduce != "add" && reduce != "multiply" {
		return nil, fmt.Errorf("%w: reduce argument must be either add or multiply", ErrDimInvalid)
	}
	return record("ScatterValueReduce", []*Tensor[T]{x},
		func() (*Tensor[T], error) {
			out := x.Clone()
			fold := arith[T]().mul
			if reduce == "add" {
				fold = arith[T]().add
			}
			scatterValueFold[T](outSizes, ind, d, out, value, fold)
			return out, nil
		},
		func(g, _ *Tensor[T]) ([]*Tensor[T], error) {
			// add：dx = g（未写位直传、写位加过常量仍恒等）；multiply：
			// 写位 dx = g·value（out/value），未写位直传。
			gc := g.ContiguousInto()
			gx := make([]T, product(outSizes))
			copy(gx, gc.Impl.Data[gc.Impl.Offset:])
			for _, pos := range scatterValueTargets[T](outSizes, ind, d) {
				if reduce == "multiply" {
					gx[pos] = arith[T]().mul(gx[pos], value)
				}
			}
			return []*Tensor[T]{&Tensor[T]{Impl: contigImpl(gx, outSizes)}}, nil
		})
}

// ScatterValueReduce is the method form of ScatterValueReduce.
func (x *Tensor[T]) ScatterValueReduce(dim int, index *Tensor[int64], value T, reduce string) (*Tensor[T], error) {
	return ScatterValueReduce(x, dim, index, value, reduce)
}

// ScatterAddInplace adds src values into t at index positions along dim in
// place (aten::scatter_add_；重复 index 累加)。探针钉 index_add 与
// scatter_add 前向同核（index 长度 = src 沿 d 的大小），本仓库薄壳复用
// scatterInto(add=true) + writeFlat 写回；梯度守卫照 inplace_ops.go。
func ScatterAddInplace[T DType](t *Tensor[T], dim int, index *Tensor[int64], src *Tensor[T]) (*Tensor[T], error) {
	if err := inplaceGuard("scatter_add_", t); err != nil {
		return nil, err
	}
	d, _, indT, err := scatterDims("scatter_add_", t, dim, index, src)
	if err != nil {
		return nil, err
	}
	out := scatterInto(t.Clone(), d, indexInts(indT), src, len(t.Impl.Sizes), true)
	inplaceCopy(t, out)
	return t, nil
}

// ScatterAddInplace is the method form of ScatterAddInplace.
func (t *Tensor[T]) ScatterAddInplace(dim int, index *Tensor[int64], src *Tensor[T]) (*Tensor[T], error) {
	return ScatterAddInplace(t, dim, index, src)
}

// ScatterSrcInplace writes src values into index positions of t along dim
// in place (aten::scatter_.src；重复 index 最后写赢——torch 探针
// [0,7,0,0] 钉)。既有 ScatterInplace（inplace_ops.go）的同核薄别名。
func ScatterSrcInplace[T DType](t *Tensor[T], dim int, index *Tensor[int64], src *Tensor[T]) (*Tensor[T], error) {
	return ScatterInplace(t, dim, index, src)
}

// ScatterSrcInplace is the method form of ScatterSrcInplace.
func (t *Tensor[T]) ScatterSrcInplace(dim int, index *Tensor[int64], src *Tensor[T]) (*Tensor[T], error) {
	return ScatterSrcInplace(t, dim, index, src)
}

// scatterValueIndex validates the scatter.value index rule: same rank as x,
// size-1 (broadcast) or equal on non-d dims, any length on d; in-range
// values. Returns the normalized dim, output shape (x with non-d size-1
// index dims expanded — torch keeps x's dims there) and the index values
// in row-major order over the index shape.
func scatterValueIndex[T DType](name string, x *Tensor[T], dim int, index *Tensor[int64]) (int, []int, []int64, error) {
	n := len(x.Impl.Sizes)
	d := normDim(dim, n)
	if d < 0 {
		return 0, nil, nil, fmt.Errorf("%w: %s dim %d of rank %d", ErrDimInvalid, name, dim, n)
	}
	if len(index.Impl.Sizes) != n {
		return 0, nil, nil, fmt.Errorf("%w: %s index rank %d for x rank %d", ErrShapeMismatch, name, len(index.Impl.Sizes), n)
	}
	for i := range n {
		if i != d && index.Impl.Sizes[i] != x.Impl.Sizes[i] && index.Impl.Sizes[i] != 1 {
			return 0, nil, nil, fmt.Errorf("%w: %s: expected index %v to be no larger than self %v apart from dimension %d", ErrShapeMismatch, name, index.Impl.Sizes, x.Impl.Sizes, d)
		}
	}
	size := x.Impl.Sizes[d]
	for _, iv := range indexInts(index) {
		if iv < 0 || int(iv) >= size {
			return 0, nil, nil, fmt.Errorf("%w: %s index %d out of range %d", ErrDimInvalid, name, iv, size)
		}
	}
	return d, append([]int(nil), x.Impl.Sizes...), indexInts(index), nil
}

// scatterValueTargets enumerates the flat output positions the scatter.value
// writes hit (with size-1 index dims broadcast to x's size there).
func scatterValueTargets[T DType](outSizes []int, ind []int64, d int) []int {
	return scatterValueApply[T](outSizes, ind, d, nil, zeroTyped[T](), nil)
}

// scatterValueForward writes value at the indexed positions of x's clone
// (overwrite: last write wins, but same value everywhere so order is moot).
func scatterValueForward[T DType](x *Tensor[T], d int, outSizes []int, ind []int64, value T) *Tensor[T] {
	out := x.Clone()
	scatterValueApply[T](outSizes, ind, d, out, value, nil)
	return out
}

// scatterValueFold folds value into the indexed positions of out (each hit
// folds once per index slot — dup indices accumulate like scatter_reduce).
func scatterValueFold[T DType](sizes []int, ind []int64, d int, dst *Tensor[T], value T, fold func(T, T) T) {
	scatterValueApply[T](sizes, ind, d, dst, value, fold)
}

// scatterValueApply walks the index slots in row-major order; in targets
// mode (dst == nil) it records the flat output positions each slot hits,
// with fold != nil it folds value into the position, otherwise overwrites.
func scatterValueApply[T DType](sizes []int, ind []int64, d int, dst *Tensor[T], value T, fold func(T, T) T) []int {
	n := len(sizes)
	var targets []int
	if len(ind) == 0 {
		return targets
	}
	idx := make([]int, n)
	iLens := make([]int, n)
	copy(iLens, sizes)
	iLens[d] = 1 // index 的 d 维长度由 ind 本身给出
	for flat := range ind {
		off := 0
		mulStep := 1
		for i := n - 1; i >= 0; i-- {
			c := idx[i]
			if i == d {
				c = int(ind[flat])
			}
			off += c * mulStep
			mulStep *= sizes[i]
		}
		switch {
		case dst == nil:
			targets = append(targets, off)
		case fold != nil:
			dst.Impl.Data[dst.Impl.Offset+off] = fold(dst.Impl.Data[dst.Impl.Offset+off], value)
		default:
			dst.Impl.Data[dst.Impl.Offset+off] = value
		}
		increment(idx, iLens)
	}
	return targets
}

// ---------------------------------------------------------------------------
// index 家族变体（index_copy / index_fill 张量值 / index_put_ / index_reduce）
// 探针钉（torch 2.12.1 CPU）：
//   - index_copy: src 沿 d 的大小 == index 长度；out-of-bounds 报错；
//     重复 index "last write wins"（[0,0]→[9,8] 得 8）；梯度：src 位置写 g、
//     其余 passthrough（index_copy grad [0,1,1] 探针）
//   - index_fill: 值为标量（张量版仅 0-D value 合法，per-index 报错）；
//     重复 index 无所谓；梯度被填位清零（[1,0,1] 探针）
//   - index_put_: 复用 IndexPut 内核 + inplace 写回（dup+accumulate 累加）
//   - index_reduce: reduce ∈ prod/mean/amax/amin（sum 拒绝——探针报错）；
//     src 形状 == index 形状 == self 去掉 d 维后加 index 长（1-D 时 src 与
//     index 等长）；语义同 ScatterReduce 内核（include_self 种子/mean 计数），
//     但 index_reduce 只支持 N-D index 匹配 self 秩，故薄壳复用 ScatterReduce
//     的 scatterReduceForward/scatterReduceBackward。
// ---------------------------------------------------------------------------

// indexCopyForward writes src[i] at position index[i] along d of a clone of
// x (last write wins on duplicates, per the torch probe). src's shape is x's
// with dim d replaced by len(ind).
func indexCopyForward[T DType](x *Tensor[T], d int, ind []int64, src *Tensor[T]) *Tensor[T] {
	out := x.Clone()
	cs := contigStrides(x.Impl.Sizes)
	sc := src.ContiguousInto()
	scs := contigStrides(src.Impl.Sizes)
	coords := make([]int, len(x.Impl.Sizes))
	for range product(sc.Impl.Sizes) {
		pos, sPos := 0, 0
		for i := range coords {
			sPos += coords[i] * scs[i]
			if i == d {
				pos += int(ind[coords[i]]) * cs[d]
			} else {
				pos += coords[i] * cs[i]
			}
		}
		out.Impl.Data[out.Impl.Offset+pos] = sc.Impl.Data[sc.Impl.Offset+sPos]
		increment(coords, sc.Impl.Sizes)
	}
	return out
}

// IndexCopy copies src into a new tensor at index positions along dim
// (aten::index_copy; 不同iable：gx 被写位清零、gsrc 逐位取 g).
func IndexCopy[T DType](x *Tensor[T], dim int, index *Tensor[int64], src *Tensor[T]) (*Tensor[T], error) {
	return x.IndexCopy(dim, index, src)
}

// IndexCopy is the method form of IndexCopy.
func (x *Tensor[T]) IndexCopy(dim int, index *Tensor[int64], src *Tensor[T]) (*Tensor[T], error) {
	n := len(x.Impl.Sizes)
	d := normDim(dim, n)
	if d < 0 {
		return nil, fmt.Errorf("%w: index_copy dim %d of rank %d", ErrDimInvalid, dim, n)
	}
	if len(index.Impl.Sizes) != 1 {
		return nil, fmt.Errorf("%w: index_copy index rank %d", ErrShapeMismatch, len(index.Impl.Sizes))
	}
	ind := indexInts(index)
	size := x.Impl.Sizes[d]
	for _, iv := range ind {
		if iv < 0 || int(iv) >= size {
			return nil, fmt.Errorf("%w: index_copy: index %d is out of bounds for dimension %d with size %d", ErrDimInvalid, iv, d, size)
		}
	}
	if len(src.Impl.Sizes) != n {
		return nil, fmt.Errorf("%w: index_copy src rank %d, want %d", ErrShapeMismatch, len(src.Impl.Sizes), n)
	}
	for i := range n {
		if i != d && src.Impl.Sizes[i] != x.Impl.Sizes[i] {
			return nil, fmt.Errorf("%w: index_copy: expected src %v to match self %v apart from dimension %d", ErrShapeMismatch, src.Impl.Sizes, x.Impl.Sizes, d)
		}
	}
	if src.Impl.Sizes[d] != len(ind) {
		return nil, fmt.Errorf("%w: index_copy src dim %d size %d, want index length %d", ErrShapeMismatch, d, src.Impl.Sizes[d], len(ind))
	}
	return record("IndexCopy", []*Tensor[T]{x, src},
		func() (*Tensor[T], error) { return indexCopyForward(x, d, ind, src), nil },
		func(g, _ *Tensor[T]) ([]*Tensor[T], error) {
			// contig 坐标法：src 逻辑坐标 → x 写位（contig strides）；gx 被
			// 写位清零、其余透传，gsrc 按其逻辑序收集（torch 探针钉）。
			gc := g.ContiguousInto()
			var zero T
			gx := g.Clone()
			gxData := make([]T, x.Impl.Numel)
			copy(gxData, gc.Impl.Data[gc.Impl.Offset:gc.Impl.Offset+x.Impl.Numel])
			gsd := make([]T, src.Impl.Numel)
			coords := make([]int, n)
			xcs := contigStrides(x.Impl.Sizes)
			for range product(src.Impl.Sizes) {
				xPos, sPos, gPos := 0, 0, 0
				for i := range coords {
					gPos += coords[i] * gc.Impl.Strides[i]
					sPos += coords[i] * src.Impl.Strides[i]
					if i == d {
						xPos += int(ind[coords[i]]) * xcs[d]
					} else {
						xPos += coords[i] * xcs[i]
					}
				}
				gv := gc.Impl.Data[gc.Impl.Offset+gPos]
				gxData[xPos] = zero
				gsd[sPos] = gv
				increment(coords, src.Impl.Sizes)
			}
			gx = &Tensor[T]{Impl: contigImpl(gxData, x.Impl.Sizes)}
			gsrc, err := tensorFrom(gsd, src.Impl.Sizes)
			if err != nil {
				return nil, err
			}
			return []*Tensor[T]{gx, gsrc}, nil
		})
}

// IndexCopyInplace writes src into t at index positions along dim in place
// (aten::index_copy_; torch 返回 self；图守卫照 inplace_ops.go).
func IndexCopyInplace[T DType](t *Tensor[T], dim int, index *Tensor[int64], src *Tensor[T]) (*Tensor[T], error) {
	if err := inplaceGuard("index_copy_", t); err != nil {
		return nil, err
	}
	out, err := t.IndexCopy(dim, index, src)
	if err != nil {
		return nil, err
	}
	inplaceCopy(t, out)
	return t, nil
}

// IndexCopyInplace is the method form of IndexCopyInplace.
func (t *Tensor[T]) IndexCopyInplace(dim int, index *Tensor[int64], src *Tensor[T]) (*Tensor[T], error) {
	return IndexCopyInplace(t, dim, index, src)
}

// IndexFillDim fills positions along dim with a tensor value (aten::
// index_fill_.Tensor; probe: 仅 0-D value 合法、per-index 张量报错——签名
// 收 value T 与标量版 IndexFill 值域相同，区别在 index 张量已支持任意 1-D，
// 这里补 in-place 变体 + 显式命名).
func IndexFillDim[T DType](t *Tensor[T], dim int, index *Tensor[int64], value T) (*Tensor[T], error) {
	return t.IndexFill(dim, index, value)
}

// IndexFillDim is the method form of IndexFillDim.
func (t *Tensor[T]) IndexFillDim(dim int, index *Tensor[int64], value T) (*Tensor[T], error) {
	return t.IndexFill(dim, index, value)
}

// IndexFillInplace fills positions along dim with value in place
// (aten::index_fill_; 返回 self).
func IndexFillInplace[T DType](t *Tensor[T], dim int, index *Tensor[int64], value T) (*Tensor[T], error) {
	if err := inplaceGuard("index_fill_", t); err != nil {
		return nil, err
	}
	out, err := t.IndexFill(dim, index, value)
	if err != nil {
		return nil, err
	}
	inplaceCopy(t, out)
	return t, nil
}

// IndexFillInplace is the method form of IndexFillInplace.
func (t *Tensor[T]) IndexFillInplace(dim int, index *Tensor[int64], value T) (*Tensor[T], error) {
	return IndexFillInplace(t, dim, index, value)
}

// IndexPutInplace writes values at index positions in place (aten::
// index_put_; probe: accumulate=true 重复位累加 [2,3]→5、返回 self). 复用
// IndexPut 前向内核，写回 t.
func IndexPutInplace[T DType](t *Tensor[T], indices []*Tensor[int64], values *Tensor[T], accumulate bool) (*Tensor[T], error) {
	if err := inplaceGuard("index_put_", t); err != nil {
		return nil, err
	}
	out, err := t.IndexPut(indices, values, accumulate)
	if err != nil {
		return nil, err
	}
	inplaceCopy(t, out)
	return t, nil
}

// IndexPutInplace is the method form of IndexPutInplace.
func (t *Tensor[T]) IndexPutInplace(indices []*Tensor[int64], values *Tensor[T], accumulate bool) (*Tensor[T], error) {
	return IndexPutInplace(t, indices, values, accumulate)
}

// IndexReduce combines src into x at index positions along dim with
// prod/mean/amax/amin (aten::index_reduce; sum 拒绝——torch 探针报
// "Expected reduce to be one of prod, mean, amax or amin"). include_self
// 种子/mean 计数语义与 ScatterReduce 相同，薄壳复用其内核（探针钉：
// dup mean inc=true (10+1+2+3)/4、amax inc=false 纯 src 值）。
func IndexReduce[T DType](x *Tensor[T], dim int, index *Tensor[int64], src *Tensor[T], reduce string, includeSelf bool) (*Tensor[T], error) {
	return x.IndexReduce(dim, index, src, reduce, includeSelf)
}

// IndexReduce is the method form of IndexReduce.
func (x *Tensor[T]) IndexReduce(dim int, index *Tensor[int64], src *Tensor[T], reduce string, includeSelf bool) (*Tensor[T], error) {
	n := len(x.Impl.Sizes)
	d := normDim(dim, n)
	if d < 0 {
		return nil, fmt.Errorf("%w: index_reduce dim %d of rank %d", ErrDimInvalid, dim, n)
	}
	// index_reduce 用 amax/amin，ScatterReduce 内核用 max/min（torch 两名同义）。
	scatterReduce := reduce
	switch reduce {
	case "amax":
		scatterReduce = "max"
	case "amin":
		scatterReduce = "min"
	case "prod", "mean":
	default:
		return nil, fmt.Errorf("%w: index_reduce(): Expected reduce to be one of prod, mean, amax or amin but got %s", ErrDimInvalid, reduce)
	}
	if len(index.Impl.Sizes) != 1 {
		return nil, fmt.Errorf("%w: index_reduce index rank %d", ErrShapeMismatch, len(index.Impl.Sizes))
	}
	ind := indexInts(index)
	size := x.Impl.Sizes[d]
	for _, iv := range ind {
		if iv < 0 || int(iv) >= size {
			return nil, fmt.Errorf("%w: index_reduce: index %d is out of bounds for dimension %d with size %d", ErrDimInvalid, iv, d, size)
		}
	}
	// src 形状：与 index 等长的 d 维 + 其余维同 x（torch 校验报错钉）。
	if len(src.Impl.Sizes) != n {
		return nil, fmt.Errorf("%w: index_reduce src rank %d, want %d", ErrShapeMismatch, len(src.Impl.Sizes), n)
	}
	for i := range n {
		if i != d && src.Impl.Sizes[i] != x.Impl.Sizes[i] {
			return nil, fmt.Errorf("%w: index_reduce: source tensor shape must match self tensor shape, excluding the specified dimension. Got self.shape = %v source.shape = %v", ErrShapeMismatch, x.Impl.Sizes, src.Impl.Sizes)
		}
	}
	if src.Impl.Sizes[d] != len(ind) {
		return nil, fmt.Errorf("%w: index_reduce_: Number of indices (%d) should be equal to source.size(dim): (%d), for dim: %d", ErrShapeMismatch, len(ind), src.Impl.Sizes[d], d)
	}
	// index_reduce 是 ScatterReduce 的 1-D index 特例：index 沿非 d 维广播
	// 到 x 形后即可复用 ScatterReduce 的校验与内核（prod/mean/amax/amin 的
	// include_self/mean 计数语义两核一致——探针钉）。
	idxND := &Tensor[int64]{Impl: &TensorImpl[int64]{}}
	// setSizesAndStrides 不会失败：index 来自合法张量。
	_ = idxND.Impl.SetSizesAndStrides(index.Impl.Sizes, nil)
	idxND.Impl.Data = ind
	// ScatterReduce 要求 index 形状 == src 形状 == x 秩；index_reduce 的
	// 1-D index 形不满足时构造广播视图：index 沿非 d 维广播到 x 形。
	broadcastIdx := make([]int, n)
	broadcastIdx[d] = len(ind)
	for i := range n {
		if i != d {
			broadcastIdx[i] = x.Impl.Sizes[i]
		}
	}
	idxB := broadcastImpls(broadcastIdx, idxND)
	idxView := &Tensor[int64]{Impl: idxB}
	srcB := src
	if !shapeEq(src.Impl.Sizes, broadcastIdx) {
		srcB = &Tensor[T]{Impl: broadcastImpls(broadcastIdx, src)}
	}
	return ScatterReduce(x, dim, idxView, srcB, scatterReduce, includeSelf)
}

// IndexReduceInplace combines src into t at index positions along dim in
// place (aten::index_reduce_; 返回 self).
func IndexReduceInplace[T DType](t *Tensor[T], dim int, index *Tensor[int64], src *Tensor[T], reduce string, includeSelf bool) (*Tensor[T], error) {
	if err := inplaceGuard("index_reduce_", t); err != nil {
		return nil, err
	}
	out, err := t.IndexReduce(dim, index, src, reduce, includeSelf)
	if err != nil {
		return nil, err
	}
	inplaceCopy(t, out)
	return t, nil
}

// IndexReduceInplace is the method form of IndexReduceInplace.
func (t *Tensor[T]) IndexReduceInplace(dim int, index *Tensor[int64], src *Tensor[T], reduce string, includeSelf bool) (*Tensor[T], error) {
	return IndexReduceInplace(t, dim, index, src, reduce, includeSelf)
}

// IndexPut (aten::index_put / index_put_; grep confirmed the op did not
// exist before this lane). indices is a full list of advanced indices (one
// per dim, 1-D or scalar int64 tensors); values broadcast against the
// indexed region. accumulate=false overwrites (last write wins in torch's
// serial order), accumulate=true adds. Backward (pinned on torch 2.12.1):
// grad to base sums over the region it keeps (view region is overwritten
// when accumulate=false); grad to values broadcasts down. With duplicate
// indices and accumulate=false torch's gradient is UNDEFINED — tests here
// only use duplicate-free indices (documented limitation).

// IndexPut writes values into x at the given advanced indices (aten::index_put).
// Each index tensor selects one dimension; index tensors must be 1-D (a 0-D
// tensor is treated as [1]). accumulate=true adds, false overwrites.
func (x *Tensor[T]) IndexPut(indices []*Tensor[int64], values *Tensor[T], accumulate bool) (*Tensor[T], error) {
	if len(indices) == 0 {
		return nil, fmt.Errorf("%w: index_put requires at least one index tensor", ErrShapeMismatch)
	}
	if len(indices) > len(x.Impl.Sizes) {
		return nil, fmt.Errorf("%w: index_put %d indices for rank %d", ErrShapeMismatch, len(indices), len(x.Impl.Sizes))
	}
	inds := make([]int64, len(indices))
	// torch: 索引区域形状 = 各 index 张量的广播形（probe: 两个 [2] 索引 ->
	// region [2]，values [2] 直接匹配）；本实现要求所有 index 等长。
	indLen := int64(-1)
	for i, ind := range indices {
		switch len(ind.Impl.Sizes) {
		case 0:
			inds[i] = 1
		case 1:
			inds[i] = int64(ind.Impl.Sizes[0])
		default:
			return nil, fmt.Errorf("%w: index_put index %d must be 0-D or 1-D, got %v", ErrShapeMismatch, i, ind.Impl.Sizes)
		}
		if i > 0 && inds[i] != indLen {
			return nil, fmt.Errorf("%w: index_put index tensors must broadcast to one shape, got %d vs %d", ErrShapeMismatch, inds[i], indLen)
		}
		indLen = inds[i]
		d := normDim(i, len(x.Impl.Sizes))
		if int64(x.Impl.Sizes[d]) < inds[i] {
			return nil, fmt.Errorf("%w: index_put index %d length %d exceeds dim %d size %d", ErrShapeMismatch, i, inds[i], d, x.Impl.Sizes[d])
		}
	}
	regSizes := []int{int(indLen)}
	// torch pin: values 须能广播到"索引区域形状"——即 len(indices)==1 时为
	// [len(index)]，多维时 region 是 len(indices) 维但 torch 实际只允许
	// values 形状（右对齐）与 indices 长度逐维匹配或广播自 1（probe:
	// [2,2] values 对 [2] region 报 shape mismatch）。这里钉 torch 规则：
	// values 右对齐 region 后，每个非 1 维须等于 region 维。
	for i := range regSizes {
		j := len(regSizes) - 1 - i
		vd := 1
		if k := len(values.Impl.Sizes) - 1 - i; k >= 0 {
			vd = values.Impl.Sizes[k]
		}
		if vd != regSizes[j] && vd != 1 {
			return nil, fmt.Errorf("%w: index_put: value tensor of shape %v cannot be broadcast to indexing result of shape %v", ErrShapeMismatch, values.Impl.Sizes, regSizes)
		}
	}
	return record("IndexPut", []*Tensor[T]{x, values},
		func() (*Tensor[T], error) {
			out := x.Clone()
			n := product(regSizes)
			vs := broadcastImpls(regSizes, values)
			add := arith[T]().add
			iis := make([][]int64, len(indices))
			for d := range indices {
				iis[d] = indexInts(indices[d])
			}
			for i := range n {
				// region flat（长度 indLen）-> 每个 index 张量取第 i 个元素
				// 作为对应维的索引。
				off := 0
				for d := range indices {
					iv := iis[d][i]
					off += int(iv) * x.Impl.Strides[d]
				}
				val := vs.Data[vs.Offset+broadcastIndex(vs, regSizes, i)]
				p := out.Impl.Offset + off
				if accumulate {
					out.Impl.Data[p] = add(out.Impl.Data[p], val)
				} else {
					out.Impl.Data[p] = val
				}
			}
			return out, nil
		},
		func(g, _ *Tensor[T]) ([]*Tensor[T], error) {
			// grad to x：accumulate=true 时 y=x+scatter(values)，恒透传 g；
			// false 时被写单元的 grad 置 0（覆盖），其余透传——torch pin
			//（duplicate-free 场景；重复索引语义 torch 未定义）。
			gx := g.Clone()
			var zero T
			if !accumulate {
				iis := make([][]int64, len(indices))
				for d := range indices {
					iis[d] = indexInts(indices[d])
				}
				for i := range product(regSizes) {
					off := 0
					for d := range indices {
						off += int(iis[d][i]) * x.Impl.Strides[d]
					}
					gx.Impl.Data[gx.Impl.Offset+off] = zero
				}
			}
			gv := broadcastImpls(regSizes, g)
			gvd := make([]T, product(regSizes))
			for i := range gvd {
				gvd[i] = flatValue(&Tensor[T]{Impl: gv}, i)
			}
			gvalues, err := sumToShape(&Tensor[T]{Impl: contigImpl(gvd, regSizes)}, values.Impl.Sizes)
			if err != nil {
				return nil, err
			}
			return []*Tensor[T]{gx, gvalues}, nil
		})
}

// IndexPut is the function form of (*Tensor[T]).IndexPut.
func IndexPut[T DType](x *Tensor[T], indices []*Tensor[int64], values *Tensor[T], accumulate bool) (*Tensor[T], error) {
	return x.IndexPut(indices, values, accumulate)
}

// --- index_fill_.int_Scalar / .int_Tensor（既有 IndexFill=.Scalar 的显式
// 命名薄壳；Tensor 版 value 仅 0-D，探针拒绝 per-index 张量）---

// IndexFillSDim fills positions along dim with a scalar (aten::index_fill_
// .int_Scalar) — explicit-name shell over IndexFill.
func IndexFillSDim[T DType](t *Tensor[T], dim int, index *Tensor[int64], value T) (*Tensor[T], error) {
	return t.IndexFill(dim, index, value)
}

// IndexFillSDim is the method form of IndexFillSDim.
func (t *Tensor[T]) IndexFillSDim(dim int, index *Tensor[int64], value T) (*Tensor[T], error) {
	return t.IndexFill(dim, index, value)
}

// IndexFillTDim fills positions along dim with a 0-D tensor value
// (aten::index_fill_.int_Tensor).
func IndexFillTDim[T DType](t *Tensor[T], dim int, index *Tensor[int64], value *Tensor[T]) (*Tensor[T], error) {
	if len(value.Impl.Sizes) != 0 {
		return nil, fmt.Errorf("%w: index_fill_ only supports a 0-dimensional value tensor, but got tensor with %d dimension(s)", ErrShapeMismatch, len(value.Impl.Sizes))
	}
	return t.IndexFill(dim, index, flatValue(value, 0))
}

// IndexFillTDim is the method form of IndexFillTDim.
func (t *Tensor[T]) IndexFillTDim(dim int, index *Tensor[int64], value *Tensor[T]) (*Tensor[T], error) {
	return IndexFillTDim(t, dim, index, value)
}

// --- Tensor.put / put_（flat 1-D 索引变体；探针钉：返回拷贝、put_ 返回
// self、负索引折叠、越界报 "out of range: tried to access index %d on a
// tensor of %d elements."、values.numel 须等于 index.numel、0-D index 视作
// [1]、accumulate=true 重复位累加 [1,1]+[10,20] → 31）---

// Put writes values at flat positions of x, returning a copy (aten::put).
// index is 0-D or 1-D int64 (0-D treated as [1]); values may be any shape
// with numel == index numel (flattened); negative indices fold. Backward
// (torch pin): x's gradient passes everywhere except written positions
// ([1,0,1,…]); values' gradient gathers g at the positions — duplicates with
// accumulate=false are last-write-wins in forward and gradient-UNDEFINED
// (documented limitation, same as IndexPut).
func Put[T DType](x *Tensor[T], index *Tensor[int64], values *Tensor[T], accumulate bool) (*Tensor[T], error) {
	if len(index.Impl.Sizes) > 1 {
		return nil, fmt.Errorf("%w: put index must be 0-D or 1-D, got %v", ErrShapeMismatch, index.Impl.Sizes)
	}
	ints := indexInts(index)
	n := x.Impl.Numel
	if values.Impl.Numel != len(ints) {
		return nil, fmt.Errorf("%w: put_(): Expected source and index to have the same number of elements, but got source.numel() = %d, index.numel() = %d", ErrShapeMismatch, values.Impl.Numel, len(ints))
	}
	for i, iv := range ints {
		if iv < 0 {
			ints[i] = iv + int64(n)
		}
		if ints[i] < 0 || int(ints[i]) >= n {
			return nil, fmt.Errorf("%w: out of range: tried to access index %d on a tensor of %d elements.", ErrDimInvalid, iv, n)
		}
	}
	return record("Put", []*Tensor[T]{x, values},
		func() (*Tensor[T], error) {
			out := x.Clone()
			oc := out.ContiguousInto()
			add := arith[T]().add
			vs := values.ContiguousInto()
			for i, p := range ints {
				v := flatValue(vs, i)
				if accumulate {
					oc.Impl.Data[int(p)] = add(oc.Impl.Data[int(p)], v)
				} else {
					oc.Impl.Data[int(p)] = v
				}
			}
			return oc, nil
		},
		func(g, _ *Tensor[T]) ([]*Tensor[T], error) {
			gc := g.ContiguousInto()
			gx := gc.Clone()
			var zero T
			if !accumulate {
				for _, p := range ints {
					gx.Impl.Data[int(p)] = zero
				}
			}
			gd := make([]T, len(ints))
			for i, p := range ints {
				gd[i] = flatValue(gc, int(p))
			}
			gv, err := tensorFrom(gd, values.Impl.Sizes)
			if err != nil {
				return nil, err
			}
			return []*Tensor[T]{gx, gv}, nil
		})
}

// Put is the method form of Put.
func (x *Tensor[T]) Put(index *Tensor[int64], values *Tensor[T], accumulate bool) (*Tensor[T], error) {
	return Put(x, index, values, accumulate)
}

// PutInplace writes values at flat positions of x in place (aten::put_;
// 返回 self).
func PutInplace[T DType](x *Tensor[T], index *Tensor[int64], values *Tensor[T], accumulate bool) (*Tensor[T], error) {
	if err := inplaceGuard("put_", x); err != nil {
		return nil, err
	}
	out, err := x.Put(index, values, accumulate)
	if err != nil {
		return nil, err
	}
	inplaceCopy(x, out)
	return x, nil
}

// PutInplace is the method form of PutInplace (torch 的 Tensor.put_).
func (x *Tensor[T]) PutInplace(index *Tensor[int64], values *Tensor[T], accumulate bool) (*Tensor[T], error) {
	return PutInplace(x, index, values, accumulate)
}

// indexInts is the package-internal spelling of IndexInts (extension packages
// call the exported form); thin shell keeps in-package call sites unchanged.
func indexInts(t *Tensor[int64]) []int64 {
	return IndexInts(t)
}

// --- IndexFill 自 special.go 归位（Tensor 方法不能跨包；IndexFill 属索引域，
// method+func 逐字随迁，kernel/record 仍走根包内部面）。 ---

// IndexFill fills x's dim-d slices at index with a scalar value
// (aten::index_fill_.Scalar). index is 1-D with in-range entries; duplicate
// indices write the same value, so the result is unambiguous. Backward
// zeroes the gradient at index positions and passes g elsewhere
// (derivatives.yaml index_fill: self: grad.masked_fill(index, 0)).
func (t *Tensor[T]) IndexFill(dim int, index *Tensor[int64], value T) (*Tensor[T], error) {
	n := len(t.Impl.Sizes)
	d := normDim(dim, n)
	if d < 0 {
		return nil, fmt.Errorf("%w: index_fill dim %d of rank %d", ErrDimInvalid, dim, n)
	}
	if len(index.Impl.Sizes) != 1 {
		return nil, fmt.Errorf("%w: index_fill index rank %d", ErrShapeMismatch, len(index.Impl.Sizes))
	}
	size := t.Impl.Sizes[d]
	for _, iv := range indexInts(index) {
		if iv < 0 || int(iv) >= size {
			return nil, fmt.Errorf("%w: index_fill index %d out of range %d", ErrDimInvalid, iv, size)
		}
	}
	ind := indexInts(index)
	xs := t.Impl.Sizes
	strides := contigStrides(xs)
	inBases := laneBases(t.Impl.Offset, xs, t.Impl.Strides, d)
	outBases := laneBases(0, xs, strides, d)
	sd := t.Impl.Strides[d]
	return record("IndexFill", []*Tensor[T]{t},
		func() (*Tensor[T], error) {
			data := make([]T, t.Impl.Numel)
			for lane, base := range inBases {
				for j := range xs[d] {
					data[outBases[lane]+j*strides[d]] = t.Impl.Data[base+j*sd]
				}
				for _, iv := range ind {
					data[outBases[lane]+int(iv)*strides[d]] = value
				}
			}
			return contigLike(t, data), nil
		},
		func(g, _ *Tensor[T]) ([]*Tensor[T], error) {
			data := make([]T, t.Impl.Numel)
			masked := make([]bool, size)
			for _, iv := range ind {
				masked[iv] = true
			}
			gc := g.ContiguousInto()
			for lane := range outBases {
				for j := range xs[d] {
					if !masked[j] {
						// gc 常是连续 offset 视图（种子/上游透传），读侧必须
						// 加 Offset（jvp 同款，探针钉：offset-view 种子对拍
						// torch index_fill backward）。
						data[outBases[lane]+j*strides[d]] = gc.Impl.Data[gc.Impl.Offset+outBases[lane]+j*strides[d]]
					}
				}
			}
			return []*Tensor[T]{contigLike(t, data)}, nil
		},
		// jvp：mask 槽零切线（value 标量槽），未填充位直通切线。
		func(ins, tans []*Tensor[T], o *Tensor[T]) (*Tensor[T], error) {
			gc := tans[0].ContiguousInto()
			data := make([]T, t.Impl.Numel)
			maskedJ := make([]bool, size)
			for _, iv := range ind {
				maskedJ[iv] = true
			}
			for lane := range outBases {
				for j := range xs[d] {
					if !maskedJ[j] {
						data[outBases[lane]+j*strides[d]] = gc.Impl.Data[gc.Impl.Offset+outBases[lane]+j*strides[d]]
					}
				}
			}
			return contigLike(t, data), nil
		})
}

// IndexFill is the function form of (*Tensor[T]).IndexFill.
func IndexFill[T DType](t *Tensor[T], dim int, index *Tensor[int64], value T) (*Tensor[T], error) {
	return t.IndexFill(dim, index, value)
}
