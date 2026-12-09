package gotorch

import "fmt"

// indexInts collects an int64 index tensor in row-major logical order.
func indexInts(t *Tensor[int64]) []int64 {
	out := make([]int64, 0, t.impl.numel)
	for v := range t.iterSeq() {
		out = append(out, v)
	}
	return out
}

// IndexSelect gathers slices of x along dim using the 1-D int64 indices
// (aten::index_select). Output shape matches x with dim resized to
// len(indices). Backward scatter-adds g back onto the selected positions, so
// repeated indices accumulate.
func IndexSelect[T DType](x *Tensor[T], dim int, indices *Tensor[int64]) (*Tensor[T], error) {
	n := len(x.impl.sizes)
	d := normDim(dim, n)
	if d < 0 {
		return nil, fmt.Errorf("%w: index_select dim %d of rank %d", ErrDimInvalid, dim, n)
	}
	if len(indices.impl.sizes) != 1 {
		return nil, fmt.Errorf("%w: index_select indices rank %d", ErrShapeMismatch, len(indices.impl.sizes))
	}
	size := x.impl.sizes[d]
	for _, iv := range indexInts(indices) {
		if iv < 0 || int(iv) >= size {
			return nil, fmt.Errorf("%w: index_select index %d out of range %d", ErrDimInvalid, iv, size)
		}
	}
	outSizes := append([]int(nil), x.impl.sizes...)
	outSizes[d] = indices.impl.sizes[0]
	return record("IndexSelect", []*Tensor[T]{x},
		func() (*Tensor[T], error) { return indexSelectForward(x, d, indexInts(indices), outSizes), nil },
		func(g, _ *Tensor[T]) ([]*Tensor[T], error) {
			return []*Tensor[T]{indexScatterAdd(g, d, indexInts(indices), x.impl.sizes, outSizes)}, nil
		})
}

// IndexSelect is the method form of IndexSelect.
func (x *Tensor[T]) IndexSelect(dim int, indices *Tensor[int64]) (*Tensor[T], error) {
	return IndexSelect(x, dim, indices)
}

// indexSelectForward gathers rows along d from x.
func indexSelectForward[T DType](x *Tensor[T], d int, ind []int64, outSizes []int) *Tensor[T] {
	n := len(x.impl.sizes)
	data := make([]T, product(outSizes))
	idx := make([]int, n)
	for flat := range data {
		off := x.impl.offset
		for i := range n {
			di := idx[i]
			if i == d {
				di = int(ind[idx[i]])
			}
			off += di * x.impl.strides[i]
		}
		data[flat] = x.impl.data[off]
		increment(idx, outSizes)
	}
	res := &Tensor[T]{impl: &tensorImpl[T]{data: data}}
	_ = res.impl.setSizesAndStrides(outSizes, nil)
	return res
}

// indexScatterAdd scatters g onto a zero tensor of xSizes; positions along d
// are replaced by the indices, and repeated indices add.
func indexScatterAdd[T DType](g *Tensor[T], d int, ind []int64, xSizes, outSizes []int) *Tensor[T] {
	n := len(xSizes)
	add := arith[T]().add
	data := make([]T, product(xSizes))
	idx := make([]int, n)
	for gv := range g.iterSeq() {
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
	res := &Tensor[T]{impl: &tensorImpl[T]{data: data}}
	_ = res.impl.setSizesAndStrides(xSizes, nil)
	return res
}

// Gather gathers values along dim using an int64 index of the same rank as x
// (aten::gather). Output has index's shape. Backward scatters g back to x;
// index is non-differentiable.
func Gather[T DType](x *Tensor[T], dim int, index *Tensor[int64]) (*Tensor[T], error) {
	n := len(x.impl.sizes)
	d := normDim(dim, n)
	if d < 0 {
		return nil, fmt.Errorf("%w: gather dim %d of rank %d", ErrDimInvalid, dim, n)
	}
	if len(index.impl.sizes) != n {
		return nil, fmt.Errorf("%w: gather index rank %d for x rank %d", ErrShapeMismatch, len(index.impl.sizes), n)
	}
	for i := range n {
		if i != d && index.impl.sizes[i] > x.impl.sizes[i] {
			return nil, fmt.Errorf("%w: gather index dim %d size %d > %d", ErrShapeMismatch, i, index.impl.sizes[i], x.impl.sizes[i])
		}
	}
	size := x.impl.sizes[d]
	iv := indexInts(index)
	for _, v := range iv {
		if v < 0 || int(v) >= size {
			return nil, fmt.Errorf("%w: gather index %d out of range %d", ErrDimInvalid, v, size)
		}
	}
	idxSizes := append([]int(nil), index.impl.sizes...)
	return record("Gather", []*Tensor[T]{x},
		func() (*Tensor[T], error) { return gatherForward(x, d, iv, idxSizes), nil },
		func(g, _ *Tensor[T]) ([]*Tensor[T], error) {
			return []*Tensor[T]{gatherBackward(g, d, iv, x.impl.sizes, idxSizes)}, nil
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
		off := x.impl.offset
		for i := range n {
			di := idx[i]
			if i == d {
				di = int(iv[flat])
			}
			off += di * x.impl.strides[i]
		}
		data[flat] = x.impl.data[off]
		increment(idx, idxSizes)
	}
	res := &Tensor[T]{impl: &tensorImpl[T]{data: data}}
	_ = res.impl.setSizesAndStrides(idxSizes, nil)
	return res
}

// gatherBackward scatter-adds g back to a zero tensor of xSizes.
func gatherBackward[T DType](g *Tensor[T], d int, iv []int64, xSizes, idxSizes []int) *Tensor[T] {
	n := len(xSizes)
	add := arith[T]().add
	data := make([]T, product(xSizes))
	idx := make([]int, n)
	flat := 0
	for gv := range g.iterSeq() {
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
	res := &Tensor[T]{impl: &tensorImpl[T]{data: data}}
	_ = res.impl.setSizesAndStrides(xSizes, nil)
	return res
}

func TakeAlongDim[T DType](x *Tensor[T], index *Tensor[int64], dim int) (*Tensor[T], error) {
	n := len(x.impl.sizes)
	d := normDim(dim, n)
	if d < 0 {
		return nil, fmt.Errorf("%w: take_along_dim dim %d of rank %d", ErrDimInvalid, dim, n)
	}
	if len(index.impl.sizes) != n {
		return nil, fmt.Errorf("%w: take_along_dim index rank %d for x rank %d", ErrShapeMismatch, len(index.impl.sizes), n)
	}
	for i := range n {
		if i != d && index.impl.sizes[i] != x.impl.sizes[i] && index.impl.sizes[i] != 1 {
			return nil, fmt.Errorf("%w: take_along_dim index dim %d size %d (want %d or 1)", ErrShapeMismatch, i, index.impl.sizes[i], x.impl.sizes[i])
		}
	}
	size := x.impl.sizes[d]
	iv := indexInts(index)
	for _, v := range iv {
		if v < 0 || int(v) >= size {
			return nil, fmt.Errorf("%w: take_along_dim index %d out of range %d", ErrDimInvalid, v, size)
		}
	}
	// 输出形状 = 广播(index, x)：非 d 维扩到 x 的大小，d 维取 index 的
	// 大小（torch take_along_dim 的 expand_as 语义）。
	idxSizes := append([]int(nil), x.impl.sizes...)
	idxSizes[d] = index.impl.sizes[d]
	return record("TakeAlongDim", []*Tensor[T]{x},
		func() (*Tensor[T], error) {
			// x 的非 d 维 size-1 时按 stride-0 读取（广播）；d 维恢复 x 的
			// 步长。index 先广播到输出形状（expand_as 语义）再按坐标读取：
			// 输出坐标 ix 处的 index 值 = index 存储在 iStrides 寻址下的
			// 值（size-1 广播维 stride 0，自然重复）。
			xImpl := broadcastImpls(idxSizes, x)
			xImpl.strides[d] = x.impl.strides[d]
			iStrides := mapStrides(idxSizes, index.impl.sizes, index.impl.strides)
			data := make([]T, product(idxSizes))
			ix := make([]int, n)
			for flat := range data {
				ioff := 0
				for i := range n {
					ioff += ix[i] * iStrides[i]
				}
				di := int(index.impl.data[index.impl.offset+ioff])
				off := 0
				for i := range n {
					if i == d {
						off += di * xImpl.strides[i]
					} else {
						off += ix[i] * xImpl.strides[i]
					}
				}
				data[flat] = xImpl.data[off]
				increment(ix, idxSizes)
			}
			res := &Tensor[T]{impl: &tensorImpl[T]{data: data}}
			_ = res.impl.setSizesAndStrides(idxSizes, nil)
			return res, nil
		},
		func(g, _ *Tensor[T]) ([]*Tensor[T], error) {
			return []*Tensor[T]{gatherAtDim(g, d, iv, x.impl.sizes, n)}, nil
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
			gc := g.contiguousInto()
			gx := make([]T, product(outSizes))
			copy(gx, gc.impl.data[gc.impl.offset:])
			for _, pos := range scatterValueTargets[T](outSizes, ind, d) {
				gx[pos] = zeroTyped[T]()
			}
			return []*Tensor[T]{&Tensor[T]{impl: contigImpl(gx, outSizes)}}, nil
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
			gc := g.contiguousInto()
			gx := make([]T, product(outSizes))
			copy(gx, gc.impl.data[gc.impl.offset:])
			for _, pos := range scatterValueTargets[T](outSizes, ind, d) {
				if reduce == "multiply" {
					gx[pos] = arith[T]().mul(gx[pos], value)
				}
			}
			return []*Tensor[T]{&Tensor[T]{impl: contigImpl(gx, outSizes)}}, nil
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
	out := scatterInto(t.Clone(), d, indexInts(indT), src, len(t.impl.sizes), true)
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
	n := len(x.impl.sizes)
	d := normDim(dim, n)
	if d < 0 {
		return 0, nil, nil, fmt.Errorf("%w: %s dim %d of rank %d", ErrDimInvalid, name, dim, n)
	}
	if len(index.impl.sizes) != n {
		return 0, nil, nil, fmt.Errorf("%w: %s index rank %d for x rank %d", ErrShapeMismatch, name, len(index.impl.sizes), n)
	}
	for i := range n {
		if i != d && index.impl.sizes[i] != x.impl.sizes[i] && index.impl.sizes[i] != 1 {
			return 0, nil, nil, fmt.Errorf("%w: %s: expected index %v to be no larger than self %v apart from dimension %d", ErrShapeMismatch, name, index.impl.sizes, x.impl.sizes, d)
		}
	}
	size := x.impl.sizes[d]
	for _, iv := range indexInts(index) {
		if iv < 0 || int(iv) >= size {
			return 0, nil, nil, fmt.Errorf("%w: %s index %d out of range %d", ErrDimInvalid, name, iv, size)
		}
	}
	return d, append([]int(nil), x.impl.sizes...), indexInts(index), nil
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
			dst.impl.data[dst.impl.offset+off] = fold(dst.impl.data[dst.impl.offset+off], value)
		default:
			dst.impl.data[dst.impl.offset+off] = value
		}
		increment(idx, iLens)
	}
	return targets
}
