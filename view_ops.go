package gotorch

import (
	"fmt"
	"slices"
)

// view_ops.go：view/split/形状 in-place+copy 家族（W65）。全部是既有内核的
// copy/in-place 薄壳——copy 类 = 「先算视图、再 Clone 物化」（torch *_copy
// 家族：独立存储、连续布局，backward 沿视图算子既有链路）；in-place 类分两种：
// 视图性 in-place（transpose_/t_/swapaxes_/swapdims_/squeeze_/unsqueeze_：
// torch 2.12.1 探针钉——原地改 self 的 sizes/strides 元数据、形状随之变化、
// storage 不变、返回 self）与真写回 in-place（tril_/triu_：走 inplace_ops.go
// 的 inplaceWrite + 图守卫）。钉值来源：torch 2.12.1（wrapper gotorch-py3）。

// ---------------------------------------------------------------------------
// 共享薄壳
// ---------------------------------------------------------------------------

// copyView materializes a view into a fresh tracked tensor: *_copy 家族共享
// 壳——视图照算（图节点走视图算子自身 backward），Clone 保证独立存储。
func copyView[T DType](v *Tensor[T], err error) (*Tensor[T], error) {
	if err != nil {
		return nil, err
	}
	return v.Clone(), nil
}

// retargetInplace writes a view's metadata back into t（视图性 in-place：
// storage/offset 不动，只换 sizes/strides；setSizesAndStrides 不会失败——
// 输入来自同一 impl 的合法视图）。
func retargetInplace[T DType](t, v *Tensor[T]) {
	_ = t.impl.setSizesAndStrides(v.impl.sizes, v.impl.strides)
}

// transposeInplaceMeta is the shared transpose_/swapaxes_/swapdims_ body.
func transposeInplaceMeta[T DType](name string, t *Tensor[T], dim0, dim1 int) (*Tensor[T], error) {
	if err := inplaceGuard(name, t); err != nil {
		return nil, err
	}
	n := len(t.impl.sizes)
	i, j := normDim(dim0, n), normDim(dim1, n)
	if i < 0 || j < 0 {
		return nil, fmt.Errorf("%w: %s: Dimension out of range (expected to be in range of [%d, %d], but got %d)", ErrDimInvalid, name, -n, n-1, dim0)
	}
	retargetInplace(t, t.withDimsSwapped(i, j))
	return t, nil
}

// TransposeInplace swaps two dims of t in place (aten::transpose_). torch
// 探针钉：返回 self、形状变为交换后的（视图性 in-place：storage 不变）。
func TransposeInplace[T DType](t *Tensor[T], dim0, dim1 int) (*Tensor[T], error) {
	return transposeInplaceMeta("transpose_", t, dim0, dim1)
}

// TransposeInplace is the method form of TransposeInplace.
func (t *Tensor[T]) TransposeInplace(dim0, dim1 int) (*Tensor[T], error) {
	return TransposeInplace(t, dim0, dim1)
}

// TInplace transposes the 2-D t in place (aten::t_)。torch 探针：0-D/1-D
// 原样返回、≥3-D 报错（文案钉）。
func TInplace[T DType](t *Tensor[T]) (*Tensor[T], error) {
	if len(t.impl.sizes) > 2 {
		return nil, fmt.Errorf("%w: t_() expects a tensor with <= 2 dimensions, but self is %dD", ErrDimInvalid, len(t.impl.sizes))
	}
	return transposeInplaceMeta("t_", t, 0, 1)
}

// TInplace is the method form of TInplace.
func (t *Tensor[T]) TInplace() (*Tensor[T], error) { return TInplace(t) }

// SwapaxesInplace swaps two dims in place (aten::swapaxes_)，视图性 in-place。
func SwapaxesInplace[T DType](t *Tensor[T], dim0, dim1 int) (*Tensor[T], error) {
	return transposeInplaceMeta("swapaxes_", t, dim0, dim1)
}

// SwapaxesInplace is the method form of SwapaxesInplace.
func (t *Tensor[T]) SwapaxesInplace(dim0, dim1 int) (*Tensor[T], error) {
	return SwapaxesInplace(t, dim0, dim1)
}

// SwapdimsInplace swaps two dims in place (aten::swapdims_)，视图性 in-place。
func SwapdimsInplace[T DType](t *Tensor[T], dim0, dim1 int) (*Tensor[T], error) {
	return transposeInplaceMeta("swapdims_", t, dim0, dim1)
}

// SwapdimsInplace is the method form of SwapdimsInplace.
func (t *Tensor[T]) SwapdimsInplace(dim0, dim1 int) (*Tensor[T], error) {
	return SwapdimsInplace(t, dim0, dim1)
}

// SqueezeInplace drops size-1 dims of t in place (aten::squeeze_；torch 探针：
// 形状原地变小、storage 不变、返回 self；非 1 维 dim 是 no-op——torch 探针
// squeeze_(dim=1) 对 [2,3] 形状不变；out-of-range dim 报错——与既有 Squeeze
// 的 no-op 语义不同，这里按 torch 探针钉校验 dim 有效性）。
func SqueezeInplace[T DType](t *Tensor[T], dim ...int) (*Tensor[T], error) {
	if err := inplaceGuard("squeeze_", t); err != nil {
		return nil, err
	}
	n := len(t.impl.sizes)
	if len(dim) > 0 {
		if d := normDim(dim[0], n); d < 0 {
			return nil, fmt.Errorf("%w: squeeze_: Dimension out of range (expected to be in range of [%d, %d], but got %d)", ErrDimInvalid, -n, n-1, dim[0])
		}
	}
	v, err := t.squeezeInto(dim...)
	if err != nil {
		return nil, err
	}
	retargetInplace(t, v)
	return t, nil
}

// SqueezeInplace is the method form of SqueezeInplace.
func (t *Tensor[T]) SqueezeInplace(dim ...int) (*Tensor[T], error) { return SqueezeInplace(t, dim...) }

// UnsqueezeInplace inserts a size-1 dim in place (aten::unsqueeze_；torch
// 探针：形状原地变大、storage 不变、返回 self、负 dim 折叠、越界报错）。
func UnsqueezeInplace[T DType](t *Tensor[T], dim int) (*Tensor[T], error) {
	if err := inplaceGuard("unsqueeze_", t); err != nil {
		return nil, err
	}
	v, err := t.unsqueezeInto(dim)
	if err != nil {
		return nil, err
	}
	retargetInplace(t, v)
	return t, nil
}

// UnsqueezeInplace is the method form of UnsqueezeInplace.
func (t *Tensor[T]) UnsqueezeInplace(dim int) (*Tensor[T], error) { return UnsqueezeInplace(t, dim) }

// TrilInplace masks t to its lower triangle in place (aten::tril_)：真原地
// 遮罩（torch 探针：数据被改、返回 self），走 inplaceWrite 图守卫。
func TrilInplace[T DType](t *Tensor[T], diagonal int) (*Tensor[T], error) {
	return inplaceWrite("tril_", t, func() (*Tensor[T], error) { return t.Tril(diagonal) })
}

// TrilInplace is the method form of TrilInplace.
func (t *Tensor[T]) TrilInplace(diagonal int) (*Tensor[T], error) { return TrilInplace(t, diagonal) }

// TriuInplace masks t to its upper triangle in place (aten::triu_)，同 TrilInplace。
func TriuInplace[T DType](t *Tensor[T], diagonal int) (*Tensor[T], error) {
	return inplaceWrite("triu_", t, func() (*Tensor[T], error) { return t.Triu(diagonal) })
}

// TriuInplace is the method form of TriuInplace.
func (t *Tensor[T]) TriuInplace(diagonal int) (*Tensor[T], error) { return TriuInplace(t, diagonal) }

// ---------------------------------------------------------------------------
// copy 族：视图 + Clone 物化（aten *_copy；backward 走视图算子既有链）
// ---------------------------------------------------------------------------

// ViewCopy views t as sizes and materializes (aten::view_copy)。torch 探针：
// 非 contiguous 输入合法（先物化再 view 语义）、-1 推断同 View。
func ViewCopy[T DType](t *Tensor[T], sizes ...int) (*Tensor[T], error) {
	return copyView(t.Reshape(sizes...))
}

// ViewCopy is the method form of ViewCopy.
func (t *Tensor[T]) ViewCopy(sizes ...int) (*Tensor[T], error) { return ViewCopy(t, sizes...) }

// SqueezeCopyDims drops the given size-1 dims and materializes
// (aten::squeeze_copy.dims 变体；零参 = 全部 size-1 维。dim 对齐原 rank——
// torch squeeze_copy.dims 按 self 的原始维度解析）。
func SqueezeCopyDims[T DType](t *Tensor[T], dim ...int) (*Tensor[T], error) {
	n := len(t.impl.sizes)
	drop := make([]int, 0, len(dim))
	for _, d := range dim {
		dd := normDim(d, n)
		if dd < 0 {
			return nil, fmt.Errorf("%w: squeeze dim %d of %d-dim tensor", ErrDimInvalid, d, n)
		}
		drop = append(drop, dd)
	}
	// 降序去除：先去高位维，后续低位维索引不漂移。
	slices.Sort(drop)
	slices.Reverse(drop)
	cur := t
	var err error
	for _, dd := range drop {
		cur, err = cur.Squeeze(dd)
		if err != nil {
			return nil, err
		}
	}
	if cur == t {
		cur, err = t.Squeeze()
		if err != nil {
			return nil, err
		}
	}
	return copyView(cur, nil)
}

// SqueezeCopyDims is the method form of SqueezeCopyDims.
func (t *Tensor[T]) SqueezeCopyDims(dim ...int) (*Tensor[T], error) {
	return SqueezeCopyDims(t, dim...)
}

// UnsqueezeCopy inserts a size-1 dim and materializes (aten::unsqueeze_copy).
func UnsqueezeCopy[T DType](t *Tensor[T], dim int) (*Tensor[T], error) {
	return copyView(t.Unsqueeze(dim))
}

// UnsqueezeCopy is the method form of UnsqueezeCopy.
func (t *Tensor[T]) UnsqueezeCopy(dim int) (*Tensor[T], error) { return UnsqueezeCopy(t, dim) }

// sliceStartEnd resolves slice bounds against dim size (torch slice rules:
// 负值折叠、end 折叠后截断到 dimSize、start>end 空区间)。
func sliceStartEnd(dimSize, start, end int) (int, int) {
	if start < 0 {
		start += dimSize
	}
	if end < 0 {
		end += dimSize
	}
	start = min(max(start, 0), dimSize)
	end = min(max(end, 0), dimSize)
	return start, max(start, end)
}

// SliceCopyTensor copies t's dim range [start,end) step 1 (aten::
// slice_copy.Tensor；step 固定 1——torch step>1 的 slice 走 Unfold 族，探针钉
// slice_copy 不暴露 step)。start/end 支持负值折叠（torch 语义）。
func SliceCopyTensor[T DType](t *Tensor[T], dim, start, end int) (*Tensor[T], error) {
	n := len(t.impl.sizes)
	d := normDim(dim, n)
	if d < 0 {
		return nil, fmt.Errorf("%w: slice_copy dim %d of rank %d", ErrDimInvalid, dim, n)
	}
	st, e := sliceStartEnd(t.impl.sizes[d], start, end)
	return copyView(t.Narrow(d, st, e-st))
}

// SliceCopyTensor is the method form of SliceCopyTensor.
func (t *Tensor[T]) SliceCopyTensor(dim, start, end int) (*Tensor[T], error) {
	return SliceCopyTensor(t, dim, start, end)
}

// SelectCopyInt selects t[..., index, ...] along dim and materializes
// (aten::select_copy.int)。负 index 折叠、越界报错（torch 文案钉）。
func SelectCopyInt[T DType](t *Tensor[T], dim, index int) (*Tensor[T], error) {
	n := len(t.impl.sizes)
	d := normDim(dim, n)
	if d < 0 {
		return nil, fmt.Errorf("%w: select dim %d of rank %d", ErrDimInvalid, dim, n)
	}
	idx := index
	if idx < 0 {
		idx += t.impl.sizes[d]
	}
	if idx < 0 || idx >= t.impl.sizes[d] {
		return nil, fmt.Errorf("%w: selecting index %d out of range for tensor of size %v at dimension %d", ErrDimInvalid, index, t.impl.sizes, d)
	}
	v, err := t.Narrow(d, idx, 1)
	if err != nil {
		return nil, err
	}
	return copyView(v.Squeeze(d))
}

// SelectCopyInt is the method form of SelectCopyInt.
func (t *Tensor[T]) SelectCopyInt(dim, index int) (*Tensor[T], error) {
	return SelectCopyInt(t, dim, index)
}

// UnbindCopyInt removes dim, materializing each part (aten::unbind_copy.int).
func UnbindCopyInt[T DType](t *Tensor[T], dim int) ([]*Tensor[T], error) {
	parts, err := t.Unbind(dim)
	if err != nil {
		return nil, err
	}
	out := make([]*Tensor[T], len(parts))
	for i, p := range parts {
		out[i] = p.Clone()
	}
	return out, nil
}

// UnbindCopyInt is the method form of UnbindCopyInt.
func (t *Tensor[T]) UnbindCopyInt(dim int) ([]*Tensor[T], error) { return UnbindCopyInt(t, dim) }

// PermuteCopy permutes dims and materializes (aten::permute_copy).
func PermuteCopy[T DType](t *Tensor[T], dims ...int) (*Tensor[T], error) {
	return copyView(t.Permute(dims...))
}

// PermuteCopy is the method form of PermuteCopy.
func (t *Tensor[T]) PermuteCopy(dims ...int) (*Tensor[T], error) { return PermuteCopy(t, dims...) }

// NarrowCopy narrows t along dim and materializes (aten::narrow_copy)。
// start 支持负值折叠（torch 探针：start=-1 → size-1），越界报错。
func NarrowCopy[T DType](t *Tensor[T], dim, start, length int) (*Tensor[T], error) {
	n := len(t.impl.sizes)
	d := normDim(dim, n)
	if d < 0 {
		return nil, fmt.Errorf("%w: narrow dim %d of rank %d", ErrDimInvalid, dim, n)
	}
	if start < 0 {
		start += t.impl.sizes[d]
	}
	return copyView(t.Narrow(d, start, length))
}

// NarrowCopy is the method form of NarrowCopy.
func (t *Tensor[T]) NarrowCopy(dim, start, length int) (*Tensor[T], error) {
	return NarrowCopy(t, dim, start, length)
}

// UnfoldCopy slides a window along dim and materializes (aten::unfold_copy)；
// 重叠窗口 backward 累加（unfold 既有链路——探针钉 [1,2,1,2] 梯度）。
func UnfoldCopy[T DType](t *Tensor[T], dim, size, step int) (*Tensor[T], error) {
	return copyView(t.Unfold(dim, size, step))
}

// UnfoldCopy is the method form of UnfoldCopy.
func (t *Tensor[T]) UnfoldCopy(dim, size, step int) (*Tensor[T], error) {
	return UnfoldCopy(t, dim, size, step)
}

// TCopy materializes the 2-D transpose (aten::t_copy)。
func TCopy[T DType](t *Tensor[T]) (*Tensor[T], error) {
	return copyView(t.T())
}

// TCopy is the method form of TCopy.
func (t *Tensor[T]) TCopy() (*Tensor[T], error) { return TCopy(t) }

// ViewAsComplexCopy reinterprets real [..., 2] as complex, materialized
// (aten::view_as_complex_copy)；复用 dtype_ops.go ViewAsComplex（物化语义）。
func ViewAsComplexCopy[T, C DType](r *Tensor[T]) (*Tensor[C], error) {
	return ViewAsComplex[T, C](r)
}

// ViewAsComplexCopy is the method form of ViewAsComplexCopy.
func (r *Tensor[T]) ViewAsComplexCopy[C DType]() (*Tensor[C], error) {
	return ViewAsComplexCopy[T, C](r)
}

// ViewAsRealCopy reinterprets complex [..., N] as real [..., N, 2],
// materialized (aten::view_as_real_copy)；复用 dtype_ops.go ViewAsReal。
func ViewAsRealCopy[T, F DType](z *Tensor[T]) (*Tensor[F], error) {
	return ViewAsReal[T, F](z)
}

// ViewAsRealCopy is the method form of ViewAsRealCopy.
func (z *Tensor[T]) ViewAsRealCopy[F DType]() (*Tensor[F], error) {
	return ViewAsRealCopy[T, F](z)
}

// ---------------------------------------------------------------------------
// scatter/select bookkeeping
// ---------------------------------------------------------------------------

// SelectScatter writes src (the select slice) at position index along dim of
// a copy of t (aten::select_scatter)。torch 探针钉：src 须等于 select(t,dim)
// 的形状；backward——g 写位清零直传 self、src 梯度为该 select 收集。
func (t *Tensor[T]) SelectScatter(src *Tensor[T], dim, index int) (*Tensor[T], error) {
	n := len(t.impl.sizes)
	d := normDim(dim, n)
	if d < 0 {
		return nil, fmt.Errorf("%w: select_scatter dim %d of rank %d", ErrDimInvalid, dim, n)
	}
	idx := index
	if idx < 0 {
		idx += t.impl.sizes[d]
	}
	if idx < 0 || idx >= t.impl.sizes[d] {
		return nil, fmt.Errorf("%w: select(): index %d out of range for tensor of size %v at dimension %d", ErrDimInvalid, index, t.impl.sizes, d)
	}
	want := append(append([]int(nil), t.impl.sizes[:d]...), t.impl.sizes[d+1:]...)
	if !shapeEq(src.impl.sizes, want) {
		return nil, fmt.Errorf("%w: select_scatter: expected src to have a size equal to the slice of self; src size = %v, slice size = %v", ErrShapeMismatch, src.impl.sizes, want)
	}
	seg := product(t.impl.sizes[d+1:])
	base := idx * seg
	return record("SelectScatter", []*Tensor[T]{t, src},
		func() (*Tensor[T], error) {
			out := t.Clone()
			for o := range product(t.impl.sizes[:d]) {
				inBase := o * product(want[d:])
				for j := range seg {
					out.impl.data[out.impl.offset+base+o*t.impl.sizes[d]*seg+j] = flatValue(src, inBase+j)
				}
			}
			return out, nil
		},
		func(g, _ *Tensor[T]) ([]*Tensor[T], error) {
			gc := g.contiguousInto()
			gt := make([]T, t.impl.numel)
			copy(gt, gc.impl.data)
			gs := make([]T, src.impl.numel)
			var zero T
			seg := product(t.impl.sizes[d+1:])
			for o := range product(t.impl.sizes[:d]) {
				inBase := o * product(want[d:])
				for j := range seg {
					p := base + o*t.impl.sizes[d]*seg + j
					gs[inBase+j] = gt[p]
					gt[p] = zero
				}
			}
			gsrc, err := tensorFrom(gs, want)
			if err != nil {
				return nil, err
			}
			return []*Tensor[T]{contigLike(t, gt), gsrc}, nil
		})
}

// SelectScatter is the function form of (*Tensor[T]).SelectScatter.
func SelectScatter[T DType](t *Tensor[T], src *Tensor[T], dim, index int) (*Tensor[T], error) {
	return t.SelectScatter(src, dim, index)
}

// SliceScatter writes src into the dim range [start,end) step of a copy of t
// (aten::slice_scatter)。torch 探针钉：src 形状须等于该 slice 的形状
// （dim 缩为窗口数）；负 start/end 折叠；backward 同 SelectScatter（区间清零
// 直传、src 收集）。
func (t *Tensor[T]) SliceScatter(src *Tensor[T], dim, start, end, step int) (*Tensor[T], error) {
	n := len(t.impl.sizes)
	d := normDim(dim, n)
	if d < 0 {
		return nil, fmt.Errorf("%w: slice_scatter dim %d of rank %d", ErrDimInvalid, dim, n)
	}
	if step != 1 {
		return nil, fmt.Errorf("%w: slice_scatter step %d not supported (kernel covers step 1)", ErrDimInvalid, step)
	}
	size := t.impl.sizes[d]
	st, e := sliceStartEnd(size, start, end)
	win := e - st
	want := append([]int(nil), t.impl.sizes...)
	want[d] = win
	if !shapeEq(src.impl.sizes, want) {
		return nil, fmt.Errorf("%w: slice_scatter: expected src to have a size equal to the slice of self. src size = %v, slice size = %v", ErrShapeMismatch, src.impl.sizes, want)
	}
	return record("SliceScatter", []*Tensor[T]{t, src},
		func() (*Tensor[T], error) {
			out := t.Clone()
			seg := product(t.impl.sizes[d+1:])
			for o := range product(t.impl.sizes[:d]) {
				inBase := o * win * seg
				base := out.impl.offset + (o*size+st)*seg
				for i := range win {
					for j := range seg {
						out.impl.data[base+(i*seg)+j] = flatValue(src, inBase+i*seg+j)
					}
				}
			}
			return out, nil
		},
		func(g, _ *Tensor[T]) ([]*Tensor[T], error) {
			gc := g.contiguousInto()
			gt := make([]T, t.impl.numel)
			copy(gt, gc.impl.data)
			gs := make([]T, src.impl.numel)
			var zero T
			seg := product(t.impl.sizes[d+1:])
			for o := range product(t.impl.sizes[:d]) {
				inBase := o * win * seg
				for i := range win {
					for j := range seg {
						p := (o*size+st+i)*seg + j
						gs[inBase+i*seg+j] = gt[p]
						gt[p] = zero
					}
				}
			}
			gsrc, err := tensorFrom(gs, want)
			if err != nil {
				return nil, err
			}
			return []*Tensor[T]{contigLike(t, gt), gsrc}, nil
		})
}

// SliceScatter is the function form of (*Tensor[T]).SliceScatter.
func SliceScatter[T DType](t *Tensor[T], src *Tensor[T], dim, start, end, step int) (*Tensor[T], error) {
	return t.SliceScatter(src, dim, start, end, step)
}

// SliceInverse given self（某张量沿 dim 的 slice 视图）与 src（母张量形状的
// 载体），返回以 self 的 storage 按 src 的 sizes/strides 重读的视图——torch
// 2.12.1 探针钉：slice_inverse(self, src, dim, start, end, step) 输出内容 =
// self storage 从 offset 0 按 src 形状重读（等价 as_strided(self, src.sizes,
// src.strides, 0)），本质是元数据操作；self 须与 src 共享 storage（torch 对
// 独立 storage 直接 setStorage 越界报错）。torch backward 对该算子报错（探针），
// 故无 record。注：torch 无 Python 绑定、仅 aten 层存在。
func SliceInverse[T DType](self *Tensor[T], src *Tensor[T]) (*Tensor[T], error) {
	// torch 探针：输出 = self 的 storage 按 src 形状从绝对 offset 0 重读
	// （元数据操作）；存储不足时报 setStorage 同语义错误。
	res := &tensorImpl[T]{data: self.impl.data, offset: 0}
	wrap := &Tensor[T]{impl: res}
	if err := asStridedCheck(wrap, src.impl.sizes, src.impl.strides, 0); err != nil {
		return nil, err
	}
	_ = res.setSizesAndStrides(src.impl.sizes, src.impl.strides)
	return &Tensor[T]{impl: res}, nil
}

// SliceInverseSrc is the function form of SliceInverse.
func SliceInverseSrc[T DType](self, src *Tensor[T]) (*Tensor[T], error) {
	return SliceInverse(self, src)
}

// IndexTensor is advanced indexing with int64 index tensors (aten::
// index.Tensor)。torch 探针钉语义：各索引张量按其在 indices 中的槽位对应
// self 的前 len(indices) 维；同索引数 ≤ 维数时，被索引维合并——输出形状 =
// 各索引张量的广播形状 + self 的未索引尾维（多索引同取 [1],[2] → [5]）；
// 单索引逐维等价 IndexSelect（[1,0] → 行重排）。backward scatter-add 沿
// 既有 IndexSelect 链路免费。
func IndexTensor[T DType](x *Tensor[T], indices []*Tensor[int64]) (*Tensor[T], error) {
	if len(indices) == 0 {
		return nil, fmt.Errorf("%w: at least one index must be provided", ErrShapeMismatch)
	}
	if len(indices) > len(x.impl.sizes) {
		return nil, fmt.Errorf("%w: index.Tensor %d indices for rank %d", ErrShapeMismatch, len(indices), len(x.impl.sizes))
	}
	// 输出形状：索引张量广播形 + 未索引尾维。
	shape := append([]int(nil), indices[0].impl.sizes...)
	for _, ind := range indices[1:] {
		s, err := broadcastShapes(shape, ind.impl.sizes)
		if err != nil {
			return nil, fmt.Errorf("%w: index.Tensor indices %v vs %v", ErrShapeMismatch, indices[0].impl.sizes, ind.impl.sizes)
		}
		shape = s
	}
	shape = append(shape, x.impl.sizes[len(indices):]...)
	outSizes := shape
	inds := make([][]int64, len(indices))
	for d, ind := range indices {
		if len(ind.impl.sizes) != 1 {
			return nil, fmt.Errorf("%w: index.Tensor index %d must be 1-D, got %v", ErrShapeMismatch, d, ind.impl.sizes)
		}
		size := x.impl.sizes[d]
		for _, iv := range indexInts(ind) {
			if iv < 0 || int(iv) >= size {
				return nil, fmt.Errorf("%w: index.Tensor index %d out of range %d", ErrDimInvalid, iv, size)
			}
		}
		inds[d] = indexInts(ind)
	}
	return record("IndexTensor", []*Tensor[T]{x},
		func() (*Tensor[T], error) {
			n := len(outSizes)
			idx := make([]int, n)
			data := make([]T, product(outSizes))
			for flat := range data {
				off := x.impl.offset
				// 各索引张量按输出坐标尾对齐广播取位（多索引同取：区域坐
				// 标 % 各索引长度；索引数 > 输出秩时取位置 0）。
				for d := range len(indices) {
					li := 0
					if d < n {
						li = idx[d] % len(inds[d])
					}
					off += int(inds[d][li]) * x.impl.strides[d]
				}
				for j := len(indices); j < n; j++ {
					off += idx[j] * x.impl.strides[j]
				}
				data[flat] = x.impl.data[off]
				increment(idx, outSizes)
			}
			return tensorFrom(data, outSizes)
		},
		func(g, _ *Tensor[T]) ([]*Tensor[T], error) {
			// scatter-add 回每维选中位置（重复索引累加——IndexSelect 语义链）。
			out, err := Zeros[T](x.impl.sizes...)
			if err != nil {
				return nil, err
			}
			gc := g.contiguousInto()
			add := arith[T]().add
			n := len(outSizes)
			idx := make([]int, n)
			for v := range gc.iterSeq() {
				off := 0
				for d := range len(indices) {
					li := 0
					if d < n {
						li = idx[d] % len(inds[d])
					}
					off += int(inds[d][li]) * x.impl.strides[d]
				}
				for j := len(indices); j < n; j++ {
					off += idx[j] * x.impl.strides[j]
				}
				out.impl.data[out.impl.offset+off] = add(out.impl.data[out.impl.offset+off], v)
				increment(idx, outSizes)
			}
			return []*Tensor[T]{out}, nil
		})
}

// IndexTensor is the method form of IndexTensor.
func (x *Tensor[T]) IndexTensor(indices []*Tensor[int64]) (*Tensor[T], error) {
	return IndexTensor(x, indices)
}

// ---------------------------------------------------------------------------
// 缺的形状 op
// ---------------------------------------------------------------------------

// Rot90 rotates the dims plane k×90° counter-clockwise (aten::rot90)。
// torch 语义探针钉：k 折叠 mod 4（含负数、k=4 恒等）；dims 须恰 2 个且不同
// （"expected total rotation dims == 2" / "expected rotation dims to be
// different" 文案钉）；k=1 = flip(d0) + transpose(d0,d1) 组合；非矩形平面
// 合法（输出形状交换对应维）；backward 逆旋转。
func (t *Tensor[T]) Rot90(k int, dims []int) (*Tensor[T], error) {
	n := len(t.impl.sizes)
	if len(dims) != 2 {
		return nil, fmt.Errorf("%w: expected total rotation dims == 2, but got dims = %d", ErrDimInvalid, len(dims))
	}
	d0, d1 := normDim(dims[0], n), normDim(dims[1], n)
	if d0 < 0 || d1 < 0 {
		return nil, fmt.Errorf("%w: Rotation dims %v should be within bounds of rank %d", ErrDimInvalid, dims, n)
	}
	if d0 == d1 {
		return nil, fmt.Errorf("%w: expected rotation dims to be different, but got dim0 = %d and dim1 = %d", ErrDimInvalid, dims[0], dims[1])
	}
	kk := ((k % 4) + 4) % 4
	if kk == 0 {
		return t.Clone(), nil
	}
	// torch backward = rot90(-k)（探针钉全 1 梯度旋转恒等）：rot90Copy 对 g
	// 用同一 dims 对做 -k 旋转（g 形状=输出形状，dims 仍指同两个物理轴）。
	return record("Rot90", []*Tensor[T]{t},
		func() (*Tensor[T], error) {
			return rot90Copy(t, kk, d0, d1), nil
		},
		func(g, _ *Tensor[T]) ([]*Tensor[T], error) {
			return []*Tensor[T]{rot90Copy(g, (4-kk)%4, d0, d1)}, nil
		})
}

// rot90Copy builds the rotated contiguous copy: k=1 flip(d0)+transpose、
// k=2 flip(d0)+flip(d1)、k=3 transpose+flip(d0)（torch C++ 展开语义）。
func rot90Copy[T DType](t *Tensor[T], k, d0, d1 int) *Tensor[T] {
	n := len(t.impl.sizes)
	outSizes := append([]int(nil), t.impl.sizes...)
	if k == 1 || k == 3 {
		outSizes[d0], outSizes[d1] = outSizes[d1], outSizes[d0]
	}
	data := make([]T, t.impl.numel)
	idx := make([]int, n)
	cs := contigStrides(outSizes)
	for v := range t.iterSeq() {
		// 输出坐标：k 次逆映射（输入位置 → 输出位置）。
		oi := make([]int, n)
		copy(oi, idx)
		switch k {
		case 1: // out[d0]=size[d1]-1-in[d1], out[d1]=in[d0]
			oi[d0] = t.impl.sizes[d1] - 1 - idx[d1]
			oi[d1] = idx[d0]
		case 2:
			oi[d0] = t.impl.sizes[d0] - 1 - idx[d0]
			oi[d1] = t.impl.sizes[d1] - 1 - idx[d1]
		case 3:
			oi[d0] = idx[d1]
			oi[d1] = t.impl.sizes[d0] - 1 - idx[d0]
		}
		off := 0
		for i := range n {
			off += oi[i] * cs[i]
		}
		data[off] = v
		increment(idx, t.impl.sizes)
	}
	res := &Tensor[T]{impl: &tensorImpl[T]{data: data}}
	_ = res.impl.setSizesAndStrides(outSizes, nil)
	return res
}

// Rot90 is the function form of (*Tensor[T]).Rot90.
func Rot90[T DType](t *Tensor[T], k int, dims []int) (*Tensor[T], error) { return t.Rot90(k, dims) }

// UnflattenInt splits dim into sizes (aten::unflatten.int 变体；复用根包
// Reshape 链路，语义对齐 nn/flatten.go 的 Unflatten 模块——sizes 积须等于
// 该维长度，-1 至多一个由 inferSizes 报错）。
func UnflattenInt[T DType](t *Tensor[T], dim int, sizes []int) (*Tensor[T], error) {
	n := len(t.impl.sizes)
	d := normDim(dim, n)
	if d < 0 {
		return nil, fmt.Errorf("%w: unflatten dim %d out of range for %d-dim tensor", ErrDimInvalid, dim, n)
	}
	prod := 1
	for _, s := range sizes {
		if s > 0 {
			prod *= s
		}
	}
	if slices.Contains(sizes, -1) {
		if prod != 0 && t.impl.sizes[d]%prod != 0 {
			return nil, fmt.Errorf("%w: unflatten sizes %v cannot infer the unflattened dimension size", ErrShapeMismatch, sizes)
		}
	} else if prod != t.impl.sizes[d] {
		return nil, fmt.Errorf("%w: unflatten sizes %v product %d != dim %d size %d", ErrShapeMismatch, sizes, prod, d, t.impl.sizes[d])
	}
	out := append(append(append([]int{}, t.impl.sizes[:d]...), sizes...), t.impl.sizes[d+1:]...)
	return t.Reshape(out...)
}

// UnflattenInt is the method form of UnflattenInt.
func (t *Tensor[T]) UnflattenInt(dim int, sizes []int) (*Tensor[T], error) {
	return UnflattenInt(t, dim, sizes)
}

// RepeatInterleaveT repeats per-element counts given as a 1-D int64 tensor
// (aten::repeat_interleave.Tensor 薄壳：repeats 张量本身重排——torch 探针钉
// [2,1] → [0,0,1])。bookkeeping：无梯度（torch 该变体返回 int64 索引张量）。
func RepeatInterleaveT(repeats *Tensor[int64]) (*Tensor[int64], error) {
	if len(repeats.impl.sizes) != 1 {
		return nil, fmt.Errorf("%w: repeat_interleave expects a 1-D tensor, got %v", ErrShapeMismatch, repeats.impl.sizes)
	}
	var out []int64
	for i, v := range indexInts(repeats) {
		if v < 0 {
			return nil, fmt.Errorf("%w: repeats can not be negative", ErrDimInvalid)
		}
		for range v {
			out = append(out, int64(i))
		}
	}
	return tensorFrom(out, []int{len(out)})
}

// RepeatInterleaveSelfT repeats each element of x along dim by the per-source
// position counts in repeats (aten::repeat_interleave.self_Tensor)。torch
// 探针钉：repeats 长度须等于 dim 长度（sum 决定输出长度）、负值报错；backward
// 分段求和同 RepeatInterleave。output_size 参数 torch 用于校验（Go 显式签名
// 省略——长度校验已覆盖，报告注明）。
func RepeatInterleaveSelfT[T DType](x *Tensor[T], repeats *Tensor[int64], dim int) (*Tensor[T], error) {
	rank := len(x.impl.sizes)
	d := normDim(dim, rank)
	if d < 0 {
		return nil, fmt.Errorf("%w: repeat_interleave dim %d of rank %d", ErrDimInvalid, dim, rank)
	}
	if len(repeats.impl.sizes) != 1 || repeats.impl.numel != x.impl.sizes[d] {
		return nil, fmt.Errorf("%w: repeats must have the same size as input along dim, but got repeats.size(%d) = %d and input.size(%d) = %d", ErrShapeMismatch, len(repeats.impl.sizes)-1, repeats.impl.numel, d, x.impl.sizes[d])
	}
	rep := indexInts(repeats)
	src := append([]int(nil), x.impl.sizes...)
	outSizes := append([]int(nil), x.impl.sizes...)
	total := 0
	for _, r := range rep {
		if r < 0 {
			return nil, fmt.Errorf("%w: repeats can not be negative", ErrDimInvalid)
		}
		total += int(r)
	}
	outSizes[d] = total
	return record("RepeatInterleaveSelfT", []*Tensor[T]{x},
		func() (*Tensor[T], error) {
			data := make([]T, 0, product(outSizes))
			seg := product(src[d+1:])
			inOuter := product(src[:d])
			for o := range inOuter {
				inBase := o * src[d] * seg
				for i := range src[d] {
					for range int(rep[i]) {
						for j := range seg {
							data = append(data, flatValue(x, inBase+i*seg+j))
						}
					}
				}
			}
			return tensorFrom(data, outSizes)
		},
		func(g, _ *Tensor[T]) ([]*Tensor[T], error) {
			// 每源元素的分段求和：g 逻辑序按 (o, i, r, seg) 排布，先取段内
			// 首元素再累加其余（rep=0 段贡献 0——torch 探针钉）。
			gg := g.contiguousInto().impl.data
			add := arith[T]().add
			data := make([]T, product(src))
			seg := product(src[d+1:])
			inOuter := product(src[:d])
			pos := 0
			for o := range inOuter {
				for i := range src[d] {
					// 分段求和：g 逻辑序按 (o, i, r, seg) 排布，逐段位累加
					//（rep=0 段贡献 0——torch 探针钉）。
					for j := range seg {
						var sum T
						for r := range int(rep[i]) {
							sum = add(sum, gg[(pos+r)*seg+j])
						}
						data[(o*src[d]+i)*seg+j] = sum
					}
					pos += int(rep[i])
				}
			}
			return []*Tensor[T]{contigLike(x, data)}, nil
		})
}

// RepeatInterleaveSelfT is the method form of RepeatInterleaveSelfT.
func (x *Tensor[T]) RepeatInterleaveSelfT(repeats *Tensor[int64], dim int) (*Tensor[T], error) {
	return RepeatInterleaveSelfT(x, repeats, dim)
}

// ResizeAs_ resizes t in place to other's shape (aten::resize_as_)；复用
// Resize_ 内核（缩保头、扩零尾、同形 no-op）。torch: "cannot resize variables
// that require grad"——图守卫同族。
func (t *Tensor[T]) ResizeAs_(other *Tensor[T]) (*Tensor[T], error) {
	return t.Resize_(other.impl.sizes...)
}

// ResizeAs_ is the function form of (*Tensor[T]).ResizeAs_.
func ResizeAs_[T DType](t, other *Tensor[T]) (*Tensor[T], error) { return t.ResizeAs_(other) }

// NarrowTensor narrows t along dim at Tensor start/length (aten::
// narrow.Tensor)。torch 探针钉：start+length 超界报 "start (2) + length (2)
// exceeds dimension size (3)"、负 length 报 "length must be non-negative"；
// start 须 0-D int 张量。backward 沿既有 Narrow 链路免费。
func NarrowTensor[T DType](t *Tensor[T], dim int, start, length *Tensor[int64]) (*Tensor[T], error) {
	n := len(t.impl.sizes)
	d := normDim(dim, n)
	if d < 0 {
		return nil, fmt.Errorf("%w: narrow dim %d of rank %d", ErrDimInvalid, dim, n)
	}
	if start.impl.numel != 1 || length.impl.numel != 1 {
		return nil, fmt.Errorf("%w: narrow.Tensor start/length must be 0-D tensors", ErrShapeMismatch)
	}
	st := int(indexInts(start)[0])
	ln := int(indexInts(length)[0])
	if ln < 0 {
		return nil, fmt.Errorf("%w: narrow(): length must be non-negative", ErrShapeMismatch)
	}
	size := t.impl.sizes[d]
	if st+ln > size {
		return nil, fmt.Errorf("%w: start (%d) + length (%d) exceeds dimension size (%d).", ErrShapeMismatch, st, ln, size)
	}
	return t.Narrow(d, st, ln)
}

// NarrowTensor is the method form of NarrowTensor.
func (t *Tensor[T]) NarrowTensor(dim int, start, length *Tensor[int64]) (*Tensor[T], error) {
	return NarrowTensor(t, dim, start, length)
}

// ---------------------------------------------------------------------------
// split 审计
// ---------------------------------------------------------------------------

// SplitTensor splits t along dim into chunks of splitSize (aten::
// split.Tensor 重载；last chunk may be shorter——torch 探针 split.Tensor(t,5)
// 于 size 3 返回单块 full)。backward 沿既有 Narrow 链路免费。
func SplitTensor[T DType](t *Tensor[T], splitSize, dim int) ([]*Tensor[T], error) {
	if splitSize <= 0 {
		return nil, fmt.Errorf("%w: split size %d must be positive", ErrDimInvalid, splitSize)
	}
	n := len(t.impl.sizes)
	d := normDim(dim, n)
	if d < 0 {
		return nil, fmt.Errorf("%w: split dim %d of rank %d", ErrDimInvalid, dim, n)
	}
	size := t.impl.sizes[d]
	var out []*Tensor[T]
	for start := 0; start < size; start += splitSize {
		part, err := t.Narrow(d, start, min(splitSize, size-start))
		if err != nil {
			return nil, err
		}
		out = append(out, part)
	}
	return out, nil
}

// SplitTensor is the method form of SplitTensor.
func (t *Tensor[T]) SplitTensor(splitSize, dim int) ([]*Tensor[T], error) {
	return SplitTensor(t, splitSize, dim)
}

// SplitWithSizes splits t along dim into parts of the given sizes
// (aten::split_with_sizes；sizes 须恰好取尽该维——torch 文案钉)。
func SplitWithSizes[T DType](t *Tensor[T], sizes []int, dim int) ([]*Tensor[T], error) {
	return t.Split(sizes, dim)
}

// SplitWithSizes is the method form of SplitWithSizes.
func (t *Tensor[T]) SplitWithSizes(sizes []int, dim int) ([]*Tensor[T], error) {
	return SplitWithSizes(t, sizes, dim)
}

// UnsafeChunk is Chunk without the stride validation (aten::unsafe_chunk)。
// torch 探针：连续输入下 unsafe_chunk 与 chunk 同值同存储共享；本仓库
// Narrow 视图本就无额外校验——实现同 Chunk，doc 注明 unsafe=调用方自担
// 非连续视图约束。
func UnsafeChunk[T DType](t *Tensor[T], n, dim int) ([]*Tensor[T], error) {
	return t.Chunk(n, dim)
}

// UnsafeChunk is the method form of UnsafeChunk.
func (t *Tensor[T]) UnsafeChunk(n, dim int) ([]*Tensor[T], error) { return UnsafeChunk(t, n, dim) }

// UnsafeSplit is SplitTensor without stride validation (aten::
// unsafe_split.Tensor)；实现同 SplitTensor（doc 注明 unsafe 语义）。
func UnsafeSplit[T DType](t *Tensor[T], splitSize, dim int) ([]*Tensor[T], error) {
	return SplitTensor(t, splitSize, dim)
}

// UnsafeSplit is the method form of UnsafeSplit.
func (t *Tensor[T]) UnsafeSplit(splitSize, dim int) ([]*Tensor[T], error) {
	return UnsafeSplit(t, splitSize, dim)
}

// UnsafeSplitWithSizes is split_with_sizes without stride validation
// (aten::unsafe_split_with_sizes)；实现同 SplitWithSizes（doc 注明）。
func UnsafeSplitWithSizes[T DType](t *Tensor[T], sizes []int, dim int) ([]*Tensor[T], error) {
	return t.Split(sizes, dim)
}

// UnsafeSplitWithSizes is the method form of UnsafeSplitWithSizes.
func (t *Tensor[T]) UnsafeSplitWithSizes(sizes []int, dim int) ([]*Tensor[T], error) {
	return UnsafeSplitWithSizes(t, sizes, dim)
}

// TensorSplitIndices splits t along dim at the given boundaries (aten::
// tensor_split.arr 索引变体；边界负值折叠、末段吸收余量——shape_ops2.go
// splitAtBounds 探针语义；sections 数恒 = len(indices)+1)。
func TensorSplitIndices[T DType](t *Tensor[T], indices []int, dim int) ([]*Tensor[T], error) {
	n := len(t.impl.sizes)
	d := normDim(dim, n)
	if d < 0 {
		return nil, fmt.Errorf("%w: tensor_split dim %d of rank %d", ErrDimInvalid, dim, n)
	}
	return splitAtBounds(t, d, t.impl.sizes[d], indices)
}

// TensorSplitIndices is the method form of TensorSplitIndices.
func (t *Tensor[T]) TensorSplitIndices(indices []int, dim int) ([]*Tensor[T], error) {
	return TensorSplitIndices(t, indices, dim)
}

// TensorSplitSections splits t along dim into `sections` (near-)equal parts
// (aten::tensor_split.ari 整数变体；复用既有 TensorSplit——sections > size
// 时 torch 返回空段尾随（探针钉 arange(8) split 12 → 8 单元 + 4 空），本仓库
// 既有 TensorSplit 报错、此处按探针补齐空段)。
func TensorSplitSections[T DType](t *Tensor[T], sections, dim int) ([]*Tensor[T], error) {
	if sections <= 0 {
		return nil, fmt.Errorf("%w: tensor_split sections %d", ErrDimInvalid, sections)
	}
	n := len(t.impl.sizes)
	d := normDim(dim, n)
	if d < 0 {
		return nil, fmt.Errorf("%w: tensor_split dim %d of rank %d", ErrDimInvalid, dim, n)
	}
	size := t.impl.sizes[d]
	out := make([]*Tensor[T], 0, sections)
	start := 0
	for s := range sections {
		l := size / sections
		if s < size%sections {
			l++
		}
		l = min(l, size-start) // 探针钉：sections > size 时尾随空段
		part, err := t.Narrow(d, start, l)
		if err != nil {
			return nil, err
		}
		out = append(out, part)
		start += l
	}
	return out, nil
}

// TensorSplitSections is the method form of TensorSplitSections.
func (t *Tensor[T]) TensorSplitSections(sections, dim int) ([]*Tensor[T], error) {
	return TensorSplitSections(t, sections, dim)
}

// Tile repeats t per dim with repeats right-padded by 1 to the tensor rank
// (aten::tile — numpy-style alias of repeat). Longer repeats prepend that
// many new leading dims, same as Repeat.
func (t *Tensor[T]) Tile(repeats ...int) (*Tensor[T], error) {
	rank := len(t.impl.sizes)
	if len(repeats) < rank {
		padded := make([]int, 0, rank)
		for range rank - len(repeats) {
			padded = append(padded, 1)
		}
		repeats = append(padded, repeats...)
	}
	return t.Repeat(repeats...)
}

// Tile is the function form of (*Tensor[T]).Tile.
func Tile[T DType](t *Tensor[T], repeats ...int) (*Tensor[T], error) {
	return t.Tile(repeats...)
}

// VSplitInt splits t along dim 0 into sections equal parts (torch.vsplit;
// requires rank ≥ 2, via TensorSplit).
func VSplitInt[T DType](t *Tensor[T], sections int) ([]*Tensor[T], error) {
	dim, err := splitRankCheck(t, "torch.vsplit", 2, 0)
	if err != nil {
		return nil, err
	}
	if err := splitIntCheck(t.impl.sizes[dim], sections, dim); err != nil {
		return nil, err
	}
	return t.TensorSplit(sections, dim)
}

// VSplitInt is the method form of VSplitInt.
func (t *Tensor[T]) VSplitInt(sections int) ([]*Tensor[T], error) { return VSplitInt(t, sections) }

// VSplitArray splits t along dim 0 at the given boundaries (aten::vsplit
// .array)；负数折叠、可留空段，语义同 HSplitArray（探针 [3,-3] →
// [(3,3),(0,3),(3,3)]）.
func VSplitArray[T DType](t *Tensor[T], sections []int) ([]*Tensor[T], error) {
	dim, err := splitRankCheck(t, "torch.vsplit", 2, 0)
	if err != nil {
		return nil, err
	}
	return splitAtBounds(t, dim, t.impl.sizes[dim], sections)
}

// VSplitArray is the method form of VSplitArray.
func (t *Tensor[T]) VSplitArray(sections []int) ([]*Tensor[T], error) {
	return VSplitArray(t, sections)
}

// --- logical_*_ in-place（bool 语义按 truthy 写回；float/int self 写 1/0，
// 探针 [1.0,0.0,2.0] & [1,0,0] → [1.0,0.0,0.0]、返回 self）---
