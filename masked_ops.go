package gotorch

import (
	"fmt"
	"slices"
)

// masked_ops：变长输出族（torch 的 masked_select / nonzero 语义）。
// masked_select 可微：backward 把梯度 scatter-add 回 mask 选中位置
// （torch derivatives.yaml masked_select: self: grad.new_zeros(self).
// masked_scatter 后实际为 Zeros+IndexAdd 式散射，重复命中累加）；
// nonzero 仍无梯度（索引离散，aten 标记 non-differentiable）。

// MaskedSelect returns the elements where mask is true, flattened into a
// 1-D tensor (aten::masked_select). mask must broadcast to t's shape; an
// empty selection yields a 0-element tensor of shape [0]. Differentiable:
// the forward records each selected element's source position in t's
// logical coordinates (mask 广播展开后逐位映射；size-1 广播维折 0，
// 多个输出命中同一源位时 scatter-add 累加)，backward 按映射散射。
func (t *Tensor[T]) MaskedSelect(mask *Tensor[bool]) (*Tensor[T], error) {
	shape, err := broadcastShapes(mask.Impl.Sizes, t.Impl.Sizes)
	if err != nil {
		return nil, fmt.Errorf("%w: masked_select mask %v for %v", ErrShapeMismatch, mask.Impl.Sizes, t.Impl.Sizes)
	}
	mc := broadcastImpls(shape, mask)
	tc := broadcastImpls(shape, t)
	// t 的 row-major 逻辑步幅（t 自身可能是 strided 视图）。
	ts := make([]int, len(t.Impl.Sizes))
	mul := 1
	for j := len(ts) - 1; j >= 0; j-- {
		ts[j] = mul
		mul *= t.Impl.Sizes[j]
	}
	rankT := len(t.Impl.Sizes)
	var data []T
	var srcIdx []int // 输出第 k 个元素在 t 逻辑坐标下的扁平位（backward 散射用）
	idx := make([]int, len(shape))
	for i := range product(shape) {
		if mc.Data[broadcastIndex(mc, shape, i)] {
			data = append(data, tc.Data[broadcastIndex(tc, shape, i)])
			f := 0
			for j, d := range idx {
				if jw := j - (len(shape) - rankT); jw >= 0 && t.Impl.Sizes[jw] != 1 {
					f += d * ts[jw]
				}
			}
			srcIdx = append(srcIdx, f)
		}
		increment(idx, shape)
	}
	return record("MaskedSelect", []*Tensor[T]{t},
		func() (*Tensor[T], error) {
			out := &Tensor[T]{Impl: &TensorImpl[T]{Data: data}}
			// setSizesAndStrides 不会失败：shape 合法。
			_ = out.Impl.SetSizesAndStrides([]int{len(data)}, nil)
			return out, nil
		},
		func(g, _ *Tensor[T]) ([]*Tensor[T], error) {
			gt := &Tensor[T]{Impl: contigImpl(make([]T, t.Impl.Numel), t.Impl.Sizes)}
			gc := g.ContiguousInto()
			add := arith[T]().add
			for k, f := range srcIdx {
				gt.Impl.Data[f] = add(gt.Impl.Data[f], gc.Impl.Data[k])
			}
			return []*Tensor[T]{gt}, nil
		})
}

// MaskedSelect is the function form of (*Tensor[T]).MaskedSelect.
func MaskedSelect[T DType](t *Tensor[T], mask *Tensor[bool]) (*Tensor[T], error) {
	return t.MaskedSelect(mask)
}

// NonZero returns the indices of non-zero elements as a [N, 2] int64 tensor
// (aten::nonzero, torch.nonzero): row i is (row, col) of the i-th non-zero
// element — the torch-compatible list-of-coordinate-pairs form, chosen over
// [2, N] because it matches torch.nonzero output shape and column slicing
// (`nz[:, 0]` = rows) one to one. Scalars report (0, 0); an empty/全零
// input yields shape [0, 2]. No gradient (aten marks nonzero
// non-differentiable; indices are discrete).
func NonZero[T DType](x *Tensor[T]) (*Tensor[int64], error) {
	if len(x.Impl.Sizes) > 2 {
		return nil, fmt.Errorf("%w: nonzero expects rank ≤ 2, got %v", ErrDimInvalid, x.Impl.Sizes)
	}
	cols := 1
	if len(x.Impl.Sizes) == 2 {
		cols = x.Impl.Sizes[1]
	}
	idx := make([]int64, 0, 2*x.Impl.Numel)
	i := 0
	for v := range x.IterSeq() {
		if v != zeroTyped[T]() {
			idx = append(idx, int64(i/cols), int64(i%cols))
		}
		i++
	}
	out, err := tensorFrom(idx, []int{len(idx) / 2, 2})
	if err != nil {
		return nil, err
	}
	return out, nil
}

// --- masked_fill.Tensor / masked_fill_（value 仅 0-D，探针 rank-1 numel-1
// 也报 "only supports a 0-dimensional value tensor"）---

// maskedFillValueOf pins a masked_fill value tensor to 0-D and returns its
// scalar（torch 拒绝 rank-1 单元素 value）.
func maskedFillValueOf[T DType](value *Tensor[T]) (T, error) {
	if len(value.Impl.Sizes) != 0 {
		return zeroTyped[T](), fmt.Errorf("%w: masked_fill_ only supports a 0-dimensional value tensor, but got tensor with %d dimension(s)", ErrShapeMismatch, len(value.Impl.Sizes))
	}
	return flatValue(value, 0), nil
}

// MaskedFillT replaces mask-true elements with the 0-D tensor value
// (aten::masked_fill.Tensor).
func MaskedFillT[T DType](t *Tensor[T], mask *Tensor[bool], value *Tensor[T]) (*Tensor[T], error) {
	v, err := maskedFillValueOf(value)
	if err != nil {
		return nil, err
	}
	return t.MaskedFill(mask, v)
}

// MaskedFillT is the method form of MaskedFillT.
func (t *Tensor[T]) MaskedFillT(mask *Tensor[bool], value *Tensor[T]) (*Tensor[T], error) {
	return MaskedFillT(t, mask, value)
}

// MaskedFillSInplace writes masked_fill(mask, value) into t in place
// (aten::masked_fill_.Scalar；返回 self).
func MaskedFillSInplace[T DType](t *Tensor[T], mask *Tensor[bool], value T) (*Tensor[T], error) {
	return inplaceWrite("masked_fill_", t, func() (*Tensor[T], error) { return t.MaskedFill(mask, value) })
}

// MaskedFillSInplace is the method form of MaskedFillSInplace.
func (t *Tensor[T]) MaskedFillSInplace(mask *Tensor[bool], value T) (*Tensor[T], error) {
	return MaskedFillSInplace(t, mask, value)
}

// MaskedFillInplace is the .Scalar overload's primary in-place name（与
// MaskedFillSInplace 同核的薄别名）.
func MaskedFillInplace[T DType](t *Tensor[T], mask *Tensor[bool], value T) (*Tensor[T], error) {
	return MaskedFillSInplace(t, mask, value)
}

// MaskedFillInplace is the method form of MaskedFillInplace.
func (t *Tensor[T]) MaskedFillInplace(mask *Tensor[bool], value T) (*Tensor[T], error) {
	return MaskedFillInplace(t, mask, value)
}

// MaskedFillTInplace writes masked_fill(mask, 0-D tensor value) into t in
// place (aten::masked_fill_.Tensor；返回 self).
func MaskedFillTInplace[T DType](t *Tensor[T], mask *Tensor[bool], value *Tensor[T]) (*Tensor[T], error) {
	v, err := maskedFillValueOf(value)
	if err != nil {
		return nil, err
	}
	return MaskedFillSInplace(t, mask, v)
}

// MaskedFillTInplace is the method form of MaskedFillTInplace.
func (t *Tensor[T]) MaskedFillTInplace(mask *Tensor[bool], value *Tensor[T]) (*Tensor[T], error) {
	return MaskedFillTInplace(t, mask, value)
}

// --- nonzero_static（探针钉：输出 [size, rank]，非零坐标行主序；溢出截断；
// 尾行填 fill（默认 −1）；size<0 报 "'size' must be an non-negative
// integer"；无梯度，同 nonzero）---

// NonzeroStatic returns the first `size` nonzero coordinates as [size, rank]
// int64, padding trailing rows with −1 (aten::nonzero_static; fill 默认 −1，
// 显式 fill 用 NonzeroStaticFill).
func NonzeroStatic[T DType](t *Tensor[T], size int) (*Tensor[int64], error) {
	return nonzeroStatic(t, size, -1)
}

// NonzeroStaticFill is NonzeroStatic with an explicit pad value.
func NonzeroStaticFill[T DType](t *Tensor[T], size int, fill int64) (*Tensor[int64], error) {
	return nonzeroStatic(t, size, fill)
}

// nonzeroStatic is the shared kernel.
func nonzeroStatic[T DType](t *Tensor[T], size int, fill int64) (*Tensor[int64], error) {
	if size < 0 {
		return nil, fmt.Errorf("%w: nonzero_static: 'size' must be an non-negative integer", ErrDimInvalid)
	}
	rank := len(t.Impl.Sizes)
	out := make([]int64, size*rank)
	for i := range out {
		out[i] = fill
	}
	idx := make([]int, rank)
	k := 0
	for v := range t.IterSeq() {
		if v != zeroTyped[T]() && k < size {
			for j := range rank {
				out[k*rank+j] = int64(idx[j])
			}
			k++
		}
		increment(idx, t.Impl.Sizes)
	}
	return tensorFrom(out, []int{size, rank})
}

// NonzeroStatic is the method form of NonzeroStatic.
func (t *Tensor[T]) NonzeroStatic(size int) (*Tensor[int64], error) { return NonzeroStatic(t, size) }

// MaskedScatterInplace writes source values at mask positions in place
// (aten::masked_scatter_). Same semantics as MaskedScatter, returned self.
func MaskedScatterInplace[T DType](t *Tensor[T], mask *Tensor[bool], source *Tensor[T]) (*Tensor[T], error) {
	res, err := MaskedScatter(t, mask, source)
	if err != nil {
		return nil, err
	}
	if _, err := outInto(t, res); err != nil {
		return nil, err
	}
	return t, nil
}

// --- MaskedFill 自 special.go 归位（广播升级版；method+func 逐字随迁）。 ---

// MaskedFill replaces elements where mask is true with value
// (aten::masked_fill.Scalar), broadcasting mask against t's shape. Backward
// is zero at broadcast-masked positions and the incoming gradient elsewhere.
func (t *Tensor[T]) MaskedFill(mask *Tensor[bool], value T) (*Tensor[T], error) {
	shape, err := broadcastShapes(mask.Impl.Sizes, t.Impl.Sizes)
	if err != nil {
		return nil, fmt.Errorf("%w: masked_fill mask %v for %v", ErrShapeMismatch, mask.Impl.Sizes, t.Impl.Sizes)
	}
	if !slices.Equal(shape, t.Impl.Sizes) {
		return nil, fmt.Errorf("%w: masked_fill mask %v for %v", ErrShapeMismatch, mask.Impl.Sizes, t.Impl.Sizes)
	}
	return record("MaskedFill", []*Tensor[T]{t},
		func() (*Tensor[T], error) {
			mc := broadcastImpls(shape, mask)
			tc := broadcastImpls(shape, t)
			data := make([]T, product(shape))
			for i := range data {
				if mc.Data[broadcastIndex(mc, shape, i)] {
					data[i] = value
				} else {
					data[i] = tc.Data[broadcastIndex(tc, shape, i)]
				}
			}
			return tensorFrom(data, shape)
		},
		func(g, _ *Tensor[T]) ([]*Tensor[T], error) {
			// 广播掩码回传：mask 为 true 的位置梯度置零（复用 Where 的
			// maskedGrad，want=false 保留其余梯度）。
			ga, err := tensorFrom(maskedGrad(g, mask, t.Impl.Sizes, false).Impl.Data, t.Impl.Sizes)
			return []*Tensor[T]{ga}, err
		},
		// jvp：mask 槽（bool）无切线，value 标量槽零——掩码位切线置零。
		func(ins, tans []*Tensor[T], o *Tensor[T]) (*Tensor[T], error) {
			return maskedGrad(tans[0], mask, t.Impl.Sizes, false), nil
		})
}

// MaskedFill is the function form of (*Tensor[T]).MaskedFill.
func MaskedFill[T DType](t *Tensor[T], mask *Tensor[bool], value T) (*Tensor[T], error) {
	return t.MaskedFill(mask, value)
}
