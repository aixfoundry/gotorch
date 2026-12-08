package gotorch

import (
	"fmt"
)

// masked_ops：变长输出族（torch 的 masked_select / nonzero 语义）。
// 两者均无梯度：输出形状依赖数据，Custom 无法表达变长反向——torch 的
// masked_select 也只在 no-grad 语义下常用（其 autograd 走的是不可微
// 视图组合）；需要梯度时用 Where + Sum 组合替代。

// MaskedSelect returns the elements where mask is true, flattened into a
// 1-D tensor (aten::masked_select). mask must broadcast to t's shape; an
// empty selection yields a 0-element tensor of shape [0]. No gradient:
// the output shape is data-dependent, which Custom backward cannot
// express — torch users reach for Where + Sum when a gradient is needed.
func (t *Tensor[T]) MaskedSelect(mask *Tensor[bool]) (*Tensor[T], error) {
	shape, err := broadcastShapes(mask.impl.sizes, t.impl.sizes)
	if err != nil {
		return nil, fmt.Errorf("%w: masked_select mask %v for %v", ErrShapeMismatch, mask.impl.sizes, t.impl.sizes)
	}
	mc := broadcastImpls(shape, mask)
	tc := broadcastImpls(shape, t)
	var data []T
	for i := range product(shape) {
		if mc.data[broadcastIndex(mc, shape, i)] {
			data = append(data, tc.data[broadcastIndex(tc, shape, i)])
		}
	}
	out := &Tensor[T]{impl: &tensorImpl[T]{data: data}}
	// setSizesAndStrides 不会失败：shape 合法。
	_ = out.impl.setSizesAndStrides([]int{len(data)}, nil)
	return out, nil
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
	if len(x.impl.sizes) > 2 {
		return nil, fmt.Errorf("%w: nonzero expects rank ≤ 2, got %v", ErrDimInvalid, x.impl.sizes)
	}
	cols := 1
	if len(x.impl.sizes) == 2 {
		cols = x.impl.sizes[1]
	}
	idx := make([]int64, 0, 2*x.impl.numel)
	i := 0
	for v := range x.iterSeq() {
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
