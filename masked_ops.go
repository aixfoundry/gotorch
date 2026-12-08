package gotorch

import (
	"fmt"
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
	shape, err := broadcastShapes(mask.impl.sizes, t.impl.sizes)
	if err != nil {
		return nil, fmt.Errorf("%w: masked_select mask %v for %v", ErrShapeMismatch, mask.impl.sizes, t.impl.sizes)
	}
	mc := broadcastImpls(shape, mask)
	tc := broadcastImpls(shape, t)
	// t 的 row-major 逻辑步幅（t 自身可能是 strided 视图）。
	ts := make([]int, len(t.impl.sizes))
	mul := 1
	for j := len(ts) - 1; j >= 0; j-- {
		ts[j] = mul
		mul *= t.impl.sizes[j]
	}
	rankT := len(t.impl.sizes)
	var data []T
	var srcIdx []int // 输出第 k 个元素在 t 逻辑坐标下的扁平位（backward 散射用）
	idx := make([]int, len(shape))
	for i := range product(shape) {
		if mc.data[broadcastIndex(mc, shape, i)] {
			data = append(data, tc.data[broadcastIndex(tc, shape, i)])
			f := 0
			for j, d := range idx {
				if jw := j - (len(shape) - rankT); jw >= 0 && t.impl.sizes[jw] != 1 {
					f += d * ts[jw]
				}
			}
			srcIdx = append(srcIdx, f)
		}
		increment(idx, shape)
	}
	return record("MaskedSelect", []*Tensor[T]{t},
		func() (*Tensor[T], error) {
			out := &Tensor[T]{impl: &tensorImpl[T]{data: data}}
			// setSizesAndStrides 不会失败：shape 合法。
			_ = out.impl.setSizesAndStrides([]int{len(data)}, nil)
			return out, nil
		},
		func(g, _ *Tensor[T]) ([]*Tensor[T], error) {
			gt := &Tensor[T]{impl: contigImpl(make([]T, t.impl.numel), t.impl.sizes)}
			gc := g.contiguousInto()
			add := arith[T]().add
			for k, f := range srcIdx {
				gt.impl.data[f] = add(gt.impl.data[f], gc.impl.data[k])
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
