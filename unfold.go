package gotorch

import "fmt"

// Unfold returns a strided sliding-window view along dim (aten::unfold):
// the output has a new trailing dim of size holding the window elements,
// with (dimSize-size)/step+1 windows. Backward scatter-adds the gradient
// back to the source positions (overlapping windows with step<size sum).
func (t *Tensor[T]) Unfold(dim, size, step int) (*Tensor[T], error) {
	n := len(t.Impl.Sizes)
	d := normDim(dim, n)
	if d < 0 {
		return nil, fmt.Errorf("%w: unfold dim %d of rank %d", ErrDimInvalid, dim, n)
	}
	if size <= 0 || step <= 0 {
		return nil, fmt.Errorf("%w: unfold size %d step %d", ErrShapeMismatch, size, step)
	}
	src := t.Impl.Sizes
	windows := (src[d]-size)/step + 1
	if src[d] < size {
		return nil, fmt.Errorf("%w: unfold window %d > dim size %d", ErrShapeMismatch, size, src[d])
	}
	outSizes := append([]int(nil), src...)
	outSizes[d] = windows
	outSizes = append(outSizes, size)
	outStrides := append([]int(nil), t.Impl.Strides...)
	// d 维跨窗口 step·stride[d]；新末维为窗内偏移 stride[d]。
	outStrides[d] = t.Impl.Strides[d] * step
	outStrides = append(outStrides, t.Impl.Strides[d])
	return record("Unfold", []*Tensor[T]{t},
		func() (*Tensor[T], error) {
			res := &TensorImpl[T]{Dev: t.Impl.Dev, Data: t.Impl.Data, Offset: t.Impl.Offset}
			if err := res.SetSizesAndStrides(outSizes, outStrides); err != nil {
				return nil, err
			}
			return &Tensor[T]{Impl: res}, nil
		},
		func(g, _ *Tensor[T]) ([]*Tensor[T], error) {
			// g 的末维 k 对应源位置 (i*step+k)；重叠窗口沿 d 逐位累加。
			if g.Impl.Dev != nil {
				// 驻留梯度：索引散布累加内核（单 D2D，无宿主 round-trip；
				// 重叠窗口原子累加）。宿主索引表逐元素构建（小常数，
				// capture 准备遍一次；索引仅依赖形状）。
				if GPUHook == nil || GPUHook.ZerosResident == nil || GPUHook.IndexScatterAdd == nil {
					return nil, fmt.Errorf("gotorch: resident unfold backward requires the gotorch/gpu package")
				}
				if _, f32 := any(float32(0)).(T); !f32 {
					return nil, fmt.Errorf("gotorch: resident unfold backward is f32-only")
				}
				gc := g.ContiguousInto()
				gf, ok := any(gc).(*Tensor[float32])
				if !ok {
					return nil, fmt.Errorf("gotorch: resident unfold backward is f32-only")
				}
				idx := unfoldIndices(src, gc.Impl.Sizes, d, step)
				of, handled, err := GPUHook.IndexScatterAdd(gf, idx, src)
				if err != nil {
					return nil, err
				}
				if !handled {
					return nil, fmt.Errorf("gotorch: resident unfold backward: hook did not handle")
				}
				return []*Tensor[T]{any(of).(*Tensor[T])}, nil
			}
			out := &Tensor[T]{Impl: contigImpl(make([]T, product(src)), src)}
			gc := g.ContiguousInto()
			add := arith[T]().add
			gn := n + 1
			idx := make([]int, gn)
			for v := range gc.IterSeq() {
				off := 0
				mul := 1
				for i := n - 1; i >= 0; i-- {
					di := idx[i]
					if i == d {
						di = idx[i]*step + idx[n] // 窗口起点 + 窗内偏移
					}
					off += di * mul
					mul *= src[i]
				}
				out.Impl.Data[off] = add(out.Impl.Data[off], v)
				increment(idx, gc.Impl.Sizes)
			}
			return []*Tensor[T]{out}, nil
		},
		// jvp：同 unfold 视图作用于切线（线性索引重排——切线=切线上的同算子）。
		func(ins, tans []*Tensor[T], o *Tensor[T]) (*Tensor[T], error) {
			tv := tans[0]
			res := &TensorImpl[T]{Data: tv.Impl.Data, Offset: tv.Impl.Offset}
			if err := res.SetSizesAndStrides(outSizes, outStrides); err != nil {
				return nil, err
			}
			return &Tensor[T]{Impl: res}, nil
		})
}

// Unfold is the function form of (*Tensor[T]).Unfold.
func Unfold[T DType](t *Tensor[T], dim, size, step int) (*Tensor[T], error) {
	return t.Unfold(dim, size, step)
}

// unfoldIndices 驻留 unfold 反向的索引表：g（连续，形状 outSizes）逐元素
// 在源中的线性位置（行主序）。窗口 d 维 (i*step+k)，其余维直通。
func unfoldIndices(src, outSizes []int, d, step int) []int64 {
	gn := len(src) + 1
	total := 1
	for _, s := range outSizes {
		total *= s
	}
	idx := make([]int64, total)
	pos := make([]int, gn)
	for o := range idx {
		off := 0
		mul := 1
		for i := len(src) - 1; i >= 0; i-- {
			di := pos[i]
			if i == d {
				di = pos[i]*step + pos[gn-1] // 窗口起点 + 窗内偏移
			}
			off += di * mul
			mul *= src[i]
		}
		idx[o] = int64(off)
		// 行主序进位
		for k := gn - 1; k >= 0; k-- {
			pos[k]++
			if pos[k] < outSizes[k] {
				break
			}
			pos[k] = 0
		}
	}
	return idx
}
