package gotorch

// shared map/reverse-map helpers for stride-based batched kernels.

// scalarTensor wraps one value as a 0-dim tensor.
func scalarTensor[T DType](v T) *Tensor[T] {
	impl := &tensorImpl[T]{data: []T{v}}
	// setSizesAndStrides 不会失败：空 sizes。
	_ = impl.setSizesAndStrides([]int{}, nil)
	return &Tensor[T]{impl: impl}
}

// mapStrides maps src strides onto a broadcast shape; dims absent from src
// or of size 1 get stride 0.
func mapStrides(shape, srcSizes, srcStrides []int) []int {
	out := make([]int, len(shape))
	for i := range shape {
		j := i - (len(shape) - len(srcSizes))
		if j >= 0 && srcSizes[j] == shape[i] {
			out[i] = srcStrides[j]
		}
	}
	return out
}

// revMapOffset reverse-maps a flat index over shape using per-dim strides.
func revMapOffset(shape, strides []int, flat int) int {
	off := 0
	for i := len(shape) - 1; i >= 0 && flat > 0; i-- {
		off += (flat % shape[i]) * strides[i]
		flat /= shape[i]
	}
	return off
}

// flatValue reads the logically row-major flat-indexed element of t
// (stride+offset aware). Used by ops that reference saved tensors by
// logical position rather than storage offset.
func flatValue[T DType](t *Tensor[T], flat int) T {
	return t.impl.data[t.impl.offset+revMapOffset(t.impl.sizes, t.impl.strides, flat)]
}

// contigStrides returns the row-major contiguous strides for sizes.
func contigStrides(sizes []int) []int {
	strides := make([]int, len(sizes))
	acc := 1
	for i := len(sizes) - 1; i >= 0; i-- {
		strides[i] = acc
		acc *= sizes[i]
	}
	return strides
}
