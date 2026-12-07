package gotorch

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
