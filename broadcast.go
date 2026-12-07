package gotorch

import "fmt"

// broadcastShapes computes the broadcast shape of shapes per the PyTorch
// rule: right-align, walk from the last dim, missing dims default to 1;
// two non-1 unequal dims error; 1 is overridden (ExpandUtils infer_size).
func broadcastShapes(a, b []int) ([]int, error) {
	n := max(len(a), len(b))
	out := make([]int, n)
	for i := range out {
		da, db := 1, 1
		if j := i - (n - len(a)); j >= 0 {
			da = a[j]
		}
		if j := i - (n - len(b)); j >= 0 {
			db = b[j]
		}
		switch {
		case da == db, db == 1:
			out[i] = da
		case da == 1:
			out[i] = db
		default:
			return nil, fmt.Errorf("%w: cannot broadcast %v with %v", ErrShapeMismatch, a, b)
		}
	}
	return out, nil
}

// broadcastImpls builds a broadcast-expanded impl (stride=0 view) of t
// over the output shape, sharing t's data.
func broadcastImpls[T DType](shape []int, t *Tensor[T]) *tensorImpl[T] {
	res := &tensorImpl[T]{data: t.impl.data, offset: t.impl.offset}
	// setSizesAndStrides 不会失败：shape 来自 broadcastShapes。
	_ = res.setSizesAndStrides(shape, mapStrides(shape, t.impl.sizes, t.impl.strides))
	return res
}

// broadcastIndex maps a flat output index to a storage offset under the
// impl's strides (stride=0 dims collapse; TensorIterator 反算).
func broadcastIndex[T DType](impl *tensorImpl[T], shape []int, flat int) int {
	return revMapOffset(shape, impl.strides, flat) + impl.offset
}
