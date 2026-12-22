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
func broadcastImpls[T DType](shape []int, t *Tensor[T]) *TensorImpl[T] {
	res := &TensorImpl[T]{Dev: t.Impl.Dev, Data: t.Impl.Data, Offset: t.Impl.Offset}
	// setSizesAndStrides 不会失败：shape 来自 broadcastShapes。
	_ = res.SetSizesAndStrides(shape, mapStrides(shape, t.Impl.Sizes, t.Impl.Strides))
	return res
}

// broadcastIndex maps a flat output index to a storage offset under the
// impl's strides (stride=0 dims collapse; TensorIterator 反算).
func broadcastIndex[T DType](impl *TensorImpl[T], shape []int, flat int) int {
	return revMapOffset(shape, impl.Strides, flat) + impl.Offset
}

// BroadcastTensors / BroadcastShapes (aten::broadcast_tensors / _shapes).
// Pinned: 0-D scalars participate (broadcast to [1,2,3] with [2,3] inputs);
// empty list returns empty; incompatible dims error.

// BroadcastShapes returns the common broadcast shape of the given shapes
// (aten::broadcast_shapes). Pure []int64 utility.
func BroadcastShapes(shapes [][]int64) ([]int64, error) {
	if len(shapes) == 0 {
		return nil, nil
	}
	out := append([]int64(nil), shapes[0]...)
	for _, s := range shapes[1:] {
		b, err := broadcastShapesI64(out, s)
		if err != nil {
			return nil, err
		}
		out = b
	}
	return out, nil
}

// broadcastShapesI64 folds one []int64 shape into acc under the broadcast
// rule (same rule as broadcastShapes' []int kernel).
func broadcastShapesI64(a, b []int64) ([]int64, error) {
	n := max(len(a), len(b))
	out := make([]int64, n)
	for i := range out {
		da, db := int64(1), int64(1)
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

// BroadcastTensors broadcasts the given tensors to a common shape and
// returns the broadcast views (aten::broadcast_tensors). All inputs must
// share the same dtype (compile-time T). Not differentiable (views over
// inputs; torch also treats it as non-differentiable in practice).
func BroadcastTensors[T DType](tensors ...*Tensor[T]) ([]*Tensor[T], error) {
	if len(tensors) == 0 {
		return nil, nil
	}
	shape := tensors[0].Impl.Sizes
	for _, t := range tensors[1:] {
		s, err := broadcastShapes(shape, t.Impl.Sizes)
		if err != nil {
			return nil, err
		}
		shape = s
	}
	out := make([]*Tensor[T], len(tensors))
	for i, t := range tensors {
		res := broadcastImpls(shape, t)
		out[i] = &Tensor[T]{Impl: res}
	}
	return out, nil
}

// BroadcastShapesInt is the exported []int form of broadcastShapes for
// extension packages (the []int64 variant above is the public
// aten::broadcast_shapes API).
func BroadcastShapesInt(a, b []int) ([]int, error) { return broadcastShapes(a, b) }
