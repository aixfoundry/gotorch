package gotorch

import "fmt"

// View returns a view with the same strides-compatible shape; -1 infers
// one dimension. Requires a contiguous tensor (PyTorch view semantics).
// Shares the same impl data; no re-slicing, only offset+strides.
func (t *Tensor[T]) View(sizes ...int) (*Tensor[T], error) {
	if !t.impl.contig && t.impl.numel != 0 {
		return nil, fmt.Errorf("%w: view on non-contiguous tensor", ErrViewIncompatible)
	}
	out, err := inferSizes(sizes, t.impl.numel)
	if err != nil {
		return nil, err
	}
	res := &tensorImpl[T]{data: t.impl.data, offset: t.impl.offset}
	if err := res.setSizesAndStrides(out, nil); err != nil {
		return nil, err
	}
	return &Tensor[T]{impl: res}, nil
}

// inferSizes resolves a -1 in sizes to match wantNumel.
func inferSizes(sizes []int, wantNumel int) ([]int, error) {
	out := make([]int, len(sizes))
	known, at := 1, -1
	for i, s := range sizes {
		if s == -1 {
			if at >= 0 {
				return nil, fmt.Errorf("%w: more than one -1 in view", ErrShapeMismatch)
			}
			at = i
			continue
		}
		if s < 0 {
			return nil, fmt.Errorf("%w: negative size %d", ErrShapeMismatch, s)
		}
		out[i] = s
		known *= s
	}
	if at >= 0 {
		if known == 0 || wantNumel%known != 0 {
			return nil, fmt.Errorf("%w: cannot infer -1: known %d, numel %d", ErrShapeMismatch, known, wantNumel)
		}
		out[at] = wantNumel / known
		known *= out[at]
	}
	if known != wantNumel {
		return nil, fmt.Errorf("%w: view sizes %v have %d elements, want %d", ErrShapeMismatch, sizes, known, wantNumel)
	}
	return out, nil
}

// Reshape returns a view when strides allow, otherwise a copy.
func (t *Tensor[T]) Reshape(sizes ...int) (*Tensor[T], error) {
	if v, err := t.View(sizes...); err == nil {
		return v, nil
	}
	out, err := inferSizes(sizes, t.impl.numel)
	if err != nil {
		return nil, err
	}
	res := &Tensor[T]{impl: t.cloneImpl()}
	// cloneImpl 已是同 shape；这里重建目标 shape 的连续拷贝。
	if err := res.impl.setSizesAndStrides(out, nil); err != nil {
		return nil, err
	}
	return res, nil
}

// Transpose swaps dimensions dim0 and dim1 as a zero-copy view (strides swap).
func (t *Tensor[T]) Transpose(dim0, dim1 int) (*Tensor[T], error) {
	n := len(t.impl.sizes)
	i, j := normDim(dim0, n), normDim(dim1, n)
	if i < 0 || j < 0 {
		return nil, fmt.Errorf("%w: transpose dims %d,%d of %d-dim tensor", ErrDimInvalid, dim0, dim1, n)
	}
	return t.withDimsSwapped(i, j), nil
}

// withDimsSwapped builds the swapped-dims view impl.
func (t *Tensor[T]) withDimsSwapped(i, j int) *Tensor[T] {
	res := &tensorImpl[T]{data: t.impl.data, offset: t.impl.offset}
	sizes := append([]int(nil), t.impl.sizes...)
	strides := append([]int(nil), t.impl.strides...)
	sizes[i], sizes[j] = sizes[j], sizes[i]
	strides[i], strides[j] = strides[j], strides[i]
	// setSizesAndStrides 不会失败：输入是合法 sizes/strides 对。
	_ = res.setSizesAndStrides(sizes, strides)
	return &Tensor[T]{impl: res}
}

// T returns the 2D transpose view. Non-2D tensors error, matching aten::t.
func (t *Tensor[T]) T() (*Tensor[T], error) {
	if len(t.impl.sizes) != 2 {
		return nil, fmt.Errorf("%w: t() expects 2 dims, got %d", ErrDimInvalid, len(t.impl.sizes))
	}
	return t.withDimsSwapped(0, 1), nil
}

// Squeeze removes all size-1 dims when dim is nil, or the one given dim.
// Zero-copy view.
func (t *Tensor[T]) Squeeze(dim ...int) (*Tensor[T], error) {
	n := len(t.impl.sizes)
	var drop map[int]bool
	if len(dim) == 0 {
		drop = map[int]bool{}
		for i, s := range t.impl.sizes {
			if s == 1 {
				drop[i] = true
			}
		}
	} else {
		d := normDim(dim[0], n)
		if d < 0 {
			return nil, fmt.Errorf("%w: squeeze dim %d of %d-dim tensor", ErrDimInvalid, dim[0], n)
		}
		if t.impl.sizes[d] != 1 {
			return t, nil // squeezing a non-1 dim is a no-op in PyTorch
		}
		drop = map[int]bool{d: true}
	}
	res := &tensorImpl[T]{data: t.impl.data, offset: t.impl.offset}
	sizes := make([]int, 0, n)
	strides := make([]int, 0, n)
	for i := range t.impl.sizes {
		if !drop[i] {
			sizes = append(sizes, t.impl.sizes[i])
			strides = append(strides, t.impl.strides[i])
		}
	}
	// setSizesAndStrides 不会失败：源合法。
	_ = res.setSizesAndStrides(sizes, strides)
	return &Tensor[T]{impl: res}, nil
}

// Unsqueeze inserts a size-1 dim at dim. Zero-copy view.
func (t *Tensor[T]) Unsqueeze(dim int) (*Tensor[T], error) {
	n := len(t.impl.sizes)
	d := dim
	if d < 0 {
		d += n + 1
	}
	if d < 0 || d > n {
		return nil, fmt.Errorf("%w: unsqueeze dim %d of %d-dim tensor", ErrDimInvalid, dim, n)
	}
	res := &tensorImpl[T]{data: t.impl.data, offset: t.impl.offset}
	sizes := append(append([]int(nil), t.impl.sizes[:d]...), 1)
	sizes = append(sizes, t.impl.sizes[d:]...)
	strides := append(append([]int(nil), t.impl.strides[:d]...), 1)
	if d < n {
		strides[d] = t.impl.strides[d] * t.impl.sizes[d]
	}
	strides = append(strides, t.impl.strides[d:]...)
	_ = res.setSizesAndStrides(sizes, strides)
	return &Tensor[T]{impl: res}, nil
}

// Expand broadcasts the tensor to sizes (right-aligned; -1 keeps the dim)
// as a zero-copy view with stride=0 on broadcast dims.
func (t *Tensor[T]) Expand(sizes ...int) (*Tensor[T], error) {
	n := len(t.impl.sizes)
	if len(sizes) < n {
		return nil, fmt.Errorf("%w: expand to %d dims from %d dims", ErrShapeMismatch, len(sizes), n)
	}
	out := make([]int, len(sizes))
	strides := make([]int, len(sizes))
	for i := len(sizes) - 1; i >= 0; i-- {
		src := i - (len(sizes) - n)
		s := sizes[i]
		if s == -1 && src >= 0 {
			s = t.impl.sizes[src]
		}
		if s < 0 {
			return nil, fmt.Errorf("%w: expand negative size %d", ErrShapeMismatch, sizes[i])
		}
		switch {
		case src < 0:
			out[i], strides[i] = s, 0 // 新前导维，广播
		case t.impl.sizes[src] == s:
			out[i], strides[i] = s, t.impl.strides[src]
		case t.impl.sizes[src] == 1:
			out[i], strides[i] = s, 0 // 广播维 stride=0
		default:
			return nil, fmt.Errorf("%w: expand size %d at dim %d from %d", ErrShapeMismatch, sizes[i], i-(len(sizes)-n), t.impl.sizes[src])
		}
	}
	res := &tensorImpl[T]{data: t.impl.data, offset: t.impl.offset}
	if err := res.setSizesAndStrides(out, strides); err != nil {
		return nil, err
	}
	return &Tensor[T]{impl: res}, nil
}

// Contiguous returns t itself when already contiguous, otherwise a real
// copy in contiguous row-major layout.
func (t *Tensor[T]) Contiguous() *Tensor[T] {
	if t.impl.contig {
		return t
	}
	return &Tensor[T]{impl: t.cloneImpl()}
}
