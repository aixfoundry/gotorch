package gotorch

import (
	"fmt"
)

// View returns a view with the same strides-compatible shape; -1 infers
// one dimension. Requires a contiguous tensor (PyTorch view semantics).
// Shares the same impl data; no re-slicing, only offset+strides.
// Backward reshapes the gradient back to the source shape (view backward).
func (t *Tensor[T]) View(sizes ...int) (*Tensor[T], error) {
	src := t.Impl.Sizes
	if tracingMode {
		TraceAttrs("shape", append([]int{}, sizes...))
	}
	return record("View", []*Tensor[T]{t},
		func() (*Tensor[T], error) { return t.viewInto(sizes...) },
		func(g, _ *Tensor[T]) ([]*Tensor[T], error) {
			ga, err := viewBackward(g, src)
			return []*Tensor[T]{ga}, err
		})
}

// View is the function form of (*Tensor[T]).View.
func View[T DType](t *Tensor[T], sizes ...int) (*Tensor[T], error) { return t.View(sizes...) }

// viewBackward reshapes a possibly non-contiguous gradient back to src via
// a contiguous copy + reshape (PyTorch view backward = reshape(grad)).
func viewBackward[T DType](g *Tensor[T], src []int) (*Tensor[T], error) {
	return g.Contiguous().Reshape(src...)
}

// viewInto is the P1 view body, extracted for the record closure.
func (t *Tensor[T]) viewInto(sizes ...int) (*Tensor[T], error) {
	if !t.Impl.Contig && t.Impl.Numel != 0 {
		return nil, fmt.Errorf("%w: view on non-contiguous tensor", ErrViewIncompatible)
	}
	out, err := inferSizes(sizes, t.Impl.Numel)
	if err != nil {
		return nil, err
	}
	res := &TensorImpl[T]{Dev: t.Impl.Dev, Data: t.Impl.Data, Offset: t.Impl.Offset}
	if err := res.SetSizesAndStrides(out, nil); err != nil {
		return nil, err
	}
	return &Tensor[T]{Impl: res}, nil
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
// Backward reshapes the gradient back to the source shape.
func (t *Tensor[T]) Reshape(sizes ...int) (*Tensor[T], error) {
	src := t.Impl.Sizes
	if tracingMode {
		TraceAttrs("shape", append([]int{}, sizes...))
	}
	return record("Reshape", []*Tensor[T]{t},
		func() (*Tensor[T], error) { return t.reshapeInto(sizes...) },
		func(g, _ *Tensor[T]) ([]*Tensor[T], error) {
			ga, err := viewBackward(g, src)
			return []*Tensor[T]{ga}, err
		})
}

// Reshape is the function form of (*Tensor[T]).Reshape.
func Reshape[T DType](t *Tensor[T], sizes ...int) (*Tensor[T], error) { return t.Reshape(sizes...) }

// reshapeInto is the P1 reshape body, extracted for the record closure.
func (t *Tensor[T]) reshapeInto(sizes ...int) (*Tensor[T], error) {
	if v, err := t.View(sizes...); err == nil {
		return v, nil
	}
	out, err := inferSizes(sizes, t.Impl.Numel)
	if err != nil {
		return nil, err
	}
	res := &Tensor[T]{Impl: t.CloneImpl()}
	// cloneImpl 已是同 shape；这里重建目标 shape 的连续拷贝。
	if err := res.Impl.SetSizesAndStrides(out, nil); err != nil {
		return nil, err
	}
	return res, nil
}

// Transpose swaps dimensions dim0 and dim1 as a zero-copy view (strides swap).
// Backward transposes the gradient back with the same dims.
func (t *Tensor[T]) Transpose(dim0, dim1 int) (*Tensor[T], error) {
	n := len(t.Impl.Sizes)
	i, j := normDim(dim0, n), normDim(dim1, n)
	TraceAttrs("d0", int64(i), "d1", int64(j))
	return record("Transpose", []*Tensor[T]{t},
		func() (*Tensor[T], error) {
			if i < 0 || j < 0 {
				return nil, fmt.Errorf("%w: transpose dims %d,%d of %d-dim tensor", ErrDimInvalid, dim0, dim1, n)
			}
			return t.withDimsSwapped(i, j), nil
		},
		func(g, _ *Tensor[T]) ([]*Tensor[T], error) {
			ga, err := g.Transpose(dim0, dim1)
			return []*Tensor[T]{ga}, err
		},
		// jvp：tangent 同维交换（dim 参数经闭包覆盖注册表）。
		func(_, tans []*Tensor[T], _ *Tensor[T]) (*Tensor[T], error) {
			return tans[0].Transpose(dim0, dim1)
		})
}

// Transpose is the function form of (*Tensor[T]).Transpose.
func Transpose[T DType](t *Tensor[T], dim0, dim1 int) (*Tensor[T], error) {
	return t.Transpose(dim0, dim1)
}

// withDimsSwapped builds the swapped-dims view impl.
func (t *Tensor[T]) withDimsSwapped(i, j int) *Tensor[T] {
	res := &TensorImpl[T]{Dev: t.Impl.Dev, Data: t.Impl.Data, Offset: t.Impl.Offset}
	sizes := append([]int(nil), t.Impl.Sizes...)
	strides := append([]int(nil), t.Impl.Strides...)
	sizes[i], sizes[j] = sizes[j], sizes[i]
	strides[i], strides[j] = strides[j], strides[i]
	// setSizesAndStrides 不会失败：输入是合法 sizes/strides 对。
	_ = res.SetSizesAndStrides(sizes, strides)
	return &Tensor[T]{Impl: res}
}

// T returns the 2D transpose view. Non-2D tensors error, matching aten::t.
// Backward is the same transpose (self-inverse).
func (t *Tensor[T]) T() (*Tensor[T], error) {
	src := t
	return record("T", []*Tensor[T]{t},
		func() (*Tensor[T], error) {
			if len(src.Impl.Sizes) != 2 {
				return nil, fmt.Errorf("%w: t() expects 2 dims, got %d", ErrDimInvalid, len(src.Impl.Sizes))
			}
			return src.withDimsSwapped(0, 1), nil
		},
		func(g, _ *Tensor[T]) ([]*Tensor[T], error) {
			ga, err := g.T()
			return []*Tensor[T]{ga}, err
		})
}

// Squeeze removes all size-1 dims when dim is nil, or the one given dim.
// Zero-copy view. Backward unsqueezes the dropped dims back.
func (t *Tensor[T]) Squeeze(dim ...int) (*Tensor[T], error) {
	src := t.Impl.Sizes
	if tracingMode {
		TraceAttrs("dims", append([]int{}, dim...))
	}
	return record("Squeeze", []*Tensor[T]{t},
		func() (*Tensor[T], error) { return t.squeezeInto(dim...) },
		func(g, _ *Tensor[T]) ([]*Tensor[T], error) {
			ga, err := unsqueezeDropped(g, src, dim)
			return []*Tensor[T]{ga}, err
		},
		// jvp：tangent 同 dim squeeze。
		func(_, tans []*Tensor[T], _ *Tensor[T]) (*Tensor[T], error) {
			return tans[0].Squeeze(dim...)
		})
}

// Squeeze is the function form of (*Tensor[T]).Squeeze.
func Squeeze[T DType](t *Tensor[T], dim ...int) (*Tensor[T], error) { return t.Squeeze(dim...) }

// squeezeInto is the P1 squeeze body, extracted for the record closure.
func (t *Tensor[T]) squeezeInto(dim ...int) (*Tensor[T], error) {
	n := len(t.Impl.Sizes)
	var drop map[int]bool
	if len(dim) == 0 {
		drop = map[int]bool{}
		for i, s := range t.Impl.Sizes {
			if s == 1 {
				drop[i] = true
			}
		}
	} else {
		d := normDim(dim[0], n)
		if d < 0 {
			return nil, fmt.Errorf("%w: squeeze dim %d of %d-dim tensor", ErrDimInvalid, dim[0], n)
		}
		if t.Impl.Sizes[d] != 1 {
			return t, nil // squeezing a non-1 dim is a no-op in PyTorch
		}
		drop = map[int]bool{d: true}
	}
	res := &TensorImpl[T]{Dev: t.Impl.Dev, Data: t.Impl.Data, Offset: t.Impl.Offset}
	sizes := make([]int, 0, n)
	strides := make([]int, 0, n)
	for i := range t.Impl.Sizes {
		if !drop[i] {
			sizes = append(sizes, t.Impl.Sizes[i])
			strides = append(strides, t.Impl.Strides[i])
		}
	}
	// setSizesAndStrides 不会失败：源合法。
	_ = res.SetSizesAndStrides(sizes, strides)
	return &Tensor[T]{Impl: res}, nil
}

// unsqueezeDropped re-inserts the size-1 dims that squeeze removed, using
// the source shape and the same dim selection rule.
func unsqueezeDropped[T DType](g *Tensor[T], src []int, dim []int) (*Tensor[T], error) {
	var drop map[int]bool
	if len(dim) == 0 {
		drop = map[int]bool{}
		for i, s := range src {
			if s == 1 {
				drop[i] = true
			}
		}
	} else {
		d := normDim(dim[0], len(src))
		if d < 0 {
			return nil, fmt.Errorf("%w: squeeze dim %d of %d-dim tensor", ErrDimInvalid, dim[0], len(src))
		}
		drop = map[int]bool{d: true}
	}
	// g 须与 keep（squeeze 输出）形状同 numel；下面按 src 逐位还原。
	gi := 0
	out := make([]int, 0, len(src))
	for i, s := range src {
		switch {
		case !drop[i]:
			if gi >= len(g.Impl.Sizes) || g.Impl.Sizes[gi] != s {
				return nil, fmt.Errorf("%w: squeeze backward grad %v for src %v", ErrShapeMismatch, g.Impl.Sizes, src)
			}
			out = append(out, s)
			gi++
		case s == 1:
			out = append(out, 1)
		default:
			out = append(out, s) // no-op squeeze dim
		}
	}
	if gi != len(g.Impl.Sizes) {
		return nil, fmt.Errorf("%w: squeeze backward grad %v for src %v", ErrShapeMismatch, g.Impl.Sizes, src)
	}
	res, err := g.View(out...)
	return res, err
}

// Unsqueeze inserts a size-1 dim at dim. Zero-copy view.
// Backward squeezes that dim out of the gradient.
func (t *Tensor[T]) Unsqueeze(dim int) (*Tensor[T], error) {
	TraceAttrs("dim", int64(dim))
	return record("Unsqueeze", []*Tensor[T]{t},
		func() (*Tensor[T], error) { return t.unsqueezeInto(dim) },
		func(g, _ *Tensor[T]) ([]*Tensor[T], error) {
			ga, err := g.Squeeze(dim)
			return []*Tensor[T]{ga}, err
		},
		// jvp：tangent 同 dim unsqueeze。
		func(_, tans []*Tensor[T], _ *Tensor[T]) (*Tensor[T], error) {
			return tans[0].Unsqueeze(dim)
		})
}

// Unsqueeze is the function form of (*Tensor[T]).Unsqueeze.
func Unsqueeze[T DType](t *Tensor[T], dim int) (*Tensor[T], error) { return t.Unsqueeze(dim) }

// unsqueezeInto is the P1 unsqueeze body, extracted for the record closure.
func (t *Tensor[T]) unsqueezeInto(dim int) (*Tensor[T], error) {
	n := len(t.Impl.Sizes)
	d := dim
	if d < 0 {
		d += n + 1
	}
	if d < 0 || d > n {
		return nil, fmt.Errorf("%w: unsqueeze dim %d of %d-dim tensor", ErrDimInvalid, dim, n)
	}
	res := &TensorImpl[T]{Dev: t.Impl.Dev, Data: t.Impl.Data, Offset: t.Impl.Offset}
	sizes := append(append([]int(nil), t.Impl.Sizes[:d]...), 1)
	sizes = append(sizes, t.Impl.Sizes[d:]...)
	strides := append(append([]int(nil), t.Impl.Strides[:d]...), 1)
	if d < n {
		strides[d] = t.Impl.Strides[d] * t.Impl.Sizes[d]
	}
	strides = append(strides, t.Impl.Strides[d:]...)
	_ = res.SetSizesAndStrides(sizes, strides)
	return &Tensor[T]{Impl: res}, nil
}

// Expand broadcasts the tensor to sizes (right-aligned; -1 keeps the dim)
// as a zero-copy view with stride=0 on broadcast dims.
// derivatives.yaml expand: self: sum_to_size(grad) — sumToShape back to src.
func (t *Tensor[T]) Expand(sizes ...int) (*Tensor[T], error) {
	src := t.Impl.Sizes
	return record("Expand", []*Tensor[T]{t},
		func() (*Tensor[T], error) { return t.expandInto(sizes) },
		func(g, _ *Tensor[T]) ([]*Tensor[T], error) {
			ga, err := sumShapeG(g, src)
			return []*Tensor[T]{ga}, err
		})
}

// Expand is the function form of (*Tensor[T]).Expand.
func Expand[T DType](t *Tensor[T], sizes ...int) (*Tensor[T], error) { return t.Expand(sizes...) }

// expandInto is the P1 expand body, extracted for the record closure.
func (t *Tensor[T]) expandInto(sizes []int) (*Tensor[T], error) {
	n := len(t.Impl.Sizes)
	if len(sizes) < n {
		return nil, fmt.Errorf("%w: expand to %d dims from %d dims", ErrShapeMismatch, len(sizes), n)
	}
	out := make([]int, len(sizes))
	strides := make([]int, len(sizes))
	for i := len(sizes) - 1; i >= 0; i-- {
		src := i - (len(sizes) - n)
		s := sizes[i]
		if s == -1 && src >= 0 {
			s = t.Impl.Sizes[src]
		}
		if s < 0 {
			return nil, fmt.Errorf("%w: expand negative size %d", ErrShapeMismatch, sizes[i])
		}
		switch {
		case src < 0:
			out[i], strides[i] = s, 0 // 新前导维，广播
		case t.Impl.Sizes[src] == s:
			out[i], strides[i] = s, t.Impl.Strides[src]
		case t.Impl.Sizes[src] == 1:
			out[i], strides[i] = s, 0 // 广播维 stride=0
		default:
			return nil, fmt.Errorf("%w: expand size %d at dim %d from %d", ErrShapeMismatch, sizes[i], i-(len(sizes)-n), t.Impl.Sizes[src])
		}
	}
	res := &TensorImpl[T]{Dev: t.Impl.Dev, Data: t.Impl.Data, Offset: t.Impl.Offset}
	if err := res.SetSizesAndStrides(out, strides); err != nil {
		return nil, err
	}
	return &Tensor[T]{Impl: res}, nil
}

// Contiguous returns t itself when already contiguous, otherwise a real
// copy in contiguous row-major layout. Backward: passthrough (identity).
func (t *Tensor[T]) Contiguous() *Tensor[T] {
	out, _ := record("Contiguous", []*Tensor[T]{t},
		func() (*Tensor[T], error) { return t.ContiguousInto(), nil },
		func(g, _ *Tensor[T]) ([]*Tensor[T], error) { return []*Tensor[T]{g}, nil })
	return out
}

// Contiguous is the function form of (*Tensor[T]).Contiguous.
func Contiguous[T DType](t *Tensor[T]) *Tensor[T] { return t.Contiguous() }

// contiguousInto is the P1 contiguous body, extracted for the record closure.
// Offset>0 的自然 strides 视图（narrow batch 段）对裸读 Impl.Data 的消费方
// 是错段（c10 连续性判据不含 offset，torch 消费方带 storage_offset 而
// gotorch 大量 raw Data 读取不带）——物化到 Offset 0（convTranspose2d
// narrow_b 对拍钉：forward 整段读错）。数值恒等重排。
func (t *Tensor[T]) ContiguousInto() *Tensor[T] {
	if t.Impl.Contig && t.Impl.Offset == 0 {
		return t
	}
	return &Tensor[T]{Impl: t.CloneImpl()}
}

// Clone returns a new tensor with copied storage. Backward: passthrough.
func (t *Tensor[T]) Clone() *Tensor[T] {
	out, _ := record("Clone", []*Tensor[T]{t},
		func() (*Tensor[T], error) { return &Tensor[T]{Impl: t.CloneImpl()}, nil },
		func(g, _ *Tensor[T]) ([]*Tensor[T], error) { return []*Tensor[T]{g}, nil })
	return out
}

// Clone is the function form of (*Tensor[T]).Clone.
func Clone[T DType](t *Tensor[T]) *Tensor[T] { return t.Clone() }
