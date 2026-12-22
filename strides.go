package gotorch

import (
	"fmt"
	"slices"
)

// shared map/reverse-map helpers for stride-based batched kernels.

// scalarTensor wraps one value as a 0-dim tensor.
func scalarTensor[T DType](v T) *Tensor[T] {
	impl := &TensorImpl[T]{Data: []T{v}}
	// setSizesAndStrides 不会失败：空 sizes。
	_ = impl.SetSizesAndStrides([]int{}, nil)
	return &Tensor[T]{Impl: impl}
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
func FlatValue[T DType](t *Tensor[T], flat int) T {
	return t.Impl.Data[t.Impl.Offset+revMapOffset(t.Impl.Sizes, t.Impl.Strides, flat)]
}

// contigStrides returns the row-major contiguous strides for sizes.
func ContigStrides(sizes []int) []int {
	strides := make([]int, len(sizes))
	acc := 1
	for i := len(sizes) - 1; i >= 0; i-- {
		strides[i] = acc
		acc *= sizes[i]
	}
	return strides
}

// as_strided family (aten::as_strided / as_strided_copy / as_strided_scatter).
// Pinned by probes on torch 2.12.1 CPU: negative strides and negative
// storage offsets are rejected; an offset beyond the required storage span
// ("sizes/strides/offset requiring storage of N") is rejected; overlapping
// views (duplicate storage cells) are legal and as_strided backward
// scatter-ADDS into every storage cell the view maps (overlap grad
// [1,2,1] probe).

// asStridedCheck validates size/stride/offset against torch's rules.
func asStridedCheck[T DType](t *Tensor[T], sizes, strides []int, offset int) error {
	for _, s := range sizes {
		if s < 0 {
			return fmt.Errorf("%w: as_strided negative size %d", ErrShapeMismatch, s)
		}
	}
	if len(sizes) != len(strides) {
		return fmt.Errorf("%w: as_strided %d strides for %d dims", ErrShapeMismatch, len(strides), len(sizes))
	}
	if offset < 0 {
		return fmt.Errorf("%w: as_strided: invalid storage offset %d", ErrShapeMismatch, offset)
	}
	for _, st := range strides {
		if st < 0 {
			return fmt.Errorf("%w: as_strided: negative strides are not supported, got %v", ErrShapeMismatch, strides)
		}
	}
	// torch setStorage 判据：offset + Σ(sizes[i]-1)*strides[i] + 1（probe:
	// (4,4),(1,1) 于 5 元素存储需 7 元素，含重叠组合；per-dim max 不够）。
	need := 0
	for i := range sizes {
		if sizes[i] > 0 {
			need += (sizes[i] - 1) * strides[i]
		}
	}
	need += offset + 1
	if need > len(t.Impl.Data)-t.Impl.Offset {
		return fmt.Errorf("%w: as_strided sizes %v strides %v storage offset %d requiring a storage size of %d is out of bounds for storage of size %d",
			ErrShapeMismatch, sizes, strides, offset, need, len(t.Impl.Data)-t.Impl.Offset)
	}
	return nil
}

// asStridedView builds the zero-copy view impl (no graph node).
func asStridedView[T DType](t *Tensor[T], sizes, strides []int, offset int) *Tensor[T] {
	res := &TensorImpl[T]{Dev: t.Impl.Dev, Data: t.Impl.Data, Offset: t.Impl.Offset + offset}
	_ = res.SetSizesAndStrides(sizes, strides)
	return &Tensor[T]{Impl: res}
}

// asStridedBackward scatter-adds the gradient into a zero tensor of the
// base shape at every storage cell the view maps (torch AsStridedBackward).
func asStridedBackward[T DType](g *Tensor[T], base *Tensor[T], sizes, strides []int, offset int) (*Tensor[T], error) {
	out, err := Zeros[T](base.Impl.Sizes...)
	if err != nil {
		return nil, err
	}
	v := asStridedView(base, sizes, strides, offset)
	add := arith[T]().add
	idx := make([]int, len(sizes))
	for i := range product(sizes) {
		off := 0
		for j := range sizes {
			off += idx[j] * strides[j]
		}
		p := v.Impl.Offset + off
		out.Impl.Data[p] = add(out.Impl.Data[p], flatValue(g, i))
		for j := len(sizes) - 1; j >= 0; j-- {
			idx[j]++
			if idx[j] < sizes[j] {
				break
			}
			idx[j] = 0
		}
	}
	return out, nil
}

// AsStrided returns a zero-copy view of t with the given sizes, strides and
// storage offset (aten::as_strided). The offset is relative to t's own
// storage offset. Backward scatter-adds into the mapped cells.
func (t *Tensor[T]) AsStrided(sizes, strides []int, offset int) (*Tensor[T], error) {
	if err := asStridedCheck(t, sizes, strides, offset); err != nil {
		return nil, err
	}
	return record("AsStrided", []*Tensor[T]{t},
		func() (*Tensor[T], error) { return asStridedView(t, sizes, strides, offset), nil },
		func(g, _ *Tensor[T]) ([]*Tensor[T], error) {
			ga, err := asStridedBackward(g, t, sizes, strides, offset)
			return []*Tensor[T]{ga}, err
		})
}

// AsStrided is the function form of (*Tensor[T]).AsStrided.
func AsStrided[T DType](t *Tensor[T], sizes, strides []int, offset int) (*Tensor[T], error) {
	return t.AsStrided(sizes, strides, offset)
}

// AsStridedCopy returns a materialized contiguous copy of the as_strided
// view (aten::as_strided_copy); overlapping cells are read once per logical
// element, not accumulated. Backward reads grad by logical position and
// scatter-adds into the mapped cells.
func (t *Tensor[T]) AsStridedCopy(sizes, strides []int, offset int) (*Tensor[T], error) {
	if err := asStridedCheck(t, sizes, strides, offset); err != nil {
		return nil, err
	}
	return record("AsStridedCopy", []*Tensor[T]{t},
		func() (*Tensor[T], error) {
			return &Tensor[T]{Impl: asStridedView(t, sizes, strides, offset).CloneImpl()}, nil
		},
		func(g, _ *Tensor[T]) ([]*Tensor[T], error) {
			ga, err := asStridedBackward(g, t, sizes, strides, offset)
			return []*Tensor[T]{ga}, err
		})
}

// AsStridedCopy is the function form of (*Tensor[T]).AsStridedCopy.
func AsStridedCopy[T DType](t *Tensor[T], sizes, strides []int, offset int) (*Tensor[T], error) {
	return t.AsStridedCopy(sizes, strides, offset)
}

// AsStridedScatter writes src into the as_strided view position of t and
// returns a NEW tensor; t itself is never modified (aten::as_strided_scatter,
// pinned by probe). src must have exactly the view's shape.
func (t *Tensor[T]) AsStridedScatter(src *Tensor[T], sizes, strides []int, offset int) (*Tensor[T], error) {
	if err := asStridedCheck(t, sizes, strides, offset); err != nil {
		return nil, err
	}
	if !slices.Equal(src.Impl.Sizes, sizes) {
		return nil, fmt.Errorf("%w: as_strided_scatter src %v, want %v", ErrShapeMismatch, src.Impl.Sizes, sizes)
	}
	return record("AsStridedScatter", []*Tensor[T]{t, src},
		func() (*Tensor[T], error) {
			out := t.Clone()
			v := asStridedView(out, sizes, strides, offset)
			copyStrided(v, src)
			return out, nil
		},
		func(g, _ *Tensor[T]) ([]*Tensor[T], error) {
			// torch pin: grad to t is zero on the overwritten view cells and
			// passthrough elsewhere; grad to src is the view region of g.
			gt := scatterViewZero(g, t, sizes, strides, offset)
			gsrc, err := asStridedBackward(g, t, sizes, strides, offset)
			if err != nil {
				return nil, err
			}
			return []*Tensor[T]{gt, gsrc}, nil
		})
}

// AsStridedScatter is the function form of (*Tensor[T]).AsStridedScatter.
func AsStridedScatter[T DType](t, src *Tensor[T], sizes, strides []int, offset int) (*Tensor[T], error) {
	return t.AsStridedScatter(src, sizes, strides, offset)
}

// copyStrided writes every logical element of src into dst (which must have
// the same shape), stride-aware on both sides.
func copyStrided[T DType](dst, src *Tensor[T]) {
	idx := make([]int, len(src.Impl.Sizes))
	for range product(src.Impl.Sizes) {
		do, so := 0, 0
		for j := range idx {
			do += idx[j] * dst.Impl.Strides[j]
			so += idx[j] * src.Impl.Strides[j]
		}
		dst.Impl.Data[dst.Impl.Offset+do] = src.Impl.Data[src.Impl.Offset+so]
		for j := len(idx) - 1; j >= 0; j-- {
			idx[j]++
			if idx[j] < src.Impl.Sizes[j] {
				break
			}
			idx[j] = 0
		}
	}
}

// scatterViewZero builds grad for the scatter's base input: passthrough (g)
// on cells the view does NOT cover, zero on cells it does (they were
// overwritten; torch AsStridedScatterBackward pin).
func scatterViewZero[T DType](g, base *Tensor[T], sizes, strides []int, offset int) *Tensor[T] {
	covered := make(map[int]bool)
	voff := base.Impl.Offset + offset
	idx := make([]int, len(sizes))
	for range product(sizes) {
		off := 0
		for j := range idx {
			off += idx[j] * strides[j]
		}
		covered[voff+off] = true
		for j := len(sizes) - 1; j >= 0; j-- {
			idx[j]++
			if idx[j] < sizes[j] {
				break
			}
			idx[j] = 0
		}
	}
	out, err := Zeros[T](base.Impl.Sizes...)
	if err != nil {
		return out
	}
	// 逐逻辑元素：视图覆盖的单元保持 0，其余从 g 透传。
	idx = make([]int, len(base.Impl.Sizes))
	for i := range base.Impl.Numel {
		off := 0
		for j := range idx {
			off += idx[j] * base.Impl.Strides[j]
		}
		if !covered[base.Impl.Offset+off] {
			out.Impl.Data[revMapOffset(base.Impl.Sizes, out.Impl.Strides, i)] = flatValue(base, i)
		}
		for j := len(idx) - 1; j >= 0; j-- {
			idx[j]++
			if idx[j] < base.Impl.Sizes[j] {
				break
			}
			idx[j] = 0
		}
	}
	_ = g
	return out
}

// contigStrides is the package-internal spelling of ContigStrides (extension packages
// call the exported form); thin shell keeps in-package call sites unchanged.
func contigStrides(sizes []int) []int {
	return ContigStrides(sizes)
}

// flatValue is the package-internal spelling of FlatValue (extension
// packages call the exported form); thin shell keeps in-package call
// sites unchanged.
func flatValue[T DType](t *Tensor[T], flat int) T { return FlatValue(t, flat) }
