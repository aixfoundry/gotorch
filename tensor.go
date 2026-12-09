// Package gotorch transcribes the PyTorch tensor core to pure Go.
// P1: Tensor handle + shared impl, views, broadcasting, elementwise ops,
// matmul and reductions. Zero third-party dependencies (AGENTS.md).
package gotorch

import (
	"errors"
	"fmt"
)

// ErrShapeMismatch is returned when shapes are incompatible for an operation.
var ErrShapeMismatch = errors.New("gotorch: shape mismatch")

// ErrDimInvalid is returned when a dimension index or count is invalid.
var ErrDimInvalid = errors.New("gotorch: invalid dimension")

// ErrViewIncompatible is returned when a view cannot express the requested
// shape with the current strides.
var ErrViewIncompatible = errors.New("gotorch: view not compatible")

// DType is the compile-time dtype constraint; runtime dtype info is carried
// by the type parameter, no ScalarType table (docs/01-tensor.md). Complex
// dtypes (complex64/complex128, matching torch complex storage) are admitted
// so the FFT family can return complex tensors; elementwise arithmetic on
// complex falls back to runtime rejection in arith-based kernels (the FFT
// kernels themselves use math/cmplx directly).
type DType interface {
	~float32 | ~float64 | ~int64 | ~bool | ~complex64 | ~complex128
}

// Tensor is a lightweight handle; sharing impl is view semantics.
// Copying a Tensor is cheap and shares data, like PyTorch's intrusive_ptr.
type Tensor[T DType] struct {
	impl *tensorImpl[T]
}

// tensorImpl holds the shared storage (equivalent of Storage), offset,
// sizes and strides. Views share the same data slice via offset+strides,
// never re-slicing.
type tensorImpl[T DType] struct {
	data    []T // shared storage
	offset  int // storage_offset in elements
	sizes   []int
	strides []int
	numel   int
	contig  bool // cached flag, recomputed in setSizesAndStrides

	// Autograd meta (docs/architecture/03-autograd.md AutogradMeta), flat on
	// the impl: grad is nil until Backward runs; gradFn != nil means
	// non-leaf; requiresGrad marks a leaf that needs gradients. Version
	// counts in-place writes; P2 has no bump points (no in-place ops and
	// view+inplace+grad is unsupported) — bump in every in-place kernel
	// when P3 adds one.
	grad         *Tensor[T]
	gradFn       *Node[T]
	requiresGrad bool
	version      int
}

// newImpl builds an impl over data with the given sizes and default
// contiguous strides.
func newImpl[T DType](data []T, sizes []int) (*tensorImpl[T], error) {
	impl := &tensorImpl[T]{data: data}
	if err := impl.setSizesAndStrides(sizes, nil); err != nil {
		return nil, err
	}
	return impl, nil
}

// setSizesAndStrides sets sizes and strides (nil strides => contiguous
// default) and recomputes the contiguous cache bit.
func (t *tensorImpl[T]) setSizesAndStrides(sizes, strides []int) error {
	n := len(sizes)
	if len(strides) > 0 && len(strides) != n {
		return fmt.Errorf("%w: %d strides for %d dims", ErrShapeMismatch, len(strides), n)
	}
	numel := 1
	for _, s := range sizes {
		if s < 0 {
			return fmt.Errorf("%w: negative size %d", ErrShapeMismatch, s)
		}
		numel *= s
	}
	// Numel==0 恒 contiguous（Contiguity.h 判据）；否则按判据验证。
	contig := numel == 0 || n == 0
	if !contig {
		def := make([]int, n)
		acc := 1
		for i := n - 1; i >= 0; i-- {
			def[i] = acc
			acc *= sizes[i]
		}
		if strides == nil {
			strides = def
			contig = true // 默认连续 strides 必然满足判据
		} else {
			// 从后往前：size==1 的维跳过，其余维 stride 须等于 expected
			//（初值 1，随遍历累乘）——c10 compute_contiguous 判据。
			contig = true
			expected := 1
			for i := n - 1; i >= 0; i-- {
				if sizes[i] == 1 {
					continue
				}
				if strides[i] != expected {
					contig = false
					break
				}
				expected *= sizes[i]
			}
		}
	}
	if strides == nil {
		strides = make([]int, n)
	}
	t.sizes = append(t.sizes[:0], sizes...)
	t.strides = append(t.strides[:0], strides...)
	t.numel = numel
	t.contig = contig
	return nil
}

// storageLen returns the required storage length for offset+strided access.
func (t *tensorImpl[T]) storageLen() int {
	if t.numel == 0 {
		return 0
	}
	last := 0
	for i := range t.sizes {
		if t.sizes[i] > 0 {
			end := t.offset + t.strides[i]*(t.sizes[i]-1) + 1
			if end > last {
				last = end
			}
		}
	}
	return last
}

// New creates a tensor from data (sharing the caller's backing array,
// equivalent of from_blob) with the given sizes. Length must match numel.
func New[T DType](data []T, sizes ...int) (*Tensor[T], error) {
	impl, err := newImpl(data, sizes)
	if err != nil {
		return nil, err
	}
	numel := impl.numel
	if numel != len(data) {
		return nil, fmt.Errorf("%w: %d elements for sizes %v (numel %d)", ErrShapeMismatch, len(data), sizes, numel)
	}
	return &Tensor[T]{impl: impl}, nil
}

// Zeros creates a zero-filled tensor of the given sizes.
func Zeros[T DType](sizes ...int) (*Tensor[T], error) {
	impl, err := newImpl(make([]T, product(sizes)), sizes)
	if err != nil {
		return nil, err
	}
	return &Tensor[T]{impl: impl}, nil
}

// Ones creates a one-filled tensor of the given sizes.
func Ones[T DType](sizes ...int) (*Tensor[T], error) {
	var one T
	switch any(one).(type) {
	case bool:
		one = any(true).(T)
	case float32:
		one = any(float32(1)).(T)
	case float64:
		one = any(float64(1)).(T)
	default:
		one = any(int64(1)).(T)
	}
	return Full(one, sizes...)
}

// Full creates a tensor of the given sizes filled with value.
func Full[T DType](value T, sizes ...int) (*Tensor[T], error) {
	data := make([]T, product(sizes))
	for i := range data {
		data[i] = value
	}
	impl, err := newImpl(data, sizes)
	if err != nil {
		return nil, err
	}
	return &Tensor[T]{impl: impl}, nil
}

// Data returns the shared backing slice; no copy is made. Only valid on a
// contiguous tensor (non-contiguous views read through Index/Item instead).
// For a strided view the result is the storage-ordered window starting at the
// offset, clamped to the storage bounds — overlapping views (numel > storage)
// return the shorter storage slice, never a panic; use Contiguous().Data()
// for logical-order elements.
func (t *Tensor[T]) Data() []T {
	if t.impl.contig && t.impl.offset == 0 {
		return t.impl.data
	}
	end := t.impl.offset + t.impl.numel
	if end > len(t.impl.data) {
		end = len(t.impl.data)
	}
	return t.impl.data[t.impl.offset:end]
}

// Shape returns the tensor sizes (do not mutate).
func (t *Tensor[T]) Shape() []int { return t.impl.sizes }

// Strides returns the tensor strides (do not mutate).
func (t *Tensor[T]) Strides() []int { return t.impl.strides }

// Numel returns the total element count.
func (t *Tensor[T]) Numel() int { return t.impl.numel }

// Dim returns the size along dimension i (negative indexes from the end).
func (t *Tensor[T]) Dim(i int) (int, error) {
	n := len(t.impl.sizes)
	j := normDim(i, n)
	if j < 0 {
		return 0, fmt.Errorf("%w: dim %d of %d-dim tensor", ErrDimInvalid, i, n)
	}
	return t.impl.sizes[j], nil
}

// Item returns the single element of a 0-dim (or numel==1) tensor.
func (t *Tensor[T]) Item() (T, error) {
	if t.impl.numel != 1 {
		var zero T
		return zero, fmt.Errorf("%w: Item on tensor with numel %d", ErrShapeMismatch, t.impl.numel)
	}
	return t.impl.data[t.impl.offset], nil
}

// Index returns the element at a multi-dim index (broadcast-safe, stride-aware).
func (t *Tensor[T]) Index(idx ...int) (T, error) {
	if len(idx) != len(t.impl.sizes) {
		var zero T
		return zero, fmt.Errorf("%w: %d indices for %d dims", ErrShapeMismatch, len(idx), len(t.impl.sizes))
	}
	off := t.impl.offset
	for i, d := range idx {
		if d < 0 || d >= t.impl.sizes[i] {
			var zero T
			return zero, fmt.Errorf("%w: index %d out of range for dim %d", ErrDimInvalid, d, i)
		}
		off += d * t.impl.strides[i]
	}
	return t.impl.data[off], nil
}

// IsContiguous reports the cached contiguity flag.
func (t *Tensor[T]) IsContiguous() bool { return t.impl.contig }

// cloneImpl allocates fresh contiguous storage holding the same logical
// elements, whatever the source strides.
func (t *Tensor[T]) cloneImpl() *tensorImpl[T] {
	data := make([]T, t.impl.numel)
	out := &tensorImpl[T]{data: data}
	// setSizesAndStrides 不会失败：sizes 复制自合法张量。
	_ = out.setSizesAndStrides(t.impl.sizes, nil)
	i := 0
	for v := range t.iterSeq() {
		data[i] = v
		i++
	}
	return out
}

// Clone returns a new tensor with copied storage.
// (moved to view.go with the other passthrough backwards)

// iterSeq yields logical elements in row-major order, stride-aware
// (naturally handles stride=0 broadcast views and offset).
func (t *Tensor[T]) iterSeq() func(yield func(T) bool) {
	return func(yield func(T) bool) {
		if t.impl.numel == 0 {
			return
		}
		idx := make([]int, len(t.impl.sizes))
		for {
			off := t.impl.offset
			for i, d := range idx {
				off += d * t.impl.strides[i]
			}
			if !yield(t.impl.data[off]) {
				return
			}
			// odometer increment
			i := len(idx) - 1
			for ; i >= 0; i-- {
				idx[i]++
				if idx[i] < t.impl.sizes[i] {
					break
				}
				idx[i] = 0
			}
			if i < 0 {
				return
			}
		}
	}
}

// product returns the product of sizes (empty => 1, the 0-dim numel).
func product(sizes []int) int {
	n := 1
	for _, s := range sizes {
		n *= s
	}
	return n
}

// normDim normalizes a possibly negative dim; returns -1 if out of range.
func normDim(dim, n int) int {
	if dim < 0 {
		dim += n
	}
	if dim < 0 || dim >= n {
		return -1
	}
	return dim
}
