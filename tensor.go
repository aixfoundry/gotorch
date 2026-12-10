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

// Set_ replaces t's contents, shape and (within T) dtype with source's by
// content copy (aten::set_.source). torch set_ swaps the underlying Storage
// (probe: self_.data_ptr == src.data_ptr after set_, pre-existing views of
// self keep the old storage) — this repo has no storage object to swap, so
// the semantic 裁量 is a logical content copy: t keeps its data slice (views
// of t keep seeing it) while data/shape/dtype-of-source overwrite the
// logical tensor. torch also rejects dtype-crossing set_ ("Could not set
// tensor of type long int to a tensor of type float"): T fixes the dtype at
// compile time, so Set_ only accepts a source of the same T. Graph-safe like
// the in-place family: a grad-tracked t is rejected (no version counter to
// keep saved tensors coherent through a shape/data change).
func (t *Tensor[T]) Set_(source *Tensor[T]) (*Tensor[T], error) {
	if err := inplaceGuard("set_", t); err != nil {
		return nil, err
	}
	// Logical copy through writeFlat keeps non-contiguous t coherent.
	if t.impl.numel == source.impl.numel {
		i := 0
		for v := range source.iterSeq() {
			t.writeFlat(i, v)
			i++
		}
	} else {
		data := make([]T, source.impl.numel)
		copy(data, source.impl.data)
		if err := t.impl.setSizesAndStrides(append([]int(nil), source.impl.sizes...), nil); err != nil {
			return nil, err
		}
		t.impl.data = data
		t.impl.offset = 0
	}
	return t, nil
}

// Resize_ resizes t in place to the given sizes (aten::resize_), returning
// self. Shrinking keeps the leading elements (probe: arange(6).resize_(2) →
// [0,1]); growing zero-fills the new tail (arange(2).resize_(4) →
// [0,1,0,0]); same-size is a no-op shape-wise. Negative sizes error (torch:
// integer multiplication overflow probe). Graph-safe like Set_ (torch:
// "cannot resize variables that require grad").
func (t *Tensor[T]) Resize_(sizes ...int) (*Tensor[T], error) {
	if err := inplaceGuard("resize_", t); err != nil {
		return nil, err
	}
	for _, s := range sizes {
		if s < 0 {
			return nil, fmt.Errorf("%w: resize_ negative size %d", ErrShapeMismatch, s)
		}
	}
	n := product(sizes)
	switch {
	case n < t.impl.numel: // shrink: keep the leading logical elements
		data := make([]T, n)
		i := 0
		for v := range t.iterSeq() {
			if i == n {
				break
			}
			data[i] = v
			i++
		}
		t.impl.data = data
		t.impl.offset = 0
	case n > t.impl.numel: // grow: contig copy + zero-filled tail
		data := make([]T, n)
		copy(data, t.impl.data[t.impl.offset:t.impl.offset+t.impl.numel])
		t.impl.data = data
		t.impl.offset = 0
	}
	if err := t.impl.setSizesAndStrides(sizes, nil); err != nil {
		return nil, err
	}
	return t, nil
}

// ChunkCat concatenates per-tensor chunks along dim (aten::_chunk_cat,
// "chunk then cat" fused op). Probe-pinned semantics (torch 2.12.1): t is
// chunked into num_chunks along dim (ceil split like Chunk); per chunk j the
// tensors' j-th chunks are Cat-ed along dim; the output stacks those cats
// along dim as well — shapes:
//   - dim == 0: cat of chunk-j slices stays 2-D-less; output is
//     (num_chunks, max_numel) where row j is the flattened chunk-j cat,
//     zero-padded to the max chunk numel (torch pads uneven chunks with
//     zeros: A(2,2)+C(3,2) nc=2 dim=0 → (2,6) with a zero tail).
//   - dim > 0: output is sizes[:dim] + (num_chunks, max_width) where the
//     [j] slice is row k of the chunk-j cat, zero-padded to max_width.
//
// num_chunks must be positive ("_chunk_cat expects positive num_chunks"),
// the list non-empty ("_chunk_cat expects a non-empty input tensor list"),
// and dims before dim must match across tensors ("_chunk_cat expects same
// sizes of 0,...,dim-1 dimensions"). Backward: torch has no derivative for
// _chunk_cat (probe: "derivative for aten::_chunk_cat is not implemented")
// — no graph here either.
func ChunkCat[T DType](tensors []*Tensor[T], numChunks, dim int) (*Tensor[T], error) {
	if len(tensors) == 0 {
		return nil, fmt.Errorf("%w: _chunk_cat expects a non-empty input tensor list", ErrShapeMismatch)
	}
	if numChunks <= 0 {
		return nil, fmt.Errorf("%w: _chunk_cat expects positive num_chunks", ErrShapeMismatch)
	}
	rank := len(tensors[0].impl.sizes)
	d := normDim(dim, rank)
	if d < 0 {
		return nil, fmt.Errorf("%w: _chunk_cat dim %d of rank %d", ErrDimInvalid, dim, rank)
	}
	for _, t := range tensors {
		if len(t.impl.sizes) != rank {
			return nil, fmt.Errorf("%w: _chunk_cat rank %d vs %d", ErrShapeMismatch, len(t.impl.sizes), rank)
		}
		for i := range d {
			if t.impl.sizes[i] != tensors[0].impl.sizes[i] {
				return nil, fmt.Errorf("%w: _chunk_cat expects same sizes of 0,...,%d dimensions for all tensors", ErrShapeMismatch, d-1)
			}
		}
	}
	// Per chunk j: cat the j-th chunk of every tensor along d. torch chunks
	// EACH tensor by its own ceil(size_d/num_chunks) (probe: A(2,2)+C(3,2)
	// nc=2 → A0=(1,2) cat C0=(2,2)); per-chunk widths may differ per tensor.
	type chunkCat struct {
		cat   *Tensor[T] // cat of the j-th chunks (nil for an empty chunk)
		valid bool       // any tensor contributed to chunk j
	}
	chunks := make([]chunkCat, numChunks)
	width := 0
	maxNumel := 0
	for j := range numChunks {
		var parts []*Tensor[T]
		for _, t := range tensors {
			ts := t.impl.sizes[d]
			tChunk := (ts + numChunks - 1) / numChunks
			start := j * tChunk
			if start >= ts {
				continue // empty chunk for this tensor
			}
			c, err := t.Narrow(d, start, min(tChunk, ts-start))
			if err != nil {
				return nil, err
			}
			parts = append(parts, c)
		}
		if len(parts) == 0 {
			continue
		}
		cat, err := Cat(parts, d)
		if err != nil {
			return nil, err
		}
		chunks[j] = chunkCat{cat: cat, valid: true}
		if d == 0 {
			maxNumel = max(maxNumel, cat.impl.numel)
		} else {
			width = max(width, cat.impl.sizes[d])
		}
	}
	// Assemble: dim==0 → (nc, maxNumel) flat-padded rows; dim>0 →
	// sizes[:d] + (nc, width) padded rows.
	rowLen := width
	if d == 0 {
		rowLen = maxNumel
	}
	outSizes := append([]int(nil), tensors[0].impl.sizes[:d]...)
	outSizes = append(outSizes, numChunks, rowLen)
	data := make([]T, product(outSizes))
	// stride between consecutive (prefix-lane) rows of the output's tail.
	laneStride := numChunks * rowLen
	for j := range numChunks {
		if !chunks[j].valid {
			continue // zeros stay
		}
		cat := chunks[j].cat
		// source lanes: for d==0 one lane (whole cat); else cat.sizes[:d].
		srcLanes := product(cat.impl.sizes[:d])
		inner := cat.impl.sizes[d]
		trailing := 1
		for _, s := range cat.impl.sizes[d+1:] {
			trailing *= s
		}
		if d == 0 {
			// flat row: no dim decomposition — the whole cat is the row.
			srcLanes, inner, trailing = 1, cat.impl.numel, 1
		}
		for lane := range srcLanes {
			for i := range inner {
				for tr := range trailing {
					src := lane*inner*trailing + i*trailing + tr
					dst := lane*laneStride + j*rowLen + i*trailing + tr
					data[dst] = cat.impl.data[cat.impl.offset+src]
				}
			}
		}
	}
	return tensorFrom(data, outSizes)
}

// ChunkCat is the method form of ChunkCat.
func (t *Tensor[T]) ChunkCat(others []*Tensor[T], numChunks, dim int) (*Tensor[T], error) {
	return ChunkCat(append([]*Tensor[T]{t}, others...), numChunks, dim)
}
