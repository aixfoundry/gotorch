// Package gotorch transcribes the PyTorch tensor core to pure Go.
// P1: Tensor handle + shared impl, views, broadcasting, elementwise ops,
// matmul and reductions. Zero third-party dependencies (AGENTS.md).
package gotorch

import (
	"errors"
	"fmt"
	"os"
	"unsafe"

	igpu "github.com/aixfoundry/gotorch/internal/gpu"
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
// kernels themselves use math/cmplx directly). Float16/BFloat16 are exact
// type terms (no ~) so other uint16-derived types cannot leak in; their
// kernels decode to f32, compute, and round back RNE (torch CPU semantics).
type DType interface {
	~float32 | ~float64 | ~int64 | ~bool | ~complex64 | ~complex128 | Float16 | BFloat16
}

// Tensor is a lightweight handle; sharing impl is view semantics.
// Copying a Tensor is cheap and shares data, like PyTorch's intrusive_ptr.
type Tensor[T DType] struct {
	Impl *TensorImpl[T]
}

// TensorImpl holds the shared storage (equivalent of Storage), offset,
// sizes and strides. Views share the same data slice via offset+strides,
// never re-slicing.
type TensorImpl[T DType] struct {
	Data    []T // shared storage
	Offset  int // storage_offset in elements
	Sizes   []int
	Strides []int
	Numel   int
	Contig  bool // cached flag, recomputed in setSizesAndStrides

	// Autograd meta (docs/architecture/03-autograd.md AutogradMeta), flat on
	// the impl: grad is nil until Backward runs; gradFn != nil means
	// non-leaf; requiresGrad marks a leaf that needs gradients. Version
	// counts in-place writes; no kernel bumps it yet (view+inplace+grad is
	// unsupported) — bump in every in-place kernel once that changes.
	Grad         *Tensor[T]
	GradFn       *Node[T]
	RequiresGrad bool
	Version      int

	// gradHooks is the register_hook slot (torch AutogradMeta::hooks).
	// Read/written only on the engine goroutine, so no sync (autograd rule).
	// Never serialized: GTCH/PT IO touches only the fields above.
	gradHooks []*gradHookEntry[T]

	// accumFn caches the leaf's single AccumulateGrad node (torch: one
	// grad_accumulator per variable), so every consuming edge points at the
	// same node and the engine's InputBuffer sums multi-branch gradients
	// before it runs once.
	accumFn *Node[T]

	// Dev 是设备驻留存储（仅 gotorch/gpu 包写入；nil = 纯宿主张量）。
	// 非 nil 时数据真身在显存，Data 为空，CPU 内核不可直接触碰——读取
	// 须经 gpu.Fetch 拷回。形状/stride 元数据照常描述逻辑视图。
	Dev *igpu.Buffer
}

// gradHookEntry is one registered hook plus its removal flag. Entries are
// addressed by pointer (Go func values are not comparable), so Remove is
// idempotent and never mutates the slice during iteration.
type gradHookEntry[T DType] struct {
	fn   func(*Tensor[T]) *Tensor[T]
	gone bool
}

// newImpl builds an impl over data with the given sizes and default
// contiguous strides.
func newImpl[T DType](data []T, sizes []int) (*TensorImpl[T], error) {
	impl := &TensorImpl[T]{Data: data}
	if err := impl.SetSizesAndStrides(sizes, nil); err != nil {
		return nil, err
	}
	return impl, nil
}

// setSizesAndStrides sets sizes and strides (nil strides => contiguous
// default) and recomputes the contiguous cache bit.
func (t *TensorImpl[T]) SetSizesAndStrides(sizes, strides []int) error {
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
	t.Sizes = append(t.Sizes[:0], sizes...)
	t.Strides = append(t.Strides[:0], strides...)
	t.Numel = numel
	t.Contig = contig
	return nil
}

// storageLen returns the required storage length for offset+strided access.
func (t *TensorImpl[T]) StorageLen() int {
	if t.Numel == 0 {
		return 0
	}
	last := 0
	for i := range t.Sizes {
		if t.Sizes[i] > 0 {
			end := t.Offset + t.Strides[i]*(t.Sizes[i]-1) + 1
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
	numel := impl.Numel
	if numel != len(data) {
		return nil, fmt.Errorf("%w: %d elements for sizes %v (numel %d)", ErrShapeMismatch, len(data), sizes, numel)
	}
	return &Tensor[T]{Impl: impl}, nil
}

// Zeros creates a zero-filled tensor of the given sizes.
func Zeros[T DType](sizes ...int) (*Tensor[T], error) {
	impl, err := newImpl(make([]T, product(sizes)), sizes)
	if err != nil {
		return nil, err
	}
	return &Tensor[T]{Impl: impl}, nil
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
	case Float16:
		one = any(F16(1)).(T) // 0x3c00
	case BFloat16:
		one = any(BF16(1)).(T) // 0x3f80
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
	return &Tensor[T]{Impl: impl}, nil
}

// Data returns the shared backing slice; no copy is made. Only valid on a
// contiguous tensor (non-contiguous views read through Index/Item instead).
// For a strided view the result is the storage-ordered window starting at the
// offset, clamped to the storage bounds — overlapping views (numel > storage)
// return the shorter storage slice, never a panic; use Contiguous().Data()
// for logical-order elements.
func (t *Tensor[T]) Data() []T {
	// 设备驻留张量无宿主数据（Data 已置空）：静默返回 nil 会把优化器等
	// CPU 侧消费方变成无声 no-op，红线拒绝——必须先 Fetch。
	if t.Impl.Dev != nil {
		panic("gotorch: device-resident tensor has no host data; call gpu.Fetch first (host-side optimizers/metrics do not transparently run on GPU)")
	}
	if t.Impl.Contig && t.Impl.Offset == 0 {
		return t.Impl.Data
	}
	end := min(t.Impl.Offset+t.Impl.Numel, len(t.Impl.Data))
	return t.Impl.Data[t.Impl.Offset:end]
}

// Shape returns the tensor sizes (do not mutate).
func (t *Tensor[T]) Shape() []int { return t.Impl.Sizes }

// Strides returns the tensor strides (do not mutate).
func (t *Tensor[T]) Strides() []int { return t.Impl.Strides }

// Numel returns the total element count.
func (t *Tensor[T]) Numel() int { return t.Impl.Numel }

// Dim returns the size along dimension i (negative indexes from the end).
func (t *Tensor[T]) Dim(i int) (int, error) {
	n := len(t.Impl.Sizes)
	j := normDim(i, n)
	if j < 0 {
		return 0, fmt.Errorf("%w: dim %d of %d-dim tensor", ErrDimInvalid, i, n)
	}
	return t.Impl.Sizes[j], nil
}

// Item returns the single element of a 0-dim (or numel==1) tensor.
func (t *Tensor[T]) Item() (T, error) {
	if t.Impl.Numel != 1 {
		var zero T
		return zero, fmt.Errorf("%w: Item on tensor with numel %d", ErrShapeMismatch, t.Impl.Numel)
	}
	// 设备驻留标量：D2H 单元素（train.Fit 的每 step loss 读取）。
	if t.Impl.Dev != nil {
		var v [1]T
		b := unsafe.Slice((*byte)(unsafe.Pointer(&v[0])), unsafe.Sizeof(v[0]))
		if err := t.Impl.Dev.Read(b); err != nil {
			var zero T
			return zero, err
		}
		return v[0], nil
	}
	return t.Impl.Data[t.Impl.Offset], nil
}

// Index returns the element at a multi-dim index (broadcast-safe, stride-aware).
func (t *Tensor[T]) Index(idx ...int) (T, error) {
	if len(idx) != len(t.Impl.Sizes) {
		var zero T
		return zero, fmt.Errorf("%w: %d indices for %d dims", ErrShapeMismatch, len(idx), len(t.Impl.Sizes))
	}
	off := t.Impl.Offset
	for i, d := range idx {
		if d < 0 || d >= t.Impl.Sizes[i] {
			var zero T
			return zero, fmt.Errorf("%w: index %d out of range for dim %d", ErrDimInvalid, d, i)
		}
		off += d * t.Impl.Strides[i]
	}
	return t.Impl.Data[off], nil
}

// IsContiguous reports the cached contiguity flag.
func (t *Tensor[T]) IsContiguous() bool { return t.Impl.Contig }

// cloneImpl allocates fresh contiguous storage holding the same logical
// elements, whatever the source strides.
func (t *Tensor[T]) CloneImpl() *TensorImpl[T] {
	if t.Impl.Dev != nil {
		// 驻留张量：驻留连续化（重排后写新设备缓冲——保持链路驻留，
		// 打断到宿主会让下游 stage 拒绝 requires-grad 张量）
		if t.Impl.Contig {
			ni, err := gpuCloneResident[T](t.Impl, nil)
			if err != nil {
				panic(err)
			}
			return ni
		}
		host, err := gpuFetchStridedImpl[T](t.Impl)
		if err != nil {
			panic(err)
		}
		ni, err := gpuCloneResident[T](t.Impl, host.Data)
		if err != nil {
			panic(err)
		}
		return ni
	}
	data := make([]T, t.Impl.Numel)
	out := &TensorImpl[T]{Data: data}
	// setSizesAndStrides 不会失败：sizes 复制自合法张量。
	_ = out.SetSizesAndStrides(t.Impl.Sizes, nil)
	i := 0
	for v := range t.IterSeq() {
		data[i] = v
		i++
	}
	return out
}

// gpuCloneResident 驻留连续拷贝：contig 时 D2D 整块，否则 host 数据 H2D。
func gpuCloneResident[T DType](impl *TensorImpl[T], hostData []T) (*TensorImpl[T], error) {
	b, err := igpu.NewBuffer(uint64(impl.Numel) * 4)
	if err != nil {
		return nil, err
	}
	if hostData == nil {
		if err := igpu.D2D(b.Ptr(), impl.Dev.Ptr()+igpu.DevicePtr(impl.Offset*4), uint64(impl.Numel)*4); err != nil {
			return nil, err
		}
	} else {
		if err := b.Write(igpu.F32Bytes(any(hostData).([]float32))); err != nil {
			return nil, err
		}
	}
	ni := &TensorImpl[T]{Dev: b}
	if err := ni.SetSizesAndStrides(impl.Sizes, nil); err != nil {
		return nil, err
	}
	return ni, nil
}

// gpuFetchStridedImpl 驻留 strided 张量 D2H 物理区后逻辑重排连续化。
func gpuFetchStridedImpl[T DType](impl *TensorImpl[T]) (*TensorImpl[T], error) {
	phys := impl.Offset + 1
	for d := range impl.Strides {
		phys += (impl.Sizes[d] - 1) * impl.Strides[d]
	}
	b := make([]byte, phys*4)
	if err := impl.Dev.Read(b); err != nil {
		return nil, err
	}
	host := igpu.BytesF32(b)
	if gatherTraceOn {
		fmt.Println("GATHERTRACE sizes", impl.Sizes, "strides", impl.Strides, "phys", phys, "devptr", uint64(impl.Dev.Ptr()), "host[0:12]", host[:12])
	}
	data := make([]T, impl.Numel)
	idx := make([]int, len(impl.Sizes))
	for i := 0; i < impl.Numel; i++ {
		off := impl.Offset
		for d := range idx {
			off += idx[d] * impl.Strides[d]
		}
		data[i] = any(host[off]).(T)
		for d := len(idx) - 1; d >= 0; d-- {
			idx[d]++
			if idx[d] < impl.Sizes[d] {
				break
			}
			idx[d] = 0
		}
	}
	ni := &TensorImpl[T]{Data: data}
	if err := ni.SetSizesAndStrides(impl.Sizes, nil); err != nil {
		return nil, err
	}
	return ni, nil
}

// fetchHostImpl 驻留 impl → 宿主连续 impl（Cat/narrow 反向组合等
// 逐元素遍历的宿主中转）。
func fetchHostImpl[T DType](impl *TensorImpl[T]) *TensorImpl[T] {
	b := make([]byte, impl.Numel*4)
	if err := impl.Dev.Read(b); err != nil {
		panic(err)
	}
	data := any(igpu.BytesF32(b)).([]T)
	ni := &TensorImpl[T]{Data: data}
	if err := ni.SetSizesAndStrides(impl.Sizes, nil); err != nil {
		panic(err)
	}
	return ni
}

// Clone returns a new tensor with copied storage.
// (moved to view.go with the other passthrough backwards)

// iterSeq yields logical elements in row-major order, stride-aware
// (naturally handles stride=0 broadcast views and offset).
func (t *Tensor[T]) IterSeq() func(yield func(T) bool) {
	return func(yield func(T) bool) {
		if t.Impl.Numel == 0 {
			return
		}
		idx := make([]int, len(t.Impl.Sizes))
		for {
			off := t.Impl.Offset
			for i, d := range idx {
				off += d * t.Impl.Strides[i]
			}
			if !yield(t.Impl.Data[off]) {
				return
			}
			// odometer increment
			i := len(idx) - 1
			for ; i >= 0; i-- {
				idx[i]++
				if idx[i] < t.Impl.Sizes[i] {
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
func Product(sizes []int) int {
	n := 1
	for _, s := range sizes {
		n *= s
	}
	return n
}

// normDim normalizes a possibly negative dim; returns -1 if out of range.
func NormDim(dim, n int) int {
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
	if t.Impl.Numel == source.Impl.Numel {
		i := 0
		for v := range source.IterSeq() {
			t.WriteFlat(i, v)
			i++
		}
	} else {
		data := make([]T, source.Impl.Numel)
		copy(data, source.Impl.Data)
		if err := t.Impl.SetSizesAndStrides(append([]int(nil), source.Impl.Sizes...), nil); err != nil {
			return nil, err
		}
		t.Impl.Data = data
		t.Impl.Offset = 0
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
	case n < t.Impl.Numel: // shrink: keep the leading logical elements
		data := make([]T, n)
		i := 0
		for v := range t.IterSeq() {
			if i == n {
				break
			}
			data[i] = v
			i++
		}
		t.Impl.Data = data
		t.Impl.Offset = 0
	case n > t.Impl.Numel: // grow: contig copy + zero-filled tail
		data := make([]T, n)
		copy(data, t.Impl.Data[t.Impl.Offset:t.Impl.Offset+t.Impl.Numel])
		t.Impl.Data = data
		t.Impl.Offset = 0
	}
	if err := t.Impl.SetSizesAndStrides(sizes, nil); err != nil {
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
	rank := len(tensors[0].Impl.Sizes)
	d := normDim(dim, rank)
	if d < 0 {
		return nil, fmt.Errorf("%w: _chunk_cat dim %d of rank %d", ErrDimInvalid, dim, rank)
	}
	for _, t := range tensors {
		if len(t.Impl.Sizes) != rank {
			return nil, fmt.Errorf("%w: _chunk_cat rank %d vs %d", ErrShapeMismatch, len(t.Impl.Sizes), rank)
		}
		for i := range d {
			if t.Impl.Sizes[i] != tensors[0].Impl.Sizes[i] {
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
			ts := t.Impl.Sizes[d]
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
			maxNumel = max(maxNumel, cat.Impl.Numel)
		} else {
			width = max(width, cat.Impl.Sizes[d])
		}
	}
	// Assemble: dim==0 → (nc, maxNumel) flat-padded rows; dim>0 →
	// sizes[:d] + (nc, width) padded rows.
	rowLen := width
	if d == 0 {
		rowLen = maxNumel
	}
	outSizes := append([]int(nil), tensors[0].Impl.Sizes[:d]...)
	outSizes = append(outSizes, numChunks, rowLen)
	data := make([]T, product(outSizes))
	// stride between consecutive (prefix-lane) rows of the output's tail.
	laneStride := numChunks * rowLen
	for j := range numChunks {
		if !chunks[j].valid {
			continue // zeros stay
		}
		cat := chunks[j].cat
		// source lanes: for d==0 one lane (whole cat); else cat.Sizes[:d].
		srcLanes := product(cat.Impl.Sizes[:d])
		inner := cat.Impl.Sizes[d]
		trailing := 1
		for _, s := range cat.Impl.Sizes[d+1:] {
			trailing *= s
		}
		if d == 0 {
			// flat row: no dim decomposition — the whole cat is the row.
			srcLanes, inner, trailing = 1, cat.Impl.Numel, 1
		}
		for lane := range srcLanes {
			for i := range inner {
				for tr := range trailing {
					src := lane*inner*trailing + i*trailing + tr
					dst := lane*laneStride + j*rowLen + i*trailing + tr
					data[dst] = cat.Impl.Data[cat.Impl.Offset+src]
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

// normDim is the package-internal spelling of NormDim.
func normDim(dim, n int) int { return NormDim(dim, n) }

// product is the package-internal spelling of Product.
func product(sizes []int) int { return Product(sizes) }

var gatherTraceOn = os.Getenv("GOTORCH_GATHERTRACE") != ""
