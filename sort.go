package gotorch

import (
	"fmt"
	"slices"
	"sort"
)

// TopK returns the k largest values along dim and their int64 indices
// (aten::topk), sorted descending. dim may be any axis, not just the last.
// Values are differentiable (gradient scattered through the indices); the
// indices are not.
func (t *Tensor[T]) TopK(k, dim int) (values *Tensor[T], indices *Tensor[int64], err error) {
	n := len(t.Impl.Sizes)
	d := normDim(dim, n)
	if d < 0 {
		return nil, nil, fmt.Errorf("%w: topk dim %d of rank %d", ErrDimInvalid, dim, n)
	}
	if k < 0 || k > t.Impl.Sizes[d] {
		return nil, nil, fmt.Errorf("%w: topk k=%d for dim size %d", ErrShapeMismatch, k, t.Impl.Sizes[d])
	}
	values, indices, err = t.sortRecorded("TopK", d, k, true, append(append([]int(nil), t.Impl.Sizes[:d]...), append([]int{k}, t.Impl.Sizes[d+1:]...)...))
	return values, indices, err
}

// TopK is the function form of (*Tensor[T]).TopK.
func TopK[T DType](t *Tensor[T], k, dim int) (values *Tensor[T], indices *Tensor[int64], err error) {
	return t.TopK(k, dim)
}

// Sort returns the values along dim in order (descending or ascending) and
// the int64 indices that produced them (aten::sort). Values are
// differentiable; indices are not.
func (t *Tensor[T]) Sort(dim int, descending bool) (values *Tensor[T], indices *Tensor[int64], err error) {
	n := len(t.Impl.Sizes)
	d := normDim(dim, n)
	if d < 0 {
		return nil, nil, fmt.Errorf("%w: sort dim %d of rank %d", ErrDimInvalid, dim, n)
	}
	outSizes := append([]int(nil), t.Impl.Sizes...)
	outSizes[d] = t.Impl.Sizes[d]
	values, indices, err = t.sortRecorded("Sort", d, t.Impl.Sizes[d], descending, outSizes)
	return values, indices, err
}

// Sort is the function form of (*Tensor[T]).Sort.
func Sort[T DType](t *Tensor[T], dim int, descending bool) (values *Tensor[T], indices *Tensor[int64], err error) {
	return t.Sort(dim, descending)
}

// sortRecorded builds the values graph node and hands back the indices.
// outSizes is the values' shape (TopK/Sort keep k along d; KthValue passes
// the dim-removed shape so only the k-th entry survives in lane k-1).
func (t *Tensor[T]) sortRecorded(name string, d, k int, descending bool, outSizes []int) (*Tensor[T], *Tensor[int64], error) {
	var idx *Tensor[int64]
	values, err := record(name, []*Tensor[T]{t},
		func() (*Tensor[T], error) {
			v, ix := sortForward(t, k, d, descending, outSizes)
			idx = ix
			return v, nil
		},
		func(g, _ *Tensor[T]) ([]*Tensor[T], error) {
			return []*Tensor[T]{scatterByIndices(g, idx, t.Impl.Sizes, d)}, nil
		},
		// jvp：值位切线直通（J·v = 源位置 gather，indices 槽零——int64）。
		func(ins, tans []*Tensor[T], o *Tensor[T]) (*Tensor[T], error) {
			return jvpSortGather(tans[0], idx, d, t.Impl.Sizes), nil
		})
	if err != nil {
		return nil, nil, err
	}
	return values, idx, nil
}

// sortForward sorts every lane along dim d, writing the first k sorted
// entries into outSizes (a caller may collapse d to shrink the output, e.g.
// KthValue's dim-removed [.. k ..] tail layout — entry k-1 of each lane is
// written at collapsed position k-1).
func sortForward[T DType](t *Tensor[T], k, d int, descending bool, outSizes []int) (*Tensor[T], *Tensor[int64]) {
	sizes := t.Impl.Sizes
	laneLen := sizes[d]
	inBases := laneBases(t.Impl.Offset, sizes, t.Impl.Strides, d)
	outStrides := contigStrides(outSizes)
	// KthValue's outSizes drops d entirely: enumerate output lanes by the
	// same row-major order laneBases would produce (via the input lane
	// index), with a fixed k entries per lane.
	osd := 1
	if len(outSizes) > len(sizes)-1 { // d kept (TopK/Sort): stride along d
		osd = outStrides[d]
	}
	outBases := make([]int, len(inBases))
	// enumerate output lanes over outSizes with the d slot pinned to 0
	// (TopK/Sort keep d sized k; KthValue drops it) — row-major like the
	// input lanes.
	outLane := make([]int, len(outSizes))
	for lane := range inBases {
		off := 0
		for i := range outSizes {
			off += outLane[i] * outStrides[i]
		}
		outBases[lane] = off
		od := make([]int, 0, len(outSizes))
		for i := range outSizes {
			if len(outSizes) > len(sizes)-1 && i == d {
				continue
			}
			od = append(od, i)
		}
		for _, o := range slices.Backward(od) {
			outLane[o]++
			if outLane[o] < outSizes[o] {
				break
			}
			outLane[o] = 0
		}
	}
	sd := t.Impl.Strides[d]
	data := make([]T, product(outSizes))
	ix := make([]int64, product(outSizes))
	for lane, base := range inBases {
		vals := make([]T, laneLen)
		for j := range laneLen {
			vals[j] = t.Impl.Data[base+j*sd]
		}
		for j, src := range sortedLane(vals, descending, k) {
			data[outBases[lane]+j*osd] = vals[src]
			ix[outBases[lane]+j*osd] = int64(src)
		}
	}
	values := &Tensor[T]{Impl: &TensorImpl[T]{Data: data}}
	_ = values.Impl.SetSizesAndStrides(outSizes, nil)
	indices := &Tensor[int64]{Impl: &TensorImpl[int64]{Data: ix}}
	_ = indices.Impl.SetSizesAndStrides(outSizes, nil)
	return values, indices
}

// sortedLane returns the first k positions of vals in the requested order.
// Ties keep their original order (stable sort). Ascending uses the NaN-aware
// uniqLess (torch pins NaN last in KthValue: [1,nan,0] k=3 -> nan@3; plain
// ltAny would strand NaN mid-order for descending and kthvalue paths).
func sortedLane[T DType](vals []T, descending bool, k int) []int {
	order := make([]int, len(vals))
	for i := range order {
		order[i] = i
	}
	if descending {
		sort.SliceStable(order, func(a, b int) bool {
			return gtAny(any(vals[order[a]]), any(vals[order[b]]))
		})
	} else {
		sort.SliceStable(order, func(a, b int) bool {
			return uniqLess(any(vals[order[a]]), any(vals[order[b]]))
		})
	}
	return order[:k]
}

// scatterByIndices writes each gradient element back to its source position
// along dim d (inverse of a sort permutation).
func scatterByIndices[T DType](g *Tensor[T], idx *Tensor[int64], inSizes []int, d int) *Tensor[T] {
	outStrides := contigStrides(inSizes)
	outBases := laneBases(0, inSizes, outStrides, d)
	idxStrides := contigStrides(idx.Impl.Sizes)
	idxBases := laneBases(0, idx.Impl.Sizes, idxStrides, d)
	outLen := idx.Impl.Sizes[d]
	gg := g.ContiguousInto()
	sd := outStrides[d]
	isd := idxStrides[d]
	add := arith[T]().add
	data := make([]T, product(inSizes))
	for lane := range outBases {
		for j := range outLen {
			pos := int(idx.Impl.Data[idxBases[lane]+j*isd])
			off := outBases[lane] + pos*sd
			data[off] = add(data[off], gg.Impl.Data[gg.Impl.Offset+idxBases[lane]+j*isd])
		}
	}
	out := &Tensor[T]{Impl: &TensorImpl[T]{Data: data}}
	_ = out.Impl.SetSizesAndStrides(inSizes, nil)
	return out
}

// kthScatterGrad routes KthValue's (dim-removed) gradient back to the
// selected element: output lane L maps to input lane L with the d slot
// inserted at coordinate idx[L].
func kthScatterGrad[T DType](g *Tensor[T], idx *Tensor[int64], inSizes []int, d int) *Tensor[T] {
	outStrides := contigStrides(inSizes)
	idxLanes := product(idx.Impl.Sizes)
	gg := g.ContiguousInto()
	data := make([]T, product(inSizes))
	// enumerate input lanes over inSizes with the d slot pinned to 0, in the
	// same row-major order as g's lanes.
	lane := make([]int, len(inSizes))
	for L := range idxLanes {
		off := 0
		for i := range inSizes {
			off += lane[i] * outStrides[i]
		}
		pos := int(idx.Impl.Data[idx.Impl.Offset+L])
		data[off+pos*outStrides[d]] = gg.Impl.Data[gg.Impl.Offset+L]
		// increment the non-d coordinates
		for i := len(inSizes) - 1; i >= 0; i-- {
			if i == d {
				continue
			}
			lane[i]++
			if lane[i] < inSizes[i] {
				break
			}
			lane[i] = 0
		}
	}
	out := &Tensor[T]{Impl: &TensorImpl[T]{Data: data}}
	_ = out.Impl.SetSizesAndStrides(inSizes, nil)
	return out
}

// Argsort returns only the indices that sort each lane along dim
// (aten::argsort — Sort's index-only form), reusing the sort kernel. stable
// matches torch CPU behavior: ties keep original order (the default CPU sort
// is stable, so stable=false produces the same indices).
// Indices are not differentiable.
func (t *Tensor[T]) Argsort(dim int, descending bool, stable bool) (*Tensor[int64], error) {
	_, indices, err := t.Sort(dim, descending)
	if err != nil {
		return nil, err
	}
	return indices, nil
}

// Argsort is the function form of (*Tensor[T]).Argsort.
func Argsort[T DType](t *Tensor[T], dim int, descending bool, stable bool) (*Tensor[int64], error) {
	return t.Argsort(dim, descending, stable)
}

// Msort sorts the rows of a 2-or-more-dim tensor along dim 0 (aten::msort,
// equivalent to Sort(dim=0).values). Values are differentiable.
func Msort[T DType](t *Tensor[T]) (*Tensor[T], error) {
	if len(t.Impl.Sizes) < 1 {
		return nil, fmt.Errorf("%w: msort of rank-0 tensor", ErrShapeMismatch)
	}
	values, _, err := t.Sort(0, false)
	return values, err
}

// Msort is the method form of Msort.
func (t *Tensor[T]) Msort() (*Tensor[T], error) { return Msort(t) }

// KthValue returns the k-th smallest value along dim (reduced, like torch:
// the dim is removed) and its int64 index (aten::kthvalue). Ties resolve by
// the stable ascending order torch CPU uses (probe pin: [3,1,3,1] k=2 ->
// 1.0@3, [3,1,3,2,1] k=1 -> 1.0@4); NaN sorts after all numbers, so a NaN
// k-th returns the last NaN's index. The value is differentiable (gradient
// flows to the selected element); the index is not.
func (t *Tensor[T]) KthValue(k, dim int) (values *Tensor[T], indices *Tensor[int64], err error) {
	n := len(t.Impl.Sizes)
	d := normDim(dim, n)
	if d < 0 {
		return nil, nil, fmt.Errorf("%w: kthvalue dim %d of rank %d", ErrDimInvalid, dim, n)
	}
	if k < 1 || k > t.Impl.Sizes[d] {
		return nil, nil, fmt.Errorf("%w: kthvalue(): selected number k out of range for dimension %d", ErrShapeMismatch, d)
	}
	outSizes := append([]int(nil), t.Impl.Sizes...)
	outSizes = append(outSizes[:d], outSizes[d+1:]...)
	return t.kthRecorded(d, k, outSizes)
}

// kthRecorded builds KthValue's graph node: each input lane's k-th smallest
// entry lands in the single output slot per (dim-removed) lane; backward
// routes the gradient to that entry's source position.
func (t *Tensor[T]) kthRecorded(d, k int, outSizes []int) (*Tensor[T], *Tensor[int64], error) {
	var idx *Tensor[int64]
	values, err := record("KthValue", []*Tensor[T]{t},
		func() (*Tensor[T], error) {
			v, ix := kthForward(t, k, d, outSizes)
			idx = ix
			return v, nil
		},
		func(g, _ *Tensor[T]) ([]*Tensor[T], error) {
			return []*Tensor[T]{kthScatterGrad(g, idx, t.Impl.Sizes, d)}, nil
		},
		// jvp：值位切线直通（J·v = 选中位置 gather，indices 槽零）。
		func(ins, tans []*Tensor[T], o *Tensor[T]) (*Tensor[T], error) {
			return jvpKthGather(tans[0], idx, d, t.Impl.Sizes), nil
		})
	if err != nil {
		return nil, nil, err
	}
	return values, idx, nil
}

// kthForward selects the k-th smallest of every lane along d (stable
// ascending, NaN last) into one output slot per dim-removed lane.
func kthForward[T DType](t *Tensor[T], k, d int, outSizes []int) (*Tensor[T], *Tensor[int64]) {
	sizes := t.Impl.Sizes
	laneLen := sizes[d]
	inBases := laneBases(t.Impl.Offset, sizes, t.Impl.Strides, d)
	outStrides := contigStrides(outSizes)
	outBases := make([]int, len(inBases))
	outLane := make([]int, len(outSizes))
	for lane := range inBases {
		off := 0
		for i := range outSizes {
			off += outLane[i] * outStrides[i]
		}
		outBases[lane] = off
		increment(outLane, outSizes)
	}
	sd := t.Impl.Strides[d]
	data := make([]T, product(outSizes))
	ix := make([]int64, product(outSizes))
	for lane, base := range inBases {
		vals := make([]T, laneLen)
		for j := range laneLen {
			vals[j] = t.Impl.Data[base+j*sd]
		}
		src := sortedLane(vals, false, k)[k-1]
		data[outBases[lane]] = vals[src]
		ix[outBases[lane]] = int64(src)
	}
	values := &Tensor[T]{Impl: &TensorImpl[T]{Data: data}}
	_ = values.Impl.SetSizesAndStrides(outSizes, nil)
	indices := &Tensor[int64]{Impl: &TensorImpl[int64]{Data: ix}}
	_ = indices.Impl.SetSizesAndStrides(outSizes, nil)
	return values, indices
}

// KthValue is the function form of (*Tensor[T]).KthValue.
func KthValue[T DType](t *Tensor[T], k, dim int) (values *Tensor[T], indices *Tensor[int64], err error) {
	return t.KthValue(k, dim)
}

// SearchSorted finds, for each value, the insertion position in the sorted
// sequence along the last dim (aten::searchsorted). right=false is
// "left" (first position where seq[j] >= v), right=true is "right" (first
// position where seq[j] > v). Both tensors must have equal rank with all
// dims except the last matching. sorter optionally holds the indices that
// sort the (possibly unsorted) sequence — probes seq[sorter[j]]. Not
// differentiable (integer output).
func (t *Tensor[T]) SearchSorted(sortedSequence *Tensor[T], values *Tensor[T], right bool, sorter *Tensor[int64]) (*Tensor[int64], error) {
	return searchSortedKernel(sortedSequence, values, right, sorter)
}

// SearchSorted is the function form of (*Tensor[T]).SearchSorted.
func SearchSorted[T DType](sortedSequence *Tensor[T], values *Tensor[T], right bool, sorter *Tensor[int64]) (*Tensor[int64], error) {
	return searchSortedKernel(sortedSequence, values, right, sorter)
}

// searchSortedKernel is the shared SearchSorted body.
func searchSortedKernel[T DType](seq *Tensor[T], values *Tensor[T], right bool, sorter *Tensor[int64]) (*Tensor[int64], error) {
	n := len(seq.Impl.Sizes)
	if n == 0 {
		return nil, fmt.Errorf("%w: searchsorted boundaries tensor must be at least 1-D", ErrShapeMismatch)
	}
	if len(values.Impl.Sizes) != n {
		return nil, fmt.Errorf("%w: searchsorted values rank %d, want %d", ErrShapeMismatch, len(values.Impl.Sizes), n)
	}
	for i := range n - 1 {
		if values.Impl.Sizes[i] != seq.Impl.Sizes[i] {
			return nil, fmt.Errorf("%w: searchsorted values %v vs boundaries %v", ErrShapeMismatch, values.Impl.Sizes, seq.Impl.Sizes)
		}
	}
	var sortIdx []int64
	if sorter != nil {
		if !slices.Equal(sorter.Impl.Sizes, seq.Impl.Sizes) {
			return nil, fmt.Errorf("%w: searchsorted sorter %v, want %v", ErrShapeMismatch, sorter.Impl.Sizes, seq.Impl.Sizes)
		}
		sortIdx = indexInts(sorter)
	}
	laneLen := seq.Impl.Sizes[n-1]
	lanes := product(seq.Impl.Sizes) / max(laneLen, 1)
	seqBases := laneBases(seq.Impl.Offset, seq.Impl.Sizes, seq.Impl.Strides, n-1)
	valBases := laneBases(values.Impl.Offset, values.Impl.Sizes, values.Impl.Strides, n-1)
	sd, vd := seq.Impl.Strides[n-1], values.Impl.Strides[n-1]
	ix := make([]int64, product(values.Impl.Sizes))
	valLaneLen := values.Impl.Sizes[n-1]
	for lane := range lanes {
		for j := range valLaneLen {
			v := values.Impl.Data[valBases[lane]+j*vd]
			ix[lane*valLaneLen+j] = int64(searchLane(seq, sortIdx, seqBases[lane], sd, laneLen, v, right))
		}
	}
	out := &Tensor[int64]{Impl: &TensorImpl[int64]{Data: ix}}
	_ = out.Impl.SetSizesAndStrides(values.Impl.Sizes, nil)
	return out, nil
}

// searchLane binary-searches one lane of seq (storage base of element 0 is
// base, stride sd) for v. With a sorter the comparison probes
// seq[sorter[lane,j]]. Pins from torch 2.12.1 CPU: a NaN value in a clean
// sequence inserts at laneEnd (NaN compares greater than everything); a
// sequence containing NaNs is documented-undefined input — torch returns
// laneEnd for every probe there, which plain NaN comparisons reproduce.
func searchLane[T DType](seq *Tensor[T], sortIdx []int64, base, sd, laneLen int, v T, right bool) int {
	lo, hi := 0, laneLen
	for lo < hi {
		mid := int(uint(lo+hi) >> 1)
		sv := seq.Impl.Data[base+mid*sd]
		if sortIdx != nil {
			sv = seq.Impl.Data[base+int(sortIdx[mid])*sd]
		}
		switch {
		case ssLess(any(sv), any(v)):
			lo = mid + 1
		case ssLess(any(v), any(sv)):
			hi = mid
		default:
			if right {
				lo = mid + 1
			} else {
				hi = mid
			}
		}
	}
	return lo
}

// ssLess is the torch searchsorted bisect predicate, pinned by probes
// (torch 2.12.1 CPU): a NaN on either side compares "less" — a NaN value
// inserts at laneEnd in both modes, and any probe against a NaN element in
// the sequence advances right (torch returns laneEnd for every value once
// the sequence contains NaNs).
func ssLess(a, b any) bool {
	return isNaNAny(a) || isNaNAny(b) || ltAny(a, b)
}

// --- searchsorted 标量值重载（探针结论：aten::searchsorted.Scalar 的
// Scalar 是 values —— boundaries 恒为 Tensor；返回 0-dim int64 张量，
// out_int32 仅 torch Python 层的 dtype 选项，本仓库恒 int64 返回）。

// SearchSortedScalar finds the insertion position of a single scalar value
// in the 1-D sorted sequence (aten::searchsorted.Scalar；boundaries 必须
// 1-D —— torch 探针：N-D boundaries + 标量值报 "input value can be a
// scalar only when boundaries tensor dimension is 1")。out_int32=False，
// 恒 int64（torch 的 out_int32=True 返回 int32，本仓库不提供该选项，
// 返回类型注明 int64）。Not differentiable (integer output).
func SearchSortedScalar[T DType](sortedSequence *Tensor[T], value T, right bool, sorter *Tensor[int64]) (*Tensor[int64], error) {
	if len(sortedSequence.Impl.Sizes) != 1 {
		return nil, fmt.Errorf("%w: searchsorted: input value can be a scalar only when boundaries tensor dimension is 1, but we got boundaries tensor dim(%d)", ErrShapeMismatch, len(sortedSequence.Impl.Sizes))
	}
	if sorter != nil && !slices.Equal(sorter.Impl.Sizes, sortedSequence.Impl.Sizes) {
		return nil, fmt.Errorf("%w: searchsorted sorter %v, want %v", ErrShapeMismatch, sorter.Impl.Sizes, sortedSequence.Impl.Sizes)
	}
	var sortIdx []int64
	if sorter != nil {
		sortIdx = indexInts(sorter)
	}
	pos := searchLane(sortedSequence, sortIdx, sortedSequence.Impl.Offset, sortedSequence.Impl.Strides[0], sortedSequence.Impl.Sizes[0], value, right)
	out := &Tensor[int64]{Impl: &TensorImpl[int64]{Data: []int64{int64(pos)}}}
	_ = out.Impl.SetSizesAndStrides([]int{}, nil)
	return out, nil
}

// SearchSortedScalar is the method form of SearchSortedScalar.
func (t *Tensor[T]) SearchSortedScalar(value T, right bool, sorter *Tensor[int64]) (*Tensor[int64], error) {
	return SearchSortedScalar(t, value, right, sorter)
}

// uniqLess is the ascending sort order shared by Unique (torch CPU pin):
// numbers compare naturally, NaN sorts after every number and NaNs keep
// their original relative order (stable); bools order false < true.
func uniqLess(a, b any) bool {
	if isNaNAny(a) {
		return false
	}
	if isNaNAny(b) {
		return true
	}
	if ab, ok := a.(bool); ok {
		return !ab && b.(bool)
	}
	return ltAny(a, b)
}

// laneBases returns the storage offsets of each lane's dim-d element 0,
// enumerating the other dims in row-major order.
func LaneBases(offset int, sizes, strides []int, d int) []int {
	laneLen := sizes[d]
	if laneLen == 0 {
		return nil
	}
	lanes := product(sizes) / laneLen
	bases := make([]int, 0, lanes)
	idx := make([]int, len(sizes))
	for range lanes {
		off := offset
		for i := range sizes {
			off += idx[i] * strides[i]
		}
		bases = append(bases, off)
		for i := len(sizes) - 1; i >= 0; i-- {
			if i == d {
				continue
			}
			idx[i]++
			if idx[i] < sizes[i] {
				break
			}
			idx[i] = 0
		}
	}
	return bases
}

// Bucketize (aten::bucketize.Scalar / bucketize.Tensor). Boundaries must be
// 1-D and sorted; the binary search follows the SearchSorted bisect
// kernel's NaN predicate pinned in torch: a NaN boundary makes every
// higher-position probe land after it. right=false maps v==boundary left
// (insertion before the equal run), right=true maps it after.

// Bucketize returns the bucket index of every element of input against the
// sorted 1-D boundaries tensor (aten::bucketize.Tensor). outInt32 selects
// the int32 result dtype (torch out_int32), otherwise int64. Not
// differentiable (integer output).
func (t *Tensor[T]) Bucketize(boundaries *Tensor[T], right, outInt32 bool) (*Tensor[int64], error) {
	if len(boundaries.Impl.Sizes) != 1 {
		return nil, fmt.Errorf("%w: bucketize boundaries tensor must be 1 dimension, but got dim(%d)", ErrShapeMismatch, len(boundaries.Impl.Sizes))
	}
	if boundaries.Impl.Sizes[0] == 0 {
		return nil, fmt.Errorf("%w: bucketize: boundaries must be non-empty", ErrShapeMismatch)
	}
	in := t
	data := make([]int64, product(in.Impl.Sizes))
	idx := make([]int, len(in.Impl.Sizes))
	bb := boundaries.Impl.Data[boundaries.Impl.Offset:]
	for i := range data {
		v := flatValue(in, i)
		data[i] = int64(bucketLane(bb, len(bb), v, right))
		for j := len(idx) - 1; j >= 0; j-- {
			idx[j]++
			if idx[j] < in.Impl.Sizes[j] {
				break
			}
			idx[j] = 0
		}
	}
	// outInt32 仅作语义开关（DType 无 int32）：bucketize 返回 int64，值域一致，
	// 值为桶索引不溢出；需要 int32 存储时调用方自行窄化。
	_ = outInt32
	out := &Tensor[int64]{Impl: &TensorImpl[int64]{Data: data}}
	_ = out.Impl.SetSizesAndStrides(in.Impl.Sizes, nil)
	return out, nil
}

// Bucketize is the function form of (*Tensor[T]).Bucketize (bucketize.Tensor:
// both input and boundaries are tensors).
func Bucketize[T DType](input, boundaries *Tensor[T], right, outInt32 bool) (*Tensor[int64], error) {
	return input.Bucketize(boundaries, right, outInt32)
}

// BucketizeScalar is the bucketize.Scalar variant: boundaries given as a Go
// slice, input tensor. Same binary search semantics.
func BucketizeScalar[T DType](input *Tensor[T], boundaries []T, right bool) (*Tensor[int64], error) {
	if len(boundaries) == 0 {
		return nil, fmt.Errorf("%w: bucketize: boundaries must be non-empty", ErrShapeMismatch)
	}
	b, err := New(append([]T{}, boundaries...), len(boundaries))
	if err != nil {
		return nil, err
	}
	return input.Bucketize(b, right, false)
}

// bucketLane is the bucketize bisect over a []T lane, sharing the
// SearchSorted NaN predicate (ssLess): NaN boundaries end the lane.
func bucketLane[T DType](bb []T, n int, v T, right bool) int {
	lo, hi := 0, n
	for lo < hi {
		mid := int(uint(lo+hi) >> 1)
		switch {
		case ssLess(any(bb[mid]), any(v)):
			lo = mid + 1
		case ssLess(any(v), any(bb[mid])):
			hi = mid
		default:
			if right {
				lo = mid + 1
			} else {
				hi = mid
			}
		}
	}
	return lo
}

// laneBases is the package-internal spelling of LaneBases (extension packages
// call the exported form); thin shell keeps in-package call sites unchanged.
func laneBases(offset int, sizes, strides []int, d int) []int {
	return LaneBases(offset, sizes, strides, d)
}
