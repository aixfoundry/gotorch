package nn

import (
	"fmt"
	"slices"
	"sort"

	"github.com/aixfoundry/gotorch"
)

// Packed sequence support for variable-length inputs, transcribed from
// torch/nn/utils/rnn.py (semantic authority):
//
//	PackedSequence            rnn.py:26-120 (NamedTuple data, batch_sizes,
//	                          sorted_indices, unsorted_indices)
//	pack_padded_sequence      rnn.py:258-324 (enforce_sorted sorts descending
//	                          and index-selects, :307-318; _VF packs, :323)
//	pad_packed_sequence       rnn.py:327-397 (total_length check :366-370,
//	                          unsorted_indices index_select + lengths gather
//	                          :393-396)
//
// RNN/LSTM/GRU packed forward follows modules/rnn.py:683-698 (input taken
// apart, hx permuted by sorted_indices) and :799-806 (output re-wrapped,
// hN permuted back by unsorted_indices).
//
// Scope: unidirectional only — bidirectional + packed errors out (torch
// supports it; this port stops at the packed plumbing of one direction, see
// runSeqPacked). lengths must be > 0 in PackPaddedSequence (torch
// _pack_padded_sequence rejects <=0); a manually built PackedSequence may
// still carry a length-0 row (its batch_sizes entry never includes it), and
// PadPackedSequence/runSeqPacked handle that mechanically: zero output rows,
// hN row = h0 row.

// PackedSequence holds a time-major pack of variable-length sequences
// (rnn.py:26-31): Data is [ΣTᵢ, *] (Tᵢ = lengths[i]), BatchSizes has one
// entry per time step with the count of still-active sequences,
// SortedIndices maps packed row → original batch row (nil when the input was
// already sorted), UnsortedIndices is its inverse.
type PackedSequence[T gotorch.DType] struct {
	Data            *gotorch.Tensor[T]
	SortedIndices   []int64
	UnsortedIndices []int64
	BatchSizes      []int64
}

// PackPaddedSequence packs a padded batch into a PackedSequence
// (pack_padded_sequence, rnn.py:258-324). x is [T,N,*] time-major (torch
// batch_first=false) or [N,T,*] when batchFirst. lengths[i] is the length of
// batch element i; every length must be >= 1 and <= T. With enforceSorted,
// lengths must already be non-increasing (torch rejects otherwise,
// rnn.py:322-323); otherwise the input is stably sorted by descending length
// and the permutation recorded in SortedIndices/UnsortedIndices
// (rnn.py:307-318).
func PackPaddedSequence[T gotorch.DType](x *gotorch.Tensor[T], lengths []int64, batchFirst, enforceSorted bool) (*PackedSequence[T], error) {
	if len(lengths) == 0 {
		return nil, fmt.Errorf("nn: pack_padded_sequence: lengths is empty")
	}
	s := x.Shape()
	if len(s) < 2 {
		return nil, fmt.Errorf("nn: pack_padded_sequence: input must have >= 2 dims, got rank %d", len(s))
	}
	t, n := s[0], s[1]
	if batchFirst {
		t, n = s[1], s[0]
	}
	if len(lengths) != n {
		return nil, fmt.Errorf("nn: pack_padded_sequence: expected len(lengths) %d to equal batch size %d", len(lengths), n)
	}
	for i, l := range lengths {
		if l < 1 {
			return nil, fmt.Errorf("nn: pack_padded_sequence: lengths[%d] = %d, all lengths must be >= 1", i, l)
		}
		if l > int64(t) {
			return nil, fmt.Errorf("nn: pack_padded_sequence: lengths[%d] = %d exceeds sequence dimension %d", i, l, t)
		}
	}
	for i := 1; i < len(lengths); i++ {
		if enforceSorted && lengths[i] > lengths[i-1] {
			return nil, fmt.Errorf("nn: pack_padded_sequence: lengths array must be sorted in decreasing order when enforce_sorted is true (lengths[%d]=%d > lengths[%d]=%d); pass enforce_sorted=false", i, lengths[i], i-1, lengths[i-1])
		}
	}
	// torch sorts descending when !enforceSorted (rnn.py:307); stable so
	// equal-length rows keep their relative order (torch.sort is not stable
	// for CUDA but the CPU sort used here matches stable order in practice).
	order := make([]int64, n)
	for i := range order {
		order[i] = int64(i)
	}
	if !enforceSorted {
		lc := slices.Clone(lengths)
		sort.SliceStable(order, func(a, b int) bool { return lc[order[a]] > lc[order[b]] })
	}
	sorted := order
	if enforceSorted {
		sorted = nil // rnn.py:308-309: no permutation when already sorted
	}
	// Batch-first input transposes to time-major before packing (torch
	// transposes inside _pack_padded_sequence, rnn.py:323).
	tm := x
	if batchFirst {
		var err error
		if tm, err = x.Transpose(0, 1); err != nil {
			return nil, err
		}
	}
	if sorted != nil {
		xt, err := gotorch.New(sorted, len(sorted))
		if err != nil {
			return nil, err
		}
		if tm, err = tm.IndexSelect(1, xt); err != nil {
			return nil, err
		}
	}
	// batch_sizes: step t is active while lengths[t] rows remain (torch
	// _pack_padded_sequence counts rows with length > t).
	tmax := int(lengths[order[0]])
	bs := make([]int64, 0, tmax)
	for step := 0; step < tmax; step++ {
		cnt := int64(0)
		for _, l := range lengths {
			if int(l) > step {
				cnt++
			}
		}
		bs = append(bs, cnt)
	}
	steps := make([]*gotorch.Tensor[T], 0, tmax)
	for step, cnt := range bs {
		g, err := tm.Narrow(0, step, 1)
		if err != nil {
			return nil, err
		}
		if g, err = g.Squeeze(0); err != nil {
			return nil, err
		}
		if int(cnt) < n {
			if g, err = g.Narrow(0, 0, int(cnt)); err != nil {
				return nil, err
			}
		}
		steps = append(steps, g)
	}
	data, err := gotorch.Cat(steps, 0)
	if err != nil {
		return nil, err
	}
	var unsorted []int64
	if sorted != nil {
		if unsorted, err = invertPerm(sorted); err != nil {
			return nil, err
		}
	}
	return &PackedSequence[T]{Data: data, SortedIndices: sorted,
		UnsortedIndices: unsorted, BatchSizes: bs}, nil
}

// PadPackedSequence is the inverse of PackPaddedSequence
// (pad_packed_sequence, rnn.py:327-397): it rebuilds the padded [Tmax,N,*]
// batch (time-major) and the per-element lengths in the original input order.
// totalLength 0 pads to the longest sequence; a smaller value errors
// (rnn.py:366-370). UnsortedIndices re-orders rows and lengths back to the
// original batch order (rnn.py:393-396).
func PadPackedSequence[T gotorch.DType](seq *PackedSequence[T], totalLength int64) (*gotorch.Tensor[T], []int64, error) {
	bs := seq.BatchSizes
	if len(bs) == 0 {
		return nil, nil, fmt.Errorf("nn: pad_packed_sequence: empty batch_sizes")
	}
	// Sorted batch size is bs[0]; rows listed in unsortedIndices (a full
	// permutation) may exceed it — those rows never appear in any step
	// (length 0) and stay zero with length 0.
	n := int(bs[0])
	if seq.UnsortedIndices != nil {
		for _, v := range seq.UnsortedIndices {
			if int(v)+1 > n {
				n = int(v) + 1
			}
		}
	}
	tmax := len(bs)
	if totalLength > 0 {
		if totalLength < int64(tmax) {
			return nil, nil, fmt.Errorf("nn: pad_packed_sequence: expected total_length to be at least the length of the longest sequence in input, but got total_length=%d and max sequence length being %d", totalLength, tmax)
		}
		tmax = int(totalLength)
	}
	d := seq.Data.Shape()
	feat := d[1:] // [ΣTᵢ, *] → * (at least the trailing feature dim)
	padded, err := gotorch.Zeros[T](append([]int{tmax, n}, feat...)...)
	if err != nil {
		return nil, nil, err
	}
	lengths := make([]int64, n)
	off := int64(0)
	for step := range bs {
		cnt := int(bs[step])
		src, err := seq.Data.Narrow(0, int(off), cnt)
		if err != nil {
			return nil, nil, err
		}
		if src, err = src.Squeeze(0); err != nil {
			return nil, nil, err
		}
		// Copy logical elements: dst is a strided view of padded, so raw
		// Data() windows are wrong — iterate src's row-major values into
		// padded's cell grid (row = sorted row, innermost = *).
		sd := src.Contiguous().Data()
		feat := padded.Shape()[2:]
		inner := 1
		for _, f := range feat {
			inner *= f
		}
		pd := padded.Data()
		for r := range cnt {
			copy(pd[((step*n)+r)*inner:((step*n)+r+1)*inner], sd[r*inner:(r+1)*inner])
		}
		off += bs[step]
	}
	// lengths[b] = steps containing row b = count of steps with bs[t] > b
	// (rows are prefix-ordered: row b is active while bs[t] > b).
	for t := range bs {
		for b := range int(bs[t]) {
			lengths[b]++
		}
	}
	if seq.UnsortedIndices == nil {
		return padded, lengths, nil
	}
	// Restore the original batch order (rnn.py:393-396).
	sortedLen := make([]int64, n)
	copy(sortedLen, lengths)
	outLen := make([]int64, n)
	xt, err := gotorch.New(seq.UnsortedIndices, len(seq.UnsortedIndices))
	if err != nil {
		return nil, nil, err
	}
	if padded, err = padded.IndexSelect(1, xt); err != nil {
		return nil, nil, err
	}
	for orig, packed := range seq.UnsortedIndices {
		outLen[orig] = sortedLen[packed]
	}
	return padded, outLen, nil
}

// NewPackedSequence builds a PackedSequence directly from already packed
// data (PackedSequence.__new__, rnn.py:86-97 + _packed_sequence_init_args
// :203-213): unsortedIndices defaults to the inverse of sortedIndices.
func NewPackedSequence[T gotorch.DType](data *gotorch.Tensor[T], batchSizes, sortedIndices, unsortedIndices []int64) (*PackedSequence[T], error) {
	if len(batchSizes) == 0 {
		return nil, fmt.Errorf("nn: PackedSequence: batch_sizes must be non-empty")
	}
	if unsortedIndices == nil && sortedIndices != nil {
		var err error
		if unsortedIndices, err = invertPerm(sortedIndices); err != nil {
			return nil, err
		}
	}
	return &PackedSequence[T]{Data: data, SortedIndices: sortedIndices,
		UnsortedIndices: unsortedIndices, BatchSizes: batchSizes}, nil
}

// invertPerm returns the inverse permutation of p (rnn.py invert_permutation,
// rnn.py:232-250): out[p[i]] = i.
func invertPerm(p []int64) ([]int64, error) {
	out := make([]int64, len(p))
	for i, v := range p {
		if v < 0 || int(v) >= len(p) {
			return nil, fmt.Errorf("nn: invalid permutation index %d for size %d", v, len(p))
		}
		out[v] = int64(i)
	}
	return out, nil
}
