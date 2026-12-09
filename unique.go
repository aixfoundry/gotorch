package gotorch

import (
	"fmt"
	"sort"
)

// Unique returns the deduplicated elements of t flattened (aten::unique).
// sorted=true (the torch default) orders the output ascending; the
// stable sort pins NaN after all numbers in original relative order, and
// NaNs never merge (torch pin: [1,nan,nan] -> [1,nan,nan], counts [1,1,1]).
// returnInverse maps each input element to its output position,
// returnCounts reports each output element's multiplicity.
func (t *Tensor[T]) Unique(sorted bool, returnInverse, returnCounts bool) (out *Tensor[T], inverse *Tensor[int64], counts *Tensor[int64], err error) {
	if t.impl.numel == 0 {
		return nil, nil, nil, fmt.Errorf("%w: unique of empty tensor", ErrShapeMismatch)
	}
	vals := make([]T, 0, t.impl.numel)
	for v := range t.iterSeq() {
		vals = append(vals, v)
	}
	order := make([]int, len(vals))
	for i := range order {
		order[i] = i
	}
	// Stable, NaN-goes-last ascending order (torch CPU pin), identical to
	// the sort kernel's comparisons.
	sort.SliceStable(order, func(a, b int) bool {
		return uniqLess(any(vals[order[a]]), any(vals[order[b]]))
	})
	var data []T
	first := make([]int, 0, len(vals)) // order position of each group's first element
	for i, src := range order {
		if i > 0 && uniqEq(any(vals[src]), any(vals[order[i-1]])) {
			continue
		}
		first = append(first, i)
		data = append(data, vals[src])
	}
	out = &Tensor[T]{impl: contigImpl(data, []int{len(data)})}
	if returnInverse {
		// group index of each sorted position = searchsorted(first, i)
		inv := make([]int64, len(order))
		g := 0
		for i := range order {
			for g+1 < len(first) && first[g+1] <= i {
				g++
			}
			inv[order[i]] = int64(g)
		}
		inverse = &Tensor[int64]{impl: contigImpl(inv, []int{len(inv)})}
	}
	if returnCounts {
		cnt := make([]int64, len(first))
		for gi, start := range first {
			end := len(order)
			if gi+1 < len(first) {
				end = first[gi+1]
			}
			cnt[gi] = int64(end - start)
		}
		counts = &Tensor[int64]{impl: contigImpl(cnt, []int{len(cnt)})}
	}
	return out, inverse, counts, nil
}

// Unique is the function form of (*Tensor[T]).Unique.
func Unique[T DType](t *Tensor[T], sorted bool, returnInverse, returnCounts bool) (*Tensor[T], *Tensor[int64], *Tensor[int64], error) {
	return t.Unique(sorted, returnInverse, returnCounts)
}

// uniqEq is equality under the torch unique grouping: numbers compare by
// value, NaN never equals anything (each NaN stays its own group).
func uniqEq(a, b any) bool {
	if isNaNAny(a) || isNaNAny(b) {
		return false
	}
	return eqAny(a, b)
}

// UniqueConsecutive removes adjacent duplicate elements (aten::
// unique_consecutive). Comparison follows the same NaN rule as Unique:
// adjacent NaNs are never equal. returnInverse maps each input position to
// its run number, returnCounts holds every run's length.
func (t *Tensor[T]) UniqueConsecutive(returnInverse, returnCounts bool) (out *Tensor[T], inverse *Tensor[int64], counts *Tensor[int64], err error) {
	if t.impl.numel == 0 {
		return nil, nil, nil, fmt.Errorf("%w: unique_consecutive of empty tensor", ErrShapeMismatch)
	}
	vals := make([]T, 0, t.impl.numel)
	for v := range t.iterSeq() {
		vals = append(vals, v)
	}
	var data []T
	var inv []int64
	var cnt []int64
	for _, v := range vals {
		if n := len(data); n == 0 || !uniqEq(any(v), any(data[n-1])) {
			data = append(data, v)
			cnt = append(cnt, 1)
		} else {
			cnt[len(cnt)-1]++
		}
		if returnInverse {
			inv = append(inv, int64(len(data)-1))
		}
	}
	out = &Tensor[T]{impl: contigImpl(data, []int{len(data)})}
	if returnInverse {
		inverse = &Tensor[int64]{impl: contigImpl(inv, []int{len(inv)})}
	}
	if returnCounts {
		counts = &Tensor[int64]{impl: contigImpl(cnt, []int{len(cnt)})}
	}
	return out, inverse, counts, nil
}

// UniqueConsecutive is the function form of (*Tensor[T]).UniqueConsecutive.
func UniqueConsecutive[T DType](t *Tensor[T], returnInverse, returnCounts bool) (*Tensor[T], *Tensor[int64], *Tensor[int64], error) {
	return t.UniqueConsecutive(returnInverse, returnCounts)
}
