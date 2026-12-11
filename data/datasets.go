package data

import (
	"errors"
	"fmt"
	"iter"

	"github.com/aixfoundry/gotorch"
)

// Dataset shapes beyond the map-style pair: Subset, ConcatDataset and the
// iterable-style IterableDataset with its shuffle-buffer wrapper.

// ErrEmptyDatasets mirrors torch ConcatDataset's "datasets should not be an
// empty iterable" assertion.
var ErrEmptyDatasets = errors.New("data: datasets should not be an empty iterable")

// Subset restricts a map-style Dataset to a fixed index list (torch
// utils.data.Subset).
type Subset[T gotorch.DType] struct {
	ds      Dataset[T]
	indices []int
}

// NewSubset builds the subset over the given indices.
func NewSubset[T gotorch.DType](ds Dataset[T], indices []int) *Subset[T] {
	return &Subset[T]{ds: ds, indices: indices}
}

// Len returns the subset size.
func (s *Subset[T]) Len() int { return len(s.indices) }

// At returns the sample at subset position i (dataset position indices[i]).
func (s *Subset[T]) At(i int) (*gotorch.Tensor[T], *gotorch.Tensor[T], error) {
	if i < 0 || i >= len(s.indices) {
		return nil, nil, fmt.Errorf("data: subset index %d out of range [0,%d)", i, len(s.indices))
	}
	j := s.indices[i]
	if j < 0 || j >= s.ds.Len() {
		return nil, nil, fmt.Errorf("data: subset sample %d out of range [0,%d)", j, s.ds.Len())
	}
	return s.ds.At(j)
}

// ConcatDataset chains datasets with cumulative offsets (torch
// utils.data.ConcatDataset).
type ConcatDataset[T gotorch.DType] struct {
	datasets []Dataset[T]
	offsets  []int // start index of each dataset
}

// NewConcatDataset chains datasets; the list must be non-empty (torch
// assertion).
func NewConcatDataset[T gotorch.DType](datasets []Dataset[T]) (*ConcatDataset[T], error) {
	if len(datasets) == 0 {
		return nil, ErrEmptyDatasets
	}
	offsets := make([]int, len(datasets))
	n := 0
	for i, d := range datasets {
		offsets[i] = n
		n += d.Len()
	}
	return &ConcatDataset[T]{datasets: datasets, offsets: offsets}, nil
}

// Len returns the total sample count.
func (d *ConcatDataset[T]) Len() int {
	last := len(d.datasets) - 1
	return d.offsets[last] + d.datasets[last].Len()
}

// At resolves the cumulative index to the owning dataset.
func (d *ConcatDataset[T]) At(i int) (*gotorch.Tensor[T], *gotorch.Tensor[T], error) {
	if i < 0 || i >= d.Len() {
		return nil, nil, fmt.Errorf("data: concat index %d out of range [0,%d)", i, d.Len())
	}
	for k := len(d.offsets) - 1; k >= 0; k-- {
		if i >= d.offsets[k] {
			return d.datasets[k].At(i - d.offsets[k])
		}
	}
	return nil, nil, fmt.Errorf("data: concat index %d unreachable", i) // unreachable
}

// IterableDataset is the iterable-style dataset (torch
// utils.data.IterableDataset.__iter__): Samples yields per-sample
// (feature, target) pairs in stream order via range-over-func.
type IterableDataset[T gotorch.DType] interface {
	Samples() (iter.Seq2[*gotorch.Tensor[T], *gotorch.Tensor[T]], error)
}

// ShuffleBuffer wraps a sample stream with a shuffle buffer of the given
// size (torch DataPipe .shuffle(buffer_size=n)): the buffer first fills with
// min(n, stream) samples, then every yield pops a uniformly drawn element
// and the incoming sample takes its slot, so buffer_size=1 is the identity
// and buffer_size ≥ stream length a full permutation. Draws come from the
// root RNG, so ManualSeed pins the order. bufferSize < 1 falls back to 1.
func ShuffleBuffer[T gotorch.DType](in iter.Seq2[*gotorch.Tensor[T], *gotorch.Tensor[T]], bufferSize int) iter.Seq2[*gotorch.Tensor[T], *gotorch.Tensor[T]] {
	if bufferSize < 1 {
		bufferSize = 1
	}
	type sample struct {
		f, t *gotorch.Tensor[T]
	}
	pop := func(buf []sample) (sample, bool) {
		t, err := gotorch.Randint(0, int64(len(buf)), 1)
		if err != nil {
			return sample{}, false
		}
		k := int(t.Data()[0])
		s := buf[k]
		buf[k] = buf[len(buf)-1]
		return s, true
	}
	return func(yield func(*gotorch.Tensor[T], *gotorch.Tensor[T]) bool) {
		buf := make([]sample, 0, bufferSize)
		next, stop := iter.Pull2(in)
		defer stop()
		for {
			f, t, ok := next()
			if !ok {
				break
			}
			if len(buf) == bufferSize {
				s, ok := pop(buf)
				if !ok || !yield(s.f, s.t) {
					return
				}
				buf[len(buf)-1] = sample{f, t}
			} else {
				buf = append(buf, sample{f, t})
			}
		}
		for len(buf) > 0 {
			s, ok := pop(buf)
			if !ok || !yield(s.f, s.t) {
				return
			}
			buf = buf[:len(buf)-1]
		}
	}
}
