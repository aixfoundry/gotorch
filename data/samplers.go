package data

import (
	"iter"

	"github.com/aixfoundry/gotorch"
)

// Sampler family (torch.utils.data.sampler): a Sampler yields the index
// order of one pass over a dataset (torch Sampler.__iter__). Concrete
// samplers draw from the root RNG, so ManualSeed pins every pass — the same
// pin the DataLoader shuffle relies on. torch's data_source constructor
// argument reduces to a length here: samplers only need len(data_source).

// Sampler yields one pass of dataset indices.
type Sampler interface {
	Indices() ([]int, error)
}

// permIndices is a RandPerm permutation of 0..n-1 as []int, shared by the
// DataLoader shuffle and the permutation samplers.
func permIndices(n int) ([]int, error) {
	t, err := gotorch.RandPerm(n)
	if err != nil {
		return nil, err
	}
	idx := make([]int, n)
	for i, v := range t.Data() {
		idx[i] = int(v)
	}
	return idx, nil
}

// SequentialSampler yields 0..n-1 in order (torch SequentialSampler).
type SequentialSampler struct{ n int }

// NewSequentialSampler builds the identity sampler over n indices.
func NewSequentialSampler(n int) *SequentialSampler { return &SequentialSampler{n: n} }

// Indices returns 0..n-1.
func (s *SequentialSampler) Indices() ([]int, error) {
	idx := make([]int, s.n)
	for i := range idx {
		idx[i] = i
	}
	return idx, nil
}

// RandomSampler samples indices uniformly (torch RandomSampler): with
// replacement=false a randperm of 0..n-1 (torch ignores num_samples on this
// path), with replacement=true numSamples draws from randint(0, n) — the
// default num_samples is n.
type RandomSampler struct {
	n           int
	replacement bool
	numSamples  int
}

// NewRandomSampler builds the sampler; numSamples <= 0 falls back to n
// (torch num_samples=None).
func NewRandomSampler(n int, replacement bool, numSamples int) *RandomSampler {
	if numSamples <= 0 {
		numSamples = n
	}
	return &RandomSampler{n: n, replacement: replacement, numSamples: numSamples}
}

// Indices draws one pass.
func (s *RandomSampler) Indices() ([]int, error) {
	if !s.replacement {
		return permIndices(s.n)
	}
	t, err := gotorch.Randint(0, int64(s.n), s.numSamples)
	if err != nil {
		return nil, err
	}
	idx := make([]int, s.numSamples)
	for i, v := range t.Data() {
		idx[i] = int(v)
	}
	return idx, nil
}

// SubsetRandomSampler yields a random permutation of a fixed index subset
// (torch SubsetRandomSampler).
type SubsetRandomSampler struct{ indices []int }

// NewSubsetRandomSampler builds the sampler over the given indices.
func NewSubsetRandomSampler(indices []int) *SubsetRandomSampler {
	return &SubsetRandomSampler{indices: indices}
}

// Indices returns a permutation of the subset.
func (s *SubsetRandomSampler) Indices() ([]int, error) {
	perm, err := permIndices(len(s.indices))
	if err != nil {
		return nil, err
	}
	out := make([]int, len(perm))
	for i, p := range perm {
		out[i] = s.indices[p]
	}
	return out, nil
}

// WeightedRandomSampler draws numSamples indices with probability
// proportional to weights (torch WeightedRandomSampler → multinomial).
// Validation (non-negative, sum > 0, without-replacement bound) surfaces at
// Indices, matching torch raising inside __iter__.
type WeightedRandomSampler struct {
	weights     []float64
	numSamples  int
	replacement bool
}

// NewWeightedRandomSampler builds the sampler. torch defaults
// replacement=True; here it is explicit.
func NewWeightedRandomSampler(weights []float64, numSamples int, replacement bool) *WeightedRandomSampler {
	return &WeightedRandomSampler{weights: weights, numSamples: numSamples, replacement: replacement}
}

// Indices draws numSamples multinomial samples.
func (s *WeightedRandomSampler) Indices() ([]int, error) {
	w, err := gotorch.New(s.weights, len(s.weights))
	if err != nil {
		return nil, err
	}
	t, err := gotorch.Multinomial(w, s.numSamples, s.replacement)
	if err != nil {
		return nil, err
	}
	idx := make([]int, s.numSamples)
	for i, v := range t.Data() {
		idx[i] = int(v)
	}
	return idx, nil
}

// BatchSampler groups another sampler's indices into batches (torch
// BatchSampler yields lists of indices).
type BatchSampler struct {
	s        Sampler
	batch    int
	dropLast bool
}

// NewBatchSampler wraps a sampler; batch < 1 is torch's "batch_size should
// be a positive integer value" ValueError.
func NewBatchSampler(s Sampler, batch int, dropLast bool) (*BatchSampler, error) {
	if batch < 1 {
		return nil, ErrBatchSize
	}
	return &BatchSampler{s: s, batch: batch, dropLast: dropLast}, nil
}

// Batches yields index batches via range-over-func; dropLast drops the
// trailing partial batch.
func (s *BatchSampler) Batches() (iter.Seq[[]int], error) {
	idx, err := s.s.Indices()
	if err != nil {
		return nil, err
	}
	n := len(idx)
	if s.dropLast {
		n -= n % s.batch
	}
	return func(yield func([]int) bool) {
		for start := 0; start < n; start += s.batch {
			if !yield(idx[start:min(start+s.batch, n)]) {
				return
			}
		}
	}, nil
}
