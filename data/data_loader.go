package data

import (
	"errors"
	"fmt"
	"iter"

	"github.com/aixfoundry/gotorch"
)

// torch.utils.data core: Dataset / TensorDataset / DataLoader with batching,
// shuffle, sampler injection, per-sample mode (batch_size=None) and
// IterableDataset support. Torch's full surface (DataPipes, collate_fn,
// num_workers) is N/A here — see the core-API audit table.

// ErrBatchSize mirrors torch's "batch_size should be a positive integer
// value" ValueError.
var ErrBatchSize = errors.New("data: batch_size should be a positive integer")

// Dataset is the map-style dataset interface (torch.utils.data.Dataset's
// __len__/__getitem__). Batches are expressed as *gotorch.Tensor[T] pairs: At must
// return per-sample feature/target tensors of fixed shape so the loader can
// Stack them.
type Dataset[T gotorch.DType] interface {
	Len() int
	At(i int) (*gotorch.Tensor[T], *gotorch.Tensor[T], error)
}

// TensorDataset wraps aligned feature/target sample slices
// (torch.utils.data.TensorDataset).
type TensorDataset[T gotorch.DType] struct {
	Features []*gotorch.Tensor[T]
	Targets  []*gotorch.Tensor[T]
}

// NewTensorDataset builds a validated dataset: both column slices must have
// the same length (torch: "Size mismatch between tensors"). torch's N-column
// form reduces to the feature/target pair the loader interface carries.
func NewTensorDataset[T gotorch.DType](features, targets []*gotorch.Tensor[T]) (*TensorDataset[T], error) {
	if len(features) != len(targets) {
		return nil, fmt.Errorf("data: size mismatch between tensors %d vs %d", len(features), len(targets))
	}
	return &TensorDataset[T]{Features: features, Targets: targets}, nil
}

// Len returns the sample count.
func (d *TensorDataset[T]) Len() int { return len(d.Features) }

// At returns the i-th (feature, target) pair, out-of-range reported as an
// error (torch IndexError) rather than a panic — sampler indices need not
// respect Len.
func (d *TensorDataset[T]) At(i int) (*gotorch.Tensor[T], *gotorch.Tensor[T], error) {
	if i < 0 || i >= len(d.Features) {
		return nil, nil, fmt.Errorf("data: dataset index %d out of range [0,%d)", i, len(d.Features))
	}
	if i >= len(d.Targets) {
		return nil, nil, fmt.Errorf("data: dataset index %d out of range [0,%d)", i, len(d.Targets))
	}
	return d.Features[i], d.Targets[i], nil
}

// Options carries the torch DataLoader keyword surface for map-style
// datasets. BatchSize <= 0 is torch batch_size=None: single unstacked
// samples.
type Options[T gotorch.DType] struct {
	BatchSize int
	Shuffle   bool
	Sampler   Sampler
	DropLast  bool
}

// DataLoader iterates a Dataset in batches (torch.utils.data.DataLoader).
// Shuffle draws a Fisher-Yates permutation from the root generator via
// RandPerm, so it is reproducible under ManualSeed/Seed; Sampler supplies
// the index order instead and is mutually exclusive with shuffle (torch
// ValueError). Each yield delivers the stacked (features, targets) batch of
// shape [batch, ...sample]; with batch_size=None the per-sample tensors are
// yielded unstacked. Batches are yielded via Go's range-over-func protocol
// instead of torch's __iter__/next: the difference is documented, not
// hidden.
type DataLoader[T gotorch.DType] struct {
	ds       Dataset[T]
	iterDS   IterableDataset[T]
	sampler  Sampler
	batch    int
	shuffle  bool
	dropLast bool
}

// NewLoader builds a loader from options. Sampler and Shuffle are mutually
// exclusive (torch: "sampler option is mutually exclusive with shuffle");
// the conflict is enforced here by construction-time error.
func NewLoader[T gotorch.DType](ds Dataset[T], o Options[T]) (*DataLoader[T], error) {
	if o.Sampler != nil && o.Shuffle {
		return nil, errors.New("data: sampler option is mutually exclusive with shuffle")
	}
	return &DataLoader[T]{ds: ds, sampler: o.Sampler, batch: o.BatchSize, shuffle: o.Shuffle, dropLast: o.DropLast}, nil
}

// NewDataLoader is the positional shorthand for NewLoader without a sampler.
// batch < 1 falls back to per-sample iteration (torch batch_size=None).
func NewDataLoader[T gotorch.DType](ds Dataset[T], batch int, shuffle, dropLast bool) *DataLoader[T] {
	l, _ := NewLoader(ds, Options[T]{BatchSize: batch, Shuffle: shuffle, DropLast: dropLast})
	return l
}

// NewIterableLoader builds a loader over an IterableDataset (torch
// DataLoader over an iterable-style dataset): samples stream in dataset
// order. Torch forbids shuffle and sampler here ("DataLoader with
// IterableDataset: expected unspecified shuffle option, but got
// shuffle=True"), so neither is exposed; randomize the stream with
// ShuffleBuffer. batch < 1 yields unstacked single samples (torch
// batch_size=None).
func NewIterableLoader[T gotorch.DType](ds IterableDataset[T], batch int, dropLast bool) *DataLoader[T] {
	return &DataLoader[T]{iterDS: ds, batch: batch, dropLast: dropLast}
}

// Batches returns an iterator over (features, targets) batches.
func (l *DataLoader[T]) Batches() (iter.Seq2[*gotorch.Tensor[T], *gotorch.Tensor[T]], error) {
	if l.iterDS != nil {
		return l.iterBatches()
	}
	return l.mapBatches()
}

// mapBatches batches a map-style dataset: the pass order comes from the
// sampler, the shuffle permutation, or dataset order.
func (l *DataLoader[T]) mapBatches() (iter.Seq2[*gotorch.Tensor[T], *gotorch.Tensor[T]], error) {
	order := make([]int, l.ds.Len())
	for i := range order {
		order[i] = i
	}
	switch {
	case l.sampler != nil:
		idx, err := l.sampler.Indices()
		if err != nil {
			return nil, err
		}
		order = idx
	case l.shuffle:
		// Fisher-Yates via RandPerm on the root RNG — ManualSeed pins the
		// batch order across runs.
		perm, err := permIndices(l.ds.Len())
		if err != nil {
			return nil, err
		}
		order = perm
	}
	if l.batch < 1 {
		// torch batch_size=None: yield each sample unstacked.
		return func(yield func(*gotorch.Tensor[T], *gotorch.Tensor[T]) bool) {
			for _, i := range order {
				f, t, err := l.ds.At(i)
				if err != nil {
					return
				}
				if !yield(f, t) {
					return
				}
			}
		}, nil
	}
	n := len(order)
	if l.dropLast {
		n -= n % l.batch
	}
	fs := make([]*gotorch.Tensor[T], 0, l.batch)
	ts := make([]*gotorch.Tensor[T], 0, l.batch)
	return func(yield func(*gotorch.Tensor[T], *gotorch.Tensor[T]) bool) {
		for start := 0; start < n; start += l.batch {
			end := min(start+l.batch, n)
			fs, ts = fs[:0], ts[:0]
			for _, idx := range order[start:end] {
				f, t, err := l.ds.At(idx)
				if err != nil {
					return
				}
				fs = append(fs, f)
				ts = append(ts, t)
			}
			bf, bt, ok := stackBatch(fs, ts)
			if !ok || !yield(bf, bt) {
				return
			}
		}
	}, nil
}

// iterBatches batches an IterableDataset's stream: consecutive samples form
// each batch; dropLast drops the trailing partial batch.
func (l *DataLoader[T]) iterBatches() (iter.Seq2[*gotorch.Tensor[T], *gotorch.Tensor[T]], error) {
	samples, err := l.iterDS.Samples()
	if err != nil {
		return nil, err
	}
	if l.batch < 1 {
		return samples, nil
	}
	return func(yield func(*gotorch.Tensor[T], *gotorch.Tensor[T]) bool) {
		fs := make([]*gotorch.Tensor[T], 0, l.batch)
		ts := make([]*gotorch.Tensor[T], 0, l.batch)
		for f, t := range samples {
			fs = append(fs, f)
			ts = append(ts, t)
			if len(fs) < l.batch {
				continue
			}
			bf, bt, ok := stackBatch(fs, ts)
			if !ok || !yield(bf, bt) {
				return
			}
			fs, ts = fs[:0], ts[:0]
		}
		if len(fs) == 0 || l.dropLast {
			return
		}
		if bf, bt, ok := stackBatch(fs, ts); ok {
			yield(bf, bt)
		}
	}, nil
}

// stackBatch Stacks per-sample tensors into a batch; false means a stack
// failed and the pass ends silently (torch raising inside __next__).
func stackBatch[T gotorch.DType](fs, ts []*gotorch.Tensor[T]) (*gotorch.Tensor[T], *gotorch.Tensor[T], bool) {
	bf, err := gotorch.Stack(fs, 0)
	if err != nil {
		return nil, nil, false
	}
	bt, err := gotorch.Stack(ts, 0)
	if err != nil {
		return nil, nil, false
	}
	return bf, bt, true
}
