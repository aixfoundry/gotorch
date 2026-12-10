package data

import (
	"iter"

	"github.com/aixfoundry/gotorch"
)

// Minimal torch.utils.data core: Dataset / TensorDataset / DataLoader with
// batchSize, shuffle and dropLast. Torch's full surface (Samplers,
// DataPipes, collate_fn, num_workers, Dataset __len__/__getitem__ protocol,
// map-style vs iterable-style) is N/A here — see the core-API audit table.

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

// Len returns the sample count.
func (d *TensorDataset[T]) Len() int { return len(d.Features) }

// At returns the i-th (feature, target) pair.
func (d *TensorDataset[T]) At(i int) (*gotorch.Tensor[T], *gotorch.Tensor[T], error) {
	return d.Features[i], d.Targets[i], nil
}

// DataLoader iterates a Dataset in batches (torch.utils.data.DataLoader).
// Shuffle draws a Fisher-Yates permutation from the root generator, so it is
// reproducible under ManualSeed/Seed. Each yield delivers the stacked
// (features, targets) batch of shape [batch, ...sample]. Batches are yielded
// via Go's range-over-func protocol instead of torch's __iter__/next: the
// difference is documented, not hidden.
type DataLoader[T gotorch.DType] struct {
	ds       Dataset[T]
	batch    int
	shuffle  bool
	dropLast bool
}

// NewDataLoader builds a loader. batch < 1 falls back to the full dataset
// (torch batch_size=None behaviour).
func NewDataLoader[T gotorch.DType](ds Dataset[T], batch int, shuffle, dropLast bool) *DataLoader[T] {
	if batch < 1 || batch > ds.Len() {
		batch = ds.Len()
	}
	return &DataLoader[T]{ds: ds, batch: batch, shuffle: shuffle, dropLast: dropLast}
}

// Batches returns an iterator over (features, targets) batches.
func (l *DataLoader[T]) Batches() (iter.Seq2[*gotorch.Tensor[T], *gotorch.Tensor[T]], error) {
	order := make([]int, l.ds.Len())
	for i := range order {
		order[i] = i
	}
	if l.shuffle {
		// Fisher-Yates on the root RNG — RandPerm draws the identical
		// permutation (same loop over the same generator Rand/Randn use),
		// so ManualSeed pins the batch order across runs.
		perm, err := gotorch.RandPerm(len(order))
		if err != nil {
			return nil, err
		}
		for i, v := range perm.Data() {
			order[i] = int(v)
		}
	}
	n := len(order)
	if l.dropLast {
		n = n - n%l.batch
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
			bf, err := gotorch.Stack(fs, 0)
			if err != nil {
				return
			}
			bt, err := gotorch.Stack(ts, 0)
			if err != nil {
				return
			}
			if !yield(bf, bt) {
				return
			}
		}
	}, nil
}
