package data

import (
	"iter"
	"slices"
	"testing"

	"github.com/aixfoundry/gotorch"
)

// sliceIterable is a minimal IterableDataset yielding samples i = [i, i+1] /
// [2i] in stream order.
type sliceIterable struct{ n int }

func (s *sliceIterable) Samples() (iter.Seq2[*gotorch.Tensor[float64], *gotorch.Tensor[float64]], error) {
	return func(yield func(*gotorch.Tensor[float64], *gotorch.Tensor[float64]) bool) {
		for i := range s.n {
			f, err := gotorch.New([]float64{float64(i), float64(i + 1)}, 1, 2)
			if err != nil {
				return
			}
			tg, err := gotorch.New([]float64{float64(2 * i)}, 1, 1)
			if err != nil {
				return
			}
			if !yield(f, tg) {
				return
			}
		}
	}, nil
}

// TestSubset pins index mapping: Len, At via indices, out-of-range error
// (torch IndexError).
func TestSubset(t *testing.T) {
	base := dsOf(t) // feature i = [i, i+1]
	sub := NewSubset[float64](base, []int{3, 0, 2})
	if sub.Len() != 3 {
		t.Fatalf("subset Len %d, want 3", sub.Len())
	}
	for pos, want := range []int{3, 0, 2} {
		f, _, err := sub.At(pos)
		requireNoErr(t, err)
		if !slices.Equal(f.Data(), []float64{float64(want), float64(want + 1)}) {
			t.Fatalf("sub.At(%d) = %v, want dataset row %d", pos, f.Data(), want)
		}
	}
	if _, _, err := sub.At(3); err == nil {
		t.Fatal("subset index out of range must error")
	}
	// A sampler index beyond Len errors instead of panicking.
	if _, _, err := base.At(9); err == nil {
		t.Fatal("dataset index out of range must error")
	}
}

// TestSubsetThroughLoader pins the DataLoader over a Subset: batches follow
// subset order (torch DataLoader(Subset(...))).
func TestSubsetThroughLoader(t *testing.T) {
	sub := NewSubset[float64](dsOf(t), []int{3, 0, 2})
	it, err := NewDataLoader[float64](sub, 2, false, false).Batches()
	requireNoErr(t, err)
	var batches [][]float64
	for bf := range it {
		if bf.Shape()[0] > 2 {
			t.Fatalf("batch too large: %v", bf.Shape())
		}
		batches = append(batches, bf.Data())
	}
	want := [][]float64{{3, 4, 0, 1}, {2, 3}}
	if !slices.EqualFunc(batches, want, slices.Equal[[]float64]) {
		t.Fatalf("subset batches %v, want %v", batches, want)
	}
}

// TestConcatDataset pins cumulative index resolution: len, per-range At
// mapping, out-of-range error, empty-list error.
func TestConcatDataset(t *testing.T) {
	a := dsOf(t) // 4 samples: feature i = [i, i+1]
	b := dsOf(t)
	cat, err := NewConcatDataset[float64]([]Dataset[float64]{a, b})
	requireNoErr(t, err)
	if cat.Len() != 8 {
		t.Fatalf("concat Len %d, want 8", cat.Len())
	}
	for _, c := range []int{0, 3, 4, 7} {
		f, _, err := cat.At(c)
		requireNoErr(t, err)
		want := float64(c % 4)
		if !slices.Equal(f.Data(), []float64{want, want + 1}) {
			t.Fatalf("cat.At(%d) = %v, want row %d", c, f.Data(), c%4)
		}
	}
	if _, _, err := cat.At(8); err == nil {
		t.Fatal("concat index out of range must error")
	}
	if _, err := NewConcatDataset[float64](nil); err == nil {
		t.Fatal("empty concat must error")
	}
}

// TestIterableLoader pins the iterable-style pass: dataset order preserved,
// consecutive-sample batches, tail batch kept / dropped, per-sample mode.
func TestIterableLoader(t *testing.T) {
	it, err := NewIterableLoader[float64](&sliceIterable{n: 5}, 2, false).Batches()
	requireNoErr(t, err)
	var batches [][]float64
	for bf := range it {
		if !slices.Equal(bf.Shape(), []int{bf.Shape()[0], 1, 2}) {
			t.Fatalf("iterable batch shape %v", bf.Shape())
		}
		batches = append(batches, bf.Data())
	}
	want := [][]float64{{0, 1, 1, 2}, {2, 3, 3, 4}, {4, 5}}
	if !slices.EqualFunc(batches, want, slices.Equal[[]float64]) {
		t.Fatalf("iterable batches %v, want %v", batches, want)
	}
	// drop_last drops the tail batch.
	it, err = NewIterableLoader[float64](&sliceIterable{n: 5}, 2, true).Batches()
	requireNoErr(t, err)
	n := 0
	for bf := range it {
		if bf.Shape()[0] != 2 {
			t.Fatalf("drop_last iterable batch size %d", bf.Shape()[0])
		}
		n++
	}
	if n != 2 {
		t.Fatalf("drop_last iterable yielded %d batches, want 2", n)
	}
	// batch_size=None: unstacked per-sample passthrough.
	it, err = NewIterableLoader[float64](&sliceIterable{n: 3}, 0, false).Batches()
	requireNoErr(t, err)
	n = 0
	for bf, bt := range it {
		if !slices.Equal(bf.Shape(), []int{1, 2}) || !slices.Equal(bt.Shape(), []int{1, 1}) {
			t.Fatalf("iterable per-sample shapes %v / %v", bf.Shape(), bt.Shape())
		}
		if !slices.Equal(bf.Data(), []float64{float64(n), float64(n + 1)}) {
			t.Fatalf("iterable sample %d data %v", n, bf.Data())
		}
		n++
	}
	if n != 3 {
		t.Fatalf("iterable per-sample got %d, want 3", n)
	}
}

// collectBufferHeads drains a ShuffleBuffer stream into its feature heads.
func collectBufferHeads(t *testing.T, bufferSize, n int) []float64 {
	t.Helper()
	it, err := NewIterableLoader[float64](&sliceIterable{n: n}, 0, false).Batches()
	requireNoErr(t, err)
	var heads []float64
	for bf := range ShuffleBuffer(it, bufferSize) {
		heads = append(heads, bf.Data()[0])
	}
	return heads
}

// TestShuffleBuffer pins the torch .shuffle(buffer_size=n) semantics:
// buffer_size=1 is the identity, a sized buffer is deterministic under the
// same seed, and buffer_size >= n yields a full permutation that differs
// from the identity order (pinned seed, deterministic).
func TestShuffleBuffer(t *testing.T) {
	gotorch.ManualSeed(7)
	if got := collectBufferHeads(t, 1, 6); !slices.Equal(got, []float64{0, 1, 2, 3, 4, 5}) {
		t.Fatalf("buffer_size=1 must be identity, got %v", got)
	}
	gotorch.ManualSeed(7)
	first := collectBufferHeads(t, 3, 6)
	gotorch.ManualSeed(7)
	second := collectBufferHeads(t, 3, 6)
	if !slices.Equal(first, second) {
		t.Fatalf("same seed diverged: %v vs %v", first, second)
	}
	gotorch.ManualSeed(7)
	perm := collectBufferHeads(t, 6, 6)
	sorted := slices.Clone(perm)
	slices.Sort(sorted)
	if !slices.Equal(sorted, []float64{0, 1, 2, 3, 4, 5}) {
		t.Fatalf("full buffer lost samples: %v", perm)
	}
	if slices.Equal(perm, []float64{0, 1, 2, 3, 4, 5}) {
		t.Fatalf("seeded full-buffer permutation degenerated to identity: %v", perm)
	}
	// Different seed reorders deterministically (torch probe: seed 7 →
	// [0,1,3,2,5,4], seed 8 → [2,3,1,4,0,5]; distinct orders).
	gotorch.ManualSeed(8)
	other := collectBufferHeads(t, 3, 6)
	if slices.Equal(first, other) {
		t.Fatalf("seeds 7 and 8 produced the same buffer order: %v", first)
	}
}

// TestNewTensorDatasetLen pins the torch size-mismatch assertion and that a
// mismatched struct literal cannot panic At.
func TestNewTensorDatasetLen(t *testing.T) {
	ds := dsOf(t)
	built, err := NewTensorDataset[float64](ds.Features, ds.Targets)
	requireNoErr(t, err)
	if built.Len() != 4 {
		t.Fatalf("Len %d, want 4", built.Len())
	}
	if _, err := NewTensorDataset[float64](ds.Features, ds.Targets[:3]); err == nil {
		t.Fatal("size mismatch must error")
	}
	// A mismatched literal must not panic At (trust boundary).
	bad := &TensorDataset[float64]{Features: ds.Features[:2], Targets: ds.Targets}
	if _, _, err := bad.At(2); err == nil {
		t.Fatal("target column out of range must error")
	}
}
