package data

import (
	"slices"
	"testing"

	"github.com/aixfoundry/gotorch"
)

// TestSequentialSampler pins the identity order 0..n-1.
func TestSequentialSampler(t *testing.T) {
	idx, err := NewSequentialSampler(5).Indices()
	requireNoErr(t, err)
	if !slices.Equal(idx, []int{0, 1, 2, 3, 4}) {
		t.Fatalf("sequential indices %v, want 0..4", idx)
	}
}

// TestRandomSamplerPermutation pins replacement=false: a permutation of
// 0..n-1, reproducible under the same ManualSeed, and identical to the
// DataLoader shuffle order under that seed (both draw RandPerm).
func TestRandomSamplerPermutation(t *testing.T) {
	gotorch.ManualSeed(11)
	idx, err := NewRandomSampler(5, false, 0).Indices()
	requireNoErr(t, err)
	sorted := slices.Clone(idx)
	slices.Sort(sorted)
	if !slices.Equal(sorted, []int{0, 1, 2, 3, 4}) {
		t.Fatalf("not a permutation: %v", idx)
	}
	gotorch.ManualSeed(11)
	again, err := NewRandomSampler(5, false, 0).Indices()
	requireNoErr(t, err)
	if !slices.Equal(idx, again) {
		t.Fatalf("same seed diverged: %v vs %v", idx, again)
	}
	// DataLoader(shuffle) and RandomSampler(false) share the RandPerm draw;
	// flat batch data holds sample heads at stride 2.
	gotorch.ManualSeed(21)
	idx2, err := NewRandomSampler(4, false, 0).Indices()
	requireNoErr(t, err)
	gotorch.ManualSeed(21)
	it, err := NewDataLoader[float64](dsOf(t), 4, true, false).Batches()
	requireNoErr(t, err)
	var heads []float64
	for bf := range it {
		d := bf.Data()
		for k := 0; k < len(d); k += 2 {
			heads = append(heads, d[k])
		}
	}
	for i, h := range heads {
		if int(h) != idx2[i] {
			t.Fatalf("loader order %v != sampler %v", heads, idx2)
		}
	}
}

// TestRandomSamplerReplacement pins replacement=true: numSamples randint
// draws over 0..n-1, roughly uniform, numSamples honored.
func TestRandomSamplerReplacement(t *testing.T) {
	gotorch.ManualSeed(31)
	const n, num = 4, 4000
	idx, err := NewRandomSampler(n, true, num).Indices()
	requireNoErr(t, err)
	if len(idx) != num {
		t.Fatalf("got %d draws, want %d", len(idx), num)
	}
	counts := make([]int, n)
	for _, v := range idx {
		if v < 0 || v >= n {
			t.Fatalf("draw out of range: %d", v)
		}
		counts[v]++
	}
	for i, c := range counts {
		if float64(c)/num < 0.20 || float64(c)/num > 0.30 {
			t.Fatalf("index %d freq %.3f, want ~0.25", i, float64(c)/num)
		}
	}
	// numSamples <= 0 falls back to n (torch num_samples=None).
	gotorch.ManualSeed(32)
	idx, err = NewRandomSampler(n, true, 0).Indices()
	requireNoErr(t, err)
	if len(idx) != n {
		t.Fatalf("default numSamples %d, want %d", len(idx), n)
	}
}

// TestSubsetRandomSampler pins a permutation of exactly the subset,
// reproducible under the same seed.
func TestSubsetRandomSampler(t *testing.T) {
	gotorch.ManualSeed(9)
	idx, err := NewSubsetRandomSampler([]int{1, 3, 4}).Indices()
	requireNoErr(t, err)
	sorted := slices.Clone(idx)
	slices.Sort(sorted)
	if !slices.Equal(sorted, []int{1, 3, 4}) {
		t.Fatalf("subset sampler yielded %v, want perm of {1,3,4}", idx)
	}
	gotorch.ManualSeed(9)
	again, err := NewSubsetRandomSampler([]int{1, 3, 4}).Indices()
	requireNoErr(t, err)
	if !slices.Equal(idx, again) {
		t.Fatalf("same seed diverged: %v vs %v", idx, again)
	}
}

// TestWeightedRandomSamplerFrequency pins the multinomial distribution: with
// weights [1,3] over 20000 draws the frequency of index 0 is 0.25 ± 0.01
// (torch probe: 0.2468), and zero-weight indices are never drawn.
func TestWeightedRandomSamplerFrequency(t *testing.T) {
	gotorch.ManualSeed(0)
	const num = 20000
	idx, err := NewWeightedRandomSampler([]float64{1, 3}, num, true).Indices()
	requireNoErr(t, err)
	if len(idx) != num {
		t.Fatalf("got %d draws, want %d", len(idx), num)
	}
	var c0 int
	for _, v := range idx {
		if v != 0 && v != 1 {
			t.Fatalf("draw out of support: %d", v)
		}
		if v == 0 {
			c0++
		}
	}
	if f := float64(c0) / num; f < 0.24 || f > 0.26 {
		t.Fatalf("weight-1 index freq %.4f, want ~0.25", f)
	}
	// Zero weight is never drawn.
	gotorch.ManualSeed(2)
	idx, err = NewWeightedRandomSampler([]float64{3, 0}, 5000, true).Indices()
	requireNoErr(t, err)
	for _, v := range idx {
		if v != 0 {
			t.Fatalf("zero-weight index drawn: %d", v)
		}
	}
}

// TestWeightedRandomSamplerWithoutReplacement pins that without replacement
// each index is drawn at most once and num_samples > len(weights) errors
// (torch: "cannot sample n_sample > prob_dist.size(-1) samples without
// replacement").
func TestWeightedRandomSamplerWithoutReplacement(t *testing.T) {
	gotorch.ManualSeed(1)
	idx, err := NewWeightedRandomSampler([]float64{1, 3}, 2, false).Indices()
	requireNoErr(t, err)
	sorted := slices.Clone(idx)
	slices.Sort(sorted)
	if !slices.Equal(sorted, []int{0, 1}) {
		t.Fatalf("without replacement drew %v, want each once", idx)
	}
	_, err = NewWeightedRandomSampler([]float64{1, 3}, 5, false).Indices()
	if err == nil {
		t.Fatal("num_samples > support without replacement must error")
	}
	// Degenerate weights surface torch's multinomial validation.
	if _, err = NewWeightedRandomSampler([]float64{0, 0}, 1, true).Indices(); err == nil {
		t.Fatal("all-zero weights must error")
	}
}

// TestBatchSampler pins batch-of-indices grouping and drop_last: 7 indices,
// batch 3 → [0,1,2],[3,4,5],[6] (tail kept) / first two batches (dropped).
func TestBatchSampler(t *testing.T) {
	check := func(drop bool, want [][]int) {
		t.Helper()
		bs, err := NewBatchSampler(NewSequentialSampler(7), 3, drop)
		requireNoErr(t, err)
		it, err := bs.Batches()
		requireNoErr(t, err)
		var got [][]int
		for b := range it {
			got = append(got, slices.Clone(b))
		}
		if !slices.EqualFunc(got, want, slices.Equal[[]int]) {
			t.Fatalf("drop=%v batches %v, want %v", drop, got, want)
		}
	}
	check(false, [][]int{{0, 1, 2}, {3, 4, 5}, {6}})
	check(true, [][]int{{0, 1, 2}, {3, 4, 5}})
	// torch: batch_size must be a positive integer.
	if _, err := NewBatchSampler(NewSequentialSampler(7), 0, false); err == nil {
		t.Fatal("batch 0 must error")
	}
}

// TestLoaderSamplerInjection pins DataLoader(dataset, sampler=...): a
// SequentialSampler reproduces the ordered pass, a seeded RandomSampler is
// reproducible, drop_last applies to the sampler's pass, and shuffle+sampler
// conflict raises torch's mutual-exclusion error.
func TestLoaderSamplerInjection(t *testing.T) {
	ds := dsOf(t)
	l, err := NewLoader[float64](ds, Options[float64]{BatchSize: 2, Sampler: NewSequentialSampler(4)})
	requireNoErr(t, err)
	it, err := l.Batches()
	requireNoErr(t, err)
	var heads []float64
	for bf := range it {
		heads = append(heads, bf.Data()[0])
	}
	if !slices.Equal(heads, []float64{0, 2}) {
		t.Fatalf("sequential-sampler batch heads %v, want [0 2]", heads)
	}
	collect := func() []float64 {
		gotorch.ManualSeed(41)
		l, err := NewLoader[float64](dsOf(t), Options[float64]{BatchSize: 4, Sampler: NewRandomSampler(4, false, 0)})
		requireNoErr(t, err)
		it, err := l.Batches()
		requireNoErr(t, err)
		var heads []float64
		for bf := range it {
			d := bf.Data()
			for k := 0; k < len(d); k += 2 {
				heads = append(heads, d[k])
			}
		}
		return heads
	}
	first, second := collect(), collect()
	if !slices.Equal(first, second) || len(first) != 4 {
		t.Fatalf("seeded sampler pass %v vs %v", first, second)
	}
	// drop_last with sampler: 5 indices, batch 2 → two full batches.
	l, err = NewLoader[float64](dsOf(t), Options[float64]{
		BatchSize: 2, DropLast: true, Sampler: NewSequentialSampler(5),
	})
	requireNoErr(t, err)
	it, err = l.Batches()
	requireNoErr(t, err)
	n := 0
	for bf := range it {
		if bf.Shape()[0] != 2 {
			t.Fatalf("drop_last sampler batch size %d", bf.Shape()[0])
		}
		n++
	}
	if n != 2 {
		t.Fatalf("got %d batches, want 2", n)
	}
	// Mutual exclusion (torch ValueError).
	if _, err := NewLoader[float64](ds, Options[float64]{BatchSize: 2, Shuffle: true, Sampler: NewSequentialSampler(4)}); err == nil {
		t.Fatal("shuffle + sampler must error")
	}
}

// TestLoaderPerSample pins batch_size=None: each sample yielded unstacked,
// no batch dim, in pass order.
func TestLoaderPerSample(t *testing.T) {
	it, err := NewDataLoader[float64](dsOf(t), 0, false, false).Batches()
	requireNoErr(t, err)
	n := 0
	for bf, bt := range it {
		if !slices.Equal(bf.Shape(), []int{1, 2}) || !slices.Equal(bt.Shape(), []int{1, 1}) {
			t.Fatalf("per-sample shapes %v / %v, want sample shapes", bf.Shape(), bt.Shape())
		}
		if !slices.Equal(bf.Data(), []float64{float64(n), float64(n + 1)}) {
			t.Fatalf("sample %d data %v", n, bf.Data())
		}
		n++
	}
	if n != 4 {
		t.Fatalf("got %d samples, want 4", n)
	}
	// Shuffled per-sample is a reproducible permutation.
	collect := func() []float64 {
		gotorch.ManualSeed(51)
		it, err := NewDataLoader[float64](dsOf(t), 0, true, false).Batches()
		requireNoErr(t, err)
		var heads []float64
		for bf := range it {
			heads = append(heads, bf.Data()[0])
		}
		return heads
	}
	first, second := collect(), collect()
	if !slices.Equal(first, second) || len(first) != 4 {
		t.Fatalf("per-sample shuffle unstable: %v vs %v", first, second)
	}
	sorted := slices.Clone(first)
	slices.Sort(sorted)
	if sorted[0] != 0 || sorted[3] != 3 {
		t.Fatalf("per-sample shuffle lost samples: %v", first)
	}
}

// TestLoaderBatchLargerThanDataset pins torch's behavior with batch_size >
// len(dataset): one partial batch (dropped entirely under drop_last).
func TestLoaderBatchLargerThanDataset(t *testing.T) {
	ds := dsOf(t)
	it, err := NewDataLoader[float64](ds, 8, false, false).Batches()
	requireNoErr(t, err)
	n := 0
	for bf := range it {
		if bf.Shape()[0] != 4 {
			t.Fatalf("batch size %d, want 4", bf.Shape()[0])
		}
		n++
	}
	if n != 1 {
		t.Fatalf("got %d batches, want 1", n)
	}
	it, err = NewDataLoader[float64](ds, 8, false, true).Batches()
	requireNoErr(t, err)
	for range it {
		t.Fatal("drop_last with batch_size > len must yield nothing")
	}
}
