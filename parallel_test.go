package gotorch

import (
	"math"
	"slices"
	"testing"
)

// setParallelKnob forces the parallel kernel knob and restores it on cleanup.
// workers=1 selects the original serial kernel path; 0 = auto (GOMAXPROCS).
func setParallelKnob(t *testing.T, workers int) {
	t.Helper()
	old := parallelWorkers
	parallelWorkers = workers
	t.Cleanup(func() { parallelWorkers = old })
}

// bitsEqual compares two tensors element-wise at the bit level (the red line:
// parallel results must be bitwise identical to the serial kernel path).
func bitsEqual[T DType](t *testing.T, tag string, a, b *Tensor[T]) {
	t.Helper()
	if !slices.Equal(a.Shape(), b.Shape()) {
		t.Fatalf("%s: shape %v vs %v", tag, a.Shape(), b.Shape())
	}
	switch x := any(a.Impl.Data).(type) {
	case []float32:
		y := any(b.Impl.Data).([]float32)
		for i := range x {
			if math.Float32bits(x[i]) != math.Float32bits(y[i]) {
				t.Fatalf("%s: element %d differs bitwise: %v vs %v", tag, i, x[i], y[i])
			}
		}
	case []float64:
		y := any(b.Impl.Data).([]float64)
		for i := range x {
			if math.Float64bits(x[i]) != math.Float64bits(y[i]) {
				t.Fatalf("%s: element %d differs bitwise: %v vs %v", tag, i, x[i], y[i])
			}
		}
	default:
		x2, y2 := any(a.Impl.Data).([]T), any(b.Impl.Data).([]T)
		for i := range x2 {
			if x2[i] != y2[i] {
				t.Fatalf("%s: element %d differs: %v vs %v", tag, i, x2[i], y2[i])
			}
		}
	}
}

// detTensor builds a tensor with deterministic non-degenerate data (mixed
// signs and magnitudes, no NaN/Inf), shaped per sizes.
func detTensor[T DType](t *testing.T, sizes []int) *Tensor[T] {
	t.Helper()
	n := product(sizes)
	data := make([]T, n)
	for i := range n {
		data[i] = fromFloat64[T](float64((i*37)%211-105) / 8)
	}
	x, err := tensorFrom(data, sizes)
	if err != nil {
		t.Fatalf("detTensor: %v", err)
	}
	return x
}

// runSerialParallel runs f twice — once forced to the original serial kernel
// path and once forced parallel (4 workers, threshold 1, so every shape
// partitions) — and requires bitwise equality. The forced-parallel tiny
// shapes exercise chunk boundaries (uneven chunks, mid-batch row splits).
func runSerialParallel[T DType](t *testing.T, tag string, f func() (*Tensor[T], error)) {
	t.Helper()
	setParallelKnob(t, 1)
	oldT := parallelThreshold
	parallelThreshold = math.MaxInt
	serial, err := f()
	parallelThreshold = oldT
	if err != nil {
		t.Fatalf("%s serial: %v", tag, err)
	}
	setParallelKnob(t, 4)
	parallelThreshold = 1
	parallel, err := f()
	parallelThreshold = oldT
	if err != nil {
		t.Fatalf("%s parallel: %v", tag, err)
	}
	bitsEqual(t, tag, serial, parallel)
}

// mustT wraps an op returning (tensor, error) for expression positions.
func mustT[T DType](x *Tensor[T], err error) *Tensor[T] {
	if err != nil {
		panic(err)
	}
	return x
}

// TestParallelMatmulBitwise pins bitwise equality of the parallel matmul
// kernel against the forced-serial path across shapes and layouts.
func TestParallelMatmulBitwise(t *testing.T) {
	shapes := [][4]int{
		{512, 512, 512, 512},
		{1024, 8, 8, 1024},  // skinny：行数多、k/n 小
		{257, 131, 263, 67}, // 质数尺寸：不对齐分块
		{1, 999, 999, 1},
		{333, 65, 65, 17},
		{16, 70, 70, 90},
	}
	for _, s := range shapes {
		m, k, n := s[0], s[1], s[3]
		t.Run(itoa(m)+"x"+itoa(k)+"x"+itoa(n), func(t *testing.T) {
			a := detTensor[float64](t, []int{m, k})
			b := detTensor[float64](t, []int{k, n})
			c := detTensor[float64](t, []int{n, k}) // cᵀ 是 [k,n] 非连续视图
			d := detTensor[float64](t, []int{k, m}) // dᵀ 是 [m,k] 非连续视图
			runSerialParallel(t, "mm", func() (*Tensor[float64], error) { return MatMul(a, b) })
			runSerialParallel(t, "bT", func() (*Tensor[float64], error) { return MatMul(a, mustT(c.Transpose(0, 1))) })
			runSerialParallel(t, "aT", func() (*Tensor[float64], error) { return MatMul(mustT(d.Transpose(0, 1)), b) })
		})
	}
}

// TestParallelMatmulF32 covers the float32 fast-path dispatch.
func TestParallelMatmulF32(t *testing.T) {
	a := detTensor[float32](t, []int{513, 129})
	b := detTensor[float32](t, []int{129, 71})
	c := detTensor[float32](t, []int{71, 129})
	runSerialParallel(t, "f32", func() (*Tensor[float32], error) { return MatMul(a, b) })
	runSerialParallel(t, "f32/T", func() (*Tensor[float32], error) { return MatMul(a, mustT(c.Transpose(0, 1))) })
}

// TestParallelMatmulHalf covers the decode→f32 GEMM→encode path (the f32
// GEMM inside is what gets parallelized).
func TestParallelMatmulHalf(t *testing.T) {
	a := detTensor[Float16](t, []int{300, 100})
	b := detTensor[Float16](t, []int{100, 90})
	runSerialParallel(t, "f16", func() (*Tensor[Float16], error) { return MatMul(a, b) })
}

// TestParallelMatmulInt64 pins the serial-only int64 path (unchanged code;
// both knobs must produce identical results).
func TestParallelMatmulInt64(t *testing.T) {
	a := detTensor[int64](t, []int{40, 30})
	b := detTensor[int64](t, []int{30, 20})
	runSerialParallel(t, "i64", func() (*Tensor[int64], error) { return MatMul(a, b) })
}

// TestParallelBmmBitwise covers batched matmul: units = batch slots × rows,
// including broadcast batch dims and the batchedMatmulStack (addbmm core)
// composite matmulND + Sum(0).
func TestParallelBmmBitwise(t *testing.T) {
	a := detTensor[float64](t, []int{16, 130, 70})
	b := detTensor[float64](t, []int{16, 70, 90})
	runSerialParallel(t, "bmm", func() (*Tensor[float64], error) { return Bmm(a, b) })
	runSerialParallel(t, "bmm-stack", func() (*Tensor[float64], error) { return batchedMatmulStack(a, b) })
	// 广播 batch：a 单批广播到 b 的 4 批（batch stride 0）。
	a1 := detTensor[float64](t, []int{1, 130, 70})
	b4 := detTensor[float64](t, []int{4, 70, 90})
	runSerialParallel(t, "bmm-broadcast", func() (*Tensor[float64], error) { return MatMul(a1, b4) })
}

// TestParallelSumMeanBitwise pins the parallel reduce against the serial
// reduceKeep path: leading/trailing reduced blocks, strided views, halves.
func TestParallelSumMeanBitwise(t *testing.T) {
	shapes := [][]int{{2048, 512}, {64, 300, 200}, {17, 513, 3}, {65537}}
	for _, s := range shapes {
		for _, dims := range validDimSets(len(s)) {
			tag := sumTag(s, dims)
			t.Run(tag, func(t *testing.T) {
				x := detTensor[float64](t, s)
				runSerialParallel(t, tag+"/sum", func() (*Tensor[float64], error) { return Sum(x, dims...) })
				runSerialParallel(t, tag+"/mean", func() (*Tensor[float64], error) { return Mean(x, dims...) })
			})
		}
	}
	t.Run("strided-view", func(t *testing.T) {
		x := mustT(detTensor[float64](t, []int{700, 500}).Transpose(0, 1)) // 非连续视图
		runSerialParallel(t, "view/sum1", func() (*Tensor[float64], error) { return Sum(x, 1) })
		runSerialParallel(t, "view/sum0", func() (*Tensor[float64], error) { return Sum(x, 0) })
	})
	t.Run("f32", func(t *testing.T) {
		x := detTensor[float32](t, []int{900, 800})
		runSerialParallel(t, "f32/sum0", func() (*Tensor[float32], error) { return Sum(x, 0) })
		runSerialParallel(t, "f32/sum-last", func() (*Tensor[float32], error) { return Sum(x, -1) })
	})
	t.Run("f16", func(t *testing.T) {
		x := detTensor[Float16](t, []int{800, 600})
		runSerialParallel(t, "f16/sum0", func() (*Tensor[Float16], error) { return Sum(x, 0) })
	})
}

// TestParallelAutoBitwise pins auto (knob=0, real GOMAXPROCS, real threshold)
// against serial on above-threshold shapes — the configuration production
// actually runs.
func TestParallelAutoBitwise(t *testing.T) {
	a := detTensor[float64](t, []int{600, 600})
	b := detTensor[float64](t, []int{600, 600})
	setParallelKnob(t, 1)
	serial, _ := MatMul(a, b)
	setParallelKnob(t, 0)
	auto, err := MatMul(a, b)
	if err != nil {
		t.Fatal(err)
	}
	bitsEqual(t, "auto-matmul", serial, auto)

	x := detTensor[float64](t, []int{1200, 900})
	setParallelKnob(t, 1)
	sserial, _ := Sum(x, 0)
	setParallelKnob(t, 0)
	sauto, err := Sum(x, 0)
	if err != nil {
		t.Fatal(err)
	}
	bitsEqual(t, "auto-sum", sserial, sauto)
}

// TestParallelMatmulEmpty pins the degenerate shapes (m=0 / k=0 / empty
// batch) that the serial mmLoop tolerated (range-over-int zero iterations):
// the range kernels must not divide by zero and must stay bitwise equal.
func TestParallelMatmulEmpty(t *testing.T) {
	a := detTensor[float64](t, []int{0, 8})
	b := detTensor[float64](t, []int{8, 4})
	runSerialParallel(t, "m0", func() (*Tensor[float64], error) { return MatMul(a, b) })
	a2 := detTensor[float64](t, []int{4, 0})
	b2 := detTensor[float64](t, []int{0, 5})
	runSerialParallel(t, "k0", func() (*Tensor[float64], error) { return MatMul(a2, b2) })
	a3 := detTensor[float64](t, []int{0, 3, 4})
	b3 := detTensor[float64](t, []int{0, 4, 5})
	runSerialParallel(t, "batch0", func() (*Tensor[float64], error) { return Bmm(a3, b3) })
}

// TestParallelReduceEngaged pins that both legal block layouts (leading and
// trailing reduced block) actually take the parallel path above threshold,
// and that a separated block (F R F) declines to serial.
func TestParallelReduceEngaged(t *testing.T) {
	setParallelKnob(t, 4)
	oldT := parallelThreshold
	parallelThreshold = 1
	t.Cleanup(func() { parallelThreshold = oldT })
	x := detTensor[float64](t, []int{8, 6, 4})
	impl := x.Impl
	for _, c := range []struct {
		name string
		drop map[int]bool
		want bool
	}{
		{"leading-block", map[int]bool{0: true, 1: true}, true},
		{"trailing-block", map[int]bool{1: true, 2: true}, true},
		{"single-dim0", map[int]bool{0: true}, true},
		{"single-dim-last", map[int]bool{2: true}, true},
		{"separated", map[int]bool{1: true}, false},
		{"full-reduction", map[int]bool{0: true, 1: true, 2: true}, false},
	} {
		slots := 1
		for i := range impl.Sizes {
			if !c.drop[i] {
				slots *= impl.Sizes[i]
			}
		}
		data := make([]float64, slots)
		if got := reduceParallelInto(data, impl, c.drop, addRed[float64]); got != c.want {
			t.Fatalf("%s: engaged=%v want %v", c.name, got, c.want)
		}
	}
}

// TestParallelWorkerPanic verifies a panicking worker does not lose the
// panic: it is rethrown on the caller after the join.
func TestParallelWorkerPanic(t *testing.T) {
	defer func() {
		if r := recover(); r == nil {
			t.Fatal("expected worker panic to be rethrown")
		}
	}()
	parallelFor(8, func(lo, hi int) {
		if lo >= 4 {
			panic("worker boom")
		}
	})
}

// validDimSets enumerates full-reduction plus per-position reductions that
// are valid for rank n (including the prefix/suffix multi-dim blocks).
func validDimSets(n int) [][]int {
	sets := [][]int{{}}
	for d := range n {
		sets = append(sets, []int{d})
	}
	if n >= 2 {
		sets = append(sets, []int{0, 1}, []int{n - 2, n - 1}, []int{0, n - 1})
	}
	return sets
}

func sumTag(sizes, dims []int) string {
	tag := "x"
	for _, v := range sizes {
		tag += itoa(v) + "x"
	}
	tag += "dims"
	if len(dims) == 0 {
		return tag + "all"
	}
	for _, v := range dims {
		tag += itoa(v) + "_"
	}
	return tag
}

func itoa(v int) string {
	if v == 0 {
		return "0"
	}
	neg := v < 0
	if neg {
		v = -v
	}
	var b [20]byte
	i := len(b)
	for v > 0 {
		i--
		b[i] = byte('0' + v%10)
		v /= 10
	}
	if neg {
		i--
		b[i] = '-'
	}
	return string(b[i:])
}
