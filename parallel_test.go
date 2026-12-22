package gotorch

import (
	"math"
	"slices"
	"sync"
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

// TestParallelMatmulInt64 covers the scalar int64 range path (no simd inner
// kernel; rows still partition across workers).
func TestParallelMatmulInt64(t *testing.T) {
	shapes := [][3]int{{513, 257, 129}, {40, 30, 20}, {1, 999, 3}}
	for _, s := range shapes {
		m, k, n := s[0], s[1], s[2]
		a := detTensor[int64](t, []int{m, k})
		b := detTensor[int64](t, []int{k, n})
		runSerialParallel(t, "i64/"+itoa(m)+"x"+itoa(k)+"x"+itoa(n), func() (*Tensor[int64], error) { return MatMul(a, b) })
	}
	// batched int64：units = batch × 行。
	a := detTensor[int64](t, []int{9, 200, 60})
	b := detTensor[int64](t, []int{9, 60, 80})
	runSerialParallel(t, "i64/bmm", func() (*Tensor[int64], error) { return Bmm(a, b) })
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
		// 多维归约块 + 非规范 stride：里程计路径（回归钉）。
		runSerialParallel(t, "view/sum01", func() (*Tensor[float64], error) { return Sum(x, 0, 1) })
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

// TestParallelReduceEngaged pins the engage/decline matrix of the parallel
// reduce: any free/reduced layout with ≥2 output slots engages (prefix,
// trailing, single dims, separated F-R-F and R-F-R blocks); degenerate folds
// and full reductions (single slot) decline to serial.
func TestParallelReduceEngaged(t *testing.T) {
	setParallelKnob(t, 4)
	oldT := parallelThreshold
	parallelThreshold = 1
	t.Cleanup(func() { parallelThreshold = oldT })
	x := detTensor[float64](t, []int{8, 6, 4})
	impl := x.Impl
	// size-1 归约维张量：redSize==1 退化（无可折叠元素）。
	y := detTensor[float64](t, []int{1, 12})
	for _, c := range []struct {
		name string
		impl *TensorImpl[float64]
		drop map[int]bool
		want bool
	}{
		{"leading-block", impl, map[int]bool{0: true, 1: true}, true},
		{"trailing-block", impl, map[int]bool{1: true, 2: true}, true},
		{"single-dim0", impl, map[int]bool{0: true}, true},
		{"single-dim-last", impl, map[int]bool{2: true}, true},
		{"separated-F-R-F", impl, map[int]bool{1: true}, true},
		{"separated-R-F-R", impl, map[int]bool{0: true, 2: true}, true},
		{"full-reduction", impl, map[int]bool{0: true, 1: true, 2: true}, false},
		{"degenerate-redsize1", y.Impl, map[int]bool{0: true}, false},
	} {
		slots := 1
		for i := range c.impl.Sizes {
			if !c.drop[i] {
				slots *= c.impl.Sizes[i]
			}
		}
		data := make([]float64, slots)
		if got := reduceParallelInto(data, c.impl, c.drop, addRed[float64]); got != c.want {
			t.Fatalf("%s: engaged=%v want %v", c.name, got, c.want)
		}
	}
}

// TestParallelElementwiseBitwise pins bitwise equality of the parallel
// elementwise kernel (Add/Sub/Mul/Div, in-place variants, out variant)
// against the forced-serial path across dtypes, shapes and layouts.
func TestParallelElementwiseBitwise(t *testing.T) {
	shapes := [][]int{
		{1 << 21},      // 大一维
		{999983},       // 质数 numel：不对齐分块
		{17, 513, 257}, // 质数多维
		{64, 300, 111}, // 非 simd 宽度整数倍
		{131071},       // 2^17-1：simd 尾部 + 区间边界
	}
	for _, s := range shapes {
		t.Run(sumTag(s, nil)+"/f32", func(t *testing.T) {
			a, b := detTensor[float32](t, s), detTensor[float32](t, s)
			runSerialParallel(t, "add", func() (*Tensor[float32], error) { return a.Add(b) })
			runSerialParallel(t, "sub", func() (*Tensor[float32], error) { return a.Sub(b) })
			runSerialParallel(t, "mul", func() (*Tensor[float32], error) { return a.Mul(b) })
			runSerialParallel(t, "div", func() (*Tensor[float32], error) { return a.Div(b) })
		})
		t.Run(sumTag(s, nil)+"/f64", func(t *testing.T) {
			a, b := detTensor[float64](t, s), detTensor[float64](t, s)
			runSerialParallel(t, "add", func() (*Tensor[float64], error) { return a.Add(b) })
			runSerialParallel(t, "sub", func() (*Tensor[float64], error) { return a.Sub(b) })
			runSerialParallel(t, "mul", func() (*Tensor[float64], error) { return a.Mul(b) })
			runSerialParallel(t, "div", func() (*Tensor[float64], error) { return a.Div(b) })
		})
	}
	t.Run("inplace-and-out", func(t *testing.T) {
		a := detTensor[float64](t, []int{1 << 21})
		b := detTensor[float64](t, []int{1 << 21})
		runSerialParallel(t, "add_", func() (*Tensor[float64], error) { return a.Clone().AddInplace(b) })
		runSerialParallel(t, "mul_", func() (*Tensor[float64], error) { return a.Clone().MulInplace(b) })
		runSerialParallel(t, "out", func() (*Tensor[float64], error) {
			dst, err := Zeros[float64](1 << 21)
			if err != nil {
				return nil, err
			}
			return MulTo(dst, a, b)
		})
	})
	t.Run("broadcast-declined-still-equal", func(t *testing.T) {
		// 广播形态不走并行（binParallel 退出），但结果必须仍一致。
		a := detTensor[float64](t, []int{1 << 21})
		b := detTensor[float64](t, []int{1})
		runSerialParallel(t, "scalar-b", func() (*Tensor[float64], error) { return a.Mul(b) })
	})
}

// TestParallelElementwiseGate pins the binParallel engage/decline matrix:
// same-shape contiguous float32/64 engages above the threshold with ≥2
// workers; broadcast shapes, non-contiguous inputs, non-float dtypes, an
// unwritable dst and below-threshold sizes all decline.
func TestParallelElementwiseGate(t *testing.T) {
	setParallelKnob(t, 4)
	oldT := elementwiseParallelThreshold
	elementwiseParallelThreshold = 1
	t.Cleanup(func() { elementwiseParallelThreshold = oldT })

	a64, b64 := detTensor[float64](t, []int{256}), detTensor[float64](t, []int{256})
	if _, ok := binParallel[float64](nil, a64, b64, opAdd); !ok {
		t.Fatal("same-shape contiguous f64 must engage")
	}
	a32, b32 := detTensor[float32](t, []int{256}), detTensor[float32](t, []int{256})
	if _, ok := binParallel[float32](nil, a32, b32, opMul); !ok {
		t.Fatal("same-shape contiguous f32 must engage")
	}
	// broadcast
	if _, ok := binParallel[float64](nil, a64, detTensor[float64](t, []int{1}), opAdd); ok {
		t.Fatal("broadcast shape must decline")
	}
	// 非连续输入
	at := mustT(detTensor[float64](t, []int{16, 16}).Transpose(0, 1))
	if _, ok := binParallel[float64](nil, at, b64, opAdd); ok {
		t.Fatal("non-contiguous input must decline")
	}
	// 非 float dtype
	ai, bi := detTensor[int64](t, []int{256}), detTensor[int64](t, []int{256})
	if _, ok := binParallel[int64](nil, ai, bi, opAdd); ok {
		t.Fatal("int64 must decline")
	}
	// 不可整段写入的 dst（非连续视图）
	if _, ok := binParallel(at, a64, b64, opAdd); ok {
		t.Fatal("non-contiguous dst must decline")
	}
	// 阈值门控：workers=1 或 n < 阈值 → 单线程快档接入（不再退出）。
	setParallelKnob(t, 1)
	if _, ok := binParallel[float64](nil, a64, b64, opAdd); !ok {
		t.Fatal("workers=1 must engage the single-threaded tier")
	}
	setParallelKnob(t, 4)
	elementwiseParallelThreshold = 1 << 20
	if _, ok := binParallel[float64](nil, a64, b64, opAdd); !ok {
		t.Fatal("below elementwiseParallelThreshold must engage the single-threaded tier")
	}
}

// adversarialTensor builds a same-shape contiguous tensor tiled with
// bit-hostile values (NaN, ±0, ±Inf, subnormals, max, mixed signs).
func adversarialTensor[T DType](t *testing.T, n int) *Tensor[T] {
	t.Helper()
	var vals []float64
	switch any(*new(T)).(type) {
	case float32:
		vals = []float64{
			float64(math.NaN()), float64(math.Inf(1)), float64(math.Inf(-1)),
			float64(math.Copysign(0, -1)), 0, 1.5, -2.25,
			float64(math.SmallestNonzeroFloat32), float64(-math.SmallestNonzeroFloat32),
			float64(math.MaxFloat32), float64(-math.MaxFloat32), 1e-20, -1e-20,
		}
	default:
		vals = []float64{
			math.NaN(), math.Inf(1), math.Inf(-1), math.Copysign(0, -1), 0,
			1.5, -2.25, math.SmallestNonzeroFloat64, -math.SmallestNonzeroFloat64,
			math.MaxFloat64, -math.MaxFloat64, 1e-300, -1e-300,
		}
	}
	data := make([]T, n)
	for i := range n {
		data[i] = fromFloat64[T](vals[(i*7+len(vals)-i/3)%len(vals)])
	}
	x, err := tensorFrom(data, []int{n})
	if err != nil {
		t.Fatalf("adversarialTensor: %v", err)
	}
	return x
}

// binTierBitwise runs Add/Sub/Mul/Div on an adversarial same-shape
// contiguous tensor through the three binParallel tiers — forced single
// (threshold 1<<30), forced parallel (threshold 1) and the default
// threshold — and requires all pairwise bitwise equality.
func binTierBitwise[T float32 | float64](t *testing.T, n int) {
	t.Helper()
	a, b := adversarialTensor[T](t, n), adversarialTensor[T](t, n)
	oldT := elementwiseParallelThreshold
	t.Cleanup(func() { elementwiseParallelThreshold = oldT })
	ops := []struct {
		name string
		f    func() (*Tensor[T], error)
	}{
		{"add", func() (*Tensor[T], error) { return a.Add(b) }},
		{"sub", func() (*Tensor[T], error) { return a.Sub(b) }},
		{"mul", func() (*Tensor[T], error) { return a.Mul(b) }},
		{"div", func() (*Tensor[T], error) { return a.Div(b) }},
	}
	tiers := []struct {
		name string
		th   int
	}{
		{"single", 1 << 30},
		{"parallel", 1},
		{"default", 1 << 20},
	}
	for _, o := range ops {
		res := map[string]*Tensor[T]{}
		for _, tier := range tiers {
			elementwiseParallelThreshold = tier.th
			x, err := o.f()
			if err != nil {
				t.Fatalf("%s/%s: %v", o.name, tier.name, err)
			}
			res[tier.name] = x
			for _, prev := range tiers {
				if prev.name == tier.name {
					break
				}
				bitsEqual(t, o.name+"/"+tier.name+"-vs-"+prev.name, res[prev.name], x)
			}
		}
	}
}

// TestBinParallelSingleTierBitwise pins the single-threaded fast tier
// (below elementwiseParallelThreshold or single worker) against the parallel
// tier at the threshold boundary sizes on NaN/±0/±Inf/subnormal/max data.
func TestBinParallelSingleTierBitwise(t *testing.T) {
	setParallelKnob(t, 4)
	for _, dt := range []string{"f32", "f64"} {
		for _, n := range []int{(1 << 20) - 1, 1 << 20} {
			t.Run(dt+"/"+itoa(n), func(t *testing.T) {
				if dt == "f32" {
					binTierBitwise[float32](t, n)
				} else {
					binTierBitwise[float64](t, n)
				}
			})
		}
	}
}

// TestBinParallelSingleTierValue pins the single-threaded tier result values
// for the below-threshold same-shape contiguous case (the bug scenario:
// 1000×1000 previously dropped into the broadcast odometer).
func TestBinParallelSingleTierValue(t *testing.T) {
	oldT := elementwiseParallelThreshold
	elementwiseParallelThreshold = 1 << 30
	t.Cleanup(func() { elementwiseParallelThreshold = oldT })
	a := detTensor[float64](t, []int{1000, 1000})
	b := detTensor[float64](t, []int{1000, 1000})
	got, err := a.Add(b)
	if err != nil {
		t.Fatal(err)
	}
	ga, gb := a.Impl.Data, b.Impl.Data
	for i := range got.Impl.Data {
		if want := ga[i] + gb[i]; got.Impl.Data[i] != want {
			t.Fatalf("element %d: got %v want %v", i, got.Impl.Data[i], want)
		}
	}
}

// TestBinParallelGuardsUnchanged pins the binPrepare guards the fix must not
// touch: int64 same-shape contiguous still routes to the generic BinaryOp
// path and broadcast shapes still go through BinaryOp — binParallel declines
// both and the public ops return correct values without panicking.
func TestBinParallelGuardsUnchanged(t *testing.T) {
	// int64 同形连续：泛型路径，数值正确。
	a, b := detTensor[int64](t, []int{64, 64}), detTensor[int64](t, []int{64, 64})
	if _, ok := binParallel[int64](nil, a, b, opAdd); ok {
		t.Fatal("int64 same-shape contiguous must decline")
	}
	got, err := a.Add(b)
	if err != nil {
		t.Fatal(err)
	}
	for i := range got.Impl.Data {
		if want := a.Impl.Data[i] + b.Impl.Data[i]; got.Impl.Data[i] != want {
			t.Fatalf("int64 element %d: got %d want %d", i, got.Impl.Data[i], want)
		}
	}
	// 广播形状 [1,n]+[m,1]：仍走 BinaryOp，不 panic 且数值正确。
	x := detTensor[float64](t, []int{1, 8})
	y := detTensor[float64](t, []int{5, 1})
	if _, ok := binParallel(nil, x, y, opAdd); ok {
		t.Fatal("broadcast shape must decline")
	}
	bc, err := x.Add(y)
	if err != nil {
		t.Fatal(err)
	}
	if !slices.Equal(bc.Shape(), []int{5, 8}) {
		t.Fatalf("broadcast shape: got %v", bc.Shape())
	}
	for i := range 5 {
		for j := range 8 {
			if want := x.Impl.Data[j] + y.Impl.Data[i]; bc.Impl.Data[i*8+j] != want {
				t.Fatalf("broadcast element (%d,%d): got %v want %v", i, j, bc.Impl.Data[i*8+j], want)
			}
		}
	}
}

// TestParallelElementwiseAutoBitwise pins auto (knob=0, real threshold) vs
// serial on an above-threshold elementwise shape.
func TestParallelElementwiseAutoBitwise(t *testing.T) {
	a := detTensor[float64](t, []int{1 << 22})
	b := detTensor[float64](t, []int{1 << 22})
	setParallelKnob(t, 1)
	serial, _ := a.Add(b)
	setParallelKnob(t, 0)
	auto, err := a.Add(b)
	if err != nil {
		t.Fatal(err)
	}
	bitsEqual(t, "auto-elementwise", serial, auto)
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

// TestReduceKeepAddBitwise pins the direct-access add-reduction fast tier
// (reduceKeepAdd) against the generic reduceKeep fold: same seeding, same
// visitation order, same per-element add — bitwise across dtypes, shapes,
// leading/trailing reductions and views (the F-R-F middle-block shape must
// decline to the generic path and still match).
func TestReduceKeepAddBitwise(t *testing.T) {
	shapes := [][]int{{2048, 512}, {64, 300, 200}, {17, 513, 3}, {65537}, {1, 8}, {7}}
	for _, s := range shapes {
		for _, dims := range validDimSets(len(s)) {
			tag := sumTag(s, dims)
			t.Run(tag, func(t *testing.T) {
				x := detTensor[float64](t, s)
				runSerialParallel(t, tag+"/sum", func() (*Tensor[float64], error) { return Sum(x, dims...) })
				runSerialParallel(t, tag+"/mean", func() (*Tensor[float64], error) { return Mean(x, dims...) })
			})
			s32 := make([]int, len(s))
			for i, v := range s {
				s32[i] = max(v/4, 1)
			}
			tag32 := sumTag(s32, dims)
			t.Run(tag32+"/f32", func(t *testing.T) {
				x := detTensor[float32](t, s32)
				runSerialParallel(t, tag32+"/sum", func() (*Tensor[float32], error) { return Sum(x, dims...) })
			})
		}
	}
	t.Run("strided-view", func(t *testing.T) {
		x := mustT(detTensor[float64](t, []int{700, 500}).Transpose(0, 1))
		runSerialParallel(t, "view/sum1", func() (*Tensor[float64], error) { return Sum(x, 1) })
		runSerialParallel(t, "view/sum0", func() (*Tensor[float64], error) { return Sum(x, 0) })
	})
	t.Run("f16", func(t *testing.T) {
		x := detTensor[Float16](t, []int{800, 600})
		runSerialParallel(t, "f16/sum0", func() (*Tensor[Float16], error) { return Sum(x, 0) })
	})
	t.Run("allreduce-big", func(t *testing.T) {
		x := detTensor[float64](t, []int{4096, 1024})
		runSerialParallel(t, "all", func() (*Tensor[float64], error) { return Sum(x) })
		runSerialParallel(t, "all-mean", func() (*Tensor[float64], error) { return Mean(x) })
	})
}

// TestParallelForPublic covers the exported wrapper: full disjoint coverage
// of [0,total), the total<=0 no-op, and panic propagation.
func TestParallelForPublic(t *testing.T) {
	const total = 1000
	seen := make([]int, total)
	var mu sync.Mutex
	ParallelFor(total, func(lo, hi int) {
		mu.Lock()
		defer mu.Unlock()
		for i := lo; i < hi; i++ {
			seen[i]++
		}
	})
	for i, c := range seen {
		if c != 1 {
			t.Fatalf("index %d visited %d times", i, c)
		}
	}
	ParallelFor(0, func(lo, hi int) { t.Fatal("must not run for total=0") })
	func() {
		defer func() {
			if recover() == nil {
				t.Fatal("worker panic must propagate")
			}
		}()
		ParallelFor(8, func(lo, hi int) { panic("boom") })
	}()
}

// detData is detTensor without the tensor wrapper (raw deterministic data).
func detData[T DType](n int) []T {
	data := make([]T, n)
	for i := range n {
		data[i] = fromFloat64[T](float64((i*37)%211-105) / 8)
	}
	return data
}

// TestMMRowKernelBitwise pins the contiguous-b fast path (bN==1, kk-outer
// with 8 column registers) bitwise against the strided slow path (same
// values, b transposed) and against a naive reference kernel — per-element
// accumulation must stay the strict ascending-kk left fold in every layout,
// covering the n%8 tail and both float widths.
func TestMMRowKernelBitwise(t *testing.T) {
	type shape struct {
		m, n, k int
	}
	shapes := []shape{
		{400, 512, 1024},
		{17, 71, 263}, // 质数：n%8、k 不对齐
		{1, 85, 1024}, // decode 头部形态（m=1，走尾循环）
		{5, 8, 8},     // n==8 无尾
		{3, 7, 9},     // 全尾
	}
	for _, s := range shapes {
		m, n, k := s.m, s.n, s.k
		t.Run(itoa(m)+"x"+itoa(n)+"x"+itoa(k), func(t *testing.T) {
			for _, ad := range []any{detData[float32](m * k), detData[float64](m * k)} {
				switch ad := ad.(type) {
				case []float32:
					rowKernelCase(t, m, n, k, ad)
				case []float64:
					rowKernelCase(t, m, n, k, ad)
				}
			}
		})
	}
}

// rowKernelCase runs one shape/dtype case: fast path (row-major b) vs slow
// path (transposed-view b) vs naive reference, all bitwise.
func rowKernelCase[F float32 | float64](t *testing.T, m, n, k int, a []F) {
	t.Helper()
	bRow := detData[F](k * n)
	bCol := make([]F, n*k) // bCol[j*k+kk] == bRow[kk*n+j]：同值转置布局
	for kk := range k {
		for j := range n {
			bCol[j*k+kk] = bRow[kk*n+j]
		}
	}
	dRow := mmDims{m: m, n: n, k: k, batch: []int{},
		ao: 0, bo: 0, aM: k, aK: 1, bN: 1, bK: n}
	outRow := make([]F, m*n)
	mmLoopRange(outRow, a, bRow, dRow, 0, m)

	dCol := mmDims{m: m, n: n, k: k, batch: []int{},
		ao: 0, bo: 0, aM: k, aK: 1, bN: k, bK: 1}
	outCol := make([]F, m*n)
	mmLoopRange(outCol, a, bCol, dCol, 0, m)

	ref := make([]F, m*n)
	for i := range m {
		for j := range n {
			var s F
			for kk := range k {
				s += a[i*k+kk] * bRow[kk*n+j]
			}
			ref[i*n+j] = s
		}
	}

	// 分块区间也要与全区间逐位一致（并行 chunk 边界：行切分与 2D 列切分）
	outSplit := make([]F, m*n)
	mmLoopRange(outSplit, a, bRow, dRow, 0, m/3)
	mmLoopRange(outSplit, a, bRow, dRow, m/3, (2*m)/3)
	mmLoopRange(outSplit, a, bRow, dRow, (2*m)/3, m)

	// 2D tile 切分（mmParallel 大 n 小 m 时的列分块路径）
	outTile := make([]F, m*n)
	for rl := 0; rl < m; rl += 8 {
		for cl := 0; cl < n; {
			ch := min(1000, n-cl)
			mmBlockRange(outTile, a, bRow, dRow, rl, min(rl+8, m), cl, cl+ch)
			cl += ch
		}
	}
	// simd 分块内核（nosimd 构建恒拒绝跳过）：tile 边界含非 vl 对齐尾列
	outSimd := make([]F, m*n)
	simdOk := mmFastBlockRange(outSimd, a, bRow, dRow, 0, m, 0, n)
	if simdOk {
		d2 := mmDims{m: m, n: n, k: k, batch: []int{},
			ao: 0, bo: 0, aM: k, aK: 1, bN: 1, bK: n}
		clear(outSimd)
		for cl := 0; cl < n; {
			ch := min(1000+3, n-cl) // 故意非 vl 对齐
			if !mmFastBlockRange(outSimd, a, bRow, d2, 3, m-2, cl, cl+ch) {
				t.Fatal("mmFastBlockRange accepted full range but rejected tile")
			}
			cl += ch
		}
		for i := 3 * n; i < (m-2)*n; i++ {
			if outSimd[i] != ref[i] {
				t.Fatalf("simd block path differs from reference at %d: %v vs %v", i, outSimd[i], ref[i])
			}
		}
	}

	for i := range outRow {
		if outRow[i] != ref[i] {
			t.Fatalf("fast path differs from reference at %d: %v vs %v", i, outRow[i], ref[i])
		}
		if outCol[i] != ref[i] {
			t.Fatalf("transposed-b path differs from reference at %d: %v vs %v", i, outCol[i], ref[i])
		}
		if outSplit[i] != ref[i] {
			t.Fatalf("split-range path differs from reference at %d: %v vs %v", i, outSplit[i], ref[i])
		}
		if outTile[i] != ref[i] {
			t.Fatalf("2D-tile path differs from reference at %d: %v vs %v", i, outTile[i], ref[i])
		}
	}
}
