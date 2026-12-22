package gotorch

import (
	"fmt"
	"testing"
)

// benchTensor builds a zero tensor for benchmark shapes (values irrelevant
// to ns/op; deterministic data only costs setup time).
func benchTensor[T DType](b *testing.B, sizes ...int) *Tensor[T] {
	b.Helper()
	x, err := Zeros[T](sizes...)
	if err != nil {
		b.Fatal(err)
	}
	return x
}

// BenchmarkParallelMatmulScaling measures matmul ns/op across sizes, worker
// counts (1 = original serial path, 0 = auto/GOMAXPROCS) and dtypes.
func BenchmarkParallelMatmulScaling(b *testing.B) {
	for _, size := range []int{64, 128, 256, 512, 1024} {
		for _, workers := range []int{1, 2, 4, 0} {
			for _, dt := range []string{"f32", "f64"} {
				name := fmt.Sprintf("%s/%dx%d/w%d", dt, size, size, workers)
				b.Run(name, func(b *testing.B) {
					old := parallelWorkers
					parallelWorkers = workers
					defer func() { parallelWorkers = old }()
					if dt == "f32" {
						a := benchTensor[float32](b, size, size)
						x := benchTensor[float32](b, size, size)
						for b.Loop() {
							_, _ = MatMul(a, x)
						}
					} else {
						a := benchTensor[float64](b, size, size)
						x := benchTensor[float64](b, size, size)
						for b.Loop() {
							_, _ = MatMul(a, x)
						}
					}
				})
			}
		}
	}
}

// BenchmarkParallelBmmScaling measures batched matmul (batch×row units) with
// a fixed [16,256,256]@[16,256,256] batch problem.
func BenchmarkParallelBmmScaling(b *testing.B) {
	for _, workers := range []int{1, 2, 4, 0} {
		b.Run(fmt.Sprintf("f64/b16/w%d", workers), func(b *testing.B) {
			old := parallelWorkers
			parallelWorkers = workers
			defer func() { parallelWorkers = old }()
			a := benchTensor[float64](b, 16, 256, 256)
			x := benchTensor[float64](b, 16, 256, 256)
			for b.Loop() {
				_, _ = Bmm(a, x)
			}
		})
	}
}

// BenchmarkParallelElementwiseScaling measures the elementwise binary-op
// parallel gate across sizes (the elementwise crossover is much larger than
// the matmul one — per-element cost is far below a MAC), worker counts and
// dtypes.
func BenchmarkParallelElementwiseScaling(b *testing.B) {
	for _, n := range []int{1 << 16, 1 << 18, 1 << 20, 1 << 22, 1 << 24} {
		for _, workers := range []int{1, 4, 0} {
			for _, dt := range []string{"f32", "f64"} {
				name := fmt.Sprintf("%s/n%d/w%d", dt, n, workers)
				b.Run(name, func(b *testing.B) {
					old := parallelWorkers
					parallelWorkers = workers
					defer func() { parallelWorkers = old }()
					if dt == "f32" {
						a := benchTensor[float32](b, n)
						x := benchTensor[float32](b, n)
						for b.Loop() {
							_, _ = a.Add(x)
						}
					} else {
						a := benchTensor[float64](b, n)
						x := benchTensor[float64](b, n)
						for b.Loop() {
							_, _ = a.Add(x)
						}
					}
				})
			}
		}
	}
}

// BenchmarkParallelBinFastpath measures the f64 same-shape contiguous
// Add/Sub tier selection at the sizes bracketing elementwiseParallelThreshold
// (1<<20): 512²/1000² below it, 1024²/4M at-or-above it (pre-fix, the
// below-threshold sizes dropped to the broadcast odometer).
func BenchmarkParallelBinFastpath(b *testing.B) {
	for _, c := range []struct {
		name string
		n    int
	}{
		{"512x512", 512 * 512},
		{"1000x1000", 1000 * 1000},
		{"1024x1024", 1024 * 1024},
		{"4M", 1 << 22},
	} {
		for _, op := range []string{"add", "sub"} {
			b.Run(fmt.Sprintf("f64/%s/%s", c.name, op), func(b *testing.B) {
				a := benchTensor[float64](b, c.n)
				x := benchTensor[float64](b, c.n)
				for b.Loop() {
					if op == "add" {
						_, _ = a.Add(x)
					} else {
						_, _ = a.Sub(x)
					}
				}
			})
		}
	}
}

// BenchmarkParallelInt64MatmulScaling measures the scalar int64 matmul
// range-parallel path (no simd inner kernel; rows partition across workers).
func BenchmarkParallelInt64MatmulScaling(b *testing.B) {
	for _, size := range []int{256, 512, 1024} {
		for _, workers := range []int{1, 4, 0} {
			b.Run(fmt.Sprintf("i64/%dx%d/w%d", size, size, workers), func(b *testing.B) {
				old := parallelWorkers
				parallelWorkers = workers
				defer func() { parallelWorkers = old }()
				a := benchTensor[int64](b, size, size)
				x := benchTensor[int64](b, size, size)
				for b.Loop() {
					_, _ = MatMul(a, x)
				}
			})
		}
	}
}

// BenchmarkParallelGemvScaling measures the tall-skinny matmul (GEMV shape:
// [n,k]@[k,1], units = rows) that first-wave row partitioning already
// covers.
func BenchmarkParallelGemvScaling(b *testing.B) {
	for _, workers := range []int{1, 4, 0} {
		b.Run(fmt.Sprintf("f64/8192x8192x1/w%d", workers), func(b *testing.B) {
			old := parallelWorkers
			parallelWorkers = workers
			defer func() { parallelWorkers = old }()
			a := benchTensor[float64](b, 8192, 8192)
			x := benchTensor[float64](b, 8192, 1)
			for b.Loop() {
				_, _ = MatMul(a, x)
			}
		})
	}
}

// BenchmarkParallelSumScaling measures the output-slot partitioned reduce on
// a [4096,1024] tensor: dim0 (leading block) and dim-1 (trailing block).
func BenchmarkParallelSumScaling(b *testing.B) {
	for _, dim := range []int{0, -1} {
		for _, workers := range []int{1, 2, 4, 0} {
			b.Run(fmt.Sprintf("f64/d%d/w%d", dim, workers), func(b *testing.B) {
				old := parallelWorkers
				parallelWorkers = workers
				defer func() { parallelWorkers = old }()
				x := benchTensor[float64](b, 4096, 1024)
				for b.Loop() {
					_, _ = Sum(x, dim)
				}
			})
		}
	}
}

// BenchmarkMMBlockScaling measures the 2D-tile parallel split across generic
// GEMM shape families (skinny-M/huge-N row-major b engages the block path;
// square and tall shapes stay on the row-chunk path). Pure shape coverage —
// no workload-specific sizing.
func BenchmarkMMBlockScaling(b *testing.B) {
	for _, s := range [][3]int{
		{32, 409600, 27},  // skinny-M, huge-N, tiny-K
		{64, 102400, 576}, // skinny-M, huge-N
		{1024, 400, 4608}, // tall-M, small-N, large-K
		{512, 512, 512},   // square
	} {
		for _, workers := range []int{1, 0} {
			m, n, k := s[0], s[1], s[2]
			b.Run(fmt.Sprintf("f32/%dx%dx%d/w%d", m, n, k, workers), func(b *testing.B) {
				old := parallelWorkers
				parallelWorkers = workers
				defer func() { parallelWorkers = old }()
				a := benchTensor[float32](b, m, k)
				bm := benchTensor[float32](b, k, n)
				for b.Loop() {
					_, _ = MatMul(a, bm)
				}
			})
		}
	}
}
