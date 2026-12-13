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
