package gotorch

import "testing"

// benchReduceData builds a deterministic pseudo-random tensor of n elements
// (mixed signs/magnitudes, no NaN/Inf) for the reduce-extreme benchmarks.
func benchReduceData[T DType](b *testing.B, n int) *Tensor[T] {
	b.Helper()
	data := make([]T, n)
	for i := range data {
		data[i] = fromFloat64[T](float64((i*7919)%2003-1001) / 64)
	}
	x, err := tensorFrom(data, []int{n})
	if err != nil {
		b.Fatal(err)
	}
	return x
}

// BenchmarkReduceExtremes measures the reduce forward kernels (max/argmax/
// prod all-reduce and the dim-reduced prod) at 1M/4M elements, f64/f32.
func BenchmarkReduceExtremes(b *testing.B) {
	for _, n := range []int{1 << 20, 1 << 22} {
		for _, dt := range []struct {
			name string
			run  func(*testing.B, int)
		}{
			{"f64", func(b *testing.B, n int) { benchReduceOne[float64](b, n) }},
			{"f32", func(b *testing.B, n int) { benchReduceOne[float32](b, n) }},
		} {
			b.Run(dt.name, func(b *testing.B) { dt.run(b, n) })
		}
	}
}

func benchReduceOne[T float32 | float64](b *testing.B, n int) {
	x := benchReduceData[T](b, n)
	b.Run("max", func(b *testing.B) {
		for b.Loop() {
			if _, err := x.Max(); err != nil {
				b.Fatal(err)
			}
		}
	})
	b.Run("argmax", func(b *testing.B) {
		for b.Loop() {
			if _, err := x.ArgMax(); err != nil {
				b.Fatal(err)
			}
		}
	})
	b.Run("prod", func(b *testing.B) {
		for b.Loop() {
			if _, err := x.Prod(); err != nil {
				b.Fatal(err)
			}
		}
	})
	b.Run("prod_dim", func(b *testing.B) {
		for b.Loop() {
			if _, err := ProdDims(x, []int{0}, false); err != nil {
				b.Fatal(err)
			}
		}
	})
}
