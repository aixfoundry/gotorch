package gotorch

import "testing"

func BenchmarkAdd(b *testing.B) {
	a, _ := Zeros[float32](256, 256)
	x, _ := Zeros[float32](256, 256)
	for b.Loop() {
		_, _ = a.Add(x)
	}
}
