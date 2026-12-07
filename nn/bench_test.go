package nn

import (
	"testing"

	"github.com/aixfoundry/gotorch"
)

// BenchmarkConv2d guards the im2col+matmul fast path (AGENTS.md: perf-
// sensitive code carries a benchmark).
func BenchmarkConv2d(b *testing.B) {
	c, _ := NewConv2d(3, 16, [2]int{3, 3}, [2]int{1, 1}, [2]int{1, 1}, [2]int{1, 1}, true)
	x, _ := gotorch.New(make([]float32, 8*3*16*16), 8, 3, 16, 16)
	for b.Loop() {
		if _, err := c.Forward(x); err != nil {
			b.Fatal(err)
		}
	}
}

// BenchmarkLinear forward (the most common module op).
func BenchmarkLinear(b *testing.B) {
	l, _ := NewLinear(128, 64, true)
	x, _ := gotorch.New(make([]float32, 32*128), 32, 128)
	for b.Loop() {
		if _, err := l.Forward(x); err != nil {
			b.Fatal(err)
		}
	}
}
