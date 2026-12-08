package nn

import (
	"testing"

	"github.com/aixfoundry/gotorch"
)

// BenchmarkConv2d guards the im2col+matmul fast path (AGENTS.md: perf-
// sensitive code carries a benchmark).
func BenchmarkConv2d(b *testing.B) {
	c, _ := NewConv2d[float32](3, 16, [2]int{3, 3}, [2]int{1, 1}, [2]int{1, 1}, [2]int{1, 1}, true, 1)
	x, _ := gotorch.New(make([]float32, 8*3*16*16), 8, 3, 16, 16)
	for b.Loop() {
		if _, err := c.Forward(x); err != nil {
			b.Fatal(err)
		}
	}
}

// BenchmarkConv2dBackward guards the conv2d backward GEMM path: full
// forward+backward per iteration (2×8×16×16 input, 3×3 kernel, stride/pad 1).
func BenchmarkConv2dBackward(b *testing.B) {
	c, _ := NewConv2d[float32](8, 16, [2]int{3, 3}, [2]int{1, 1}, [2]int{1, 1}, [2]int{1, 1}, true, 1)
	x, _ := gotorch.New(make([]float32, 2*8*16*16), 2, 8, 16, 16)
	_ = x.SetRequiresGrad(true)
	seed, _ := gotorch.Ones[float32](2, 16, 16, 16)
	for b.Loop() {
		out, err := c.Forward(x)
		if err != nil {
			b.Fatal(err)
		}
		if err := out.Backward(seed); err != nil {
			b.Fatal(err)
		}
	}
}

// BenchmarkConvTranspose2d guards the transposed-conv forward GEMM path.
func BenchmarkConvTranspose2d(b *testing.B) {
	c, _ := NewConvTranspose2d[float32](8, 16, [2]int{3, 3}, [2]int{1, 1}, [2]int{1, 1}, [2]int{1, 1}, [2]int{0, 0}, true)
	x, _ := gotorch.New(make([]float32, 2*8*16*16), 2, 8, 16, 16)
	for b.Loop() {
		if _, err := c.Forward(x); err != nil {
			b.Fatal(err)
		}
	}
}

// BenchmarkLinear forward (the most common module op).
func BenchmarkLinear(b *testing.B) {
	l, _ := NewLinear[float32](128, 64, true)
	x, _ := gotorch.New(make([]float32, 32*128), 32, 128)
	for b.Loop() {
		if _, err := l.Forward(x); err != nil {
			b.Fatal(err)
		}
	}
}
