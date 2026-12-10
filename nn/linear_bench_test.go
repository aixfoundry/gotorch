package nn

import (
	"testing"

	"github.com/aixfoundry/gotorch"
)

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
