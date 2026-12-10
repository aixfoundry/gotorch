package fft

import (
	"testing"

	gotorch "github.com/aixfoundry/gotorch"
)

// --- FFT: radix-2 fast path vs O(n²) direct-DFT slow path ---

func BenchmarkFft8192Radix2(b *testing.B) {
	x, _ := gotorch.Randn[float64](8192)
	for b.Loop() {
		if _, err := Fft[float64, complex128](x, -1, ""); err != nil {
			b.Fatal(err)
		}
	}
}

func BenchmarkFft8191SlowDFT(b *testing.B) {
	x, _ := gotorch.Randn[float64](8191) // non-power-of-two → O(n²) direct DFT
	for b.Loop() {
		if _, err := Fft[float64, complex128](x, -1, ""); err != nil {
			b.Fatal(err)
		}
	}
}
