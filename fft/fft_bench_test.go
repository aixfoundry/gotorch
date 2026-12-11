package fft

import (
	"testing"

	gotorch "github.com/aixfoundry/gotorch"
)

// --- FFT bench: radix-2 fast path vs Bluestein chirp-z vs O(n²) direct DFT ---

func BenchmarkFft8192Radix2(b *testing.B) {
	x, _ := gotorch.Randn[float64](8192)
	for b.Loop() {
		if _, err := Fft[float64, complex128](x, -1, ""); err != nil {
			b.Fatal(err)
		}
	}
}

// BenchmarkFft8191Bluestein: prime length via chirp-z convolution (m=16384).
func BenchmarkFft8191Bluestein(b *testing.B) {
	x, _ := gotorch.Randn[float64](8191)
	for b.Loop() {
		if _, err := Fft[float64, complex128](x, -1, ""); err != nil {
			b.Fatal(err)
		}
	}
}

// BenchmarkFft8191DirectDFT: the retired O(n²) slow path, benched at the
// kernel level for the upgrade comparison (docs/benchmarks.md 基线 960ms).
func BenchmarkFft8191DirectDFT(b *testing.B) {
	x, _ := gotorch.Randn[float64](8191)
	row := make([]complex128, 8191)
	for i := range x.Impl.Numel {
		row[i] = gotorch.CmplxVal(gotorch.FlatValue(x, i))
	}
	out := make([]complex128, 8191)
	b.ResetTimer()
	for b.Loop() {
		dftDirect(out, row, false)
	}
}

// BenchmarkFft4097Bluestein: mixed length 4097 = 17·241.
func BenchmarkFft4097Bluestein(b *testing.B) {
	x, _ := gotorch.Randn[float64](4097)
	for b.Loop() {
		if _, err := Fft[float64, complex128](x, -1, ""); err != nil {
			b.Fatal(err)
		}
	}
}

// BenchmarkFft7919Bluestein: prime length 7919 (m=16384).
func BenchmarkFft7919Bluestein(b *testing.B) {
	x, _ := gotorch.Randn[float64](7919)
	for b.Loop() {
		if _, err := Fft[float64, complex128](x, -1, ""); err != nil {
			b.Fatal(err)
		}
	}
}

// BenchmarkFft12Bluestein: tiny mixed length 12 = 2²·3.
func BenchmarkFft12Bluestein(b *testing.B) {
	x, _ := gotorch.Randn[float64](12)
	for b.Loop() {
		if _, err := Fft[float64, complex128](x, -1, ""); err != nil {
			b.Fatal(err)
		}
	}
}
