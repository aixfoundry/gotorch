package gotorch

import (
	"testing"
)

// benchSPD64 builds a random 64x64 SPD matrix A = M·Mᵀ + n·I (diagonally
// dominant, so Cholesky/Eigh succeed on every run).
func benchSPD64(b *testing.B) *Tensor[float64] {
	b.Helper()
	m, _ := Randn[float64](64, 64)
	mt, _ := m.Transpose(0, 1)
	mm, _ := MatMul(m, mt)
	eye, _ := Eye[float64](64, 64, 0)
	scaled, _ := eye.MulS(64.0)
	a, _ := mm.Add(scaled)
	return a
}

// benchRhs64 is the 64x64 right-hand side for Solve family benches.
func benchRhs64(b *testing.B) *Tensor[float64] {
	b.Helper()
	r, _ := Randn[float64](64, 64)
	return r
}

// --- linalg (Cholesky / Svd / Eigh / Solve) ---

func BenchmarkCholesky3x3(b *testing.B) {
	a, _ := New([]float64{3.735682249069214, -0.4663684368133545, -0.6416438221931458,
		-0.4663684368133545, 4.082970142364502, 0.41063007712364197,
		-0.6416438221931458, 0.41063007712364197, 3.577962875366211}, 3, 3)
	for b.Loop() {
		if _, err := Cholesky(a, false); err != nil {
			b.Fatal(err)
		}
	}
}

func BenchmarkCholesky64x64(b *testing.B) {
	a := benchSPD64(b)
	for b.Loop() {
		if _, err := Cholesky(a, false); err != nil {
			b.Fatal(err)
		}
	}
}

func BenchmarkSvd3x3(b *testing.B) {
	a, _ := Randn[float64](3, 3)
	for b.Loop() {
		if _, _, _, err := Svd(a, true); err != nil {
			b.Fatal(err)
		}
	}
}

func BenchmarkSvd64x64(b *testing.B) {
	a, _ := Randn[float64](64, 64)
	for b.Loop() {
		if _, _, _, err := Svd(a, true); err != nil {
			b.Fatal(err)
		}
	}
}

func BenchmarkEigh3x3(b *testing.B) {
	m, _ := New([]float64{3.735682249069214, -0.4663684368133545, -0.6416438221931458,
		-0.4663684368133545, 4.082970142364502, 0.41063007712364197,
		-0.6416438221931458, 0.41063007712364197, 3.577962875366211}, 3, 3)
	for b.Loop() {
		if _, _, err := Eigh(m, "L"); err != nil {
			b.Fatal(err)
		}
	}
}

func BenchmarkEigh64x64(b *testing.B) {
	a := benchSPD64(b)
	for b.Loop() {
		if _, _, err := Eigh(a, "L"); err != nil {
			b.Fatal(err)
		}
	}
}

func BenchmarkSolve3x3(b *testing.B) {
	a, _ := New([]float64{3.735682249069214, -0.4663684368133545, -0.6416438221931458,
		-0.4663684368133545, 4.082970142364502, 0.41063007712364197,
		-0.6416438221931458, 0.41063007712364197, 3.577962875366211}, 3, 3)
	rhs, _ := Randn[float64](3, 3)
	for b.Loop() {
		if _, err := Solve(a, rhs); err != nil {
			b.Fatal(err)
		}
	}
}

func BenchmarkSolve64x64(b *testing.B) {
	a := benchSPD64(b)
	rhs := benchRhs64(b)
	for b.Loop() {
		if _, err := Solve(a, rhs); err != nil {
			b.Fatal(err)
		}
	}
}

// --- FFT: radix-2 fast path vs O(n²) direct-DFT slow path ---

func BenchmarkFft8192Radix2(b *testing.B) {
	x, _ := Randn[float64](8192)
	for b.Loop() {
		if _, err := Fft[float64, complex128](x, -1, ""); err != nil {
			b.Fatal(err)
		}
	}
}

func BenchmarkFft8191SlowDFT(b *testing.B) {
	x, _ := Randn[float64](8191) // non-power-of-two → O(n²) direct DFT
	for b.Loop() {
		if _, err := Fft[float64, complex128](x, -1, ""); err != nil {
			b.Fatal(err)
		}
	}
}

// --- optimizer end-to-end step (SGD/Adam, Linear+MSE closure) lives in
// bench_optim_test.go (root package cannot import nn/optim).

// --- DataLoader throughput (Stack of per-sample tensors per batch) ---

func BenchmarkDataLoaderBatches(b *testing.B) {
	const n = 256
	fs := make([]*Tensor[float32], n)
	ts := make([]*Tensor[float32], n)
	for i := range n {
		f, _ := New([]float32{float32(i), float32(i + 1)}, 1, 2)
		t, _ := New([]float32{float32(2 * i)}, 1, 1)
		fs[i], ts[i] = f, t
	}
	ds := &TensorDataset[float32]{Features: fs, Targets: ts}
	loader := NewDataLoader[float32](ds, 32, true, false)
	for b.Loop() {
		it, err := loader.Batches()
		if err != nil {
			b.Fatal(err)
		}
		for bf, bt := range it {
			_, _ = bf, bt
		}
	}
}

// --- backward formula sample: MseLossBackward (mean reduction) ---

func BenchmarkMseLossBackward(b *testing.B) {
	self, _ := Randn[float64](64, 64)
	target, _ := Randn[float64](64, 64)
	grad, _ := Ones[float64](1)
	for b.Loop() {
		if _, err := MseLossBackward(grad, self, target, ReduceMean); err != nil {
			b.Fatal(err)
		}
	}
}
