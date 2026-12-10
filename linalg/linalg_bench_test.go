// linalg_bench_test.go：Cholesky/Svd/Solve 基准随迁（基核经 root 方法；
// Eigh/MseLoss 基准留 root）。benchSPD64/benchRhs64 helper 双份（root 同名）。
package linalg

import (
	"testing"

	"github.com/aixfoundry/gotorch"
)

// benchSPD64 builds a random 64x64 SPD matrix A = M·Mᵀ + n·I (diagonally
// dominant, so Cholesky/Eigh succeed on every run).
func benchSPD64(b *testing.B) *gotorch.Tensor[float64] {
	b.Helper()
	m, _ := gotorch.Randn[float64](64, 64)
	mt, _ := m.Transpose(0, 1)
	mm, _ := gotorch.MatMul(m, mt)
	eye, _ := gotorch.Eye[float64](64, 64, 0)
	scaled, _ := eye.MulS(64.0)
	a, _ := mm.Add(scaled)
	return a
}

// benchRhs64 is the 64x64 right-hand side for Solve family benches.
func benchRhs64(b *testing.B) *gotorch.Tensor[float64] {
	b.Helper()
	r, _ := gotorch.Randn[float64](64, 64)
	return r
}

// --- linalg (Cholesky / Svd / Eigh / Solve) ---

func BenchmarkCholesky3x3(b *testing.B) {
	a, _ := gotorch.New([]float64{3.735682249069214, -0.4663684368133545, -0.6416438221931458,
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
	a, _ := gotorch.Randn[float64](3, 3)
	for b.Loop() {
		if _, _, _, err := Svd(a, true); err != nil {
			b.Fatal(err)
		}
	}
}

func BenchmarkSvd64x64(b *testing.B) {
	a, _ := gotorch.Randn[float64](64, 64)
	for b.Loop() {
		if _, _, _, err := Svd(a, true); err != nil {
			b.Fatal(err)
		}
	}
}

func BenchmarkSolve3x3(b *testing.B) {
	a, _ := gotorch.New([]float64{3.735682249069214, -0.4663684368133545, -0.6416438221931458,
		-0.4663684368133545, 4.082970142364502, 0.41063007712364197,
		-0.6416438221931458, 0.41063007712364197, 3.577962875366211}, 3, 3)
	rhs, _ := gotorch.Randn[float64](3, 3)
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
