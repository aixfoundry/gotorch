//go:build goexperiment.simd

package gotorch

import (
	"math"
	"testing"
)

// These tests verify the GOEXPERIMENT=simd fast paths against the scalar
// kernels. MulAdd and vector reductions reorder/add differently than the
// scalar sum, so tolerances are explicit: f32 1e-5, f64 1e-12 (relative).

func TestBinaryOpFastF32(t *testing.T) { testBinaryFast[float32](t, 1e-5) }
func TestBinaryOpFastF64(t *testing.T) { testBinaryFast[float64](t, 1e-12) }

func testBinaryFast[F float32 | float64](t *testing.T, tol float64) {
	t.Helper()
	ops := []struct {
		name string
		code binOpCode
		f    func(F, F) F
	}{
		{"add", opAdd, func(x, y F) F { return x + y }},
		{"sub", opSub, func(x, y F) F { return x - y }},
		{"mul", opMul, func(x, y F) F { return x * y }},
		{"div", opDiv, func(x, y F) F { return x / y }},
	}
	for _, sh := range [][]int{{1}, {7}, {16}, {17}, {63}, {4, 5}} {
		n := product(sh)
		a, _ := New(mk[F](n, 3), sh...)
		b, _ := New(mkPos[F](n, 5), sh...)
		for _, op := range ops {
			got, ok := binaryOpFast(nil, a, b, op.code)
			if !ok {
				t.Fatalf("%s %v: fast path declined same-shape contiguous inputs", op.name, sh)
			}
			want, err := binaryOp(nil, a, b, op.f)
			if err != nil {
				t.Fatal(err)
			}
			closeVec(t, got.Data(), want.Data(), tol, op.name)
		}
	}
}

// TestBinaryOpFastNonContiguous checks non-contiguous same-shape inputs are
// left to the scalar loop and still produce the same result.
func TestBinaryOpFastNonContiguous(t *testing.T) {
	a, _ := New(mk[float64](6, 1), 2, 3)
	b, _ := New(mkPos[float64](6, 2), 3, 2)
	at, _ := a.T() // [3,2], non-contiguous
	if _, ok := binaryOpFast(nil, at, b, opAdd); ok {
		t.Fatal("transposed input must decline the fast path")
	}
	got, err := AddTo(nil, at, b)
	if err != nil {
		t.Fatal(err)
	}
	want, _ := binaryOp(nil, at, b, func(x, y float64) float64 { return x + y })
	closeVec(t, got.Data(), want.Data(), 1e-12, "fallback add")
}

func TestMMFastF32(t *testing.T) { testMMFast[float32](t, 1e-5) }
func TestMMFastF64(t *testing.T) { testMMFast[float64](t, 1e-12) }

func testMMFast[F float32 | float64](t *testing.T, tol float64) {
	t.Helper()
	for _, s := range [][3]int{{1, 1, 1}, {3, 3, 3}, {7, 7, 7}, {16, 16, 16}, {17, 17, 17}, {64, 64, 64}, {2, 3, 5}, {5, 7, 3}} {
		m, k, n := s[0], s[1], s[2]
		av, bv := mk[F](m*k, 2), mk[F](k*n, 7)
		d := mmDims{m: m, n: n, k: k, aM: k, aK: 1, bN: 1, bK: n}
		out := make([]F, m*n)
		if !mmFast(out, av, bv, d) {
			t.Fatalf("%dx%dx%d: mmFast declined row-major inputs", m, k, n)
		}
		want := make([]F, m*n)
		mmLoop(want, av, bv, d)
		closeVec(t, out, want, tol, "mm")
	}
}

// TestMMFastBatch covers broadcast batch dims through mmFast.
func TestMMFastBatch(t *testing.T) {
	const m, k, n, batches = 2, 2, 2, 3
	av, bv := mk[float64](batches*m*k, 1), mk[float64](batches*k*n, 4)
	d := mmDims{m: m, n: n, k: k, batch: []int{batches}, aBatch: []int{m * k}, bBatch: []int{k * n},
		aM: k, aK: 1, bN: 1, bK: n}
	got := make([]float64, batches*m*n)
	if !mmFast(got, av, bv, d) {
		t.Fatal("batched mmFast declined row-major inputs")
	}
	want := make([]float64, batches*m*n)
	mmLoop(want, av, bv, d)
	closeVec(t, got, want, 1e-12, "batched mm")
}

// TestMMFastEndToEnd verifies mmFast is wired into MatMul for float64 and f32.
func TestMMFastEndToEnd(t *testing.T) {
	a, _ := New(mk[float64](3*7, 2), 3, 7)
	b, _ := New(mk[float64](7*5, 6), 7, 5)
	got, err := MatMul(a, b)
	if err != nil {
		t.Fatal(err)
	}
	want := make([]float64, 3*5)
	mmLoop(want, a.Data(), b.Data(),
		mmDims{m: 3, n: 5, k: 7, aM: 7, aK: 1, bN: 1, bK: 5})
	closeVec(t, got.Data(), want, 1e-12, "matmul")

	af, _ := New(mk[float32](3*7, 2), 3, 7)
	bf, _ := New(mk[float32](7*5, 6), 7, 5)
	gotF, _ := MatMul(af, bf)
	wantF := make([]float32, 3*5)
	mmLoop(wantF, af.Data(), bf.Data(),
		mmDims{m: 3, n: 5, k: 7, aM: 7, aK: 1, bN: 1, bK: 5})
	closeVec(t, gotF.Data(), wantF, 1e-5, "matmul f32")
}

// closeVec compares with a relative tolerance (absolute floor of 1).
func closeVec[F float32 | float64](t *testing.T, got, want []F, tol float64, label string) {
	t.Helper()
	if len(got) != len(want) {
		t.Fatalf("%s: len %d want %d", label, len(got), len(want))
	}
	for i := range got {
		g, w := float64(got[i]), float64(want[i])
		if diff := math.Abs(g - w); diff > tol*math.Max(1, math.Abs(w)) {
			t.Fatalf("%s[%d] = %v want %v (diff %v > %v)", label, i, g, w, diff, tol)
		}
	}
}

// mk returns n values in [-1,1] derived from a fixed seed.
func mk[F float32 | float64](n, seed int) []F {
	v := make([]F, n)
	for i := range v {
		v[i] = F(math.Sin(float64(i + seed)))
	}
	return v
}

// mkPos returns n strictly positive values in [1,2].
func mkPos[F float32 | float64](n, seed int) []F {
	v := make([]F, n)
	for i := range v {
		v[i] = F(1 + math.Abs(math.Sin(float64(i+seed))))
	}
	return v
}
