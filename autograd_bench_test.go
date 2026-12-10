package gotorch

import "testing"

func BenchmarkAdd(b *testing.B) {
	a, _ := Zeros[float32](256, 256)
	x, _ := Zeros[float32](256, 256)
	for b.Loop() {
		_, _ = a.Add(x)
	}
}

// BenchmarkBackward exercises the engine: mm → mul chain backward under
// grad mode, P2 acceptance bench for the ready-queue executor.
func BenchmarkBackward(b *testing.B) {
	a, _ := Zeros[float64](64, 64)
	w, _ := Ones[float64](64, 64)
	_ = a.SetRequiresGrad(true)
	_ = w.SetRequiresGrad(true)
	for b.Loop() {
		y, _ := MatMul(a, w)
		m, _ := y.Mul(y)
		loss, _ := m.Sum()
		_ = loss.Backward(nil)
	}
}

// BenchmarkBackwardNoGrad shows the zero-graph path of the same ops.
func BenchmarkBackwardNoGrad(b *testing.B) {
	a, _ := Zeros[float64](64, 64)
	w, _ := Ones[float64](64, 64)
	_ = a.SetRequiresGrad(true)
	_ = w.SetRequiresGrad(true)
	for b.Loop() {
		NoGrad(func() int {
			y, _ := MatMul(a, w)
			m, _ := y.Mul(y)
			_, _ = m.Sum()
			return 0
		})
	}
}
