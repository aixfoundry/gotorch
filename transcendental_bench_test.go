package gotorch

import (
	"math"
	"testing"
)

// 超越函数 bench：公开算子路径（默认构建=标量 poly；GOEXPERIMENT=simd=
// 向量内核，1M 以下串行、≥elementwiseParallelThreshold 走并行）vs
// math.Exp/Tanh 标量基线。加速比报告用 simd 档时间除以默认构建测得的
// math 基线时间。b.Loop() 计数（禁 b.N 三段式）。

func benchDataF64(n int) *Tensor[float64] {
	data := make([]float64, n)
	for i := range data {
		data[i] = math.Sin(float64(i))*8 - 4
	}
	t, _ := New(data, n)
	return t
}

func benchDataF32(n int) *Tensor[float32] {
	data := make([]float32, n)
	for i := range data {
		data[i] = float32(math.Sin(float64(i))*8 - 4)
	}
	t, _ := New(data, n)
	return t
}

var benchSink any

func BenchmarkExpF64Poly1M(b *testing.B) {
	t := benchDataF64(1_000_000)
	b.ResetTimer()
	for b.Loop() {
		out, err := t.Exp()
		if err != nil {
			b.Fatal(err)
		}
		benchSink = out
	}
}

func BenchmarkExpF64Poly2MPar(b *testing.B) {
	t := benchDataF64(1 << 21)
	b.ResetTimer()
	for b.Loop() {
		out, err := t.Exp()
		if err != nil {
			b.Fatal(err)
		}
		benchSink = out
	}
}

func BenchmarkExpF64Math1M(b *testing.B) {
	data := benchDataF64(1_000_000).Impl.Data
	b.ResetTimer()
	for b.Loop() {
		for i, v := range data {
			data[i] = math.Exp(v) - 1 // 防止被极值饱和分支优化（就地重写）
		}
	}
}

func BenchmarkExpF32Poly1M(b *testing.B) {
	t := benchDataF32(1_000_000)
	b.ResetTimer()
	for b.Loop() {
		out, err := t.Exp()
		if err != nil {
			b.Fatal(err)
		}
		benchSink = out
	}
}

func BenchmarkExpF32Poly2MPar(b *testing.B) {
	t := benchDataF32(1 << 21)
	b.ResetTimer()
	for b.Loop() {
		out, err := t.Exp()
		if err != nil {
			b.Fatal(err)
		}
		benchSink = out
	}
}

func BenchmarkExpF32Math1M(b *testing.B) {
	data := benchDataF32(1_000_000).Impl.Data
	b.ResetTimer()
	for b.Loop() {
		for i, v := range data {
			data[i] = float32(math.Exp(float64(v))) - 1 // f64 分级基线（旧 fnExp 语义）
		}
	}
}

func BenchmarkTanhF64Poly1M(b *testing.B) {
	t := benchDataF64(1_000_000)
	b.ResetTimer()
	for b.Loop() {
		out, err := t.Tanh()
		if err != nil {
			b.Fatal(err)
		}
		benchSink = out
	}
}

func BenchmarkTanhF64Poly2MPar(b *testing.B) {
	t := benchDataF64(1 << 21)
	b.ResetTimer()
	for b.Loop() {
		out, err := t.Tanh()
		if err != nil {
			b.Fatal(err)
		}
		benchSink = out
	}
}

func BenchmarkTanhF64Math1M(b *testing.B) {
	data := benchDataF64(1_000_000).Impl.Data
	b.ResetTimer()
	for b.Loop() {
		for i, v := range data {
			data[i] = math.Tanh(v) / 2
		}
	}
}

func BenchmarkTanhF32Poly1M(b *testing.B) {
	t := benchDataF32(1_000_000)
	b.ResetTimer()
	for b.Loop() {
		out, err := t.Tanh()
		if err != nil {
			b.Fatal(err)
		}
		benchSink = out
	}
}

func BenchmarkTanhF32Poly2MPar(b *testing.B) {
	t := benchDataF32(1 << 21)
	b.ResetTimer()
	for b.Loop() {
		out, err := t.Tanh()
		if err != nil {
			b.Fatal(err)
		}
		benchSink = out
	}
}

func BenchmarkTanhF32Math1M(b *testing.B) {
	data := benchDataF32(1_000_000).Impl.Data
	b.ResetTimer()
	for b.Loop() {
		for i, v := range data {
			data[i] = float32(math.Tanh(float64(v))) / 2
		}
	}
}

// gelu：修前标量 math.Erf 基线 vs poly erf 基线（默认构建=标量 poly；
// GOEXPERIMENT=simd=向量内核）。
func BenchmarkGeluF64Poly1M(b *testing.B) {
	t := benchDataF64(1_000_000)
	b.ResetTimer()
	for b.Loop() {
		out, err := t.GELU()
		if err != nil {
			b.Fatal(err)
		}
		benchSink = out
	}
}

func BenchmarkGeluF64Erf1M(b *testing.B) {
	data := benchDataF64(1_000_000).Impl.Data
	b.ResetTimer()
	for b.Loop() {
		for i, v := range data {
			data[i] = 0.5 * v * (1 + math.Erf(v/math.Sqrt2))
		}
	}
}

func BenchmarkGeluF32Poly1M(b *testing.B) {
	t := benchDataF32(1_000_000)
	b.ResetTimer()
	for b.Loop() {
		out, err := t.GELU()
		if err != nil {
			b.Fatal(err)
		}
		benchSink = out
	}
}

func BenchmarkGeluF64Poly2MPar(b *testing.B) {
	t := benchDataF64(1 << 21)
	b.ResetTimer()
	for b.Loop() {
		out, err := t.GELU()
		if err != nil {
			b.Fatal(err)
		}
		benchSink = out
	}
}

// softplus/logsigmoid：修前 math.Log1p(math.Exp) 标量基线 vs poly 基线。
func BenchmarkSoftplusF64Poly1M(b *testing.B) {
	t := benchDataF64(1_000_000)
	b.ResetTimer()
	for b.Loop() {
		out, err := t.Softplus()
		if err != nil {
			b.Fatal(err)
		}
		benchSink = out
	}
}

func BenchmarkSoftplusF64Math1M(b *testing.B) {
	data := benchDataF64(1_000_000).Impl.Data
	b.ResetTimer()
	for b.Loop() {
		for i, v := range data {
			x := v
			if x > 20 {
				data[i] = x
				continue
			}
			data[i] = math.Log1p(math.Exp(x))
		}
	}
}

func BenchmarkSoftplusF64Poly2MPar(b *testing.B) {
	t := benchDataF64(1 << 21)
	b.ResetTimer()
	for b.Loop() {
		out, err := t.Softplus()
		if err != nil {
			b.Fatal(err)
		}
		benchSink = out
	}
}

func BenchmarkLogSigmoidF64Poly1M(b *testing.B) {
	t := benchDataF64(1_000_000)
	b.ResetTimer()
	for b.Loop() {
		out, err := t.LogSigmoid()
		if err != nil {
			b.Fatal(err)
		}
		benchSink = out
	}
}

func BenchmarkLogSigmoidF64Math1M(b *testing.B) {
	data := benchDataF64(1_000_000).Impl.Data
	b.ResetTimer()
	for b.Loop() {
		for i, v := range data {
			x := v
			if x < 0 {
				data[i] = x - math.Log1p(math.Exp(x))
				continue
			}
			data[i] = -math.Log1p(math.Exp(-x))
		}
	}
}

func BenchmarkLogSigmoidF64Poly2MPar(b *testing.B) {
	t := benchDataF64(1 << 21)
	b.ResetTimer()
	for b.Loop() {
		out, err := t.LogSigmoid()
		if err != nil {
			b.Fatal(err)
		}
		benchSink = out
	}
}
