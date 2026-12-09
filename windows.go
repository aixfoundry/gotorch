package gotorch

import (
	"math"
)

// windowFullLen resolves torch's periodic semantics: periodic=true builds the
// symmetric window of n+1 points and truncates the last value. Returns the
// full length and whether the caller must truncate (n>0 only; n==0 is an
// empty window).
func windowFullLen(n int, periodic bool) (int, bool) {
	if n <= 0 {
		return 0, false
	}
	if n == 1 {
		return 1, false // full length 1 → single 1.0 regardless of periodic
	}
	if periodic {
		return n + 1, true
	}
	return n, false
}

// windowApply fills a length-n f64 slice with the named window evaluated on
// full points; truncate drops the final point of the full window. full==1 is
// torch's degenerate window: a single 1.0 (0/0 in the general formula).
func windowApply(full int, truncate bool, kernel func(t float64) float64) []float64 {
	if full == 1 {
		return []float64{1}
	}
	out := make([]float64, 0, full)
	for i := range full {
		out = append(out, kernel(2*math.Pi*float64(i)/float64(full-1)))
	}
	if truncate {
		out = out[:full-1]
	}
	return out
}

// windowTensor wraps the shared window plumbing; n ≤ 0 yields an empty tensor
// (torch behavior).
func windowTensor[T Float](n int, periodic bool, kernel func(t float64) float64) (*Tensor[T], error) {
	full, trunc := windowFullLen(n, periodic)
	return tensorFrom(fromFloat64s[T](windowApply(full, trunc, kernel)), []int{n})
}

// HannWindow returns the Hann window (aten::hann_window):
//
//	w[i] = ½(1 − cos(2πi/(N−1))) with N = n+1 when periodic else n.
//
// periodic=True is the n+1-point symmetric window truncated to n points.
// n=1 yields [1]; the type parameter is the dtype selector.
func HannWindow[T Float](n int, periodic bool) (*Tensor[T], error) {
	return windowTensor[T](n, periodic, func(t float64) float64 { return 0.5 * (1 - math.Cos(t)) })
}

// HammingWindow returns the Hamming window (aten::hamming_window):
// w[i] = 0.54 − 0.46·cos(2πi/(N−1)), same periodic semantics.
func HammingWindow[T Float](n int, periodic bool) (*Tensor[T], error) {
	return windowTensor[T](n, periodic, func(t float64) float64 { return 0.54 - 0.46*math.Cos(t) })
}

// BlackmanWindow returns the Blackman window (aten::blackman_window):
// w[i] = 0.42 − 0.5·cos(2πi/(N−1)) + 0.08·cos(4πi/(N−1)).
func BlackmanWindow[T Float](n int, periodic bool) (*Tensor[T], error) {
	return windowTensor[T](n, periodic, func(t float64) float64 {
		return 0.42 - 0.5*math.Cos(t) + 0.08*math.Cos(2*t)
	})
}

// BartlettWindow returns the Bartlett (triangular) window
// (aten::bartlett_window): w[i] = 1 − |2πi/(N−1)/π − 1|.
func BartlettWindow[T Float](n int, periodic bool) (*Tensor[T], error) {
	return windowTensor[T](n, periodic, func(t float64) float64 {
		return 1 - math.Abs(t/math.Pi-1)
	})
}

// KaiserWindow returns the Kaiser window (aten::kaiser_window):
//
//	w[i] = I0(β·√(1 − ((2i/(N−1)) − 1)²)) / I0(β)
//
// with N = n+1 when periodic else n (same periodic truncation as the other
// windows). β=0 degenerates to the rectangular window. The I0 kernel is the
// convergent power series (kaiserI0) — special.go's A&S 9.8.1 polynomial
// carries ~1e-8 absolute error, too coarse for the 1e-9 torch pins.
func KaiserWindow[T Float](n int, beta float64, periodic bool) (*Tensor[T], error) {
	return windowTensor[T](n, periodic, func(t float64) float64 {
		// t = 2πi/(N−1); arg in [-1, 1]: (t/π − 1).
		r := t/math.Pi - 1
		return kaiserI0(beta*math.Sqrt(math.Max(0, 1-r*r))) / kaiserI0(beta)
	})
}

// kaiserI0 computes I0(x) by the convergent series Σ (x²/4)^k / (k!)², the
// same rounding torch's cephes i0 lands on (probed 5e-16 agreement at β≤12).
func kaiserI0(x float64) float64 {
	s, term := 1.0, 1.0
	for k := 1; ; k++ {
		term *= x * x / (4 * float64(k*k))
		s += term
		if term < 1e-18*s {
			break
		}
	}
	return s
}

// 窗口函数按 W17 特例规则保持仅函数形态：T 约束为 Float（torch dtype 由类型
// 参数选择），Go 方法无法把 *Tensor[T]（T: DType）的接收器再约束到 Float，
// 方法版会把误用从编译期推迟到运行期。
