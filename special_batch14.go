package gotorch

import (
	"fmt"
	"math"
)

// special batch14：Polygamma（n≥1；n=1 复用 trigamma，n=2/3 递推+渐近式）
// 与 Ndtri（正态分位数，Acklam 有理近似 + Halley 校正）。两者
// forward-only（zeroGradOf），与 Trigamma/I0 同批惯例。

// polygammaK evaluates ψ⁽ᵐ⁾(x) for x > 0 (m ≥ 2; m=1 走 trigamma):
// 先用高阶递推（对 ψ(x+1) = ψ(x) + 1/x 求 m 次导）
// ψ⁽ᵐ⁾(x) = ψ⁽ᵐ⁾(x+1) − (−1)ᵐ·m!/xᵐ⁺¹ 把 x 拉到 ≥10，再套渐近级数
// （DLMF 5.15.1 形式，系数即 ψ' 渐近式逐项求导的通式）
//
//	ψ⁽ᵐ⁾(x) ≈ (−1)^{m+1}·[(m−1)!/xᵐ + m!/(2xᵐ⁺¹) + Σ_{k≥1} B₂k·(m+2k−1)!/((2k)!·xᵐ⁺²ᵏ)]
//
// 截断到 B₁₀（k=4）；递推阈值 20 处下一项 <1e-15，f64 足够（实测对
// torch 钉值偏差 ~1e-13）。
func polygammaK(m int, x float64) float64 {
	fact := 1.0
	for i := 2; i <= m; i++ {
		fact *= float64(i)
	}
	pull := 0.0
	for x < 20 {
		term := fact / math.Pow(x, float64(m+1))
		if m%2 == 0 {
			pull -= term
		} else {
			pull += term
		}
		x++
	}
	sgn := 1.0
	if m%2 == 0 {
		sgn = -1
	}
	m1 := fact / float64(m) // (m−1)!
	bern := [...]float64{1.0 / 6.0, -1.0 / 30.0, 1.0 / 42.0, -1.0 / 30.0}
	s := sgn * (m1/math.Pow(x, float64(m)) + fact/(2*math.Pow(x, float64(m+1))))
	for k := 1; k <= 4; k++ {
		ratio := 1.0
		for j := 2*k + 1; j <= m+2*k-1; j++ {
			ratio *= float64(j)
		}
		s += sgn * bern[k-1] * ratio / math.Pow(x, float64(m+2*k))
	}
	return pull + s
}

// Polygamma returns ψ⁽ⁿ⁾(t) elementwise (aten::special_polygamma,
// torch.special.polygamma). n=1 reuses the trigamma kernel; n=2/3 the
// polygammaK recurrence+asymptote above; other orders error like ATen's
// "polygamma about 0 only supported for n ∈ {1,2,3}" path. Forward-only:
// ATen has no polygamma backward and the value range steepens per order,
// so zero-grad follows the Trigamma batch convention.
func (t *Tensor[T]) Polygamma(n int) (*Tensor[T], error) {
	if n < 1 || n > 3 {
		return nil, fmt.Errorf("gotorch: polygamma: order %d not supported (want 1, 2 or 3)", n)
	}
	k := trigamma
	if n > 1 {
		k = func(x float64) float64 { return polygammaK(n, x) }
	}
	return record("Polygamma", []*Tensor[T]{t},
		func() (*Tensor[T], error) { return unary(t, func(v T) T { return floatKernel(v, k) }) },
		zeroGradOf[T])
}

// Polygamma is the function form of (*Tensor[T]).Polygamma.
func Polygamma[T DType](n int, t *Tensor[T]) (*Tensor[T], error) { return t.Polygamma(n) }

// Ndtri returns Φ⁻¹(t) elementwise (aten::special_ndtri,
// torch.special.ndtri), the ndtriKernel above. Forward-only like Polygamma.
func (t *Tensor[T]) Ndtri() (*Tensor[T], error) {
	return record("Ndtri", []*Tensor[T]{t},
		func() (*Tensor[T], error) { return unary(t, func(v T) T { return floatKernel(v, ndtriKernel) }) },
		zeroGradOf[T])
}

// Ndtri is the function form of (*Tensor[T]).Ndtri.
func Ndtri[T DType](t *Tensor[T]) (*Tensor[T], error) { return t.Ndtri() }

// Acklam 系数：Peter Acklam 的正态分位数分段有理近似（相对误差 <1.15e-9，
// 经一次 Halley 校正收敛到 f64 机器精度；系数取自其公开发布的
// statistics-distribution-functions 参考 C 实现）。
const (
	ndtriA1 = -3.969683028665376e+01
	ndtriA2 = 2.209460984245205e+02
	ndtriA3 = -2.759285104469687e+02
	ndtriA4 = 1.383577518672690e+02
	ndtriA5 = -3.066479806614716e+01
	ndtriA6 = 2.506628277459239e+00

	ndtriB1 = -5.447609879822406e+01
	ndtriB2 = 1.615858368580409e+02
	ndtriB3 = -1.556989798598866e+02
	ndtriB4 = 6.680131188771972e+01
	ndtriB5 = -1.328068155288572e+01

	ndtriC1 = -7.784894002430293e-03
	ndtriC2 = -3.223964580411565e-01
	ndtriC3 = -2.400758277161838e+00
	ndtriC4 = -2.549732539343734e+00
	ndtriC5 = 4.374664141464968e+00
	ndtriC6 = 2.938163982698783e+00

	ndtriD1 = 7.784695709041462e-03
	ndtriD2 = 3.224671290700398e-01
	ndtriD3 = 2.445134137142996e+00
	ndtriD4 = 3.754408661907416e+00
)

// ndtriKernel computes Φ⁻¹(p) for float64: Acklam's piecewise rational
// approximation as seed (|p−0.5| ≤ 0.5−0.02425 central, else tails), then
// one Halley step on e = Φ(x) − p with Φ(x) = erfc(−x/√2)/2（erfc 本身达
// f64 精度）。0 → −Inf、1 → +Inf、p<0/p>1/NaN → NaN，与
// torch.special.ndtri 一致；对称性 ndtri(0.5)=0 精确成立。
func ndtriKernel(p float64) float64 {
	switch {
	case math.IsNaN(p):
		return math.NaN()
	case p == 0:
		return math.Inf(-1)
	case p == 1:
		return math.Inf(1)
	case p < 0 || p > 1:
		return math.NaN()
	}
	const plow = 0.02425
	var x float64
	if p < plow || p > 1-plow {
		q := math.Sqrt(-2 * math.Log(min(p, 1-p)))
		x = (((((ndtriC1*q+ndtriC2)*q+ndtriC3)*q+ndtriC4)*q+ndtriC5)*q + ndtriC6) /
			((((ndtriD1*q+ndtriD2)*q+ndtriD3)*q+ndtriD4)*q + 1)
		if p > 1-plow {
			x = -x
		}
	} else {
		q := p - 0.5
		r := q * q
		// Acklam central: x = num(q²)·q / den(q²)，num 常数项即 A6；den 的
		// 常数项 1 外再乘 r 加 1（双层 Horner 收尾，系数表原样）。
		num := (((((ndtriA1*r+ndtriA2)*r+ndtriA3)*r+ndtriA4)*r+ndtriA5)*r + ndtriA6) * q
		den := ((((ndtriB1*r+ndtriB2)*r+ndtriB3)*r+ndtriB4)*r+ndtriB5)*r + 1
		x = num / den
	}
	e := 0.5*math.Erfc(-x/math.Sqrt2) - p
	u := e * math.Sqrt(2*math.Pi) * math.Exp(x*x/2)
	return x - u/(1+u*x/2)
}
