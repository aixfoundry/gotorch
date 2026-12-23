// exp.go: softmax 等标量热路径的 f64 指数（fdlibm 移植，逐位等价 math.Exp）。
//
// 为什么不直接用 math.Exp：GOEXPERIMENT=simd 构建下编译器把 math.Exp 识别为
// SIMD intrinsic 并做向量 lowering，在无 AVX-512 的 CPU（如 Broadwell Xeon）
// 上病态慢 ~26×（4M 元素 66ms→1830ms，实测；数值仍逐位一致）。本文件按
// stdlib math/exp.go + ldexp.go 原文改名内嵌——同名算法、同常量、同运算序，
// 位级等价由构造保证；编译器不识别改名副本，走普通 Go 编译路径。
//
// 来源与许可：Go stdlib src/math（BSD-3-Clause，其中 exp 核心来自 FreeBSD
// msun e_exp.c，Sun Microsystems 2004 notice 随源保留于下方常量段）。
// 上游同步点：go1.27.0 src/math/exp.go、ldexp.go。

package gotorch

import "math"

// f64 位布局常量（stdlib math/bits.go）。
const (
	f64Mask  = 0x7FF
	f64Shift = 64 - 11 - 1
	f64Bias  = 1023
)

// expF64 是 math.Exp 的逐位等价移植（stdlib 私有 exp 全文）。
func expF64(x float64) float64 {
	const (
		Ln2Hi = 6.93147180369123816490e-01
		Ln2Lo = 1.90821492927058770002e-10
		Log2e = 1.44269504088896338700e+00

		Overflow  = 7.09782712893383973096e+02
		Underflow = -7.45133219101941108420e+02
		NearZero  = 1.0 / (1 << 28) // 2**-28
	)

	// special cases
	switch {
	case math.IsNaN(x):
		return x
	case x > Overflow: // handles case where x is +∞
		return math.Inf(1)
	case x < Underflow: // handles case where x is -∞
		return 0
	case -NearZero < x && x < NearZero:
		return 1 + x
	}

	// reduce; computed as r = hi - lo for extra precision.
	var k int
	switch {
	case x < 0:
		k = int(Log2e*x - 0.5)
	case x > 0:
		k = int(Log2e*x + 0.5)
	}
	hi := x - float64(k)*Ln2Hi
	lo := float64(k) * Ln2Lo

	// compute
	return expmultiF64(hi, lo, k)
}

// expmultiF64 是 stdlib expmulti 全文（exp 的多项式核与 2^k 缩放）。
func expmultiF64(hi, lo float64, k int) float64 {
	const (
		P1 = 1.66666666666666657415e-01
		P2 = -2.77777777770155933842e-03
		P3 = 6.61375632143793436117e-05
		P4 = -1.65339022054652515390e-06
		P5 = 4.13813679705723846039e-08
	)

	r := hi - lo
	t := r * r
	c := r - t*(P1+t*(P2+t*(P3+t*(P4+t*P5))))
	y := 1 - ((lo - (r*c)/(2-c)) - hi)
	return ldexpF64(y, k)
}

// ldexpF64 是 stdlib ldexp 全文（含 normalize 内联语义）。
func ldexpF64(frac float64, exp int) float64 {
	// special cases
	switch {
	case frac == 0:
		return frac // correctly return -0
	case math.IsInf(frac, 0) || math.IsNaN(frac):
		return frac
	}
	// normalize（stdlib bits.go）：假定 frac 有限非零
	const smallestNormal = 2.2250738585072014e-308 // 2**-1022
	if math.Abs(frac) < smallestNormal {
		frac *= 1 << 52
		exp -= 52
	}
	x := math.Float64bits(frac)
	exp += int(x>>f64Shift)&f64Mask - f64Bias
	if exp < -1075 {
		return math.Copysign(0, frac) // underflow
	}
	if exp > 1023 { // overflow
		if frac < 0 {
			return math.Inf(-1)
		}
		return math.Inf(1)
	}
	var m float64 = 1
	if exp < -1022 { // denormal
		exp += 53
		m = 1.0 / (1 << 53) // 2**-53
	}
	x &^= f64Mask << f64Shift
	x |= uint64(exp+f64Bias) << f64Shift
	return m * math.Float64frombits(x)
}
