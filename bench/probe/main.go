package main

// goexperiment.simd 的 math.Exp intrinsic 在 AVX2-only CPU（Broadwell）上
// 病态慢 ~26×（数值逐位一致）。本探针验证：stdlib 源码改名内嵌后速度恢复
// 且与 math.Exp 逐位一致（softmax 热路径替换依据）。
// 内嵌源：Go stdlib math/exp.go（BSD-3 / Sun FreeBSD msun notice）。

import (
	"fmt"
	"math"
	"time"
)

func myLdexp(frac float64, exp int) float64 {
	// 简化：softmax 域 frac∈[0,2) 无特殊值；stdlib Ldexp 的特殊分支对
	// 非常规输入才触发，此处保留常规路径 + 上溢/下溢粗判（位级对拍兜底）
	if frac == 0 {
		return 0
	}
	frac, e := math.Frexp(frac)
	e += exp
	return math.Ldexp(frac, e)
}

func myExpmulti(hi, lo float64, k int) float64 {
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
	return myLdexp(y, k)
}

func myExp(x float64) float64 {
	const (
		Ln2Hi     = 6.93147180369123816490e-01
		Ln2Lo     = 1.90821492927058770002e-10
		Log2e     = 1.44269504088896338700e+00
		Overflow  = 7.09782712893383973096e+02
		Underflow = -7.45133219101941108420e+02
		NearZero  = 1.0 / (1 << 28)
	)
	switch {
	case math.IsNaN(x):
		return x
	case x > Overflow:
		return math.Inf(1)
	case x < Underflow:
		return 0
	case -NearZero < x && x < NearZero:
		return 1 + x
	}
	var k int
	switch {
	case x < 0:
		k = int(Log2e*x - 0.5)
	case x > 0:
		k = int(Log2e*x + 0.5)
	}
	hi := x - float64(k)*Ln2Hi
	lo := float64(k) * Ln2Lo
	return myExpmulti(hi, lo, k)
}

func main() {
	// 位级对拍：softmax 实际域 x∈(-∞,0]（含极端）采样
	mismatch := 0
	for x := -80.0; x <= 0.0; x += 1e-4 {
		if myExp(x) != math.Exp(x) {
			mismatch++
		}
	}
	for x := -750.0; x < -80.0; x += 3.7 {
		if myExp(x) != math.Exp(x) {
			mismatch++
		}
	}
	fmt.Println("位级对拍 mismatch:", mismatch)

	n := 4 * 1024 * 1024
	x := make([]float32, n)
	for i := range x {
		x[i] = -float32(i%97) * 0.1
	}
	var s float64
	start := time.Now()
	for range 10 {
		for j := range x {
			s += myExp(float64(x[j]))
		}
	}
	fmt.Printf("10x 4M myExp  : %v per-iter=%v (sink=%v)\n", time.Since(start), time.Since(start)/10, s)
	start = time.Now()
	for range 10 {
		for j := range x {
			s += math.Exp(float64(x[j]))
		}
	}
	fmt.Printf("10x 4M math.Exp: %v per-iter=%v (sink=%v)\n", time.Since(start), time.Since(start)/10, s)
	start = time.Now()
	for range 10 {
		for j := range x {
			s += math.Log(float64(-x[j]))
		}
	}
	fmt.Printf("10x 4M math.Log: %v per-iter=%v (sink=%v)\n", time.Since(start), time.Since(start)/10, s)
	var s2 float64
	start = time.Now()
	for range 10 {
		for j := range x {
			s2 += math.Sqrt(float64(x[j]))
		}
	}
	fmt.Printf("10x 4M math.Sqrt: %v per-iter=%v (sink=%v)\n", time.Since(start), time.Since(start)/10, s2)
}
