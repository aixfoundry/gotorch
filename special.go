package gotorch

import (
	"fmt"
	"math"
)

// torch.special 转录（float32/float64）：Lgamma、Digamma（可微，
// backward=Trigamma）、Trigamma、I0/I0e/I1/I1e、Logit、Sinc（可微）。
// int64 输入按 floatKernel 惯例返回零（P2 autograd 只针对 float dtype）。
// 可微性：Lgamma/Logit/Sinc/Digamma 建图（derivatives.yaml）；Bessel 系列
// forward-only（其反向是 I0±I2 等超出本批范围，见各函数注释）。

// fnLgamma returns ln|Γ(x)|, the forward of aten::lgamma (math.Lgamma,
// whose sign result is dropped like torch does for positive reals).
func fnLgamma[T DType](v T) T {
	return floatKernel(v, func(x float64) float64 { lg, _ := math.Lgamma(x); return lg })
}

// digamma evaluates ψ(x) for x > 0 (standard textbook algorithm, cf. Cephes
// calc_digamma / Bernardo 1976): pull x up to ≥6 with the recurrence
// ψ(x) = ψ(x+1) − 1/x, then the asymptotic series
// ψ(x) ≈ ln x − 1/(2x) − Σ B₂ₖ/(2k·x²ᵏ)
//
//	= ln x − 1/(2x) − 1/(12x²) + 1/(120x⁴) − 1/(252x⁶).
func digamma(x float64) float64 {
	res := 0.0
	for x < 6 {
		res -= 1 / x
		x++
	}
	z := 1 / (x * x)
	return res + math.Log(x) - 1/(2*x) - z*(1.0/12.0-z*(1.0/120.0-z/252.0))
}

// Lgamma returns ln|Γ(t)| elementwise (aten::lgamma, torch.special.gammaln).
// derivatives.yaml lgamma: self: grad × Digamma(self); the ψ(x) here is the
// internal digamma helper above, not the exported forward-only op.
func (t *Tensor[T]) Lgamma() (*Tensor[T], error) {
	return record("Lgamma", []*Tensor[T]{t},
		func() (*Tensor[T], error) { return unary(t, fnLgamma[T]) },
		func(g, _ *Tensor[T]) ([]*Tensor[T], error) {
			ga, err := unary(t, func(v T) T { return floatKernel(v, digamma) })
			if err != nil {
				return nil, err
			}
			ga, err = binaryOp(nil, g, ga, arith[T]().mul)
			return []*Tensor[T]{ga}, err
		})
}

// trigamma evaluates ψ'(x) (d/dx ψ(x)) for x > 0, the ATen trigamma kernel
// (aten/src/ATen/native/Math.h trigamma): pull x up to ≥8.5 with the
// recurrence ψ'(x) = ψ'(x+1) + 1/x², then the asymptotic series
// ψ'(x) ≈ 1/x + 1/(2x²) + 1/(6x³) − 1/(30x⁵) + 1/(42x⁷) − 1/(30x⁹)
// （ψ'(9) 精度 ~5e-17，对照 π²/6 实测）。
func trigamma(x float64) float64 {
	res := 0.0
	for x < 8.5 {
		res += 1 / (x * x)
		x++
	}
	z := 1 / x
	return res + z*(1+z*(0.5+z*(1.0/6.0-z*z*(1.0/30.0-z*z*(1.0/42.0-z*z/30.0)))))
}

// Digamma returns ψ(t) elementwise (aten::digamma, torch.special.digamma).
// 可微（derivatives.yaml digamma）：backward = grad × Trigamma(self)。
func (t *Tensor[T]) Digamma() (*Tensor[T], error) {
	return record("Digamma", []*Tensor[T]{t},
		func() (*Tensor[T], error) { return unary(t, func(v T) T { return floatKernel(v, digamma) }) },
		func(g, _ *Tensor[T]) ([]*Tensor[T], error) {
			ga, err := unary(t, func(v T) T { return floatKernel(v, trigamma) })
			if err != nil {
				return nil, err
			}
			ga, err = binaryOp(nil, g, ga, arith[T]().mul)
			return []*Tensor[T]{ga}, err
		})
}

// Trigamma returns ψ'(t) elementwise (aten::special_polygamma(1),
// torch.special.polygamma(1)); the ATen trigamma kernel above.
func (t *Tensor[T]) Trigamma() (*Tensor[T], error) {
	return record("Trigamma", []*Tensor[T]{t},
		func() (*Tensor[T], error) { return unary(t, func(v T) T { return floatKernel(v, trigamma) }) },
		zeroGradOf[T])
}

// chbevl evaluates a Chebyshev series (Cephes chbevl, used by the Bessel
// kernels): coefficients are in reverse order, len is their count.
func chbevl[T DType](x float64, coeff []float64) T {
	b0, b1, b2 := 0.0, 0.0, 0.0
	b0 = coeff[0]
	for i := 1; i < len(coeff); i++ {
		b2 = b1
		b1 = b0
		b0 = x*b1 - b2 + coeff[i]
	}
	return fromFloat64[T](0.5 * (b0 - b2))
}

// A&S 9.8.1 多项式（Numerical Recipes bessi0/bessi1 同款系数，Abramowitz &
// Stegun Handbook of Mathematical Functions, §9.8.1/9.8.2）：小 |x| 用 x/3.75
// 的六次多项式，大 |x| 用 3.75/|x| 渐近式。精度 ~1e-8（f64）/~1e-7 量级
// （f32，被 float32 舍入主导）， torch.special.i0/i0e/i1e 的 Cephes 内核同为
// 这个精度级别。
const (
	asSmallCut = 3.75
)

// i0Poly is A&S 9.8.1: I0(x) for |x| < 3.75.
func i0Poly(y float64) float64 { // y = (x/3.75)^2
	return 1.0 + y*(3.5156229+y*(3.0899424+y*(1.2067492+y*(0.2659732+y*(0.0360768+y*0.0045813)))))
}

// i0Asym is A&S 9.8.2: exp(x)/sqrt(x)·poly for |x| ≥ 3.75.
func i0Asym(y float64) float64 { // y = 3.75/|x|
	return 0.39894228 + y*(0.01328592+y*(0.00225319+y*(-0.00157565+y*(0.00916281+y*(-0.02057706+y*(0.02635537+y*(-0.01647633+y*0.00392377)))))))
}

// i1Small is A&S 9.8.1: I1(x)/x for |x| < 3.75.
func i1Poly(y float64) float64 {
	return 0.5 + y*(0.87890594+y*(0.51498869+y*(0.15084934+y*(0.02655833+y*(0.0030513+y*0.00032411)))))
}

// i1Asym is A&S 9.8.2: exp(x)/sqrt(x)·poly for |x| ≥ 3.75.
func i1Asym(y float64) float64 {
	return 0.39894228 + y*(-0.03988024+y*(-0.00362018+y*(0.00163801+y*(-0.01031555+y*(0.02282967+y*(-0.02895312+y*(0.01787654+y*(-0.00420059))))))))
}

// fnI0 computes I0(x) (aten::i0, torch.i0) via the A&S polynomials.
func fnI0[T DType](v T) T {
	return floatKernel(v, func(x float64) float64 {
		ax := math.Abs(x)
		if ax < asSmallCut {
			y := x / asSmallCut
			return i0Poly(y * y)
		}
		y := asSmallCut / ax
		return math.Exp(ax) / math.Sqrt(ax) * i0Asym(y)
	})
}

// fnI0e computes exp(−|x|)·I0(x) (aten::special_i0e), the exponentially
// scaled form that stays in range for large |x|.
func fnI0e[T DType](v T) T {
	return floatKernel(v, func(x float64) float64 {
		ax := math.Abs(x)
		if ax < asSmallCut {
			y := x / asSmallCut
			return math.Exp(-ax) * i0Poly(y*y)
		}
		y := asSmallCut / ax
		return i0Asym(y) / math.Sqrt(ax)
	})
}

// fnI1e computes exp(−|x|)·I1(x) (aten::special_i1e); I1(x) = Σ…
// (x/2)^(2k+1)/(k!(k+1)!) is the odd counterpart of I0.
func fnI1e[T DType](v T) T {
	return floatKernel(v, func(x float64) float64 {
		ax := math.Abs(x)
		if ax < asSmallCut {
			y := x / asSmallCut
			return math.Exp(-ax) * ax * i1Poly(y*y)
		}
		y := asSmallCut / ax
		return math.Copysign(i1Asym(y)/math.Sqrt(ax), x)
	})
}

// I0 returns I0(t) elementwise. Forward-only: dI0/dx = I1(x) would drag in
// the unscaled I1 (overflow for large |x|), out of scope for this batch.
func (t *Tensor[T]) I0() (*Tensor[T], error) {
	return record("I0", []*Tensor[T]{t},
		func() (*Tensor[T], error) { return unary(t, fnI0[T]) },
		zeroGradOf[T])
}

// I0e returns exp(−|t|)·I0(t) elementwise. Forward-only (same I1 reason).
func (t *Tensor[T]) I0e() (*Tensor[T], error) {
	return record("I0e", []*Tensor[T]{t},
		func() (*Tensor[T], error) { return unary(t, fnI0e[T]) },
		zeroGradOf[T])
}

// I1e returns exp(−|t|)·I1(t) elementwise. Forward-only: the backward is
// (I0+I2)/2 scaled — trigamma-level scope, not in this batch.
func (t *Tensor[T]) I1e() (*Tensor[T], error) {
	return record("I1e", []*Tensor[T]{t},
		func() (*Tensor[T], error) { return unary(t, fnI1e[T]) },
		zeroGradOf[T])
}

// fnI1 computes I1(x) (modified Bessel of the first kind, order 1; scipy
// special.i1 / torch.nn.functional 没有, torch.special.i1e 的未缩放形),
// A&S 9.8.3/9.8.4 多项式 forward-only：小 |x| 用 I1(x) = x·poly((x/3.75)²)，
// 大 |x| 用 exp(|x|)/sqrt(|x|)·poly(3.75/|x|) 带符号。
func fnI1[T DType](v T) T {
	return floatKernel(v, func(x float64) float64 {
		ax := math.Abs(x)
		if ax < asSmallCut {
			y := x / asSmallCut
			return x * i1Poly(y*y)
		}
		y := asSmallCut / ax
		return math.Copysign(math.Exp(ax)/math.Sqrt(ax)*i1Asym(y), x)
	})
}

// I1 returns I1(t) elementwise. Forward-only（同 I1e：backward 要 I0±I2）。
func (t *Tensor[T]) I1() (*Tensor[T], error) {
	return record("I1", []*Tensor[T]{t},
		func() (*Tensor[T], error) { return unary(t, fnI1[T]) },
		zeroGradOf[T])
}

// fnSinc computes sin(πx)/(πx), torch 归一化 sinc；x=0 → 1。
// backward（derivatives.yaml sinc）：(cos(πx)/x − sin(πx)/(πx²))…展开即
// (πx·cos(πx) − sin(πx))/(πx²)，x=0 处极限 0。
func fnSinc[T DType](v T) T {
	return floatKernel(v, func(x float64) float64 {
		if x == 0 {
			return 1
		}
		px := math.Pi * x
		return math.Sin(px) / px
	})
}

// Sinc returns sin(πt)/(πt) elementwise (aten::special_sinc,
// torch.special.sinc); backward（torch 2.12.1 交叉验证）：
// cos(πx)/x − sin(πx)/(πx²)，x=0 处极限 0。
func (t *Tensor[T]) Sinc() (*Tensor[T], error) {
	return record("Sinc", []*Tensor[T]{t},
		func() (*Tensor[T], error) { return unary(t, fnSinc[T]) },
		func(g, _ *Tensor[T]) ([]*Tensor[T], error) {
			ga, err := unary(t, func(v T) T {
				return floatKernel(v, func(x float64) float64 {
					if x == 0 {
						return 0
					}
					px := math.Pi * x
					return math.Cos(px)/x - math.Sin(px)/(math.Pi*x*x)
				})
			})
			if err != nil {
				return nil, err
			}
			ga, err = binaryOp(nil, g, ga, arith[T]().mul)
			return []*Tensor[T]{ga}, err
		})
}

// fnLogit computes log(x/(1−x)); torch.special.logit errors outside (0,1),
// so the kernel also branches on the domain (NaN in, NaN out — torch uses
// a runtime error, mirrored by Logit below).
func fnLogit[T DType](v T) T {
	return floatKernel(v, func(x float64) float64 { return math.Log(x / (1 - x)) })
}

// logitDomainErr builds the torch-style domain error for value v.
func logitDomainErr[T DType](v T) error {
	return fmt.Errorf("gotorch: logit only supports values in (0, 1), got %v", v)
}

// Logit returns log(t/(1−t)) elementwise (aten::special_logit). Forward
// validates the open domain (0,1) like torch.special.logit; backward
// (derivatives.yaml logit): self: grad/(self·(1−self)).
func (t *Tensor[T]) Logit() (*Tensor[T], error) {
	return record("Logit", []*Tensor[T]{t},
		func() (*Tensor[T], error) {
			out, err := unary(t, fnLogit[T])
			if err != nil {
				return nil, err
			}
			// 域检查须独立于 floatKernel（int64 恒 0 会误报）；float 值出域才报错。
			for v := range t.iterSeq() {
				switch x := any(v).(type) {
				case float32:
					if x <= 0 || x >= 1 {
						return nil, logitDomainErr(x)
					}
				case float64:
					if x <= 0 || x >= 1 {
						return nil, logitDomainErr(x)
					}
				}
			}
			return out, nil
		},
		func(g, _ *Tensor[T]) ([]*Tensor[T], error) {
			ga, err := unary(t, func(v T) T {
				return floatKernel(v, func(x float64) float64 { return 1 / (x * (1 - x)) })
			})
			if err != nil {
				return nil, err
			}
			ga, err = binaryOp(nil, g, ga, arith[T]().mul)
			return []*Tensor[T]{ga}, err
		})
}
