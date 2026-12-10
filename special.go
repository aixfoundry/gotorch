package gotorch

import (
	"fmt"
	"math"
	"slices"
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

// Lgamma is the function form of (*Tensor[T]).Lgamma.
func Lgamma[T DType](t *Tensor[T]) (*Tensor[T], error) { return t.Lgamma() }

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

// Digamma is the function form of (*Tensor[T]).Digamma.
func Digamma[T DType](t *Tensor[T]) (*Tensor[T], error) { return t.Digamma() }

// Trigamma returns ψ'(t) elementwise (aten::special_polygamma(1),
// torch.special.polygamma(1)); the ATen trigamma kernel above.
func (t *Tensor[T]) Trigamma() (*Tensor[T], error) {
	return record("Trigamma", []*Tensor[T]{t},
		func() (*Tensor[T], error) { return unary(t, func(v T) T { return floatKernel(v, trigamma) }) },
		zeroGradOf[T])
}

// Trigamma is the function form of (*Tensor[T]).Trigamma.
func Trigamma[T DType](t *Tensor[T]) (*Tensor[T], error) { return t.Trigamma() }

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

// I0 is the function form of (*Tensor[T]).I0.
func I0[T DType](t *Tensor[T]) (*Tensor[T], error) { return t.I0() }

// I0e returns exp(−|t|)·I0(t) elementwise. Forward-only (same I1 reason).
func (t *Tensor[T]) I0e() (*Tensor[T], error) {
	return record("I0e", []*Tensor[T]{t},
		func() (*Tensor[T], error) { return unary(t, fnI0e[T]) },
		zeroGradOf[T])
}

// I0e is the function form of (*Tensor[T]).I0e.
func I0e[T DType](t *Tensor[T]) (*Tensor[T], error) { return t.I0e() }

// I1e returns exp(−|t|)·I1(t) elementwise. Forward-only: the backward is
// (I0+I2)/2 scaled — trigamma-level scope, not in this batch.
func (t *Tensor[T]) I1e() (*Tensor[T], error) {
	return record("I1e", []*Tensor[T]{t},
		func() (*Tensor[T], error) { return unary(t, fnI1e[T]) },
		zeroGradOf[T])
}

// I1e is the function form of (*Tensor[T]).I1e.
func I1e[T DType](t *Tensor[T]) (*Tensor[T], error) { return t.I1e() }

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

// I1 is the function form of (*Tensor[T]).I1.
func I1[T DType](t *Tensor[T]) (*Tensor[T], error) { return t.I1() }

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

// Sinc is the function form of (*Tensor[T]).Sinc.
func Sinc[T DType](t *Tensor[T]) (*Tensor[T], error) { return t.Sinc() }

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
			for v := range t.IterSeq() {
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

// Logit is the function form of (*Tensor[T]).Logit.
func Logit[T DType](t *Tensor[T]) (*Tensor[T], error) { return t.Logit() }

// special_extra：special/杂项补充 —— Erfinv（牛顿法）、IndexFill、
// MaskedFill 广播升级。

// erfinv 系数：Abramowitz & Stegun 26.2.23 的有理近似改写（|x| ≤ 0.7，
// w = x² 的六次多项式；系数即 A&S 26.2.23 保留 7 位小数形式）。
const (
	erfinvA1 = 0.0705230784
	erfinvA2 = 0.0422820123
	erfinvA3 = 0.0092705272
	erfinvA4 = 0.0001520143
	erfinvA5 = 0.0002765672
	erfinvA6 = 0.0000430638
)

// erfinvKernel computes erf⁻¹(x) for float64: A&S 26.2.23 polynomial seed
// for |x| ≤ 0.7, otherwise the central-tail seed
// √(u − ½(ln π + ln u)) with u = −ln(1−|x|) (cf. Cephes/Boost erfinv
// central branch), refined by Newton iterations on f(y) = erf(y) − |x|.
// Residual |erf(y)−x| ≲ 1e-16 on a dense (−1,1) grid (full f64 precision);
// x = ±1 → ±Inf, |x| > 1 → NaN, matching torch.special.erfinv.
func erfinvKernel(x float64) float64 {
	switch {
	case math.IsNaN(x):
		return math.NaN()
	case x == 0:
		return 0
	case x == 1:
		return math.Inf(1)
	case x == -1:
		return math.Inf(-1)
	}
	ax := math.Abs(x)
	if ax > 1 {
		return math.NaN()
	}
	// 初值
	var y float64
	if ax <= 0.7 {
		z := ax * ax
		y = ax * ((((((erfinvA6*z+erfinvA5)*z+erfinvA4)*z+erfinvA3)*z+erfinvA2)*z+erfinvA1)*z + 1)
	} else {
		u := -math.Log(1 - ax)
		y = math.Sqrt(u - 0.5*(math.Log(math.Pi)+math.Log(u)))
	}
	// 牛顿校正：f(y) = erf(y) − ax，f'(y) = 2/√π·exp(−y²)。
	sqrtPi2 := math.Sqrt(math.Pi) / 2
	for range 4 {
		y -= (math.Erf(y) - ax) * sqrtPi2 * math.Exp(y*y)
	}
	if x < 0 {
		y = -y
	}
	return y
}

// Erfinv returns erf⁻¹(t) elementwise (aten::erfinv). Defined over the full
// real line like torch: ±1 → ±Inf, |x| > 1 → NaN. Backward
// (derivatives.yaml erfinv): grad·(√π/2)·exp(erfinv(x)²); FD-verified.
func (t *Tensor[T]) Erfinv() (*Tensor[T], error) {
	sqrtPi2 := math.Sqrt(math.Pi) / 2
	return record("Erfinv", []*Tensor[T]{t},
		func() (*Tensor[T], error) { return unary(t, func(v T) T { return floatKernel(v, erfinvKernel) }) },
		func(g, out *Tensor[T]) ([]*Tensor[T], error) {
			// out 里就是 erfinv(x)，直接平方省一次重算。
			ga, err := unary(out, func(v T) T {
				return floatKernel(v, func(y float64) float64 { return sqrtPi2 * math.Exp(y*y) })
			})
			if err != nil {
				return nil, err
			}
			ga, err = binaryOp(nil, g, ga, arith[T]().mul)
			return []*Tensor[T]{ga}, err
		})
}

// Erfinv is the function form of (*Tensor[T]).Erfinv.
func Erfinv[T DType](t *Tensor[T]) (*Tensor[T], error) { return t.Erfinv() }

// IndexFill fills x's dim-d slices at index with a scalar value
// (aten::index_fill_.Scalar). index is 1-D with in-range entries; duplicate
// indices write the same value, so the result is unambiguous. Backward
// zeroes the gradient at index positions and passes g elsewhere
// (derivatives.yaml index_fill: self: grad.masked_fill(index, 0)).
func (t *Tensor[T]) IndexFill(dim int, index *Tensor[int64], value T) (*Tensor[T], error) {
	n := len(t.Impl.Sizes)
	d := normDim(dim, n)
	if d < 0 {
		return nil, fmt.Errorf("%w: index_fill dim %d of rank %d", ErrDimInvalid, dim, n)
	}
	if len(index.Impl.Sizes) != 1 {
		return nil, fmt.Errorf("%w: index_fill index rank %d", ErrShapeMismatch, len(index.Impl.Sizes))
	}
	size := t.Impl.Sizes[d]
	for _, iv := range indexInts(index) {
		if iv < 0 || int(iv) >= size {
			return nil, fmt.Errorf("%w: index_fill index %d out of range %d", ErrDimInvalid, iv, size)
		}
	}
	ind := indexInts(index)
	xs := t.Impl.Sizes
	strides := contigStrides(xs)
	inBases := laneBases(t.Impl.Offset, xs, t.Impl.Strides, d)
	outBases := laneBases(0, xs, strides, d)
	sd := t.Impl.Strides[d]
	return record("IndexFill", []*Tensor[T]{t},
		func() (*Tensor[T], error) {
			data := make([]T, t.Impl.Numel)
			for lane, base := range inBases {
				for j := range xs[d] {
					data[outBases[lane]+j*strides[d]] = t.Impl.Data[base+j*sd]
				}
				for _, iv := range ind {
					data[outBases[lane]+int(iv)*strides[d]] = value
				}
			}
			return contigLike(t, data), nil
		},
		func(g, _ *Tensor[T]) ([]*Tensor[T], error) {
			data := make([]T, t.Impl.Numel)
			masked := make([]bool, size)
			for _, iv := range ind {
				masked[iv] = true
			}
			gc := g.ContiguousInto()
			for lane := range outBases {
				for j := range xs[d] {
					if !masked[j] {
						data[outBases[lane]+j*strides[d]] = gc.Impl.Data[outBases[lane]+j*strides[d]]
					}
				}
			}
			return []*Tensor[T]{contigLike(t, data)}, nil
		})
}

// IndexFill is the function form of (*Tensor[T]).IndexFill.
func IndexFill[T DType](t *Tensor[T], dim int, index *Tensor[int64], value T) (*Tensor[T], error) {
	return t.IndexFill(dim, index, value)
}

// MaskedFill replaces elements where mask is true with value
// (aten::masked_fill.Scalar), broadcasting mask against t's shape. Backward
// is zero at broadcast-masked positions and the incoming gradient elsewhere.
func (t *Tensor[T]) MaskedFill(mask *Tensor[bool], value T) (*Tensor[T], error) {
	shape, err := broadcastShapes(mask.Impl.Sizes, t.Impl.Sizes)
	if err != nil {
		return nil, fmt.Errorf("%w: masked_fill mask %v for %v", ErrShapeMismatch, mask.Impl.Sizes, t.Impl.Sizes)
	}
	if !slices.Equal(shape, t.Impl.Sizes) {
		return nil, fmt.Errorf("%w: masked_fill mask %v for %v", ErrShapeMismatch, mask.Impl.Sizes, t.Impl.Sizes)
	}
	return record("MaskedFill", []*Tensor[T]{t},
		func() (*Tensor[T], error) {
			mc := broadcastImpls(shape, mask)
			tc := broadcastImpls(shape, t)
			data := make([]T, product(shape))
			for i := range data {
				if mc.Data[broadcastIndex(mc, shape, i)] {
					data[i] = value
				} else {
					data[i] = tc.Data[broadcastIndex(tc, shape, i)]
				}
			}
			return tensorFrom(data, shape)
		},
		func(g, _ *Tensor[T]) ([]*Tensor[T], error) {
			// 广播掩码回传：mask 为 true 的位置梯度置零（复用 Where 的
			// maskedGrad，want=false 保留其余梯度）。
			ga, err := tensorFrom(maskedGrad(g, mask, t.Impl.Sizes, false).Impl.Data, t.Impl.Sizes)
			return []*Tensor[T]{ga}, err
		})
}

// MaskedFill is the function form of (*Tensor[T]).MaskedFill.
func MaskedFill[T DType](t *Tensor[T], mask *Tensor[bool], value T) (*Tensor[T], error) {
	return t.MaskedFill(mask, value)
}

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

// special_misc15：Zeta（Hurwitz zeta 前向-only）、Entr（熵核）、
// MulGamma（multigammaln，可微 backward=Σ digamma）。

// fnLgamma64 is math.Lgamma lifted to a plain f64 kernel (drops the sign
// result like torch for the domains MulGamma reaches).
func fnLgamma64(x float64) float64 { lg, _ := math.Lgamma(x); return lg }

// zetaKernel computes ζ(x, q) for x > 1, q > 0 via the DLMF 25.12.1-type
// Euler–Maclaurin form:
//
//	ζ(x, q) = Σ_{k=0}^{N} 1/(k+q)^x + q^{1-x}/(x-1) + B₂/… 修正项
//
// N=12 后拉尾项 q^{1-x}/(x-1) 并加 Euler–Maclaurin 修正
// ½·N^{-x}（端点半权），x→1⁺ 发散与 q→0⁺ 由域检查挡在入口；f64
// 内核算完再按 T 舍入（floatKernel 惯例）。
func zetaKernel(x, q float64) float64 {
	const n = 12
	s := 0.0
	for k := range n {
		s += math.Pow(q+float64(k), -x)
	}
	// Euler–Maclaurin 尾（DLMF 25.12.1，对 (k+q)^{-x} 从 k=N 起积分）：
	// ½N^{1-x}·(-1)... 展开为半权末项 + 积分尾 + B₂/B₄ 导数修正。
	s += 0.5 * math.Pow(q+float64(n), -x)
	tail := q + float64(n)
	s += math.Pow(tail, 1-x) / (x - 1)
	s += x * math.Pow(tail, -(x+1)) / 12
	s += x * (x + 1) * (x + 2) * math.Pow(tail, -(x+3)) / 720
	return s
}

// Zeta returns the Hurwitz zeta ζ(t, q) elementwise (aten::special_zeta,
// torch.special.zeta), q shared as a tensor. Forward-only：torch 2.12.1
// 实测 backward 报 "the derivative for 'zeta' is not implemented"——解析式
// ∂/∂x = −x·ζ(x+1,q) 对 x 的收敛方向有定义但 torch 自己未实现，gotorch
// 保持前向-only（zeroGradOf），不臆造反向。x ∈ (1,∞)、q > 0，
// 出域报 torch 风格错误；x→1⁺ 本来发散。
func (t *Tensor[T]) Zeta(q *Tensor[T]) (*Tensor[T], error) {
	if !slices.Equal(t.Impl.Sizes, q.Impl.Sizes) {
		return nil, fmt.Errorf("%w: zeta shapes %v vs %v", ErrShapeMismatch, t.Impl.Sizes, q.Impl.Sizes)
	}
	if err := checkDomain(t, "zeta", func(x float64) bool { return x > 1 }); err != nil {
		return nil, err
	}
	if err := checkDomain(q, "zeta q", func(v float64) bool { return v > 0 }); err != nil {
		return nil, err
	}
	return record("Zeta", []*Tensor[T]{t, q},
		func() (*Tensor[T], error) {
			qc := broadcastImpls(t.Impl.Sizes, q)
			tc := broadcastImpls(t.Impl.Sizes, t)
			data := make([]T, t.Impl.Numel)
			for i := range data {
				data[i] = floatKernel2(tc.Data[i], qc.Data[i], zetaKernel)
			}
			return tensorFrom(data, t.Impl.Sizes)
		},
		zeroGradOf[T])
}

// Zeta is the function form of (*Tensor[T]).Zeta.
func Zeta[T DType](t, q *Tensor[T]) (*Tensor[T], error) { return t.Zeta(q) }

// Entr returns −x·ln(x) elementwise (aten::special_entr,
// torch.special.entr): x > 0 正常，x = 0 → 0，x < 0 → −Inf（torch 2.12.1
// 实测 entr(−0.5)=−inf；x=+Inf → −Inf 由 −x·ln x 自然得出），NaN → NaN。
// 可微：backward = −(ln x + 1)（derivatives.yaml entr），x ≤ 0 处梯度 0
// （torch 在非正处的 autograd 产出 NaN/Inf，无法参与训练；gotorch 选
// 确定的 0，FD 验证只覆盖 x > 0 区）。
func (t *Tensor[T]) Entr() (*Tensor[T], error) {
	return record("Entr", []*Tensor[T]{t},
		func() (*Tensor[T], error) {
			return unary(t, func(v T) T {
				return floatKernel(v, func(x float64) float64 {
					switch {
					case x == 0:
						return 0
					case x < 0:
						return math.Inf(-1) // torch entr 负域语义，−x·ln x 在此处为 NaN
					}
					return -x * math.Log(x)
				})
			})
		},
		func(g, _ *Tensor[T]) ([]*Tensor[T], error) {
			ga, err := unary(t, func(v T) T {
				return floatKernel(v, func(x float64) float64 {
					if x <= 0 || math.IsNaN(x) {
						return 0
					}
					return -(math.Log(x) + 1)
				})
			})
			if err != nil {
				return nil, err
			}
			gm, err := binaryOp(nil, g, ga, arith[T]().mul)
			return []*Tensor[T]{gm}, err
		})
}

// Entr is the function form of (*Tensor[T]).Entr.
func Entr[T DType](t *Tensor[T]) (*Tensor[T], error) { return t.Entr() }

// MulGamma returns multigammaln(t, p) elementwise (aten::special_multigammaln,
// torch.special.multigammaln)：torch 内核公式（aten/src/ATen/native/
// Math.h muligammaln）Σ_{i=1..p} lnΓ(x + (1−i)/2) + p(p−1)/4·ln π，
// 即 lnΓ(x)+lnΓ(x−½)+…+lnΓ(x−(p−1)/2) 加 π 修正项；p ∈ {1..5}（torch
// "p has to be greater than or equal to 1"），x > p/2−1 为实值域，出域
// lnΓ 极点自然传播 +Inf/NaN（torch 同）。可微：backward =
// Σ_{i} ψ(x − i/2)（π 项为常数），复用内部 digamma；FD 验证。
func (t *Tensor[T]) MulGamma(p int) (*Tensor[T], error) {
	if p < 1 || p > 5 {
		return nil, fmt.Errorf("gotorch: multigammaln: p has to be greater than or equal to 1 and at most 5, got %d", p)
	}
	return record("MulGamma", []*Tensor[T]{t},
		func() (*Tensor[T], error) {
			return unary(t, func(v T) T {
				return floatKernel(v, func(x float64) float64 {
					s := float64(p) * (float64(p) - 1) / 4 * math.Log(math.Pi)
					for i := range p {
						s += fnLgamma64(x - float64(i)/2)
					}
					return s
				})
			})
		},
		func(g, _ *Tensor[T]) ([]*Tensor[T], error) {
			ga, err := unary(t, func(v T) T {
				return floatKernel(v, func(x float64) float64 {
					s := 0.0
					for i := range p {
						s += digamma(x - float64(i)/2)
					}
					return s
				})
			})
			if err != nil {
				return nil, err
			}
			ga, err = binaryOp(nil, g, ga, arith[T]().mul)
			return []*Tensor[T]{ga}, err
		})
}

// MulGamma is the function form of (*Tensor[T]).MulGamma.
func MulGamma[T DType](p int, t *Tensor[T]) (*Tensor[T], error) { return t.MulGamma(p) }

// torch.special 长尾函数族（float32/float64，f64 内核写回 T 沿 special.go
// 先例）。分域边界与系数取自 Cephes（netlib cephes double，moshier）：
// K0/K1 [0,2] Chebyshev 级数 + (2,∞) 渐近式；Ai |x|<2.09 幂级数、
// 大正渐近连分式（>8.32 提前返回 Bi/Bi'）。
//
// 可微性：torch 2.12.1 实测 airy_ai/bessel_y*/modified_bessel_k*/chebyshev*/
// hermite*/laguerre/legendre/spherical_bessel_j0 输出无 grad_fn（forward-
// only），按 zeroGradOf 惯例；erfcx/ndtr/log_ndtr/gammaln/expit/exp2/
// xlogy/xlog1py/polygamma 建图，解析反向 FD 验证；gammainc(x 方向)
// 对 a 方向 torch 未实现（igamma: input derivative not implemented），
// gotorch 对 x 建 grad、a 置零并报告。

// chebyshevT evaluates T_n(x) = cos(n·arccos x) via the three-term
// recurrence T_{n+1} = 2x·T_n − T_{n−1}（f64 精确递推，torch 同）。
func chebyshevT(n int64, x float64) float64 {
	t0, t1 := 1.0, x
	if n == 0 {
		return t0
	}
	for range n - 1 {
		t0, t1 = t1, 2*x*t1-t0
	}
	return t1
}

// chebyshevU evaluates U_n(x)（第二类）via U_{n+1} = 2x·U_n − U_{n−1},
// U_0 = 1, U_1 = 2x.
func chebyshevU(n int64, x float64) float64 {
	u0, u1 := 1.0, 2*x
	if n == 0 {
		return u0
	}
	for range n - 1 {
		u0, u1 = u1, 2*x*u1-u0
	}
	return u1
}

// chebyshevV evaluates V_n(x)（第三类，V_0 = 1, V_1 = 2x−1）:
// V_{n+1} = 2x·V_n − V_{n−1}.
func chebyshevV(n int64, x float64) float64 {
	v0, v1 := 1.0, 2*x-1
	if n == 0 {
		return v0
	}
	for range n - 1 {
		v0, v1 = v1, 2*x*v1-v0
	}
	return v1
}

// chebyshevW evaluates W_n(x)（第四类，W_0 = 1, W_1 = 2x+1）:
// W_{n+1} = 2x·W_n − W_{n−1}.
func chebyshevW(n int64, x float64) float64 {
	w0, w1 := 1.0, 2*x+1
	if n == 0 {
		return w0
	}
	for range n - 1 {
		w0, w1 = w1, 2*x*w1-w0
	}
	return w1
}

// shiftedCheb maps x to 2x−1（shifted Chebyshev 定义域 [0,1]）。
func shiftedCheb(x float64) float64 { return 2*x - 1 }

// polyForward is the shared binary-op body for the polynomial family:
// apply the f64 kernel elementwise over broadcast(t, n) with n shared as a
// scalar（torch 的 n 是 int 标量/tensor；这里标量，双形态共用）。
func polyForward[T DType](t *Tensor[T], n int64, k func(int64, float64) float64) (*Tensor[T], error) {
	return unary(t, func(v T) T { return floatKernel(v, func(x float64) float64 { return k(n, x) }) })
}

// polyErrN validates the polynomial degree n ≥ 0（torch: negative n → 0
// 输出？探针实测 n=−1/−2 输出 0，torch 内核按无匹配递推分支返回零）。
func polyErrN[T DType](n int64, name string) error {
	if n < 0 {
		return fmt.Errorf("gotorch: %s: degree %d must be >= 0", name, n)
	}
	return nil
}

// ChebyshevPolynomialT returns T_n(t)（aten::special_chebyshev_polynomial_t）.
// Forward-only（torch 2.12.1 无 grad_fn）；n < 0 报错（torch 输出 0，
// gotorch 选显式错误，见 polyErrN）。
func (t *Tensor[T]) ChebyshevPolynomialT(n int64) (*Tensor[T], error) {
	if err := polyErrN[T](n, "chebyshev_polynomial_t"); err != nil {
		return nil, err
	}
	return record("ChebyshevPolynomialT", []*Tensor[T]{t},
		func() (*Tensor[T], error) { return polyForward(t, n, chebyshevT) },
		zeroGradOf[T])
}

// ChebyshevPolynomialT is the function form of (*Tensor[T]).ChebyshevPolynomialT.
func ChebyshevPolynomialT[T DType](t *Tensor[T], n int64) (*Tensor[T], error) {
	return t.ChebyshevPolynomialT(n)
}

// ChebyshevPolynomialU returns U_n(t). Forward-only.
func (t *Tensor[T]) ChebyshevPolynomialU(n int64) (*Tensor[T], error) {
	if err := polyErrN[T](n, "chebyshev_polynomial_u"); err != nil {
		return nil, err
	}
	return record("ChebyshevPolynomialU", []*Tensor[T]{t},
		func() (*Tensor[T], error) { return polyForward(t, n, chebyshevU) },
		zeroGradOf[T])
}

// ChebyshevPolynomialU is the function form of (*Tensor[T]).ChebyshevPolynomialU.
func ChebyshevPolynomialU[T DType](t *Tensor[T], n int64) (*Tensor[T], error) {
	return t.ChebyshevPolynomialU(n)
}

// ChebyshevPolynomialV returns V_n(t). Forward-only.
func (t *Tensor[T]) ChebyshevPolynomialV(n int64) (*Tensor[T], error) {
	if err := polyErrN[T](n, "chebyshev_polynomial_v"); err != nil {
		return nil, err
	}
	return record("ChebyshevPolynomialV", []*Tensor[T]{t},
		func() (*Tensor[T], error) { return polyForward(t, n, chebyshevV) },
		zeroGradOf[T])
}

// ChebyshevPolynomialV is the function form of (*Tensor[T]).ChebyshevPolynomialV.
func ChebyshevPolynomialV[T DType](t *Tensor[T], n int64) (*Tensor[T], error) {
	return t.ChebyshevPolynomialV(n)
}

// ChebyshevPolynomialW returns W_n(t). Forward-only.
func (t *Tensor[T]) ChebyshevPolynomialW(n int64) (*Tensor[T], error) {
	if err := polyErrN[T](n, "chebyshev_polynomial_w"); err != nil {
		return nil, err
	}
	return record("ChebyshevPolynomialW", []*Tensor[T]{t},
		func() (*Tensor[T], error) { return polyForward(t, n, chebyshevW) },
		zeroGradOf[T])
}

// ChebyshevPolynomialW is the function form of (*Tensor[T]).ChebyshevPolynomialW.
func ChebyshevPolynomialW[T DType](t *Tensor[T], n int64) (*Tensor[T], error) {
	return t.ChebyshevPolynomialW(n)
}

// shiftedChebForward wraps a Chebyshev kernel with the 2x−1 domain shift.
func shiftedChebForward[T DType](t *Tensor[T], n int64, k func(int64, float64) float64) (*Tensor[T], error) {
	return polyForward(t, n, func(m int64, x float64) float64 { return k(m, shiftedCheb(x)) })
}

// ShiftedChebyshevPolynomialT returns T_n(2t−1). Forward-only.
func (t *Tensor[T]) ShiftedChebyshevPolynomialT(n int64) (*Tensor[T], error) {
	if err := polyErrN[T](n, "shifted_chebyshev_polynomial_t"); err != nil {
		return nil, err
	}
	return record("ShiftedChebyshevPolynomialT", []*Tensor[T]{t},
		func() (*Tensor[T], error) { return shiftedChebForward(t, n, chebyshevT) },
		zeroGradOf[T])
}

// ShiftedChebyshevPolynomialT is the function form of (*Tensor[T]).ShiftedChebyshevPolynomialT.
func ShiftedChebyshevPolynomialT[T DType](t *Tensor[T], n int64) (*Tensor[T], error) {
	return t.ShiftedChebyshevPolynomialT(n)
}

// ShiftedChebyshevPolynomialU returns U_n(2t−1). Forward-only.
func (t *Tensor[T]) ShiftedChebyshevPolynomialU(n int64) (*Tensor[T], error) {
	if err := polyErrN[T](n, "shifted_chebyshev_polynomial_u"); err != nil {
		return nil, err
	}
	return record("ShiftedChebyshevPolynomialU", []*Tensor[T]{t},
		func() (*Tensor[T], error) { return shiftedChebForward(t, n, chebyshevU) },
		zeroGradOf[T])
}

// ShiftedChebyshevPolynomialU is the function form of (*Tensor[T]).ShiftedChebyshevPolynomialU.
func ShiftedChebyshevPolynomialU[T DType](t *Tensor[T], n int64) (*Tensor[T], error) {
	return t.ShiftedChebyshevPolynomialU(n)
}

// ShiftedChebyshevPolynomialV returns V_n(2t−1). Forward-only.
func (t *Tensor[T]) ShiftedChebyshevPolynomialV(n int64) (*Tensor[T], error) {
	if err := polyErrN[T](n, "shifted_chebyshev_polynomial_v"); err != nil {
		return nil, err
	}
	return record("ShiftedChebyshevPolynomialV", []*Tensor[T]{t},
		func() (*Tensor[T], error) { return shiftedChebForward(t, n, chebyshevV) },
		zeroGradOf[T])
}

// ShiftedChebyshevPolynomialV is the function form of (*Tensor[T]).ShiftedChebyshevPolynomialV.
func ShiftedChebyshevPolynomialV[T DType](t *Tensor[T], n int64) (*Tensor[T], error) {
	return t.ShiftedChebyshevPolynomialV(n)
}

// ShiftedChebyshevPolynomialW returns W_n(2t−1). Forward-only.
func (t *Tensor[T]) ShiftedChebyshevPolynomialW(n int64) (*Tensor[T], error) {
	if err := polyErrN[T](n, "shifted_chebyshev_polynomial_w"); err != nil {
		return nil, err
	}
	return record("ShiftedChebyshevPolynomialW", []*Tensor[T]{t},
		func() (*Tensor[T], error) { return shiftedChebForward(t, n, chebyshevW) },
		zeroGradOf[T])
}

// ShiftedChebyshevPolynomialW is the function form of (*Tensor[T]).ShiftedChebyshevPolynomialW.
func ShiftedChebyshevPolynomialW[T DType](t *Tensor[T], n int64) (*Tensor[T], error) {
	return t.ShiftedChebyshevPolynomialW(n)
}

// hermiteH evaluates the physicists' Hermite polynomial H_n(x) by forward
// recurrence H_{n+1} = 2x·H_n − 2n·H_{n−1}（与 torch 内核同款循环；大 n
// 自然溢出到 ±Inf，torch 同，见 hermite 200 阶探针）。
func hermiteH(n int64, x float64) float64 {
	h0, h1 := 1.0, 2*x
	if n == 0 {
		return h0
	}
	for i := int64(1); i < n; i++ {
		h0, h1 = h1, 2*x*h1-2*float64(i)*h0
	}
	return h1
}

// hermiteHe evaluates the probabilists' Hermite polynomial He_n(x):
// He_{n+1} = x·He_n − n·He_{n−1}, He_0 = 1, He_1 = x.
func hermiteHe(n int64, x float64) float64 {
	h0, h1 := 1.0, x
	if n == 0 {
		return h0
	}
	for i := int64(1); i < n; i++ {
		h0, h1 = h1, x*h1-float64(i)*h0
	}
	return h1
}

// laguerreL evaluates the Laguerre polynomial L_n(x):
// (n+1)L_{n+1} = (2n+1−x)L_n − n·L_{n−1}, L_0 = 1, L_1 = 1−x.
func laguerreL(n int64, x float64) float64 {
	l0, l1 := 1.0, 1-x
	if n == 0 {
		return l0
	}
	for i := int64(1); i < n; i++ {
		l0, l1 = l1, ((2*float64(i)+1-x)*l1-float64(i)*l0)/float64(i+1)
	}
	return l1
}

// legendreP evaluates the Legendre polynomial P_n(x):
// (n+1)P_{n+1} = (2n+1)x·P_n − n·P_{n−1}, P_0 = 1, P_1 = x.
func legendreP(n int64, x float64) float64 {
	p0, p1 := 1.0, x
	if n == 0 {
		return p0
	}
	for i := int64(1); i < n; i++ {
		p0, p1 = p1, ((2*float64(i)+1)*x*p1-float64(i)*p0)/float64(i+1)
	}
	return p1
}

// HermitePolynomialH returns H_n(t). Forward-only（torch 同）.
func (t *Tensor[T]) HermitePolynomialH(n int64) (*Tensor[T], error) {
	if err := polyErrN[T](n, "hermite_polynomial_h"); err != nil {
		return nil, err
	}
	return record("HermitePolynomialH", []*Tensor[T]{t},
		func() (*Tensor[T], error) { return polyForward(t, n, hermiteH) },
		zeroGradOf[T])
}

// HermitePolynomialH is the function form of (*Tensor[T]).HermitePolynomialH.
func HermitePolynomialH[T DType](t *Tensor[T], n int64) (*Tensor[T], error) {
	return t.HermitePolynomialH(n)
}

// HermitePolynomialHe returns He_n(t). Forward-only.
func (t *Tensor[T]) HermitePolynomialHe(n int64) (*Tensor[T], error) {
	if err := polyErrN[T](n, "hermite_polynomial_he"); err != nil {
		return nil, err
	}
	return record("HermitePolynomialHe", []*Tensor[T]{t},
		func() (*Tensor[T], error) { return polyForward(t, n, hermiteHe) },
		zeroGradOf[T])
}

// HermitePolynomialHe is the function form of (*Tensor[T]).HermitePolynomialHe.
func HermitePolynomialHe[T DType](t *Tensor[T], n int64) (*Tensor[T], error) {
	return t.HermitePolynomialHe(n)
}

// LaguerrePolynomialL returns L_n(t). Forward-only.
func (t *Tensor[T]) LaguerrePolynomialL(n int64) (*Tensor[T], error) {
	if err := polyErrN[T](n, "laguerre_polynomial_l"); err != nil {
		return nil, err
	}
	return record("LaguerrePolynomialL", []*Tensor[T]{t},
		func() (*Tensor[T], error) { return polyForward(t, n, laguerreL) },
		zeroGradOf[T])
}

// LaguerrePolynomialL is the function form of (*Tensor[T]).LaguerrePolynomialL.
func LaguerrePolynomialL[T DType](t *Tensor[T], n int64) (*Tensor[T], error) {
	return t.LaguerrePolynomialL(n)
}

// LegendrePolynomialP returns P_n(t). Forward-only.
func (t *Tensor[T]) LegendrePolynomialP(n int64) (*Tensor[T], error) {
	if err := polyErrN[T](n, "legendre_polynomial_p"); err != nil {
		return nil, err
	}
	return record("LegendrePolynomialP", []*Tensor[T]{t},
		func() (*Tensor[T], error) { return polyForward(t, n, legendreP) },
		zeroGradOf[T])
}

// LegendrePolynomialP is the function form of (*Tensor[T]).LegendrePolynomialP.
func LegendrePolynomialP[T DType](t *Tensor[T], n int64) (*Tensor[T], error) {
	return t.LegendrePolynomialP(n)
}

// k0Small is the Cephes K0 branch x ≤ 2: K0(x) = −ln(x/2)·I0(x) + chbevl(x²−2).
// k0Big is x > 2: K0(x) = e^{−x}·chbevl(8/x−2)/√x. 分域边界 2（Cephes）。
var k0A = [...]float64{
	1.37446543561352307156e-16, 4.25981614279661018399e-14,
	1.03496952576338420167e-11, 1.90451637722020886025e-9,
	2.53479107902614945675e-7, 2.28621210311945178607e-5,
	1.26461541144692592338e-3, 3.59799365153615016266e-2,
	3.44289899924628486886e-1, -5.35327393233902768720e-1,
}

// k0B is the Cephes asymptotic Chebyshev table (25 coefficients, reverse order).
var k0B = [...]float64{
	5.30043377268626276149e-18, -1.64758043015242134646e-17,
	5.21039150503902756861e-17, -1.67823109680541210385e-16,
	5.51205597852431940784e-16, -1.84859337734377901440e-15,
	6.34007647740507060557e-15, -2.22751332699166985548e-14,
	8.03289077536357521100e-14, -2.98009692317273043925e-13,
	1.14034058820847496303e-12, -4.51459788337394416547e-12,
	1.85594911495471785253e-11, -7.95748924447710747776e-11,
	3.57739728140030116597e-10, -1.69753450938905987466e-9,
	8.57403401741422608519e-9, -4.66048989768794782956e-8,
	2.76681363944501510342e-7, -1.83175552271911948767e-6,
	1.39498137188764993662e-5, -1.28495495816278026384e-4,
	1.56988388573005337491e-3, -3.14481013119645005427e-2,
	2.44030308206595545468e0,
}

// k1A is the Cephes K1 small-argument Chebyshev table (11 coefficients).
var k1A = [...]float64{
	-7.02386347938628759343e-18, -2.42744985051936593393e-15,
	-6.66690169419932900609e-13, -1.41148839263352776110e-10,
	-2.21338763073472585583e-8, -2.43340614156596823496e-6,
	-1.73028895751305206302e-4, -6.97572385963986435018e-3,
	-1.22611180822657148235e-1, -3.53155960776544875667e-1,
	1.52530022733894777053e0,
}

// k1B is the Cephes K1 asymptotic Chebyshev table (25 coefficients).
var k1B = [...]float64{
	-5.75674448366501715755e-18, 1.79405087314755922667e-17,
	-5.68946255844285935196e-17, 1.83809354436663880070e-16,
	-6.05704724837331885336e-16, 2.03870316562433424052e-15,
	-7.01983709041831346144e-15, 2.47715442448130437068e-14,
	-8.97670518232499435011e-14, 3.34841966607842919884e-13,
	-1.28917396095102890680e-12, 5.13963967348173025100e-12,
	-2.12996783842756842877e-11, 9.21831518760500529508e-11,
	-4.19035475934189648750e-10, 2.01504975519703286596e-9,
	-1.03457624656780970260e-8, 5.74108412545004946722e-8,
	-3.50196060308781257119e-7, 2.40648494783721712015e-6,
	-1.93619797416608296024e-5, 1.95215518471351631108e-4,
	-2.85781685962277938680e-3, 1.03923736576817238437e-1,
	2.72062619048444266945e0,
}

// fnK0 computes K0(x) for x > 0（Cephes 分域 [0,2]/(2,∞)，f64 精度 ~1e-16）。
func fnK0(x float64) float64 {
	switch {
	case math.IsNaN(x) || x < 0:
		return math.NaN()
	case x == 0:
		return math.Inf(1)
	}
	if x <= 2 {
		y := x*x - 2
		return chbevl[float64](y, k0A[:]) - math.Log(0.5*x)*fnI0[float64](x)
	}
	y := 8/x - 2
	return math.Exp(-x) * chbevl[float64](y, k0B[:]) / math.Sqrt(x)
}

// fnK0e computes e^x·K0(x)（stable scaled form, Cephes k0e）.
func fnK0e(x float64) float64 {
	switch {
	case math.IsNaN(x) || x < 0:
		return math.NaN()
	case x == 0:
		return math.Inf(1)
	}
	if x <= 2 {
		y := x*x - 2
		return (chbevl[float64](y, k0A[:]) - math.Log(0.5*x)*fnI0[float64](x)) * math.Exp(x)
	}
	return chbevl[float64](8/x-2, k0B[:]) / math.Sqrt(x)
}

// fnK1 computes K1(x) for x > 0（Cephes：x ≤ 2 用 ln(x/2)·I1(x) +
// chbevl(x²−2)/x，x > 2 渐近式）.
func fnK1(x float64) float64 {
	switch {
	case math.IsNaN(x) || x < 0:
		return math.NaN()
	case x == 0:
		return math.Inf(1)
	}
	if x <= 2 {
		y := x*x - 2
		return math.Log(0.5*x)*fnI1[float64](x) + chbevl[float64](y, k1A[:])/x
	}
	return math.Exp(-x) * chbevl[float64](8/x-2, k1B[:]) / math.Sqrt(x)
}

// fnK1e computes e^x·K1(x)（stable scaled form, Cephes k1e）.
func fnK1e(x float64) float64 {
	switch {
	case math.IsNaN(x) || x < 0:
		return math.NaN()
	case x == 0:
		return math.Inf(1)
	}
	if x <= 2 {
		y := x*x - 2
		return (math.Log(0.5*x)*fnI1[float64](x) + chbevl[float64](y, k1A[:])/x) * math.Exp(x)
	}
	return chbevl[float64](8/x-2, k1B[:]) / math.Sqrt(x)
}

// kDomainErr checks x > 0 for the K-Bessel family (torch: x ≤ 0 → K0 = +Inf
// at 0, NaN 负域由内核分支返回).
func kDomainErr(name string, v any) error {
	return fmt.Errorf("gotorch: %s only supports x > 0, got %v", name, v)
}

// BesselJ0 returns J0(t) = math.J0(t)（aten::special_bessel_j0）.
// Forward-only（torch 2.12.1 无 grad_fn；dJ0 = −J1 超出本批）.
func (t *Tensor[T]) BesselJ0() (*Tensor[T], error) {
	return record("BesselJ0", []*Tensor[T]{t},
		func() (*Tensor[T], error) { return unary(t, floatFn1[T](math.J0)) },
		zeroGradOf[T])
}

// BesselJ0 is the function form of (*Tensor[T]).BesselJ0.
func BesselJ0[T DType](t *Tensor[T]) (*Tensor[T], error) { return t.BesselJ0() }

// BesselJ1 returns J1(t) = math.J1(t). Forward-only.
func (t *Tensor[T]) BesselJ1() (*Tensor[T], error) {
	return record("BesselJ1", []*Tensor[T]{t},
		func() (*Tensor[T], error) { return unary(t, floatFn1[T](math.J1)) },
		zeroGradOf[T])
}

// BesselJ1 is the function form of (*Tensor[T]).BesselJ1.
func BesselJ1[T DType](t *Tensor[T]) (*Tensor[T], error) { return t.BesselJ1() }

// BesselY0 returns Y0(t) = math.Y0(t). Forward-only.
func (t *Tensor[T]) BesselY0() (*Tensor[T], error) {
	return record("BesselY0", []*Tensor[T]{t},
		func() (*Tensor[T], error) { return unary(t, floatFn1[T](math.Y0)) },
		zeroGradOf[T])
}

// BesselY0 is the function form of (*Tensor[T]).BesselY0.
func BesselY0[T DType](t *Tensor[T]) (*Tensor[T], error) { return t.BesselY0() }

// BesselY1 returns Y1(t) = math.Y1(t). Forward-only.
func (t *Tensor[T]) BesselY1() (*Tensor[T], error) {
	return record("BesselY1", []*Tensor[T]{t},
		func() (*Tensor[T], error) { return unary(t, floatFn1[T](math.Y1)) },
		zeroGradOf[T])
}

// BesselY1 is the function form of (*Tensor[T]).BesselY1.
func BesselY1[T DType](t *Tensor[T]) (*Tensor[T], error) { return t.BesselY1() }

// kbesselForward builds the shared forward for the K family: domain check
// x > 0（torch 语义：x=0 → +Inf 由内核返回，负域 NaN；gotorch 对负域报错
// 与 zeta/Logit 惯例一致）.
func kbesselForward[T DType](t *Tensor[T], name string, k func(float64) float64) (*Tensor[T], error) {
	out, err := unary(t, floatFn1[T](k))
	if err != nil {
		return nil, err
	}
	for v := range t.IterSeq() {
		switch x := any(v).(type) {
		case float32:
			if x < 0 {
				return nil, kDomainErr(name, x)
			}
		case float64:
			if x < 0 {
				return nil, kDomainErr(name, x)
			}
		}
	}
	return out, nil
}

// ModifiedBesselK0 returns K0(t)（aten::special_modified_bessel_k0）.
// Forward-only（torch 同；K0' = −K1）.
func (t *Tensor[T]) ModifiedBesselK0() (*Tensor[T], error) {
	return record("ModifiedBesselK0", []*Tensor[T]{t},
		func() (*Tensor[T], error) { return kbesselForward(t, "modified_bessel_k0", fnK0) },
		zeroGradOf[T])
}

// ModifiedBesselK0 is the function form of (*Tensor[T]).ModifiedBesselK0.
func ModifiedBesselK0[T DType](t *Tensor[T]) (*Tensor[T], error) { return t.ModifiedBesselK0() }

// ModifiedBesselK1 returns K1(t). Forward-only.
func (t *Tensor[T]) ModifiedBesselK1() (*Tensor[T], error) {
	return record("ModifiedBesselK1", []*Tensor[T]{t},
		func() (*Tensor[T], error) { return kbesselForward(t, "modified_bessel_k1", fnK1) },
		zeroGradOf[T])
}

// ModifiedBesselK1 is the function form of (*Tensor[T]).ModifiedBesselK1.
func ModifiedBesselK1[T DType](t *Tensor[T]) (*Tensor[T], error) { return t.ModifiedBesselK1() }

// ScaledModifiedBesselK0e returns e^t·K0(t)（aten::special_scaled_modified_bessel_k0）.
// Forward-only.
func (t *Tensor[T]) ScaledModifiedBesselK0e() (*Tensor[T], error) {
	return record("ScaledModifiedBesselK0e", []*Tensor[T]{t},
		func() (*Tensor[T], error) { return kbesselForward(t, "scaled_modified_bessel_k0", fnK0e) },
		zeroGradOf[T])
}

// ScaledModifiedBesselK0e is the function form of (*Tensor[T]).ScaledModifiedBesselK0e.
func ScaledModifiedBesselK0e[T DType](t *Tensor[T]) (*Tensor[T], error) {
	return t.ScaledModifiedBesselK0e()
}

// ScaledModifiedBesselK1e returns e^t·K1(t). Forward-only.
func (t *Tensor[T]) ScaledModifiedBesselK1e() (*Tensor[T], error) {
	return record("ScaledModifiedBesselK1e", []*Tensor[T]{t},
		func() (*Tensor[T], error) { return kbesselForward(t, "scaled_modified_bessel_k1", fnK1e) },
		zeroGradOf[T])
}

// ScaledModifiedBesselK1e is the function form of (*Tensor[T]).ScaledModifiedBesselK1e.
func ScaledModifiedBesselK1e[T DType](t *Tensor[T]) (*Tensor[T], error) {
	return t.ScaledModifiedBesselK1e()
}

// fnSphericalBesselJ0 computes j0(x) = sin(x)/x（x=0 → 1）.
func fnSphericalBesselJ0(x float64) float64 {
	if x == 0 {
		return 1
	}
	return math.Sin(x) / x
}

// SphericalBesselJ0 returns j0(t)（aten::special_spherical_bessel_j0）.
// Forward-only.
func (t *Tensor[T]) SphericalBesselJ0() (*Tensor[T], error) {
	return record("SphericalBesselJ0", []*Tensor[T]{t},
		func() (*Tensor[T], error) { return unary(t, floatFn1[T](fnSphericalBesselJ0)) },
		zeroGradOf[T])
}

// SphericalBesselJ0 is the function form of (*Tensor[T]).SphericalBesselJ0.
func SphericalBesselJ0[T DType](t *Tensor[T]) (*Tensor[T], error) { return t.SphericalBesselJ0() }

// Cephes airy 常量与系数（airy.c）：c1/c2 是 Ai/Bi 的 1/∛3 系数组合，
// sqpii = √π/√2…即 sqrt(2/π)。
const (
	airyC1    = 0.35502805388781723926
	airyC2    = 0.258819403792806798405
	airySqrt3 = 1.732050807568877293527
	airySqpii = 5.64189583547756286948e-1
	// airyMaxX guards exp overflow of the growing Bi（Cephes MAXAIRY）:
	// x 超过它 Ai/Ai' 归零、Bi/Bi' +Inf（torch 同：airy_ai(103.9+) = 0）。
	airyMaxX = 103.892
)

// airy asymptotic rational-approximation tables（airy.c，polevl 顺序）.
var (
	airyAN = [...]float64{
		3.46538101525629032477e-1, 1.20075952739645805542e1,
		7.62796053615234516538e1, 1.68089224934630576269e2,
		1.59756391350164413639e2, 7.05360906840444183113e1,
		1.40264691163389668864e1, 9.99999999999999995305e-1,
	}
	airyAD = [...]float64{
		5.67594532638770212846e-1, 1.47562562584847203173e1,
		8.45138970141474626562e1, 1.77318088145400459522e2,
		1.64234692871529701831e2, 7.14778400825575695274e1,
		1.40959135607834029598e1, 1.00000000000000000470e0,
	}
	airyAPN = [...]float64{
		6.13759184814035759225e-1, 1.47454670787755323881e1,
		8.20584123476060982430e1, 1.71184781360976385540e2,
		1.59317847137141783523e2, 6.99778599330103016170e1,
		1.39470856980481566958e1, 1.00000000000000000550e0,
	}
	airyAPD = [...]float64{
		3.34203677749736953049e-1, 1.11810297306158156705e1,
		7.11727352147859965283e1, 1.58778084372838313640e2,
		1.53206427475809220834e2, 6.86752304592780337944e1,
		1.38498634758259442477e1, 9.99999999999999994502e-1,
	}
	airyAFN = [...]float64{
		-1.31696323418331795333e-1, -6.26456544431912369773e-1,
		-6.93158036036933542233e-1, -2.79779981545119124951e-1,
		-4.91900132609500318020e-2, -4.06265923594885404393e-3,
		-1.59276496239262096340e-4, -2.77649108155232920844e-6,
		-1.67787698489114633780e-8,
	}
	airyAFD = [...]float64{
		1.33560420706553243746e1, 3.26825032795224613948e1,
		2.67367040941499554804e1, 9.18707402907259625840e0,
		1.47529146771666414581e0, 1.15687173795188044134e-1,
		4.40291641615211203805e-3, 7.54720348287414296618e-5,
		4.51850092970580378464e-7,
	}
	airyAGN = [...]float64{
		1.97339932091685679179e-2, 3.91103029615688277255e-1,
		1.06579897599595591108e0, 9.39169229816650230044e-1,
		3.51465656105547619242e-1, 6.33888919628925490927e-2,
		5.85804113048388458567e-3, 2.82851600836737019778e-4,
		6.98793669997260967291e-6, 8.11789239554389293311e-8,
		3.41551784765923618484e-10,
	}
	airyAGD = [...]float64{
		9.30892908077441974853e0, 1.98352928718312140417e1,
		1.55646628932864612953e1, 5.47686069422975497931e0,
		9.54293611618961883998e-1, 8.64580826352392193095e-2,
		4.12656523824222607191e-3, 1.01259085116509135510e-4,
		1.17166733214413521882e-6, 4.91834570062930015649e-9,
	}
	airyAPFN = [...]float64{
		1.85365624022535566142e-1, 8.86712188052584095637e-1,
		9.87391981747398547272e-1, 4.01241082318003734092e-1,
		7.10304926289631174579e-2, 5.90618657995661810071e-3,
		2.33051409401776799569e-4, 4.08718778289035454598e-6,
		2.48379932900442457853e-8,
	}
	airyAPFD = [...]float64{
		1.47345854687502542552e1, 3.75423933435489594466e1,
		3.14657751203046424330e1, 1.09969125207298778536e1,
		1.78885054766999417817e0, 1.41733275753662636873e-1,
		5.44066067017226003627e-3, 9.39421290654511171663e-5,
		5.65978713036027009243e-7,
	}
	airyAPGN = [...]float64{
		-3.55615429033082288335e-2, -6.37311518129435504426e-1,
		-1.70856738884312371053e0, -1.50221872117316635393e0,
		-5.63606665822102676611e-1, -1.02101031120216891789e-1,
		-9.48396695961445269093e-3, -4.60325307486780994357e-4,
		-1.14300836484517375919e-5, -1.33415518685547420648e-7,
		-5.63803833958893494476e-10,
	}
	airyAPGD = [...]float64{
		9.85865801696130355144e0, 2.16401867356585941885e1,
		1.73130776389749389525e1, 6.17872175280828766327e0,
		1.08848694396321495475e0, 9.95005543440888479402e-2,
		4.78468199683886610842e-3, 1.18159633322838625562e-4,
		1.37480673554219441465e-6, 5.79912514929147598821e-9,
	}
)

// polevl evaluates a degree-n polynomial (Cephes polevl, leading order).
func polevl(x float64, coef []float64) float64 {
	y := coef[0]
	for _, c := range coef[1:] {
		y = y*x + c
	}
	return y
}

// p1evl evaluates xⁿ + c₀xⁿ⁻¹ + … + cₙ₋₁ (Cephes p1evl: the leading
// coefficient 1 implicit).
func p1evl(x float64, coef []float64) float64 {
	ans := x + coef[0]
	for _, c := range coef[1:] {
		ans = ans*x + c
	}
	return ans
}

// airyAiParts computes Ai(x)（含反向用 Ai'，见 airyAiDeriv）；分域：
// |x| < 2.09（cbrt 9）幂级数、负大 x 渐近 sin/cos 混合、正大 x 渐近连分式。
// x > airyMaxX 时 Ai 归零（exp 溢出守门）。
func airyAiParts(x float64) (ai, aip float64) {
	if math.IsNaN(x) {
		return math.NaN(), math.NaN()
	}
	if x > airyMaxX {
		return 0, 0
	}
	if x < -2.09 {
		t := math.Sqrt(-x)
		zeta := -2 * x * t / 3
		t = math.Sqrt(t)
		k := airySqpii / t
		z := 1 / zeta
		zz := z * z
		uf := 1 + zz*polevl(zz, airyAFN[:])/p1evl(zz, airyAFD[:])
		ug := z * polevl(zz, airyAGN[:]) / p1evl(zz, airyAGD[:])
		theta := zeta + 0.25*math.Pi
		f, g := math.Sin(theta), math.Cos(theta)
		ai = k * (f*uf - g*ug)
		uf = 1 + zz*polevl(zz, airyAPFN[:])/p1evl(zz, airyAPFD[:])
		ug = z * polevl(zz, airyAPGN[:]) / p1evl(zz, airyAPGD[:])
		k = airySqpii * t
		aip = -k * (g*uf + f*ug)
		return ai, aip
	}
	if x >= 2.09 {
		t := math.Sqrt(x)
		zeta := 2 * x * t / 3
		g := math.Exp(zeta)
		t = math.Sqrt(t)
		k := 2 * t * g
		z := 1 / zeta
		f := polevl(z, airyAN[:]) / polevl(z, airyAD[:])
		ai = airySqpii * f / k
		k = -0.5 * airySqpii * t / g
		f = polevl(z, airyAPN[:]) / polevl(z, airyAPD[:])
		aip = f * k
		return ai, aip
	}
	// 幂级数（Cephes 收敛循环，MACHEP → f64 用 1e-17）。
	f, g := 1.0, x
	uf, ug := 1.0, x
	k := 1.0
	z := x * x * x
	for {
		uf *= z
		k++
		uf /= k
		ug *= z
		k++
		ug /= k
		uf /= k
		f += uf
		k++
		ug /= k
		g += ug
		if math.Abs(uf/f) <= 1e-17 {
			break
		}
	}
	ai = airyC1*f - airyC2*g
	k = 4
	uf = x * x / 2
	ug = z / 3
	f, g = uf, 1+ug
	uf /= 3
	for {
		uf *= z
		ug /= k
		k++
		ug *= z
		uf /= k
		f += uf
		k++
		ug /= k
		uf /= k
		g += ug
		k++
		if math.Abs(ug/g) <= 1e-17 {
			break
		}
	}
	aip = airyC1*f - airyC2*g
	return ai, aip
}

// AiryAi returns Ai(t)（aten::special_airy_ai）. Forward-only（torch 2.12.1
// 实测无 grad_fn）；导数 Ai' 内核已算（airyAiParts 第二返回值），留待后续批。
func (t *Tensor[T]) AiryAi() (*Tensor[T], error) {
	return record("AiryAi", []*Tensor[T]{t},
		func() (*Tensor[T], error) {
			return unary(t, floatFn1[T](func(x float64) float64 { ai, _ := airyAiParts(x); return ai }))
		},
		zeroGradOf[T])
}

// AiryAi is the function form of (*Tensor[T]).AiryAi.
func AiryAi[T DType](t *Tensor[T]) (*Tensor[T], error) { return t.AiryAi() }

// sqrt1Pi is 2/√π（erfcx 导数共用）.
const sqrt1Pi = 1.1283791670955125739

// fnErfcx computes e^{x²}·erfc(x). 小 |x|（x ≥ −10）直接 erfc·exp(x²)
// 短路（x² ≤ 100 无溢出风险，erfc 相对精度 f64）；x < −10 用恒等式
// erfcx(x) = 2e^{x²} − erfcx(−x)，负大 x 的直接路径会溢出（探针：
// erfcx(−27) 直接乘 = +Inf 错值，恒等式 −27 处也溢出 +Inf，torch 一致；
// 中间域 (−27,−10) 恒等式精确）。x → −∞ → +Inf（torch 同）。
func fnErfcx(x float64) float64 {
	if math.IsNaN(x) {
		return math.NaN()
	}
	// x ≥ 10：5 项连分式（Faddeeva/Johnson 形式 ispi·(x²(x²+4.5)+2) /
	// (x(x²(x²+5)+3.75))，x=27 精度 1.8e-14）；torch 在大正 x 用内部渐近
	//（erfcx(27)=0.020881…精确），直接 erfc·exp(x²) 在 x ≥ 27 溢出。
	if x >= 10 {
		return fnErfcxAsym(x)
	}
	if x >= -10 {
		return math.Erfc(x) * math.Exp(x*x)
	}
	// x < −10：恒等式 erfcx(x) = 2e^{x²} − erfcx(−x)（−x ≥ 10 走上分支）。
	// 2e^{x²} 项在 x ≤ −27 自然溢出 → +Inf（torch 探针 erfcx(−27..−100)
	// 全 +Inf，一致）；中间域 (−27,−10) 恒等式精确。
	return 2*math.Exp(x*x) - fnErfcxAsym(-x)
}

// fnErfcxAsym is the 5-term continued-fraction asymptote for large x > 0
// （Faddeeva/Johnson：ispi = 1/√π）.
func fnErfcxAsym(x float64) float64 {
	x2 := x * x
	return ((x2 * (x2 + 4.5)) + 2) / (math.SqrtPi * x * ((x2 * (x2 + 5)) + 3.75))
}

// Erfcx returns e^{t²}·erfc(t)（aten::special_erfcx）. 可微（torch 实测
// 建图）：erfcx' = 2x·erfcx − 2/√π（FD 验证）；x → −∞ 梯度 −Inf 由
// 2x·erfcx 溢出自然给出（torch 探针 erfcx'(−27) = −inf）.
func (t *Tensor[T]) Erfcx() (*Tensor[T], error) {
	return record("Erfcx", []*Tensor[T]{t},
		func() (*Tensor[T], error) { return unary(t, floatFn1[T](fnErfcx)) },
		func(g, _ *Tensor[T]) ([]*Tensor[T], error) {
			ga, err := unary(t, floatFn1[T](func(x float64) float64 {
				return 2*x*fnErfcx(x) - sqrt1Pi
			}))
			if err != nil {
				return nil, err
			}
			ga, err = binaryOp(nil, g, ga, arith[T]().mul)
			return []*Tensor[T]{ga}, err
		})
}

// Erfcx is the function form of (*Tensor[T]).Erfcx.
func Erfcx[T DType](t *Tensor[T]) (*Tensor[T], error) { return t.Erfcx() }

// fnNdtr computes Φ(x) = 0.5·(1 + erf(x/√2))（math.Erfc 路径在尾部更稳，
// 但 erf 路径 f64 精度已足够；torch 钉值 1e-16 级吻合）.
func fnNdtr(x float64) float64 {
	return 0.5 * (1 + math.Erf(x/math.Sqrt2))
}

// Ndtr returns Φ(t)（aten::special_ndtr）. 可微：ndtr' = 正态 PDF
// exp(−x²/2)/√(2π)（FD 验证）.
func (t *Tensor[T]) Ndtr() (*Tensor[T], error) {
	invSqrt2Pi := 1 / math.Sqrt(2*math.Pi)
	return record("Ndtr", []*Tensor[T]{t},
		func() (*Tensor[T], error) { return unary(t, floatFn1[T](fnNdtr)) },
		func(g, _ *Tensor[T]) ([]*Tensor[T], error) {
			ga, err := unary(t, floatFn1[T](func(x float64) float64 {
				return invSqrt2Pi * math.Exp(-0.5*x*x)
			}))
			if err != nil {
				return nil, err
			}
			ga, err = binaryOp(nil, g, ga, arith[T]().mul)
			return []*Tensor[T]{ga}, err
		})
}

// Ndtr is the function form of (*Tensor[T]).Ndtr.
func Ndtr[T DType](t *Tensor[T]) (*Tensor[T], error) { return t.Ndtr() }

// fnLogNdtr computes ln Φ(x) stably: x > −1 用 log(0.5(1+erf))；x ≤ −1
// 用 log(0.5) + log(erfc(−x/√2))（erfc 在大负 x 不下溢成 0 的域内精确；
// x < −40 erfc 下溢 → −Inf，torch 同）.
func fnLogNdtr(x float64) float64 {
	if x > -1 {
		return math.Log(0.5 * (1 + math.Erf(x/math.Sqrt2)))
	}
	return math.Log(0.5) + math.Log(math.Erfc(-x/math.Sqrt2))
}

// LogNdtr returns ln Φ(t)（aten::special_log_ndtr）. 可微（torch 实测建图）：
// d/dx = PDF/Φ = exp(−x²/2)/√(2π)/Φ(x)，x ≤ −1 支用渐近比
// （−x + ln(−x)/(…)…直接 PDF/CDF 算，erfc 域内未下溢时精确；x < −40 下溢
// 比为 Inf，torch 实测 x=−8 已 8.12 精确）.
func (t *Tensor[T]) LogNdtr() (*Tensor[T], error) {
	invSqrt2Pi := 1 / math.Sqrt(2*math.Pi)
	return record("LogNdtr", []*Tensor[T]{t},
		func() (*Tensor[T], error) { return unary(t, floatFn1[T](fnLogNdtr)) },
		func(g, _ *Tensor[T]) ([]*Tensor[T], error) {
			ga, err := unary(t, floatFn1[T](func(x float64) float64 {
				return invSqrt2Pi * math.Exp(-0.5*x*x) / fnNdtr(x)
			}))
			if err != nil {
				return nil, err
			}
			ga, err = binaryOp(nil, g, ga, arith[T]().mul)
			return []*Tensor[T]{ga}, err
		})
}

// LogNdtr is the function form of (*Tensor[T]).LogNdtr.
func LogNdtr[T DType](t *Tensor[T]) (*Tensor[T], error) { return t.LogNdtr() }

// gammaincSeries evaluates P(a,x) = e^{−x}x^a/Γ(a+1) · Σ…（x < a+1 级数域，
// Numerical Recipes gammp 系列；项递推 t ← t·x/(a+k)，收敛判据 |t| < eps·|s|）.
func gammaincSeries(a, x float64) float64 {
	sum := 1 / a
	del := sum
	for k := 1; k < 1000; k++ {
		del *= x / float64(a+float64(k))
		sum += del
		if math.Abs(del) < math.Abs(sum)*1e-16 {
			break
		}
	}
	return sum * math.Exp(-x+a*math.Log(x)-fnLgamma64(a))
}

// gammaincCF evaluates P(a,x) by the modified Lentz continued fraction
// （x ≥ a+1 级数域外，Numerical Recipes gcf：返回的是 Q = 1−P 的直接
// 连分式，此处取补得 P 保小 P 精度）.
func gammaincCF(a, x float64) float64 {
	tiny := 1e-300
	b := x + 1 - a
	c := 1 / tiny
	d := 1 / b
	h := d
	for i := 1; i < 1000; i++ {
		an := -float64(i) * (float64(i) - a)
		b += 2
		d = an*d + b
		if math.Abs(d) < tiny {
			d = tiny
		}
		c = b + an/c
		if math.Abs(c) < tiny {
			c = tiny
		}
		d = 1 / d
		del := d * c
		h *= del
		if math.Abs(del-1) < 1e-16 {
			break
		}
	}
	q := math.Exp(-x+a*math.Log(x)-fnLgamma64(a)) * h
	return 1 - q
}

// gammaincForward computes P(a,x)/Q(a,x) elementwise over broadcast(a, x)
// with the series/CF 分域（NR：x < a+1 级数，否则连分式）；域 a > 0、x ≥ 0
// （torch：a=0 → P=1/Q=0、a<0 → NaN、x<0 → NaN，见探针）.
func gammaincForward[T DType](at, xt *Tensor[T], complement bool) (*Tensor[T], error) {
	shape, err := broadcastShapes(at.Impl.Sizes, xt.Impl.Sizes)
	if err != nil {
		return nil, fmt.Errorf("%w: gammainc shapes %v vs %v", ErrShapeMismatch, at.Impl.Sizes, xt.Impl.Sizes)
	}
	ac := broadcastImpls(shape, at)
	xc := broadcastImpls(shape, xt)
	data := make([]T, product(shape))
	for i := range data {
		av := asFloat64(ac.Data[i])
		xv := asFloat64(xc.Data[i])
		var v float64
		switch {
		case math.IsNaN(av) || math.IsNaN(xv) || av < 0 || xv < 0:
			v = math.NaN()
		case av == 0:
			if complement {
				v = 0
			} else {
				v = 1
			}
		case xv == 0:
			if complement {
				v = 1
			} else {
				v = 0
			}
		default:
			if xv < av+1 {
				v = gammaincSeries(av, xv)
			} else {
				v = gammaincCF(av, xv)
			}
			if complement {
				v = 1 - v
			}
		}
		data[i] = fromFloat64[T](v)
	}
	return tensorFrom(data, shape)
}

// Gammainc returns the regularized lower incomplete gamma P(a, x)
// （aten::special_gammainc）. 可微（torch 2.12.1）：∂/∂x = e^{−x}x^{a−1}/Γ(a)
// （FD 验证）；∂/∂a torch 未实现（igamma: input derivative not implemented，
// 探针实测），a 侧置零并报告.
func (t *Tensor[T]) Gammainc(x *Tensor[T]) (*Tensor[T], error) {
	return record("Gammainc", []*Tensor[T]{t, x},
		func() (*Tensor[T], error) { return gammaincForward(t, x, false) },
		func(g, _ *Tensor[T]) ([]*Tensor[T], error) {
			gxa, err := gammaincGradX(t, x)
			if err != nil {
				return nil, err
			}
			gxb, err := binaryOp(nil, g, gxa, arith[T]().mul)
			if err != nil {
				return nil, err
			}
			zero, err := Zeros[T](t.Impl.Sizes...)
			if err != nil {
				return nil, err
			}
			return []*Tensor[T]{zero, gxb}, nil
		})
}

// gammaincGradX computes e^{−x}x^{a−1}/Γ(a) elementwise over broadcast(a, x).
func gammaincGradX[T DType](at, xt *Tensor[T]) (*Tensor[T], error) {
	shape, err := broadcastShapes(at.Impl.Sizes, xt.Impl.Sizes)
	if err != nil {
		return nil, err
	}
	ac := broadcastImpls(shape, at)
	xc := broadcastImpls(shape, xt)
	data := make([]T, product(shape))
	for i := range data {
		av, xv := asFloat64(ac.Data[i]), asFloat64(xc.Data[i])
		v := math.Exp(-xv + float64(av-1)*math.Log(xv) - fnLgamma64(av))
		data[i] = fromFloat64[T](v)
	}
	return tensorFrom(data, shape)
}

// Gammainc is the function form of (*Tensor[T]).Gammainc.
func Gammainc[T DType](t, x *Tensor[T]) (*Tensor[T], error) { return t.Gammainc(x) }

// Gammaincc returns Q(a, x) = 1 − P(a, x)（aten::special_gammaincc，同一
// 连分式直接算保尾部精度）. 可微 ∂/∂x = −e^{−x}x^{a−1}/Γ(a)；a 侧同 Gammainc.
func (t *Tensor[T]) Gammaincc(x *Tensor[T]) (*Tensor[T], error) {
	return record("Gammaincc", []*Tensor[T]{t, x},
		func() (*Tensor[T], error) { return gammaincForward(t, x, true) },
		func(g, _ *Tensor[T]) ([]*Tensor[T], error) {
			gxa, err := gammaincGradX(t, x)
			if err != nil {
				return nil, err
			}
			gxb, err := binaryOp(nil, g, gxa, arith[T]().mul)
			if err != nil {
				return nil, err
			}
			// ∂Q/∂x = −∂P/∂x.
			gxb, err = unary(gxb, floatFn1[T](func(v float64) float64 { return -v }))
			if err != nil {
				return nil, err
			}
			zero, err := Zeros[T](t.Impl.Sizes...)
			if err != nil {
				return nil, err
			}
			return []*Tensor[T]{zero, gxb}, nil
		})
}

// Gammaincc is the function form of (*Tensor[T]).Gammaincc.
func Gammaincc[T DType](t, x *Tensor[T]) (*Tensor[T], error) { return t.Gammaincc(x) }

// Gammaln returns ln Γ(t)（aten::special_gammaln）— the Lgamma thin
// wrapper（同内核、同反向 digamma，torch 2.12.1 GammalnBackward 实测同
// LgammaBackward）.
func (t *Tensor[T]) Gammaln() (*Tensor[T], error) {
	return record("Gammaln", []*Tensor[T]{t},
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

// Gammaln is the function form of (*Tensor[T]).Gammaln.
func Gammaln[T DType](t *Tensor[T]) (*Tensor[T], error) { return t.Gammaln() }

// fnXlogy computes x·ln(y)（y ≤ 0 时 torch：x=0 → ±Inf（0·ln0 域内走
// log 分支？探针 xlogy(0, −1) = 0、xlogy(−1.5, 0) = +Inf、xlogy(3, 0) = −Inf；
// 即 y=0 时值 = x·(−Inf) 带符号，0·(−Inf) 特判为 0；y<0 → NaN）.
func fnXlogy(x, y float64) float64 {
	switch {
	case x == 0:
		return 0
	case y < 0:
		return math.NaN()
	case y == 0:
		if x > 0 {
			return math.Inf(-1)
		}
		return math.Inf(1)
	}
	return x * math.Log(y)
}

// Xlogy returns x·log(y) elementwise（aten::special_xlogy）. 可微：
// ∂/∂x = ln y、∂/∂y = x/y（探针交叉验证；y ≤ 0 域内 torch 产出
// inf/NaN，梯度照公式自然传播）.
func (t *Tensor[T]) Xlogy(y *Tensor[T]) (*Tensor[T], error) {
	return record("Xlogy", []*Tensor[T]{t, y},
		func() (*Tensor[T], error) {
			shape, err := broadcastShapes(t.Impl.Sizes, y.Impl.Sizes)
			if err != nil {
				return nil, fmt.Errorf("%w: xlogy shapes %v vs %v", ErrShapeMismatch, t.Impl.Sizes, y.Impl.Sizes)
			}
			tc := broadcastImpls(shape, t)
			yc := broadcastImpls(shape, y)
			data := make([]T, product(shape))
			for i := range data {
				// broadcastIndex 使 0-dim 标量包装（XlogySSelf 等）也能广播
				// 读取；同形连续布局下偏移不变。
				data[i] = floatKernel2(tc.Data[broadcastIndex(tc, shape, i)], yc.Data[broadcastIndex(yc, shape, i)], fnXlogy)
			}
			return tensorFrom(data, shape)
		},
		func(g, _ *Tensor[T]) ([]*Tensor[T], error) {
			gt, err := unary(y, floatFn1[T](math.Log))
			if err != nil {
				return nil, err
			}
			gy, err := binaryOp(nil, t, y, arith[T]().div)
			if err != nil {
				return nil, err
			}
			ga, err := binaryOp(nil, g, gt, arith[T]().mul)
			if err != nil {
				return nil, err
			}
			gb, err := binaryOp(nil, g, gy, arith[T]().mul)
			if err != nil {
				return nil, err
			}
			return []*Tensor[T]{ga, gb}, nil
		})
}

// Xlogy is the function form of (*Tensor[T]).Xlogy.
func Xlogy[T DType](t, y *Tensor[T]) (*Tensor[T], error) { return t.Xlogy(y) }

// fnXlog1py computes x·ln(1+y)（x=0 → 0；y=−1 → x<0 → +Inf、x>0 → −Inf
// （torch 探针 xlog1py(−1.5, −1) → nan？重测：xlog1py(0,−1)=0，
// xlog1py(x,−1) = x·(−Inf) 带符号；y < −1 → NaN）.
func fnXlog1py(x, y float64) float64 {
	switch {
	case x == 0:
		return 0
	case y < -1:
		return math.NaN()
	case y == -1:
		if x > 0 {
			return math.Inf(-1)
		}
		return math.Inf(1)
	}
	return x * math.Log1p(y)
}

// Xlog1py returns x·log(1+y) elementwise（aten::special_xlog1py）. 可微：
// ∂/∂x = ln(1+y)、∂/∂y = x/(1+y)（FD 验证）.
func (t *Tensor[T]) Xlog1py(y *Tensor[T]) (*Tensor[T], error) {
	return record("Xlog1py", []*Tensor[T]{t, y},
		func() (*Tensor[T], error) {
			shape, err := broadcastShapes(t.Impl.Sizes, y.Impl.Sizes)
			if err != nil {
				return nil, fmt.Errorf("%w: xlog1py shapes %v vs %v", ErrShapeMismatch, t.Impl.Sizes, y.Impl.Sizes)
			}
			tc := broadcastImpls(shape, t)
			yc := broadcastImpls(shape, y)
			data := make([]T, product(shape))
			for i := range data {
				data[i] = floatKernel2(tc.Data[broadcastIndex(tc, shape, i)], yc.Data[broadcastIndex(yc, shape, i)], fnXlog1py)
			}
			return tensorFrom(data, shape)
		},
		func(g, _ *Tensor[T]) ([]*Tensor[T], error) {
			gt, err := unary(y, floatFn1[T](math.Log1p))
			if err != nil {
				return nil, err
			}
			den, err := unary(y, floatFn1[T](func(v float64) float64 { return 1 + v }))
			if err != nil {
				return nil, err
			}
			gy, err := binaryOp(nil, t, den, arith[T]().div)
			if err != nil {
				return nil, err
			}
			ga, err := binaryOp(nil, g, gt, arith[T]().mul)
			if err != nil {
				return nil, err
			}
			gb, err := binaryOp(nil, g, gy, arith[T]().mul)
			if err != nil {
				return nil, err
			}
			return []*Tensor[T]{ga, gb}, nil
		})
}

// Xlog1py is the function form of (*Tensor[T]).Xlog1py.
func Xlog1py[T DType](t, y *Tensor[T]) (*Tensor[T], error) { return t.Xlog1py(y) }

// Expit returns sigmoid(t) = 1/(1+e^{−t})（aten::special_expit）— thin
// wrapper over sigmoidStable with the same backward g·out·(1−out).
func (t *Tensor[T]) Expit() (*Tensor[T], error) {
	return record("Expit", []*Tensor[T]{t},
		func() (*Tensor[T], error) { return unary(t, floatFn1[T](sigmoidStable)) },
		func(g, out *Tensor[T]) ([]*Tensor[T], error) {
			ga, err := unary(out, func(v T) T {
				return floatKernel(v, func(s float64) float64 { return s * (1 - s) })
			})
			if err != nil {
				return nil, err
			}
			ga, err = binaryOp(nil, g, ga, arith[T]().mul)
			return []*Tensor[T]{ga}, err
		})
}

// Expit is the function form of (*Tensor[T]).Expit.
func Expit[T DType](t *Tensor[T]) (*Tensor[T], error) { return t.Expit() }

// polygammaN evaluates ψ⁽ⁿ⁾(x) for arbitrary n ≥ 0: n=0/1 复用 digamma/
// trigamma，n ≥ 2 走 polygammaK（special.go 递推+渐近，钉值验证 ~1e-13）.
func polygammaN(n int, x float64) float64 {
	switch {
	case n == 0:
		return digamma(x)
	case n == 1:
		return trigamma(x)
	default:
		return polygammaK(n, x)
	}
}

// PolygammaN returns ψ⁽ⁿ⁾(t) with tensor-valued degree n（broadcast over
// the common shape, n ≥ 0）. 可微：backward = ψ⁽ⁿ⁺¹⁾（torch 探针实测
// polygamma(5) 的梯度 = polygamma(6)；large n（≳100）级数收敛慢，注释按
// polygammaK 递推阈值 20 说明）.
func PolygammaN[T DType](n, t *Tensor[T]) (*Tensor[T], error) {
	shape, err := broadcastShapes(n.Impl.Sizes, t.Impl.Sizes)
	if err != nil {
		return nil, fmt.Errorf("%w: polygamma shapes %v vs %v", ErrShapeMismatch, n.Impl.Sizes, t.Impl.Sizes)
	}
	// n 必须非负整数（torch: n < 0 报 "polygamma about 0 not supported"）。
	for v := range n.IterSeq() {
		if ni := asFloat64(v); ni < 0 || ni != math.Trunc(ni) {
			return nil, fmt.Errorf("gotorch: polygamma: order %v not supported (want non-negative integer)", ni)
		}
	}
	nc := broadcastImpls(shape, n)
	tc := broadcastImpls(shape, t)
	data := make([]T, product(shape))
	for i := range data {
		ni := asFloat64(nc.Data[broadcastIndex(nc, shape, i)])
		xi := tc.Data[broadcastIndex(tc, shape, i)]
		data[i] = floatKernel(xi, func(x float64) float64 { return polygammaN(int(ni), x) })
	}
	nt, tf := n, t
	return record("PolygammaN", []*Tensor[T]{nt, tf},
		func() (*Tensor[T], error) { return tensorFrom(data, shape) },
		func(g, _ *Tensor[T]) ([]*Tensor[T], error) {
			// backward = ψ⁽ⁿ⁺¹⁾(x)，只对 x 回传；n 是整数量子，梯度置零。
			gn, err := Zeros[T](shape...)
			if err != nil {
				return nil, err
			}
			gx := make([]T, product(shape))
			for i := range gx {
				ni := asFloat64(nc.Data[broadcastIndex(nc, shape, i)])
				xi := tc.Data[broadcastIndex(tc, shape, i)]
				gx[i] = floatKernel(xi, func(x float64) float64 { return polygammaN(int(ni)+1, x) })
			}
			gxt, err := tensorFrom(gx, shape)
			if err != nil {
				return nil, err
			}
			gxm, err := binaryOp(nil, g, gxt, arith[T]().mul)
			return []*Tensor[T]{gn, gxm}, err
		})
}

// PolygammaNFn is the function form of PolygammaN[T](n, t).
func PolygammaNFn[T DType](n, t *Tensor[T]) (*Tensor[T], error) { return PolygammaN(n, t) }

// PolygammaScalar returns ψ⁽ⁿ⁾(t) with a scalar int degree（n ≥ 0），复用
// special.go 的 Polygamma 域语义但扩展到任意 n（≥4 走 polygammaK 渐近）.
func (t *Tensor[T]) PolygammaScalar(n int) (*Tensor[T], error) {
	if n < 0 {
		return nil, fmt.Errorf("gotorch: polygamma: order %d not supported (want >= 0)", n)
	}
	return record("PolygammaScalar", []*Tensor[T]{t},
		func() (*Tensor[T], error) {
			return unary(t, floatFn1[T](func(x float64) float64 { return polygammaN(n, x) }))
		},
		func(g, _ *Tensor[T]) ([]*Tensor[T], error) {
			ga, err := unary(t, floatFn1[T](func(x float64) float64 { return polygammaN(n+1, x) }))
			if err != nil {
				return nil, err
			}
			ga, err = binaryOp(nil, g, ga, arith[T]().mul)
			return []*Tensor[T]{ga}, err
		})
}

// PolygammaScalar is the function form of (*Tensor[T]).PolygammaScalar.
func PolygammaScalar[T DType](n int, t *Tensor[T]) (*Tensor[T], error) { return t.PolygammaScalar(n) }

// aten 探针（torch 2.12.1 schema）：xlogy.Scalar_Self(Scalar, Tensor)、
// xlogy.Scalar_Other(Tensor, Scalar)、xlogy_.Tensor、xlogy_.Scalar_Other；
// xlog1py 无任何 `_` schema（Python 也无 xlog1py_ 属性——探针钉），故仅
// Xlog1pySOther 有 in-place 的镜像？无——同样不提供。special_xlogy /
// special_xlog1py 与 aten::xlogy / xlog1py 同核（探针数值逐位一致），薄别名。

// XlogySSelf computes s·ln(y) with a scalar x (aten::xlogy.Scalar_Self)；
// 标量位非 leaf，梯度只到 y（∂/∂y = s/y，经 sumToShape 汇回）。
func XlogySSelf[T DType](s T, y *Tensor[T]) (*Tensor[T], error) {
	return scalarTensor(s).Xlogy(y)
}

// XlogySSelf is the method form of XlogySSelf (receiver = y).
func (y *Tensor[T]) XlogySSelf(s T) (*Tensor[T], error) { return XlogySSelf(s, y) }

// XlogySOther computes x·ln(s) with a scalar y (aten::xlogy.Scalar_Other)；
// 梯度只到 x（∂/∂x = ln s）。
func XlogySOther[T DType](x *Tensor[T], s T) (*Tensor[T], error) {
	return x.Xlogy(scalarTensor(s))
}

// XlogySOther is the method form of XlogySOther.
func (x *Tensor[T]) XlogySOther(s T) (*Tensor[T], error) { return XlogySOther(x, s) }

// XlogyInplace writes x·ln(y) into x in place (aten::xlogy_.Tensor)。
// torch xlogy_ 域规则同 out-of-place（y≤0 的 inf/NaN 照写；int 报
// result type Float can't be cast —— 本仓库 int64 沿用 floatKernel 落 0，
// 记录的 divergence）；梯度守卫照 inplace_ops.go（图安全拒绝）。
func XlogyInplace[T DType](x, y *Tensor[T]) (*Tensor[T], error) {
	if err := inplaceGuard("xlogy_", x); err != nil {
		return nil, err
	}
	out, err := x.Xlogy(y)
	if err != nil {
		return nil, err
	}
	if !shapeEq(out.Impl.Sizes, x.Impl.Sizes) {
		return nil, fmt.Errorf("%w: xlogy_: output with shape %v doesn't match the broadcast shape %v", ErrShapeMismatch, x.Impl.Sizes, out.Impl.Sizes)
	}
	inplaceCopy(x, out)
	return x, nil
}

// XlogyInplace is the method form of XlogyInplace.
func (x *Tensor[T]) XlogyInplace(y *Tensor[T]) (*Tensor[T], error) { return XlogyInplace(x, y) }

// XlogySOtherInplace writes x·ln(s) into x in place
// (aten::xlogy_.Scalar_Other).
func XlogySOtherInplace[T DType](x *Tensor[T], s T) (*Tensor[T], error) {
	return XlogyInplace(x, scalarTensor(s))
}

// XlogySOtherInplace is the method form of XlogySOtherInplace.
func (x *Tensor[T]) XlogySOtherInplace(s T) (*Tensor[T], error) { return XlogySOtherInplace(x, s) }

// SpecialXlogy is torch.special.xlogy — the aten::special_xlogy thin alias
// of Xlogy (探针：与 torch.xlogy 逐位一致).
func (t *Tensor[T]) SpecialXlogy(y *Tensor[T]) (*Tensor[T], error) { return t.Xlogy(y) }

// SpecialXlogy is the function form of (*Tensor[T]).SpecialXlogy.
func SpecialXlogy[T DType](t, y *Tensor[T]) (*Tensor[T], error) { return t.Xlogy(y) }

// SpecialXlog1py is torch.special.xlog1py — the aten::special_xlog1py thin
// alias of Xlog1py (探针：与 torch.xlog1py 逐位一致).
func (t *Tensor[T]) SpecialXlog1py(y *Tensor[T]) (*Tensor[T], error) { return t.Xlog1py(y) }

// SpecialXlog1py is the function form of (*Tensor[T]).SpecialXlog1py.
func SpecialXlog1py[T DType](t, y *Tensor[T]) (*Tensor[T], error) { return t.Xlog1py(y) }

// LogSigmoid returns log(1/(1+e^{−t})) = −softplus(−t) elementwise
// (aten::log_sigmoid，nn.functional.logsigmoid 内核)。数值稳定实现：
// x ≥ 0 用 −log1p(e^{−x})（大 x 不溢出，钉值 800 → −0.0/2e-9 尾差与
// torch 一致）；x < 0 用 x − log1p(e^{x})。可微（derivatives.yaml
// log_sigmoid）：backward = g·σ(−x) = g/(1+e^{x})，FD 验证。int64 按
// floatKernel 惯例落 0。log_sigmoid_forward 是 aten 内部重载（外部
// API 不可达）→ N/A。
func (t *Tensor[T]) LogSigmoid() (*Tensor[T], error) {
	return record("LogSigmoid", []*Tensor[T]{t},
		func() (*Tensor[T], error) {
			return unary(t, func(v T) T {
				return floatKernel(v, func(x float64) float64 {
					if x < 0 {
						return x - math.Log1p(math.Exp(x))
					}
					return -math.Log1p(math.Exp(-x))
				})
			})
		},
		func(g, _ *Tensor[T]) ([]*Tensor[T], error) {
			ga, err := unary(t, func(v T) T {
				return floatKernel(v, func(x float64) float64 { return 1 / (1 + math.Exp(x)) })
			})
			if err != nil {
				return nil, err
			}
			ga, err = binaryOp(nil, g, ga, arith[T]().mul)
			return []*Tensor[T]{ga}, err
		})
}

// LogSigmoid is the function form of (*Tensor[T]).LogSigmoid.
func LogSigmoid[T DType](t *Tensor[T]) (*Tensor[T], error) { return t.LogSigmoid() }

// LogitInplace writes log(t/(1−t)) into t in place (aten::logit_,
// Tensor.logit()；eps=None 形态)。域规则沿 torch：出域 (0,1) 写 NaN
// （torch logit_ 实测不报错写 NaN——与 special_logit 的硬报错不同，
// 探针钉）；梯度守卫照 inplace_ops.go 惯例（图安全拒绝）。
func LogitInplace[T DType](t *Tensor[T]) (*Tensor[T], error) {
	if err := inplaceGuard("logit_", t); err != nil {
		return nil, err
	}
	data := make([]T, t.Impl.Numel)
	i := 0
	for v := range t.IterSeq() {
		data[i] = floatKernel(v, func(x float64) float64 {
			if x <= 0 || x >= 1 || math.IsNaN(x) {
				return math.NaN()
			}
			return math.Log(x / (1 - x))
		})
		i++
	}
	for j := range data {
		t.WriteFlat(j, data[j])
	}
	return t, nil
}

// LogitInplace is the method form of LogitInplace.
func (t *Tensor[T]) LogitInplace() (*Tensor[T], error) { return LogitInplace(t) }

// LogitS returns logit(t) with eps clamping (aten::logit.Scalar / Tensor.logit
// eps 形态)：x < eps → eps，x > 1−eps → 1−eps，其余原样（torch 钉语义，
// 含 eps>0.5 退化分支：x<eps → eps 否则 1−eps；eps=0 时域外饱和 ±Inf，
// eps=None 才 NaN）。可微：backward = g/(x'·(1−x'))，x' 为钳制后值（torch
// 钉 eps=.1 梯度 [0,4,0]）。若已有 LogitEps 形态则可并入——本仓库此前只有
// Logit（无 eps）。
func (t *Tensor[T]) LogitS(eps float64) (*Tensor[T], error) {
	clamped := make([]T, t.Impl.Numel)
	i := 0
	for v := range t.IterSeq() {
		clamped[i] = floatKernel(v, func(x float64) float64 {
			if x < eps {
				return eps
			}
			if x > 1-eps {
				return 1 - eps
			}
			return x
		})
		i++
	}
	cl, err := tensorFrom(clamped, t.Impl.Sizes)
	if err != nil {
		return nil, err
	}
	return record("LogitS", []*Tensor[T]{t},
		func() (*Tensor[T], error) {
			return unary(t, func(v T) T {
				return floatKernel(v, func(x float64) float64 {
					c := x
					if c < eps {
						c = eps
					} else if c > 1-eps {
						c = 1 - eps
					}
					return math.Log(c / (1 - c))
				})
			})
		},
		func(g, _ *Tensor[T]) ([]*Tensor[T], error) {
			ga, err := unary(cl, func(v T) T {
				return floatKernel(v, func(c float64) float64 { return 1 / (c * (1 - c)) })
			})
			if err != nil {
				return nil, err
			}
			ga, err = binaryOp(nil, g, ga, arith[T]().mul)
			return []*Tensor[T]{ga}, err
		})
}

// LogitS is the function form of (*Tensor[T]).LogitS.
func LogitS[T DType](t *Tensor[T], eps float64) (*Tensor[T], error) { return t.LogitS(eps) }

// MvLgamma returns the multivariate log-gamma ln Γ_p(t) elementwise with
// dimension p (aten::mvlgamma / torch mvlgamma)：torch 实测 mvlgamma 与
// torch.special.multigammaln 逐位一致（p=1..5 探针钉），均为逐元素内核
// p(p−1)/4·lnπ + Σ lnΓ(x−j/2)。因此 MvLgamma 是 MulGamma 薄壳——p 上限
// 差异：aten mvlgamma 只要求 p ≥ 1（无 ≤5；p=6..10 钉值非错误），MulGamma
// 沿 multigammaln 的 1..5 域检查。MvLgamma 走 mvlgamma 语义：p < 1 报错
// （torch "p has to be greater than or equal to 1"），上限放开。域规则：
// torch 实测无 a ≤ (p−1)/2 硬错误——lnΓ 极点自然传播 +Inf（钉值）。
// 可微：backward = Σ digamma(x−j/2)（MulGamma 同）。
func (t *Tensor[T]) MvLgamma(p int) (*Tensor[T], error) {
	if p < 1 {
		return nil, fmt.Errorf("gotorch: mvlgamma: p has to be greater than or equal to 1, got %d", p)
	}
	return t.MulGammaUnbounded(p)
}

// MvLgamma is the function form of (*Tensor[T]).MvLgamma.
func MvLgamma[T DType](t *Tensor[T], p int) (*Tensor[T], error) { return t.MvLgamma(p) }

// MulGammaUnbounded is MulGamma without the p ≤ 5 domain check (the
// mvlgamma-flavored kernel shared by both entry points).
func (t *Tensor[T]) MulGammaUnbounded(p int) (*Tensor[T], error) {
	return record("MulGamma", []*Tensor[T]{t},
		func() (*Tensor[T], error) {
			return unary(t, func(v T) T {
				return floatKernel(v, func(x float64) float64 {
					s := float64(p) * (float64(p) - 1) / 4 * math.Log(math.Pi)
					for j := range p {
						s += fnLgamma64(x - float64(j)/2)
					}
					return s
				})
			})
		},
		func(g, _ *Tensor[T]) ([]*Tensor[T], error) {
			ga, err := unary(t, func(v T) T {
				return floatKernel(v, func(x float64) float64 {
					s := 0.0
					for j := range p {
						s += digamma(x - float64(j)/2)
					}
					return s
				})
			})
			if err != nil {
				return nil, err
			}
			ga, err = binaryOp(nil, g, ga, arith[T]().mul)
			return []*Tensor[T]{ga}, err
		})
}

// --- Igamma / Igammac（aten::igamma/igammac = special_gammainc(c) 薄壳） ---

// Igamma returns the regularized lower incomplete gamma P(a,x)
// (aten::igamma). special_more.go 的 Gammainc 同内核（纯 Go 连分式/级数），
// 梯度语义透传（∂/∂x 有限、∂/∂a 零——torch 对 a 侧未实现）。探针钉值
// igamma([0.5,2],[1,3]) = [0.8427, 0.8009]。
func Igamma[T DType](t, x *Tensor[T]) (*Tensor[T], error) { return t.Gammainc(x) }

// Igammac returns the regularized upper incomplete gamma Q(a,x)
// (aten::igammac). 同 Gammaincc 薄壳（探针 igammac = 1 − igamma）。
func Igammac[T DType](t, x *Tensor[T]) (*Tensor[T], error) { return t.Gammaincc(x) }
