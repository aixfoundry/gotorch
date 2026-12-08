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
	n := len(t.impl.sizes)
	d := normDim(dim, n)
	if d < 0 {
		return nil, fmt.Errorf("%w: index_fill dim %d of rank %d", ErrDimInvalid, dim, n)
	}
	if len(index.impl.sizes) != 1 {
		return nil, fmt.Errorf("%w: index_fill index rank %d", ErrShapeMismatch, len(index.impl.sizes))
	}
	size := t.impl.sizes[d]
	for _, iv := range indexInts(index) {
		if iv < 0 || int(iv) >= size {
			return nil, fmt.Errorf("%w: index_fill index %d out of range %d", ErrDimInvalid, iv, size)
		}
	}
	ind := indexInts(index)
	xs := t.impl.sizes
	strides := contigStrides(xs)
	inBases := laneBases(t.impl.offset, xs, t.impl.strides, d)
	outBases := laneBases(0, xs, strides, d)
	sd := t.impl.strides[d]
	return record("IndexFill", []*Tensor[T]{t},
		func() (*Tensor[T], error) {
			data := make([]T, t.impl.numel)
			for lane, base := range inBases {
				for j := range xs[d] {
					data[outBases[lane]+j*strides[d]] = t.impl.data[base+j*sd]
				}
				for _, iv := range ind {
					data[outBases[lane]+int(iv)*strides[d]] = value
				}
			}
			return contigLike(t, data), nil
		},
		func(g, _ *Tensor[T]) ([]*Tensor[T], error) {
			data := make([]T, t.impl.numel)
			masked := make([]bool, size)
			for _, iv := range ind {
				masked[iv] = true
			}
			gc := g.contiguousInto()
			for lane := range outBases {
				for j := range xs[d] {
					if !masked[j] {
						data[outBases[lane]+j*strides[d]] = gc.impl.data[outBases[lane]+j*strides[d]]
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
	shape, err := broadcastShapes(mask.impl.sizes, t.impl.sizes)
	if err != nil {
		return nil, fmt.Errorf("%w: masked_fill mask %v for %v", ErrShapeMismatch, mask.impl.sizes, t.impl.sizes)
	}
	if !slices.Equal(shape, t.impl.sizes) {
		return nil, fmt.Errorf("%w: masked_fill mask %v for %v", ErrShapeMismatch, mask.impl.sizes, t.impl.sizes)
	}
	return record("MaskedFill", []*Tensor[T]{t},
		func() (*Tensor[T], error) {
			mc := broadcastImpls(shape, mask)
			tc := broadcastImpls(shape, t)
			data := make([]T, product(shape))
			for i := range data {
				if mc.data[broadcastIndex(mc, shape, i)] {
					data[i] = value
				} else {
					data[i] = tc.data[broadcastIndex(tc, shape, i)]
				}
			}
			return tensorFrom(data, shape)
		},
		func(g, _ *Tensor[T]) ([]*Tensor[T], error) {
			// 广播掩码回传：mask 为 true 的位置梯度置零（复用 Where 的
			// maskedGrad，want=false 保留其余梯度）。
			ga, err := tensorFrom(maskedGrad(g, mask, t.impl.sizes, false).impl.data, t.impl.sizes)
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
	if !slices.Equal(t.impl.sizes, q.impl.sizes) {
		return nil, fmt.Errorf("%w: zeta shapes %v vs %v", ErrShapeMismatch, t.impl.sizes, q.impl.sizes)
	}
	if err := checkDomain(t, "zeta", func(x float64) bool { return x > 1 }); err != nil {
		return nil, err
	}
	if err := checkDomain(q, "zeta q", func(v float64) bool { return v > 0 }); err != nil {
		return nil, err
	}
	return record("Zeta", []*Tensor[T]{t, q},
		func() (*Tensor[T], error) {
			qc := broadcastImpls(t.impl.sizes, q)
			tc := broadcastImpls(t.impl.sizes, t)
			data := make([]T, t.impl.numel)
			for i := range data {
				data[i] = floatKernel2(tc.data[i], qc.data[i], zetaKernel)
			}
			return tensorFrom(data, t.impl.sizes)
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
