package gotorch

import "math"

// Batch-10 activation completion plus the error functions. All are f32/f64
// differentiable with closed-form backward (formulas per
// torch/nn/functional.py). Go has no default arguments, so the scalar
// parameters torch defaults (negative_slope, alpha, min_val/max_val) are
// explicit here.

// siluKernel is x·σ(x).
func siluKernel(x float64) float64 { return x * sigmoidStable(x) }

// SiLU returns x·σ(x) elementwise (aten::silu). Backward:
// g·σ(x)·(1 + x·(1−σ(x))).
func (t *Tensor[T]) SiLU() (*Tensor[T], error) {
	return record("SiLU", []*Tensor[T]{t},
		func() (*Tensor[T], error) { return unary(t, floatFn1[T](siluKernel)) },
		func(g, _ *Tensor[T]) ([]*Tensor[T], error) {
			ga, err := binaryOp(nil, g, t, func(gv, x T) T {
				return floatKernel2(gv, x, func(gf, xf float64) float64 {
					s := sigmoidStable(xf)
					return gf * s * (1 + xf*(1-s))
				})
			})
			return []*Tensor[T]{ga}, err
		})
}

// softplusStable computes log(1+exp(x)) without overflow (switches to x above
// the threshold 20, the aten softplus convention used by Softplus).
func softplusStable(x float64) float64 {
	if x > 20 {
		return x
	}
	return math.Log1p(math.Exp(x))
}

// Mish returns x·tanh(softplus(x)) elementwise (aten::mish). Backward is the
// analytic closed form: g·(tanh(sp) + x·σ(x)·(1−tanh²(sp))).
func (t *Tensor[T]) Mish() (*Tensor[T], error) {
	return record("Mish", []*Tensor[T]{t},
		func() (*Tensor[T], error) {
			return unary(t, floatFn1[T](func(x float64) float64 { return x * math.Tanh(softplusStable(x)) }))
		},
		func(g, _ *Tensor[T]) ([]*Tensor[T], error) {
			ga, err := binaryOp(nil, g, t, func(gv, x T) T {
				return floatKernel2(gv, x, func(gf, xf float64) float64 {
					th := math.Tanh(softplusStable(xf))
					return gf * (th + xf*sigmoidStable(xf)*(1-th*th))
				})
			})
			return []*Tensor[T]{ga}, err
		})
}

// Hardswish returns x·clamp(x+3,0,6)/6 elementwise (aten::hardswish).
// Backward is piecewise: 0 below −3, x/3+1/2 in the band, 1 above 3 (torch
// boundaries: x<−3 → 0, x≤3 → band, else 1).
func (t *Tensor[T]) Hardswish() (*Tensor[T], error) {
	return record("Hardswish", []*Tensor[T]{t},
		func() (*Tensor[T], error) {
			return unary(t, floatFn1[T](func(x float64) float64 {
				c := min(max(x+3, 0), 6)
				return x * c / 6
			}))
		},
		func(g, _ *Tensor[T]) ([]*Tensor[T], error) {
			ga, err := binaryOp(nil, g, t, func(gv, x T) T {
				return floatKernel2(gv, x, func(gf, xf float64) float64 {
					switch {
					case xf < -3:
						return 0
					case xf <= 3:
						return gf * (xf/3 + 0.5)
					default:
						return gf
					}
				})
			})
			return []*Tensor[T]{ga}, err
		})
}

// Hardtanh clamps elements to [minVal, maxVal] (aten::hardtanh; torch
// defaults are −1 and 1). Backward passes grad inside the closed interval,
// zero outside — the Clamp mask.
func (t *Tensor[T]) Hardtanh(minVal, maxVal T) (*Tensor[T], error) {
	return record("Hardtanh", []*Tensor[T]{t},
		func() (*Tensor[T], error) {
			return unary(t, func(v T) T {
				switch {
				case gtAny(any(minVal), any(v)):
					return minVal
				case gtAny(any(v), any(maxVal)):
					return maxVal
				default:
					return v
				}
			})
		},
		func(g, _ *Tensor[T]) ([]*Tensor[T], error) {
			ga, err := binaryOp(nil, g, t, func(gv, x T) T {
				if gtAny(any(minVal), any(x)) || gtAny(any(x), any(maxVal)) {
					return zeroTyped[T]()
				}
				return gv
			})
			return []*Tensor[T]{ga}, err
		})
}

// LeakyReLU returns x for x ≥ 0 and negativeSlope·x otherwise
// (aten::leaky_relu; torch default slope 0.01). Backward follows the same
// split.
func (t *Tensor[T]) LeakyReLU(negativeSlope T) (*Tensor[T], error) {
	slope := asFloat64(negativeSlope)
	return record("LeakyReLU", []*Tensor[T]{t},
		func() (*Tensor[T], error) {
			return unary(t, func(v T) T {
				if gtAny(any(zeroTyped[T]()), any(v)) {
					return scaleFloat(v, slope)
				}
				return v
			})
		},
		func(g, _ *Tensor[T]) ([]*Tensor[T], error) {
			ga, err := binaryOp(nil, g, t, func(gv, x T) T {
				if gtAny(any(zeroTyped[T]()), any(x)) {
					return scaleFloat(gv, slope)
				}
				return gv
			})
			return []*Tensor[T]{ga}, err
		})
}

// ELU returns x for x > 0 and alpha·(eˣ−1) otherwise (aten::elu; torch
// default alpha 1). Backward: x>0 → g, else g·out + alpha·g.
func (t *Tensor[T]) ELU(alpha T) (*Tensor[T], error) {
	a := asFloat64(alpha)
	return record("ELU", []*Tensor[T]{t},
		func() (*Tensor[T], error) {
			return unary(t, floatFn1[T](func(x float64) float64 {
				if x > 0 {
					return x
				}
				return a * math.Expm1(x)
			}))
		},
		func(g, _ *Tensor[T]) ([]*Tensor[T], error) {
			ga, err := binaryOp(nil, g, t, func(gv, x T) T {
				return floatKernel2(gv, x, func(gf, xf float64) float64 {
					if xf > 0 {
						return gf
					}
					// g·out + alpha·g with out = alpha·(eˣ−1).
					return gf * (a*math.Expm1(xf) + a)
				})
			})
			return []*Tensor[T]{ga}, err
		})
}

// Softsign returns x/(1+|x|) elementwise (aten::softsign). Backward:
// g/(1+|x|)².
func (t *Tensor[T]) Softsign() (*Tensor[T], error) {
	return record("Softsign", []*Tensor[T]{t},
		func() (*Tensor[T], error) {
			return unary(t, floatFn1[T](func(x float64) float64 { return x / (1 + math.Abs(x)) }))
		},
		func(g, _ *Tensor[T]) ([]*Tensor[T], error) {
			ga, err := binaryOp(nil, g, t, func(gv, x T) T {
				return floatKernel2(gv, x, func(gf, xf float64) float64 {
					d := 1 + math.Abs(xf)
					return gf / (d * d)
				})
			})
			return []*Tensor[T]{ga}, err
		})
}

// erfDeriv is d/dx erf(x) = 2/√π·e^{−x²}.
func erfDeriv(x float64) float64 { return 2 / math.SqrtPi * math.Exp(-x*x) }

// Erf returns the error function elementwise (aten::erf, math.Erf). Backward:
// g·2/√π·e^{−x²}.
func (t *Tensor[T]) Erf() (*Tensor[T], error) {
	return record("Erf", []*Tensor[T]{t},
		func() (*Tensor[T], error) { return unary(t, floatFn1[T](math.Erf)) },
		func(g, _ *Tensor[T]) ([]*Tensor[T], error) {
			ga, err := binaryOp(nil, g, t, func(gv, x T) T {
				return floatKernel2(gv, x, func(gf, xf float64) float64 { return gf * erfDeriv(xf) })
			})
			return []*Tensor[T]{ga}, err
		})
}

// Erfc returns the complementary error function elementwise (aten::erfc,
// math.Erfc). Backward is the negated erf derivative.
func (t *Tensor[T]) Erfc() (*Tensor[T], error) {
	return record("Erfc", []*Tensor[T]{t},
		func() (*Tensor[T], error) { return unary(t, floatFn1[T](math.Erfc)) },
		func(g, _ *Tensor[T]) ([]*Tensor[T], error) {
			ga, err := binaryOp(nil, g, t, func(gv, x T) T {
				return floatKernel2(gv, x, func(gf, xf float64) float64 { return -gf * erfDeriv(xf) })
			})
			return []*Tensor[T]{ga}, err
		})
}
