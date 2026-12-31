package gotorch

import (
	"fmt"
	"math"
	"slices"
)

// Tanh returns the hyperbolic tangent elementwise (aten::tanh).
// Backward: grad*(1 - out²).
func (t *Tensor[T]) Tanh() (*Tensor[T], error) {
	if GPUHook != nil && GPUHook.Unary != nil {
		if out, handled, err := gpuDispatchNamed1(t, "tanh", GPUHook.Unary); handled {
			return out, err
		}
	}
	return record("Tanh", []*Tensor[T]{t},
		func() (*Tensor[T], error) { return unary(t, func(v T) T { return floatKernel(v, math.Tanh) }) },
		func(g, out *Tensor[T]) ([]*Tensor[T], error) {
			if graphingBackward() {
				sq, err := out.Mul(out)
				if err != nil {
					return nil, err
				}
				om, err := sq.RsubS(oneTyped[T]())
				if err != nil {
					return nil, err
				}
				ga, err := g.Mul(om)
				return []*Tensor[T]{ga}, err
			}
			sq, err := binaryOp(nil, out, out, arith[T]().mul)
			if err != nil {
				return nil, err
			}
			oneMinus, err := unary(sq, func(v T) T { return arith[T]().sub(oneTyped[T](), v) })
			if err != nil {
				return nil, err
			}
			ga, err := binaryOp(nil, g, oneMinus, arith[T]().mul)
			return []*Tensor[T]{ga}, err
		})
}

// Tanh is the function form of (*Tensor[T]).Tanh.
func Tanh[T DType](t *Tensor[T]) (*Tensor[T], error) { return t.Tanh() }

// GELU returns the exact (erf) Gaussian error linear unit elementwise:
// 0.5*x*(1+erf(x/√2)) (aten::gelu). Backward is the closed-form derivative.
func (t *Tensor[T]) GELU() (*Tensor[T], error) {
	if GPUHook != nil && GPUHook.Unary != nil {
		if out, handled, err := gpuDispatchNamed1(t, "gelu", GPUHook.Unary); handled {
			return out, err
		}
	}
	return record("GELU", []*Tensor[T]{t},
		func() (*Tensor[T], error) { return unary(t, geluF[T]) },
		func(g, _ *Tensor[T]) ([]*Tensor[T], error) {
			if graphingBackward() {
				// ga = g·geluGrad(x)：geluGrad 含 erf，无法用现有 recorded
				// 基元精确分解——落 Custom 节点 GeluGradF（前向 = fused
				// geluGrad 内核；backward = pdf·(2−x²) 的 recorded 复合，
				// 二阶值正确且图连通）。
				df, err := customGeluGrad[T](t)
				if err != nil {
					return nil, err
				}
				ga, err := g.Mul(df)
				return []*Tensor[T]{ga}, err
			}
			ga, err := binaryOp(nil, g, t, func(gg, x T) T {
				return arith[T]().mul(gg, geluGrad(x))
			})
			return []*Tensor[T]{ga}, err
		})
}

// customGeluGrad is the GeluGradF Custom node (first-order fused kernel or
// CPU analytic; second-order recorded composite), shared by GELU's
// create_graph backward.
func customGeluGrad[T DType](t *Tensor[T]) (*Tensor[T], error) {
	if GPUHook != nil && GPUHook.Unary != nil {
		if out, handled, err := gpuDispatchNamed1(t, "gelugrad", GPUHook.Unary); handled {
			return out, err
		}
	}
	return Custom[T]("GeluGradF", []*Tensor[T]{t},
		func() (*Tensor[T], error) { return unary(t, geluGrad[T]) },
		func(g2, _ *Tensor[T]) ([]*Tensor[T], error) {
			x2, err := t.Mul(t)
			if err != nil {
				return nil, err
			}
			e, err := x2.MulS(fromFloat64[T](-0.5))
			if err != nil {
				return nil, err
			}
			ex, err := e.Exp()
			if err != nil {
				return nil, err
			}
			c, err := ex.DivS(fromFloat64[T](math.Sqrt2 * math.SqrtPi))
			if err != nil {
				return nil, err
			}
			w, err := x2.RsubS(fromFloat64[T](2))
			if err != nil {
				return nil, err
			}
			gd, err := c.Mul(w)
			if err != nil {
				return nil, err
			}
			ga, err := g2.Mul(gd)
			return []*Tensor[T]{ga}, err
		})
}

// GELU is the function form of (*Tensor[T]).GELU.
func GELU[T DType](t *Tensor[T]) (*Tensor[T], error) { return t.GELU() }

// GELUApprox is the elementwise GELU with an explicit approximate argument
// (aten::gelu approximate="none"/"tanh"; F.gelu(x, approximate=...)). "none"
// routes to the exact erf GELU; "tanh" is the tanh approximation
// 0.5x(1+tanh(√(2/π)(x+0.044715x³))); other values error like torch.
// Backward follows aten::gelu_backward for the same approximate (existing
// GeluBackward formula).
func (t *Tensor[T]) GELUApprox(approximate string) (*Tensor[T], error) {
	switch approximate {
	case "none":
		return t.GELU()
	case "tanh":
	default:
		return nil, fmt.Errorf("%w: gelu approximate %q: approximate argument must be either none or tanh.", ErrDimInvalid, approximate)
	}
	half := isHalfT[T]()
	return record("GELUApprox", []*Tensor[T]{t},
		func() (*Tensor[T], error) {
			if half {
				// torch half 内核：f32 步进复合 x³→0.044715x³→+x→·c→tanh→
				// 0.5x·(1+t)，单次编码（2.4.0 探针 200 值逐位一致；f64 复合
				// 1/200 sleef 边界差）。
				const c = math.Sqrt2 / math.SqrtPi
				return unary(t, func(v T) T {
					x := float32(asFloat64(v))
					inner := float32(c) * (x + 0.044715*(x*x*x))
					th := float32(math.Tanh(float64(inner)))
					return fromFloat64[T](float64(0.5 * x * (1 + th)))
				})
			}
			return unary(t, func(v T) T {
				return floatKernel(v, func(x float64) float64 {
					inner := (math.Sqrt2 / math.SqrtPi) * (x + 0.044715*x*x*x)
					return 0.5 * x * (1 + math.Tanh(inner))
				})
			})
		},
		func(g, _ *Tensor[T]) ([]*Tensor[T], error) {
			ga, err := binaryOp(nil, g, t, func(gg, x T) T {
				return floatKernel2(gg, x, func(gf, xf float64) float64 {
					const c = math.Sqrt2 / math.SqrtPi
					inner := c * (xf + 0.044715*xf*xf*xf)
					th := math.Tanh(inner)
					return gf * (0.5*(1+th) + xf*0.5*c*(1+3*0.044715*xf*xf)*(1-th*th))
				})
			})
			return []*Tensor[T]{ga}, err
		})
}

// GELUApprox is the function form of (*Tensor[T]).GELUApprox.
func GELUApprox[T DType](t *Tensor[T], approximate string) (*Tensor[T], error) {
	return t.GELUApprox(approximate)
}

// geluF is the exact GELU.
func geluF[T DType](v T) T {
	return floatKernel(v, func(x float64) float64 {
		return 0.5 * x * (1 + math.Erf(x/math.Sqrt2))
	})
}

// geluGrad is d/dx of the exact GELU.
func geluGrad[T DType](v T) T {
	return floatKernel(v, func(x float64) float64 {
		cdf := 0.5 * (1 + math.Erf(x/math.Sqrt2))
		pdf := math.Exp(-x*x/2) / math.Sqrt(2*math.Pi)
		return cdf + x*pdf
	})
}

// SigmoidStable computes 1/(1+e^-x) with the direct formula, bit-exact to
// torch f64 sigmoid (2.4.0 probe: 453-point sweep + overflow boundaries all
// match; the exp(-|x|) saturation form differed at ~104/453 points by 1 ulp).
// |x|>709.78 overflow → ±Inf → 1/±Inf = 1/0 = the correct limit.
func SigmoidStable(x float64) float64 {
	return 1 / (1 + math.Exp(-x))
}

// Sigmoid returns 1/(1+e^-x) elementwise (aten::sigmoid). Backward:
// grad·out·(1−out), evaluated on the saved output.
func (t *Tensor[T]) Sigmoid() (*Tensor[T], error) {
	if GPUHook != nil && GPUHook.Unary != nil {
		if out, handled, err := gpuDispatchNamed1(t, "sigmoid", GPUHook.Unary); handled {
			return out, err
		}
	}
	return record("Sigmoid", []*Tensor[T]{t},
		func() (*Tensor[T], error) { return unary(t, func(v T) T { return floatKernel(v, sigmoidStable) }) },
		func(g, out *Tensor[T]) ([]*Tensor[T], error) {
			if graphingBackward() {
				// ga = g·out·(1−out)：与 fused 同序 ((g·out)·(1−out))。
				h, err := g.Mul(out)
				if err != nil {
					return nil, err
				}
				om, err := out.RsubS(oneTyped[T]())
				if err != nil {
					return nil, err
				}
				ga, err := h.Mul(om)
				return []*Tensor[T]{ga}, err
			}
			ga, err := binaryOp(nil, g, out, func(gv, ov T) T {
				return floatKernel2(gv, ov, func(gf, of float64) float64 { return gf * of * (1 - of) })
			})
			return []*Tensor[T]{ga}, err
		})
}

// Sigmoid is the function form of (*Tensor[T]).Sigmoid.
func Sigmoid[T DType](t *Tensor[T]) (*Tensor[T], error) { return t.Sigmoid() }

// Rsqrt returns the reciprocal square root elementwise (aten::rsqrt).
// Backward: -0.5*grad/x^(3/2) = -0.5*grad*out³.
func (t *Tensor[T]) Rsqrt() (*Tensor[T], error) {
	return record("Rsqrt", []*Tensor[T]{t},
		func() (*Tensor[T], error) {
			return unary(t, func(v T) T { return floatKernel(v, func(f float64) float64 { return 1 / math.Sqrt(f) }) })
		},
		func(g, out *Tensor[T]) ([]*Tensor[T], error) {
			if graphingBackward() {
				h, err := g.Mul(out)
				if err != nil {
					return nil, err
				}
				h2, err := h.Mul(out)
				if err != nil {
					return nil, err
				}
				h3, err := h2.Mul(out)
				if err != nil {
					return nil, err
				}
				ga, err := h3.MulS(fromFloat64[T](-0.5))
				return []*Tensor[T]{ga}, err
			}
			ga, err := binaryOp(nil, g, out, arith[T]().mul)
			if err != nil {
				return nil, err
			}
			ga, err = binaryOp(nil, ga, out, arith[T]().mul)
			if err != nil {
				return nil, err
			}
			ga, err = binaryOp(nil, ga, out, arith[T]().mul)
			if err != nil {
				return nil, err
			}
			ga, err = unary(ga, func(v T) T { return scaleFloat(v, -0.5) })
			return []*Tensor[T]{ga}, err
		})
}

// Rsqrt is the function form of (*Tensor[T]).Rsqrt.
func Rsqrt[T DType](t *Tensor[T]) (*Tensor[T], error) { return t.Rsqrt() }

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
	if GPUHook != nil && GPUHook.Unary != nil {
		if out, handled, err := gpuDispatchNamed1(t, "silu", GPUHook.Unary); handled {
			return out, err
		}
	}
	return record("SiLU", []*Tensor[T]{t},
		func() (*Tensor[T], error) { return unary(t, floatFn1[T](siluKernel)) },
		func(g, _ *Tensor[T]) ([]*Tensor[T], error) {
			if graphingBackward() {
				// ga = g·σ·(1 + x·(1−σ))：与 fused 同序的 recorded 复合。
				s, err := t.Sigmoid()
				if err != nil {
					return nil, err
				}
				h, err := g.Mul(s)
				if err != nil {
					return nil, err
				}
				om, err := s.RsubS(oneTyped[T]())
				if err != nil {
					return nil, err
				}
				xo, err := om.Mul(t)
				if err != nil {
					return nil, err
				}
				inner, err := xo.AddS(oneTyped[T]())
				if err != nil {
					return nil, err
				}
				ga, err := h.Mul(inner)
				return []*Tensor[T]{ga}, err
			}
			ga, err := binaryOp(nil, g, t, func(gv, x T) T {
				return floatKernel2(gv, x, func(gf, xf float64) float64 {
					s := sigmoidStable(xf)
					return gf * s * (1 + xf*(1-s))
				})
			})
			return []*Tensor[T]{ga}, err
		})
}

// SiLU is the function form of (*Tensor[T]).SiLU.
func SiLU[T DType](t *Tensor[T]) (*Tensor[T], error) { return t.SiLU() }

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
	if GPUHook != nil && GPUHook.Unary != nil {
		if out, handled, err := gpuDispatchNamed1(t, "mish", GPUHook.Unary); handled {
			return out, err
		}
	}
	return record("Mish", []*Tensor[T]{t},
		func() (*Tensor[T], error) {
			return unary(t, floatFn1[T](func(x float64) float64 { return x * math.Tanh(softplusStable(x)) }))
		},
		func(g, _ *Tensor[T]) ([]*Tensor[T], error) {
			if graphingBackward() {
				// 二阶全 recorded 平滑复合（无掩码、各阶可微）：F = th + xσ −
				// xσ·th²（代数同 raw 核 th + xσ(1−th²)），链 Softplus→Tanh、
				// Sigmoid 全白名单。探针 mish cgX 逐位、mish16 f16。
				sp, err := t.Softplus()
				if err != nil {
					return nil, err
				}
				th, err := sp.Tanh()
				if err != nil {
					return nil, err
				}
				s, err := t.Sigmoid()
				if err != nil {
					return nil, err
				}
				xs, err := t.Mul(s)
				if err != nil {
					return nil, err
				}
				tb, err := th.Square()
				if err != nil {
					return nil, err
				}
				c, err := xs.Mul(tb)
				if err != nil {
					return nil, err
				}
				f, err := th.Add(xs)
				if err != nil {
					return nil, err
				}
				f, err = f.Sub(c)
				if err != nil {
					return nil, err
				}
				ga, err := g.Mul(f)
				return []*Tensor[T]{ga}, err
			}
			ga, err := binaryOp(nil, g, t, func(gv, x T) T {
				return floatKernel2(gv, x, func(gf, xf float64) float64 {
					th := math.Tanh(softplusStable(xf))
					return gf * (th + xf*sigmoidStable(xf)*(1-th*th))
				})
			})
			return []*Tensor[T]{ga}, err
		})
}

// Mish is the function form of (*Tensor[T]).Mish.
func Mish[T DType](t *Tensor[T]) (*Tensor[T], error) { return t.Mish() }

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
			if graphingBackward() {
				// 二阶（探针 hardswish_bnd [⅓,0,0,0,0]）：HardswishGradM——
				// grad 槽同一阶分段斜率（边界 x=±3 归带，与一阶一致）；t 槽
				// 二阶核 g2·⅓·(−3<x<3 严格开带，边界 ±3 → 0 与 torch 一致；
				// 带外一阶斜率常数 → 二阶 0）。
				ga, err := Custom[T]("HardswishGradM", []*Tensor[T]{g, t},
					func() (*Tensor[T], error) {
						return binaryOp(nil, g, t, func(gv, x T) T {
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
					},
					func(h, _ *Tensor[T]) ([]*Tensor[T], error) {
						ht, err := binaryOp(nil, h, t, func(hv, x T) T {
							return floatKernel2(hv, x, func(hf, xf float64) float64 {
								if xf > -3 && xf < 3 {
									return hf / 3
								}
								return 0
							})
						})
						if err != nil {
							return nil, err
						}
						hg, err := binaryOp(nil, h, t, func(gv, x T) T {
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
						return []*Tensor[T]{hg, ht}, err
					})
				return []*Tensor[T]{ga}, err
			}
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

// Hardswish is the function form of (*Tensor[T]).Hardswish.
func Hardswish[T DType](t *Tensor[T]) (*Tensor[T], error) { return t.Hardswish() }

// Hardtanh clamps elements to [minVal, maxVal] (aten::hardtanh; torch
// defaults are −1 and 1). Backward passes grad inside the closed interval,
// zero outside — the Clamp mask.
func (t *Tensor[T]) Hardtanh(minVal, maxVal T) (*Tensor[T], error) {
	TraceAttrs("min", asFloat64(minVal), "max", asFloat64(maxVal))
	return record("Hardtanh", []*Tensor[T]{t},
		func() (*Tensor[T], error) {
			if out, ok := unaryFast(t, unClamp, minVal, maxVal); ok {
				return out, nil
			}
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
		},
		// jvp：闭区间 [minVal, maxVal] 掩码（backward 钉值同款闭性）。
		func(ins, tans []*Tensor[T], o *Tensor[T]) (*Tensor[T], error) {
			return jvpMask1(tans[0], ins[0], func(x float64) bool {
				xv := any(fromFloat64[T](x))
				return !gtAny(any(minVal), xv) && !gtAny(xv, any(maxVal))
			})
		})
}

// Hardtanh is the function form of (*Tensor[T]).Hardtanh.
func Hardtanh[T DType](t *Tensor[T], minVal, maxVal T) (*Tensor[T], error) {
	return t.Hardtanh(minVal, maxVal)
}

// LeakyReLU returns x for x ≥ 0 and negativeSlope·x otherwise
// (aten::leaky_relu; torch default slope 0.01). Backward follows the same
// split.
func (t *Tensor[T]) LeakyReLU(negativeSlope T) (*Tensor[T], error) {
	if out, handled, err := gpuDispatch1(t, func(x *Tensor[float32]) (*Tensor[float32], bool, error) {
		if GPUHook == nil || GPUHook.LeakyRelu == nil {
			return nil, false, nil
		}
		return GPUHook.LeakyRelu(x, asFloat64(negativeSlope))
	}); handled {
		return out, err
	}
	slope := asFloat64(negativeSlope)
	TraceAttrs("alpha", slope)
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
			if graphingBackward() {
				// maskGrad Custom：梯度槽 = 掩码链（可微），掩码槽零梯度
				// （slope 为标量常数槽，torch leaky_relu 二阶探针零）。
				return maskGrad("LeakyReLUGradM", g, t, func(gg, xx *Tensor[T]) (*Tensor[T], error) {
					mask, err := unary(xx, func(x T) T {
						if gtAny(any(zeroTyped[T]()), any(x)) {
							return fromFloat64[T](slope)
						}
						return fromFloat64[T](1)
					})
					if err != nil {
						return nil, err
					}
					return gg.Mul(mask)
				})
			}
			ga, err := binaryOp(nil, g, t, func(gv, x T) T {
				if gtAny(any(zeroTyped[T]()), any(x)) {
					return scaleFloat(gv, slope)
				}
				return gv
			})
			return []*Tensor[T]{ga}, err
		},
		// jvp：f'·t = t·(x<0?slope:1) 掩码链（slope 参数变体，record 名
		// "LeakyReLU"——f64 "LeakyRelu" 同核；
		// torch 探针切线带图且 d(t)/dx ≡ 0，tan 槽同核链、x 槽零）。
		func(ins, tans []*Tensor[T], _ *Tensor[T]) (*Tensor[T], error) {
			mask, err := unary(t, func(x T) T {
				if gtAny(any(zeroTyped[T]()), any(x)) {
					return fromFloat64[T](slope)
				}
				return fromFloat64[T](1)
			})
			if err != nil {
				return nil, err
			}
			fused := func(g *Tensor[T]) (*Tensor[T], error) {
				return binaryOp(nil, g, mask, arith[T]().mul)
			}
			return Custom[T]("LeakyReLUTan", []*Tensor[T]{tans[0], t},
				func() (*Tensor[T], error) { return fused(tans[0]) },
				func(g2, _ *Tensor[T]) ([]*Tensor[T], error) {
					gm, err := fused(g2)
					if err != nil {
						return nil, err
					}
					gz, err := Zeros[T](t.Impl.Sizes...)
					if err != nil {
						return nil, err
					}
					return []*Tensor[T]{gm, gz}, nil
				})
		})
}

// LeakyReLU is the function form of (*Tensor[T]).LeakyReLU.
func LeakyReLU[T DType](t *Tensor[T], negativeSlope T) (*Tensor[T], error) {
	return t.LeakyReLU(negativeSlope)
}

// ELU returns x for x > 0 and alpha·(eˣ−1) otherwise (aten::elu; torch
// default alpha 1). Backward: x>0 → g, else g·out + alpha·g.
func (t *Tensor[T]) ELU(alpha T) (*Tensor[T], error) {
	a := asFloat64(alpha)
	TraceAttrs("alpha", a)
	return record("ELU", []*Tensor[T]{t},
		func() (*Tensor[T], error) {
			return unary(t, floatFn1[T](func(x float64) float64 {
				if x > 0 {
					return x
				}
				return a * math.Expm1(x)
			}))
		},
		func(g, out *Tensor[T]) ([]*Tensor[T], error) {
			if graphingBackward() {
				// 二阶（探针 elu α=1.5/1.0 逐位，边界 elu0 [0,0]）：ELUGradM
				// Custom——grad 槽同斜率公式 g·(x>0 ? 1 : out+α) 可微（斜率对
				// out 可导 ds/do = 1），out 槽 g·(x<0 严格，x=0 → 0 与 torch
				// 二阶一致)。二阶值 = α·eˣ·(x<0)·g2。
				ga, err := Custom[T]("ELUGradM", []*Tensor[T]{g, out},
					func() (*Tensor[T], error) { return eluSlope(g, t, out, a) },
					func(h, _ *Tensor[T]) ([]*Tensor[T], error) {
						hs, err := eluSlope(h, t, out, a)
						if err != nil {
							return nil, err
						}
						ho, err := binaryOp(nil, h, t, func(hv, x T) T {
							if ltAny(any(x), any(zeroTyped[T]())) {
								return hv
							}
							return zeroTyped[T]()
						})
						return []*Tensor[T]{hs, ho}, err
					})
				return []*Tensor[T]{ga}, err
			}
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
		},
		// jvp：x>0 → t，x≤0 → t·(out+α)（backward raw 核 cot=1 同序）。
		func(ins, tans []*Tensor[T], o *Tensor[T]) (*Tensor[T], error) {
			return jvpChain1(tans[0], ins[0], func(x float64) float64 {
				if x > 0 {
					return 1
				}
				return a*math.Expm1(x) + a
			})
		})
}

// eluSlope is the ELU slope factor g·(x>0 ? 1 : out+α) elementwise — the
// first-derivative formula reused as the ELUGradM forward and grad-slot
// kernel (slope differentiable in the grad slot; the mask factor constant).
// All three operands share the output shape (unary-op family), read through
// flatValue like maskedGrad (stride-safe).
func eluSlope[T DType](g, x, out *Tensor[T], alpha float64) (*Tensor[T], error) {
	data := make([]T, g.Impl.Numel)
	for i := range data {
		gv := flatValue(g, i)
		if asFloat64(flatValue(x, i)) > 0 {
			data[i] = gv
			continue
		}
		data[i] = fromFloat64[T](asFloat64(gv) * (asFloat64(flatValue(out, i)) + alpha))
	}
	o := &Tensor[T]{Impl: &TensorImpl[T]{Data: data}}
	_ = o.Impl.SetSizesAndStrides(g.Impl.Sizes, nil)
	return o, nil
}

// ELU is the function form of (*Tensor[T]).ELU.
func ELU[T DType](t *Tensor[T], alpha T) (*Tensor[T], error) { return t.ELU(alpha) }

// Softsign returns x/(1+|x|) elementwise (aten::softsign). Backward:
// g/(1+|x|)². half 味道前向走 T 域复合算术 div(x, add(1,|x|))——torch half
// softsign 内核即 half 算术（2.4.0 探针 512 值逐位一致；f64 单内核链有
// 88/512 边界差）。
func (t *Tensor[T]) Softsign() (*Tensor[T], error) {
	half := isHalfT[T]()
	return record("Softsign", []*Tensor[T]{t},
		func() (*Tensor[T], error) {
			if half {
				return unary(t, func(v T) T {
					return arith[T]().div(v, arith[T]().add(oneTyped[T](), fnAbs(v)))
				})
			}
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

// Softsign is the function form of (*Tensor[T]).Softsign.
func Softsign[T DType](t *Tensor[T]) (*Tensor[T], error) { return t.Softsign() }

// Tanhshrink returns x − tanh(x) elementwise (aten::tanhshrink; torch
// tanhshrink is x−tanh, not tanh−x — torch 2.12.1 probe). Backward:
// g·tanh²(x) = g·(1−sech²(x)). half 味道前向 = sub(x, tanh(x)) 的 T 域
// 复合算术（torch half 内核同构，探针 512 值逐位一致）。
func (t *Tensor[T]) Tanhshrink() (*Tensor[T], error) {
	half := isHalfT[T]()
	return record("Tanhshrink", []*Tensor[T]{t},
		func() (*Tensor[T], error) {
			if half {
				return unary(t, func(v T) T {
					return arith[T]().sub(v, floatKernel(v, math.Tanh))
				})
			}
			return unary(t, floatFn1[T](func(x float64) float64 { return x - math.Tanh(x) }))
		},
		func(g, _ *Tensor[T]) ([]*Tensor[T], error) {
			ga, err := binaryOp(nil, g, t, func(gv, x T) T {
				return floatKernel2(gv, x, func(gf, xf float64) float64 {
					th := math.Tanh(xf)
					return gf * th * th
				})
			})
			return []*Tensor[T]{ga}, err
		})
}

// Tanhshrink is the function form of (*Tensor[T]).Tanhshrink.
func Tanhshrink[T DType](t *Tensor[T]) (*Tensor[T], error) { return t.Tanhshrink() }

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

// Erf is the function form of (*Tensor[T]).Erf.
func Erf[T DType](t *Tensor[T]) (*Tensor[T], error) { return t.Erf() }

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

// Erfc is the function form of (*Tensor[T]).Erfc.
func Erfc[T DType](t *Tensor[T]) (*Tensor[T], error) { return t.Erfc() }

// Batch-11 activations plus the spatial rearrange ops, transcribed from
// torch/nn/functional.py: glu:1737, celu:1868, softshrink:2273,
// hardshrink:2025, threshold:1660, prelu:1935, pixel_shuffle:4313,
// pixel_unshuffle:4336, channel_shuffle:4360. Go has no default arguments, so
// torch's defaults (lambd=0.5, alpha=1, threshold/value, dim=-1) are explicit.

// GLU splits t in half along dim and returns a·σ(b) (functional.py:1737).
// Backward: a-half grad·σ(b), b-half grad·a·σ(b)·(1−σ(b)).
func (t *Tensor[T]) GLU(dim int) (*Tensor[T], error) {
	n := len(t.Impl.Sizes)
	d := normDim(dim, n)
	if d < 0 {
		return nil, fmt.Errorf("%w: glu dim %d of rank %d", ErrDimInvalid, dim, n)
	}
	size := t.Impl.Sizes[d]
	if size%2 != 0 {
		return nil, fmt.Errorf("%w: glu dim %d has odd size %d (halving needs even)", ErrShapeMismatch, dim, size)
	}
	half := size / 2
	outSizes := append([]int(nil), t.Impl.Sizes...)
	outSizes[d] = half
	strides := t.Impl.Strides
	off := t.Impl.Offset
	return record("GLU", []*Tensor[T]{t},
		func() (*Tensor[T], error) {
			out := &Tensor[T]{Impl: &TensorImpl[T]{Data: make([]T, product(outSizes))}}
			if err := out.Impl.SetSizesAndStrides(outSizes, nil); err != nil {
				return nil, err
			}
			idx := make([]int, n)
			for p := range out.Impl.Numel {
				base := off
				for i := range n {
					base += idx[i] * strides[i]
				}
				af := asFloat64(t.Impl.Data[base])
				bf := asFloat64(t.Impl.Data[base+half*strides[d]])
				out.Impl.Data[p] = fromFloat64[T](af * sigmoidStable(bf))
				increment(idx, outSizes)
			}
			return out, nil
		},
		func(g, _ *Tensor[T]) ([]*Tensor[T], error) {
			ga, err := Zeros[T](t.Impl.Sizes...)
			if err != nil {
				return nil, err
			}
			idx := make([]int, n)
			for p := range g.Impl.Numel {
				base := off
				for i := range n {
					base += idx[i] * strides[i]
				}
				bOff := base + half*strides[d]
				gf := asFloat64(g.Impl.Data[g.Impl.Offset+p])
				af := asFloat64(t.Impl.Data[base])
				s := sigmoidStable(asFloat64(t.Impl.Data[bOff]))
				ga.Impl.Data[base] = fromFloat64[T](gf * s)
				ga.Impl.Data[bOff] = fromFloat64[T](gf * af * s * (1 - s))
				increment(idx, outSizes)
			}
			return []*Tensor[T]{ga}, nil
		},
		// jvp：out_p = a_p·σ(b_p) → dtan_p = ta_p·σ(b_p) + a_p·σ(b_p)·(1−σ(b_p))·ta_{p+half}
		//（前向切线是 out 形状——与 backward 的满输入梯度形状相反）。
		func(ins, tans []*Tensor[T], o *Tensor[T]) (*Tensor[T], error) {
			ta := tans[0]
			ga := &Tensor[T]{Impl: &TensorImpl[T]{Data: make([]T, o.Impl.Numel)}}
			if err := ga.Impl.SetSizesAndStrides(o.Impl.Sizes, nil); err != nil {
				return nil, err
			}
			idx := make([]int, n)
			for p := range o.Impl.Numel {
				base := off
				for i := range n {
					base += idx[i] * strides[i]
				}
				bOff := base + half*strides[d]
				gfa := asFloat64(ta.Impl.Data[ta.Impl.Offset+p])
				gfb := asFloat64(ta.Impl.Data[ta.Impl.Offset+p+o.Impl.Numel])
				af := asFloat64(t.Impl.Data[base])
				s := sigmoidStable(asFloat64(t.Impl.Data[bOff]))
				ga.Impl.Data[p] = fromFloat64[T](gfa*s + af*s*(1-s)*gfb)
				increment(idx, o.Impl.Sizes)
			}
			return ga, nil
		})
}

// GLU is the function form of (*Tensor[T]).GLU.
func GLU[T DType](t *Tensor[T], dim int) (*Tensor[T], error) { return t.GLU(dim) }

// CELU returns max(0,x) + min(0, α(e^(x/α)−1)) elementwise
// (functional.py:1868, formula line 1876). The branch derivative is
// continuous at 0 (1 = e^0), so backward is g for x ≥ 0 and g·e^(x/α) below.
func (t *Tensor[T]) CELU(alpha T) (*Tensor[T], error) {
	a := asFloat64(alpha)
	if a == 0 {
		return nil, fmt.Errorf("%w: celu alpha must be non-zero", ErrDimInvalid)
	}
	TraceAttrs("alpha", a)
	return record("CELU", []*Tensor[T]{t},
		func() (*Tensor[T], error) {
			return unary(t, floatFn1[T](func(x float64) float64 {
				if x > 0 {
					return x
				}
				return a * math.Expm1(x/a)
			}))
		},
		func(g, _ *Tensor[T]) ([]*Tensor[T], error) {
			ga, err := binaryOp(nil, g, t, func(gv, x T) T {
				return floatKernel2(gv, x, func(gf, xf float64) float64 {
					if xf > 0 {
						return gf
					}
					return gf * math.Exp(xf/a)
				})
			})
			return []*Tensor[T]{ga}, err
		},
		// jvp：x>0 → t，x≤0 → t·e^(x/α)（连续 kink，backward 钉值同核）。
		func(ins, tans []*Tensor[T], o *Tensor[T]) (*Tensor[T], error) {
			return jvpChain1(tans[0], ins[0], func(x float64) float64 {
				if x > 0 {
					return 1
				}
				return math.Exp(x / a)
			})
		})
}

// CELU is the function form of (*Tensor[T]).CELU.
func CELU[T DType](t *Tensor[T], alpha T) (*Tensor[T], error) { return t.CELU(alpha) }

// seluKernel is the SELU activation: λ·(max(0,x) + min(0, α(eˣ−1))) with the
// self-normalizing constants α=1.6732632423543772, λ=1.0507009873554805
// (functional.py selu:1862, ATen SELU constants).
func seluKernel(x float64) float64 {
	if x > 0 {
		return seluLambda * x
	}
	return seluLambda * seluAlpha * math.Expm1(x)
}

// seluGrad is the SELU derivative: λ for x > 0, λαeˣ for x < 0 (torch
// derivatives.yaml: grad·(x>0 ? λ : λ·α·eˣ)); at the kink (x = 0) torch
// returns λα = 1.7580993408473766 (measured 2.12.1 with ones-seed backward).
func seluGrad(x float64) float64 {
	if x > 0 {
		return seluLambda
	}
	if x < 0 {
		return seluLambda * seluAlpha * math.Exp(x)
	}
	return seluLambda * seluAlpha
}

// Selu returns the scaled ELU that keeps mean 0 variance 1 under
// self-normalization (aten::selu). Backward is the closed-form piecewise
// derivative.
func (t *Tensor[T]) Selu() (*Tensor[T], error) {
	return record("Selu", []*Tensor[T]{t},
		func() (*Tensor[T], error) { return unary(t, floatFn1[T](seluKernel)) },
		func(g, out *Tensor[T]) ([]*Tensor[T], error) {
			if graphingBackward() {
				// 二阶（探针 selu 逐位、边界 selu0 [0,0]）：SeluGradM 同 ELU
				// 形态——斜率 g·(x>0 ? λ : out+λα)（selu 负支 out+λα = λαeˣ），
				// out 槽 g·(x<0 严格)。二阶值 = λα·eˣ·(x<0)·g2。
				la := seluLambda * seluAlpha
				slope := func(src *Tensor[T]) *Tensor[T] {
					data := make([]T, src.Impl.Numel)
					for i := range data {
						gv := flatValue(src, i)
						if asFloat64(flatValue(t, i)) > 0 {
							data[i] = fromFloat64[T](asFloat64(gv) * seluLambda)
							continue
						}
						data[i] = fromFloat64[T](asFloat64(gv) * (asFloat64(flatValue(out, i)) + la))
					}
					o := &Tensor[T]{Impl: &TensorImpl[T]{Data: data}}
					_ = o.Impl.SetSizesAndStrides(src.Impl.Sizes, nil)
					return o
				}
				ga, err := Custom[T]("SeluGradM", []*Tensor[T]{g, out},
					func() (*Tensor[T], error) { return slope(g), nil },
					func(h, _ *Tensor[T]) ([]*Tensor[T], error) {
						ho, err := binaryOp(nil, h, t, func(hv, x T) T {
							if ltAny(any(x), any(zeroTyped[T]())) {
								return hv
							}
							return zeroTyped[T]()
						})
						return []*Tensor[T]{slope(h), ho}, err
					})
				return []*Tensor[T]{ga}, err
			}
			ga, err := binaryOp(nil, g, t, func(gv, x T) T {
				return floatKernel2(gv, x, func(gf, xf float64) float64 { return gf * seluGrad(xf) })
			})
			return []*Tensor[T]{ga}, err
		})
}

// Selu is the function form of (*Tensor[T]).Selu.
func Selu[T DType](t *Tensor[T]) (*Tensor[T], error) { return t.Selu() }

// Softmin returns softmax over the negated input (functional.py softmin:2320:
// "res - softmax(-input)"): the monotone-decreasing counterpart of softmax.
// Built as composition — the gradient flows through Neg and Softmax alone.
func (t *Tensor[T]) Softmin(dim int) (*Tensor[T], error) {
	neg, err := t.Neg()
	if err != nil {
		return nil, err
	}
	return neg.Softmax(dim)
}

// Softmin is the function form of (*Tensor[T]).Softmin.
func Softmin[T DType](t *Tensor[T], dim int) (*Tensor[T], error) { return t.Softmin(dim) }

// Softshrink is x−lambd for x > lambd, x+lambd for x < −lambd, 0 otherwise
// (functional.py:2273; the |x| == lambd boundary maps to 0). Backward keeps
// grad only where |x| > lambd.
func (t *Tensor[T]) Softshrink(lambd T) (*Tensor[T], error) {
	l := asFloat64(lambd)
	if l < 0 {
		return nil, fmt.Errorf("%w: softshrink lambd %v must be >= 0", ErrDimInvalid, l)
	}
	TraceAttrs("lambd", l)
	return record("Softshrink", []*Tensor[T]{t},
		func() (*Tensor[T], error) {
			return unary(t, floatFn1[T](func(x float64) float64 {
				switch {
				case x > l:
					return x - l
				case x < -l:
					return x + l
				default:
					return 0
				}
			}))
		},
		func(g, _ *Tensor[T]) ([]*Tensor[T], error) {
			ga, err := binaryOp(nil, g, t, func(gv, x T) T {
				return floatKernel2(gv, x, func(gf, xf float64) float64 {
					if math.Abs(xf) > l {
						return gf
					}
					return 0
				})
			})
			return []*Tensor[T]{ga}, err
		},
		// jvp：t·(|x| > lambd) 掩码（backward 掩码核 cot=1）。
		func(ins, tans []*Tensor[T], o *Tensor[T]) (*Tensor[T], error) {
			return jvpMask1(tans[0], ins[0], func(x float64) bool { return math.Abs(x) > l })
		})
}

// Softshrink is the function form of (*Tensor[T]).Softshrink.
func Softshrink[T DType](t *Tensor[T], lambd T) (*Tensor[T], error) { return t.Softshrink(lambd) }

// Hardshrink is x where |x| > lambd, 0 otherwise (functional.py:2025; the
// |x| == lambd boundary maps to 0). Backward keeps grad on the same mask.
func (t *Tensor[T]) Hardshrink(lambd T) (*Tensor[T], error) {
	l := asFloat64(lambd)
	if l < 0 {
		return nil, fmt.Errorf("%w: hardshrink lambd %v must be >= 0", ErrDimInvalid, l)
	}
	TraceAttrs("lambd", l)
	return record("Hardshrink", []*Tensor[T]{t},
		func() (*Tensor[T], error) {
			return unary(t, floatFn1[T](func(x float64) float64 {
				if math.Abs(x) > l {
					return x
				}
				return 0
			}))
		},
		func(g, _ *Tensor[T]) ([]*Tensor[T], error) {
			ga, err := binaryOp(nil, g, t, func(gv, x T) T {
				return floatKernel2(gv, x, func(gf, xf float64) float64 {
					if math.Abs(xf) > l {
						return gf
					}
					return 0
				})
			})
			return []*Tensor[T]{ga}, err
		})
}

// Hardshrink is the function form of (*Tensor[T]).Hardshrink.
func Hardshrink[T DType](t *Tensor[T], lambd T) (*Tensor[T], error) { return t.Hardshrink(lambd) }

// Threshold is x for x > threshold, value otherwise (functional.py:1660
// _threshold). Backward is piecewise: grad passes only above the threshold
// (strict, matching ClampMin/Relu conventions).
func (t *Tensor[T]) Threshold(threshold, value T) (*Tensor[T], error) {
	thf := asFloat64(threshold)
	TraceAttrs("threshold", thf, "value", asFloat64(value))
	return record("Threshold", []*Tensor[T]{t},
		func() (*Tensor[T], error) {
			return unary(t, func(v T) T {
				if asFloat64(v) > thf {
					return v
				}
				return value
			})
		},
		func(g, _ *Tensor[T]) ([]*Tensor[T], error) {
			ga, err := binaryOp(nil, g, t, func(gv, x T) T {
				if asFloat64(x) > thf {
					return gv
				}
				return zeroTyped[T]()
			})
			return []*Tensor[T]{ga}, err
		},
		// jvp：t·(x > threshold) 严格掩码（ClampMin/Relu 同款闭性）。
		func(ins, tans []*Tensor[T], o *Tensor[T]) (*Tensor[T], error) {
			return jvpMask1(tans[0], ins[0], func(x float64) bool { return x > thf })
		})
}

// Threshold is the function form of (*Tensor[T]).Threshold.
func Threshold[T DType](t *Tensor[T], threshold, value T) (*Tensor[T], error) {
	return t.Threshold(threshold, value)
}

// PReLU is max(0,x) + w·min(0,x) (functional.py:1935). weight holds one
// value (shared form) or C values (channel form): with C > 1 the input must
// be [N, C, *] with matching channel dim, and each channel uses its own
// a_c (torch prelu: "Mismatch of parameter numbers and input channel size"
// on mismatch). Differentiable in both leaves: x > 0 → grad, x < 0 →
// grad·w_c, x == 0 → grad (torch gives 1 at the kink, x=0 落 w_c 通道仍乘
// w_c 于 x<0 判定外——torch 实测 kink 处 gx = w_c)；weight grad = Σ
// grad·x over x < 0 per channel.
func (t *Tensor[T]) PReLU(weight *Tensor[T]) (*Tensor[T], error) {
	if weight == nil || weight.Impl.Numel == 0 {
		return nil, fmt.Errorf("%w: prelu weight must be non-empty", ErrShapeMismatch)
	}
	ws := weight.Impl.Sizes
	// 通道形：numel C（任意 rank，torch 用 1-D [C]），输入需 [N, C, *]。
	chForm := weight.Impl.Numel > 1
	if chForm {
		if len(t.Impl.Sizes) < 2 || t.Impl.Sizes[1] != weight.Impl.Numel {
			return nil, fmt.Errorf("%w: prelu input %v mismatches %d parameter channels (want [N, C, *])",
				ErrShapeMismatch, t.Impl.Sizes, weight.Impl.Numel)
		}
	}
	xs := t.Impl.Sizes
	return record("PReLU", []*Tensor[T]{t, weight},
		func() (*Tensor[T], error) {
			return binaryOp(nil, t, weight, func(x, w T) T {
				if gtAny(any(zeroTyped[T]()), any(x)) {
					return scaleFloat(x, asFloat64(w))
				}
				return x
			})
		},
		func(g, _ *Tensor[T]) ([]*Tensor[T], error) {
			// 每个位置的通道号：C>1 时取 dim1 坐标，否则 0（chanOf 全 0）。
			// rank-1 输入不存在 dim1，直接全 0。
			chanOf := make([]int, t.Impl.Numel)
			if chForm {
				idx := make([]int, len(xs))
				for i := range chanOf {
					chanOf[i] = idx[1]
					increment(idx, xs)
				}
			}
			wd := make([]float64, weight.Impl.Numel)
			for i, v := range weight.Impl.Data {
				wd[i] = asFloat64(v)
			}
			gc := g.ContiguousInto()
			tc := t.ContiguousInto()
			gx := &Tensor[T]{Impl: contigImpl(make([]T, t.Impl.Numel), xs)}
			gw := &Tensor[T]{Impl: contigImpl(make([]T, weight.Impl.Numel), ws)}
			for i := range gx.Impl.Data {
				gv := asFloat64(gc.Impl.Data[i])
				wf := wd[chanOf[i]]
				xv := asFloat64(tc.Impl.Data[i])
				switch {
				case xv < 0:
					gx.Impl.Data[i] = scaleFloat(gc.Impl.Data[i], wf)
					ci := chanOf[i]
					contrib := gv * xv
					gw.Impl.Data[ci] = fromFloat64[T](asFloat64(gw.Impl.Data[ci]) + contrib)
				case xv == 0:
					// kink：torch 2.12.1 实测 gx = w_c，weight 无贡献。
					gx.Impl.Data[i] = scaleFloat(gc.Impl.Data[i], wf)
				default:
					gx.Impl.Data[i] = gc.Impl.Data[i]
				}
			}
			return []*Tensor[T]{gx, gw}, nil
		})
}

// PReLU is the function form of (*Tensor[T]).PReLU.
func PReLU[T DType](t *Tensor[T], weight *Tensor[T]) (*Tensor[T], error) { return t.PReLU(weight) }

// PixelShuffle rearranges (…, C·r², H, W) to (…, C, rH, rW)
// (functional.py:4313). Pure view algebra — Reshape → Permute → Reshape — so
// the gradient comes free from the view backwards:
// out[n,c0,h·r+r1,w·r+r2] = in[n,c0·r²+r1·r+r2,h,w].
func (t *Tensor[T]) PixelShuffle(upscaleFactor int) (*Tensor[T], error) {
	if upscaleFactor <= 0 {
		return nil, fmt.Errorf("%w: pixel_shuffle factor %d must be > 0", ErrDimInvalid, upscaleFactor)
	}
	n := len(t.Impl.Sizes)
	if n < 3 {
		return nil, fmt.Errorf("%w: pixel_shuffle expects rank >= 3, got %d", ErrDimInvalid, n)
	}
	c := t.Impl.Sizes[n-3]
	h, w := t.Impl.Sizes[n-2], t.Impl.Sizes[n-1]
	r := upscaleFactor
	if c%(r*r) != 0 {
		return nil, fmt.Errorf("%w: pixel_shuffle channel %d not divisible by r²=%d", ErrShapeMismatch, c, r*r)
	}
	lead := t.Impl.Sizes[:n-3]
	v, err := t.Reshape(append(append([]int(nil), lead...), c/(r*r), r, r, h, w)...)
	if err != nil {
		return nil, err
	}
	// viewed dims: …, C(n-3), r1(n-2), r2(n-1), H(n), W(n+1) → C, H, r1, W, r2
	perm := make([]int, 0, n+2)
	for i := range n - 3 {
		perm = append(perm, i)
	}
	perm = append(perm, n-3, n, n-2, n+1, n-1)
	p, err := v.Permute(perm...)
	if err != nil {
		return nil, err
	}
	return p.Reshape(append(append([]int(nil), lead...), c/(r*r), h*r, w*r)...)
}

// PixelShuffle is the function form of (*Tensor[T]).PixelShuffle.
func PixelShuffle[T DType](t *Tensor[T], upscaleFactor int) (*Tensor[T], error) {
	return t.PixelShuffle(upscaleFactor)
}

// PixelUnshuffle reverses PixelShuffle: (…, C, rH, rW) → (…, C·r², H, W)
// (functional.py:4336). Same view algebra, the inverse permutation:
// out[n,c0·r²+r1·r+r2,h,w] = in[n,c0,h·r+r1,w·r+r2].
func (t *Tensor[T]) PixelUnshuffle(downscaleFactor int) (*Tensor[T], error) {
	if downscaleFactor <= 0 {
		return nil, fmt.Errorf("%w: pixel_unshuffle factor %d must be > 0", ErrDimInvalid, downscaleFactor)
	}
	n := len(t.Impl.Sizes)
	if n < 3 {
		return nil, fmt.Errorf("%w: pixel_unshuffle expects rank >= 3, got %d", ErrDimInvalid, n)
	}
	c, h, w := t.Impl.Sizes[n-3], t.Impl.Sizes[n-2], t.Impl.Sizes[n-1]
	r := downscaleFactor
	if h%r != 0 || w%r != 0 {
		return nil, fmt.Errorf("%w: pixel_unshuffle spatial %dx%d not divisible by r=%d", ErrShapeMismatch, h, w, r)
	}
	lead := t.Impl.Sizes[:n-3]
	v, err := t.Reshape(append(append([]int(nil), lead...), c, r, h/r, r, w/r)...)
	if err != nil {
		return nil, err
	}
	// viewed dims: …, C(n-3), hs(n-2), r1(n-1), ws(n), r2(n+1) → C, r1, r2, hs, ws
	perm := make([]int, 0, n+2)
	for i := range n - 3 {
		perm = append(perm, i)
	}
	perm = append(perm, n-3, n-1, n+1, n-2, n)
	p, err := v.Permute(perm...)
	if err != nil {
		return nil, err
	}
	return p.Reshape(append(append([]int(nil), lead...), c*r*r, h/r, w/r)...)
}

// PixelUnshuffle is the function form of (*Tensor[T]).PixelUnshuffle.
func PixelUnshuffle[T DType](t *Tensor[T], downscaleFactor int) (*Tensor[T], error) {
	return t.PixelUnshuffle(downscaleFactor)
}

// ChannelShuffle splits the channel dim (dim 1, fixed per ATen) into groups
// and interleaves them (functional.py:4360): view (N, g, C/g, rest) →
// transpose(1,2) → flatten. Reshape → Permute → Reshape view algebra,
// gradient free.
func (t *Tensor[T]) ChannelShuffle(groups int) (*Tensor[T], error) {
	if groups <= 0 {
		return nil, fmt.Errorf("%w: channel_shuffle groups %d must be > 0", ErrDimInvalid, groups)
	}
	n := len(t.Impl.Sizes)
	if n < 3 {
		return nil, fmt.Errorf("%w: channel_shuffle expects rank >= 3, got %d", ErrDimInvalid, n)
	}
	c := t.Impl.Sizes[1]
	if c%groups != 0 {
		return nil, fmt.Errorf("%w: channel_shuffle channel %d not divisible by groups %d", ErrShapeMismatch, c, groups)
	}
	// view (…, g, C/g, rest…) over the flat tail; torch flattens the
	// non-channel dims into one.
	rest := product(t.Impl.Sizes[2:])
	v, err := t.Reshape(append([]int(nil), t.Impl.Sizes[0], groups, c/groups, rest)...)
	if err != nil {
		return nil, err
	}
	// viewed dims: N(0), g(1), C/g(2), rest(3) → swap 1,2; final keeps the
	// original tail dims [N, C, sizes[2]...].
	p, err := v.Permute(0, 2, 1, 3)
	if err != nil {
		return nil, err
	}
	out := append([]int(nil), t.Impl.Sizes[0], c)
	return p.Reshape(append(out, t.Impl.Sizes[2:]...)...)
}

// ChannelShuffle is the function form of (*Tensor[T]).ChannelShuffle.
func ChannelShuffle[T DType](t *Tensor[T], groups int) (*Tensor[T], error) {
	return t.ChannelShuffle(groups)
}

// RRelu draws a uniform slope in [lower, upper] per element for the negative
// half and applies x·slope / x (aten::rrelu_with_noise；F.rrelu)。train 态
// slope 值保存进图 — backward 对采样 slope 可微（torch RreluWithNoiseBackward
// 探针 grad = slope）；eval 态 slope 恒 (lower+upper)/2（探针钉 0.22916666）。
func (t *Tensor[T]) RRelu(lower, upper float64, train bool) (*Tensor[T], error) {
	if lower < 0 || upper > 1 || lower > upper {
		return nil, fmt.Errorf("%w: rrelu expects lower <= upper and in [0,1], got [%v,%v]", ErrDimInvalid, lower, upper)
	}
	n := t.Impl.Numel
	var slopes []float64
	return record("RRelu", []*Tensor[T]{t},
		func() (*Tensor[T], error) {
			slopes = make([]float64, n)
			out := make([]T, n)
			for i := range out {
				v := asFloat64(flatValue(t, i))
				s := (lower + upper) / 2
				if train {
					s = lower + rootRand.Float64()*(upper-lower)
				}
				slopes[i] = s
				if v < 0 {
					out[i] = fromFloat64[T](v * s)
				} else {
					out[i] = flatValue(t, i)
				}
			}
			return tensorFrom(out, t.Impl.Sizes)
		},
		func(g, _ *Tensor[T]) ([]*Tensor[T], error) {
			gx := make([]T, n)
			for i := range gx {
				v := asFloat64(flatValue(t, i))
				if v < 0 {
					gx[i] = fromFloat64[T](asFloat64(flatValue(g, i)) * slopes[i])
				} else {
					gx[i] = flatValue(g, i)
				}
			}
			o, ferr := tensorFrom(gx, t.Impl.Sizes)
			return []*Tensor[T]{o}, ferr
		})
}

// TestRRelu: train 态 slope ∈ [l,u] 保存进图（backward 对采样值可微 — torch
// 探针 grad = slope）；eval 态 slope = (l+u)/2（探针 0.22916666…）。

// RRelu is the function form of (*Tensor[T]).RRelu.
func RRelu[T DType](t *Tensor[T], lower, upper float64, train bool) (*Tensor[T], error) {
	return t.RRelu(lower, upper, train)
}

// RReluInplace replaces t with rrelu(t) in place (aten::rrelu_ — 采样即弃，
// torch in-place 同 rrelu_with_noise_ 语义：图上无反向价值，inplaceGuard 拒
// 图内张量)。train 态逐元素采样 slope，eval 用中点。
func RReluInplace[T DType](t *Tensor[T], lower, upper float64, train bool) (*Tensor[T], error) {
	return inplaceWrite("rrelu_", t, func() (*Tensor[T], error) {
		if lower < 0 || upper > 1 || lower > upper {
			return nil, fmt.Errorf("%w: rrelu_ expects lower <= upper and in [0,1], got [%v,%v]", ErrDimInvalid, lower, upper)
		}
		for i := range t.Impl.Numel {
			v := asFloat64(flatValue(t, i))
			if v >= 0 {
				continue
			}
			s := (lower + upper) / 2
			if train {
				s = lower + rootRand.Float64()*(upper-lower)
			}
			t.WriteFlat(i, fromFloat64[T](v*s))
		}
		return t, nil
	})
}

// RReluInplace is the method form of RReluInplace.
func (t *Tensor[T]) RReluInplace(lower, upper float64, train bool) (*Tensor[T], error) {
	return RReluInplace(t, lower, upper, train)
}

// --- rrelu_with_noise（探针钉 noise 语义：train 态 noise 是输出缓冲——
// x<0 位写入采样 slope、x≥0 位写 1；eval 态 noise 不动、slope=(l+u)/2；
// backward grad = g·slope（x<0）、g（x≥0）；functional 形式 torch backward
// 读 noise 内容作 slope，本实现用保存的 slopes（in-place 形式语义，一致））---

// RReluWithNoise draws a uniform slope in [lower, upper] per negative
// element and applies x·slope / x, recording the slopes into the noise
// buffer (aten::rrelu_with_noise). noise must match t's shape; train mode
// overwrites it (x<0 → slope, x≥0 → 1), eval leaves it untouched. Backward:
// g·slope below zero, g elsewhere.
func RReluWithNoise[T DType](t *Tensor[T], lower, upper float64, train bool, noise *Tensor[T]) (*Tensor[T], error) {
	if lower < 0 || upper > 1 || lower > upper {
		return nil, fmt.Errorf("%w: rrelu expects lower <= upper and in [0,1], got [%v,%v]", ErrDimInvalid, lower, upper)
	}
	if noise == nil || !slices.Equal(noise.Impl.Sizes, t.Impl.Sizes) {
		return nil, fmt.Errorf("%w: rrelu_with_noise noise %v vs input %v", ErrShapeMismatch, noiseImplSizes(noise), t.Impl.Sizes)
	}
	n := t.Impl.Numel
	var slopes []float64
	return record("RReluWithNoise", []*Tensor[T]{t},
		func() (*Tensor[T], error) {
			slopes = make([]float64, n)
			out := make([]T, n)
			mid := (lower + upper) / 2
			for i := range out {
				v := asFloat64(flatValue(t, i))
				s := mid
				if train {
					if v < 0 {
						s = lower + rootRand.Float64()*(upper-lower)
						slopes[i] = s
						noise.WriteFlat(i, fromFloat64[T](s))
					} else {
						noise.WriteFlat(i, oneTyped[T]())
					}
				} else {
					slopes[i] = s
				}
				if v < 0 {
					out[i] = fromFloat64[T](v * s)
				} else {
					out[i] = flatValue(t, i)
				}
			}
			return tensorFrom(out, t.Impl.Sizes)
		},
		func(g, _ *Tensor[T]) ([]*Tensor[T], error) {
			gx := make([]T, n)
			for i := range gx {
				v := asFloat64(flatValue(t, i))
				if v < 0 {
					gx[i] = fromFloat64[T](asFloat64(flatValue(g, i)) * slopes[i])
				} else {
					gx[i] = flatValue(g, i)
				}
			}
			o, ferr := tensorFrom(gx, t.Impl.Sizes)
			return []*Tensor[T]{o}, ferr
		})
}

// noiseImplSizes reports a possibly-nil noise tensor's sizes for error text.
func noiseImplSizes[T DType](t *Tensor[T]) []int {
	if t == nil {
		return nil
	}
	return t.Impl.Sizes
}

// RReluWithNoise is the method form of RReluWithNoise.
func (t *Tensor[T]) RReluWithNoise(lower, upper float64, train bool, noise *Tensor[T]) (*Tensor[T], error) {
	return RReluWithNoise(t, lower, upper, train, noise)
}

// Relu6 returns min(max(t,0),6) with the closed-form backward (grad passes
// only where 0 < x < 6；探针 grad(3.5)=1、grad(±界外)=0 — 与 Clamp(0,6) 的
// 端点含闭性一致)。Clamp 薄壳但独立 record 以钉 relu6 名与端点语义。
func (t *Tensor[T]) Relu6() (*Tensor[T], error) {
	lo, hi := zeroTyped[T](), fromFloat64[T](6)
	TraceAttrs("min", float64(0), "max", float64(6))
	return record("Relu6", []*Tensor[T]{t},
		func() (*Tensor[T], error) {
			if out, ok := unaryFast(t, unClamp, lo, hi); ok {
				return out, nil
			}
			return unary(t, func(v T) T {
				switch {
				case gtAny(any(lo), any(v)):
					return lo
				case gtAny(any(v), any(hi)):
					return hi
				default:
					return v
				}
			})
		},
		func(g, _ *Tensor[T]) ([]*Tensor[T], error) {
			ga, err := binaryOp(nil, g, t, func(a, x T) T {
				// torch 探针：grad 仅在 0 < x < 6 严格内（x=0/6 边界 0）。
				if gtAny(any(x), any(lo)) && gtAny(any(hi), any(x)) {
					return a
				}
				return zeroTyped[T]()
			})
			return []*Tensor[T]{ga}, err
		})
}

// Relu6 is the function form of (*Tensor[T]).Relu6.
func Relu6[T DType](t *Tensor[T]) (*Tensor[T], error) { return t.Relu6() }

// sigmoidStable is the package-internal spelling of SigmoidStable (extension packages
// call the exported form); thin shell keeps in-package call sites unchanged.
func sigmoidStable(x float64) float64 {
	return SigmoidStable(x)
}

// LeakyRelu returns x<0 ? negativeSlope*x : x elementwise
// (aten::leaky_relu; F.leaky_relu). Backward: grad·slope below 0, grad
// otherwise (LeakyReluBackward 公式)；create_graph 分支经常数掩码 Mul——
// 值逐位一致，掩码因子如 torch 不可导。
func (t *Tensor[T]) LeakyRelu(negativeSlope float64) (*Tensor[T], error) {
	if out, handled, err := gpuDispatch1(t, func(x *Tensor[float32]) (*Tensor[float32], bool, error) {
		if GPUHook == nil || GPUHook.LeakyRelu == nil {
			return nil, false, nil
		}
		return GPUHook.LeakyRelu(x, negativeSlope)
	}); handled {
		return out, err
	}
	TraceAttrs("alpha", negativeSlope)
	return record("LeakyRelu", []*Tensor[T]{t},
		func() (*Tensor[T], error) {
			return unary(t, floatFn1[T](func(x float64) float64 {
				if x < 0 {
					return x * negativeSlope
				}
				return x
			}))
		},
		func(g, _ *Tensor[T]) ([]*Tensor[T], error) {
			if graphingBackward() {
				// maskGrad Custom：梯度槽 = 同 fused 掩码内核（可微），掩码
				// 槽零梯度（torch leaky_relu backward 公式，探针零）。
				return maskGrad("LeakyReluGradM", g, t, func(gg, xx *Tensor[T]) (*Tensor[T], error) {
					mask, err := unary(xx, floatFn1[T](func(x float64) float64 {
						if x < 0 {
							return negativeSlope
						}
						return 1
					}))
					if err != nil {
						return nil, err
					}
					return gg.Mul(mask)
				})
			}
			ga, err := LeakyReluBackward(g, t, negativeSlope, false)
			return []*Tensor[T]{ga}, err
		},
		// jvp：f'·t = t·mask(x<0?slope:1)（recorded GradM 形态——torch 探针
		// torch 探针：切线带图且 d(t)/dx ≡ 0，tan 槽同核链、x 槽零；值与原
		// raw 内核逐位一致）。
		func(ins, tans []*Tensor[T], _ *Tensor[T]) (*Tensor[T], error) {
			mask, err := unary(t, floatFn1[T](func(x float64) float64 {
				if x < 0 {
					return negativeSlope
				}
				return 1
			}))
			if err != nil {
				return nil, err
			}
			fused := func(g *Tensor[T]) (*Tensor[T], error) {
				return binaryOp(nil, g, mask, arith[T]().mul)
			}
			return Custom[T]("LeakyReluTan", []*Tensor[T]{tans[0], t},
				func() (*Tensor[T], error) { return fused(tans[0]) },
				func(g2, _ *Tensor[T]) ([]*Tensor[T], error) {
					gm, err := fused(g2)
					if err != nil {
						return nil, err
					}
					gz, err := Zeros[T](t.Impl.Sizes...)
					if err != nil {
						return nil, err
					}
					return []*Tensor[T]{gm, gz}, nil
				})
		})
}

// LeakyRelu is the function form of (*Tensor[T]).LeakyRelu.
func LeakyRelu[T DType](t *Tensor[T], negativeSlope float64) (*Tensor[T], error) {
	return t.LeakyRelu(negativeSlope)
}
