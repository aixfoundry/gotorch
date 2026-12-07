package gotorch

import (
	"fmt"
	"math"
)

// LogAddExp returns log(exp(a)+exp(b)) elementwise with broadcasting
// (aten::logaddexp), computed stably as max+log1p(exp(-|a-b|)).
// Backward: da = g*σ(a-b), db = g*σ(b-a).
func LogAddExp[T DType](a, b *Tensor[T]) (*Tensor[T], error) {
	as, bs := a.impl.sizes, b.impl.sizes
	return record("LogAddExp", []*Tensor[T]{a, b},
		func() (*Tensor[T], error) {
			return binaryOp(nil, a, b, func(x, y T) T {
				return floatKernel2(x, y, func(p, q float64) float64 {
					return max(p, q) + math.Log1p(math.Exp(-math.Abs(p-q)))
				})
			})
		},
		func(g, _ *Tensor[T]) ([]*Tensor[T], error) {
			// d/da = σ(a-b)、d/db = σ(b-a)：g 只作缩放。
			ga, err := binaryOp(nil, g, a, func(gv, _ T) T { return gv })
			if err != nil {
				return nil, err
			}
			da, err := binaryOp(nil, a, b, func(x, y T) T {
				return floatKernel(x, func(f float64) float64 { return sigmoidF(f - asFloat64(y)) })
			})
			if err != nil {
				return nil, err
			}
			if ga, err = binaryOp(nil, ga, da, arith[T]().mul); err != nil {
				return nil, err
			}
			if ga, err = sumToShape(ga, as); err != nil {
				return nil, err
			}
			db, err := binaryOp(nil, b, a, func(x, y T) T {
				return floatKernel(x, func(f float64) float64 { return sigmoidF(f - asFloat64(y)) })
			})
			if err != nil {
				return nil, err
			}
			gb, err := binaryOp(nil, g, db, arith[T]().mul)
			if err != nil {
				return nil, err
			}
			if gb, err = sumToShape(gb, bs); err != nil {
				return nil, err
			}
			return []*Tensor[T]{ga, gb}, nil
		})
}

// sigmoidF is the logistic function.
func sigmoidF(x float64) float64 { return 1 / (1 + math.Exp(-x)) }

// Softplus returns log(1+exp(x)) elementwise (aten::softplus, β=1,
// threshold=20): above the threshold it switches to x to keep the gradient
// exact and the value finite (aten softplus convention). Backward: g*σ(x),
// 1 above the threshold.
func (t *Tensor[T]) Softplus() (*Tensor[T], error) {
	return record("Softplus", []*Tensor[T]{t},
		func() (*Tensor[T], error) {
			return unary(t, func(v T) T {
				return floatKernel(v, func(x float64) float64 {
					if x > 20 {
						return x
					}
					return math.Log1p(math.Exp(x))
				})
			})
		},
		func(g, _ *Tensor[T]) ([]*Tensor[T], error) {
			ga, err := binaryOp(nil, g, t, func(gv, x T) T {
				return floatKernel(gv, func(l float64) float64 {
					xf := asFloat64(x)
					if xf > 20 {
						return l
					}
					return l * sigmoidF(xf)
				})
			})
			return []*Tensor[T]{ga}, err
		})
}

// Asinh returns arcsinh(t) (aten::asinh). Backward: g/√(x²+1).
func (t *Tensor[T]) Asinh() (*Tensor[T], error) {
	return record("Asinh", []*Tensor[T]{t},
		func() (*Tensor[T], error) { return unary(t, floatFn1[T](math.Asinh)) },
		func(g, _ *Tensor[T]) ([]*Tensor[T], error) {
			ga, err := binaryOp(nil, g, t, func(gv, x T) T {
				return floatKernel(gv, func(l float64) float64 {
					xf := asFloat64(x)
					return l / math.Hypot(xf, 1)
				})
			})
			return []*Tensor[T]{ga}, err
		})
}

// Acosh returns arccosh(t) for t ≥ 1 (aten::acosh). Backward: g/√(x²−1);
// the domain is validated on forward.
func (t *Tensor[T]) Acosh() (*Tensor[T], error) {
	if err := checkDomain(t, "acosh", func(x float64) bool { return x >= 1 }); err != nil {
		return nil, err
	}
	return record("Acosh", []*Tensor[T]{t},
		func() (*Tensor[T], error) { return unary(t, floatFn1[T](math.Acosh)) },
		func(g, _ *Tensor[T]) ([]*Tensor[T], error) {
			ga, err := binaryOp(nil, g, t, func(gv, x T) T {
				return floatKernel(gv, func(l float64) float64 {
					xf := asFloat64(x)
					return l / math.Sqrt(xf*xf-1)
				})
			})
			return []*Tensor[T]{ga}, err
		})
}

// Atanh returns arctanh(t) for |t| < 1 (aten::atanh). Backward: g/(1−x²).
func (t *Tensor[T]) Atanh() (*Tensor[T], error) {
	if err := checkDomain(t, "atanh", func(x float64) bool { return math.Abs(x) < 1 }); err != nil {
		return nil, err
	}
	return record("Atanh", []*Tensor[T]{t},
		func() (*Tensor[T], error) { return unary(t, floatFn1[T](math.Atanh)) },
		func(g, _ *Tensor[T]) ([]*Tensor[T], error) {
			ga, err := binaryOp(nil, g, t, func(gv, x T) T {
				return floatKernel(gv, func(l float64) float64 {
					xf := asFloat64(x)
					return l / (1 - xf*xf)
				})
			})
			return []*Tensor[T]{ga}, err
		})
}

// checkDomain validates every element against an inverse-trig domain.
func checkDomain[T DType](t *Tensor[T], name string, ok func(float64) bool) error {
	for v := range t.iterSeq() {
		if !ok(asFloat64(v)) {
			return fmt.Errorf("%w: %s value %v outside domain", ErrDimInvalid, name, v)
		}
	}
	return nil
}

// floatFn1 lifts a float64 kernel to a generic kernel.
func floatFn1[T DType](f func(float64) float64) func(T) T {
	return func(v T) T { return floatKernel(v, f) }
}

// FloorDivide returns ⌊a/b⌋ elementwise with broadcasting
// (aten::floor_divide). Go's integer division truncates toward zero, so the
// int64 kernel corrects to floor semantics to match torch.floor_divide
// (floats use math.Floor of the true quotient; backward is undefined in
// torch for ints and zeroed here, matching the div-rounding convention).
func (t *Tensor[T]) FloorDivide(b *Tensor[T]) (*Tensor[T], error) {
	as := t.impl.sizes
	// 除零是硬错误（torch 抛错），在进入 graph 前统一校验。
	for v := range b.iterSeq() {
		if asFloat64(v) == 0 {
			return nil, fmt.Errorf("%w: floor_divide divisor 0", ErrDimInvalid)
		}
	}
	return record("FloorDivide", []*Tensor[T]{t, b},
		func() (*Tensor[T], error) {
			return binaryOp(nil, t, b, func(x, y T) T {
				switch xv := any(x).(type) {
				case int64:
					xf, yf := xv, any(y).(int64)
					q := xf / yf
					if (xf%yf != 0) && ((xf < 0) != (yf < 0)) {
						q-- // Go 截断 → floor 语义（torch 一致）
					}
					return any(q).(T)
				default:
					return floatKernel2(x, y, func(p, q float64) float64 { return math.Floor(p / q) })
				}
			})
		},
		func(g, _ *Tensor[T]) ([]*Tensor[T], error) {
			// 导数处处为 0（阶梯函数）；torch 对 float floor_divide 标记
			// undefined，这里与 rounding 系算子一样回零。
			zero, err := Zeros[T](as...)
			return []*Tensor[T]{zero, nil}, err
		})
}
