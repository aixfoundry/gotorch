package gotorch

import (
	"fmt"
	"math"
)

// 一元数学族（W31 大批量）：三角/双曲/反三角、cbrt/frac/trunc、square、
// deg/rad 换算、nan_to_num、logical_not/bitwise_not、±inf 判定、signbit。
// 双形态（方法+包级函数）同步共享同一实现。floatKernel 惯例：int64 输入
// 走 float 核时返回零（P2 autograd 只针对 float dtype）；torch 会升型到
// float 的输入（如 deg2rad(int)）此处保持 DType 不变，见各函数注释。

// chainGrad multiplies the upstream grad by f(x) elementwise — the shared
// shape of sin/cosh/nan_to_num-style backwards (g · f(t)).
func chainGrad[T DType](g, x *Tensor[T], f func(T) T) ([]*Tensor[T], error) {
	d, err := unary(x, f)
	if err != nil {
		return nil, err
	}
	ga, err := binaryOp(nil, g, d, arith[T]().mul)
	return []*Tensor[T]{ga}, err
}

// Sin returns sin(t) elementwise (aten::sin). Backward: g*cos(t).
func (t *Tensor[T]) Sin() (*Tensor[T], error) {
	return record("Sin", []*Tensor[T]{t},
		func() (*Tensor[T], error) { return unary(t, floatFn1[T](math.Sin)) },
		func(g, _ *Tensor[T]) ([]*Tensor[T], error) {
			return chainGrad(g, t, floatFn1[T](math.Cos))
		})
}

// Sin is the function form of (*Tensor[T]).Sin.
func Sin[T DType](t *Tensor[T]) (*Tensor[T], error) { return t.Sin() }

// Cos returns cos(t) elementwise (aten::cos). Backward: -g*sin(t).
func (t *Tensor[T]) Cos() (*Tensor[T], error) {
	return record("Cos", []*Tensor[T]{t},
		func() (*Tensor[T], error) { return unary(t, floatFn1[T](math.Cos)) },
		func(g, _ *Tensor[T]) ([]*Tensor[T], error) {
			ga, err := chainGrad(g, t, floatFn1[T](math.Sin))
			if err != nil {
				return nil, err
			}
			gan, err := unary(ga[0], fnNeg[T])
			return []*Tensor[T]{gan}, err
		})
}

// Cos is the function form of (*Tensor[T]).Cos.
func Cos[T DType](t *Tensor[T]) (*Tensor[T], error) { return t.Cos() }

// Tan returns tan(t) elementwise (aten::tan). Backward: g*(1+out²) = g/cos²(t);
// 极点附近 out 巨大，用 out 形式避免重复算 cos 且数值同阶。
func (t *Tensor[T]) Tan() (*Tensor[T], error) {
	return record("Tan", []*Tensor[T]{t},
		func() (*Tensor[T], error) { return unary(t, floatFn1[T](math.Tan)) },
		func(g, out *Tensor[T]) ([]*Tensor[T], error) {
			ga, err := binaryOp(nil, g, out, func(l, o T) T {
				return floatKernel(l, func(gl float64) float64 {
					ol := asFloat64(o)
					return gl * (1 + ol*ol)
				})
			})
			return []*Tensor[T]{ga}, err
		})
}

// Tan is the function form of (*Tensor[T]).Tan.
func Tan[T DType](t *Tensor[T]) (*Tensor[T], error) { return t.Tan() }

// Asin returns arcsin(t) for |t| ≤ 1 (aten::asin). Backward: g/√(1−x²)
// （|x|=1 处 ±Inf，与 torch autograd 一致）；域校验沿用仓库 Acosh/Atanh
// 的 ErrDimInvalid 约定（torch 本身对出域返回 NaN 不报错，见报告裁量）。
func (t *Tensor[T]) Asin() (*Tensor[T], error) {
	if err := checkDomain(t, "asin", func(x float64) bool { return math.Abs(x) <= 1 }); err != nil {
		return nil, err
	}
	return record("Asin", []*Tensor[T]{t},
		func() (*Tensor[T], error) { return unary(t, floatFn1[T](math.Asin)) },
		func(g, _ *Tensor[T]) ([]*Tensor[T], error) {
			ga, err := binaryOp(nil, g, t, func(l, x T) T {
				return floatKernel(l, func(gl float64) float64 {
					xl := asFloat64(x)
					return gl / math.Sqrt(1-xl*xl)
				})
			})
			return []*Tensor[T]{ga}, err
		})
}

// Asin is the function form of (*Tensor[T]).Asin.
func Asin[T DType](t *Tensor[T]) (*Tensor[T], error) { return t.Asin() }

// Acos returns arccos(t) for |t| ≤ 1 (aten::acos). Backward: -g/√(1−x²);
// 域校验约定同 Asin。
func (t *Tensor[T]) Acos() (*Tensor[T], error) {
	if err := checkDomain(t, "acos", func(x float64) bool { return math.Abs(x) <= 1 }); err != nil {
		return nil, err
	}
	return record("Acos", []*Tensor[T]{t},
		func() (*Tensor[T], error) { return unary(t, floatFn1[T](math.Acos)) },
		func(g, _ *Tensor[T]) ([]*Tensor[T], error) {
			ga, err := binaryOp(nil, g, t, func(l, x T) T {
				return floatKernel(l, func(gl float64) float64 {
					xl := asFloat64(x)
					return -gl / math.Sqrt(1-xl*xl)
				})
			})
			return []*Tensor[T]{ga}, err
		})
}

// Acos is the function form of (*Tensor[T]).Acos.
func Acos[T DType](t *Tensor[T]) (*Tensor[T], error) { return t.Acos() }

// Atan returns arctan(t) elementwise (aten::atan). Backward: g/(1+x²).
func (t *Tensor[T]) Atan() (*Tensor[T], error) {
	return record("Atan", []*Tensor[T]{t},
		func() (*Tensor[T], error) { return unary(t, floatFn1[T](math.Atan)) },
		func(g, _ *Tensor[T]) ([]*Tensor[T], error) {
			ga, err := binaryOp(nil, g, t, func(l, x T) T {
				return floatKernel(l, func(gl float64) float64 {
					xl := asFloat64(x)
					return gl / (1 + xl*xl)
				})
			})
			return []*Tensor[T]{ga}, err
		})
}

// Atan is the function form of (*Tensor[T]).Atan.
func Atan[T DType](t *Tensor[T]) (*Tensor[T], error) { return t.Atan() }

// Sinh returns sinh(t) elementwise (aten::sinh). Backward: g*cosh(t)。
func (t *Tensor[T]) Sinh() (*Tensor[T], error) {
	return record("Sinh", []*Tensor[T]{t},
		func() (*Tensor[T], error) { return unary(t, floatFn1[T](math.Sinh)) },
		func(g, _ *Tensor[T]) ([]*Tensor[T], error) {
			return chainGrad(g, t, floatFn1[T](math.Cosh))
		})
}

// Sinh is the function form of (*Tensor[T]).Sinh.
func Sinh[T DType](t *Tensor[T]) (*Tensor[T], error) { return t.Sinh() }

// Cosh returns cosh(t) elementwise (aten::cosh). Backward: g*sinh(t).
func (t *Tensor[T]) Cosh() (*Tensor[T], error) {
	return record("Cosh", []*Tensor[T]{t},
		func() (*Tensor[T], error) { return unary(t, floatFn1[T](math.Cosh)) },
		func(g, _ *Tensor[T]) ([]*Tensor[T], error) {
			return chainGrad(g, t, floatFn1[T](math.Sinh))
		})
}

// Cosh is the function form of (*Tensor[T]).Cosh.
func Cosh[T DType](t *Tensor[T]) (*Tensor[T], error) { return t.Cosh() }

// Cbrt returns the real cube root ∛t (负数取实根，同 Go math.Cbrt)。
// torch 无公开 cbrt 算子（2.12.1 实测无 aten::cbrt），语义按
// sign(x)·|x|^(1/3) 参考；backward = g/(3·out²)，out=0 处取次梯度 0
// （数学上为 +Inf，torch 组合 autograd 在该点产出 NaN，为训练稳定取 0）。
func (t *Tensor[T]) Cbrt() (*Tensor[T], error) {
	return record("Cbrt", []*Tensor[T]{t},
		func() (*Tensor[T], error) { return unary(t, floatFn1[T](math.Cbrt)) },
		func(g, out *Tensor[T]) ([]*Tensor[T], error) {
			ga, err := binaryOp(nil, g, out, func(l, o T) T {
				return floatKernel(l, func(gl float64) float64 {
					ol := asFloat64(o)
					if ol == 0 {
						return 0 // 次梯度：torch 参考在该点为 NaN
					}
					return gl / (3 * ol * ol)
				})
			})
			return []*Tensor[T]{ga}, err
		})
}

// Cbrt is the function form of (*Tensor[T]).Cbrt.
func Cbrt[T DType](t *Tensor[T]) (*Tensor[T], error) { return t.Cbrt() }

// Frac returns the fractional part t−trunc(t) (aten::frac): Inf/NaN 传播为
// NaN（与 torch 一致）。int64 输入按 floatKernel 惯例返回零（torch 直接
// 报 not implemented）。torch autograd 实测 grad=1（含整数点）。
func (t *Tensor[T]) Frac() (*Tensor[T], error) {
	return record("Frac", []*Tensor[T]{t},
		func() (*Tensor[T], error) {
			return unary(t, floatFn1[T](func(x float64) float64 { return x - math.Trunc(x) }))
		},
		func(g, _ *Tensor[T]) ([]*Tensor[T], error) {
			// backward 返回 g 的拷贝（约定：backward 新分配，不回传种子本身）。
			ga, err := unary(g, func(v T) T { return v })
			return []*Tensor[T]{ga}, err
		})
}

// Frac is the function form of (*Tensor[T]).Frac.
func Frac[T DType](t *Tensor[T]) (*Tensor[T], error) { return t.Frac() }

// Trunc returns the integer part of t (aten::trunc): Inf/NaN 原样传播；
// int64 恒等（torch 同）。Backward 为零（torch 实测）。
func (t *Tensor[T]) Trunc() (*Tensor[T], error) {
	return record("Trunc", []*Tensor[T]{t},
		func() (*Tensor[T], error) { return unary(t, func(v T) T { return intSafe(v, math.Trunc) }) },
		zeroGradOf[T])
}

// Trunc is the function form of (*Tensor[T]).Trunc.
func Trunc[T DType](t *Tensor[T]) (*Tensor[T], error) { return t.Trunc() }

// Square returns t² elementwise (aten::square)，int64 可用（torch 同）。
// Backward: 2·g·x。
func (t *Tensor[T]) Square() (*Tensor[T], error) {
	return record("Square", []*Tensor[T]{t},
		func() (*Tensor[T], error) { return binaryOp(nil, t, t, arith[T]().mul) },
		func(g, _ *Tensor[T]) ([]*Tensor[T], error) {
			ga, err := binaryOp(nil, g, t, arith[T]().mul)
			if err != nil {
				return nil, err
			}
			ga, err = binaryOp(nil, ga, ga, arith[T]().add)
			return []*Tensor[T]{ga}, err
		})
}

// Square is the function form of (*Tensor[T]).Square.
func Square[T DType](t *Tensor[T]) (*Tensor[T], error) { return t.Square() }

// Deg2Rad converts degrees to radians (aten::deg2rad). Backward: g·π/180。
// int64 输入按 floatKernel 惯例返回零（torch 升型到 float，DType 例外）。
func (t *Tensor[T]) Deg2Rad() (*Tensor[T], error) {
	return record("Deg2Rad", []*Tensor[T]{t},
		func() (*Tensor[T], error) {
			return unary(t, floatFn1[T](func(x float64) float64 { return x * math.Pi / 180 }))
		},
		func(g, _ *Tensor[T]) ([]*Tensor[T], error) {
			ga, err := unary(g, func(v T) T { return scaleFloat(v, math.Pi/180) })
			return []*Tensor[T]{ga}, err
		})
}

// Deg2Rad is the function form of (*Tensor[T]).Deg2Rad.
func Deg2Rad[T DType](t *Tensor[T]) (*Tensor[T], error) { return t.Deg2Rad() }

// Rad2Deg converts radians to degrees (aten::rad2deg). Backward: g·180/π。
func (t *Tensor[T]) Rad2Deg() (*Tensor[T], error) {
	return record("Rad2Deg", []*Tensor[T]{t},
		func() (*Tensor[T], error) {
			return unary(t, floatFn1[T](func(x float64) float64 { return x * 180 / math.Pi }))
		},
		func(g, _ *Tensor[T]) ([]*Tensor[T], error) {
			ga, err := unary(g, func(v T) T { return scaleFloat(v, 180/math.Pi) })
			return []*Tensor[T]{ga}, err
		})
}

// Rad2Deg is the function form of (*Tensor[T]).Rad2Deg.
func Rad2Deg[T DType](t *Tensor[T]) (*Tensor[T], error) { return t.Rad2Deg() }

// NanToNum replaces NaN/±Inf with finite values (aten::nan_to_num)。
// nan/posinf/neginf 为 nil 时分别取 0 / 本 dtype 最大有限值 / 负最大
// （torch None 语义，f32 默认 3.4028e38 实测一致）；int64/bool 恒等。
// 可微：梯度仅在输入有限处通过（torch 实测 [1,0,0,0]）。
func (t *Tensor[T]) NanToNum(nan, posinf, neginf *float64) (*Tensor[T], error) {
	return record("NanToNum", []*Tensor[T]{t},
		func() (*Tensor[T], error) {
			return unary(t, func(v T) T {
				switch x := any(v).(type) {
				case float32:
					return any(float32(nanToNumF(float64(x), nan, posinf, neginf, math.MaxFloat32))).(T)
				case float64:
					return any(nanToNumF(x, nan, posinf, neginf, math.MaxFloat64)).(T)
				default:
					return v
				}
			})
		},
		func(g, _ *Tensor[T]) ([]*Tensor[T], error) {
			ga, err := binaryOp(nil, g, t, func(l, x T) T {
				return floatKernel(l, func(gl float64) float64 {
					xl := asFloat64(x)
					if math.IsNaN(xl) || math.IsInf(xl, 0) {
						return 0
					}
					return gl
				})
			})
			return []*Tensor[T]{ga}, err
		})
}

// NanToNum is the function form of (*Tensor[T]).NanToNum.
func NanToNum[T DType](t *Tensor[T], nan, posinf, neginf *float64) (*Tensor[T], error) {
	return t.NanToNum(nan, posinf, neginf)
}

// nanToNumF is the scalar nan_to_num kernel with a dtype-specific ±Inf
// replacement default.
func nanToNumF(x float64, nan, pos, neg *float64, max float64) float64 {
	switch {
	case math.IsNaN(x):
		if nan != nil {
			return *nan
		}
		return 0
	case math.IsInf(x, 1):
		if pos != nil {
			return *pos
		}
		return max
	case math.IsInf(x, -1):
		if neg != nil {
			return *neg
		}
		return -max
	}
	return x
}

// LogicalNot returns ¬t elementwise as a bool tensor (aten::logical_not):
// 数值 0（含 ±0）→ true，其余（含 NaN）→ false；bool 按位取反。
// Non-differentiable: never recorded.
func (t *Tensor[T]) LogicalNot() (*Tensor[bool], error) {
	data := make([]bool, t.impl.numel)
	i := 0
	for v := range t.iterSeq() {
		if b, ok := any(v).(bool); ok {
			data[i] = !b
		} else {
			data[i] = asFloat64(v) == 0
		}
		i++
	}
	out := &Tensor[bool]{impl: &tensorImpl[bool]{data: data}}
	_ = out.impl.setSizesAndStrides(t.impl.sizes, nil)
	return out, nil
}

// LogicalNot is the function form of (*Tensor[T]).LogicalNot.
func LogicalNot[T DType](t *Tensor[T]) (*Tensor[bool], error) { return t.LogicalNot() }

// BitwiseNot returns ^t elementwise for int64（补码取反）and ¬t for bool
// (aten::bitwise_not); floats error (torch rejects them the same way).
// Non-differentiable: never recorded.
func (t *Tensor[T]) BitwiseNot() (*Tensor[T], error) {
	switch any(zeroTyped[T]()).(type) {
	case float32, float64:
		return nil, fmt.Errorf("%w: bitwise ops not supported for float", ErrShapeMismatch)
	}
	return unary(t, func(v T) T {
		switch x := any(v).(type) {
		case int64:
			return any(^x).(T)
		case bool:
			return any(!x).(T)
		default:
			return zeroTyped[T]()
		}
	})
}

// BitwiseNot is the function form of (*Tensor[T]).BitwiseNot.
func BitwiseNot[T DType](t *Tensor[T]) (*Tensor[T], error) { return t.BitwiseNot() }

// IsNeginf returns true where the element is −Inf (aten::isneginf).
// Non-differentiable: never recorded.
func (t *Tensor[T]) IsNeginf() (*Tensor[bool], error) {
	return boolUnaryT(t, func(f float64) bool { return math.IsInf(f, -1) })
}

// IsNeginf is the function form of (*Tensor[T]).IsNeginf.
func IsNeginf[T DType](t *Tensor[T]) (*Tensor[bool], error) { return t.IsNeginf() }

// IsPosinf returns true where the element is +Inf (aten::isposinf).
// Non-differentiable: never recorded.
func (t *Tensor[T]) IsPosinf() (*Tensor[bool], error) {
	return boolUnaryT(t, func(f float64) bool { return math.IsInf(f, 1) })
}

// IsPosinf is the function form of (*Tensor[T]).IsPosinf.
func IsPosinf[T DType](t *Tensor[T]) (*Tensor[bool], error) { return t.IsPosinf() }

// Signbit returns true where the element has the sign bit set, 区分 ±0
// (aten::signbit)。bool 输入恒 false（torch 同）。
// Non-differentiable: never recorded.
func (t *Tensor[T]) Signbit() (*Tensor[bool], error) {
	return boolUnaryT(t, math.Signbit)
}

// Signbit is the function form of (*Tensor[T]).Signbit.
func Signbit[T DType](t *Tensor[T]) (*Tensor[bool], error) { return t.Signbit() }
