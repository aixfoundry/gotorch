package gotorch

import (
	"fmt"
	"math"
	"slices"
)

// logic_scalar：标量变体族（ATen *.Scalar 重载）、逻辑族、位标量/位移、
// copysign/nextafter/logaddexp2/heaviside、equal/allclose/argwhere。
// 标量变体一律把标量包成 0-dim 广播张量复用张量版算子的完整 backward：
// 梯度经 sumToShape 汇回，标量输入位不是 leaf，被 graph 丢弃——与
// torch *.Scalar（仅 self 可微）语义一致。标量后缀 S 沿 PowS 惯例；
// s−t / s^t 取 ATen 名 RsubS / RpowS（rsub.Scalar / rpow.Scalar）。

// AddS adds a scalar (aten::add.Scalar) by broadcasting it as a 0-dim
// tensor through the tensor Add node.
func (t *Tensor[T]) AddS(s T) (*Tensor[T], error) { return t.Add(scalarTensor(s)) }

// AddS is the function form of (*Tensor[T]).AddS.
func AddS[T DType](t *Tensor[T], s T) (*Tensor[T], error) { return t.AddS(s) }

// SubS subtracts a scalar (aten::sub.Scalar).
func (t *Tensor[T]) SubS(s T) (*Tensor[T], error) { return t.Sub(scalarTensor(s)) }

// SubS is the function form of (*Tensor[T]).SubS.
func SubS[T DType](t *Tensor[T], s T) (*Tensor[T], error) { return t.SubS(s) }

// RsubS computes scalar − self (aten::rsub.Scalar); backward gives −g to
// self (the scalar side is a constant).
func (t *Tensor[T]) RsubS(s T) (*Tensor[T], error) { return scalarTensor(s).Sub(t) }

// RsubS is the function form of (*Tensor[T]).RsubS.
func RsubS[T DType](t *Tensor[T], s T) (*Tensor[T], error) { return t.RsubS(s) }

// MulS multiplies by a scalar (aten::mul.Scalar).
func (t *Tensor[T]) MulS(s T) (*Tensor[T], error) { return t.Mul(scalarTensor(s)) }

// MulS is the function form of (*Tensor[T]).MulS.
func MulS[T DType](t *Tensor[T], s T) (*Tensor[T], error) { return t.MulS(s) }

// DivS divides by a scalar (aten::div.Scalar). shortcut: int64 truncates
// like the tensor Div (torch.div defaults to true division returning float,
// which would change DType — kept int64 here until a float-promoting path
// exists).
func (t *Tensor[T]) DivS(s T) (*Tensor[T], error) { return t.Div(scalarTensor(s)) }

// DivS is the function form of (*Tensor[T]).DivS.
func DivS[T DType](t *Tensor[T], s T) (*Tensor[T], error) { return t.DivS(s) }

// RpowS raises a scalar base to each element (aten::rpow.Scalar, s^t);
// gradient flows only to self: g·out·ln(s). Complements PowS (t^s).
func (t *Tensor[T]) RpowS(s T) (*Tensor[T], error) { return scalarTensor(s).Pow(t) }

// RpowS is the function form of (*Tensor[T]).RpowS.
func RpowS[T DType](t *Tensor[T], s T) (*Tensor[T], error) { return t.RpowS(s) }

// --- comparison vs scalar (no graph, like the tensor family) ---

// EqS compares self == scalar (aten::eq.Scalar).
func (t *Tensor[T]) EqS(s T) (*Tensor[bool], error) { return compareOp(t, scalarTensor(s), eqAny) }

// EqS is the function form of (*Tensor[T]).EqS.
func EqS[T DType](t *Tensor[T], s T) (*Tensor[bool], error) { return t.EqS(s) }

// NeS compares self != scalar (aten::ne.Scalar).
func (t *Tensor[T]) NeS(s T) (*Tensor[bool], error) {
	return compareOp(t, scalarTensor(s), func(a, b any) bool { return !eqAny(a, b) })
}

// NeS is the function form of (*Tensor[T]).NeS.
func NeS[T DType](t *Tensor[T], s T) (*Tensor[bool], error) { return t.NeS(s) }

// LtS compares self < scalar (aten::lt.Scalar).
func (t *Tensor[T]) LtS(s T) (*Tensor[bool], error) { return compareOp(t, scalarTensor(s), ltAny) }

// LtS is the function form of (*Tensor[T]).LtS.
func LtS[T DType](t *Tensor[T], s T) (*Tensor[bool], error) { return t.LtS(s) }

// LeS compares self <= scalar (aten::le.Scalar).
func (t *Tensor[T]) LeS(s T) (*Tensor[bool], error) { return compareOp(t, scalarTensor(s), leAny) }

// LeS is the function form of (*Tensor[T]).LeS.
func LeS[T DType](t *Tensor[T], s T) (*Tensor[bool], error) { return t.LeS(s) }

// GtS compares self > scalar (aten::gt.Scalar).
func (t *Tensor[T]) GtS(s T) (*Tensor[bool], error) { return compareOp(t, scalarTensor(s), gtAny) }

// GtS is the function form of (*Tensor[T]).GtS.
func GtS[T DType](t *Tensor[T], s T) (*Tensor[bool], error) { return t.GtS(s) }

// GeS compares self >= scalar (aten::ge.Scalar).
func (t *Tensor[T]) GeS(s T) (*Tensor[bool], error) { return compareOp(t, scalarTensor(s), geAny) }

// GeS is the function form of (*Tensor[T]).GeS.
func GeS[T DType](t *Tensor[T], s T) (*Tensor[bool], error) { return t.GeS(s) }

// --- bitwise vs scalar (int64/bool; floats rejected like bitwiseOp) ---

// BitwiseAndS applies & with a scalar (aten::bitwise_and.Scalar).
func (t *Tensor[T]) BitwiseAndS(s T) (*Tensor[T], error) {
	return bitwiseOp(t, scalarTensor(s), andBits[T])
}

// BitwiseAndS is the function form of (*Tensor[T]).BitwiseAndS.
func BitwiseAndS[T DType](t *Tensor[T], s T) (*Tensor[T], error) { return t.BitwiseAndS(s) }

// BitwiseOrS applies | with a scalar (aten::bitwise_or.Scalar).
func (t *Tensor[T]) BitwiseOrS(s T) (*Tensor[T], error) {
	return bitwiseOp(t, scalarTensor(s), orBits[T])
}

// BitwiseOrS is the function form of (*Tensor[T]).BitwiseOrS.
func BitwiseOrS[T DType](t *Tensor[T], s T) (*Tensor[T], error) { return t.BitwiseOrS(s) }

// BitwiseXorS applies ^ with a scalar (aten::bitwise_xor.Scalar).
func (t *Tensor[T]) BitwiseXorS(s T) (*Tensor[T], error) {
	return bitwiseOp(t, scalarTensor(s), xorBits[T])
}

// BitwiseXorS is the function form of (*Tensor[T]).BitwiseXorS.
func BitwiseXorS[T DType](t *Tensor[T], s T) (*Tensor[T], error) { return t.BitwiseXorS(s) }

// --- shift ops (int64 only; torch rejects float and bool) ---

// BitwiseLeftShift shifts left elementwise with broadcasting
// (aten::bitwise_left_shift.Tensor). torch pins out-of-range (negative or
// ≥ 64) shift counts to 0.
func BitwiseLeftShift[T DType](a, b *Tensor[T]) (*Tensor[T], error) {
	return shiftOp(a, b, true)
}

// BitwiseLeftShift is the method form of BitwiseLeftShift.
func (a *Tensor[T]) BitwiseLeftShift(b *Tensor[T]) (*Tensor[T], error) {
	return shiftOp(a, b, true)
}

// BitwiseLeftShiftS shifts left by a scalar count
// (aten::bitwise_left_shift.Scalar).
func BitwiseLeftShiftS[T DType](a *Tensor[T], s int64) (*Tensor[T], error) {
	if err := checkIntT[T](); err != nil {
		return nil, err
	}
	return shiftOp(a, scalarTensor(any(s).(T)), true)
}

// BitwiseLeftShiftS is the method form of BitwiseLeftShiftS.
func (a *Tensor[T]) BitwiseLeftShiftS(s int64) (*Tensor[T], error) {
	return BitwiseLeftShiftS(a, s)
}

// BitwiseRightShift shifts right (arithmetic, sign-extending) elementwise
// with broadcasting (aten::bitwise_right_shift.Tensor).
func BitwiseRightShift[T DType](a, b *Tensor[T]) (*Tensor[T], error) {
	return shiftOp(a, b, false)
}

// BitwiseRightShift is the method form of BitwiseRightShift.
func (a *Tensor[T]) BitwiseRightShift(b *Tensor[T]) (*Tensor[T], error) {
	return shiftOp(a, b, false)
}

// BitwiseRightShiftS shifts right by a scalar count
// (aten::bitwise_right_shift.Scalar).
func BitwiseRightShiftS[T DType](a *Tensor[T], s int64) (*Tensor[T], error) {
	if err := checkIntT[T](); err != nil {
		return nil, err
	}
	return shiftOp(a, scalarTensor(any(s).(T)), false)
}

// BitwiseRightShiftS is the method form of BitwiseRightShiftS.
func (a *Tensor[T]) BitwiseRightShiftS(s int64) (*Tensor[T], error) {
	return BitwiseRightShiftS(a, s)
}

// checkIntT rejects non-int64 tensors for shift ops (torch "not
// implemented for Bool/Float").
func checkIntT[T DType]() error {
	if _, ok := any(zeroTyped[T]()).(int64); !ok {
		return fmt.Errorf("%w: shift ops only supported for int64", ErrShapeMismatch)
	}
	return nil
}

// shiftOp validates dtype and applies the shift kernel; torch pins
// out-of-range counts (negative or ≥ 64) to 0.
func shiftOp[T DType](a, b *Tensor[T], left bool) (*Tensor[T], error) {
	if err := checkIntT[T](); err != nil {
		return nil, err
	}
	return binaryOp(nil, a, b, fnShift[T](left))
}

// fnShift is the shift kernel over int64 (dtype checked by shiftOp).
func fnShift[T DType](left bool) func(T, T) T {
	return func(a, s T) T {
		x, sh := any(a).(int64), any(s).(int64)
		if sh < 0 || sh >= 64 { // torch: 越界 shift → 0（实测钉值）
			return zeroTyped[T]()
		}
		if left {
			return any(x << uint(sh)).(T)
		}
		return any(x >> uint(sh)).(T) // int64 算术右移，符号扩展与 torch 一致
	}
}

// --- logical family (numeric or bool input, bool output; no graph) ---

// truthy maps an element to bool: numeric 0 (±0) → false, NaN → true
// (NaN != 0, torch treats NaN as truthy); bool passes through.
func truthy[T DType](v T) bool {
	if b, ok := any(v).(bool); ok {
		return b
	}
	return asFloat64(v) != 0
}

// boolBinaryT broadcasts a and b and applies a bool kernel, producing bool
// data (compareOp's shape handling for logical ops).
func boolBinaryT[T DType](a, b *Tensor[T], f func(bool, bool) bool) (*Tensor[bool], error) {
	shape, err := broadcastShapes(a.impl.sizes, b.impl.sizes)
	if err != nil {
		return nil, err
	}
	ia, ib := broadcastImpls(shape, a), broadcastImpls(shape, b)
	data := make([]bool, product(shape))
	for i := range data {
		data[i] = f(truthy(ia.data[broadcastIndex(ia, shape, i)]), truthy(ib.data[broadcastIndex(ib, shape, i)]))
	}
	out := &Tensor[bool]{impl: &tensorImpl[bool]{data: data}}
	_ = out.impl.setSizesAndStrides(shape, nil)
	return out, nil
}

// LogicalAnd returns a && b elementwise (aten::logical_and), numeric inputs
// coerced by truthiness. Non-differentiable: never recorded.
func LogicalAnd[T DType](a, b *Tensor[T]) (*Tensor[bool], error) {
	return boolBinaryT(a, b, func(x, y bool) bool { return x && y })
}

// LogicalAnd is the method form of LogicalAnd.
func (a *Tensor[T]) LogicalAnd(b *Tensor[T]) (*Tensor[bool], error) { return LogicalAnd(a, b) }

// LogicalOr returns a || b elementwise (aten::logical_or).
// Non-differentiable: never recorded.
func LogicalOr[T DType](a, b *Tensor[T]) (*Tensor[bool], error) {
	return boolBinaryT(a, b, func(x, y bool) bool { return x || y })
}

// LogicalOr is the method form of LogicalOr.
func (a *Tensor[T]) LogicalOr(b *Tensor[T]) (*Tensor[bool], error) { return LogicalOr(a, b) }

// LogicalXor returns a != b elementwise (aten::logical_xor).
// Non-differentiable: never recorded.
func LogicalXor[T DType](a, b *Tensor[T]) (*Tensor[bool], error) {
	return boolBinaryT(a, b, func(x, y bool) bool { return x != y })
}

// LogicalXor is the method form of LogicalXor.
func (a *Tensor[T]) LogicalXor(b *Tensor[T]) (*Tensor[bool], error) { return LogicalXor(a, b) }

// Equal reports whether a and b have identical shapes and elements
// (aten::equal); NaN never equals NaN, differing shapes are false (not an
// error, like torch.equal). Non-differentiable: never recorded.
func Equal[T DType](a, b *Tensor[T]) (bool, error) {
	if !slices.Equal(a.impl.sizes, b.impl.sizes) {
		return false, nil
	}
	ca, cb := a.contiguousInto(), b.contiguousInto()
	for i := range ca.impl.data {
		if !eqAny(any(ca.impl.data[i]), any(cb.impl.data[i])) {
			return false, nil
		}
	}
	return true, nil
}

// Equal is the method form of Equal.
func (t *Tensor[T]) Equal(other *Tensor[T]) (bool, error) { return Equal(t, other) }

// AllClose reports whether all element pairs satisfy isclose with the given
// tolerances (aten::allclose). Shapes must match (torch raises on mismatch).
// Non-differentiable: never recorded.
func AllClose[T DType](a, b *Tensor[T], rtol, atol float64, equalNaN bool) (bool, error) {
	if !slices.Equal(a.impl.sizes, b.impl.sizes) {
		return false, fmt.Errorf("%w: allclose %v vs %v", ErrShapeMismatch, a.impl.sizes, b.impl.sizes)
	}
	c, err := a.IsClose(b, rtol, atol, equalNaN)
	if err != nil {
		return false, err
	}
	return All(c).Item()
}

// AllClose is the method form of AllClose.
func (t *Tensor[T]) AllClose(other *Tensor[T], rtol, atol float64, equalNaN bool) (bool, error) {
	return AllClose(t, other, rtol, atol, equalNaN)
}

// ArgWhere returns the coordinates of non-zero elements as an [N, ndim]
// int64 tensor (aten::argwhere), rows in row-major order. A scalar reports
// [1, 0]; an all-zero input yields [0, ndim]. No gradient (indices are
// discrete).
func ArgWhere[T DType](x *Tensor[T]) (*Tensor[int64], error) {
	n := len(x.impl.sizes)
	idx := make([]int64, 0, n*x.impl.numel)
	rows := 0
	i := 0
	for v := range x.iterSeq() {
		if v != zeroTyped[T]() {
			k := i
			coord := make([]int64, n)
			for j := n - 1; j >= 0; j-- {
				coord[j] = int64(k % x.impl.sizes[j])
				k /= x.impl.sizes[j]
			}
			idx = append(idx, coord...)
			rows++
		}
		i++
	}
	return tensorFrom(idx, []int{rows, n})
}

// ArgWhere is the method form of ArgWhere.
func (t *Tensor[T]) ArgWhere() (*Tensor[int64], error) { return ArgWhere(t) }

// --- remaining binary float ops ---

// fnCopysign returns |a| with b's sign; int64/bool fall back to zero (torch
// promotes int64 to float32, which would change DType — kept per the
// floatKernel convention).
func fnCopysign[T DType](a, b T) T {
	switch x := any(a).(type) {
	case float32:
		return any(float32(math.Copysign(float64(x), float64(any(b).(float32))))).(T)
	case float64:
		return any(math.Copysign(x, any(b).(float64))).(T)
	default:
		return zeroTyped[T]()
	}
}

// Copysign returns |a| carrying b's sign elementwise with broadcasting
// (aten::copysign). Backward: da = g·sign(a)·sign(b) (0 where a = 0, the
// torch subgradient), db = 0.
func (t *Tensor[T]) Copysign(b *Tensor[T]) (*Tensor[T], error) {
	as, bs := t.impl.sizes, b.impl.sizes
	return record("Copysign", []*Tensor[T]{t, b},
		func() (*Tensor[T], error) { return binaryOp(nil, t, b, fnCopysign[T]) },
		func(g, _ *Tensor[T]) ([]*Tensor[T], error) {
			da, err := binaryOp(nil, t, b, func(x, y T) T {
				return floatKernel2(x, y, func(p, q float64) float64 {
					if p == 0 {
						return 0
					}
					return math.Copysign(1, p) * math.Copysign(1, q)
				})
			})
			if err != nil {
				return nil, err
			}
			ga, err := binaryOp(nil, g, da, arith[T]().mul)
			if err != nil {
				return nil, err
			}
			if ga, err = sumToShape(ga, as); err != nil {
				return nil, err
			}
			// ∂/∂b ≡ 0（torch 实测 b.grad 全零）
			gb, err := zeroGradTo[T](g, bs)
			if err != nil {
				return nil, err
			}
			return []*Tensor[T]{ga, gb}, nil
		})
}

// Copysign is the function form of (*Tensor[T]).Copysign.
func Copysign[T DType](t, b *Tensor[T]) (*Tensor[T], error) { return t.Copysign(b) }

// fnNextafter is the nextafter float kernel (torch: float only).
func fnNextafter[T DType](a, b T) T {
	switch x := any(a).(type) {
	case float32:
		return any(float32(math.Nextafter(float64(x), float64(any(b).(float32))))).(T)
	case float64:
		return any(math.Nextafter(x, any(b).(float64))).(T)
	default:
		return zeroTyped[T]()
	}
}

// NextAfter returns the next representable value of a toward b elementwise
// with broadcasting (aten::nextafter). Non-differentiable: torch implements
// no derivative for it, so this never records a graph.
func (t *Tensor[T]) NextAfter(b *Tensor[T]) (*Tensor[T], error) {
	return binaryOp(nil, t, b, fnNextafter[T])
}

// NextAfter is the function form of (*Tensor[T]).NextAfter.
func NextAfter[T DType](t, b *Tensor[T]) (*Tensor[T], error) { return t.NextAfter(b) }

// LogAddExp2 returns log2(2^a + 2^b) elementwise with broadcasting
// (aten::logaddexp2), computed stably as max + log2(1 + 2^(−|a−b|)).
// Backward: da = g·2ᵃ/(2ᵃ+2ᵇ) = g·σ((a−b)·ln2), db symmetric.
func LogAddExp2[T DType](a, b *Tensor[T]) (*Tensor[T], error) {
	as, bs := a.impl.sizes, b.impl.sizes
	return record("LogAddExp2", []*Tensor[T]{a, b},
		func() (*Tensor[T], error) {
			return binaryOp(nil, a, b, func(x, y T) T {
				return floatKernel2(x, y, func(p, q float64) float64 {
					return max(p, q) + math.Log2(1+math.Exp2(-math.Abs(p-q)))
				})
			})
		},
		func(g, _ *Tensor[T]) ([]*Tensor[T], error) {
			ga, err := binaryOp(nil, a, b, func(x, y T) T {
				return floatKernel(x, func(f float64) float64 {
					// d/da = 2^a/(2^a+2^b) = σ((a−b)·ln2)（torch 实测钉值）
					return sigmoidF((f - asFloat64(y)) * math.Ln2)
				})
			})
			if err != nil {
				return nil, err
			}
			if ga, err = binaryOp(nil, g, ga, arith[T]().mul); err != nil {
				return nil, err
			}
			if ga, err = sumToShape(ga, as); err != nil {
				return nil, err
			}
			gb, err := binaryOp(nil, b, a, func(x, y T) T {
				return floatKernel(x, func(f float64) float64 {
					return sigmoidF((f - asFloat64(y)) * math.Ln2)
				})
			})
			if err != nil {
				return nil, err
			}
			if gb, err = binaryOp(nil, g, gb, arith[T]().mul); err != nil {
				return nil, err
			}
			if gb, err = sumToShape(gb, bs); err != nil {
				return nil, err
			}
			return []*Tensor[T]{ga, gb}, nil
		})
}

// LogAddExp2 is the method form of LogAddExp2.
func (a *Tensor[T]) LogAddExp2(b *Tensor[T]) (*Tensor[T], error) { return LogAddExp2(a, b) }

// fnHeaviside returns 0 where a < 0, values where a == 0, 1 where a > 0
// (aten::heaviside); bool maps false → values, true → true (torch).
func fnHeaviside[T DType](a, v T) T {
	switch x := any(a).(type) {
	case bool:
		if x {
			return oneTyped[T]()
		}
		return v
	case int64:
		if x == 0 {
			return v
		}
		if x > 0 {
			return oneTyped[T]()
		}
		return zeroTyped[T]()
	default:
		af := asFloat64(a)
		if af == 0 {
			return v
		}
		if af > 0 {
			return oneTyped[T]()
		}
		return zeroTyped[T]()
	}
}

// Heaviside returns the step function of t with the value at 0 taken from
// values elementwise with broadcasting (aten::heaviside). Non-differentiable
// (torch raises "derivative not implemented" on backward): never records a
// graph.
func (t *Tensor[T]) Heaviside(values *Tensor[T]) (*Tensor[T], error) {
	return binaryOp(nil, t, values, fnHeaviside[T])
}

// Heaviside is the function form of (*Tensor[T]).Heaviside.
func Heaviside[T DType](t, values *Tensor[T]) (*Tensor[T], error) { return t.Heaviside(values) }

// zeroGradTo builds a zero gradient of g's broadcast shape folded down to
// sizes (for non-differentiable inputs of broadcast binary ops).
func zeroGradTo[T DType](g *Tensor[T], sizes []int) (*Tensor[T], error) {
	zero, err := Zeros[T](g.impl.sizes...)
	if err != nil {
		return nil, err
	}
	return sumToShape(zero, sizes)
}

// ---------------------------------------------------------------------------
// W64 位移标量族补缺（aten::bitwise_left_shift.Scalar_Tensor 标量底数形态 +
// bitwise_*_ in-place 形态；.Tensor / .Scalar / .Scalar_Tensor 与两个 `_`
// 变体收口）。
// ---------------------------------------------------------------------------

// BitwiseLeftShiftST raises a scalar base by each element of b
// (aten::bitwise_left_shift.Scalar_Tensor)。标量包 0-dim 广播张量复用
// BitwiseLeftShift 的完整内核与 backward（t<<b 的梯度规则照旧）.
func BitwiseLeftShiftST[T DType](b *Tensor[T], s int64) (*Tensor[T], error) {
	if err := checkIntT[T](); err != nil {
		return nil, err
	}
	return BitwiseLeftShift(scalarTensor(any(s).(T)), b)
}

// BitwiseLeftShiftST is the method form of BitwiseLeftShiftST (exponent
// receiver).
func (b *Tensor[T]) BitwiseLeftShiftST(s int64) (*Tensor[T], error) {
	return BitwiseLeftShiftST(b, s)
}

// BitwiseRightShiftST shifts a scalar base right by each element of b
// (aten::bitwise_right_shift.Scalar_Tensor)。
func BitwiseRightShiftST[T DType](b *Tensor[T], s int64) (*Tensor[T], error) {
	if err := checkIntT[T](); err != nil {
		return nil, err
	}
	return BitwiseRightShift(scalarTensor(any(s).(T)), b)
}

// BitwiseRightShiftST is the method form of BitwiseRightShiftST.
func (b *Tensor[T]) BitwiseRightShiftST(s int64) (*Tensor[T], error) {
	return BitwiseRightShiftST(b, s)
}

// BitwiseLeftShiftSInplace shifts left by a scalar count in place
// (aten::bitwise_left_shift_.Tensor_Scalar)。
func BitwiseLeftShiftSInplace[T DType](a *Tensor[T], s int64) (*Tensor[T], error) {
	return inplaceWrite("bitwise_left_shift_", a, func() (*Tensor[T], error) { return a.BitwiseLeftShiftS(s) })
}

// BitwiseLeftShiftSInplace is the method form of BitwiseLeftShiftSInplace.
func (a *Tensor[T]) BitwiseLeftShiftSInplace(s int64) (*Tensor[T], error) {
	return BitwiseLeftShiftSInplace(a, s)
}

// BitwiseLeftShiftTInplace shifts left elementwise in place
// (aten::bitwise_left_shift_.Tensor)。
func BitwiseLeftShiftTInplace[T DType](a, b *Tensor[T]) (*Tensor[T], error) {
	return inplaceWrite("bitwise_left_shift_", a, func() (*Tensor[T], error) { return a.BitwiseLeftShift(b) })
}

// BitwiseLeftShiftTInplace is the method form of BitwiseLeftShiftTInplace.
func (a *Tensor[T]) BitwiseLeftShiftTInplace(b *Tensor[T]) (*Tensor[T], error) {
	return BitwiseLeftShiftTInplace(a, b)
}

// BitwiseRightShiftSInplace shifts right by a scalar count in place
// (aten::bitwise_right_shift_.Tensor_Scalar)。
func BitwiseRightShiftSInplace[T DType](a *Tensor[T], s int64) (*Tensor[T], error) {
	return inplaceWrite("bitwise_right_shift_", a, func() (*Tensor[T], error) { return a.BitwiseRightShiftS(s) })
}

// BitwiseRightShiftSInplace is the method form of BitwiseRightShiftSInplace.
func (a *Tensor[T]) BitwiseRightShiftSInplace(s int64) (*Tensor[T], error) {
	return BitwiseRightShiftSInplace(a, s)
}

// BitwiseRightShiftTInplace shifts right elementwise in place
// (aten::bitwise_right_shift_.Tensor)。
func BitwiseRightShiftTInplace[T DType](a, b *Tensor[T]) (*Tensor[T], error) {
	return inplaceWrite("bitwise_right_shift_", a, func() (*Tensor[T], error) { return a.BitwiseRightShift(b) })
}

// BitwiseRightShiftTInplace is the method form of BitwiseRightShiftTInplace.
func (a *Tensor[T]) BitwiseRightShiftTInplace(b *Tensor[T]) (*Tensor[T], error) {
	return BitwiseRightShiftTInplace(a, b)
}

// boolAsT converts a bool tensor to T values in logical order（复用
// tensor_meta.go 的 boolToT）.

// LogicalAndInplace writes a&&b into a in place (aten::logical_and_).
func LogicalAndInplace[T DType](a, b *Tensor[T]) (*Tensor[T], error) {
	return inplaceWrite("logical_and_", a, func() (*Tensor[T], error) {
		out, err := LogicalAnd(a, b)
		if err != nil {
			return nil, err
		}
		return boolToT[T](out), nil
	})
}

// LogicalAndInplace is the method form of LogicalAndInplace.
func (a *Tensor[T]) LogicalAndInplace(b *Tensor[T]) (*Tensor[T], error) {
	return LogicalAndInplace(a, b)
}

// LogicalNotInplace writes ¬a into a in place (aten::logical_not_).
func LogicalNotInplace[T DType](a *Tensor[T]) (*Tensor[T], error) {
	return inplaceWrite("logical_not_", a, func() (*Tensor[T], error) {
		out, err := a.LogicalNot()
		if err != nil {
			return nil, err
		}
		return boolToT[T](out), nil
	})
}

// LogicalNotInplace is the method form of LogicalNotInplace.
func (a *Tensor[T]) LogicalNotInplace() (*Tensor[T], error) { return LogicalNotInplace(a) }

// LogicalOrInplace writes a||b into a in place (aten::logical_or_).
func LogicalOrInplace[T DType](a, b *Tensor[T]) (*Tensor[T], error) {
	return inplaceWrite("logical_or_", a, func() (*Tensor[T], error) {
		out, err := LogicalOr(a, b)
		if err != nil {
			return nil, err
		}
		return boolToT[T](out), nil
	})
}

// LogicalOrInplace is the method form of LogicalOrInplace.
func (a *Tensor[T]) LogicalOrInplace(b *Tensor[T]) (*Tensor[T], error) {
	return LogicalOrInplace(a, b)
}

// LogicalXorInplace writes a!=b into a in place (aten::logical_xor_).
func LogicalXorInplace[T DType](a, b *Tensor[T]) (*Tensor[T], error) {
	return inplaceWrite("logical_xor_", a, func() (*Tensor[T], error) {
		out, err := LogicalXor(a, b)
		if err != nil {
			return nil, err
		}
		return boolToT[T](out), nil
	})
}

// LogicalXorInplace is the method form of LogicalXorInplace.
func (a *Tensor[T]) LogicalXorInplace(b *Tensor[T]) (*Tensor[T], error) {
	return LogicalXorInplace(a, b)
}
