package gotorch

import (
	"fmt"
	"math"
	"slices"
)

// Add returns a+b elementwise with broadcasting.
// derivatives.yaml add.Tensor: self: grad; other: grad (sum_to_shape each).
func (t *Tensor[T]) Add(b *Tensor[T]) (*Tensor[T], error) {
	if GPUHook != nil && GPUHook.Add != nil {
		if out, handled, err := gpuDispatch2(t, b, GPUHook.Add); handled {
			return out, err
		}
	}
	as, bs := t.Impl.Sizes, b.Impl.Sizes
	return record("Add", []*Tensor[T]{t, b},
		func() (*Tensor[T], error) { return AddTo(nil, t, b) },
		func(g, _ *Tensor[T]) ([]*Tensor[T], error) {
			if !graphingBackward() {
				ga, err := sumToShape(g, as)
				if err != nil {
					return nil, err
				}
				gb, err := sumToShape(g, bs)
				return []*Tensor[T]{ga, gb}, err
			}
			// create_graph：广播归约走 recorded Sum/expand（同形直通）。
			ga, err := sumToShapeG(g, as)
			if err != nil {
				return nil, err
			}
			gb, err := sumToShapeG(g, bs)
			return []*Tensor[T]{ga, gb}, err
		})
}

// Add is the function form of (*Tensor[T]).Add.
func Add[T DType](t, b *Tensor[T]) (*Tensor[T], error) { return t.Add(b) }

// Sub returns a-b elementwise with broadcasting.
// derivatives.yaml sub.Tensor: self: grad; other: -grad (sum_to_shape each).
func (t *Tensor[T]) Sub(b *Tensor[T]) (*Tensor[T], error) {
	if GPUHook != nil && GPUHook.Binary != nil {
		if out, handled, err := gpuDispatchNamed2(t, b, "sub", GPUHook.Binary); handled {
			return out, err
		}
	}
	as, bs := t.Impl.Sizes, b.Impl.Sizes
	return record("Sub", []*Tensor[T]{t, b},
		func() (*Tensor[T], error) { return SubTo(nil, t, b) },
		func(g, _ *Tensor[T]) ([]*Tensor[T], error) {
			if !graphingBackward() {
				ga, err := sumToShape(g, as)
				if err != nil {
					return nil, err
				}
				gb, err := sumToShape(g, bs)
				if err != nil {
					return nil, err
				}
				ngb, err := unary(gb, fnNeg[T])
				return []*Tensor[T]{ga, ngb}, err
			}
			ga, err := sumToShapeG(g, as)
			if err != nil {
				return nil, err
			}
			gb, err := sumToShapeG(g, bs)
			if err != nil {
				return nil, err
			}
			ngb, err := gb.Neg()
			return []*Tensor[T]{ga, ngb}, err
		})
}

// Sub is the function form of (*Tensor[T]).Sub.
func Sub[T DType](t, b *Tensor[T]) (*Tensor[T], error) { return t.Sub(b) }

// Mul returns a*b elementwise with broadcasting.
// derivatives.yaml mul.Tensor: self: grad*other; other: grad*self.
func (t *Tensor[T]) Mul(b *Tensor[T]) (*Tensor[T], error) {
	if GPUHook != nil && GPUHook.Binary != nil {
		if out, handled, err := gpuDispatchNamed2(t, b, "mul", GPUHook.Binary); handled {
			return out, err
		}
	}
	as, bs := t.Impl.Sizes, b.Impl.Sizes
	return record("Mul", []*Tensor[T]{t, b},
		func() (*Tensor[T], error) { return MulTo(nil, t, b) },
		func(g, _ *Tensor[T]) ([]*Tensor[T], error) {
			if !graphingBackward() {
				ga, err := binaryOp(nil, g, b, arith[T]().mul)
				if err != nil {
					return nil, err
				}
				gb, err := binaryOp(nil, g, t, arith[T]().mul)
				if err != nil {
					return nil, err
				}
				ga, err = sumToShape(ga, as)
				if err != nil {
					return nil, err
				}
				gb, err = sumToShape(gb, bs)
				return []*Tensor[T]{ga, gb}, err
			}
			m1, err := g.Mul(b)
			if err != nil {
				return nil, err
			}
			m2, err := g.Mul(t)
			if err != nil {
				return nil, err
			}
			ga, err := sumToShapeG(m1, as)
			if err != nil {
				return nil, err
			}
			gb, err := sumToShapeG(m2, bs)
			return []*Tensor[T]{ga, gb}, err
		})
}

// Mul is the function form of (*Tensor[T]).Mul.
func Mul[T DType](t, b *Tensor[T]) (*Tensor[T], error) { return t.Mul(b) }

// Div returns a/b elementwise; float divide-by-zero follows Go semantics
// (±Inf/NaN), int64 is Go truncating division (panics on zero divisor).
// derivatives.yaml div.Tensor: self: grad/other; other: -grad*self/other².
func (t *Tensor[T]) Div(b *Tensor[T]) (*Tensor[T], error) {
	if GPUHook != nil && GPUHook.Binary != nil {
		if out, handled, err := gpuDispatchNamed2(t, b, "div", GPUHook.Binary); handled {
			return out, err
		}
	}
	as, bs := t.Impl.Sizes, b.Impl.Sizes
	return record("Div", []*Tensor[T]{t, b},
		func() (*Tensor[T], error) { return DivTo(nil, t, b) },
		func(g, _ *Tensor[T]) ([]*Tensor[T], error) {
			if !graphingBackward() {
				gbRaw, err := binaryOp(nil, g, b, arith[T]().div)
				if err != nil {
					return nil, err
				}
				ga, err := sumToShape(gbRaw, as)
				if err != nil {
					return nil, err
				}
				// -g*a/b²：先再除一次 b 得 g/b²，乘 a，取负。
				gbb, err := binaryOp(nil, gbRaw, b, arith[T]().div)
				if err != nil {
					return nil, err
				}
				gb, err := binaryOp(nil, gbb, t, arith[T]().mul)
				if err != nil {
					return nil, err
				}
				gb, err = sumToShape(gb, bs)
				if err != nil {
					return nil, err
				}
				ngb, err := unary(gb, fnNeg[T])
				return []*Tensor[T]{ga, ngb}, err
			}
			gbRaw, err := g.Div(b)
			if err != nil {
				return nil, err
			}
			ga, err := sumToShapeG(gbRaw, as)
			if err != nil {
				return nil, err
			}
			gbb, err := gbRaw.Div(b)
			if err != nil {
				return nil, err
			}
			gm, err := gbb.Mul(t)
			if err != nil {
				return nil, err
			}
			gb, err := sumToShapeG(gm, bs)
			if err != nil {
				return nil, err
			}
			ngb, err := gb.Neg()
			return []*Tensor[T]{ga, ngb}, err
		})
}

// Div is the function form of (*Tensor[T]).Div.
func Div[T DType](t, b *Tensor[T]) (*Tensor[T], error) { return t.Div(b) }

// binOpCode selects an arithmetic binary op for the optional SIMD fast path.
type binOpCode uint8

const (
	opAdd binOpCode = iota
	opSub
	opMul
	opDiv
)

// unOpCode enumerates the unary ops with simd fast kernels (shared with
// opsfast_{simd,nosimd}.go; scalar fallback semantics per op are the
// existing lambdas).
type unOpCode uint8

const (
	unRelu unOpCode = iota
	unClamp
	unClampMin
	unClampMax
	unAbs
)

// binPrepare is the shared eligibility gate of the two elementwise fast
// paths (binaryOpFast and binParallel): same-shape contiguous float32/64
// operands and a dst that can be written linearly (allocated when nil, its
// sizes normalized). The two fast paths must stay eligibility-identical —
// route new exclusions here, not into either caller.
func binPrepare[T DType](dst, a, b *Tensor[T]) (*Tensor[T], int, bool) {
	shape, err := broadcastShapes(a.Impl.Sizes, b.Impl.Sizes)
	if err != nil || !slices.Equal(shape, a.Impl.Sizes) || !slices.Equal(shape, b.Impl.Sizes) {
		return nil, 0, false
	}
	if !a.Impl.Contig || !b.Impl.Contig {
		return nil, 0, false
	}
	switch any(a.Impl.Data).(type) {
	case []float32, []float64:
	default:
		return nil, 0, false
	}
	n := product(shape)
	if dst != nil {
		// 只有能整段写入的 dst 才走快路径；其余交回 binaryOp 处理。
		if !slices.Equal(dst.Impl.Sizes, shape) || !dst.Impl.Contig || dst.Impl.Offset != 0 || len(dst.Impl.Data) < n {
			return nil, 0, false
		}
		return dst, n, true
	}
	dst = &Tensor[T]{Impl: &TensorImpl[T]{Data: make([]T, n)}}
	_ = dst.Impl.SetSizesAndStrides(shape, nil)
	return dst, n, true
}

// AddTo computes a+b into dst (allocated when nil); the out variant of Add.
func AddTo[T DType](dst, a, b *Tensor[T]) (*Tensor[T], error) {
	if out, ok := binParallel(dst, a, b, opAdd); ok {
		return out, nil
	}
	if out, ok := binaryOpFast(dst, a, b, opAdd); ok {
		return out, nil
	}
	return binaryOp(dst, a, b, arith[T]().add)
}

// SubTo computes a-b into dst; the out variant of Sub.
func SubTo[T DType](dst, a, b *Tensor[T]) (*Tensor[T], error) {
	if out, ok := binParallel(dst, a, b, opSub); ok {
		return out, nil
	}
	if out, ok := binaryOpFast(dst, a, b, opSub); ok {
		return out, nil
	}
	return binaryOp(dst, a, b, arith[T]().sub)
}

// MulTo computes a*b into dst; the out variant of Mul.
func MulTo[T DType](dst, a, b *Tensor[T]) (*Tensor[T], error) {
	if out, ok := binParallel(dst, a, b, opMul); ok {
		return out, nil
	}
	if out, ok := binaryOpFast(dst, a, b, opMul); ok {
		return out, nil
	}
	return binaryOp(dst, a, b, arith[T]().mul)
}

// DivTo computes a/b into dst; the out variant of Div.
func DivTo[T DType](dst, a, b *Tensor[T]) (*Tensor[T], error) {
	if out, ok := binParallel(dst, a, b, opDiv); ok {
		return out, nil
	}
	if out, ok := binaryOpFast(dst, a, b, opDiv); ok {
		return out, nil
	}
	return binaryOp(dst, a, b, arith[T]().div)
}

// binaryOp runs f over broadcast inputs into dst (allocated when nil).
func BinaryOp[T DType](dst, a, b *Tensor[T], f func(T, T) T) (*Tensor[T], error) {
	// 驻留输入守卫（unary 同款）：未接 hook 的算子回落此处会裸读空
	// Data panic/静默错值——显式报错，调用方按 round-trip 惯例物化。
	if a.Impl.Dev != nil || b.Impl.Dev != nil {
		return nil, fmt.Errorf("gotorch: resident tensor in CPU binary kernel (no GPU hook; materialize first)")
	}
	shape, err := broadcastShapes(a.Impl.Sizes, b.Impl.Sizes)
	if err != nil {
		return nil, err
	}
	if dst == nil {
		dst = &Tensor[T]{Impl: &TensorImpl[T]{Data: make([]T, product(shape))}}
		if err := dst.Impl.SetSizesAndStrides(shape, nil); err != nil {
			return nil, err
		}
	} else {
		if len(dst.Impl.Data) < product(shape) {
			return nil, fmt.Errorf("%w: dst storage %d < %d", ErrShapeMismatch, len(dst.Impl.Data), product(shape))
		}
		if err := dst.Impl.SetSizesAndStrides(shape, nil); err != nil {
			return nil, err
		}
	}
	ia := broadcastImpls(shape, a)
	ib := broadcastImpls(shape, b)
	// 快路径：同形连续或末维广播（连续/无偏移）直接线性索引，跳过
	// broadcastIndex 逐元素里程计（同元素同 f，位级等价）。
	if a.Impl.Contig && b.Impl.Contig && a.Impl.Offset == 0 && b.Impl.Offset == 0 {
		ad, bd, dd := ia.Data, ib.Data, dst.Impl.Data
		switch {
		case shapeEq(a.Impl.Sizes, shape) && shapeEq(b.Impl.Sizes, shape):
			// 逐元素 f 无交叉状态：大张量并行分块，每元素计算与串行
			// 逐位一致
			if parallelWorkerCount() >= 2 && dst.Impl.Numel >= elementwiseParallelThreshold {
				parallelFor(dst.Impl.Numel, func(lo, hi int) {
					for i := lo; i < hi; i++ {
						dd[i] = f(ad[i], bd[i])
					}
				})
				return dst, nil
			}
			for i := range dst.Impl.Numel {
				dd[i] = f(ad[i], bd[i])
			}
			return dst, nil
		case len(shape) > 0 && shapeEq(a.Impl.Sizes, shape) && shapeEq(b.Impl.Sizes, shape[len(shape)-1:]):
			n := shape[len(shape)-1]
			for i := 0; i < dst.Impl.Numel; i += n {
				for j := range n {
					dd[i+j] = f(ad[i+j], bd[j])
				}
			}
			return dst, nil
		case len(shape) > 0 && shapeEq(b.Impl.Sizes, shape) && shapeEq(a.Impl.Sizes, shape[len(shape)-1:]):
			n := shape[len(shape)-1]
			for i := 0; i < dst.Impl.Numel; i += n {
				for j := range n {
					dd[i+j] = f(ad[j], bd[i+j])
				}
			}
			return dst, nil
		}
	}
	for i := range dst.Impl.Numel {
		dst.Impl.Data[i] = f(ia.Data[broadcastIndex(ia, shape, i)], ib.Data[broadcastIndex(ib, shape, i)])
	}
	return dst, nil
}

// Exp returns exp(t) elementwise.
// derivatives.yaml exp: self: grad*result.
func (t *Tensor[T]) Exp() (*Tensor[T], error) {
	if GPUHook != nil && GPUHook.Unary != nil {
		if out, handled, err := gpuDispatchNamed1(t, "exp", GPUHook.Unary); handled {
			return out, err
		}
	}
	return record("Exp", []*Tensor[T]{t},
		func() (*Tensor[T], error) { return unary(t, fnExp[T]) },
		func(g, out *Tensor[T]) ([]*Tensor[T], error) {
			if graphingBackward() {
				ga, err := g.Mul(out)
				return []*Tensor[T]{ga}, err
			}
			ga, err := binaryOp(nil, g, out, arith[T]().mul)
			return []*Tensor[T]{ga}, err
		})
}

// Exp is the function form of (*Tensor[T]).Exp.
func Exp[T DType](t *Tensor[T]) (*Tensor[T], error) { return t.Exp() }

// Log returns ln(t) elementwise.
// derivatives.yaml log: self: grad/self.
func (t *Tensor[T]) Log() (*Tensor[T], error) {
	if GPUHook != nil && GPUHook.Unary != nil {
		if out, handled, err := gpuDispatchNamed1(t, "log", GPUHook.Unary); handled {
			return out, err
		}
	}
	return record("Log", []*Tensor[T]{t},
		func() (*Tensor[T], error) { return unary(t, fnLog[T]) },
		func(g, _ *Tensor[T]) ([]*Tensor[T], error) {
			if graphingBackward() {
				ga, err := g.Div(t)
				return []*Tensor[T]{ga}, err
			}
			ga, err := binaryOp(nil, g, t, arith[T]().div)
			return []*Tensor[T]{ga}, err
		})
}

// Log is the function form of (*Tensor[T]).Log.
func Log[T DType](t *Tensor[T]) (*Tensor[T], error) { return t.Log() }

// Sqrt returns sqrt(t) elementwise.
// derivatives.yaml sqrt: self: grad/(2*sqrt(self)) = grad/(2*out).
func (t *Tensor[T]) Sqrt() (*Tensor[T], error) {
	if GPUHook != nil && GPUHook.Unary != nil {
		if out, handled, err := gpuDispatchNamed1(t, "sqrt", GPUHook.Unary); handled {
			return out, err
		}
	}
	return record("Sqrt", []*Tensor[T]{t},
		func() (*Tensor[T], error) { return unary(t, fnSqrt[T]) },
		func(g, out *Tensor[T]) ([]*Tensor[T], error) {
			// g/(2*out)：先除 out 再乘 0.5，避开倒数精度损失。
			if graphingBackward() {
				gd, err := g.Div(out)
				if err != nil {
					return nil, err
				}
				ga, err := gd.MulS(fromFloat64[T](0.5))
				return []*Tensor[T]{ga}, err
			}
			ga, err := binaryOp(nil, g, out, arith[T]().div)
			if err != nil {
				return nil, err
			}
			ga, err = mulHalf(ga)
			return []*Tensor[T]{ga}, err
		})
}

// Sqrt is the function form of (*Tensor[T]).Sqrt.
func Sqrt[T DType](t *Tensor[T]) (*Tensor[T], error) { return t.Sqrt() }

// mulHalf scales every element by 0.5 (float) or truncating int division
// by 2 for int64 (autograd targets float dtypes anyway). Half flavors
// scale in f32 and round back RNE.
func mulHalf[T DType](t *Tensor[T]) (*Tensor[T], error) {
	return unary(t, func(v T) T {
		switch x := any(v).(type) {
		case Float16:
			return any(F16(x.Float32() * 0.5)).(T)
		case BFloat16:
			return any(BF16(x.Float32() * 0.5)).(T)
		case float32:
			return any(x * 0.5).(T)
		case float64:
			return any(x * 0.5).(T)
		default:
			return any(any(x).(int64) / 2).(T)
		}
	})
}

// Abs returns |t| elementwise.
// derivatives.yaml abs: self: grad*sign(self).
func (t *Tensor[T]) Abs() (*Tensor[T], error) {
	if GPUHook != nil && GPUHook.Unary != nil {
		if out, handled, err := gpuDispatchNamed1(t, "abs", GPUHook.Unary); handled {
			return out, err
		}
	}
	return record("Abs", []*Tensor[T]{t},
		func() (*Tensor[T], error) {
			if out, ok := unaryFast(t, unAbs, zeroTyped[T](), zeroTyped[T]()); ok {
				return out, nil
			}
			return unary(t, fnAbs[T])
		},
		func(g, _ *Tensor[T]) ([]*Tensor[T], error) {
			if graphingBackward() {
				// ga = g·sign(x)：sign 是常数掩码（torch sign 不可导，掩码
				// 因子保持常数），Mul 经 anyRequiresGrad 判定连通性。
				sgn, err := t.Sign()
				if err != nil {
					return nil, err
				}
				ga, err := g.Mul(sgn)
				return []*Tensor[T]{ga}, err
			}
			return signGrad(g, t)
		})
}

// Abs is the function form of (*Tensor[T]).Abs.
func Abs[T DType](t *Tensor[T]) (*Tensor[T], error) { return t.Abs() }

// signGrad multiplies grad by sign(x) elementwise (abs backward).
func signGrad[T DType](g, x *Tensor[T]) ([]*Tensor[T], error) {
	ga, err := binaryOp(g, g, x, func(a, b T) T {
		var zero T
		switch {
		case gtAny(any(b), any(zero)):
			return a
		case gtAny(any(zero), any(b)):
			return fnNeg(a)
		default:
			return zero
		}
	})
	return []*Tensor[T]{ga}, err
}

// Neg returns -t elementwise.
// derivatives.yaml neg: self: -grad.
func (t *Tensor[T]) Neg() (*Tensor[T], error) {
	if GPUHook != nil && GPUHook.Unary != nil {
		if out, handled, err := gpuDispatchNamed1(t, "neg", GPUHook.Unary); handled {
			return out, err
		}
	}
	return record("Neg", []*Tensor[T]{t},
		func() (*Tensor[T], error) { return unary(t, fnNeg[T]) },
		func(g, _ *Tensor[T]) ([]*Tensor[T], error) {
			// 单路径 clean：Neg 前向即 unary(fnNeg)，recorded 调用值一致，
			// 普通反向由引擎门（inBackward+!createGraph）短路不建图。
			ng, err := g.Neg()
			return []*Tensor[T]{ng}, err
		})
}

// Neg is the function form of (*Tensor[T]).Neg.
func Neg[T DType](t *Tensor[T]) (*Tensor[T], error) { return t.Neg() }

// Relu returns max(t,0) elementwise.
// derivatives.yaml relu: self: grad*(result>0).
func (t *Tensor[T]) Relu() (*Tensor[T], error) {
	if GPUHook != nil && GPUHook.Relu != nil {
		if out, handled, err := gpuDispatch1(t, GPUHook.Relu); handled {
			return out, err
		}
	}
	return record("Relu", []*Tensor[T]{t},
		func() (*Tensor[T], error) {
			if out, ok := unaryFast(t, unRelu, zeroTyped[T](), zeroTyped[T]()); ok {
				return out, nil
			}
			return unary(t, fnRelu[T])
		},
		func(g, out *Tensor[T]) ([]*Tensor[T], error) {
			var zero T
			if graphingBackward() {
				// ga = g·step(out)：经 maskGrad Custom 节点——梯度槽可微
				//（同 fused 内核，掩码因子常数）、掩码槽零梯度（torch relu
				// backward 公式对 grad 可微，探针：double backward = 零）。
				return maskGrad("ReluGradM", g, out, func(gg, oo *Tensor[T]) (*Tensor[T], error) {
					ga, err := binaryOp(nil, gg, oo, func(a, b T) T {
						if gtAny(any(b), any(zero)) {
							return a
						}
						return zero
					})
					return ga, err
				})
			}
			ga, err := binaryOp(g, g, out, func(a, b T) T {
				if gtAny(any(b), any(zero)) {
					return a
				}
				return zero
			})
			return []*Tensor[T]{ga}, err
		})
}

// Relu is the function form of (*Tensor[T]).Relu.
func Relu[T DType](t *Tensor[T]) (*Tensor[T], error) { return t.Relu() }

// unary applies f elementwise into a fresh contiguous tensor.
func unary[T DType](t *Tensor[T], f func(T) T) (*Tensor[T], error) {
	// 驻留输入守卫：未接 GPU hook 的算子回落此处会裸读空 Data（红线：
	// 拒绝静默错值/panic）——显式 ErrUnsupported，调用方按 round-trip
	// 惯例自行物化（gpu/dispatch.go 头注释）。
	if t.Impl.Dev != nil {
		return nil, fmt.Errorf("gotorch: resident tensor in CPU unary kernel (no GPU hook; materialize first)")
	}
	n := t.Impl.Numel
	data := make([]T, n)
	if t.Impl.Contig && parallelWorkerCount() >= 2 && n >= elementwiseParallelThreshold {
		// 连续大张量：元素并行。f 逐元素无交叉状态，每个元素的计算
		// 与串行完全一致（结果逐位一致）。
		parallelFor(n, func(lo, hi int) {
			src := t.Impl.Data[t.Impl.Offset+lo : t.Impl.Offset+hi]
			dst := data[lo:hi]
			for i, v := range src {
				dst[i] = f(v)
			}
		})
	} else {
		i := 0
		for v := range t.IterSeq() {
			data[i] = f(v)
			i++
		}
	}
	out := &Tensor[T]{Impl: &TensorImpl[T]{Data: data}}
	// setSizesAndStrides 不会失败：sizes 复制自合法源。
	_ = out.Impl.SetSizesAndStrides(t.Impl.Sizes, nil)
	return out, nil
}

// asFloat64 decodes a numeric value to float64 (half flavors decode via f32).
func AsFloat64[T DType](v T) float64 {
	switch x := any(v).(type) {
	case Float16:
		return float64(x.Float32())
	case BFloat16:
		return float64(x.Float32())
	case float32:
		return float64(x)
	case float64:
		return x
	case int64:
		return float64(x)
	default:
		return 0
	}
}

// fromFloat64 encodes a float64 back into T (half flavors go through f32,
// matching torch's double→half cast path; probe: 65519.499→0x7bff).
func FromFloat64[T DType](f float64) T {
	switch any(zeroTyped[T]()).(type) {
	case Float16:
		return any(f64ToF16(f)).(T)
	case BFloat16:
		return any(f64ToBF16(f)).(T)
	case float32:
		return any(float32(f)).(T)
	case float64:
		return any(f).(T)
	case int64:
		return any(int64(f)).(T)
	default:
		return zeroTyped[T]()
	}
}

// scaleFloat multiplies a numeric value by a float64 factor (half flavors
// decode to f32, scale, RNE-encode — divScalar 同款链).
func scaleFloat[T DType](v T, s float64) T {
	switch x := any(v).(type) {
	case Float16:
		return any(f64ToF16(float64(x.Float32()) * s)).(T)
	case BFloat16:
		return any(f64ToBF16(float64(x.Float32()) * s)).(T)
	case float32:
		return any(float32(float64(x) * s)).(T)
	case float64:
		return any(x * s).(T)
	case int64:
		return any(int64(float64(x) * s)).(T)
	default:
		return v
	}
}

// subOne returns v-1 for numeric types (pow's b-1 exponent); half flavors
// decode to f32, subtract, RNE-encode.
func subOne[T DType](v T) T {
	switch x := any(v).(type) {
	case Float16:
		return any(f64ToF16(float64(x.Float32()) - 1)).(T)
	case BFloat16:
		return any(f64ToBF16(float64(x.Float32()) - 1)).(T)
	case float32:
		return any(x - 1).(T)
	case float64:
		return any(x - 1).(T)
	case int64:
		return any(x - 1).(T)
	default:
		return v
	}
}

// fnPow returns a^b; float uses math.Pow, int64 integer exponentiation
// (negative exponents yield 0, where PyTorch would raise); half flavors
// decode both operands to f32, math.Pow, RNE-encode.
func fnPow[T DType](a, b T) T {
	switch x := any(a).(type) {
	case Float16:
		return any(f64ToF16(math.Pow(float64(x.Float32()), float64(any(b).(Float16).Float32())))).(T)
	case BFloat16:
		return any(f64ToBF16(math.Pow(float64(x.Float32()), float64(any(b).(BFloat16).Float32())))).(T)
	case float32:
		return any(float32(math.Pow(float64(x), float64(any(b).(float32))))).(T)
	case float64:
		return any(math.Pow(x, any(b).(float64))).(T)
	case int64:
		return any(ipow(x, any(b).(int64))).(T)
	default:
		return zeroTyped[T]()
	}
}

// ipow is integer exponentiation by squaring.
func ipow(base, exp int64) int64 {
	if exp < 0 {
		return 0
	}
	r := int64(1)
	for exp > 0 {
		if exp&1 == 1 {
			r *= base
		}
		base *= base
		exp >>= 1
	}
	return r
}

// Pow returns a^b elementwise with broadcasting (aten::pow.Tensor_Tensor).
// derivatives.yaml pow.Tensor_Tensor: self: grad*other*self^(other-1);
// other: grad*result*ln(self).
func (t *Tensor[T]) Pow(b *Tensor[T]) (*Tensor[T], error) {
	as, bs := t.Impl.Sizes, b.Impl.Sizes
	return record("Pow", []*Tensor[T]{t, b},
		func() (*Tensor[T], error) { return binaryOp(nil, t, b, fnPow[T]) },
		func(g, out *Tensor[T]) ([]*Tensor[T], error) {
			if graphingBackward() {
				// 二阶 recorded 复合：ga = g·b·t^(b−1)（经 recorded Pow(t, b−1)，
				// 双变量形态混合偏导经图自动正确——探针 powT d²/da、混合、d²/db
				// 逐位；负底数 NaN 语义与 raw 一致——探针 pow(−2,3) → [12, NaN]）。
				// PowS 即 b 为常数张量（无 b 边）的同一节点。
				pm1, err := b.AddS(fromFloat64[T](-1))
				if err != nil {
					return nil, err
				}
				p1, err := t.Pow(pm1)
				if err != nil {
					return nil, err
				}
				ga, err := g.Mul(b)
				if err != nil {
					return nil, err
				}
				ga, err = ga.Mul(p1)
				if err != nil {
					return nil, err
				}
				ga, err = sumToShapeG(ga, as)
				if err != nil {
					return nil, err
				}
				la, err := t.Log()
				if err != nil {
					return nil, err
				}
				gb, err := g.Mul(out)
				if err != nil {
					return nil, err
				}
				gb, err = gb.Mul(la)
				if err != nil {
					return nil, err
				}
				gb, err = sumToShapeG(gb, bs)
				return []*Tensor[T]{ga, gb}, err
			}
			p, err := binaryOp(nil, t, b, func(a, e T) T { return fnPow(a, subOne(e)) })
			if err != nil {
				return nil, err
			}
			ga, err := binaryOp(nil, g, b, arith[T]().mul)
			if err != nil {
				return nil, err
			}
			ga, err = binaryOp(nil, ga, p, arith[T]().mul)
			if err != nil {
				return nil, err
			}
			ga, err = sumToShape(ga, as)
			if err != nil {
				return nil, err
			}
			la, err := unary(t, func(v T) T { return floatKernel(v, math.Log) })
			if err != nil {
				return nil, err
			}
			gb, err := binaryOp(nil, g, out, arith[T]().mul)
			if err != nil {
				return nil, err
			}
			gb, err = binaryOp(nil, gb, la, arith[T]().mul)
			if err != nil {
				return nil, err
			}
			gb, err = sumToShape(gb, bs)
			return []*Tensor[T]{ga, gb}, err
		})
}

// Pow is the function form of (*Tensor[T]).Pow.
func Pow[T DType](t, b *Tensor[T]) (*Tensor[T], error) { return t.Pow(b) }

// Reciprocal returns 1/t elementwise (aten::reciprocal).
// derivatives.yaml reciprocal: self: -grad/(self*self) = -grad*out².
func (t *Tensor[T]) Reciprocal() (*Tensor[T], error) {
	return record("Reciprocal", []*Tensor[T]{t},
		func() (*Tensor[T], error) {
			return unary(t, func(v T) T { return floatKernel(v, func(f float64) float64 { return 1 / f }) })
		},
		func(g, out *Tensor[T]) ([]*Tensor[T], error) {
			if graphingBackward() {
				h, err := g.Mul(out)
				if err != nil {
					return nil, err
				}
				ga, err := h.Mul(out)
				if err != nil {
					return nil, err
				}
				ng, err := ga.Neg()
				return []*Tensor[T]{ng}, err
			}
			ga, err := binaryOp(nil, g, out, arith[T]().mul)
			if err != nil {
				return nil, err
			}
			ga, err = binaryOp(nil, ga, out, arith[T]().mul)
			if err != nil {
				return nil, err
			}
			ga, err = unary(ga, fnNeg[T])
			return []*Tensor[T]{ga}, err
		})
}

// Reciprocal is the function form of (*Tensor[T]).Reciprocal.
func Reciprocal[T DType](t *Tensor[T]) (*Tensor[T], error) { return t.Reciprocal() }

// Clamp clamps elements to [min, max] (aten::clamp, scalar bounds).
// Backward passes grad where min <= x <= max and zero outside.
func (t *Tensor[T]) Clamp(min, max T) (*Tensor[T], error) {
	TraceAttrs("min", asFloat64(min), "max", asFloat64(max))
	return record("Clamp", []*Tensor[T]{t},
		func() (*Tensor[T], error) {
			if out, ok := unaryFast(t, unClamp, min, max); ok {
				return out, nil
			}
			return unary(t, func(v T) T {
				switch {
				case gtAny(any(min), any(v)):
					return min
				case gtAny(any(v), any(max)):
					return max
				default:
					return v
				}
			})
		},
		func(g, _ *Tensor[T]) ([]*Tensor[T], error) {
			if graphingBackward() {
				// 二阶：maskGrad Custom 节点——梯度槽可微（同闭区间掩码内核，
				// 掩码因子常数）、t 槽零梯度。探针：clamp 二阶 = 0（分段线性；
				// torch 直接 double backward 报 g1 不带图，got 沿 hardtanh/
				// relu 先例给出数学值 0）；上游图情形 g 的链保留——探针
				// clamp(x·y) 二阶对 y = 掩码路由 [1,0,0]。
				return maskGrad("ClampGradM", g, t, func(gg, xx *Tensor[T]) (*Tensor[T], error) {
					return binaryOp(nil, gg, xx, func(a, x T) T {
						if !gtAny(any(min), any(x)) && !gtAny(any(x), any(max)) {
							return a
						}
						return zeroTyped[T]()
					})
				})
			}
			ga, err := binaryOp(nil, g, t, func(a, x T) T {
				// torch clamp 闭区间掩码：x==min/max 过梯度（clamp_min
				// golden 对拍钉 x=−0.5 → 1.0，探针 2.11）。
				if !gtAny(any(min), any(x)) && !gtAny(any(x), any(max)) {
					return a
				}
				return zeroTyped[T]()
			})
			return []*Tensor[T]{ga}, err
		},
		// jvp：界内 t、出界零（min/max 态经闭包；探针 clamp/clamp_in）。
		func(_, tans []*Tensor[T], _ *Tensor[T]) (*Tensor[T], error) {
			return binaryOp(nil, tans[0], t, func(a, x T) T {
				if !gtAny(any(min), any(x)) && !gtAny(any(x), any(max)) {
					return a
				}
				return zeroTyped[T]()
			})
		})
}

// Clamp is the function form of (*Tensor[T]).Clamp.
func Clamp[T DType](t *Tensor[T], min, max T) (*Tensor[T], error) { return t.Clamp(min, max) }

// Sign returns -1, 0 or 1 elementwise (aten::sign). Backward is zero.
func (t *Tensor[T]) Sign() (*Tensor[T], error) {
	return record("Sign", []*Tensor[T]{t},
		func() (*Tensor[T], error) { return unary(t, signVal[T]) },
		func(g, _ *Tensor[T]) ([]*Tensor[T], error) {
			zero, err := Zeros[T](g.Impl.Sizes...)
			return []*Tensor[T]{zero}, err
		})
}

// Sign is the function form of (*Tensor[T]).Sign.
func Sign[T DType](t *Tensor[T]) (*Tensor[T], error) { return t.Sign() }

// signVal returns -1/0/1 for numeric v.
func signVal[T DType](v T) T {
	var zero T
	switch {
	case gtAny(any(v), any(zero)):
		return oneTyped[T]()
	case gtAny(any(zero), any(v)):
		return fnNeg(oneTyped[T]())
	default:
		return zero
	}
}

// Floor returns floor(t) elementwise (aten::floor). Backward is zero.
func (t *Tensor[T]) Floor() (*Tensor[T], error) {
	return record("Floor", []*Tensor[T]{t},
		func() (*Tensor[T], error) { return unary(t, func(v T) T { return intSafe(v, math.Floor) }) },
		zeroGradOf[T])
}

// Floor is the function form of (*Tensor[T]).Floor.
func Floor[T DType](t *Tensor[T]) (*Tensor[T], error) { return t.Floor() }

// Ceil returns ceil(t) elementwise (aten::ceil). Backward is zero.
func (t *Tensor[T]) Ceil() (*Tensor[T], error) {
	return record("Ceil", []*Tensor[T]{t},
		func() (*Tensor[T], error) { return unary(t, func(v T) T { return intSafe(v, math.Ceil) }) },
		zeroGradOf[T])
}

// Ceil is the function form of (*Tensor[T]).Ceil.
func Ceil[T DType](t *Tensor[T]) (*Tensor[T], error) { return t.Ceil() }

// Round returns the nearest integer, halves to even, like torch.round
// (aten::round). Backward is zero.
func (t *Tensor[T]) Round() (*Tensor[T], error) {
	return record("Round", []*Tensor[T]{t},
		func() (*Tensor[T], error) { return unary(t, func(v T) T { return intSafe(v, math.RoundToEven) }) },
		zeroGradOf[T])
}

// Round is the function form of (*Tensor[T]).Round.
func Round[T DType](t *Tensor[T]) (*Tensor[T], error) { return t.Round() }

// intSafe applies a float rounding kernel; half flavors decode→f→RNE
// encode (floor/ceil/trunc/round 的结果对 f16/bf16 恒可精确表示，探针
// ceil/trunc/round(±2.5,−0) 逐位一致)，int64 unchanged.
func intSafe[T DType](v T, f func(float64) float64) T {
	switch x := any(v).(type) {
	case Float16:
		return any(f64ToF16(f(float64(x.Float32())))).(T)
	case BFloat16:
		return any(f64ToBF16(f(float64(x.Float32())))).(T)
	case float32:
		return any(float32(f(float64(x)))).(T)
	case float64:
		return any(f(x)).(T)
	default:
		return v
	}
}

// zeroGradOf is the shared backward for rounding ops: all-zero gradient.
func zeroGradOf[T DType](g, _ *Tensor[T]) ([]*Tensor[T], error) {
	zero, err := Zeros[T](g.Impl.Sizes...)
	return []*Tensor[T]{zero}, err
}

// Log2 returns log base 2 (aten::log2). derivatives: self: grad/(self*ln2).
func (t *Tensor[T]) Log2() (*Tensor[T], error) {
	return record("Log2", []*Tensor[T]{t},
		func() (*Tensor[T], error) { return unary(t, func(v T) T { return floatKernel(v, math.Log2) }) },
		func(g, _ *Tensor[T]) ([]*Tensor[T], error) { return logBaseGrad(g, t, math.Ln2) })
}

// Log2 is the function form of (*Tensor[T]).Log2.
func Log2[T DType](t *Tensor[T]) (*Tensor[T], error) { return t.Log2() }

// Log10 returns log base 10 (aten::log10). derivatives: self: grad/(self*ln10).
func (t *Tensor[T]) Log10() (*Tensor[T], error) {
	return record("Log10", []*Tensor[T]{t},
		func() (*Tensor[T], error) { return unary(t, func(v T) T { return floatKernel(v, math.Log10) }) },
		func(g, _ *Tensor[T]) ([]*Tensor[T], error) { return logBaseGrad(g, t, math.Ln10) })
}

// Log10 is the function form of (*Tensor[T]).Log10.
func Log10[T DType](t *Tensor[T]) (*Tensor[T], error) { return t.Log10() }

// logBaseGrad computes grad/(x*lnBase).
func logBaseGrad[T DType](g, x *Tensor[T], lnBase float64) ([]*Tensor[T], error) {
	denom, err := unary(x, func(v T) T { return floatKernel(v, func(f float64) float64 { return f * lnBase }) })
	if err != nil {
		return nil, err
	}
	ga, err := binaryOp(nil, g, denom, arith[T]().div)
	return []*Tensor[T]{ga}, err
}

// floatKernel2 applies a float64 two-arg kernel to numeric values (int64
// yields zero, like floatKernel; half flavors decode both operands to f32,
// compute, RNE-encode).
func floatKernel2[T DType](a, b T, f func(float64, float64) float64) T {
	switch x := any(a).(type) {
	case Float16:
		return any(f64ToF16(f(float64(x.Float32()), float64(any(b).(Float16).Float32())))).(T)
	case BFloat16:
		return any(f64ToBF16(f(float64(x.Float32()), float64(any(b).(BFloat16).Float32())))).(T)
	case float32:
		return any(float32(f(float64(x), float64(any(b).(float32))))).(T)
	case float64:
		return any(f(x, any(b).(float64))).(T)
	default:
		var zero T
		return zero
	}
}

// maskedGrad2 keeps g where keep(a, b) holds over the broadcast shape of
// (a, b); used by Maximum/Minimum whose backward is a comparison mask.
func maskedGrad2[T DType](g, a, b *Tensor[T], keep func(any, any) bool) *Tensor[T] {
	shape := g.Impl.Sizes
	ia := broadcastImpls(shape, a)
	ib := broadcastImpls(shape, b)
	ig := broadcastImpls(shape, g)
	data := make([]T, product(shape))
	for i := range data {
		if keep(any(ia.Data[broadcastIndex(ia, shape, i)]), any(ib.Data[broadcastIndex(ib, shape, i)])) {
			data[i] = ig.Data[broadcastIndex(ig, shape, i)]
		}
	}
	out := &Tensor[T]{Impl: &TensorImpl[T]{Data: data}}
	_ = out.Impl.SetSizesAndStrides(shape, nil)
	return out
}

// Maximum returns the elementwise maximum of t and b with broadcasting
// (aten::maximum). Backward: 胜侧全量、平局两侧各 0.5（torch backward 探针
// 2026-12：tie (g/2, g/2)，语义修正——旧全量双份钉值已更新）。
func (t *Tensor[T]) Maximum(b *Tensor[T]) (*Tensor[T], error) {
	if GPUHook != nil && GPUHook.Binary != nil && fmt.Sprint(t.Impl.Sizes) == fmt.Sprint(b.Impl.Sizes) {
		if out, handled, err := gpuDispatchNamed2(t, b, "max", GPUHook.Binary); handled {
			return out, err
		}
	}
	as, bs := t.Impl.Sizes, b.Impl.Sizes
	return record("Maximum", []*Tensor[T]{t, b},
		func() (*Tensor[T], error) {
			return binaryOp(nil, t, b, func(x, y T) T { return maxRed(x, y) })
		},
		func(g, _ *Tensor[T]) ([]*Tensor[T], error) {
			ga, err := sumToShape(gradTieSplit2(g, t, b, true, true), as)
			if err != nil {
				return nil, err
			}
			gb, err := sumToShape(gradTieSplit2(g, t, b, true, false), bs)
			return []*Tensor[T]{ga, gb}, err
		})
}

// gradTieSplit2 weights g by the maximum/minimum backward mask over the
// broadcast shape of (a, b)：胜侧全量、平局两侧各 0.5（torch maximum/
// minimum backward 探针钉：tie (g/2, g/2)——与 jvp 平局均值同源，而 fmax
// 平局是 a 侧全量单侧分配，两者语义不同，fmax 仍走 maskedGrad2）。
func gradTieSplit2[T DType](g, a, b *Tensor[T], wantMax, selfIsA bool) *Tensor[T] {
	shape := g.Impl.Sizes
	ia := broadcastImpls(shape, a)
	ib := broadcastImpls(shape, b)
	ig := broadcastImpls(shape, g)
	wA := func(x, y any) float64 {
		// NaN 对（任一侧）：两侧全量（torch 探针 2026-12：maximum/
		// minimum backward NaN 位双份全量——比较无序位 torch 按 tie 全量
		// 处理；NaN≠NaN 排除严格相等位）。
		if isNaNAny(x) || isNaNAny(y) {
			return 1
		}
		switch {
		case (gtAny(x, y) && wantMax) || (gtAny(y, x) && !wantMax):
			return 1
		// 严格相等平局：两侧各半（grad·(a>b)+0.5·grad·(a==b)）。
		case eqAny(x, y):
			return 0.5
		}
		return 0
	}
	data := make([]T, product(shape))
	for i := range data {
		x := any(ia.Data[broadcastIndex(ia, shape, i)])
		y := any(ib.Data[broadcastIndex(ib, shape, i)])
		if !selfIsA {
			x, y = y, x
		}
		if w := wA(x, y); w != 0 {
			data[i] = scaleFloat(ig.Data[broadcastIndex(ig, shape, i)], w)
		}
	}
	out := &Tensor[T]{Impl: &TensorImpl[T]{Data: data}}
	_ = out.Impl.SetSizesAndStrides(shape, nil)
	return out
}

// Maximum is the function form of (*Tensor[T]).Maximum.
func Maximum[T DType](t, b *Tensor[T]) (*Tensor[T], error) { return t.Maximum(b) }

// Minimum returns the elementwise minimum of t and b with broadcasting
// (aten::minimum). Backward 平局两侧各 0.5（同 Maximum，探针钉）。
func (t *Tensor[T]) Minimum(b *Tensor[T]) (*Tensor[T], error) {
	if GPUHook != nil && GPUHook.Binary != nil && fmt.Sprint(t.Impl.Sizes) == fmt.Sprint(b.Impl.Sizes) {
		if out, handled, err := gpuDispatchNamed2(t, b, "min", GPUHook.Binary); handled {
			return out, err
		}
	}
	as, bs := t.Impl.Sizes, b.Impl.Sizes
	return record("Minimum", []*Tensor[T]{t, b},
		func() (*Tensor[T], error) {
			return binaryOp(nil, t, b, func(x, y T) T { return minRed(x, y) })
		},
		func(g, _ *Tensor[T]) ([]*Tensor[T], error) {
			ga, err := sumToShape(gradTieSplit2(g, t, b, false, true), as)
			if err != nil {
				return nil, err
			}
			gb, err := sumToShape(gradTieSplit2(g, t, b, false, false), bs)
			return []*Tensor[T]{ga, gb}, err
		})
}

// Minimum is the function form of (*Tensor[T]).Minimum.
func Minimum[T DType](t, b *Tensor[T]) (*Tensor[T], error) { return t.Minimum(b) }

// Atan2 returns atan2(a, b) elementwise with broadcasting (aten::atan2).
// Backward: da = g*b/(a²+b²), db = -g*a/(a²+b²).
func Atan2[T DType](a, b *Tensor[T]) (*Tensor[T], error) {
	as, bs := a.Impl.Sizes, b.Impl.Sizes
	return record("Atan2", []*Tensor[T]{a, b},
		func() (*Tensor[T], error) {
			return binaryOp(nil, a, b, func(x, y T) T { return floatKernel2(x, y, math.Atan2) })
		},
		func(g, _ *Tensor[T]) ([]*Tensor[T], error) {
			den, err := atan2Denom(a, b)
			if err != nil {
				return nil, err
			}
			ga, err := binaryOp(nil, g, b, arith[T]().mul)
			if err != nil {
				return nil, err
			}
			ga, err = binaryOp(nil, ga, den, arith[T]().div)
			if err != nil {
				return nil, err
			}
			ga, err = sumToShape(ga, as)
			if err != nil {
				return nil, err
			}
			gb, err := binaryOp(nil, g, a, arith[T]().mul)
			if err != nil {
				return nil, err
			}
			gb, err = binaryOp(nil, gb, den, arith[T]().div)
			if err != nil {
				return nil, err
			}
			gb, err = unary(gb, fnNeg[T])
			if err != nil {
				return nil, err
			}
			gb, err = sumToShape(gb, bs)
			return []*Tensor[T]{ga, gb}, err
		})
}

// Atan2 is the method form of Atan2.
func (a *Tensor[T]) Atan2(b *Tensor[T]) (*Tensor[T], error) { return Atan2(a, b) }

// atan2Denom returns a²+b² over the broadcast shape.
func atan2Denom[T DType](a, b *Tensor[T]) (*Tensor[T], error) {
	a2, err := binaryOp(nil, a, a, arith[T]().mul)
	if err != nil {
		return nil, err
	}
	b2, err := binaryOp(nil, b, b, arith[T]().mul)
	if err != nil {
		return nil, err
	}
	return binaryOp(nil, a2, b2, arith[T]().add)
}

// Lerp returns start + weight*(end-start) with three-way broadcasting
// (aten::lerp.Tensor). Backward: dstart = g*(1-w), dend = g*w,
// dweight = g*(end-start), each summed back to its input shape.
func Lerp[T DType](start, end, weight *Tensor[T]) (*Tensor[T], error) {
	ss, es, ws := start.Impl.Sizes, end.Impl.Sizes, weight.Impl.Sizes
	return record("Lerp", []*Tensor[T]{start, end, weight},
		func() (*Tensor[T], error) {
			diff, err := binaryOp(nil, end, start, arith[T]().sub)
			if err != nil {
				return nil, err
			}
			prod, err := binaryOp(nil, weight, diff, arith[T]().mul)
			if err != nil {
				return nil, err
			}
			return binaryOp(nil, start, prod, arith[T]().add)
		},
		func(g, _ *Tensor[T]) ([]*Tensor[T], error) {
			diff, err := binaryOp(nil, end, start, arith[T]().sub)
			if err != nil {
				return nil, err
			}
			omw, err := unary(weight, func(v T) T { return fromFloat64[T](1 - asFloat64(v)) })
			if err != nil {
				return nil, err
			}
			gs, err := binaryOp(nil, g, omw, arith[T]().mul)
			if err != nil {
				return nil, err
			}
			ge, err := binaryOp(nil, g, weight, arith[T]().mul)
			if err != nil {
				return nil, err
			}
			gw, err := binaryOp(nil, g, diff, arith[T]().mul)
			if err != nil {
				return nil, err
			}
			if gs, err = sumToShape(gs, ss); err != nil {
				return nil, err
			}
			if ge, err = sumToShape(ge, es); err != nil {
				return nil, err
			}
			if gw, err = sumToShape(gw, ws); err != nil {
				return nil, err
			}
			return []*Tensor[T]{gs, ge, gw}, nil
		})
}

// Lerp is the method form of Lerp (torch Tensor.lerp(end, weight)).
func (start *Tensor[T]) Lerp(end, weight *Tensor[T]) (*Tensor[T], error) {
	return Lerp(start, end, weight)
}

// scaleByValue multiplies every element by scalar v.
func scaleByValue[T DType](x *Tensor[T], v T) (*Tensor[T], error) {
	return unary(x, func(e T) T { return scaleFloat(e, asFloat64(v)) })
}

// AddCMul returns input + value*t1*t2 with broadcasting
// (aten::addcmul). Backward: dinput = g, dt1 = g*value*t2,
// dt2 = g*value*t1.
func AddCMul[T DType](input, t1, t2 *Tensor[T], value T) (*Tensor[T], error) {
	is, as, bs := input.Impl.Sizes, t1.Impl.Sizes, t2.Impl.Sizes
	return record("AddCMul", []*Tensor[T]{input, t1, t2},
		func() (*Tensor[T], error) {
			p, err := binaryOp(nil, t1, t2, arith[T]().mul)
			if err != nil {
				return nil, err
			}
			p, err = scaleByValue(p, value)
			if err != nil {
				return nil, err
			}
			return binaryOp(nil, input, p, arith[T]().add)
		},
		func(g, _ *Tensor[T]) ([]*Tensor[T], error) {
			gv, err := scaleByValue(g, value)
			if err != nil {
				return nil, err
			}
			gi, err := sumToShape(g, is)
			if err != nil {
				return nil, err
			}
			ga, err := binaryOp(nil, gv, t2, arith[T]().mul)
			if err != nil {
				return nil, err
			}
			if ga, err = sumToShape(ga, as); err != nil {
				return nil, err
			}
			gb, err := binaryOp(nil, gv, t1, arith[T]().mul)
			if err != nil {
				return nil, err
			}
			if gb, err = sumToShape(gb, bs); err != nil {
				return nil, err
			}
			return []*Tensor[T]{gi, ga, gb}, nil
		},
		// jvp：ti + value·(tt1·t2 + t1·tt2)（value 标量槽闭包覆盖）。
		func(ins, tans []*Tensor[T], o *Tensor[T]) (*Tensor[T], error) {
			return jvpAffineComposite(ins, tans, value, false)
		})
}

// AddCMul is the method form of AddCMul (torch Tensor.addcmul(t1, t2, value)).
func (input *Tensor[T]) AddCMul(t1, t2 *Tensor[T], value T) (*Tensor[T], error) {
	return AddCMul(input, t1, t2, value)
}

// AddCDiv returns input + value*t1/t2 with broadcasting (aten::addcdiv).
// Backward: dinput = g, dt1 = g*value/t2, dt2 = -g*value*t1/t2².
func AddCDiv[T DType](input, t1, t2 *Tensor[T], value T) (*Tensor[T], error) {
	is, as, bs := input.Impl.Sizes, t1.Impl.Sizes, t2.Impl.Sizes
	return record("AddCDiv", []*Tensor[T]{input, t1, t2},
		func() (*Tensor[T], error) {
			q, err := binaryOp(nil, t1, t2, arith[T]().div)
			if err != nil {
				return nil, err
			}
			q, err = scaleByValue(q, value)
			if err != nil {
				return nil, err
			}
			return binaryOp(nil, input, q, arith[T]().add)
		},
		func(g, _ *Tensor[T]) ([]*Tensor[T], error) {
			gv, err := scaleByValue(g, value)
			if err != nil {
				return nil, err
			}
			gi, err := sumToShape(g, is)
			if err != nil {
				return nil, err
			}
			ga, err := binaryOp(nil, gv, t2, arith[T]().div)
			if err != nil {
				return nil, err
			}
			if ga, err = sumToShape(ga, as); err != nil {
				return nil, err
			}
			t2sq, err := binaryOp(nil, t2, t2, arith[T]().mul)
			if err != nil {
				return nil, err
			}
			num, err := binaryOp(nil, gv, t1, arith[T]().mul)
			if err != nil {
				return nil, err
			}
			gb, err := binaryOp(nil, num, t2sq, arith[T]().div)
			if err != nil {
				return nil, err
			}
			gb, err = unary(gb, fnNeg[T])
			if err != nil {
				return nil, err
			}
			if gb, err = sumToShape(gb, bs); err != nil {
				return nil, err
			}
			return []*Tensor[T]{gi, ga, gb}, nil
		},
		// jvp：ti + value·(tt1/t2 − t1·tt2/t2²)（分母三支探针钉；value 标量
		// 槽无切线，闭包覆盖注册表）。
		func(ins, tans []*Tensor[T], o *Tensor[T]) (*Tensor[T], error) {
			return jvpAffineComposite(ins, tans, value, true)
		})
}

// AddCDiv is the method form of AddCDiv (torch Tensor.addcdiv(t1, t2, value)).
func (input *Tensor[T]) AddCDiv(t1, t2 *Tensor[T], value T) (*Tensor[T], error) {
	return AddCDiv(input, t1, t2, value)
}

// fnFmod returns the C-style remainder a - trunc(a/b)*b (math.Mod for floats,
// % for int64 which truncates like fmod).
func fnFmod[T DType](a, b T) T {
	if x, ok := any(a).(int64); ok {
		return any(x % any(b).(int64)).(T)
	}
	return floatKernel2(a, b, math.Mod)
}

// Fmod returns the elementwise truncated remainder with broadcasting
// (aten::fmod.Tensor). Backward: da = g, db = -trunc(a/b)·g (torch 2.11
// golden parity钉；旧探针"divisor 非 可微"不成立于 2.11。Remainder 用
// floor 变体)。
func (t *Tensor[T]) Fmod(b *Tensor[T]) (*Tensor[T], error) {
	as := t.Impl.Sizes
	bs := b.Impl.Sizes
	return record("Fmod", []*Tensor[T]{t, b},
		func() (*Tensor[T], error) { return binaryOp(nil, t, b, fnFmod[T]) },
		func(g, _ *Tensor[T]) ([]*Tensor[T], error) {
			ga, err := sumToShape(g, as)
			if err != nil {
				return nil, err
			}
			// torch fmod backward: db = -trunc(a/b)·g（golden 对拍钉：
			// floor 变体在负数半区 50% 不符，trunc 全量一致）。
			q, err := binaryOp(nil, t, b, func(x, y T) T {
				return fromFloat64[T](math.Trunc(asFloat64(x) / asFloat64(y)))
			})
			if err != nil {
				return nil, err
			}
			gb, err := binaryOp(nil, g, q, arith[T]().mul)
			if err != nil {
				return nil, err
			}
			gb, err = unary(gb, fnNeg[T])
			if err != nil {
				return nil, err
			}
			if gb, err = sumToShape(gb, bs); err != nil {
				return nil, err
			}
			return []*Tensor[T]{ga, gb}, err
		})
}

// Fmod is the function form of (*Tensor[T]).Fmod.
func Fmod[T DType](t, b *Tensor[T]) (*Tensor[T], error) { return t.Fmod(b) }

// fnRemainder returns Python-style floor remainder a - floor(a/b)*b.
func fnRemainder[T DType](a, b T) T {
	af, bf := asFloat64(a), asFloat64(b)
	return fromFloat64[T](af - math.Floor(af/bf)*bf)
}

// Remainder returns the elementwise floor remainder with broadcasting
// (aten::remainder.Tensor). Backward: da = g, db = -g*floor(a/b).
func (t *Tensor[T]) Remainder(b *Tensor[T]) (*Tensor[T], error) {
	as, bs := t.Impl.Sizes, b.Impl.Sizes
	return record("Remainder", []*Tensor[T]{t, b},
		func() (*Tensor[T], error) { return binaryOp(nil, t, b, fnRemainder[T]) },
		func(g, _ *Tensor[T]) ([]*Tensor[T], error) {
			ga, err := sumToShape(g, as)
			if err != nil {
				return nil, err
			}
			q, err := binaryOp(nil, t, b, func(x, y T) T {
				return floatKernel2(x, y, func(p, s float64) float64 { return math.Floor(p / s) })
			})
			if err != nil {
				return nil, err
			}
			gb, err := binaryOp(nil, g, q, arith[T]().mul)
			if err != nil {
				return nil, err
			}
			gb, err = unary(gb, fnNeg[T])
			if err != nil {
				return nil, err
			}
			if gb, err = sumToShape(gb, bs); err != nil {
				return nil, err
			}
			return []*Tensor[T]{ga, gb}, nil
		})
}

// Remainder is the function form of (*Tensor[T]).Remainder.
func Remainder[T DType](t, b *Tensor[T]) (*Tensor[T], error) { return t.Remainder(b) }

// Exp2 returns 2^t elementwise (aten::exp2). Backward: g*ln2*out.
func (t *Tensor[T]) Exp2() (*Tensor[T], error) {
	return record("Exp2", []*Tensor[T]{t},
		func() (*Tensor[T], error) { return unary(t, func(v T) T { return floatKernel(v, math.Exp2) }) },
		func(g, out *Tensor[T]) ([]*Tensor[T], error) {
			ga, err := binaryOp(nil, g, out, arith[T]().mul)
			if err != nil {
				return nil, err
			}
			ga, err = unary(ga, func(v T) T { return scaleFloat(v, math.Ln2) })
			return []*Tensor[T]{ga}, err
		})
}

// Exp2 is the function form of (*Tensor[T]).Exp2.
func Exp2[T DType](t *Tensor[T]) (*Tensor[T], error) { return t.Exp2() }

// Log1p returns ln(1+t) elementwise (aten::log1p). Backward: g/(1+t).
func (t *Tensor[T]) Log1p() (*Tensor[T], error) {
	return record("Log1p", []*Tensor[T]{t},
		func() (*Tensor[T], error) { return unary(t, func(v T) T { return floatKernel(v, math.Log1p) }) },
		func(g, _ *Tensor[T]) ([]*Tensor[T], error) {
			den, err := addOneTensor(t)
			if err != nil {
				return nil, err
			}
			ga, err := binaryOp(nil, g, den, arith[T]().div)
			return []*Tensor[T]{ga}, err
		})
}

// Log1p is the function form of (*Tensor[T]).Log1p.
func Log1p[T DType](t *Tensor[T]) (*Tensor[T], error) { return t.Log1p() }

// Expm1 returns e^t - 1 elementwise (aten::expm1). Backward: g*(out+1).
func (t *Tensor[T]) Expm1() (*Tensor[T], error) {
	return record("Expm1", []*Tensor[T]{t},
		func() (*Tensor[T], error) { return unary(t, func(v T) T { return floatKernel(v, math.Expm1) }) },
		func(g, out *Tensor[T]) ([]*Tensor[T], error) {
			den, err := addOneTensor(out)
			if err != nil {
				return nil, err
			}
			ga, err := binaryOp(nil, g, den, arith[T]().mul)
			return []*Tensor[T]{ga}, err
		})
}

// Expm1 is the function form of (*Tensor[T]).Expm1.
func Expm1[T DType](t *Tensor[T]) (*Tensor[T], error) { return t.Expm1() }

// addOneTensor returns t+1 elementwise.
func addOneTensor[T DType](t *Tensor[T]) (*Tensor[T], error) {
	return unary(t, func(v T) T { return floatKernel(v, func(f float64) float64 { return f + 1 }) })
}

// Hypot returns sqrt(a²+b²) elementwise with broadcasting (aten::hypot).
// Backward: da = g*a/out, db = g*b/out.
func Hypot[T DType](a, b *Tensor[T]) (*Tensor[T], error) {
	as, bs := a.Impl.Sizes, b.Impl.Sizes
	return record("Hypot", []*Tensor[T]{a, b},
		func() (*Tensor[T], error) {
			return binaryOp(nil, a, b, func(x, y T) T { return floatKernel2(x, y, math.Hypot) })
		},
		func(g, out *Tensor[T]) ([]*Tensor[T], error) {
			ga, err := binaryOp(nil, g, a, arith[T]().mul)
			if err != nil {
				return nil, err
			}
			ga, err = binaryOp(nil, ga, out, arith[T]().div)
			if err != nil {
				return nil, err
			}
			if ga, err = sumToShape(ga, as); err != nil {
				return nil, err
			}
			gb, err := binaryOp(nil, g, b, arith[T]().mul)
			if err != nil {
				return nil, err
			}
			gb, err = binaryOp(nil, gb, out, arith[T]().div)
			if err != nil {
				return nil, err
			}
			if gb, err = sumToShape(gb, bs); err != nil {
				return nil, err
			}
			return []*Tensor[T]{ga, gb}, nil
		})
}

// Hypot is the method form of Hypot.
func (a *Tensor[T]) Hypot(b *Tensor[T]) (*Tensor[T], error) { return Hypot(a, b) }

// ClampMin clamps to at least min (aten::clamp_min). Backward passes the
// gradient only where self > min (strict, matching Clamp).
func (t *Tensor[T]) ClampMin(min T) (*Tensor[T], error) {
	if GPUHook != nil && GPUHook.ClampMin != nil {
		if af, ok := any(t).(*Tensor[float32]); ok {
			if out, handled, err := GPUHook.ClampMin(af, asFloat64(min)); handled {
				if err != nil {
					return nil, err
				}
				return any(out).(*Tensor[T]), nil
			}
		}
	}
	return record("ClampMin", []*Tensor[T]{t},
		func() (*Tensor[T], error) {
			if out, ok := unaryFast(t, unClampMin, min, zeroTyped[T]()); ok {
				return out, nil
			}
			return unary(t, func(v T) T {
				if gtAny(any(min), any(v)) {
					return min
				}
				return v
			})
		},
		func(g, _ *Tensor[T]) ([]*Tensor[T], error) {
			if graphingBackward() {
				// 二阶：maskGrad（同 Clamp；闭区间 x>=min 掩码，二阶 = 0）。
				return maskGrad("ClampMinGradM", g, t, func(gg, xx *Tensor[T]) (*Tensor[T], error) {
					return binaryOp(nil, gg, xx, func(a, x T) T {
						if gtAny(any(x), any(min)) || eqAny(any(x), any(min)) {
							return a
						}
						return zeroTyped[T]()
					})
				})
			}
			ga, err := binaryOp(nil, g, t, func(a, x T) T {
				// torch hardtanh_backward 闭区间：x==min 过梯度（clamp_min
				// golden 对拍钉 x=−0.5 → 1.0）。
				if gtAny(any(x), any(min)) || eqAny(any(x), any(min)) {
					return a
				}
				return zeroTyped[T]()
			})
			return []*Tensor[T]{ga}, err
		})
}

// ClampMin is the function form of (*Tensor[T]).ClampMin.
func ClampMin[T DType](t *Tensor[T], min T) (*Tensor[T], error) { return t.ClampMin(min) }

// ClampMax clamps to at most max (aten::clamp_max). Backward passes the
// gradient only where self < max (strict, per torch).
func (t *Tensor[T]) ClampMax(max T) (*Tensor[T], error) {
	return record("ClampMax", []*Tensor[T]{t},
		func() (*Tensor[T], error) {
			if out, ok := unaryFast(t, unClampMax, zeroTyped[T](), max); ok {
				return out, nil
			}
			return unary(t, func(v T) T {
				if gtAny(any(v), any(max)) {
					return max
				}
				return v
			})
		},
		func(g, _ *Tensor[T]) ([]*Tensor[T], error) {
			if graphingBackward() {
				// 二阶：maskGrad（同 Clamp；闭区间 x<=max 掩码，二阶 = 0）。
				return maskGrad("ClampMaxGradM", g, t, func(gg, xx *Tensor[T]) (*Tensor[T], error) {
					return binaryOp(nil, gg, xx, func(a, x T) T {
						if ltAny(any(x), any(max)) || eqAny(any(x), any(max)) {
							return a
						}
						return zeroTyped[T]()
					})
				})
			}
			ga, err := binaryOp(nil, g, t, func(a, x T) T {
				// torch hardtanh_backward 闭区间：x==max 过梯度（Clamp 同款）。
				if ltAny(any(x), any(max)) || eqAny(any(x), any(max)) {
					return a
				}
				return zeroTyped[T]()
			})
			return []*Tensor[T]{ga}, err
		})
}

// ClampMax is the function form of (*Tensor[T]).ClampMax.
func ClampMax[T DType](t *Tensor[T], max T) (*Tensor[T], error) { return t.ClampMax(max) }

// PowS raises self to a scalar exponent (aten::pow.Scalar) by broadcasting
// the scalar to a constant 0-dim tensor and reusing the tensor Pow node,
// so the gradient flows only to self.
func (t *Tensor[T]) PowS(exponent T) (*Tensor[T], error) {
	return t.Pow(scalarTensor(exponent))
}

// PowS is the function form of (*Tensor[T]).PowS.
func PowS[T DType](t *Tensor[T], exponent T) (*Tensor[T], error) { return t.PowS(exponent) }

// LogAddExp returns log(exp(a)+exp(b)) elementwise with broadcasting
// (aten::logaddexp), computed stably as max+log1p(exp(-|a-b|)).
// Backward: da = g*σ(a-b), db = g*σ(b-a).
func LogAddExp[T DType](a, b *Tensor[T]) (*Tensor[T], error) {
	as, bs := a.Impl.Sizes, b.Impl.Sizes
	return record("LogAddExp", []*Tensor[T]{a, b},
		func() (*Tensor[T], error) {
			return binaryOp(nil, a, b, func(x, y T) T {
				return floatKernel2(x, y, func(p, q float64) float64 {
					return max(p, q) + math.Log1p(expF64(-math.Abs(p-q)))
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

// LogAddExp is the method form of LogAddExp.
func (a *Tensor[T]) LogAddExp(b *Tensor[T]) (*Tensor[T], error) { return LogAddExp(a, b) }

// sigmoidF is the logistic function.
func sigmoidF(x float64) float64 { return 1 / (1 + expF64(-x)) }

// Softplus returns log(1+exp(x)) elementwise (aten::softplus, β=1,
// threshold=20): above the threshold it switches to x to keep the gradient
// exact and the value finite (aten softplus convention). Backward: g*σ(x),
// 1 above the threshold.
func (t *Tensor[T]) Softplus() (*Tensor[T], error) {
	if GPUHook != nil && GPUHook.Unary != nil {
		if out, handled, err := gpuDispatchNamed1(t, "softplus", GPUHook.Unary); handled {
			return out, err
		}
	}
	return record("Softplus", []*Tensor[T]{t},
		func() (*Tensor[T], error) {
			return unary(t, func(v T) T {
				return floatKernel(v, func(x float64) float64 {
					if x > 20 {
						return x
					}
					return math.Log1p(expF64(x))
				})
			})
		},
		func(g, _ *Tensor[T]) ([]*Tensor[T], error) {
			if graphingBackward() {
				// create_graph：df = σ(x) = 1/(1+exp(−x)) 复合（阈值支除外，
				// x>20 处 fused 给精确 g、复合给 1−ε——容差钉值在案）。
				e, err := t.Neg()
				if err != nil {
					return nil, err
				}
				es, err := e.Exp()
				if err != nil {
					return nil, err
				}
				sig, err := es.AddS(oneTyped[T]())
				if err != nil {
					return nil, err
				}
				inv, err := sig.Reciprocal()
				if err != nil {
					return nil, err
				}
				ga, err := g.Mul(inv)
				return []*Tensor[T]{ga}, err
			}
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

// Softplus is the function form of (*Tensor[T]).Softplus.
func Softplus[T DType](t *Tensor[T]) (*Tensor[T], error) { return t.Softplus() }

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

// Asinh is the function form of (*Tensor[T]).Asinh.
func Asinh[T DType](t *Tensor[T]) (*Tensor[T], error) { return t.Asinh() }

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

// Acosh is the function form of (*Tensor[T]).Acosh.
func Acosh[T DType](t *Tensor[T]) (*Tensor[T], error) { return t.Acosh() }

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

// Atanh is the function form of (*Tensor[T]).Atanh.
func Atanh[T DType](t *Tensor[T]) (*Tensor[T], error) { return t.Atanh() }

// checkDomain validates every element against an inverse-trig domain.
func checkDomain[T DType](t *Tensor[T], name string, ok func(float64) bool) error {
	for v := range t.IterSeq() {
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
	as := t.Impl.Sizes
	// 除零是硬错误（torch 抛错），在进入 graph 前统一校验。
	for v := range b.IterSeq() {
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

// FloorDivide is the function form of (*Tensor[T]).FloorDivide.
func FloorDivide[T DType](t, b *Tensor[T]) (*Tensor[T], error) { return t.FloorDivide(b) }

// binaryOp is the package-internal spelling of BinaryOp (extension packages
// call the exported form); thin shell keeps in-package call sites unchanged.
func binaryOp[T DType](dst, a, b *Tensor[T], f func(T, T) T) (*Tensor[T], error) {
	return BinaryOp(dst, a, b, f)
}

// asFloat64 is the package-internal spelling of AsFloat64.
func asFloat64[T DType](v T) float64 { return AsFloat64(v) }

// fromFloat64 is the package-internal spelling of FromFloat64.
func fromFloat64[T DType](f float64) T { return FromFloat64[T](f) }
