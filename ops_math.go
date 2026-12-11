package gotorch

import (
	"fmt"
	"math"
)

// numOps is the numeric kernel set for float32/float64/int64. DType also
// admits bool; arithmetic on bool rejects at runtime via invalidType.
type numOps[T DType] struct {
	add, sub, mul, div func(T, T) T
}

// arith returns the arithmetic kernel for T; bool errors.
func Arith[T DType]() numOps[T] {
	switch any([]T(nil)).(type) {
	case []float32:
		return wrapOps[T](binary(func(a, b float32) float32 { return a + b }),
			binary(func(a, b float32) float32 { return a - b }),
			binary(func(a, b float32) float32 { return a * b }),
			binary(func(a, b float32) float32 { return a / b }))
	case []float64:
		return wrapOps[T](binary(func(a, b float64) float64 { return a + b }),
			binary(func(a, b float64) float64 { return a - b }),
			binary(func(a, b float64) float64 { return a * b }),
			binary(func(a, b float64) float64 { return a / b }))
	case []int64:
		return wrapOps[T](binary(func(a, b int64) int64 { return a + b }),
			binary(func(a, b int64) int64 { return a - b }),
			binary(func(a, b int64) int64 { return a * b }),
			binary(func(a, b int64) int64 { return a / b }))
	case []complex128:
		return wrapOps[T, complex128](binary(func(a, b complex128) complex128 { return a + b }),
			binary(func(a, b complex128) complex128 { return a - b }),
			binary(func(a, b complex128) complex128 { return a * b }),
			binary(func(a, b complex128) complex128 { return a / b }))
	case []complex64:
		return wrapOps[T, complex64](binary(func(a, b complex64) complex64 { return a + b }),
			binary(func(a, b complex64) complex64 { return a - b }),
			binary(func(a, b complex64) complex64 { return a * b }),
			binary(func(a, b complex64) complex64 { return a / b }))
	case []Float16, []BFloat16:
		// torch CPU half/bfloat16 semantics: decode → f32 compute → RNE
		// encode (2.4.0 probe: all 2000 random add/sub/mul/div values match
		// the f32-compute model bit-for-bit).
		if _, isF16 := any(zeroTyped[T]()).(Float16); isF16 {
			return halfNumOps[T](
				func(f float32) T { return any(F16(f)).(T) },
				func(v T) float32 { return any(v).(Float16).Float32() },
			)
		}
		return halfNumOps[T](
			func(f float32) T { return any(BF16(f)).(T) },
			func(v T) float32 { return any(v).(BFloat16).Float32() },
		)
	default:

		panic(fmt.Errorf("%w: arithmetic on bool", ErrShapeMismatch))
	}
}

// wrapOps upcasts concrete kernels into the generic struct.
func wrapOps[T DType, F float32 | float64 | int64 | complex64 | complex128](add, sub, mul, div func(F, F) F) numOps[T] {
	return numOps[T]{
		add: func(a, b T) T { return any(add(any(a).(F), any(b).(F))).(T) },
		sub: func(a, b T) T { return any(sub(any(a).(F), any(b).(F))).(T) },
		mul: func(a, b T) T { return any(mul(any(a).(F), any(b).(F))).(T) },
		div: func(a, b T) T { return any(div(any(a).(F), any(b).(F))).(T) },
	}
}

// binary adapts a concrete op to the generic signature.
func binary[F float32 | float64 | int64 | complex64 | complex128](f func(F, F) F) func(F, F) F {
	return f
}

// halfNumOps builds the half/bfloat16 numOps: each op decodes both operands
// to f32, applies the f32 kernel, and re-encodes with RNE.
func halfNumOps[T DType](enc func(float32) T, dec func(T) float32) numOps[T] {
	mk := func(op binOpCode) func(T, T) T {
		f := halfBin(op)
		return func(a, b T) T { return enc(f(dec(a), dec(b))) }
	}
	return numOps[T]{add: mk(opAdd), sub: mk(opSub), mul: mk(opMul), div: mk(opDiv)}
}

// halfBin dispatches one half/bfloat16 arithmetic op on float32 values
// (decode→compute→encode ordering lives in halfNumOps).
func halfBin(op binOpCode) func(float32, float32) float32 {
	return func(a, b float32) float32 {
		switch op {
		case opAdd:
			return a + b
		case opSub:
			return a - b
		case opMul:
			return a * b
		default:
			return a / b
		}
	}
}

// halfName is the torch dtype name of the half flavor T ("Half"/"BFloat16")
// for parity-reject messages.
func halfName[T DType]() string {
	if _, ok := any(zeroTyped[T]()).(Float16); ok {
		return "Half"
	}
	return "BFloat16"
}

// isHalfT reports whether T is a half flavor (Float16/BFloat16); composite
// kernels branch on it to mirror torch's half-domain arithmetic.
func isHalfT[T DType]() bool {
	switch any(zeroTyped[T]()).(type) {
	case Float16, BFloat16:
		return true
	}
	return false
}

// divScalar returns a closure dividing each input by den (numeric T; half
// flavors scale in f32 and round back RNE, torch mean semantics).
func divScalar[T DType](den int) func(T) T {
	switch any([]T(nil)).(type) {
	case []float32:
		d := float32(den)
		return func(v T) T { return any(float32(any(v).(float32)) / d).(T) }
	case []float64:
		d := float64(den)
		return func(v T) T { return any(any(v).(float64) / d).(T) }
	case []int64:
		d := int64(den)
		return func(v T) T { return any(any(v).(int64) / d).(T) }
	case []Float16:
		d := float64(den)
		return func(v T) T { return any(F16(float32(float64(any(v).(Float16).Float32()) / d))).(T) }
	case []BFloat16:
		d := float64(den)
		return func(v T) T { return any(BF16(float32(float64(any(v).(BFloat16).Float32()) / d))).(T) }
	default:
		return func(T) T { return zeroTyped[T]() }
	}
}

// zeroTyped returns the zero value of T.
func ZeroTyped[T DType]() T { var zero T; return zero }

// gtAny compares two boxed numerics (half flavors decode to f32 first).
func gtAny(a, b any) bool {
	switch x := a.(type) {
	case Float16:
		return x.Float32() > halfToF32Val(b)
	case BFloat16:
		return x.Float32() > halfToF32Val(b)
	case float32:
		return x > b.(float32)
	case float64:
		return x > b.(float64)
	case int64:
		return x > b.(int64)
	default:
		return false
	}
}

// halfToF32Val decodes a boxed half flavor to float32 (comparison kernels
// run in f32; other boxed types never reach this path).
func halfToF32Val(v any) float32 {
	switch x := v.(type) {
	case Float16:
		return x.Float32()
	case BFloat16:
		return x.Float32()
	default:
		return 0
	}
}

// fnExp returns exp for numeric T.
func fnExp[T DType](v T) T { return floatKernel(v, math.Exp) }

// fnLog returns ln for numeric T.
func fnLog[T DType](v T) T { return floatKernel(v, math.Log) }

// fnSqrt returns sqrt for numeric T.
func fnSqrt[T DType](v T) T { return floatKernel(v, math.Sqrt) }

// floatKernel applies a float64 kernel to one numeric value. Half flavors
// decode to f32, run the kernel on the exact f32 value, and RNE-encode back
// through f32 — R1 arith 的 decode→compute→encode 惯例。torch 2.4.0 探针：
// exp/expm1/log/log1p/log2/log10/sqrt/rsqrt/三角/双曲/erf/sigmoid/softplus/
// silu/mish/celu/hard*/shrink/round 族在 512 randn 值上与本模型逐位一致
// （NaN 语义一致；gelu/log_softmax 有 sleef 边界差异，见探针报告）。
func floatKernel[T DType](v T, f func(float64) float64) T {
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
		var zero T
		return zero
	}
}

// fnAbs returns |v| (half flavors compute in f32: decode, abs, RNE encode —
// probe: abs keeps NaN payload, −0→+0).
func fnAbs[T DType](v T) T {
	switch x := any(v).(type) {
	case Float16:
		return any(F16(float32(math.Abs(float64(x.Float32()))))).(T)
	case BFloat16:
		return any(BF16(float32(math.Abs(float64(x.Float32()))))).(T)
	case float32:
		return any(absF(float64(x), func(y float64) float32 { return float32(y) })).(T)
	case float64:
		return any(math.Abs(x)).(T)
	case int64:
		if x < 0 {
			return any(-x).(T)
		}
		return any(x).(T)
	default:
		var zero T
		return zero
	}
}

// fnNeg returns -v (half flavors flip the sign bit via f32: probe
// neg(−0)=+0, neg(Inf)=−Inf).
func fnNeg[T DType](v T) T {
	switch x := any(v).(type) {
	case Float16:
		return any(F16(-x.Float32())).(T)
	case BFloat16:
		return any(BF16(-x.Float32())).(T)
	case float32:
		return any(-x).(T)
	case float64:
		return any(-x).(T)
	case int64:
		return any(-x).(T)
	default:
		var zero T
		return zero
	}
}

// fnRelu returns max(v,0)（half 走 clamp_min 语义保留 −0，torch relu(−0)=−0
// 探针钉；NaN 传播）。
func fnRelu[T DType](v T) T {
	switch x := any(v).(type) {
	case Float16:
		if x.Float32() < 0 {
			return zeroTyped[T]()
		}
		return v
	case BFloat16:
		if x.Float32() < 0 {
			return zeroTyped[T]()
		}
		return v
	case float32:
		return any(max(x, 0)).(T)
	case float64:
		return any(max(x, 0)).(T)
	case int64:
		return any(max(x, 0)).(T)
	default:
		var zero T
		return zero
	}
}

// absF is a small helper avoiding importing math for one call.
func absF(v float64, conv func(float64) float32) float32 {
	return conv(math.Abs(v))
}

// FloatPowerS raises t to a scalar exponent with torch's float_power f64
// promotion (aten::float_power.Scalar: the result dtype is always float64,
// int inputs included). This repo's DType is compile-time fixed, so the f64
// kernel runs in float64 and writes back into T — a documented divergence:
// float32 T rounds torch's f64 result to f32; int64 T truncates fractional
// results on write-back (torch would keep 4^0.5=2 as f64 2.0; here int64 2).
// Differentiable in t (d/dt = e·t^(e-1), Pow.Scalar's rule) via Custom.
func FloatPowerS[T DType](t *Tensor[T], exponent float64) (*Tensor[T], error) {
	return record("FloatPowerS", []*Tensor[T]{t},
		func() (*Tensor[T], error) {
			data := make([]T, t.Impl.Numel)
			i := 0
			for v := range t.IterSeq() {
				data[i] = fromFloat64[T](math.Pow(asFloat64(v), exponent))
				i++
			}
			return contigLike(t, data), nil
		},
		func(g, out *Tensor[T]) ([]*Tensor[T], error) {
			ga := make([]T, t.Impl.Numel)
			i := 0
			for v := range t.IterSeq() {
				// d/dt t^e = e * t^(e-1) = e * out / t (t≠0)
				tf := asFloat64(v)
				var d float64
				if tf != 0 {
					d = exponent * asFloat64(out.Impl.Data[i]) / tf
				} else if exponent == 1 {
					d = 1
				}
				ga[i] = fromFloat64[T](asFloat64(g.Impl.Data[g.Impl.Offset+i]) * d)
				i++
			}
			return []*Tensor[T]{contigLike(t, ga)}, nil
		})
}

// FloatPowerS is the method form of FloatPowerS.
func (t *Tensor[T]) FloatPowerS(exponent float64) (*Tensor[T], error) {
	return FloatPowerS(t, exponent)
}

// FloatPower raises t to e elementwise with broadcasting and float_power
// semantics (aten::float_power.Tensor_Tensor). Same promotion note as
// FloatPowerS: torch returns f64; here the f64 kernel (math.Pow, not the
// int64 integer ipow Pow uses) writes back into T. Differentiable with the
// Pow.Tensor_Tensor rules: dt = g·e·t^(e-1), de = g·out·ln(t).
func FloatPower[T DType](t, e *Tensor[T]) (*Tensor[T], error) {
	return record("FloatPower", []*Tensor[T]{t, e},
		func() (*Tensor[T], error) {
			shape, err := broadcastShapes(t.Impl.Sizes, e.Impl.Sizes)
			if err != nil {
				return nil, fmt.Errorf("float_power: %w", err)
			}
			it := broadcastImpls(shape, t)
			ie := broadcastImpls(shape, e)
			data := make([]T, product(shape))
			for i := range data {
				data[i] = fromFloat64[T](math.Pow(
					asFloat64(it.Data[broadcastIndex(it, shape, i)]),
					asFloat64(ie.Data[broadcastIndex(ie, shape, i)])))
			}
			res := &Tensor[T]{Impl: &TensorImpl[T]{Data: data}}
			if err := res.Impl.SetSizesAndStrides(shape, nil); err != nil {
				return nil, err
			}
			return res, nil
		},
		func(g, out *Tensor[T]) ([]*Tensor[T], error) {
			shape, _ := broadcastShapes(t.Impl.Sizes, e.Impl.Sizes)
			gt := make([]T, t.Impl.Numel)
			ge := make([]T, e.Impl.Numel)
			it := broadcastImpls(shape, t)
			ie := broadcastImpls(shape, e)
			for i := range product(shape) {
				f := broadcastIndex(it, shape, i)
				fi := broadcastIndex(ie, shape, i)
				gOf := asFloat64(g.Impl.Data[g.Impl.Offset+i])
				tf := asFloat64(it.Data[f])
				ef := asFloat64(ie.Data[fi])
				// sum-to-shape: accumulate by flat position of each input.
				gt[f%len(gt)] = fromFloat64[T](asFloat64(gt[f%len(gt)]) + gOf*ef*math.Pow(tf, ef-1))
				ge[fi%len(ge)] = fromFloat64[T](asFloat64(ge[fi%len(ge)]) + gOf*asFloat64(out.Impl.Data[out.Impl.Offset+i])*math.Log(tf))
			}
			return []*Tensor[T]{contigLike(t, gt), contigLike(e, ge)}, nil
		})
}

// FloatPower is the method form of FloatPower.
func (t *Tensor[T]) FloatPower(e *Tensor[T]) (*Tensor[T], error) { return FloatPower(t, e) }

// FloatPowerTS raises a scalar base to each element of e with float_power
// semantics (aten::float_power.Scalar, s^e). torch 提升到 f64——本仓库 DType
// 编译期定长，f64 内核写回 T（与 FloatPowerS 同一已记录 divergence）。可微性
// 挂在 e（d/de = g·s^e·ln s），标量底数为常数——复用 FloatPower 的 Tensor
// 节点即可：把 s 包成 0-dim 张量走 FloatPower（对 s 侧求 0 梯度并丢弃）。
func FloatPowerTS[T DType](e *Tensor[T], s float64) (*Tensor[T], error) {
	return FloatPower(scalarTensor(fromFloat64[T](s)), e)
}

// FloatPowerTS is the method form of FloatPowerTS (exponent receiver).
func (e *Tensor[T]) FloatPowerTS(s float64) (*Tensor[T], error) { return FloatPowerTS(e, s) }

// FloatPowerTInplace raises t to e elementwise in place
// (aten::float_power_.Tensor). torch 拒绝非 f64 self（`the base given to
// float_power_ has dtype Float but the operation's result requires dtype
// Double`——2.12.1 探针钉）；本仓库 DType 定长，沿用 FloatPowerSInplace 的
// 写回 divergence：任意 T 均以 f64 内核算完写回，f32 截断、int64 截断。
func FloatPowerTInplace[T DType](t, e *Tensor[T]) (*Tensor[T], error) {
	return inplaceWrite("float_power_", t, func() (*Tensor[T], error) { return FloatPower(t, e) })
}

// FloatPowerTInplace is the method form of FloatPowerTInplace.
func (t *Tensor[T]) FloatPowerTInplace(e *Tensor[T]) (*Tensor[T], error) {
	return FloatPowerTInplace(t, e)
}

// RemainderS returns the elementwise floor remainder against a scalar
// (aten::remainder.Scalar) by broadcasting it as a 0-dim tensor through
// Remainder 的完整 backward（da=g、db=-g·floor(a/b)，标量侧梯度入图后被
// 丢弃——logic_scalar.go 的 *.Scalar 家族语义）.
func RemainderS[T DType](t *Tensor[T], s T) (*Tensor[T], error) {
	return t.Remainder(scalarTensor(s))
}

// RemainderS is the method form of RemainderS.
func (t *Tensor[T]) RemainderS(s T) (*Tensor[T], error) { return t.Remainder(scalarTensor(s)) }

// FmodS returns the elementwise truncated remainder against a scalar
// (aten::fmod.Scalar)；backward 与 Fmod 一致（仅被除数取 g）.
func FmodS[T DType](t *Tensor[T], s T) (*Tensor[T], error) {
	return t.Fmod(scalarTensor(s))
}

// FmodS is the method form of FmodS.
func (t *Tensor[T]) FmodS(s T) (*Tensor[T], error) { return t.Fmod(scalarTensor(s)) }

// --- remainder.Scalar_Tensor（标量 self；方向 s % t，探针 7%[3,-3] →
// [1,-2]、-7%[3,-3] → [2,-1]；梯度沿 Remainder 完整公式，标量侧丢弃）---

// RemainderST computes the floor remainder s % t elementwise (aten::
// remainder.Scalar_Tensor); 标量位非 leaf（沿 XlogySSelf 先例仅函数形态）.
func RemainderST[T DType](s T, t *Tensor[T]) (*Tensor[T], error) {
	return scalarTensor(s).Remainder(t)
}

// DivModeOut writes the DivMode result into dst (out variant; roundingMode
// "floor"/"trunc").
func DivModeOut[T DType](dst, a, b *Tensor[T], roundingMode string) error {
	res, err := DivMode(a, b, roundingMode)
	if err != nil {
		return err
	}
	_, err = outInto(dst, res)
	return err
}

// DivideModeOut is the divide spelling of DivModeOut (aten::divide.out_mode).
func DivideModeOut[T DType](dst, a, b *Tensor[T], roundingMode string) error {
	return DivModeOut(dst, a, b, roundingMode)
}

// --- Fmax / Fmin（aten::fmax/fmin；IEEE 754 minimum/maximum 语义） ---

// fnFmax keeps the non-NaN side; both NaN → NaN（torch 探针：fmax(NaN,x)=x，
// maximum(NaN,x)=NaN——这是与 Maximum/Minimum 的核心差异）。int64/bool 沿
// torch 直接比较（fmax int = maximum int，探针 [1,5]fmax[3,2]=[3,5]）。
func fnFmax[T DType](a, b T) T {
	if isNaNT(a) {
		return b
	}
	return maxRed(a, b)
}

// fnFmin is the fmin kernel: NaN 一侧被替换，双 NaN → NaN。
func fnFmin[T DType](a, b T) T {
	if isNaNT(a) {
		return b
	}
	return minRed(a, b)
}

// Fmax returns the elementwise IEEE maximum of t and b with broadcasting
// (aten::fmax). NaN 语义与 Maximum 不同：逐位取非 NaN 侧（双 NaN 保留
// NaN）。Backward 走结果分配（torch 探针）：g 落在输出取值的那个输入上
// ——tie 时给 self；一侧 NaN 时给非 NaN 侧（fmax）或非 NaN 侧（fmin 同向）。
func (t *Tensor[T]) Fmax(b *Tensor[T]) (*Tensor[T], error) {
	return fmaxFmin(t, b, true)
}

// Fmax is the function form of (*Tensor[T]).Fmax.
func Fmax[T DType](t, b *Tensor[T]) (*Tensor[T], error) { return t.Fmax(b) }

// Fmin returns the elementwise IEEE minimum (aten::fmin). NaN 语义与
// Minimum 不同，反向同 Fmax 的结果分配规则（tie 给 self）。
func (t *Tensor[T]) Fmin(b *Tensor[T]) (*Tensor[T], error) {
	return fmaxFmin(t, b, false)
}

// Fmin is the function form of (*Tensor[T]).Fmin.
func Fmin[T DType](t, b *Tensor[T]) (*Tensor[T], error) { return t.Fmin(b) }

// fmaxFmin is the shared Fmax/Fmin body; max picks the fmax kernel.
// 探针钉的分配矩阵（y = fmax/fmin(a,b)，两算子同规则，仅比较方向相反）：
//
//	b NaN → 值取 a（双 NaN 也取 a——torch 探针双 NaN grad 落 a）；
//	a NaN、b 非 NaN → 值取 b；
//	均非 NaN：fmax tie→a、a>b→a、b>a→b；fmin tie→a、a<b→a、a>b→b。
func fmaxFmin[T DType](t, b *Tensor[T], max bool) (*Tensor[T], error) {
	as, bs := t.Impl.Sizes, b.Impl.Sizes
	kernel := fnFmax[T]
	if !max {
		kernel = fnFmin[T]
	}
	return record("Fmax", []*Tensor[T]{t, b},
		func() (*Tensor[T], error) { return binaryOp(nil, t, b, kernel) },
		func(g, _ *Tensor[T]) ([]*Tensor[T], error) {
			ga, err := sumToShape(maskedGrad2(g, t, b, func(x, y any) bool {
				return fmaxKeepsA(x, y, max)
			}), as)
			if err != nil {
				return nil, err
			}
			gb, err := sumToShape(maskedGrad2(g, t, b, func(x, y any) bool {
				return fmaxKeepsB(x, y, max)
			}), bs)
			return []*Tensor[T]{ga, gb}, err
		})
}

// fmaxKeepsA reports whether fmax/fmin returns a's value: b NaN（含双 NaN）
// → a；a NaN、b 非 NaN → b；均非 NaN 按比较（tie → a，torch 探针）。
func fmaxKeepsA(a, b any, max bool) bool {
	if isNaNAny(b) {
		return true
	}
	if isNaNAny(a) {
		return false
	}
	if max {
		return geAny(a, b)
	}
	return leAny(a, b)
}

// fmaxKeepsB is the mirror: a NaN、b 非 NaN → b；双 NaN → a（不给 b）；
// 均非 NaN 按严格比较 b>a（tie → a，不给 b）。
func fmaxKeepsB(a, b any, max bool) bool {
	if isNaNAny(a) {
		return !isNaNAny(b)
	}
	if isNaNAny(b) {
		return false
	}
	if max {
		return gtAny(b, a)
	}
	return ltAny(b, a)
}

// --- Gcd / Lcm（aten::gcd/lcm；int64 only，float 报错沿 torch） ---

// fnGcd computes the non-negative greatest common divisor (Euclid); 探针钉
// 特值：gcd(0,x)=|x|、gcd(0,0)=0、负数取模同号（结果非负：gcd(-12,18)=6）。
func fnGcd(a, b int64) int64 {
	a, b = abs64(a), abs64(b)
	for b != 0 {
		a, b = b, a%b
	}
	return a
}

// fnLcm computes the least common multiple; lcm(0,x)=0、lcm(0,0)=0（探针）。
// torch lcm(-4,6)=12（取绝对值语义）。
func fnLcm(a, b int64) int64 {
	if a == 0 || b == 0 {
		return 0
	}
	g := fnGcd(a, b)
	return abs64(a) / g * abs64(b)
}

// abs64 is the int64 absolute value.
func abs64(v int64) int64 {
	if v < 0 {
		return -v
	}
	return v
}

// int64Only rejects non-int64 dtypes with torch's kernel error shape
// （探针：gcd_cpu not implemented for 'Float'/'Double'/'Bool'）.
func int64Only[T DType](name string) error {
	switch any(zeroTyped[T]()).(type) {
	case int64:
		return nil
	default:
		return fmt.Errorf("%w: %s_cpu\" not implemented for non-int dtype", ErrShapeMismatch, name)
	}
}

// Gcd returns the elementwise greatest common divisor with broadcasting
// (aten::gcd). 仅 int64（float/bool 报错沿 torch gcd_cpu 域检查）。
// 不可微：torch gcd 无导数，不挂图。
func (t *Tensor[T]) Gcd(b *Tensor[T]) (*Tensor[T], error) {
	if err := int64Only[T]("gcd"); err != nil {
		return nil, err
	}
	return binaryOp(nil, t, b, func(x, y T) T {
		return any(fnGcd(any(x).(int64), any(y).(int64))).(T)
	})
}

// Gcd is the function form of (*Tensor[T]).Gcd.
func Gcd[T DType](t, b *Tensor[T]) (*Tensor[T], error) { return t.Gcd(b) }

// Lcm returns the elementwise least common multiple with broadcasting
// (aten::lcm). 仅 int64；lcm(0,x)=0（探针）。
func (t *Tensor[T]) Lcm(b *Tensor[T]) (*Tensor[T], error) {
	if err := int64Only[T]("lcm"); err != nil {
		return nil, err
	}
	return binaryOp(nil, t, b, func(x, y T) T {
		return any(fnLcm(any(x).(int64), any(y).(int64))).(T)
	})
}

// Lcm is the function form of (*Tensor[T]).Lcm.
func Lcm[T DType](t, b *Tensor[T]) (*Tensor[T], error) { return t.Lcm(b) }

// --- 本 lane in-place 小件（写 math_misc.go，勿动 inplace_ops.go） ---

// HypotInplace replaces t with hypot(t, b) in place (aten::hypot_). 内核复用
// Hypot；torch 探针：a.hypot_(b) 返回 self、requires_grad 叶子报 in-place
// 错（沿 inplaceGuard）。
func HypotInplace[T DType](t, b *Tensor[T]) (*Tensor[T], error) {
	return inplaceWrite("hypot_", t, func() (*Tensor[T], error) { return t.Hypot(b) })
}

// HypotInplace is the method form of HypotInplace.
func (t *Tensor[T]) HypotInplace(b *Tensor[T]) (*Tensor[T], error) { return HypotInplace(t, b) }

// FloorDivideInplace replaces t with ⌊t/b⌋ in place (aten::floor_divide_).
// 除零错误沿 FloorDivide 前置校验（写回前报错，不产生部分写入）。
func FloorDivideInplace[T DType](t, b *Tensor[T]) (*Tensor[T], error) {
	return inplaceWrite("floor_divide_", t, func() (*Tensor[T], error) { return t.FloorDivide(b) })
}

// FloorDivideInplace is the method form of FloorDivideInplace.
func (t *Tensor[T]) FloorDivideInplace(b *Tensor[T]) (*Tensor[T], error) {
	return FloorDivideInplace(t, b)
}

// CopysignSInplace replaces t with copysign(t, s) in place
// (aten::copysign_.Scalar；W50 只做了 Tensor 版，标量版缺失——本 lane 补齐).
// 探针：copysign_(-2.0) → [-3,-4]，∂/∂s ≡ 0 沿 Copysign。
func CopysignSInplace[T DType](t *Tensor[T], s T) (*Tensor[T], error) {
	return inplaceWrite("copysign_", t, func() (*Tensor[T], error) { return t.Copysign(scalarTensor(s)) })
}

// CopysignSInplace is the method form of CopysignSInplace.
func (t *Tensor[T]) CopysignSInplace(s T) (*Tensor[T], error) { return CopysignSInplace(t, s) }

// GcdInplace replaces t with gcd(t, b) in place (aten::gcd_). 仅 int64
// （float 报错沿 torch，写回前失败不产生部分写入）。
func GcdInplace[T DType](t, b *Tensor[T]) (*Tensor[T], error) {
	return inplaceWrite("gcd_", t, func() (*Tensor[T], error) { return t.Gcd(b) })
}

// GcdInplace is the method form of GcdInplace.
func (t *Tensor[T]) GcdInplace(b *Tensor[T]) (*Tensor[T], error) { return GcdInplace(t, b) }

// LcmInplace replaces t with lcm(t, b) in place (aten::lcm_).
func LcmInplace[T DType](t, b *Tensor[T]) (*Tensor[T], error) {
	return inplaceWrite("lcm_", t, func() (*Tensor[T], error) { return t.Lcm(b) })
}

// LcmInplace is the method form of LcmInplace.
func (t *Tensor[T]) LcmInplace(b *Tensor[T]) (*Tensor[T], error) { return LcmInplace(t, b) }

// --- W61：div rounding_mode 族（aten::div.Tensor_mode / div.Scalar_mode）---

// divModeKind validates and classifies a rounding_mode string ("", "trunc",
// "floor"); 非法名钉 torch 文案 "div expected rounding_mode to be one of
// None, 'trunc', or 'floor' but found %q"。
func divModeKind(roundingMode string) (string, error) {
	switch roundingMode {
	case "", "trunc", "floor":
		return roundingMode, nil
	default:
		return "", fmt.Errorf("%w: div expected rounding_mode to be one of None, 'trunc', or 'floor' but found %q", ErrDimInvalid, roundingMode)
	}
}

// divModeKernel picks the mode kernel for T：trunc=intSafe(math.Trunc)、
// floor=float 向下取整、int64 floor 修正 Go 截断（同 FloorDivide 内核）；
// ""=真除（arith().div）。float 除零沿 Go ±Inf（torch trunc/floor mode 探针
// 0 除 → ±Inf，不报错）；int 除零由 arith 的 Go int64 除 panic——与既有 Div
// int 语义一致，调用方在图外自行校验（FloorDivide 系才前置硬校验）。
func divModeKernel[T DType](mode string) func(T, T) T {
	switch mode {
	case "trunc":
		return func(x, y T) T {
			if xv, isInt := any(x).(int64); isInt {
				return any(xv / any(y).(int64)).(T) // Go 整除即向零截断
			}
			return floatKernel2(x, y, func(p, q float64) float64 { return math.Trunc(p / q) })
		}
	case "floor":
		return func(x, y T) T {
			switch xv := any(x).(type) {
			case int64:
				xf, yf := xv, any(y).(int64)
				q := xf / yf
				if (xf%yf != 0) && ((xf < 0) != (yf < 0)) {
					q--
				}
				return any(q).(T)
			default:
				return floatKernel2(x, y, func(p, q float64) float64 { return math.Floor(p / q) })
			}
		}
	default:
		return arith[T]().div
	}
}

// DivMode returns a/b elementwise with an explicit rounding_mode
// (aten::div.Tensor_mode; roundingMode "" = 真除). torch 探针钉值：-7/2
// trunc=-3 floor=-4；float 输入 mode 非空结果 dtype=输入 dtype（f32→f32，
// 与 torch CPU 一致）；int 输入 ""=真除升 f32（torch 同）——本仓库无跨 dtype
// 输出，int64 "" 沿 Div 现状（Go 截断，已记录 divergence）。mode 非空为
// 阶梯函数，backward 双侧零梯度（探针 trunc grad=0，同 FloorDivide 约定）。
// complex/bool + 非空 mode 报不支持（torch: "div_trunc_cpu" not implemented）。
func DivMode[T DType](t, b *Tensor[T], roundingMode string) (*Tensor[T], error) {
	mode, err := divModeKind(roundingMode)
	if err != nil {
		return nil, err
	}
	if mode == "" {
		return t.Div(b)
	}
	switch any(zeroTyped[T]()).(type) {
	case float32, float64, int64:
	default:
		return nil, fmt.Errorf("%w: div %s not implemented for this dtype", ErrDTypeMismatch, mode)
	}
	return record("DivMode", []*Tensor[T]{t, b},
		func() (*Tensor[T], error) { return binaryOp(nil, t, b, divModeKernel[T](mode)) },
		zeroGradOf[T])
}

// DivMode is the method form of DivMode.
func (t *Tensor[T]) DivMode(b *Tensor[T], roundingMode string) (*Tensor[T], error) {
	return DivMode(t, b, roundingMode)
}

// DivModeS divides by a scalar with rounding_mode (aten::div.Scalar_mode).
func DivModeS[T DType](t *Tensor[T], s T, roundingMode string) (*Tensor[T], error) {
	return DivMode(t, scalarTensor(s), roundingMode)
}

// DivModeS is the method form of DivModeS.
func (t *Tensor[T]) DivModeS(s T, roundingMode string) (*Tensor[T], error) {
	return DivModeS(t, s, roundingMode)
}

// DivTensorMode is the aten::div.Tensor_mode spelled name (探针：与 DivMode
// 同核同错误；named for the aten signature where Tensor_mode ≠ Tensor).
func DivTensorMode[T DType](t, b *Tensor[T], roundingMode string) (*Tensor[T], error) {
	return DivMode(t, b, roundingMode)
}

// DivTensorMode is the method form of DivTensorMode.
func (t *Tensor[T]) DivTensorMode(b *Tensor[T], roundingMode string) (*Tensor[T], error) {
	return DivTensorMode(t, b, roundingMode)
}

// DivModeInplace divides by b in place with rounding_mode (aten::div_.Tensor_mode).
func DivModeInplace[T DType](t, b *Tensor[T], roundingMode string) (*Tensor[T], error) {
	return inplaceWrite("div_", t, func() (*Tensor[T], error) { return DivMode(t, b, roundingMode) })
}

// DivModeInplace is the method form of DivModeInplace.
func (t *Tensor[T]) DivModeInplace(b *Tensor[T], roundingMode string) (*Tensor[T], error) {
	return DivModeInplace(t, b, roundingMode)
}

// DivModeSInplace divides by a scalar in place with rounding_mode
// (aten::div_.Scalar_mode).
func DivModeSInplace[T DType](t *Tensor[T], s T, roundingMode string) (*Tensor[T], error) {
	return inplaceWrite("div_", t, func() (*Tensor[T], error) { return DivModeS(t, s, roundingMode) })
}

// DivModeSInplace is the method form of DivModeSInplace.
func (t *Tensor[T]) DivModeSInplace(s T, roundingMode string) (*Tensor[T], error) {
	return DivModeSInplace(t, s, roundingMode)
}

// DivideS divides by a scalar (aten::divide.Scalar = div.Scalar 别名薄壳；
// 探针 divide/divide_ 与 div 同核真除)。
func DivideS[T DType](t *Tensor[T], s T) (*Tensor[T], error) { return t.DivS(s) }

// DivideS is the method form of DivideS.
func (t *Tensor[T]) DivideS(s T) (*Tensor[T], error) { return DivideS(t, s) }

// DivideT divides by b (aten::divide.Tensor = div.Tensor 别名薄壳)。
func DivideT[T DType](t, b *Tensor[T]) (*Tensor[T], error) { return t.Div(b) }

// DivideT is the method form of DivideT.
func (t *Tensor[T]) DivideT(b *Tensor[T]) (*Tensor[T], error) { return DivideT(t, b) }

// DivideSInplace divides by a scalar in place (aten::divide_.Scalar 别名薄壳).
func DivideSInplace[T DType](t *Tensor[T], s T) (*Tensor[T], error) { return DivSInplace(t, s) }

// DivideSInplace is the method form of DivideSInplace.
func (t *Tensor[T]) DivideSInplace(s T) (*Tensor[T], error) { return DivideSInplace(t, s) }

// DivideTInplace divides by b in place (aten::divide_.Tensor 别名薄壳).
func DivideTInplace[T DType](t, b *Tensor[T]) (*Tensor[T], error) { return DivInplace(t, b) }

// DivideTInplace is the method form of DivideTInplace.
func (t *Tensor[T]) DivideTInplace(b *Tensor[T]) (*Tensor[T], error) { return DivideTInplace(t, b) }

// FloorDivideS returns ⌊t/s⌋ (aten::floor_divide.Scalar；W57 只做了 Tensor
// 版). torch 探针钉值：floor_divide(-7, 2) = -4（int/float 同 floor）。
// **0 除特例（torch 2.12.1 实测）**：float → ±Inf（真除后再 floor，不是 0）；
// int → ZeroDivisionError。float 沿 Go ±Inf 直落（Floor(±Inf)=±Inf），int64
// 前置硬校验报 ErrDimInvalid（沿 FloorDivide 约定，写值前失败）。
func FloorDivideS[T DType](t *Tensor[T], s T) (*Tensor[T], error) {
	if _, isInt := any(s).(int64); isInt && asFloat64(s) == 0 {
		return nil, fmt.Errorf("%w: floor_divide divisor 0", ErrDimInvalid)
	}
	return DivMode(t, scalarTensor(s), "floor")
}

// FloorDivideS is the method form of FloorDivideS.
func (t *Tensor[T]) FloorDivideS(s T) (*Tensor[T], error) { return FloorDivideS(t, s) }

// FloorDivideSInplace replaces t with ⌊t/s⌋ in place
// (aten::floor_divide_.Scalar；探针 floor_divide_ 标量版存在)。0 除语义沿
// FloorDivideS（写回前失败）。
func FloorDivideSInplace[T DType](t *Tensor[T], s T) (*Tensor[T], error) {
	return inplaceWrite("floor_divide_", t, func() (*Tensor[T], error) { return FloorDivideS(t, s) })
}

// FloorDivideSInplace is the method form of FloorDivideSInplace.
func (t *Tensor[T]) FloorDivideSInplace(s T) (*Tensor[T], error) { return FloorDivideSInplace(t, s) }

// FloorDivideTInplace replaces t with ⌊t/b⌋ in place (aten::floor_divide_
// .Tensor = 既有 FloorDivideInplace 的 torch 拼写别名薄壳)。
func FloorDivideTInplace[T DType](t, b *Tensor[T]) (*Tensor[T], error) {
	return FloorDivideInplace(t, b)
}

// FloorDivideTInplace is the method form of FloorDivideTInplace.
func (t *Tensor[T]) FloorDivideTInplace(b *Tensor[T]) (*Tensor[T], error) {
	return FloorDivideTInplace(t, b)
}

// --- W61：multiply 别名薄壳（aten multiply 系 = mul 系真除别名；探针
// multiply(-7, 2)=-14 与 mul 逐位一致、multiply_ 返回 self） ---

// Multiply returns a*b elementwise (aten::multiply.Tensor = mul.Tensor 别名).
func Multiply[T DType](t, b *Tensor[T]) (*Tensor[T], error) { return t.Mul(b) }

// Multiply is the method form of Multiply.
func (t *Tensor[T]) Multiply(b *Tensor[T]) (*Tensor[T], error) { return Multiply(t, b) }

// MultiplyS multiplies by a scalar (aten::multiply.Scalar = mul.Scalar 别名).
func MultiplyS[T DType](t *Tensor[T], s T) (*Tensor[T], error) { return t.MulS(s) }

// MultiplyS is the method form of MultiplyS.
func (t *Tensor[T]) MultiplyS(s T) (*Tensor[T], error) { return MultiplyS(t, s) }

// MultiplyInplace multiplies by b in place (aten::multiply_.Tensor 别名).
func MultiplyInplace[T DType](t, b *Tensor[T]) (*Tensor[T], error) { return MulInplace(t, b) }

// MultiplyInplace is the method form of MultiplyInplace.
func (t *Tensor[T]) MultiplyInplace(b *Tensor[T]) (*Tensor[T], error) { return MultiplyInplace(t, b) }

// MultiplySInplace multiplies by a scalar in place (aten::multiply_.Scalar 别名).
func MultiplySInplace[T DType](t *Tensor[T], s T) (*Tensor[T], error) { return MulSInplace(t, s) }

// MultiplySInplace is the method form of MultiplySInplace.
func (t *Tensor[T]) MultiplySInplace(s T) (*Tensor[T], error) { return MultiplySInplace(t, s) }

// FixInplace truncates in place (aten::fix_；探针 torch.Tensor.fix_ 存在且
// 与 trunc_ 逐位一致含 -0.0/NaN)。
func FixInplace[T DType](t *Tensor[T]) (*Tensor[T], error) { return TruncInplace(t) }

// FixInplace is the method form of FixInplace.
func (t *Tensor[T]) FixInplace() (*Tensor[T], error) { return FixInplace(t) }

// SgnInplace replaces t with sgn(t) in place (aten::sgn_).
func SgnInplace[T DType](t *Tensor[T]) (*Tensor[T], error) {
	return inplaceWrite("sgn_", t, func() (*Tensor[T], error) { return t.Sgn() })
}

// SgnInplace is the method form of SgnInplace.
func (t *Tensor[T]) SgnInplace() (*Tensor[T], error) { return SgnInplace(t) }

// RoundDecimalsInplace rounds in place to decimal places (aten::round_.
// decimals；torch round(t, decimals).out 变体钉）。
func RoundDecimalsInplace[T DType](t *Tensor[T], decimals int) (*Tensor[T], error) {
	return inplaceWrite("round_", t, func() (*Tensor[T], error) { return t.RoundDecimals(decimals) })
}

// RoundDecimalsInplace is the method form of RoundDecimalsInplace.
func (t *Tensor[T]) RoundDecimalsInplace(decimals int) (*Tensor[T], error) {
	return RoundDecimalsInplace(t, decimals)
}

// Relu6Inplace replaces t with relu6(t) in place (aten::relu6_).
func Relu6Inplace[T DType](t *Tensor[T]) (*Tensor[T], error) {
	return inplaceWrite("relu6_", t, func() (*Tensor[T], error) { return t.Relu6() })
}

// Relu6Inplace is the method form of Relu6Inplace.
func (t *Tensor[T]) Relu6Inplace() (*Tensor[T], error) { return Relu6Inplace(t) }

// SquareInplace squares in place (aten::square_；backward 2x 沿 Square).
func SquareInplace[T DType](t *Tensor[T]) (*Tensor[T], error) {
	return inplaceWrite("square_", t, func() (*Tensor[T], error) { return t.Mul(t) })
}

// SquareInplace is the method form of SquareInplace.
func (t *Tensor[T]) SquareInplace() (*Tensor[T], error) { return SquareInplace(t) }

// RsqrtInplace replaces t with 1/√t in place (aten::rsqrt_；W55 缺).
func RsqrtInplace[T DType](t *Tensor[T]) (*Tensor[T], error) {
	return inplaceWrite("rsqrt_", t, func() (*Tensor[T], error) { return t.Rsqrt() })
}

// RsqrtInplace is the method form of RsqrtInplace.
func (t *Tensor[T]) RsqrtInplace() (*Tensor[T], error) { return RsqrtInplace(t) }

// ReciprocalInplace replaces t with 1/t in place (aten::reciprocal_；W55 缺).
func ReciprocalInplace[T DType](t *Tensor[T]) (*Tensor[T], error) {
	return inplaceWrite("reciprocal_", t, func() (*Tensor[T], error) { return t.Reciprocal() })
}

// ReciprocalInplace is the method form of ReciprocalInplace.
func (t *Tensor[T]) ReciprocalInplace() (*Tensor[T], error) { return ReciprocalInplace(t) }

// NegativeInplace negates in place (aten::neg_ 别名 negative_；W55 缺).
func NegativeInplace[T DType](t *Tensor[T]) (*Tensor[T], error) { return NegInplace(t) }

// NegativeInplace is the method form of NegativeInplace.
func (t *Tensor[T]) NegativeInplace() (*Tensor[T], error) { return NegativeInplace(t) }

// SignInplace replaces t with sign(t) in place (aten::sign_；W55 缺).
func SignInplace[T DType](t *Tensor[T]) (*Tensor[T], error) {
	return inplaceWrite("sign_", t, func() (*Tensor[T], error) { return t.Sign() })
}

// SignInplace is the method form of SignInplace.
func (t *Tensor[T]) SignInplace() (*Tensor[T], error) { return SignInplace(t) }

// SincInplace replaces t with sinc(t) in place (aten::sinc_；W55 缺).
func SincInplace[T DType](t *Tensor[T]) (*Tensor[T], error) {
	return inplaceWrite("sinc_", t, func() (*Tensor[T], error) { return t.Sinc() })
}

// SincInplace is the method form of SincInplace.
func (t *Tensor[T]) SincInplace() (*Tensor[T], error) { return SincInplace(t) }

// AddrInplace accumulates beta*input + alpha*(x1⊗x2) into input in place
// (aten::addr_；W51 Addr 补 in-place — 形状须恰为 [len(x2)] 或可广播）。
func AddrInplace[T DType](input, x1, x2 *Tensor[T], beta, alpha T) (*Tensor[T], error) {
	return inplaceWrite("addr_", input, func() (*Tensor[T], error) { return Addr(input, x1, x2, beta, alpha) })
}

// AddrInplace is the method form of AddrInplace (receiver input).
func (input *Tensor[T]) AddrInplace(x1, x2 *Tensor[T], beta, alpha T) (*Tensor[T], error) {
	return AddrInplace(input, x1, x2, beta, alpha)
}

// arith is the package-internal spelling of Arith (extension packages call
// the exported form); thin shell keeps in-package call sites unchanged.
func arith[T DType]() numOps[T] { return Arith[T]() }

// zeroTyped is the package-internal spelling of ZeroTyped.
func zeroTyped[T DType]() T { return ZeroTyped[T]() }

// Accessor methods expose numOps kernels to extension packages (the fields
// stay package-internal; in-package call sites keep using them directly).
func (n numOps[T]) Add() func(T, T) T { return n.add }
func (n numOps[T]) Sub() func(T, T) T { return n.sub }
func (n numOps[T]) Mul() func(T, T) T { return n.mul }
func (n numOps[T]) Div() func(T, T) T { return n.div }
