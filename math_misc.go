package gotorch

// math_misc.go：数学杂项族（W57）——diff/fmax/fmin/frexp/ldexp/gcd/lcm/fix/
// igamma/igammac 本体 + 本 lane 的 in-place 小件（hypot_/floor_divide_/
// copysign_ 标量/gcd_/lcm_）。全部 torch 2.12.1 探针钉值；Kron/Inner/Ger
// 置 matmul_more.go。激活/dropout in-place、stft、predicate 归 W58/W59/W60。
// W61 追加（文件尾）：div rounding_mode 族、divide/multiply 别名、
// floor_divide 标量与 in-place 补全、fix_。

import (
	"fmt"
	"math"
	"math/cmplx"
)

// --- Diff（aten::diff；numpy 式差分，可微组合 Narrow+Sub+Cat） ---

// Diff returns the first n differences along dim with optional prepend /
// append edge tensors (aten::diff, numpy semantics). torch 探针：edges 只在
// 差分前拼接一次（n>1 不逐阶重复拼接，numpy 同）；edge 须与输入同 rank，
// 除 dim 外各维须同形（dim 上长度任意）；非 float 报错沿 torch（int 走
// intSafe 路径不涉及）。可微：单阶差分 = narrow(1:)−narrow(:-1) 线性组合，
// 高阶差分递归作用，梯度由既有 Narrow/Sub 反向链得出（torch 探针：
// diff([1,3,5]) grad = [-1,0,1]）。
func Diff[T DType](t *Tensor[T], n, dim int, prepend, append *Tensor[T]) (*Tensor[T], error) {
	if n < 0 {
		return nil, fmt.Errorf("%w: diff order must be non-negative but got %d", ErrShapeMismatch, n)
	}
	if len(t.impl.sizes) == 0 {
		return nil, fmt.Errorf("%w: diff expects input to be at least one-dimensional", ErrShapeMismatch)
	}
	nd := len(t.impl.sizes)
	d := normDim(dim, nd)
	if d < 0 {
		return nil, fmt.Errorf("%w: diff dim %d of rank %d", ErrDimInvalid, dim, nd)
	}
	// 边界校验并一次性拼接（torch 探针：同 rank；非 dim 维须同形）。
	x := t
	if prepend != nil {
		if err := checkDiffEdge(x, d, prepend); err != nil {
			return nil, err
		}
		j, err := Cat([]*Tensor[T]{prepend, x}, d)
		if err != nil {
			return nil, err
		}
		x = j
	}
	if append != nil {
		if err := checkDiffEdge(x, d, append); err != nil {
			return nil, err
		}
		j, err := Cat([]*Tensor[T]{x, append}, d)
		if err != nil {
			return nil, err
		}
		x = j
	}
	for range n {
		next, err := diffOnce(x, d)
		if err != nil {
			return nil, err
		}
		x = next
	}
	return x, nil
}

// checkDiffEdge validates a prepend/append tensor against torch's rules:
// 同 rank（"diff expects prepend or append to be the same dimension as
// input"），除 dim 外各维同形（"diff expects the shape of tensor to
// prepend or append to match that of input except along the differencing
// dimension; input.size(i) = k, but got tensor.size(i) = m"）。
func checkDiffEdge[T DType](t *Tensor[T], d int, e *Tensor[T]) error {
	if len(e.impl.sizes) != len(t.impl.sizes) {
		return fmt.Errorf("%w: diff expects prepend or append to be the same dimension as input", ErrShapeMismatch)
	}
	for i, s := range e.impl.sizes {
		if i != d && s != t.impl.sizes[i] {
			return fmt.Errorf("%w: diff expects the shape of tensor to prepend or append to match that of input except along the differencing dimension; input.size(%d) = %d, but got tensor.size(%d) = %d",
				ErrShapeMismatch, i, t.impl.sizes[i], i, s)
		}
	}
	return nil
}

// diffOnce performs one first-order difference step along dim d:
// narrow(1:) − narrow(:-1)（可微，走 Narrow 与 Sub 的既有反向链）。
func diffOnce[T DType](t *Tensor[T], d int) (*Tensor[T], error) {
	n := t.impl.sizes[d]
	if n == 0 {
		return t.Clone(), nil
	}
	hi, err := t.Narrow(d, 1, n-1)
	if err != nil {
		return nil, err
	}
	lo, err := t.Narrow(d, 0, n-1)
	if err != nil {
		return nil, err
	}
	return hi.Sub(lo)
}

// Diff is the method form of Diff.
func (t *Tensor[T]) Diff(n, dim int, prepend, append *Tensor[T]) (*Tensor[T], error) {
	return Diff(t, n, dim, prepend, append)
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
	as, bs := t.impl.sizes, b.impl.sizes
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

// --- Frexp / Ldexp（aten::frexp/ldexp；不可微/半可微） ---

// Frexp splits t into mantissa ∈ [0.5,1)∪(-1,-0.5] and int64 exponent with
// x = mantissa·2^exp (aten::frexp，返回 (mantissa, exp) 两张量). torch 探针
// 特值：0/±Inf/NaN → mantissa 原样、exp 0；负数尾数符号随输入。不可微：
// torch 对 frexp 输出标记 requires_grad=False（探针 mn.requires_grad ==
// False），这里不挂图。exp 固定 int64（torch f32 输出 int32，本仓库统一
// int64 —— int64 是 torch f64 frexp 的 exp dtype，行为超集）。
func Frexp[T DType](t *Tensor[T]) (*Tensor[T], *Tensor[int64], error) {
	switch any(t.impl.data).(type) {
	case []float32, []float64:
	default:
		return nil, nil, fmt.Errorf("%w: frexp() only supports floating-point dtypes", ErrShapeMismatch)
	}
	mant := make([]T, t.impl.numel)
	exp := make([]int64, t.impl.numel)
	i := 0
	for v := range t.iterSeq() {
		m, e := math.Frexp(asFloat64(v))
		mant[i] = fromFloat64[T](m)
		exp[i] = int64(e)
		i++
	}
	mOut, err := tensorFrom(mant, t.impl.sizes)
	if err != nil {
		return nil, nil, err
	}
	eOut, err := tensorFrom(exp, t.impl.sizes)
	if err != nil {
		return nil, nil, err
	}
	return mOut, eOut, nil
}

// Frexp is the method form of Frexp.
func (t *Tensor[T]) Frexp() (*Tensor[T], *Tensor[int64], error) { return Frexp(t) }

// Ldexp returns mantissa·2^exp elementwise (aten::ldexp), exp an int64
// tensor broadcast against mantissa. torch 探针：int64 exp 走精确缩放；
// 非浮点 mantissa 报错沿 torch（ldexp only float）。可微：∂/∂m = g·2^exp
// （torch 探针 ldexp grad [2,8] 即 2^exp），∂/∂exp 无（int 不参与图）。
func Ldexp[T DType](t *Tensor[T], exp *Tensor[int64]) (*Tensor[T], error) {
	switch any(t.impl.data).(type) {
	case []float32, []float64:
	default:
		return nil, fmt.Errorf("%w: ldexp() not implemented for non-float dtype", ErrShapeMismatch)
	}
	return record("Ldexp", []*Tensor[T]{t},
		func() (*Tensor[T], error) { return ldexpScale(t, exp) },
		func(g, _ *Tensor[T]) ([]*Tensor[T], error) {
			ones, err := Ones[T](t.impl.sizes...)
			if err != nil {
				return nil, err
			}
			scale, err := ldexpScale(ones, exp)
			if err != nil {
				return nil, err
			}
			gm, err := binaryOp(nil, g, scale, arith[T]().mul)
			if err != nil {
				return nil, err
			}
			gm, err = sumToShape(gm, t.impl.sizes)
			return []*Tensor[T]{gm}, err
		})
}

// ldexpScale computes m·2^exp with broadcasting over the exp tensor
// （graph-free 内核；梯度侧用它造 2^exp 因子）。
func ldexpScale[T DType](t *Tensor[T], exp *Tensor[int64]) (*Tensor[T], error) {
	shape, err := broadcastShapes(t.impl.sizes, exp.impl.sizes)
	if err != nil {
		return nil, err
	}
	tc := broadcastImpls(shape, t)
	ec := broadcastImpls(shape, exp)
	data := make([]T, product(shape))
	for i := range data {
		e := ec.data[broadcastIndex(ec, shape, i)]
		data[i] = floatKernel(tc.data[broadcastIndex(tc, shape, i)], func(f float64) float64 {
			return math.Ldexp(f, int(e))
		})
	}
	return tensorFrom(data, shape)
}

// Ldexp is the method form of Ldexp.
func (t *Tensor[T]) Ldexp(exp *Tensor[int64]) (*Tensor[T], error) { return Ldexp(t, exp) }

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

// --- Fix（aten::fix = trunc 薄别名；探针确认逐位一致含 -0.0/Inf/NaN） ---

// Fix returns the integer part toward zero (aten::fix). torch 探针 fix 与
// trunc 在 [-0.0, ±Inf, NaN] 上逐位一致，因此复用 Trunc 内核与零梯度反向。
func (t *Tensor[T]) Fix() (*Tensor[T], error) {
	return record("Fix", []*Tensor[T]{t},
		func() (*Tensor[T], error) { return unary(t, func(v T) T { return intSafe(v, math.Trunc) }) },
		zeroGradOf[T])
}

// Fix is the function form of (*Tensor[T]).Fix.
func Fix[T DType](t *Tensor[T]) (*Tensor[T], error) { return t.Fix() }

// --- Igamma / Igammac（aten::igamma/igammac = special_gammainc(c) 薄壳） ---

// Igamma returns the regularized lower incomplete gamma P(a,x)
// (aten::igamma). special_more.go 的 Gammainc 同内核（纯 Go 连分式/级数），
// 梯度语义透传（∂/∂x 有限、∂/∂a 零——torch 对 a 侧未实现）。探针钉值
// igamma([0.5,2],[1,3]) = [0.8427, 0.8009]。
func Igamma[T DType](t, x *Tensor[T]) (*Tensor[T], error) { return t.Gammainc(x) }

// Igammac returns the regularized upper incomplete gamma Q(a,x)
// (aten::igammac). 同 Gammaincc 薄壳（探针 igammac = 1 − igamma）。
func Igammac[T DType](t, x *Tensor[T]) (*Tensor[T], error) { return t.Gammaincc(x) }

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

// --- W67 追加（文件尾）：Sgn / RoundDecimals / Relu6 / Tensordot /
// 杂项 in-place 尾巴 / EmbeddingRenorm_ / SegmentReduce / FlattenDense ---

// fnSgn computes z/|z| for complex（0/NaN → 0/NaN 探针钉：sgn(complex 0)=0、
// sgn(NaN)=NaN 但 sgn(real NaN)=0 — torch sgn 复数路径 cmul(z, 1/|z|) NaN
// 传播、实数路径 sign(NaN)=0），real → sign。
func fnSgn[T DType](v T) T {
	if cmplxVal(v) != 0 || isComplexT[T]() {
		m := cmplx.Abs(cmplxVal(v))
		if m == 0 {
			return fromCmplx[T](complex(0, 0))
		}
		return fromCmplx[T](cmplxVal(v) / complex(m, 0))
	}
	f := asFloat64(v)
	if math.IsNaN(f) {
		return zeroTyped[T]() // torch sign(NaN) = 0（sgn 实数路径同款）
	}
	return signVal(v)
}

// isComplexT reports whether T is a complex dtype.
func isComplexT[T DType]() bool {
	switch any(zeroTyped[T]()).(type) {
	case complex64, complex128:
		return true
	}
	return false
}

// Sgn returns z/|z| (complex) or sign (real) elementwise (aten::sgn).
// 探针钉特值：sgn(NaN)=0（实）、sgn(±Inf)=±1、sgn(±0)=0、复数 0 → 0、
// NaN 复数 → NaN（z/|z| 传播）。反向零（torch sgn 无导数）。
func (t *Tensor[T]) Sgn() (*Tensor[T], error) {
	return record("Sgn", []*Tensor[T]{t},
		func() (*Tensor[T], error) { return unary(t, fnSgn[T]) },
		zeroGradOf[T])
}

// Sgn is the function form of (*Tensor[T]).Sgn.
func Sgn[T DType](t *Tensor[T]) (*Tensor[T], error) { return t.Sgn() }

// SgnInplace replaces t with sgn(t) in place (aten::sgn_).
func SgnInplace[T DType](t *Tensor[T]) (*Tensor[T], error) {
	return inplaceWrite("sgn_", t, func() (*Tensor[T], error) { return t.Sgn() })
}

// SgnInplace is the method form of SgnInplace.
func (t *Tensor[T]) SgnInplace() (*Tensor[T], error) { return SgnInplace(t) }

// RoundDecimals rounds to the given decimal places, halves to even (aten
// ::round.decimals)。torch round.decimals 实测：整体仍是 half-to-even
// （探针 2.675@dec2 → 2.68 是二进制表示 nearest-even、0.125@dec2 → 0.12、
// 2.25@dec1 → 2.2、1.25@dec1 → 1.2）；负 decimals 十位缩舍（123.456@dec-1
// → 120）。实现：x·10^d 后 math.RoundToEven 再 /10^d（与 torch CPU 一致到
// ulp 的二进制舍入链）。反向零（同 Round）。
func (t *Tensor[T]) RoundDecimals(decimals int) (*Tensor[T], error) {
	scale := math.Pow(10, float64(decimals))
	return record("RoundDecimals", []*Tensor[T]{t},
		func() (*Tensor[T], error) {
			return unary(t, func(v T) T {
				return floatKernel(v, func(f float64) float64 {
					return math.RoundToEven(f*scale) / scale
				})
			})
		},
		zeroGradOf[T])
}

// RoundDecimals is the function form of (*Tensor[T]).RoundDecimals.
func RoundDecimals[T DType](t *Tensor[T], decimals int) (*Tensor[T], error) {
	return t.RoundDecimals(decimals)
}

// RoundDecimalsInplace rounds in place to decimal places (aten::round_.
// decimals；torch round(t, decimals).out 变体钉）。
func RoundDecimalsInplace[T DType](t *Tensor[T], decimals int) (*Tensor[T], error) {
	return inplaceWrite("round_", t, func() (*Tensor[T], error) { return t.RoundDecimals(decimals) })
}

// RoundDecimalsInplace is the method form of RoundDecimalsInplace.
func (t *Tensor[T]) RoundDecimalsInplace(decimals int) (*Tensor[T], error) {
	return RoundDecimalsInplace(t, decimals)
}

// Relu6 returns min(max(t,0),6) with the closed-form backward (grad passes
// only where 0 < x < 6；探针 grad(3.5)=1、grad(±界外)=0 — 与 Clamp(0,6) 的
// 端点含闭性一致)。Clamp 薄壳但独立 record 以钉 relu6 名与端点语义。
func (t *Tensor[T]) Relu6() (*Tensor[T], error) {
	lo, hi := zeroTyped[T](), fromFloat64[T](6)
	return record("Relu6", []*Tensor[T]{t},
		func() (*Tensor[T], error) {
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

// Tensordot contracts a's dimsA with b's dimsB then reorders the remaining
// dims (aten::tensordot；F.tensordot)。dimsA/dimsB 等长列表语义（torch
// 探针 tensordot([2,3,4],[3,4,5],([1,2],[0,1])) → [2,5]）；batch 维不广播
// （torch 探针尺寸不匹配即报错）；整数 dims 形式（前 n 维收缩）是列表薄壳。
// 实现：收缩维 permute 到末尾 → reshape → MatMul → reshape 回剩余维拼接。
// 可微走 MatMul 链（FD 验证）。
func Tensordot[T DType](a, b *Tensor[T], dimsA, dimsB []int) (*Tensor[T], error) {
	as, bs := a.impl.sizes, b.impl.sizes
	if len(dimsA) != len(dimsB) {
		return nil, fmt.Errorf("%w: tensordot %d vs %d contraction dims", ErrShapeMismatch, len(dimsA), len(dimsB))
	}
	ra, rb := len(as), len(bs)
	normA := make([]int, len(dimsA))
	for i, d := range dimsA {
		dd := normDim(d, ra)
		if dd < 0 {
			return nil, fmt.Errorf("%w: tensordot dim %d of rank %d", ErrDimInvalid, d, ra)
		}
		normA[i] = dd
	}
	normB := make([]int, len(dimsB))
	for i, d := range dimsB {
		dd := normDim(d, rb)
		if dd < 0 {
			return nil, fmt.Errorf("%w: tensordot dim %d of rank %d", ErrDimInvalid, d, rb)
		}
		normB[i] = dd
	}
	for i := range normA {
		if as[normA[i]] != bs[normB[i]] {
			return nil, fmt.Errorf("%w: tensordot contracted dimensions need to match, but first has size %d in dim %d and second has size %d in dim %d", ErrShapeMismatch, as[normA[i]], dimsA[i], bs[normB[i]], dimsB[i])
		}
	}
	// 剩余维：torch 语义 = a 未收缩维接 b 未收缩维（a 的在前）。
	permA := append(append([]int(nil), remainingDims(ra, normA)...), normA...)
	permB := append(append([]int(nil), normB...), remainingDims(rb, normB)...)
	aa, err := a.Permute(permA...)
	if err != nil {
		return nil, err
	}
	bb, err := b.Permute(permB...)
	if err != nil {
		return nil, err
	}
	k := 1
	for _, d := range normA {
		k *= as[d]
	}
	// restA = Π a 的未收缩维；restB 同理。
	restA := 1
	for _, d := range remainingDims(ra, normA) {
		restA *= as[d]
	}
	restB := 1
	for _, d := range remainingDims(rb, normB) {
		restB *= bs[d]
	}
	a2, err := aa.Reshape(restA, k)
	if err != nil {
		return nil, err
	}
	b2, err := bb.Reshape(k, restB)
	if err != nil {
		return nil, err
	}
	prod, err := a2.MatMul(b2)
	if err != nil {
		return nil, err
	}
	out := append(append([]int(nil), remainingSizes(as, normA)...), remainingSizes(bs, normB)...)
	return prod.Reshape(out...)
}

// remainingDims lists the dims of rank r not in dims (ascending).
func remainingDims(r int, dims []int) []int {
	kept := make([]bool, r)
	for _, d := range dims {
		kept[d] = true
	}
	out := make([]int, 0, r-len(dims))
	for i := range r {
		if !kept[i] {
			out = append(out, i)
		}
	}
	return out
}

// remainingSizes lists the sizes of sizes not at dims positions.
func remainingSizes(sizes []int, dims []int) []int {
	out := make([]int, 0, len(sizes)-len(dims))
	for _, d := range remainingDims(len(sizes), dims) {
		out = append(out, sizes[d])
	}
	return out
}

// Tensordot is the method form of Tensordot (the receiver is a).
func (a *Tensor[T]) Tensordot(b *Tensor[T], dimsA, dimsB []int) (*Tensor[T], error) {
	return Tensordot(a, b, dimsA, dimsB)
}

// EmbeddingRenorm_ rescales every selected embedding row whose p-norm
// exceeds maxNorm down to exactly maxNorm (aten::embedding_renorm_; torch
// F.embedding max_norm 探针：行 2-范数 > maxNorm 缩到恰 maxNorm，其余行不动
// — p 范数 p ∈ {1, 2, +Inf}）。图外写回（torch max_norm 路径是前向就地副
// 作用）；indices 是 int64 class map（沿 embedding.go 形态）。
func EmbeddingRenorm_[T DType](weight *Tensor[T], indices *Tensor[int64], maxNorm, normType float64) (*Tensor[T], error) {
	if maxNorm <= 0 {
		return nil, fmt.Errorf("%w: embedding_renorm max_norm %v (want > 0)", ErrShapeMismatch, maxNorm)
	}
	if normType != 1 && normType != 2 && !math.IsInf(normType, 1) {
		return nil, fmt.Errorf("%w: embedding_renorm norm_type %v (supported 1, 2, +Inf)", ErrShapeMismatch, normType)
	}
	if len(weight.impl.sizes) != 2 {
		return nil, fmt.Errorf("%w: embedding_renorm weight must be 2-D, got %v", ErrShapeMismatch, weight.impl.sizes)
	}
	rows, dim := weight.impl.sizes[0], weight.impl.sizes[1]
	for v := range indices.iterSeq() {
		if v < 0 || v >= int64(rows) {
			return nil, fmt.Errorf("%w: embedding_renorm index %d out of range [0,%d)", ErrDimInvalid, v, rows)
		}
		ro := weight.impl.offset + int(v)*weight.impl.strides[0]
		norm := 0.0
		for j := range dim {
			x := math.Abs(asFloat64(weight.impl.data[ro+j*weight.impl.strides[1]]))
			if math.IsInf(normType, 1) {
				norm = math.Max(norm, x)
			} else {
				norm += math.Pow(x, normType)
			}
		}
		if !math.IsInf(normType, 1) {
			norm = math.Pow(norm, 1/normType)
		}
		if norm > maxNorm {
			s := maxNorm / norm
			for j := range dim {
				po := ro + j*weight.impl.strides[1]
				weight.impl.data[po] = scaleFloat(weight.impl.data[po], s)
			}
		}
	}
	return weight, nil
}

// SegmentReduce reduces data over segments given by offsets（初始 0）或
// lengths（aten::segment_reduce；torch 探针 sum/max/mean 钉值：lengths
// [2,1,2] 对 [1..5] sum → [3,3,9]、mean → [1.5,3,4.5]；offsets 形式 [0,2,3]
// sum → [3,3] — 段数 = len(offsets)-1）。mean 按段长归一（forward 仅前向，
// torch 段归约的反向不完整 — 不建图）。
func SegmentReduce[T DType](data *Tensor[T], reduce string, lengths, offsets *Tensor[int64], initial float64) (*Tensor[T], error) {
	df := logicalFloats(data)
	var bounds [][2]int
	switch {
	case offsets != nil && lengths != nil:
		return nil, fmt.Errorf("%w: segment_reduce only one of lengths/offsets", ErrShapeMismatch)
	case offsets != nil:
		of := logicalFloats(offsets)
		if len(of) < 2 {
			return nil, fmt.Errorf("%w: segment_reduce offsets need ≥ 2 entries", ErrShapeMismatch)
		}
		for i := 1; i < len(of); i++ {
			bounds = append(bounds, [2]int{int(of[i-1]), int(of[i])})
		}
	case lengths != nil:
		lo := 0
		for _, v := range logicalFloats(lengths) {
			bounds = append(bounds, [2]int{lo, lo + int(v)})
			lo += int(v)
		}
	default:
		return nil, fmt.Errorf("%w: segment_reduce needs lengths or offsets", ErrShapeMismatch)
	}
	switch reduce {
	case "sum", "max", "mean":
	default:
		return nil, fmt.Errorf("%w: segment_reduce reduction %q (sum/max/mean)", ErrDimInvalid, reduce)
	}
	out := make([]T, len(bounds))
	for si, b := range bounds {
		if b[0] < 0 || b[1] > len(df) || b[0] > b[1] {
			return nil, fmt.Errorf("%w: segment_reduce bounds [%d,%d) of %d", ErrShapeMismatch, b[0], b[1], len(df))
		}
		acc := initial
		for _, v := range df[b[0]:b[1]] {
			switch reduce {
			case "sum":
				acc += v
			case "max":
				if b[0] == b[1] {
					acc = math.Inf(-1)
				} else {
					acc = math.Max(acc, v)
				}
			}
		}
		if reduce == "mean" {
			// initial 计入均值分母（torch initial 仅 sum/max 支持，mean 带
			// initial 报错 — 探针；此处按 sum 后除段长）。
			s := initial
			for _, v := range df[b[0]:b[1]] {
				s += v
			}
			acc = s / float64(b[1]-b[0])
		}
		out[si] = fromFloat64[T](acc)
	}
	return tensorFrom(out, []int{len(bounds)})
}

// FlattenDenseTensors concatenates tensors' flattened contents in order
// (aten::_flatten_dense_tensors；DDP bucket 语义 — cat+view 薄壳)。
func FlattenDenseTensors[T DType](tensors []*Tensor[T]) (*Tensor[T], error) {
	if len(tensors) == 0 {
		return nil, fmt.Errorf("%w: flatten_dense_tensors needs non-empty list", ErrShapeMismatch)
	}
	flats := make([]*Tensor[T], len(tensors))
	for i, t := range tensors {
		f, err := t.Reshape(t.impl.numel)
		if err != nil {
			return nil, err
		}
		flats[i] = f
	}
	return Cat(flats, 0)
}

// UnflattenDenseTensors splits a flat tensor back into the given shapes
// (aten::_unflatten_dense_tensors；数值按 numel 顺序切块)。
func UnflattenDenseTensors[T DType](flat *Tensor[T], tensors []*Tensor[T]) ([]*Tensor[T], error) {
	if len(tensors) == 0 {
		return nil, fmt.Errorf("%w: unflatten_dense_tensors needs non-empty list", ErrShapeMismatch)
	}
	out := make([]*Tensor[T], len(tensors))
	off := 0
	for i, t := range tensors {
		n := t.impl.numel
		if off+n > flat.impl.numel {
			return nil, fmt.Errorf("%w: unflatten_dense_tensors flat numel %d < needed %d", ErrShapeMismatch, flat.impl.numel, off+n)
		}
		chunk, err := flat.Narrow(0, off, n)
		if err != nil {
			return nil, err
		}
		out[i], err = chunk.Reshape(t.impl.sizes...)
		if err != nil {
			return nil, err
		}
		off += n
	}
	return out, nil
}
