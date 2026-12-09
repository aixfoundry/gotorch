package gotorch

// math_misc.go：数学杂项族（W57）——diff/fmax/fmin/frexp/ldexp/gcd/lcm/fix/
// igamma/igammac 本体 + 本 lane 的 in-place 小件（hypot_/floor_divide_/
// copysign_ 标量/gcd_/lcm_）。全部 torch 2.12.1 探针钉值；Kron/Inner/Ger
// 置 matmul_more.go。激活/dropout in-place、stft、predicate 归 W58/W59/W60。

import (
	"fmt"
	"math"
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
