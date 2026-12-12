package gotorch

import (
	"errors"
	"fmt"
	"math"
	"slices"
)

// 前向模式 AD（torch.func.jvp 对齐首期）：与反向的 Jᵀ·g 相对，JVP 计算
// J·v——每个算子需要 jvp 规则（切线传播公式）。机制沿 autograd_create.go
// 先例（模式位 + 白名单 + 探针三件套）：
//   - 包级 forward-AD 帧栈（jvpDepth）+ 侧表 jvpTan（impl×层 → 切线；
//     单 goroutine，无锁）；
//   - jvp 规则注册表（opName×dtype → rule，沿 doubleGradOK 白名单先例；
//     带参数算子（dim/slope/beta）在各自 record 点传闭包覆盖）；
//   - record 在 forward 计算后、建图门前挂 jvpPropagate：模式关闭时一次
//     整数比较即返回（零开销先例同构），开启时对每个活跃层传播切线。
//
// 白名单外算子一旦收到切线即干净报错列出算子名（零容忍）；切线形状必须
// 与输入逐维一致（torch: "Trying to set a forward gradient that has a
// different size than that of the original Tensor"）。嵌套 Jvp（外层方向
// v2 过内层切线计算）由多层侧表自然支持：规则体内抑制本层传播、放行更外
// 层——复合算子的外层切线即二阶方向导数（HVP 语义，探针交叉验证）。

// ErrNoJVPRule is returned when a forward-AD (jvp) run reaches an op that
// carries a tangent but has no rule (whitelist); the message lists the op.
var ErrNoJVPRule = errors.New("gotorch: forward-mode AD (jvp) has no rule for op")

// ErrTangentShape mirrors torch's forward-gradient size error.
var ErrTangentShape = errors.New("gotorch: trying to set a forward gradient that has a different size than that of the original Tensor")

// jvpRuleFn is one op's tangent rule: primal inputs, per-input tangents
// (nil = constant/zero), primal output → output tangent.
type jvpRuleFn[T DType] = func(inputs, tans []*Tensor[T], out *Tensor[T]) (*Tensor[T], error)

// jvpKey keys the side table: an impl and the jvp frame layer that tracks it
// (nested Jvp frames each track their own dual layer).
type jvpKey struct {
	impl  any // *TensorImpl[T]
	layer int // 1-based frame depth
}

// jvpTan is the tangent side table (impl × layer → *Tensor[T]); jvpDepth
// counts active Jvp frames; jvpRuleFloor is the layer whose rule body is
// executing (layers ≤ floor are suppressed inside it: the rule's own layer
// must not regress through its composite ops, outer layers must flow — that
// is the nested-jvp/HVP semantics). Single-goroutine (gradMode precedent).
var (
	jvpTan       = map[jvpKey]any{}
	jvpDepth     = 0
	jvpRuleFloor = 0
)

// Jvp runs fn under forward-mode AD with the given input tangents and returns
// (fn result, tangent of that result). torch.func.jvp semantics: tangent
// shapes must match the inputs exactly (ErrTangentShape), tangents propagate
// through every recorded op of the subset whitelist (ErrNoJVPRule lists any
// op outside it that receives a tangent), outputs stay grad-tracking when the
// tangent inputs are, and a fn that never touches a tracked input yields a
// zero tangent. fn returns *Tensor[T] (single-output subset; V any keeps the
// torch.func shape, multi-output fns are a later extension). Op errors
// surface through the ops' own error returns — fn must check them.
func Jvp[T DType, V any](fn func() V, inputs, tangents []*Tensor[T]) (V, *Tensor[T], error) {
	var v V
	if len(inputs) != len(tangents) {
		return v, nil, fmt.Errorf("%w: jvp got %d tangents for %d inputs", ErrShapeMismatch, len(tangents), len(inputs))
	}
	for i := range inputs {
		if inputs[i] == nil || tangents[i] == nil {
			return v, nil, fmt.Errorf("%w: jvp input/tangent %d is nil", ErrShapeMismatch, i)
		}
		if !slices.Equal(inputs[i].Impl.Sizes, tangents[i].Impl.Sizes) {
			return v, nil, fmt.Errorf("%w (input %v, tangent %v, index %d)", ErrTangentShape, inputs[i].Impl.Sizes, tangents[i].Impl.Sizes, i)
		}
	}
	layer := jvpDepth + 1
	jvpDepth++
	defer func() {
		jvpDepth--
		for k := range jvpTan {
			if k.layer > jvpDepth {
				delete(jvpTan, k)
			}
		}
	}()
	for i := range inputs {
		jvpTan[jvpKey{any(inputs[i].Impl), layer}] = tangents[i]
	}
	out := fn()
	tout, ok := any(out).(*Tensor[T])
	if !ok || tout == nil {
		return out, nil, fmt.Errorf("gotorch: jvp fn must return a non-nil *Tensor[%T] (an op error surfaced as nil: check fn's error returns)", *new(T))
	}
	if tan, ok := jvpTan[jvpKey{any(tout.Impl), layer}]; ok {
		return out, tan.(*Tensor[T]), nil
	}
	// fn 未触及带切线的输入（常数输出）：torch 返回零切线。
	z, err := Zeros[T](tout.Impl.Sizes...)
	if err != nil {
		return out, nil, err
	}
	return out, z, nil
}

// jvpPropagate is the record hook: for each active layer not suppressed by a
// rule body, propagate the layer's input tangents through the op's rule and
// store the output tangent. Mode off = one integer compare (zero overhead).
func jvpPropagate[T DType](opName string, inputs []*Tensor[T], out *Tensor[T], override jvpRuleFn[T]) error {
	if jvpDepth == 0 {
		return nil
	}
	for L := 1; L <= jvpDepth; L++ {
		if L <= jvpRuleFloor {
			continue
		}
		tans := make([]*Tensor[T], len(inputs))
		anyTan := false
		for i, in := range inputs {
			if in == nil {
				continue
			}
			if tv, ok := jvpTan[jvpKey{any(in.Impl), L}]; ok {
				if tt, ok := tv.(*Tensor[T]); ok {
					tans[i] = tt
					anyTan = true
				}
			}
		}
		if !anyTan {
			continue
		}
		rule := override
		if rule == nil {
			rule = jvpRuleFor[T](opName)
		}
		if rule == nil {
			return fmt.Errorf("%w: %s (forward-AD rule whitelist, see autograd_jvp.go)", ErrNoJVPRule, opName)
		}
		saved := jvpRuleFloor
		jvpRuleFloor = L
		tan, err := rule(inputs, tans, out)
		jvpRuleFloor = saved
		if err != nil {
			return err
		}
		jvpTan[jvpKey{any(out.Impl), L}] = tan
	}
	return nil
}

// --- 规则注册表（opName × dtype → rule；doubleGradOK 白名单先例）---

// jvpRuleKey distinguishes the dtype a rule body was instantiated for (Go
// generic funcs need concrete instantiation; the zero value names the dtype).
type jvpRuleKey struct {
	name  string
	dtype any // any(zero T)
}

var jvpRules = map[jvpRuleKey]func(inputs, tans, out any) (any, error){}

// registerJVP stores one rule body for all names it covers.
func registerJVP[T DType](rule jvpRuleFn[T], names ...string) {
	var z T
	for _, name := range names {
		jvpRules[jvpRuleKey{name, any(z)}] = func(inputs, tans, out any) (any, error) {
			return rule(inputs.([]*Tensor[T]), tans.([]*Tensor[T]), out.(*Tensor[T]))
		}
	}
}

// jvpRuleFor resolves the registry rule for one op (nil = whitelist miss).
func jvpRuleFor[T DType](name string) jvpRuleFn[T] {
	var z T
	erased, ok := jvpRules[jvpRuleKey{name, any(z)}]
	if !ok {
		return nil
	}
	return func(inputs, tans []*Tensor[T], out *Tensor[T]) (*Tensor[T], error) {
		tan, err := erased(inputs, tans, out)
		if err != nil {
			return nil, err
		}
		return tan.(*Tensor[T]), nil
	}
}

// --- conv/pad JVP（conv 对 x/w 双线性、bias 常数；pad 是线性 gather）---

// jvpAccum folds the next tangent contribution into acc (nil acc takes h).
func jvpAccum[T DType](acc *Tensor[T], h *Tensor[T], err error) (*Tensor[T], error) {
	if err != nil {
		return nil, err
	}
	if acc == nil {
		return h, nil
	}
	return acc.Add(h)
}

// jvpBiasTan broadcasts a bias tangent [oc] over the conv output shape
// [n, oc, spatial...] (row-major: channel c's every position reads tb[c]).
func jvpBiasTan[T DType](tb *Tensor[T], outShape []int) (*Tensor[T], error) {
	oc := outShape[1]
	per := product(outShape) / (outShape[0] * oc)
	out := &Tensor[T]{Impl: &TensorImpl[T]{Data: make([]T, product(outShape))}}
	if err := out.Impl.SetSizesAndStrides(outShape, nil); err != nil {
		return nil, err
	}
	for i := range out.Impl.Data {
		out.Impl.Data[i] = flatValue(tb, (i/per)%oc)
	}
	return out, nil
}

// jvpConvTangent is the shared conv/conv-transpose tangent: t_out =
// conv(tx, w, nil-b) + conv(x, tw, nil-b) + bias tangent broadcast
// (torch.func.jvp 探针 conv_jvp*.py：x/w/bias 三向及 groups 变体一致).
func jvpConvTangent[T DType](tans []*Tensor[T], o *Tensor[T],
	txK, twK func(*Tensor[T]) (*Tensor[T], error)) (*Tensor[T], error) {
	var acc *Tensor[T]
	var err error
	if tx := tans[0]; tx != nil {
		h, herr := txK(tx)
		if herr != nil {
			return nil, herr
		}
		acc, err = jvpAccum(acc, h, nil)
		if err != nil {
			return nil, err
		}
	}
	if tw := tans[1]; tw != nil {
		h, herr := twK(tw)
		if herr != nil {
			return nil, herr
		}
		acc, err = jvpAccum(acc, h, nil)
		if err != nil {
			return nil, err
		}
	}
	if len(tans) > 2 && tans[2] != nil {
		bt, berr := jvpBiasTan(tans[2], o.Impl.Sizes)
		if berr != nil {
			return nil, berr
		}
		acc, err = jvpAccum(acc, bt, nil)
		if err != nil {
			return nil, err
		}
	}
	if acc == nil {
		return Zeros[T](o.Impl.Sizes...)
	}
	return acc, nil
}

// --- gather 形切线（池化 argmax / 排序源位置 / 索引族：J·v = 在记录的源
// 位置 gather 输入切线——探针钉，与 backward 的 Jᵀ·g scatter 相对）---

// jvpPoolGather gathers the input tangent at the recorded argmax positions
// (max-pool J·v: out_tangent[i] = v[arg[i]]).
func jvpPoolGather[T DType](v *Tensor[T], arg []int, outSizes []int) *Tensor[T] {
	data := make([]T, len(arg))
	for i, flat := range arg {
		data[i] = flatValue(v, flat)
	}
	out := &Tensor[T]{Impl: &TensorImpl[T]{Data: data}}
	_ = out.Impl.SetSizesAndStrides(outSizes, nil)
	return out
}

// jvpSortGather gathers the input tangent at each output's source position
// (Sort/TopK values channel: out_tangent[o] = v[idx[o] within o's lane]).
func jvpSortGather[T DType](v *Tensor[T], idx *Tensor[int64], d int, inSizes []int) *Tensor[T] {
	outStrides := contigStrides(idx.Impl.Sizes)
	outBases := laneBases(0, idx.Impl.Sizes, outStrides, d)
	inBases := laneBases(v.Impl.Offset, inSizes, v.Impl.Strides, d)
	sd := v.Impl.Strides[d]
	isd := outStrides[d]
	data := make([]T, idx.Impl.Numel)
	for lane := range outBases {
		for j := range idx.Impl.Sizes[d] {
			src := int(idx.Impl.Data[idx.Impl.Offset+outBases[lane]+j*isd])
			data[outBases[lane]+j*isd] = v.Impl.Data[inBases[lane]+src*sd]
		}
	}
	out := &Tensor[T]{Impl: &TensorImpl[T]{Data: data}}
	_ = out.Impl.SetSizesAndStrides(idx.Impl.Sizes, nil)
	return out
}

// jvpKthGather gathers KthValue's input tangent at the selected positions:
// out lane L reads v at lane L's d slot idx[L] (mirror of kthScatterGrad).
func jvpKthGather[T DType](v *Tensor[T], idx *Tensor[int64], d int, inSizes []int) *Tensor[T] {
	lane := make([]int, len(inSizes))
	data := make([]T, idx.Impl.Numel)
	for L := range idx.Impl.Numel {
		off := v.Impl.Offset
		for i := range inSizes {
			off += lane[i] * v.Impl.Strides[i]
		}
		data[L] = v.Impl.Data[off+int(idx.Impl.Data[idx.Impl.Offset+L])*v.Impl.Strides[d]]
		for i := len(inSizes) - 1; i >= 0; i-- {
			if i == d {
				continue
			}
			lane[i]++
			if lane[i] < inSizes[i] {
				break
			}
			lane[i] = 0
		}
	}
	out := &Tensor[T]{Impl: &TensorImpl[T]{Data: data}}
	_ = out.Impl.SetSizesAndStrides(idx.Impl.Sizes, nil)
	return out
}

func init() {
	registerJVPAll[float64]()
	registerJVPAll[float32]()
	registerJVPAll[Float16]()
	registerJVPAll[BFloat16]()
}

// registerJVPAll wires the whitelist for one dtype. 规则公式 = 各 backward
// 公式取 cotangent=1（create_graph recorded 复合同序，f' 复用既有公式路径）。
func registerJVPAll[T DType]() {
	registerJVP[T](jvpAdd[T], "Add")
	registerJVP[T](jvpSub[T], "Sub")
	registerJVP[T](jvpMul[T], "Mul")
	registerJVP[T](jvpDiv[T], "Div")
	registerJVP[T](jvpExp[T], "Exp")
	registerJVP[T](jvpLog[T], "Log")
	registerJVP[T](jvpSqrt[T], "Sqrt")
	registerJVP[T](jvpSin[T], "Sin")
	registerJVP[T](jvpCos[T], "Cos")
	registerJVP[T](jvpSigmoid[T], "Sigmoid")
	registerJVP[T](jvpTanh[T], "Tanh")
	registerJVP[T](jvpAbs[T], "Abs")
	registerJVP[T](jvpSquare[T], "Square")
	registerJVP[T](jvpReciprocal[T], "Reciprocal")
	registerJVP[T](jvpSiLU[T], "SiLU")
	registerJVP[T](jvpSoftplus[T], "Softplus")
	registerJVP[T](jvpGELU[T], "GELU")
	registerJVP[T](jvpRelu[T], "Relu")
	registerJVP[T](jvpMax[T], "Max")
	registerJVP[T](jvpMin[T], "Min")
	registerJVP[T](jvpMatMul[T], "MatMul", "MM", "Bmm")
	registerJVP[T](jvpView[T], "View", "Reshape")
	registerJVP[T](jvpExpand[T], "Expand")
	registerJVP[T](jvpPassthroughContig[T], "Contiguous")
	registerJVP[T](jvpPassthroughClone[T], "Clone")
	registerJVP[T](jvpT[T], "T")
	// R-next 扩展（公式 = backward 取 cotangent=1；带参算子经 record 闭包
	// 覆盖：Clamp/Amax/Amin/Median/Norm/LogSumExp/CumSum/Prod/CrossEntropyLoss/
	// Ldexp/AddMV/Inner/Cat/Permute/Narrow/Repeat/Flip/Roll）。
	registerJVP[T](jvpNeg[T], "Neg")
	registerJVP[T](jvpZeroTan[T], "Sign", "Trunc", "Floor", "Ceil", "Round")
	registerJVP[T](jvpRsqrt[T], "Rsqrt")
	registerJVP[T](jvpTanRule[T], "Tan")
	registerJVP[T](jvpAsin[T], "Asin")
	registerJVP[T](jvpAcos[T], "Acos")
	registerJVP[T](jvpAtan[T], "Atan")
	registerJVP[T](jvpSinh[T], "Sinh")
	registerJVP[T](jvpCosh[T], "Cosh")
	registerJVP[T](jvpCbrt[T], "Cbrt")
	registerJVP[T](jvpFrac[T], "Frac")
	registerJVP[T](jvpNanToNum[T], "NanToNum")
	registerJVP[T](jvpAtan2[T], "Atan2")
	registerJVP[T](jvpMaximum[T], "Maximum")
	registerJVP[T](jvpMinimum[T], "Minimum")
	registerJVP[T](jvpCopysign[T], "Copysign")
	registerJVP[T](jvpDot[T], "Dot")
	registerJVP[T](jvpMv[T], "Mv")
	registerJVP[T](jvpOuter[T], "Outer") // Ger 直通 Outer（无独立 record）
	// R-next 白名单大宗扩展（探针 /tmp/opencode/jvp_pins_r3*.py）：一元补全
	// + 杂项二元；带参算子（Softshrink/Threshold/Hardtanh/CELU/ELU/GLU/
	// AddCMul/AddCDiv）与索引/散射/排序/池化/上采样/fold 族在各自 record 点
	// 传闭包覆盖。Unique/FloorDivide 不注册：torch 无 forward AD（探针
	// "does not support it"）→ 切线抵达即 ErrNoJVPRule（零容忍）。
	registerJVP[T](jvpPow[T], "Pow")
	registerJVP[T](jvpExp2[T], "Exp2")
	registerJVP[T](jvpLog1p[T], "Log1p")
	registerJVP[T](jvpLog2[T], "Log2")
	registerJVP[T](jvpLog10[T], "Log10")
	registerJVP[T](jvpExpm1[T], "Expm1")
	registerJVP[T](jvpErf[T], "Erf")
	registerJVP[T](jvpErfc[T], "Erfc")
	registerJVP[T](jvpLogSigmoid[T], "LogSigmoid")
	registerJVP[T](jvpSoftsign[T], "Softsign")
	registerJVP[T](jvpTanhshrink[T], "Tanhshrink")
	registerJVP[T](jvpHardsigmoid[T], "Hardsigmoid")
	registerJVP[T](jvpHardswish[T], "Hardswish")
	registerJVP[T](jvpMish[T], "Mish")
	registerJVP[T](jvpSelu[T], "Selu")
	registerJVP[T](jvpRelu6[T], "Relu6")
	registerJVP[T](jvpPReLU[T], "PReLU")
	registerJVP[T](jvpLerp[T], "Lerp")
	registerJVP[T](jvpHypot[T], "Hypot")
	registerJVP[T](jvpXlogy[T], "Xlogy")
	registerJVP[T](jvpXlog1py[T], "Xlog1py")
	registerJVP[T](jvpFmod[T], "Fmod")
	registerJVP[T](jvpRemainder[T], "Remainder")
	// JVP 第三批小件（探针 /tmp/opencode/jvp_s3_*.py，2026-12）：
	// GELUApprox（tanh 近似变体，df = backward 核取 cot=1）+ special 域
	// torch forward-AD 支持子集（i0/i0e/i1/i1e/ndtri/digamma/trigamma——
	// bessel/多项式族 torch.func.jvp 静默零切线 → 白名单外零容忍，
	// jvpTorchNA）。
	registerJVP[T](jvpGELUApprox[T], "GELUApprox")
	registerJVP[T](jvpChain1x[T](i0GradF64), "I0")
	registerJVP[T](jvpChain1x[T](i0eGradF64), "I0e")
	registerJVP[T](jvpChain1x[T](i1GradF64), "I1")
	registerJVP[T](jvpChain1x[T](i1eGradF64), "I1e")
	registerJVP[T](jvpChain1y[T](ndtriGradF64), "Ndtri")
	registerJVP[T](jvpChain1x[T](trigamma), "Digamma")
	registerJVP[T](jvpChain1x[T](func(x float64) float64 { return polygammaK(2, x) }), "Trigamma")
}

// jvpChain1x binds an f'(x) formula into a registry rule (special 域切线 =
// t·f'(x)，df 复用既有 backward 公式).
func jvpChain1x[T DType](df func(float64) float64) jvpRuleFn[T] {
	return func(inputs, tans []*Tensor[T], _ *Tensor[T]) (*Tensor[T], error) {
		return jvpChain1(tans[0], inputs[0], df)
	}
}

// jvpChain1y binds an f'(out) formula (ndtri 先例：backward 以 out 求导).
func jvpChain1y[T DType](df func(float64) float64) jvpRuleFn[T] {
	return func(_, tans []*Tensor[T], out *Tensor[T]) (*Tensor[T], error) {
		return jvpChain1(tans[0], out, df)
	}
}

// jvpGELUApprox is the tanh-approximation GELU tangent: t·df(x), df = the
// backward kernel formula taken at cot=1 (torch 探针 gelu approx=tanh).
func jvpGELUApprox[T DType](inputs, tans []*Tensor[T], _ *Tensor[T]) (*Tensor[T], error) {
	const c = math.Sqrt2 / math.SqrtPi
	return binaryOp(nil, tans[0], inputs[0], func(l, xv T) T {
		return floatKernel2(l, xv, func(lf, xf float64) float64 {
			th := math.Tanh(c * (xf + 0.044715*xf*xf*xf))
			return lf * (0.5*(1+th) + xf*0.5*c*(1+3*0.044715*xf*xf)*(1-th*th))
		})
	})
}

// --- 算术（线性；AddS/MulS/DivS/RsubS 是带 scalarTensor 常数的 Add/Mul/
// Div/Sub 薄壳——常数槽切线 nil 即零修正，天然复用同一条规则）---

func jvpAdd[T DType](inputs, tans []*Tensor[T], out *Tensor[T]) (*Tensor[T], error) {
	ta, tb := tans[0], tans[1]
	switch {
	case ta == nil:
		return tb, nil
	case tb == nil:
		return ta, nil
	}
	return ta.Add(tb)
}

func jvpSub[T DType](inputs, tans []*Tensor[T], out *Tensor[T]) (*Tensor[T], error) {
	ta, tb := tans[0], tans[1]
	switch {
	case ta == nil:
		return tb.Neg()
	case tb == nil:
		return ta, nil
	}
	return ta.Sub(tb)
}

func jvpMul[T DType](inputs, tans []*Tensor[T], out *Tensor[T]) (*Tensor[T], error) {
	a, b := inputs[0], inputs[1]
	ta, tb := tans[0], tans[1]
	switch {
	case tb == nil:
		return ta.Mul(b)
	case ta == nil:
		return a.Mul(tb)
	}
	m1, err := ta.Mul(b)
	if err != nil {
		return nil, err
	}
	m2, err := a.Mul(tb)
	if err != nil {
		return nil, err
	}
	return m1.Add(m2)
}

func jvpDiv[T DType](inputs, tans []*Tensor[T], out *Tensor[T]) (*Tensor[T], error) {
	a, b := inputs[0], inputs[1]
	ta, tb := tans[0], tans[1]
	switch {
	case tb == nil:
		return ta.Div(b)
	case ta == nil:
		// −a·tb/b²
		q, err := a.Div(b)
		if err != nil {
			return nil, err
		}
		q, err = q.Div(b)
		if err != nil {
			return nil, err
		}
		return q.Neg()
	}
	// (ta⊙b − a⊙tb)/b²
	num, err := b.Mul(ta)
	if err != nil {
		return nil, err
	}
	m, err := a.Mul(tb)
	if err != nil {
		return nil, err
	}
	num, err = num.Sub(m)
	if err != nil {
		return nil, err
	}
	den, err := b.Mul(b)
	if err != nil {
		return nil, err
	}
	return num.Div(den)
}

// --- 元素级一元/激活：t_out = f'(x)⊙t_x，f' 即 backward 公式取
// cotangent=1（recorded 复合与 create_graph 分支同序）---

func jvpExp[T DType](inputs, tans []*Tensor[T], out *Tensor[T]) (*Tensor[T], error) {
	return tans[0].Mul(out) // f' = out
}

func jvpLog[T DType](inputs, tans []*Tensor[T], out *Tensor[T]) (*Tensor[T], error) {
	return tans[0].Div(inputs[0]) // f' = 1/x
}

func jvpSqrt[T DType](inputs, tans []*Tensor[T], out *Tensor[T]) (*Tensor[T], error) {
	// f' = 1/(2out)：先除 out 再乘 0.5（backward 同序，避开倒数精度损失）。
	d, err := tans[0].Div(out)
	if err != nil {
		return nil, err
	}
	return d.MulS(fromFloat64[T](0.5))
}

func jvpSin[T DType](inputs, tans []*Tensor[T], out *Tensor[T]) (*Tensor[T], error) {
	c, err := inputs[0].Cos() // f' = cos(x)
	if err != nil {
		return nil, err
	}
	return tans[0].Mul(c)
}

func jvpCos[T DType](inputs, tans []*Tensor[T], out *Tensor[T]) (*Tensor[T], error) {
	s, err := inputs[0].Sin() // f' = −sin(x)
	if err != nil {
		return nil, err
	}
	h, err := tans[0].Mul(s)
	if err != nil {
		return nil, err
	}
	return h.Neg()
}

func jvpSigmoid[T DType](inputs, tans []*Tensor[T], out *Tensor[T]) (*Tensor[T], error) {
	// f' = out·(1−out)，与 backward 同序 ((g·out)·(1−out))。
	h, err := tans[0].Mul(out)
	if err != nil {
		return nil, err
	}
	om, err := out.RsubS(oneTyped[T]())
	if err != nil {
		return nil, err
	}
	return h.Mul(om)
}

func jvpTanh[T DType](inputs, tans []*Tensor[T], out *Tensor[T]) (*Tensor[T], error) {
	// f' = 1−out²，与 backward 同序。
	sq, err := out.Mul(out)
	if err != nil {
		return nil, err
	}
	om, err := sq.RsubS(oneTyped[T]())
	if err != nil {
		return nil, err
	}
	return tans[0].Mul(om)
}

func jvpAbs[T DType](inputs, tans []*Tensor[T], out *Tensor[T]) (*Tensor[T], error) {
	sgn, err := inputs[0].Sign() // f' = sign(x)（常数掩码）
	if err != nil {
		return nil, err
	}
	return tans[0].Mul(sgn)
}

func jvpSquare[T DType](inputs, tans []*Tensor[T], out *Tensor[T]) (*Tensor[T], error) {
	// f'·t = 2·x⊙t：(t·x)+(t·x)，与 backward 同序。
	h, err := tans[0].Mul(inputs[0])
	if err != nil {
		return nil, err
	}
	return h.Add(h)
}

func jvpReciprocal[T DType](inputs, tans []*Tensor[T], out *Tensor[T]) (*Tensor[T], error) {
	// f' = −out²，与 backward 同序 ((t·out)·out) 取负。
	h, err := tans[0].Mul(out)
	if err != nil {
		return nil, err
	}
	h, err = h.Mul(out)
	if err != nil {
		return nil, err
	}
	return h.Neg()
}

func jvpSiLU[T DType](inputs, tans []*Tensor[T], out *Tensor[T]) (*Tensor[T], error) {
	// f' = σ·(1 + x·(1−σ))，与 backward recorded 复合同序。
	s, err := inputs[0].Sigmoid()
	if err != nil {
		return nil, err
	}
	h, err := tans[0].Mul(s)
	if err != nil {
		return nil, err
	}
	om, err := s.RsubS(oneTyped[T]())
	if err != nil {
		return nil, err
	}
	xo, err := om.Mul(inputs[0])
	if err != nil {
		return nil, err
	}
	inner, err := xo.AddS(oneTyped[T]())
	if err != nil {
		return nil, err
	}
	return h.Mul(inner)
}

func jvpSoftplus[T DType](inputs, tans []*Tensor[T], out *Tensor[T]) (*Tensor[T], error) {
	// f' = σ(x)（backward 复合：neg→exp→+1→reciprocal，同序；x>20 阈值支
	// 首期容差同 backward 注释）。
	e, err := inputs[0].Neg()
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
	return tans[0].Mul(inv)
}

func jvpGELU[T DType](inputs, tans []*Tensor[T], out *Tensor[T]) (*Tensor[T], error) {
	// recorded 复合（torch 探针 2026-12：gelu jvp 切线带图且 d(t)/dx =
	// gelu''·v ≠ 0 → df 侧须保留 x 依赖；erf/exp/add/mul 全在 jvp 白名单，
	// 规则层经 jvpRuleFloor 抑制。值与原 raw geluGrad 核一致，钉值容差
	// 1e-12 覆盖复合重排的末位舍入）：
	// df = 0.5·(1+erf(x/√2)) + x·e^{−x²/2}/√(2π)。
	x := inputs[0]
	sq2i, err := x.Mul(scalarTensor(fromFloat64[T](1 / math.Sqrt2)))
	if err != nil {
		return nil, err
	}
	e, err := sq2i.Erf()
	if err != nil {
		return nil, err
	}
	cdf, err := e.Add(scalarTensor(oneTyped[T]()))
	if err != nil {
		return nil, err
	}
	cdf, err = cdf.Mul(scalarTensor(fromFloat64[T](0.5)))
	if err != nil {
		return nil, err
	}
	x2, err := x.Mul(x)
	if err != nil {
		return nil, err
	}
	pe, err := x2.Mul(scalarTensor(fromFloat64[T](-0.5)))
	if err != nil {
		return nil, err
	}
	pdf, err := pe.Exp()
	if err != nil {
		return nil, err
	}
	pdf, err = pdf.Mul(scalarTensor(fromFloat64[T](1 / math.Sqrt(2*math.Pi))))
	if err != nil {
		return nil, err
	}
	xp, err := x.Mul(pdf)
	if err != nil {
		return nil, err
	}
	df, err := cdf.Add(xp)
	if err != nil {
		return nil, err
	}
	return tans[0].Mul(df)
}

func jvpRelu[T DType](inputs, tans []*Tensor[T], out *Tensor[T]) (*Tensor[T], error) {
	// f'·t = t·step(out>0)：recorded GradM 形态（torch 探针 2026-12：relu
	// jvp 切线带图且 d(t)/dx ≡ 0 → tan 槽同核链、x 槽零梯度；值与原 raw
	// fused 内核逐位一致）。
	var zero T
	fused := func(g, o *Tensor[T]) (*Tensor[T], error) {
		return binaryOp(nil, g, o, func(gv, ov T) T {
			if gtAny(any(ov), any(zero)) {
				return gv
			}
			return zero
		})
	}
	return Custom[T]("ReluTan", []*Tensor[T]{tans[0], inputs[0]},
		func() (*Tensor[T], error) { return fused(tans[0], out) },
		func(g2, _ *Tensor[T]) ([]*Tensor[T], error) {
			gm, err := fused(g2, out)
			if err != nil {
				return nil, err
			}
			gz, err := Zeros[T](inputs[0].Impl.Sizes...)
			if err != nil {
				return nil, err
			}
			return []*Tensor[T]{gm, gz}, nil
		})
}

// jvpMax/jvpMin：t_out = t 在 first-seen extreme 位置（mask⊙t 再求和，
// 值精确；tie 沿 first-seen 约定，复用 backward 的 extremeMask）。
func jvpMax[T DType](inputs, tans []*Tensor[T], out *Tensor[T]) (*Tensor[T], error) {
	mask, err := extremeMask(inputs[0], true)
	if err != nil {
		return nil, err
	}
	m, err := tans[0].Mul(mask)
	if err != nil {
		return nil, err
	}
	return m.Sum()
}

func jvpMin[T DType](inputs, tans []*Tensor[T], out *Tensor[T]) (*Tensor[T], error) {
	mask, err := extremeMask(inputs[0], false)
	if err != nil {
		return nil, err
	}
	m, err := tans[0].Mul(mask)
	if err != nil {
		return nil, err
	}
	return m.Sum()
}

// --- matmul 族：J·v = 另一组 matmul（tA@B + A@tB；Addmm/Addbmm/Baddbmm
// 在各自 record 点带 α/β 闭包覆盖——β=0 沿 forward 不读 input，切线跳过，
// 探针钉：NaN input 切线不传播）---

// jvpMMTangent computes t1@m2 + m1@t2 with nil tangents passing through
// (tangent shapes are pinned equal to the primals at the Jvp entry).
func jvpMMTangent[T DType](t1, m1, t2, m2 *Tensor[T]) (*Tensor[T], error) {
	switch {
	case t1 == nil:
		return MatMul(m1, t2)
	case t2 == nil:
		return MatMul(t1, m2)
	}
	r1, err := MatMul(t1, m2)
	if err != nil {
		return nil, err
	}
	r2, err := MatMul(m1, t2)
	if err != nil {
		return nil, err
	}
	return r1.Add(r2)
}

func jvpMatMul[T DType](inputs, tans []*Tensor[T], out *Tensor[T]) (*Tensor[T], error) {
	return jvpMMTangent(tans[0], inputs[0], tans[1], inputs[1])
}

// jvpAffineMM is the shared Addmm/Baddbmm tangent tail: α·(mm tangent) +
// β·input tangent, with β=0 skipping the input exactly like the forward.
func jvpAffineMM[T DType](mmTan *Tensor[T], ti *Tensor[T], beta, alpha T, out *Tensor[T]) (*Tensor[T], error) {
	var acc *Tensor[T]
	var err error
	if mmTan != nil {
		acc, err = mmTan.MulS(alpha)
		if err != nil {
			return nil, err
		}
	}
	if beta != zeroTyped[T]() && ti != nil {
		s, err := ti.MulS(beta)
		if err != nil {
			return nil, err
		}
		if acc == nil {
			acc = s
		} else {
			acc, err = acc.Add(s)
			if err != nil {
				return nil, err
			}
		}
	}
	if acc == nil {
		return Zeros[T](out.Impl.Sizes...)
	}
	return acc, nil
}

// --- 视图族（tangent 同视图直通）---

func jvpView[T DType](inputs, tans []*Tensor[T], out *Tensor[T]) (*Tensor[T], error) {
	// 元素顺序不变 → tangent 重排到输出形状（Reshape 处理非连续切线）。
	return tans[0].Reshape(out.Impl.Sizes...)
}

func jvpExpand[T DType](inputs, tans []*Tensor[T], out *Tensor[T]) (*Tensor[T], error) {
	return tans[0].Expand(out.Impl.Sizes...)
}

func jvpPassthroughContig[T DType](inputs, tans []*Tensor[T], out *Tensor[T]) (*Tensor[T], error) {
	return tans[0].Contiguous(), nil
}

func jvpPassthroughClone[T DType](inputs, tans []*Tensor[T], out *Tensor[T]) (*Tensor[T], error) {
	return tans[0].Clone(), nil
}

func jvpT[T DType](inputs, tans []*Tensor[T], out *Tensor[T]) (*Tensor[T], error) {
	return tans[0].T()
}

// --- R-next 扩展：元素级一元（公式 = 各 backward 公式取 cotangent=1，
// half 沿 floatKernel/binaryOp 内核 decode→f32→RNE 纪律）---

func jvpNeg[T DType](inputs, tans []*Tensor[T], out *Tensor[T]) (*Tensor[T], error) {
	return tans[0].Neg()
}

// jvpZeroTan 覆盖 f'=0 的算子（Sign/Trunc/Floor/Ceil/Round）。
func jvpZeroTan[T DType](inputs, tans []*Tensor[T], out *Tensor[T]) (*Tensor[T], error) {
	return Zeros[T](out.Impl.Sizes...)
}

func jvpRsqrt[T DType](inputs, tans []*Tensor[T], out *Tensor[T]) (*Tensor[T], error) {
	// f'·t = −t/(2·out³)：与 backward 同序 ((t·out)·out·out)·(−0.5)。
	h, err := tans[0].Mul(out)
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
	return h3.MulS(fromFloat64[T](-0.5))
}

func jvpTanRule[T DType](inputs, tans []*Tensor[T], out *Tensor[T]) (*Tensor[T], error) {
	// f' = 1+out²（backward 同核，极点附近 out 形式避免重复算 cos）。
	return binaryOp(nil, tans[0], out, func(l, o T) T {
		return floatKernel2(l, o, func(gl, ol float64) float64 { return gl * (1 + ol*ol) })
	})
}

func jvpAsin[T DType](inputs, tans []*Tensor[T], out *Tensor[T]) (*Tensor[T], error) {
	return binaryOp(nil, tans[0], inputs[0], func(l, x T) T {
		return floatKernel2(l, x, func(gl, xl float64) float64 { return gl / math.Sqrt(1-xl*xl) })
	})
}

func jvpAcos[T DType](inputs, tans []*Tensor[T], out *Tensor[T]) (*Tensor[T], error) {
	h, err := jvpAsin(inputs, tans, out)
	if err != nil {
		return nil, err
	}
	return h.Neg()
}

func jvpAtan[T DType](inputs, tans []*Tensor[T], out *Tensor[T]) (*Tensor[T], error) {
	return binaryOp(nil, tans[0], inputs[0], func(l, x T) T {
		return floatKernel2(l, x, func(gl, xl float64) float64 { return gl / (1 + xl*xl) })
	})
}

func jvpSinh[T DType](inputs, tans []*Tensor[T], out *Tensor[T]) (*Tensor[T], error) {
	g, err := chainGrad(tans[0], inputs[0], floatFn1[T](math.Cosh))
	if err != nil {
		return nil, err
	}
	return g[0], nil
}

func jvpCosh[T DType](inputs, tans []*Tensor[T], out *Tensor[T]) (*Tensor[T], error) {
	g, err := chainGrad(tans[0], inputs[0], floatFn1[T](math.Sinh))
	if err != nil {
		return nil, err
	}
	return g[0], nil
}

func jvpCbrt[T DType](inputs, tans []*Tensor[T], out *Tensor[T]) (*Tensor[T], error) {
	// f' = 1/(3·out²)，out=0 取次梯度 0（backward 同款探针约定）。
	return binaryOp(nil, tans[0], out, func(l, o T) T {
		return floatKernel2(l, o, func(gl, ol float64) float64 {
			if ol == 0 {
				return 0
			}
			return gl / (3 * ol * ol)
		})
	})
}

func jvpFrac[T DType](inputs, tans []*Tensor[T], out *Tensor[T]) (*Tensor[T], error) {
	return tans[0], nil // f' = 1（非整数支，整数点 torch 亦为 1）
}

func jvpNanToNum[T DType](inputs, tans []*Tensor[T], out *Tensor[T]) (*Tensor[T], error) {
	// f' 仅在输入有限处为 1（探针 [1,0,0,0]，backward 同核）。
	return binaryOp(nil, tans[0], inputs[0], func(l, x T) T {
		return floatKernel2(l, x, func(gl, xl float64) float64 {
			if math.IsNaN(xl) || math.IsInf(xl, 0) {
				return 0
			}
			return gl
		})
	})
}

// --- 二元/杂项 ---

func jvpAtan2[T DType](inputs, tans []*Tensor[T], out *Tensor[T]) (*Tensor[T], error) {
	// (ta·b − a·tb)/(a²+b²)；den 复用 backward 的 atan2Denom。
	a, b := inputs[0], inputs[1]
	den, err := atan2Denom(a, b)
	if err != nil {
		return nil, err
	}
	switch {
	case tans[1] == nil:
		ha, err := binaryOp(nil, tans[0], b, arith[T]().mul)
		if err != nil {
			return nil, err
		}
		return binaryOp(nil, ha, den, arith[T]().div)
	case tans[0] == nil:
		hb, err := binaryOp(nil, a, tans[1], arith[T]().mul)
		if err != nil {
			return nil, err
		}
		hb, err = binaryOp(nil, hb, den, arith[T]().div)
		if err != nil {
			return nil, err
		}
		return hb.Neg()
	}
	ha, err := binaryOp(nil, tans[0], b, arith[T]().mul)
	if err != nil {
		return nil, err
	}
	hb, err := binaryOp(nil, a, tans[1], arith[T]().mul)
	if err != nil {
		return nil, err
	}
	num, err := binaryOp(nil, ha, hb, arith[T]().sub)
	if err != nil {
		return nil, err
	}
	return binaryOp(nil, num, den, arith[T]().div)
}

// jvpExtremum2 是 Maximum/Minimum 的切线：胜侧全切线、平局两侧均值
// （探针钉：tie (ta+tb)/2，与 amax 同款 torch 语义）。NaN 位探针裁定
// （2026-12 jvp_s3_nan*.py）：forward AD 走 where 选择语义——无序对
// （任一侧 NaN，含 NaN/NaN）不进平局均值分支，a 侧权重恒 0、b 侧恒 1
// （torch maximum NaN 对 ta-only [0,0,0]、tb-only 全量）；与 backward 的
// NaN 对双侧全量（p18）不同源，两语义各自探针钉。
func jvpExtremum2[T DType](inputs, tans []*Tensor[T], wantMax bool) (*Tensor[T], error) {
	a, b := inputs[0], inputs[1]
	outShape := inputsOutShape(a, b)
	// unordered reports an IEEE-unordered pair (either side NaN): forward AD
	// selects the b-side there (where(x>y, ta, tb) 的 else 支，探针钉)。
	unordered := func(x, y T) bool {
		return isNaNAny(any(x)) || isNaNAny(any(y))
	}
	// wA：a 侧权重（胜 1 / 平 0.5 / 无序 0）；wB：b 侧（镜像，无序 1）。
	wA := func(x, y T) T {
		if unordered(x, y) {
			return zeroTyped[T]()
		}
		gt, lt := gtAny(any(x), any(y)), gtAny(any(y), any(x))
		switch {
		case (gt && wantMax) || (lt && !wantMax):
			return oneTyped[T]()
		case !gt && !lt:
			return fromFloat64[T](0.5)
		}
		return zeroTyped[T]()
	}
	wB := func(x, y T) T {
		if unordered(x, y) {
			return oneTyped[T]()
		}
		return wA(y, x)
	}
	ta, tb := tans[0], tans[1]
	switch {
	case tb == nil:
		w1, err := binaryOp(nil, a, b, wA)
		if err != nil {
			return nil, err
		}
		return binaryOp(nil, broadcastTensor(outShape, ta), w1, arith[T]().mul)
	case ta == nil:
		w2, err := binaryOp(nil, a, b, wB)
		if err != nil {
			return nil, err
		}
		return binaryOp(nil, broadcastTensor(outShape, tb), w2, arith[T]().mul)
	}
	w1, err := binaryOp(nil, a, b, wA)
	if err != nil {
		return nil, err
	}
	w2, err := binaryOp(nil, a, b, wB)
	if err != nil {
		return nil, err
	}
	ha, err := binaryOp(nil, broadcastTensor(outShape, ta), w1, arith[T]().mul)
	if err != nil {
		return nil, err
	}
	hb, err := binaryOp(nil, broadcastTensor(outShape, tb), w2, arith[T]().mul)
	if err != nil {
		return nil, err
	}
	return binaryOp(nil, ha, hb, arith[T]().add)
}

// jvpMaximum/jvpMinimum：胜侧全切线、平局均值（f16 经 fromFloat64 RNE）。
func jvpMaximum[T DType](inputs, tans []*Tensor[T], out *Tensor[T]) (*Tensor[T], error) {
	return jvpExtremum2(inputs, tans, true)
}

func jvpMinimum[T DType](inputs, tans []*Tensor[T], out *Tensor[T]) (*Tensor[T], error) {
	return jvpExtremum2(inputs, tans, false)
}

func jvpCopysign[T DType](inputs, tans []*Tensor[T], out *Tensor[T]) (*Tensor[T], error) {
	// f'·t = t·sign(a)·sign(b)（a=0 处 0，torch 次梯度）；b 侧切线恒 0
	// （backward ∂/∂b≡0 探针钉）。核 = backward da 公式取 cot=1。
	da, err := binaryOp(nil, inputs[0], inputs[1], func(x, y T) T {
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
	ta := broadcastTensor(inputsOutShape(inputs[0], inputs[1]), tans[0])
	return binaryOp(nil, ta, da, arith[T]().mul)
}

// --- matmul 补 ---

func jvpDot[T DType](inputs, tans []*Tensor[T], out *Tensor[T]) (*Tensor[T], error) {
	a, b := inputs[0], inputs[1]
	switch {
	case tans[1] == nil:
		h, err := binaryOp(nil, tans[0], b, arith[T]().mul)
		if err != nil {
			return nil, err
		}
		return h.Sum()
	case tans[0] == nil:
		h, err := binaryOp(nil, a, tans[1], arith[T]().mul)
		if err != nil {
			return nil, err
		}
		return h.Sum()
	}
	ha, err := binaryOp(nil, tans[0], b, arith[T]().mul)
	if err != nil {
		return nil, err
	}
	hb, err := binaryOp(nil, a, tans[1], arith[T]().mul)
	if err != nil {
		return nil, err
	}
	h, err := binaryOp(nil, ha, hb, arith[T]().add)
	if err != nil {
		return nil, err
	}
	return h.Sum()
}

func jvpMv[T DType](inputs, tans []*Tensor[T], out *Tensor[T]) (*Tensor[T], error) {
	return jvpMMTangent(tans[0], inputs[0], tans[1], inputs[1])
}

func jvpOuter[T DType](inputs, tans []*Tensor[T], out *Tensor[T]) (*Tensor[T], error) {
	a, b := inputs[0], inputs[1]
	switch {
	case tans[1] == nil:
		return Outer(tans[0], b)
	case tans[0] == nil:
		return Outer(a, tans[1])
	}
	o1, err := Outer(tans[0], b)
	if err != nil {
		return nil, err
	}
	o2, err := Outer(a, tans[1])
	if err != nil {
		return nil, err
	}
	return o1.Add(o2)
}

// --- R-next 白名单大宗扩展（FA2 R-next 清单）：一元补全/杂项二元/索引散射
// 族。公式 = 各 backward raw 公式取 cot=1；带参算子（lambd/threshold/alpha/
// dim/value）在各自 record 点传闭包覆盖；索引/散射/池化/上采样/fold 族切线
// = 同算子作用于切线（线性）或 argmax/源位置 gather（探针钉，
// /tmp/opencode/jvp_pins_r3*.py）。广播二元：贡献在 out 形状求和
//（jvpExtremum2/jvpAtan2 先例，jvp 入口已钉切线=输入形状）。---

// jvpChain1 is t·f'(x) elementwise for smooth unary activations (backward
// raw kernel same op order, cot=1).
func jvpChain1[T DType](tan, x *Tensor[T], df func(float64) float64) (*Tensor[T], error) {
	return binaryOp(nil, tan, x, func(l, xv T) T {
		return floatKernel2(l, xv, func(gl, xl float64) float64 { return gl * df(xl) })
	})
}

// jvpMask1 is t·keep(x) for mask-type activations (torch 探针：闭区间/开区间
// 边界沿各 backward 钉值语义).
func jvpMask1[T DType](tan, x *Tensor[T], keep func(float64) bool) (*Tensor[T], error) {
	return binaryOp(nil, tan, x, func(l, xv T) T {
		return floatKernel2(l, xv, func(gl, xl float64) float64 {
			if keep(xl) {
				return gl
			}
			return 0
		})
	})
}

func jvpPow[T DType](inputs, tans []*Tensor[T], out *Tensor[T]) (*Tensor[T], error) {
	x, b := inputs[0], inputs[1]
	shape := out.Impl.Sizes
	var acc *Tensor[T]
	if tx := tans[0]; tx != nil {
		// t·b·x^(b−1)：backward raw 同序 (g·b)·p1；负底数 NaN 语义与 raw 一致。
		p1, err := binaryOp(nil, x, b, func(a, e T) T { return fnPow(a, subOne(e)) })
		if err != nil {
			return nil, err
		}
		h, err := binaryOp(nil, broadcastTensor(shape, tx), b, arith[T]().mul)
		if err != nil {
			return nil, err
		}
		acc, err = binaryOp(nil, h, p1, arith[T]().mul)
		if err != nil {
			return nil, err
		}
	}
	if tb := tans[1]; tb != nil {
		// tb·out·ln(x)：backward raw 同序 (g·out)·ln(x)。
		la, err := unary(x, func(v T) T { return floatKernel(v, math.Log) })
		if err != nil {
			return nil, err
		}
		ho, err := binaryOp(nil, out, la, arith[T]().mul)
		if err != nil {
			return nil, err
		}
		h, err := binaryOp(nil, broadcastTensor(shape, tb), ho, arith[T]().mul)
		if err != nil {
			return nil, err
		}
		if acc == nil {
			acc = h
		} else {
			acc, err = acc.Add(h)
			if err != nil {
				return nil, err
			}
		}
	}
	return acc, nil
}

func jvpExp2[T DType](inputs, tans []*Tensor[T], out *Tensor[T]) (*Tensor[T], error) {
	// t·out·ln2：backward 同序 (g·out)·ln2。
	h, err := tans[0].Mul(out)
	if err != nil {
		return nil, err
	}
	h, err = unary(h, func(v T) T { return scaleFloat(v, math.Ln2) })
	if err != nil {
		return nil, err
	}
	return h, nil
}

func jvpLog1p[T DType](inputs, tans []*Tensor[T], out *Tensor[T]) (*Tensor[T], error) {
	den, err := addOneTensor(inputs[0]) // f' = 1/(1+x)
	if err != nil {
		return nil, err
	}
	return tans[0].Div(den)
}

func jvpLog2[T DType](inputs, tans []*Tensor[T], out *Tensor[T]) (*Tensor[T], error) {
	g, err := logBaseGrad(tans[0], inputs[0], math.Ln2) // f' = 1/(x·ln2)
	if err != nil {
		return nil, err
	}
	return g[0], nil
}

func jvpLog10[T DType](inputs, tans []*Tensor[T], out *Tensor[T]) (*Tensor[T], error) {
	g, err := logBaseGrad(tans[0], inputs[0], math.Ln10)
	if err != nil {
		return nil, err
	}
	return g[0], nil
}

func jvpExpm1[T DType](inputs, tans []*Tensor[T], out *Tensor[T]) (*Tensor[T], error) {
	den, err := addOneTensor(out) // f' = out+1
	if err != nil {
		return nil, err
	}
	return tans[0].Mul(den)
}

func jvpErf[T DType](inputs, tans []*Tensor[T], out *Tensor[T]) (*Tensor[T], error) {
	return jvpChain1(tans[0], inputs[0], erfDeriv) // 2/√π·e^{−x²}
}

func jvpErfc[T DType](inputs, tans []*Tensor[T], out *Tensor[T]) (*Tensor[T], error) {
	return jvpChain1(tans[0], inputs[0], func(x float64) float64 { return -erfDeriv(x) })
}

func jvpLogSigmoid[T DType](inputs, tans []*Tensor[T], out *Tensor[T]) (*Tensor[T], error) {
	return jvpChain1(tans[0], inputs[0], func(x float64) float64 { return 1 / (1 + math.Exp(x)) }) // σ(−x)
}

// jvpSoftsign/jvpTanhshrink/jvpHardsigmoid/jvpHardswish/jvpMish/jvpSelu：
// 平滑/分段光滑一元激活，公式 = backward raw 核取 cot=1。
func jvpSoftsign[T DType](inputs, tans []*Tensor[T], out *Tensor[T]) (*Tensor[T], error) {
	return jvpChain1(tans[0], inputs[0], func(x float64) float64 {
		d := 1 + math.Abs(x)
		return 1 / (d * d)
	})
}

func jvpTanhshrink[T DType](inputs, tans []*Tensor[T], out *Tensor[T]) (*Tensor[T], error) {
	return jvpChain1(tans[0], inputs[0], func(x float64) float64 {
		th := math.Tanh(x)
		return th * th
	})
}

func jvpHardsigmoid[T DType](inputs, tans []*Tensor[T], out *Tensor[T]) (*Tensor[T], error) {
	// torch forward-AD 核乘的是 f32 字面量 0.16666667f（f64 列探针
	// 0.10000000298023223 = 0.6·f32(1/6)，非 f64 的 1/6）——按探针钉同常数。
	const sixthF32 = 0.16666667163372039794921875 // float32(1/6)
	return jvpChain1(tans[0], inputs[0], func(x float64) float64 {
		if x > -3 && x < 3 {
			return sixthF32
		}
		return 0
	})
}

func jvpHardswish[T DType](inputs, tans []*Tensor[T], out *Tensor[T]) (*Tensor[T], error) {
	return jvpChain1(tans[0], inputs[0], func(x float64) float64 {
		switch {
		case x < -3:
			return 0
		case x <= 3:
			return x/3 + 0.5
		default:
			return 1
		}
	})
}

func jvpMish[T DType](inputs, tans []*Tensor[T], out *Tensor[T]) (*Tensor[T], error) {
	return jvpChain1(tans[0], inputs[0], func(x float64) float64 {
		th := math.Tanh(softplusStable(x))
		return th + x*sigmoidStable(x)*(1-th*th)
	})
}

func jvpSelu[T DType](inputs, tans []*Tensor[T], out *Tensor[T]) (*Tensor[T], error) {
	return jvpChain1(tans[0], inputs[0], seluGrad)
}

func jvpRelu6[T DType](inputs, tans []*Tensor[T], out *Tensor[T]) (*Tensor[T], error) {
	// 探针钉：grad 仅在 0 < x < 6 严格内（Clamp(0,6) 端点闭性）。
	return jvpMask1(tans[0], inputs[0], func(x float64) bool { return x > 0 && x < 6 })
}

// jvpPReLU：out_tan = (x>0 ? tx : tx·w_c) + (x<0 ? x·tw_c : 0)（kink x=0 →
// tx·w_c，与 backward 钉值同核；weight 是输入槽，tw 为其切线）。
func jvpPReLU[T DType](inputs, tans []*Tensor[T], out *Tensor[T]) (*Tensor[T], error) {
	x, w := inputs[0], inputs[1]
	tx, tw := tans[0], tans[1]
	if tx == nil && tw == nil {
		return Zeros[T](out.Impl.Sizes...)
	}
	chForm := w.Impl.Numel > 1
	xs := x.Impl.Sizes
	chanOf := make([]int, x.Impl.Numel)
	if chForm {
		idx := make([]int, len(xs))
		for i := range chanOf {
			chanOf[i] = idx[1]
			increment(idx, xs)
		}
	}
	wd := make([]float64, w.Impl.Numel)
	for i, v := range w.Impl.Data {
		wd[i] = asFloat64(v)
	}
	xc := x.ContiguousInto()
	var tan *Tensor[T]
	if tx != nil {
		tc := tx.ContiguousInto()
		gd := make([]T, x.Impl.Numel)
		for i := range gd {
			gd[i] = tc.Impl.Data[i]
			if asFloat64(xc.Impl.Data[i]) <= 0 {
				gd[i] = scaleFloat(gd[i], wd[chanOf[i]])
			}
		}
		tan = &Tensor[T]{Impl: contigImpl(gd, xs)}
	}
	if tw != nil {
		twc := tw.ContiguousInto()
		z, zerr := Zeros[T](out.Impl.Sizes...)
		if zerr != nil {
			return nil, zerr
		}
		zc := z.ContiguousInto()
		for i := range chanOf {
			if asFloat64(xc.Impl.Data[i]) < 0 {
				ci := chanOf[i]
				v := asFloat64(xc.Impl.Data[i]) * asFloat64(twc.Impl.Data[twc.Impl.Offset+ci])
				zc.Impl.Data[zc.Impl.Offset+i] = fromFloat64[T](asFloat64(zc.Impl.Data[zc.Impl.Offset+i]) + v)
			}
		}
		if tan == nil {
			tan = z
		} else {
			h, herr := tan.Add(z)
			if herr != nil {
				return nil, herr
			}
			tan = h
		}
	}
	return tan, nil
}

// --- 杂项二元/三元（Lerp/Hypot/Xlogy/Xlog1py/Fmod/Remainder 注册表；
// AddCMul/AddCDiv 的 value 标量在 record 点闭包覆盖）---

func jvpLerp[T DType](inputs, tans []*Tensor[T], out *Tensor[T]) (*Tensor[T], error) {
	s, e, w := inputs[0], inputs[1], inputs[2]
	shape := out.Impl.Sizes
	omw := func(v T) T { return fromFloat64[T](1 - asFloat64(v)) }
	var acc *Tensor[T]
	add := func(h *Tensor[T], err error) (*Tensor[T], error) {
		if err != nil {
			return nil, err
		}
		if acc == nil {
			return h, nil
		}
		return acc.Add(h)
	}
	var err error
	if ts := tans[0]; ts != nil {
		ow, oerr := unary(w, omw)
		if oerr != nil {
			return nil, oerr
		}
		acc, err = add(binaryOp(nil, broadcastTensor(shape, ts), ow, arith[T]().mul))
		if err != nil {
			return nil, err
		}
	}
	if te := tans[1]; te != nil {
		acc, err = add(binaryOp(nil, broadcastTensor(shape, te), w, arith[T]().mul))
		if err != nil {
			return nil, err
		}
	}
	if tw := tans[2]; tw != nil {
		diff, derr := binaryOp(nil, e, s, arith[T]().sub)
		if derr != nil {
			return nil, derr
		}
		acc, err = add(binaryOp(nil, broadcastTensor(shape, tw), diff, arith[T]().mul))
		if err != nil {
			return nil, err
		}
	}
	if acc == nil {
		return Zeros[T](shape...)
	}
	return acc, nil
}

func jvpHypot[T DType](inputs, tans []*Tensor[T], out *Tensor[T]) (*Tensor[T], error) {
	a, b := inputs[0], inputs[1]
	shape := out.Impl.Sizes
	var acc *Tensor[T]
	var err error
	add := func(h *Tensor[T], e error) (*Tensor[T], error) {
		if e != nil {
			return nil, e
		}
		if acc == nil {
			return h, nil
		}
		return acc.Add(h)
	}
	if ta := tans[0]; ta != nil {
		h, herr := binaryOp(nil, broadcastTensor(shape, ta), a, arith[T]().mul)
		if herr != nil {
			return nil, herr
		}
		acc, err = add(binaryOp(nil, h, out, arith[T]().div))
		if err != nil {
			return nil, err
		}
	}
	if tb := tans[1]; tb != nil {
		h, herr := binaryOp(nil, broadcastTensor(shape, tb), b, arith[T]().mul)
		if herr != nil {
			return nil, herr
		}
		acc, err = add(binaryOp(nil, h, out, arith[T]().div))
		if err != nil {
			return nil, err
		}
	}
	if acc == nil {
		return Zeros[T](shape...)
	}
	return acc, nil
}

func jvpXlogy[T DType](inputs, tans []*Tensor[T], out *Tensor[T]) (*Tensor[T], error) {
	x, y := inputs[0], inputs[1]
	shape := out.Impl.Sizes
	var acc *Tensor[T]
	var err error
	add := func(h *Tensor[T], e error) (*Tensor[T], error) {
		if e != nil {
			return nil, e
		}
		if acc == nil {
			return h, nil
		}
		return acc.Add(h)
	}
	if tx := tans[0]; tx != nil {
		ly, lerr := unary(y, floatFn1[T](math.Log))
		if lerr != nil {
			return nil, lerr
		}
		acc, err = add(binaryOp(nil, broadcastTensor(shape, tx), ly, arith[T]().mul))
		if err != nil {
			return nil, err
		}
	}
	if ty := tans[1]; ty != nil {
		gy, gerr := binaryOp(nil, x, y, arith[T]().div)
		if gerr != nil {
			return nil, gerr
		}
		acc, err = add(binaryOp(nil, broadcastTensor(shape, ty), gy, arith[T]().mul))
		if err != nil {
			return nil, err
		}
	}
	if acc == nil {
		return Zeros[T](shape...)
	}
	return acc, nil
}

func jvpXlog1py[T DType](inputs, tans []*Tensor[T], out *Tensor[T]) (*Tensor[T], error) {
	x, y := inputs[0], inputs[1]
	shape := out.Impl.Sizes
	var acc *Tensor[T]
	var err error
	add := func(h *Tensor[T], e error) (*Tensor[T], error) {
		if e != nil {
			return nil, e
		}
		if acc == nil {
			return h, nil
		}
		return acc.Add(h)
	}
	if tx := tans[0]; tx != nil {
		ly, lerr := unary(y, floatFn1[T](math.Log1p))
		if lerr != nil {
			return nil, lerr
		}
		acc, err = add(binaryOp(nil, broadcastTensor(shape, tx), ly, arith[T]().mul))
		if err != nil {
			return nil, err
		}
	}
	if ty := tans[1]; ty != nil {
		den, derr := unary(y, floatFn1[T](func(v float64) float64 { return 1 + v }))
		if derr != nil {
			return nil, derr
		}
		gy, gerr := binaryOp(nil, x, den, arith[T]().div)
		if gerr != nil {
			return nil, gerr
		}
		acc, err = add(binaryOp(nil, broadcastTensor(shape, ty), gy, arith[T]().mul))
		if err != nil {
			return nil, err
		}
	}
	if acc == nil {
		return Zeros[T](shape...)
	}
	return acc, nil
}

// jvpFmod：da = ta、db = tb·(−trunc(a/b))（探针钉：forward AD 传播 −trunc
// 公式，与 backward 的 non-diff 约定不同——探针 fmod_tb [−1,−1,−0.3,0]）。
func jvpFmod[T DType](inputs, tans []*Tensor[T], out *Tensor[T]) (*Tensor[T], error) {
	a, b := inputs[0], inputs[1]
	shape := out.Impl.Sizes
	var acc *Tensor[T]
	if ta := tans[0]; ta != nil {
		acc = broadcastTensor(shape, ta)
	}
	if tb := tans[1]; tb != nil {
		tr, err := binaryOp(nil, a, b, func(p, s T) T {
			return floatKernel2(p, s, func(pf, sf float64) float64 { return math.Trunc(pf / sf) })
		})
		if err != nil {
			return nil, err
		}
		h, err := binaryOp(nil, broadcastTensor(shape, tb), tr, arith[T]().mul)
		if err != nil {
			return nil, err
		}
		h, err = unary(h, fnNeg[T])
		if err != nil {
			return nil, err
		}
		if acc == nil {
			acc = h
		} else {
			acc, err = acc.Add(h)
			if err != nil {
				return nil, err
			}
		}
	}
	if acc == nil {
		return Zeros[T](shape...)
	}
	return acc, nil
}

// jvpRemainder：da = ta、db = tb·(−floor(a/b))（线性，取整域公式探针钉）。
func jvpRemainder[T DType](inputs, tans []*Tensor[T], out *Tensor[T]) (*Tensor[T], error) {
	a, b := inputs[0], inputs[1]
	shape := out.Impl.Sizes
	var acc *Tensor[T]
	if ta := tans[0]; ta != nil {
		acc = broadcastTensor(shape, ta)
	}
	if tb := tans[1]; tb != nil {
		fl, err := binaryOp(nil, a, b, func(p, s T) T {
			return floatKernel2(p, s, func(pf, sf float64) float64 { return math.Floor(pf / sf) })
		})
		if err != nil {
			return nil, err
		}
		h, err := binaryOp(nil, broadcastTensor(shape, tb), fl, arith[T]().mul)
		if err != nil {
			return nil, err
		}
		h, err = unary(h, fnNeg[T])
		if err != nil {
			return nil, err
		}
		if acc == nil {
			acc = h
		} else {
			acc, err = acc.Add(h)
			if err != nil {
				return nil, err
			}
		}
	}
	if acc == nil {
		return Zeros[T](shape...)
	}
	return acc, nil
}

// jvpAffineComposite is the shared AddCMul/AddCDiv tangent tail: the
// value-scaled composite contribution in the output shape (backward raw 公式
// gv=value·g 的乘标量位置同序：贡献先复合再缩放).
func jvpAffineComposite[T DType](inputs, tans []*Tensor[T], value T, div bool) (*Tensor[T], error) {
	input, t1, t2 := inputs[0], inputs[1], inputs[2]
	shape := outShapeOf(input, t1, t2)
	var acc *Tensor[T]
	var err error
	add := func(h *Tensor[T], e error) (*Tensor[T], error) {
		if e != nil {
			return nil, e
		}
		if acc == nil {
			return h, nil
		}
		return acc.Add(h)
	}
	if ti := tans[0]; ti != nil {
		acc = broadcastTensor(shape, ti)
	}
	if ta := tans[1]; ta != nil {
		var h *Tensor[T]
		if div {
			h, err = binaryOp(nil, broadcastTensor(shape, ta), t2, arith[T]().div)
		} else {
			h, err = binaryOp(nil, broadcastTensor(shape, ta), t2, arith[T]().mul)
		}
		if err != nil {
			return nil, err
		}
		acc, err = add(scaleByValue(h, value))
		if err != nil {
			return nil, err
		}
	}
	if tb := tans[2]; tb != nil {
		var h *Tensor[T]
		if div {
			t2sq, serr := binaryOp(nil, t2, t2, arith[T]().mul)
			if serr != nil {
				return nil, serr
			}
			num, nerr := binaryOp(nil, t1, broadcastTensor(shape, tb), arith[T]().mul)
			if nerr != nil {
				return nil, nerr
			}
			h, err = binaryOp(nil, num, t2sq, arith[T]().div)
			if err != nil {
				return nil, err
			}
			h, err = unary(h, fnNeg[T])
		} else {
			h, err = binaryOp(nil, t1, broadcastTensor(shape, tb), arith[T]().mul)
		}
		if err != nil {
			return nil, err
		}
		acc, err = add(scaleByValue(h, value))
		if err != nil {
			return nil, err
		}
	}
	if acc == nil {
		return Zeros[T](shape...)
	}
	return acc, nil
}

// outShapeOf broadcasts three shapes (the composite's out shape).
func outShapeOf[T DType](a, b, c *Tensor[T]) []int {
	s, err := broadcastShapes(a.Impl.Sizes, b.Impl.Sizes)
	if err != nil {
		return a.Impl.Sizes
	}
	s2, err2 := broadcastShapes(s, c.Impl.Sizes)
	if err2 != nil {
		return s
	}
	return s2
}

// inputsOutShape returns the broadcast shape of two inputs (the primal out
// shape; recompute avoids relying on out for tangent-shape checks).
func inputsOutShape[T DType](a, b *Tensor[T]) []int {
	s, err := broadcastShapes(a.Impl.Sizes, b.Impl.Sizes)
	if err != nil {
		// 调用点保证 primal 已成功广播；不可达时退回 out 形状由调用者兜底。
		return a.Impl.Sizes
	}
	return s
}

// broadcastTensor expands ta to shape (no-copy view when possible).
func broadcastTensor[T DType](shape []int, ta *Tensor[T]) *Tensor[T] {
	if slices.Equal(ta.Impl.Sizes, shape) {
		return ta
	}
	return &Tensor[T]{Impl: broadcastImpls(shape, ta)}
}
