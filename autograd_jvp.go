package gotorch

import (
	"errors"
	"fmt"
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
	// f' = geluGrad(x)（backward plain 公式 g·geluGrad(x) 同核）。
	df, err := unary(inputs[0], geluGrad[T])
	if err != nil {
		return nil, err
	}
	return tans[0].Mul(df)
}

func jvpRelu[T DType](inputs, tans []*Tensor[T], out *Tensor[T]) (*Tensor[T], error) {
	// f'·t = t·step(out>0)：backward maskGrad fused 内核同核（g·step(out)，
	// 掩码因子常数）。
	var zero T
	return binaryOp(nil, tans[0], out, func(gv, ov T) T {
		if gtAny(any(ov), any(zero)) {
			return gv
		}
		return zero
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
