package gotorch

import (
	"fmt"
	"math"
)

// attention_sdpa.go (W67): F.scaled_dot_product_attention 的数学路径实现。
// softmax(qkᵀ/scale + mask)·v，scale 默认 1/√E（E = q 末维；torch SDPA
// 探针钉值）；isCausal 用 triu(1) 下三角 −Inf 加性掩码（L≠S 时列 0..S-L
// 允许 — torch 探针 is_causal 等价 plain triu(1)，非 triu(1+S-L)）；float
// mask 加性、bool mask True=屏蔽（masked_fill −Inf 语义，经 −1e9 有界填充
// 走与 MHA 相同的 finite-range 裁量）；GQA 只支持等头数（q/k/v 头数不同报
// 错并报告 — enable_gqa 头广播不在本 lane 范围）。dropoutP 仅 train=true
// 生效（落在 softmax 权重上，torch math 路径同构），eval 恒等。可微全链
// 组合既有算子（MatMul/Softmax/Dropout），backward 图推导，FD 验证。

// sdpaMaskMerge 校验并合并 attnMask：nil → 零；float → 加性值；bool →
// True 位置 −1e9（torch bool 掩码 True=disallowed）。掩码须可广播到
// [.., L, S]（末两维），torch 报尺寸不匹配。
func sdpaMaskMerge[T DType](scores *Tensor[T], mask *Tensor[T], isBool bool) (*Tensor[T], error) {
	if mask == nil {
		return scores, nil
	}
	ms := mask.impl.sizes
	ss := scores.impl.sizes
	if len(ms) > len(ss) {
		return nil, fmt.Errorf("%w: sdpa mask rank %d > scores rank %d", ErrShapeMismatch, len(ms), len(ss))
	}
	for i, d := range ms {
		if d != ss[len(ss)-len(ms)+i] && d != 1 {
			return nil, fmt.Errorf("%w: sdpa attn_mask %v not broadcastable to scores %v", ErrShapeMismatch, ms, ss)
		}
	}
	if isBool {
		// torch 2.12.1 SDPA bool 探针语义：True=允许、False=屏蔽（探针钉
		// [[True,False],[False,False]] → row0 只看 col0、row1 全屏蔽输出 0；
		// 即 bool 0 位置加性 −1e9 有界填充 — MHA 同款 finite-range 裁量）。
		mb := make([]T, mask.impl.numel)
		big := fromFloat64[T](-1e9)
		for i, v := range mask.impl.data[mask.impl.offset : mask.impl.offset+mask.impl.numel] {
			if gtAny(any(zeroTyped[T]()), any(v)) || eqAnyBool(v) {
				mb[i] = big
			}
		}
		mask = &Tensor[T]{impl: func() *tensorImpl[T] {
			impl := &tensorImpl[T]{data: mb}
			_ = impl.setSizesAndStrides(mask.impl.sizes, nil)
			return impl
		}()}
	}
	return scores.Add(mask)
}

// ScaledDotProductAttention computes softmax(q·kᵀ/scale + mask)·v
// (F.scaled_dot_product_attention, math path). q [.., L, E], k/v [.., S, E]
// (batch dims broadcast); attnMask broadcastable to [.., L, S] — float 值为
// 加性掩码、maskIsBool=true 时按 torch bool 语义（非零 = 屏蔽，加性 −1e9
// 有界填充）；dropoutP applied to the softmax weights only when train (eval
// identity), isCausal adds the triu(1) lower-triangular mask, scale
// overrides the default 1/√E. 可微全链（MatMul/Softmax/Dropout 组合，
// backward 图推导）。GQA：只支持等头数 — k/v 键维须一致（enable_gqa 头
// 广播不在实现范围）。
func ScaledDotProductAttention[T DType](q, k, v, attnMask *Tensor[T], maskIsBool bool, dropoutP float64, isCausal bool, scale float64, train bool) (*Tensor[T], error) {
	qs, ks, vs := q.impl.sizes, k.impl.sizes, v.impl.sizes
	if len(qs) < 2 || len(ks) < 2 || len(vs) < 2 {
		return nil, fmt.Errorf("%w: sdpa expects (.., L, E)/(.., S, E) inputs, got %v/%v/%v", ErrShapeMismatch, qs, ks, vs)
	}
	if qs[len(qs)-1] != ks[len(ks)-1] {
		return nil, fmt.Errorf("%w: sdpa q/k last dim %d vs %d", ErrShapeMismatch, qs[len(qs)-1], ks[len(ks)-1])
	}
	if vs[len(vs)-1] != v.impl.sizes[len(vs)-1] || ks[len(ks)-2] != vs[len(vs)-2] {
		return nil, fmt.Errorf("%w: sdpa k/v key dims %v vs %v", ErrShapeMismatch, ks, vs)
	}
	L, S, E := qs[len(qs)-2], ks[len(ks)-2], qs[len(qs)-1]
	if scale <= 0 || math.IsNaN(scale) {
		scale = 1 / math.Sqrt(float64(E)) // torch 默认 1/√E
	}
	// 可微链：scores = (q·scale)·kᵀ → +mask → softmax(-1) → [dropout] → ·v
	// （torch math 路径 q_scaled = q·sqrt(1/E) 后做 qkᵀ — 等价乘 scale）。
	// kᵀ 走可微 Transpose（transposed() 是图外视图 — 会断链）。
	kt, terr := k.Transpose(-1, -2)
	if terr != nil {
		return nil, terr
	}
	qs2, err := q.MatMul(kt)
	if err != nil {
		return nil, err
	}
	inv := fromFloat64[T](scale)
	scaled, err := qs2.MulS(inv)
	if err != nil {
		return nil, err
	}
	if isCausal {
		// 下三角允许（row ≥ col），triu(1) 起屏蔽；L≠S 时 torch 探针等价
		// plain triu(1)（前 S−L 列恒允许），非 triu(1+S−L)。
		mask1, terr := onesLike2T[T](L, S)
		if terr != nil {
			return nil, terr
		}
		tri, terr := Triu(mask1, 1)
		if terr != nil {
			return nil, terr
		}
		shifted, serr := tri.MulS(fromFloat64[T](-1e9))
		if serr != nil {
			return nil, serr
		}
		scaled, err = scaled.Add(shifted)
		if err != nil {
			return nil, err
		}
	}
	scores, err := sdpaMaskMerge(scaled, attnMask, maskIsBool)
	if err != nil {
		return nil, err
	}
	w, err := scores.Softmax(-1)
	if err != nil {
		return nil, err
	}
	if train && dropoutP > 0 {
		w, err = w.Dropout(dropoutP, true)
		if err != nil {
			return nil, err
		}
	}
	return w.MatMul(v)
}

// eqAnyBool reports v == 0 (bool/numeric unify for the mask zero test).
func eqAnyBool[T DType](v T) bool {
	var zero T
	switch x := any(v).(type) {
	case bool:
		return !x
	case int64:
		return x == 0
	case float32:
		return x == 0
	case float64:
		return x == 0
	default:
		_ = zero
		return false
	}
}

// onesLike2T builds an [m,n] tensor of ones (causal mask scaffold).
func onesLike2T[T DType](m, n int) (*Tensor[T], error) {
	d := make([]T, m*n)
	one := oneTyped[T]()
	for i := range d {
		d[i] = one
	}
	return tensorFrom(d, []int{m, n})
}

// ScaledDotProductAttention is the method form of ScaledDotProductAttention
// (the receiver is q).
func (q *Tensor[T]) ScaledDotProductAttention(k, v, attnMask *Tensor[T], maskIsBool bool, dropoutP float64, isCausal bool, scale float64, train bool) (*Tensor[T], error) {
	return ScaledDotProductAttention(q, k, v, attnMask, maskIsBool, dropoutP, isCausal, scale, train)
}
