package nn

import (
	"fmt"
	"math"

	"github.com/aixfoundry/gotorch"
	"github.com/aixfoundry/gotorch/nn/initx"
)

// MultiheadAttention transcribed from torch/nn/modules/activation.py:1089
// (MHA class, forward signature 1255-1264) and torch/nn/functional.py
// multi_head_attention_forward (functional.py:6276). The numeric chain is
// q/k/v in-projection → head split (view+transpose, functional.py:6586-6603)
// → qkᵀ/√headDim (q_scaled = q·sqrt(1/E), functional.py:6664) → mask merge →
// Softmax(-1) → bmm(attnWeights, v) → merge heads → out_proj
// (functional.py:6681-6689). All of it is composed from root-package
// differentiable ops, so backward is graph-derived and FD validates the whole
// chain — no Custom node.
//
// Scope: batch_first=false ([L,N,E]), kdim=vdim=embed_dim (packed
// in_proj_weight), add_bias_kv=false, add_zero_attn=false. Bool masks
// (attn_mask [L,S] or [N*numHeads,L,S], key_padding_mask [N,S], True =
// disallowed) merge as additive −1e9 like torch's _canonical_mask −Inf fill
// (functional.py:6246-6249); float masks stay additive; bool and float
// attn_mask are mutually exclusive (torch requires matching mask types,
// activation.py docstring "their types should match"). need_weights=false
// returns nil weights like the torch fast path (functional.py:6701-6736);
// the softmax weights still exist inside the composed graph because
// bmm(w, v) needs them — only their head-layout materialization is skipped
// (upgrade path: a fused SDPA Custom node). Training applies nn.Dropout(p)
// to the softmax weights exactly like torch (functional.py:6654-6656 zeroes
// p at eval, 6678-6679 applies dropout); eval or p=0 is the identity, so the
// dropout=0 graph is unchanged. Masking uses −1e9 instead of torch's true −Inf: identical ranking and
// gradients for finite logits (masked softmax outputs are 0 either way),
// while staying inside float32's finite range so backward cannot meet Inf·0
// NaNs (functional.py:7223 fills −Inf).
type MultiheadAttention[T gotorch.DType] struct {
	Module[T]
	EmbedDim, NumHeads, HeadDim int
	Dropout                     float64
	BatchFirst                  bool // [B,S,E] caller layout (activation.py:1193)

	inProjWeight *gotorch.Tensor[T] // [3E,E] packed q|k|v
	inProjBias   *gotorch.Tensor[T] // [3E] or nil
	outProj      *Linear[T]
	dropout      *Dropout[T] // training-time attn-weights dropout (nil when p=0)
}

// NewMultiheadAttention builds the module (activation.py:1180-1236
// __init__): embed_dim must divide num_heads, out_proj is a [E,E] Linear.
// Init per _reset_parameters (activation.py:1256-1271): xavier_uniform_ on
// in_proj_weight, constant 0 on in_proj_bias and out_proj.bias (out_proj
// weights keep the Linear kaiming_uniform_ default — torch constructs
// out_proj before zeroing only its bias, activation.py:1245-1248).
func NewMultiheadAttention[T gotorch.DType](embedDim, numHeads int, dropout float64, bias bool) (*MultiheadAttention[T], error) {
	m, err := newMultiheadAttention[T](embedDim, numHeads, dropout, bias, false, "MultiheadAttention")
	if err != nil {
		return nil, err
	}
	return m, nil
}

// NewMultiheadAttentionBatchFirst is NewMultiheadAttention with
// batch_first=true (activation.py:1193): Forward takes [B,S,E] inputs and
// returns [B,S,E]; masks stay [S,S]/[B,S].
func NewMultiheadAttentionBatchFirst[T gotorch.DType](embedDim, numHeads int, dropout float64, bias bool) (*MultiheadAttention[T], error) {
	return newMultiheadAttention[T](embedDim, numHeads, dropout, bias, true, "MultiheadAttention")
}

// newMultiheadAttention is the shared constructor body.
func newMultiheadAttention[T gotorch.DType](embedDim, numHeads int, dropout float64, bias, batchFirst bool, name string) (*MultiheadAttention[T], error) {
	if embedDim <= 0 || numHeads <= 0 {
		return nil, fmt.Errorf("nn: %s: embed_dim and num_heads must be > 0, got %d and %d", name, embedDim, numHeads)
	}
	if embedDim%numHeads != 0 {
		return nil, fmt.Errorf("nn: %s: embed_dim %d must be divisible by num_heads %d", name, embedDim, numHeads)
	}
	m := &MultiheadAttention[T]{EmbedDim: embedDim, NumHeads: numHeads,
		HeadDim: embedDim / numHeads, Dropout: dropout, BatchFirst: batchFirst}
	w, err := gotorch.New(make([]T, 3*embedDim*embedDim), 3*embedDim, embedDim)
	if err != nil {
		return nil, fmt.Errorf("nn: MultiheadAttention in_proj_weight: %w", err)
	}
	if err := initx.XavierUniform_(w, 1); err != nil {
		return nil, err
	}
	if err := w.SetRequiresGrad(true); err != nil {
		return nil, err
	}
	m.inProjWeight = w
	m.Module.syncSelf = any(m).(paramSyncer[T])
	if err := m.Module.RegisterParameter("in_proj_weight", w); err != nil {
		return nil, err
	}
	if bias {
		b, err := gotorch.New(make([]T, 3*embedDim), 3*embedDim)
		if err != nil {
			return nil, fmt.Errorf("nn: MultiheadAttention in_proj_bias: %w", err)
		}
		if err := initx.Constant_(b, 0); err != nil { // activation.py:1265
			return nil, err
		}
		if err := b.SetRequiresGrad(true); err != nil {
			return nil, err
		}
		m.inProjBias = b
		if err := m.Module.RegisterParameter("in_proj_bias", b); err != nil {
			return nil, err
		}
	}
	op, err := NewLinear[T](embedDim, embedDim, bias) // activation.py:1246-1248
	if err != nil {
		return nil, fmt.Errorf("nn: MultiheadAttention out_proj: %w", err)
	}
	if bias {
		if err := initx.Constant_(op.Bias(), 0); err != nil { // activation.py:1267
			return nil, err
		}
	}
	m.outProj = op
	if err := m.Module.RegisterModule("out_proj", op.modulePtr()); err != nil {
		return nil, err
	}
	if dropout > 0 { // functional.py:6678-6679 dropout on attn weights
		if m.dropout, err = NewDropout[T](dropout); err != nil {
			return nil, err
		}
		if err := m.Module.RegisterModule("dropout", m.dropout.modulePtr()); err != nil {
			return nil, err
		}
	}
	return m, nil
}

// InProjWeight exposes the parameters (bias nil when bias=false).
func (m *MultiheadAttention[T]) InProjWeight() *gotorch.Tensor[T] { return m.inProjWeight }

// syncParam re-points the packed in-projection fields after SwapParams
// replaces registry entries (Forward slices the fields directly); out_proj
// is a registered child Linear and syncs itself.
func (m *MultiheadAttention[T]) syncParam(name string, t *gotorch.Tensor[T]) {
	switch name {
	case "in_proj_weight":
		m.inProjWeight = t
	case "in_proj_bias":
		m.inProjBias = t
	}
}

// InProjBias exposes the parameters (bias nil when bias=false).
func (m *MultiheadAttention[T]) InProjBias() *gotorch.Tensor[T] { return m.inProjBias }

// OutProj exposes the parameters (bias nil when bias=false).
func (m *MultiheadAttention[T]) OutProj() *Linear[T] { return m.outProj }

// Forward runs multi_head_attention_forward (functional.py:6276). query/
// key/value are [L,N,E]/[S,N,E]/[S,N,E] (or [N,S,E]-style [B,S,E] when the
// module was built with NewMultiheadAttentionBatchFirst — inputs transposed
// to seq-first internally, output back to [B,S,E]; masks unchanged);
// keyPaddingMask is [N,S] bool (true = ignore) or nil; isCausal=true builds
// the causal additive mask [L,S] (−1e9 above the diagonal) when no attnMask
// is given — torch's module errors on hint-without-mask and otherwise lets
// an explicit mask govern, and gotorch matches that: a given attnMask wins
// and isCausal is ignored (functional.py fast-path hint semantics);
// attnMask is a [L,S] or [N*numHeads,L,S] bool (true = disallowed, merged
// as −1e9 like _canonical_mask −Inf, functional.py:6246-6249) or [L,S]
// float32 additive mask, or nil — bool and float attn_mask are mutually
// exclusive (torch requires matching types when both masks are given,
// activation.py:1300). needWeights=false skips the weights materialization
// and returns nil (torch fast path, functional.py:6701-6736);
// averageAttnWeights=false returns per-head [N,numHeads,L,S] weights, true
// returns head-averaged [N,L,S] (functional.py:6692-6694, default true).
// Training applies dropout to the softmax weights (functional.py:6654-6656,
// 6678-6679); eval or p=0 is the identity. Returns (attnOutput
// [L,N,E] / [B,S,E], attnWeights or nil).
func (m *MultiheadAttention[T]) Forward(query, key, value *gotorch.Tensor[T],
	keyPaddingMask *gotorch.Tensor[bool], isCausal bool,
	attnMaskFloat *gotorch.Tensor[T],
	needWeights, averageAttnWeights bool, attnMaskBool *gotorch.Tensor[bool]) (*gotorch.Tensor[T], *gotorch.Tensor[T], error) {
	if m.BatchFirst {
		// torch batch_first=True (activation.py:1295-1298): inputs
		// [B,S,E] → internal [S,B,E]; output transposed back; masks keep
		// their [S,S]/[B,S] shapes either way.
		qt, err := query.Transpose(0, 1)
		if err != nil {
			return nil, nil, err
		}
		kt, err := key.Transpose(0, 1)
		if err != nil {
			return nil, nil, err
		}
		vt, err := value.Transpose(0, 1)
		if err != nil {
			return nil, nil, err
		}
		out, w, err := m.forwardSeqFirst(qt, kt, vt, keyPaddingMask, isCausal, attnMaskFloat, needWeights, averageAttnWeights, attnMaskBool)
		if err != nil {
			return nil, nil, err
		}
		if out, err = out.Transpose(0, 1); err != nil {
			return nil, nil, err
		}
		return out, w, nil
	}
	return m.forwardSeqFirst(query, key, value, keyPaddingMask, isCausal, attnMaskFloat, needWeights, averageAttnWeights, attnMaskBool)
}

// forwardSeqFirst is Forward's [L,N,E] body (functional.py:6276 math path).
func (m *MultiheadAttention[T]) forwardSeqFirst(query, key, value *gotorch.Tensor[T],
	keyPaddingMask *gotorch.Tensor[bool], isCausal bool,
	attnMaskFloat *gotorch.Tensor[T],
	needWeights, averageAttnWeights bool, attnMaskBool *gotorch.Tensor[bool]) (*gotorch.Tensor[T], *gotorch.Tensor[T], error) {

	qs := query.Shape()
	if len(qs) != 3 || qs[2] != m.EmbedDim {
		return nil, nil, fmt.Errorf("nn: MultiheadAttention: query must be [L,N,%d], got %v", m.EmbedDim, qs)
	}
	L, N := qs[0], qs[1]
	ks, vs := key.Shape(), value.Shape()
	if len(ks) != 3 || len(vs) != 3 || ks[0] != vs[0] || ks[1] != N || vs[1] != N || ks[2] != m.EmbedDim || vs[2] != m.EmbedDim {
		return nil, nil, fmt.Errorf("nn: MultiheadAttention: key %v / value %v must be [S,N,%d]", ks, vs, m.EmbedDim)
	}
	S := ks[0]
	if attnMaskFloat != nil && attnMaskBool != nil {
		return nil, nil, fmt.Errorf("nn: MultiheadAttention: attn_mask must be bool or float, not both (torch: mask types must match)")
	}
	shapesEq := func(a, b []int) bool {
		if len(a) != len(b) {
			return false
		}
		for i := range a {
			if a[i] != b[i] {
				return false
			}
		}
		return true
	}
	if keyPaddingMask != nil && !shapesEq(keyPaddingMask.Shape(), []int{N, S}) {
		return nil, nil, fmt.Errorf("nn: MultiheadAttention: key_padding_mask must be [N,S]=[%d,%d], got %v", N, S, keyPaddingMask.Shape())
	}
	// 2D [L,S] broadcast over batch, or 3D [N*H,L,S] per batch×head
	// (functional.py:6542-6560); merged additively as −1e9 for bool
	// (equivalent to torch's −Inf fill) — see type doc.
	// isCausal with no explicit mask builds the causal additive mask [L,S]
	// (−1e9 above the diagonal; torch's generate_square_subsequent_mask /
	// SDPA causal semantics — the module-level is_causal without a mask is
	// a RuntimeError in torch, so callers there always pass one; gotorch
	// builds it, which equals passing the float −inf upper-triangular
	// mask). An explicit attnMask wins and isCausal is ignored (torch
	// merges the hint into the given mask).
	if isCausal && attnMaskFloat == nil && attnMaskBool == nil {
		causal := make([]T, L*S)
		for i := range L {
			for j := range S {
				if j > i {
					causal[i*S+j] = fromF64[T](-1e9)
				}
			}
		}
		cm, cerr := gotorch.New(causal, L, S)
		if cerr != nil {
			return nil, nil, cerr
		}
		attnMaskFloat = cm
	}
	attnMaskPerBH := false
	var mask2D *gotorch.Tensor[T]
	var mask3D *gotorch.Tensor[T]
	switch {
	case attnMaskFloat != nil:
		fs := attnMaskFloat.Shape()
		if shapesEq(fs, []int{L, S}) {
			mask2D = attnMaskFloat
		} else if shapesEq(fs, []int{N * m.NumHeads, L, S}) {
			mask3D = attnMaskFloat
		} else {
			return nil, nil, fmt.Errorf("nn: MultiheadAttention: attn_mask must be [L,S]=[%d,%d] or [N*H,L,S]=[%d,%d,%d], got %v", L, S, N*m.NumHeads, L, S, fs)
		}
	case attnMaskBool != nil:
		bs := attnMaskBool.Shape()
		if !shapesEq(bs, []int{L, S}) && !shapesEq(bs, []int{N * m.NumHeads, L, S}) {
			return nil, nil, fmt.Errorf("nn: MultiheadAttention: bool attn_mask must be [L,S]=[%d,%d] or [N*H,L,S]=[%d,%d,%d], got %v", L, S, N*m.NumHeads, L, S, bs)
		}
		attnMaskPerBH = len(bs) == 3
	}

	// in-projection: packed [3E,E] slices x / Wᵀ + bias chunk (functional.py
	// _in_projection_packed:6343; torch does linear(packed([q,k,v]),
	// in_proj_weight, in_proj_bias) and chunks — slicing W rows first is the
	// same math with three smaller matmuls).
	qkv := []*gotorch.Tensor[T]{query, key, value}
	proj := make([]*gotorch.Tensor[T], 3)
	for i := range 3 {
		wi, err := m.inProjWeight.Narrow(0, i*m.EmbedDim, m.EmbedDim)
		if err != nil {
			return nil, nil, err
		}
		wit, err := wi.T()
		if err != nil {
			return nil, nil, err
		}
		p, err := gotorch.MatMul(qkv[i], wit)
		if err != nil {
			return nil, nil, err
		}
		if m.inProjBias != nil {
			bi, err := m.inProjBias.Narrow(0, i*m.EmbedDim, m.EmbedDim)
			if err != nil {
				return nil, nil, err
			}
			if p, err = p.Add(bi); err != nil {
				return nil, nil, err
			}
		}
		proj[i] = p
	}
	q, k, v := proj[0], proj[1], proj[2]

	// head split: [L,N,E] → [L,N,H,hd] → [L,N*H,hd] → transpose to
	// [N*H,L,hd] (functional.py:7141-7155 view+transpose(0,1)).
	split := func(t *gotorch.Tensor[T], seq int) (*gotorch.Tensor[T], error) {
		r, err := t.Reshape(seq, N*m.NumHeads, m.HeadDim)
		if err != nil {
			return nil, err
		}
		return r.Transpose(0, 1)
	}
	qh, err := split(q, L)
	if err != nil {
		return nil, nil, err
	}
	kh, err := split(k, S)
	if err != nil {
		return nil, nil, err
	}
	vh, err := split(v, S)
	if err != nil {
		return nil, nil, err
	}

	// scaled qkᵀ: q·sqrt(1/headDim) (functional.py:7184-7191 baddbmm/bmm
	// with bmm on the [N*H,hd,S] transpose). The scalar is applied as an
	// [N*H,1,1]-broadcast Mul so the scaling rides the Mul backward node.
	scaleT, err := gotorch.Full(fromF64[T](math.Sqrt(1.0/float64(m.HeadDim))), N*m.NumHeads, 1, 1)
	if err != nil {
		return nil, nil, err
	}
	qs2, err := qh.Mul(scaleT)
	if err != nil {
		return nil, nil, err
	}
	kht, err := kh.Transpose(1, 2)
	if err != nil {
		return nil, nil, err
	}
	scores, err := gotorch.MatMul(qs2, kht)
	if err != nil {
		return nil, nil, err
	}
	// bool → additive −1e9 (torch −Inf fill, functional.py:6246-6249): 2D
	// broadcasts over batch×heads, 3D is per batch×head slot bh = n*H+h.
	mergeBool := func(mbool *gotorch.Tensor[bool]) (*gotorch.Tensor[T], error) {
		rows := 1 // 2D broadcasts as a single [1,L,S] plane; 3D is per bh
		if attnMaskPerBH {
			rows = N * m.NumHeads
		}
		big, err := gotorch.Zeros[T](rows, L, S)
		if err != nil {
			return nil, err
		}
		bd := big.Data()
		md := mbool.Data()
		for r := range rows {
			src := r // 3D: per batch×head plane; 2D: broadcast the single plane
			if !attnMaskPerBH {
				src = 0
			}
			for i := range L {
				for j := range S {
					if md[src*L*S+i*S+j] {
						bd[(r*L+i)*S+j] = fromF64[T](-1e9)
					}
				}
			}
		}
		return big, nil
	}
	switch {
	case attnMaskBool != nil:
		ab, err := mergeBool(attnMaskBool)
		if err != nil {
			return nil, nil, err
		}
		if scores, err = scores.Add(ab); err != nil {
			return nil, nil, err
		}
	case mask3D != nil:
		// additive mask [N*H,L,S] aligned with the batch×head dim.
		if scores, err = scores.Add(mask3D); err != nil {
			return nil, nil, err
		}
	case mask2D != nil:
		// additive mask [L,S] broadcast over the batch×head dim.
		if scores, err = scores.Add(mask2D); err != nil {
			return nil, nil, err
		}
	}
	if keyPaddingMask != nil {
		// masked key positions get −1e9 (near-torch −Inf; see type doc):
		// [N*H,1,S] additive tensor (functional.py:7227-7233 reshape to
		// [N*H,1,S] then add; 2.12: 6644-6648 view/expand/reshape + merge),
		// zero everywhere except masked (b,s) columns.
		big, err := gotorch.Zeros[T](N*m.NumHeads, 1, S)
		if err != nil {
			return nil, nil, err
		}
		bd := big.Data()
		md := keyPaddingMask.Data()
		for b := range N {
			for s := range S {
				if md[b*S+s] {
					for h := range m.NumHeads {
						// scores batch slot bh = n*H+h (from the
						// [L, N*H, hd] → transpose(0,1) split).
						bd[(b*m.NumHeads+h)*S+s] = fromF64[T](-1e9)
					}
				}
			}
		}
		if scores, err = scores.Add(big); err != nil {
			return nil, nil, err
		}
	}

	// softmax over the last dim, then training dropout on the weights, then
	// weights·v (functional.py:6664-6681; dropout at 6678-6679, gated to
	// training by 6654-6656 and by construction p=0 → nil module).
	w, err := scores.Softmax(-1)
	if err != nil {
		return nil, nil, err
	}
	if m.dropout != nil {
		if w, err = m.dropout.Forward(w); err != nil {
			return nil, nil, err
		}
	}
	ah, err := gotorch.MatMul(w, vh)
	if err != nil {
		return nil, nil, err
	}

	// merge heads: [N*H,L,hd] → [L,N*H,hd] → [L,N,E] (functional.py:7199-7201).
	amt, err := ah.Transpose(0, 1)
	if err != nil {
		return nil, nil, err
	}
	merged, err := amt.Reshape(L, N, m.EmbedDim)
	if err != nil {
		return nil, nil, err
	}
	out, err := m.outProj.Forward(merged)
	gotorch.DebugDumpTensor("mhout", out)
	if err != nil {
		return nil, nil, err
	}
	// weights [N*H,L,S] → [N,H,L,S]; average over heads → [N,L,S]
	// (functional.py:6692-6694 mean(dim=1)). needWeights=false returns nil
	// like the torch fast path (functional.py:6736) — the softmax weights
	// only feed bmm(w,v) inside the graph and are never reshaped out.
	if !needWeights {
		return out, nil, nil
	}
	wv, err := w.Reshape(N, m.NumHeads, L, S)
	if err != nil {
		return nil, nil, err
	}
	if !averageAttnWeights {
		return out, wv, nil
	}
	wa, err := wv.Mean(1)
	if err != nil {
		return nil, nil, err
	}
	return out, wa, nil
}
