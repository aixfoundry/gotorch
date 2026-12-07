package nn

import (
	"fmt"
	"math"

	"github.com/aixfoundry/gotorch"
)

// MultiheadAttention transcribed from torch/nn/modules/activation.py:1093
// (MHA class) and torch/nn/functional.py multi_head_attention_forward
// (functional.py:6795). The numeric chain is q/k/v in-projection → head split
// (Reshape+Transpose, functional.py:7141-7155 view/transpose) → qkᵀ/√headDim
// (q_scaled = q·sqrt(1/E), functional.py:7184) → mask merge → Softmax(-1) →
// bmm(attnWeights, v) → merge heads → out_proj (functional.py:7203-7212).
// All of it is composed from root-package differentiable ops, so backward is
// graph-derived and FD validates the whole chain — no Custom node.
//
// Scope: batch_first=false ([L,N,E]), kdim=vdim=embed_dim (packed
// in_proj_weight), add_bias_kv=false, add_zero_attn=false, average_attn_
// weights=false (weights are returned per head). torch applies dropout to the
// attention weights when training; that dropout is deliberately kept out of
// the attention internals (field kept for API parity, MHA dropout semantics
// are a training-only regularizer) — the ATNN dropout module can be applied
// to attnWeights by callers; upgrade path: a fused Custom node holding the
// mask. Masking uses −1e9 instead of torch's true −Inf: identical ranking and
// gradients for finite logits (masked softmax outputs are 0 either way),
// while staying inside float32's finite range so backward cannot meet Inf·0
// NaNs (functional.py:7223 fills −Inf).
type MultiheadAttention struct {
	Module
	EmbedDim, NumHeads, HeadDim int
	Dropout                     float64 // kept for torch parity; not applied (see type doc)

	inProjWeight *gotorch.Tensor[float32] // [3E,E] packed q|k|v
	inProjBias   *gotorch.Tensor[float32] // [3E] or nil
	outProj      *Linear
}

// NewMultiheadAttention builds the module (activation.py:1180-1236
// __init__): embed_dim must divide num_heads, out_proj is a [E,E] Linear.
// Init per _reset_parameters (activation.py:1256-1271): xavier_uniform_ on
// in_proj_weight, constant 0 on in_proj_bias and out_proj.bias (out_proj
// weights keep the Linear kaiming_uniform_ default — torch constructs
// out_proj before zeroing only its bias, activation.py:1245-1248).
func NewMultiheadAttention(embedDim, numHeads int, dropout float64, bias bool) (*MultiheadAttention, error) {
	if embedDim <= 0 || numHeads <= 0 {
		return nil, fmt.Errorf("nn: MultiheadAttention: embed_dim and num_heads must be > 0, got %d and %d", embedDim, numHeads)
	}
	if embedDim%numHeads != 0 {
		return nil, fmt.Errorf("nn: MultiheadAttention: embed_dim %d must be divisible by num_heads %d", embedDim, numHeads)
	}
	m := &MultiheadAttention{EmbedDim: embedDim, NumHeads: numHeads,
		HeadDim: embedDim / numHeads, Dropout: dropout}
	w, err := gotorch.New(make([]float32, 3*embedDim*embedDim), 3*embedDim, embedDim)
	if err != nil {
		return nil, fmt.Errorf("nn: MultiheadAttention in_proj_weight: %w", err)
	}
	if err := XavierUniform_(w, 1); err != nil {
		return nil, err
	}
	if err := w.SetRequiresGrad(true); err != nil {
		return nil, err
	}
	m.inProjWeight = w
	if err := m.Module.RegisterParameter("in_proj_weight", w); err != nil {
		return nil, err
	}
	if bias {
		b, err := gotorch.New(make([]float32, 3*embedDim), 3*embedDim)
		if err != nil {
			return nil, fmt.Errorf("nn: MultiheadAttention in_proj_bias: %w", err)
		}
		if err := Constant_(b, 0); err != nil { // activation.py:1265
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
	op, err := NewLinear(embedDim, embedDim, bias) // activation.py:1246-1248
	if err != nil {
		return nil, fmt.Errorf("nn: MultiheadAttention out_proj: %w", err)
	}
	if bias {
		if err := Constant_(op.Bias(), 0); err != nil { // activation.py:1267
			return nil, err
		}
	}
	m.outProj = op
	if err := m.Module.RegisterModule("out_proj", op.modulePtr()); err != nil {
		return nil, err
	}
	return m, nil
}

// InProjWeight/InProjBias/OutProj expose the parameters (bias nil when
// bias=false).
func (m *MultiheadAttention) InProjWeight() *gotorch.Tensor[float32] { return m.inProjWeight }
func (m *MultiheadAttention) InProjBias() *gotorch.Tensor[float32]   { return m.inProjBias }
func (m *MultiheadAttention) OutProj() *Linear                       { return m.outProj }

// Forward runs multi_head_attention_forward's need_weights=true path.
// query/key/value are [L,N,E]/[S,N,E]/[S,N,E]; keyPaddingMask [N,S] bool
// (true = ignore) or nil; attnMask [L,S] float32 additive or nil. Returns
// (attnOutput [L,N,E], attnWeights [N,numHeads,L,S] — softmax probabilities,
// per head like average_attn_weights=false).
func (m *MultiheadAttention) Forward(query, key, value *gotorch.Tensor[float32],
	keyPaddingMask *gotorch.Tensor[bool], attnMask *gotorch.Tensor[float32]) (*gotorch.Tensor[float32], *gotorch.Tensor[float32], error) {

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
	if attnMask != nil && !shapesEq(attnMask.Shape(), []int{L, S}) {
		return nil, nil, fmt.Errorf("nn: MultiheadAttention: attn_mask must be [L,S]=[%d,%d], got %v", L, S, attnMask.Shape())
	}

	// in-projection: packed [3E,E] slices x / Wᵀ + bias chunk (functional.py
	// _in_projection_packed:6343; torch does linear(packed([q,k,v]),
	// in_proj_weight, in_proj_bias) and chunks — slicing W rows first is the
	// same math with three smaller matmuls).
	qkv := []*gotorch.Tensor[float32]{query, key, value}
	proj := make([]*gotorch.Tensor[float32], 3)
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
	split := func(t *gotorch.Tensor[float32], seq int) (*gotorch.Tensor[float32], error) {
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
	scaleT, err := gotorch.Full(float32(math.Sqrt(1.0/float64(m.HeadDim))), N*m.NumHeads, 1, 1)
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
	if attnMask != nil {
		// additive mask [L,S] broadcast over the batch×head dim.
		if scores, err = scores.Add(attnMask); err != nil {
			return nil, nil, err
		}
	}
	if keyPaddingMask != nil {
		// masked key positions get −1e9 (near-torch −Inf; see type doc):
		// [N*H,1,S] additive tensor (functional.py:7227-7233 reshape to
		// [N*H,1,S] then add), zero everywhere except masked (b,s) columns.
		big, err := gotorch.Zeros[float32](N*m.NumHeads, 1, S)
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
						bd[(b*m.NumHeads+h)*S+s] = -1e9
					}
				}
			}
		}
		if scores, err = scores.Add(big); err != nil {
			return nil, nil, err
		}
	}

	// softmax over the last dim, then weights·v (functional.py:7192-7197).
	w, err := scores.Softmax(-1)
	if err != nil {
		return nil, nil, err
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
	if err != nil {
		return nil, nil, err
	}
	// weights [N*H,L,S] → [N,H,L,S].
	wv, err := w.Reshape(N, m.NumHeads, L, S)
	if err != nil {
		return nil, nil, err
	}
	return out, wv, nil
}
