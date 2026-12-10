package nn

import (
	"fmt"

	"github.com/aixfoundry/gotorch"
)

// Transformer family transcribed from torch/nn/modules/transformer.py:
// TransformerEncoderLayer (transformer.py:655), TransformerDecoderLayer
// (transformer.py:976), TransformerEncoder (transformer.py:314),
// TransformerDecoder (transformer.py:551), Transformer (transformer.py:54).
// Forward has both Fig.1 layouts: post-norm
// x = norm1(x + sa(x)) (transformer.py:943-948 encoder / 1131-1140 decoder)
// and norm_first pre-LN x = x + sa(norm1(x)) (transformer.py:938-942 /
// 1119-1130). All blocks are composed from graph-aware ops so backward is
// autograd-derived.
//
// Scope (constructor-checked): layer_norm_eps=1e-5, no generator, no norm
// argument on the encoder/decoder containers, no activation gating
// (activation is relu or gelu only).

// TransformerEncoderLayer implements the transformer.py:655 block; see the
// file comment above for the shared scope.
type TransformerEncoderLayer[T gotorch.DType] struct {
	Module[T]
	DModel, Nhead, DimFeedforward int
	Activation                    string // "relu" or "gelu"
	BatchFirst                    bool
	NormFirst                     bool

	selfAttn *MultiheadAttention[T]
	linear1  *Linear[T]
	linear2  *Linear[T]
	dropout  *Dropout[T]
	norm1    *LayerNorm[T]
	norm2    *LayerNorm[T]
}

// NewTransformerEncoderLayer builds the layer (transformer.py:737-782):
// dropout defaults to 0.1, activation to relu ("" → relu).
func NewTransformerEncoderLayer[T gotorch.DType](dModel, nhead, dimFeedforward int, dropout float64, activation string, batchFirst, normFirst bool) (*TransformerEncoderLayer[T], error) {
	return newTransformerLayer[T](dModel, nhead, dimFeedforward, dropout, activation, batchFirst, normFirst, "TransformerEncoderLayer")
}

// newTransformerLayer is the shared constructor body of the encoder and
// decoder layers (identical submodule layout; the decoder adds a cross- attn
// block).
func newTransformerLayer[T gotorch.DType](dModel, nhead, dimFeedforward int, dropout float64, activation string, batchFirst, normFirst bool, name string) (*TransformerEncoderLayer[T], error) {
	if dModel <= 0 || nhead <= 0 || dimFeedforward <= 0 {
		return nil, fmt.Errorf("nn: %s: d_model/nhead/dim_feedforward must be > 0", name)
	}
	if activation == "" {
		activation = "relu"
	}
	if activation != "relu" && activation != "gelu" {
		return nil, fmt.Errorf("nn: %s: activation %q not supported (want relu or gelu)", name, activation)
	}
	if dropout < 0 || dropout >= 1 {
		return nil, fmt.Errorf("nn: %s: dropout %v outside [0,1)", name, dropout)
	}
	l := &TransformerEncoderLayer[T]{DModel: dModel, Nhead: nhead,
		DimFeedforward: dimFeedforward, Activation: activation,
		BatchFirst: batchFirst, NormFirst: normFirst}
	var err error
	if l.selfAttn, err = NewMultiheadAttention[T](dModel, nhead, dropout, true); err != nil {
		return nil, err
	}
	if l.linear1, err = NewLinear[T](dModel, dimFeedforward, true); err != nil {
		return nil, err
	}
	if l.linear2, err = NewLinear[T](dimFeedforward, dModel, true); err != nil {
		return nil, err
	}
	if l.dropout, err = NewDropout[T](dropout); err != nil {
		return nil, err
	}
	if l.norm1, err = NewLayerNorm[T]([]int{dModel}, 1e-5, true); err != nil {
		return nil, err
	}
	if l.norm2, err = NewLayerNorm[T]([]int{dModel}, 1e-5, true); err != nil {
		return nil, err
	}
	for name, child := range map[string]interface{ modulePtr() *Module[T] }{
		"self_attn": l.selfAttn, "linear1": l.linear1, "linear2": l.linear2,
		"dropout": l.dropout, "norm1": l.norm1, "norm2": l.norm2,
	} {
		if err := l.Module.RegisterModule(name, child.modulePtr()); err != nil {
			return nil, err
		}
	}
	return l, nil
}

// SelfAttn exposes the attention block.
func (l *TransformerEncoderLayer[T]) SelfAttn() *MultiheadAttention[T] { return l.selfAttn }

// toInternal converts the caller-facing layout to seq-first [S,N,E]
// (transformer.py:692-696 batch_first: "(batch, seq, feature)" internally
// handled by self_attn.batch_first); out converts back. Masks stay in
// [S,S]/[N,S] either way.
func (l *TransformerEncoderLayer[T]) toInternal(x *gotorch.Tensor[T]) (*gotorch.Tensor[T], error) {
	if !l.BatchFirst {
		return x, nil
	}
	return x.Transpose(0, 1)
}

// saBlock is _sa_block (transformer.py:953): self-attention with optional
// masks, then dropout.
func (l *TransformerEncoderLayer[T]) saBlock(x *gotorch.Tensor[T], attnMask *gotorch.Tensor[T], kpm *gotorch.Tensor[bool]) (*gotorch.Tensor[T], error) {
	out, _, err := l.selfAttn.Forward(x, x, x, kpm, false, attnMask, false, true, nil)
	if err != nil {
		return nil, err
	}
	return l.dropout.Forward(out)
}

// ffBlock is _ff_block (transformer.py:972): linear1 → activation → dropout
// → linear2.
func (l *TransformerEncoderLayer[T]) ffBlock(x *gotorch.Tensor[T]) (*gotorch.Tensor[T], error) {
	h, err := l.linear1.Forward(x)
	if err != nil {
		return nil, err
	}
	if l.Activation == "relu" {
		if h, err = h.Relu(); err != nil {
			return nil, err
		}
	} else {
		if h, err = h.GELU(); err != nil {
			return nil, err
		}
	}
	if h, err = l.dropout.Forward(h); err != nil {
		return nil, err
	}
	return l.linear2.Forward(h)
}

// Forward runs the encoder layer (transformer.py:936-948): post-norm
// x = norm1(x + dropout(sa(x))); x = norm2(x + dropout(ff(x))), or pre-LN
// (norm_first) x = x + sa(norm1(x)); x = x + ff(norm2(x)). src is [S,N,E] or
// [N,S,E] per BatchFirst; masks pass straight to MultiheadAttention.
func (l *TransformerEncoderLayer[T]) Forward(src *gotorch.Tensor[T], srcMask *gotorch.Tensor[T], srcKeyPaddingMask *gotorch.Tensor[bool]) (*gotorch.Tensor[T], error) {
	x, err := l.toInternal(src)
	if err != nil {
		return nil, err
	}
	if l.NormFirst {
		// pre-LN (transformer.py:938-942).
		n, err := l.norm1.Forward(x)
		if err != nil {
			return nil, err
		}
		sa, err := l.saBlock(n, srcMask, srcKeyPaddingMask)
		if err != nil {
			return nil, err
		}
		if x, err = x.Add(sa); err != nil {
			return nil, err
		}
		n, err = l.norm2.Forward(x)
		if err != nil {
			return nil, err
		}
		ffn, err := l.ffBlock(n)
		if err != nil {
			return nil, err
		}
		if x, err = x.Add(ffn); err != nil {
			return nil, err
		}
		return l.toCaller(x)
	}
	sa, err := l.saBlock(x, srcMask, srcKeyPaddingMask)
	if err != nil {
		return nil, err
	}
	sum, err := x.Add(sa)
	if err != nil {
		return nil, err
	}
	x, err = l.norm1.Forward(sum)
	if err != nil {
		return nil, err
	}
	ff, err := l.ffBlock(x)
	if err != nil {
		return nil, err
	}
	sum, err = x.Add(ff)
	if err != nil {
		return nil, err
	}
	x, err = l.norm2.Forward(sum)
	if err != nil {
		return nil, err
	}
	return l.toCaller(x)
}

// toCaller restores the caller-facing layout (no-op when !BatchFirst).
func (l *TransformerEncoderLayer[T]) toCaller(x *gotorch.Tensor[T]) (*gotorch.Tensor[T], error) {
	return l.toInternal(x)
}

// TransformerDecoderLayer is transformer.py:976: encoder layer blocks plus a
// cross multihead_attn and a third norm.
type TransformerDecoderLayer[T gotorch.DType] struct {
	TransformerEncoderLayer[T] // provides selfAttn/linear1/linear2/dropout/norm1/norm2 + BatchFirst/NormFirst
	multiheadAttn              *MultiheadAttention[T]
	norm3                      *LayerNorm[T]
}

// NewTransformerDecoderLayer builds the decoder layer (transformer.py:1021).
func NewTransformerDecoderLayer[T gotorch.DType](dModel, nhead, dimFeedforward int, dropout float64, activation string, batchFirst, normFirst bool) (*TransformerDecoderLayer[T], error) {
	base, err := newTransformerLayer[T](dModel, nhead, dimFeedforward, dropout, activation, batchFirst, normFirst, "TransformerDecoderLayer")
	if err != nil {
		return nil, err
	}
	d := &TransformerDecoderLayer[T]{TransformerEncoderLayer: *base}
	if d.multiheadAttn, err = NewMultiheadAttention[T](dModel, nhead, dropout, true); err != nil {
		return nil, err
	}
	if d.norm3, err = NewLayerNorm[T]([]int{dModel}, 1e-5, true); err != nil {
		return nil, err
	}
	if err := d.Module.RegisterModule("multihead_attn", d.multiheadAttn.modulePtr()); err != nil {
		return nil, err
	}
	if err := d.Module.RegisterModule("norm3", d.norm3.modulePtr()); err != nil {
		return nil, err
	}
	return d, nil
}

// MultiheadAttn exposes the cross-attention block.
func (l *TransformerDecoderLayer[T]) MultiheadAttn() *MultiheadAttention[T] { return l.multiheadAttn }

// mhaBlock is _mha_block (transformer.py:1165): cross-attention of tgt
// queries over memory keys/values, then dropout.
func (l *TransformerDecoderLayer[T]) mhaBlock(x, mem *gotorch.Tensor[T], attnMask *gotorch.Tensor[T], kpm *gotorch.Tensor[bool]) (*gotorch.Tensor[T], error) {
	out, _, err := l.multiheadAttn.Forward(x, mem, mem, kpm, false, attnMask, false, true, nil)
	if err != nil {
		return nil, err
	}
	return l.dropout.Forward(out)
}

// Forward runs the decoder layer (transformer.py:1119-1140): post-norm
// x = norm1(tgt + sa(tgt)); x = norm2(x + mha(x, memory)); x = norm3(x +
// ff(x)), or pre-LN x = x + sa(norm1(x)); x = x + mha(norm2(x), memory);
// x = x + ff(norm3(x)). tgt/memory are [S,N,E] or [N,S,E] per BatchFirst.
func (l *TransformerDecoderLayer[T]) Forward(tgt, memory *gotorch.Tensor[T],
	tgtMask, memoryMask *gotorch.Tensor[T],
	tgtKPM, memKPM *gotorch.Tensor[bool]) (*gotorch.Tensor[T], error) {
	x, err := l.toInternal(tgt)
	if err != nil {
		return nil, err
	}
	mem, err := l.toInternal(memory)
	if err != nil {
		return nil, err
	}
	if l.NormFirst {
		// pre-LN (transformer.py:1119-1130).
		n, err := l.norm1.Forward(x)
		if err != nil {
			return nil, err
		}
		sa, err := l.saBlock(n, tgtMask, tgtKPM)
		if err != nil {
			return nil, err
		}
		if x, err = x.Add(sa); err != nil {
			return nil, err
		}
		n, err = l.norm2.Forward(x)
		if err != nil {
			return nil, err
		}
		mha, err := l.mhaBlock(n, mem, memoryMask, memKPM)
		if err != nil {
			return nil, err
		}
		if x, err = x.Add(mha); err != nil {
			return nil, err
		}
		n, err = l.norm3.Forward(x)
		if err != nil {
			return nil, err
		}
		ff, err := l.ffBlock(n)
		if err != nil {
			return nil, err
		}
		if x, err = x.Add(ff); err != nil {
			return nil, err
		}
		return l.toCaller(x)
	}
	sa, err := l.saBlock(x, tgtMask, tgtKPM)
	if err != nil {
		return nil, err
	}
	sum, err := x.Add(sa)
	if err != nil {
		return nil, err
	}
	x, err = l.norm1.Forward(sum)
	if err != nil {
		return nil, err
	}
	mha, err := l.mhaBlock(x, mem, memoryMask, memKPM)
	if err != nil {
		return nil, err
	}
	sum, err = x.Add(mha)
	if err != nil {
		return nil, err
	}
	if x, err = l.norm2.Forward(sum); err != nil {
		return nil, err
	}
	ff, err := l.ffBlock(x)
	if err != nil {
		return nil, err
	}
	sum, err = x.Add(ff)
	if err != nil {
		return nil, err
	}
	x, err = l.norm3.Forward(sum)
	if err != nil {
		return nil, err
	}
	return l.toCaller(x)
}

// TransformerEncoder stacks N encoder layers (transformer.py:314). torch
// deep-copies one layer N times (_get_clones, transformer.py:1236); gotorch
// has no deepcopy, so the single layer is shared and re-invoked per step —
// one parameter set for all layers (documented torch warning, and the
// transformer.py:372 fast-path note that norm_first layers share it too).
type TransformerEncoder[T gotorch.DType] struct {
	Module[T]
	NumLayers int
	layer     *TransformerEncoderLayer[T]
}

// NewTransformerEncoder builds the stack (transformer.py:349). numLayers<1
// errors.
func NewTransformerEncoder[T gotorch.DType](layer *TransformerEncoderLayer[T], numLayers int) (*TransformerEncoder[T], error) {
	if numLayers < 1 {
		return nil, fmt.Errorf("nn: TransformerEncoder: num_layers must be >= 1, got %d", numLayers)
	}
	e := &TransformerEncoder[T]{NumLayers: numLayers, layer: layer}
	if err := e.Module.RegisterModule("layers.0", layer.modulePtr()); err != nil {
		return nil, err
	}
	return e, nil
}

// Forward runs src through the layer numLayers times (transformer.py:541-548
// loop with the shared layer).
func (e *TransformerEncoder[T]) Forward(src *gotorch.Tensor[T], mask *gotorch.Tensor[T], srcKeyPaddingMask *gotorch.Tensor[bool]) (*gotorch.Tensor[T], error) {
	out := src
	for range e.NumLayers {
		var err error
		if out, err = e.layer.Forward(out, mask, srcKeyPaddingMask); err != nil {
			return nil, err
		}
	}
	return out, nil
}

// TransformerDecoder stacks N decoder layers (transformer.py:551), same
// shared-layer note as TransformerEncoder.
type TransformerDecoder[T gotorch.DType] struct {
	Module[T]
	NumLayers int
	layer     *TransformerDecoderLayer[T]
}

// NewTransformerDecoder builds the stack (transformer.py:582).
func NewTransformerDecoder[T gotorch.DType](layer *TransformerDecoderLayer[T], numLayers int) (*TransformerDecoder[T], error) {
	if numLayers < 1 {
		return nil, fmt.Errorf("nn: TransformerDecoder: num_layers must be >= 1, got %d", numLayers)
	}
	d := &TransformerDecoder[T]{NumLayers: numLayers, layer: layer}
	if err := d.Module.RegisterModule("layers.0", layer.modulePtr()); err != nil {
		return nil, err
	}
	return d, nil
}

// Forward runs tgt/memory through the layer numLayers times
// (transformer.py:645-652).
func (d *TransformerDecoder[T]) Forward(tgt, memory *gotorch.Tensor[T],
	tgtMask, memoryMask *gotorch.Tensor[T],
	tgtKPM, memKPM *gotorch.Tensor[bool]) (*gotorch.Tensor[T], error) {
	out := tgt
	for range d.NumLayers {
		var err error
		if out, err = d.layer.Forward(out, memory, tgtMask, memoryMask, tgtKPM, memKPM); err != nil {
			return nil, err
		}
	}
	return out, nil
}

// Transformer is the end-to-end model (transformer.py:54): encoder(src) →
// decoder(tgt, memory). No generator/norm arguments.
type Transformer[T gotorch.DType] struct {
	Module[T]
	DModel, Nhead, NumEncoderLayers, NumDecoderLayers, DimFeedforward int
	BatchFirst                                                        bool
	NormFirst                                                         bool

	encoder *TransformerEncoder[T]
	decoder *TransformerDecoder[T]
}

// NewTransformer builds the model (transformer.py:97-179 defaults:
// dim_feedforward=2048, dropout=0.1, activation relu, norm_first=false).
func NewTransformer[T gotorch.DType](dModel, nhead, numEncoderLayers, numDecoderLayers, dimFeedforward int, batchFirst, normFirst bool) (*Transformer[T], error) {
	if numEncoderLayers < 1 || numDecoderLayers < 1 {
		return nil, fmt.Errorf("nn: Transformer: num layers must be >= 1, got enc %d dec %d", numEncoderLayers, numDecoderLayers)
	}
	el, err := NewTransformerEncoderLayer[T](dModel, nhead, dimFeedforward, 0.1, "relu", batchFirst, normFirst)
	if err != nil {
		return nil, err
	}
	dl, err := NewTransformerDecoderLayer[T](dModel, nhead, dimFeedforward, 0.1, "relu", batchFirst, normFirst)
	if err != nil {
		return nil, err
	}
	t := &Transformer[T]{DModel: dModel, Nhead: nhead,
		NumEncoderLayers: numEncoderLayers, NumDecoderLayers: numDecoderLayers,
		DimFeedforward: dimFeedforward, BatchFirst: batchFirst, NormFirst: normFirst}
	if t.encoder, err = NewTransformerEncoder[T](el, numEncoderLayers); err != nil {
		return nil, err
	}
	if t.decoder, err = NewTransformerDecoder[T](dl, numDecoderLayers); err != nil {
		return nil, err
	}
	if err := t.Module.RegisterModule("encoder", t.encoder.modulePtr()); err != nil {
		return nil, err
	}
	if err := t.Module.RegisterModule("decoder", t.decoder.modulePtr()); err != nil {
		return nil, err
	}
	return t, nil
}

// Forward runs src through the encoder, then tgt/memory through the decoder
// (transformer.py:283-310); masks pass through (transformer.py src_mask/
// tgt_mask).
func (t *Transformer[T]) Forward(src, tgt *gotorch.Tensor[T],
	srcMask, tgtMask, memoryMask *gotorch.Tensor[T],
	srcKPM, tgtKPM, memKPM *gotorch.Tensor[bool]) (*gotorch.Tensor[T], error) {
	memory, err := t.encoder.Forward(src, srcMask, srcKPM)
	if err != nil {
		return nil, err
	}
	return t.decoder.Forward(tgt, memory, tgtMask, memoryMask, tgtKPM, memKPM)
}
