package nn

import (
	"fmt"

	"github.com/aixfoundry/gotorch"
)

// Transformer family transcribed from torch/nn/modules/transformer.py:
// TransformerEncoderLayer (transformer.py:663), TransformerDecoderLayer
// (transformer.py:985), TransformerEncoder (transformer.py:320),
// TransformerDecoder (transformer.py:558), Transformer (transformer.py:58).
// Forward is the post-norm branch of each layer's Fig.1 layout
// (transformer.py:920-923 / 1173-1190): x = norm1(x + sa(x));
// x = norm2(x + mha(x, mem)); x = norm3(x + ff(x)). All blocks are composed
// from graph-aware ops so backward is autograd-derived.
//
// Scope (constructor-checked): batch_first=false, norm_first=false
// (post-norm), layer_norm_eps=1e-5, no generator, no norm argument on the
// encoder/decoder containers, no activation gating (activation is relu or
// gelu only).
type TransformerEncoderLayer struct {
	Module
	DModel, Nhead, DimFeedforward int
	Activation                    string // "relu" or "gelu"

	selfAttn *MultiheadAttention
	linear1  *Linear
	linear2  *Linear
	dropout  *Dropout
	norm1    *LayerNorm
	norm2    *LayerNorm
}

// NewTransformerEncoderLayer builds the layer (transformer.py:745-812):
// dropout defaults to 0.1, activation to relu ("" → relu).
func NewTransformerEncoderLayer(dModel, nhead, dimFeedforward int, dropout float64, activation string) (*TransformerEncoderLayer, error) {
	return newTransformerLayer(dModel, nhead, dimFeedforward, dropout, activation, "TransformerEncoderLayer")
}

// newTransformerLayer is the shared constructor body of the encoder and
// decoder layers (identical submodule layout; the decoder adds a cross- attn
// block).
func newTransformerLayer(dModel, nhead, dimFeedforward int, dropout float64, activation, name string) (*TransformerEncoderLayer, error) {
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
	l := &TransformerEncoderLayer{DModel: dModel, Nhead: nhead,
		DimFeedforward: dimFeedforward, Activation: activation}
	var err error
	if l.selfAttn, err = NewMultiheadAttention(dModel, nhead, dropout, true); err != nil {
		return nil, err
	}
	if l.linear1, err = NewLinear(dModel, dimFeedforward, true); err != nil {
		return nil, err
	}
	if l.linear2, err = NewLinear(dimFeedforward, dModel, true); err != nil {
		return nil, err
	}
	if l.dropout, err = NewDropout(dropout); err != nil {
		return nil, err
	}
	if l.norm1, err = NewLayerNorm([]int{dModel}, 1e-5, true); err != nil {
		return nil, err
	}
	if l.norm2, err = NewLayerNorm([]int{dModel}, 1e-5, true); err != nil {
		return nil, err
	}
	for name, child := range map[string]interface{ modulePtr() *Module }{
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
func (l *TransformerEncoderLayer) SelfAttn() *MultiheadAttention { return l.selfAttn }

// saBlock is _sa_block (transformer.py:961): self-attention with optional
// masks, then dropout.
func (l *TransformerEncoderLayer) saBlock(x *gotorch.Tensor[float32], attnMask *gotorch.Tensor[float32], kpm *gotorch.Tensor[bool]) (*gotorch.Tensor[float32], error) {
	out, _, err := l.selfAttn.Forward(x, x, x, kpm, attnMask)
	if err != nil {
		return nil, err
	}
	return l.dropout.Forward(out)
}

// ffBlock is _ff_block (transformer.py:980): linear1 → activation → dropout →
// linear2.
func (l *TransformerEncoderLayer) ffBlock(x *gotorch.Tensor[float32]) (*gotorch.Tensor[float32], error) {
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

// Forward runs the post-norm encoder layer (transformer.py:920-923):
// x = norm1(x + dropout(sa(x))); x = norm2(x + dropout(ff(x))). src is
// [S,N,E]; masks pass straight to MultiheadAttention.
func (l *TransformerEncoderLayer) Forward(src *gotorch.Tensor[float32], srcMask *gotorch.Tensor[float32], srcKeyPaddingMask *gotorch.Tensor[bool]) (*gotorch.Tensor[float32], error) {
	sa, err := l.saBlock(src, srcMask, srcKeyPaddingMask)
	if err != nil {
		return nil, err
	}
	sum, err := src.Add(sa)
	if err != nil {
		return nil, err
	}
	x, err := l.norm1.Forward(sum)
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
	return l.norm2.Forward(sum)
}

// TransformerDecoderLayer is transformer.py:985: encoder layer blocks plus a
// cross multihead_attn and a third norm.
type TransformerDecoderLayer struct {
	TransformerEncoderLayer // provides selfAttn/linear1/linear2/dropout/norm1/norm2
	multiheadAttn           *MultiheadAttention
	norm3                   *LayerNorm
}

// NewTransformerDecoderLayer builds the decoder layer (transformer.py:1030).
func NewTransformerDecoderLayer(dModel, nhead, dimFeedforward int, dropout float64, activation string) (*TransformerDecoderLayer, error) {
	base, err := newTransformerLayer(dModel, nhead, dimFeedforward, dropout, activation, "TransformerDecoderLayer")
	if err != nil {
		return nil, err
	}
	d := &TransformerDecoderLayer{TransformerEncoderLayer: *base}
	if d.multiheadAttn, err = NewMultiheadAttention(dModel, nhead, dropout, true); err != nil {
		return nil, err
	}
	if d.norm3, err = NewLayerNorm([]int{dModel}, 1e-5, true); err != nil {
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
func (l *TransformerDecoderLayer) MultiheadAttn() *MultiheadAttention { return l.multiheadAttn }

// mhaBlock is _mha_block (transformer.py:1174): cross-attention of tgt
// queries over memory keys/values, then dropout.
func (l *TransformerDecoderLayer) mhaBlock(x, mem *gotorch.Tensor[float32], attnMask *gotorch.Tensor[float32], kpm *gotorch.Tensor[bool]) (*gotorch.Tensor[float32], error) {
	out, _, err := l.multiheadAttn.Forward(x, mem, mem, kpm, attnMask)
	if err != nil {
		return nil, err
	}
	return l.dropout.Forward(out)
}

// Forward runs the post-norm decoder layer (transformer.py:1173-1190):
// x = norm1(tgt + sa(tgt)); x = norm2(x + mha(x, memory));
// x = norm3(x + ff(x)).
func (l *TransformerDecoderLayer) Forward(tgt, memory *gotorch.Tensor[float32],
	tgtMask, memoryMask *gotorch.Tensor[float32],
	tgtKPM, memKPM *gotorch.Tensor[bool]) (*gotorch.Tensor[float32], error) {
	sa, err := l.saBlock(tgt, tgtMask, tgtKPM)
	if err != nil {
		return nil, err
	}
	sum, err := tgt.Add(sa)
	if err != nil {
		return nil, err
	}
	x, err := l.norm1.Forward(sum)
	if err != nil {
		return nil, err
	}
	mha, err := l.mhaBlock(x, memory, memoryMask, memKPM)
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
	return l.norm3.Forward(sum)
}

// TransformerEncoder stacks N encoder layers (transformer.py:320). torch
// deep-copies one layer N times (_get_clones, transformer.py:1199); gotorch
// has no deepcopy, so the single layer is shared and re-invoked per step —
// one parameter set for all layers (documented torch warning: "All layers are
// initialized with the same parameters").
type TransformerEncoder struct {
	Module
	NumLayers int
	layer     *TransformerEncoderLayer
}

// NewTransformerEncoder builds the stack (transformer.py:355). numLayers<1
// errors.
func NewTransformerEncoder(layer *TransformerEncoderLayer, numLayers int) (*TransformerEncoder, error) {
	if numLayers < 1 {
		return nil, fmt.Errorf("nn: TransformerEncoder: num_layers must be >= 1, got %d", numLayers)
	}
	e := &TransformerEncoder{NumLayers: numLayers, layer: layer}
	if err := e.Module.RegisterModule("layers.0", layer.modulePtr()); err != nil {
		return nil, err
	}
	return e, nil
}

// Forward runs src through the layer numLayers times (transformer.py:541-544
// loop with the shared layer).
func (e *TransformerEncoder) Forward(src *gotorch.Tensor[float32], mask *gotorch.Tensor[float32], srcKeyPaddingMask *gotorch.Tensor[bool]) (*gotorch.Tensor[float32], error) {
	out := src
	for range e.NumLayers {
		var err error
		if out, err = e.layer.Forward(out, mask, srcKeyPaddingMask); err != nil {
			return nil, err
		}
	}
	return out, nil
}

// TransformerDecoder stacks N decoder layers (transformer.py:558), same
// shared-layer note as TransformerEncoder.
type TransformerDecoder struct {
	Module
	NumLayers int
	layer     *TransformerDecoderLayer
}

// NewTransformerDecoder builds the stack (transformer.py:589).
func NewTransformerDecoder(layer *TransformerDecoderLayer, numLayers int) (*TransformerDecoder, error) {
	if numLayers < 1 {
		return nil, fmt.Errorf("nn: TransformerDecoder: num_layers must be >= 1, got %d", numLayers)
	}
	d := &TransformerDecoder{NumLayers: numLayers, layer: layer}
	if err := d.Module.RegisterModule("layers.0", layer.modulePtr()); err != nil {
		return nil, err
	}
	return d, nil
}

// Forward runs tgt/memory through the layer numLayers times
// (transformer.py:645-652).
func (d *TransformerDecoder) Forward(tgt, memory *gotorch.Tensor[float32],
	tgtMask, memoryMask *gotorch.Tensor[float32],
	tgtKPM, memKPM *gotorch.Tensor[bool]) (*gotorch.Tensor[float32], error) {
	out := tgt
	for range d.NumLayers {
		var err error
		if out, err = d.layer.Forward(out, memory, tgtMask, memoryMask, tgtKPM, memKPM); err != nil {
			return nil, err
		}
	}
	return out, nil
}

// Transformer is the end-to-end model (transformer.py:58): encoder(src) →
// decoder(tgt, memory). batch_first=false and post-norm only (checked in the
// layer constructors); no generator/norm arguments.
type Transformer struct {
	Module
	DModel, Nhead, NumEncoderLayers, NumDecoderLayers, DimFeedforward int

	encoder *TransformerEncoder
	decoder *TransformerDecoder
}

// NewTransformer builds the model (transformer.py:102-179 defaults:
// dim_feedforward=2048, dropout=0.1, activation relu).
func NewTransformer(dModel, nhead, numEncoderLayers, numDecoderLayers, dimFeedforward int) (*Transformer, error) {
	if numEncoderLayers < 1 || numDecoderLayers < 1 {
		return nil, fmt.Errorf("nn: Transformer: num layers must be >= 1, got enc %d dec %d", numEncoderLayers, numDecoderLayers)
	}
	el, err := NewTransformerEncoderLayer(dModel, nhead, dimFeedforward, 0.1, "relu")
	if err != nil {
		return nil, err
	}
	dl, err := NewTransformerDecoderLayer(dModel, nhead, dimFeedforward, 0.1, "relu")
	if err != nil {
		return nil, err
	}
	t := &Transformer{DModel: dModel, Nhead: nhead,
		NumEncoderLayers: numEncoderLayers, NumDecoderLayers: numDecoderLayers,
		DimFeedforward: dimFeedforward}
	if t.encoder, err = NewTransformerEncoder(el, numEncoderLayers); err != nil {
		return nil, err
	}
	if t.decoder, err = NewTransformerDecoder(dl, numDecoderLayers); err != nil {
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
// (transformer.py:283-299); masks pass through (transformer.py src_mask/
// tgt_mask).
func (t *Transformer) Forward(src, tgt *gotorch.Tensor[float32],
	srcMask, tgtMask, memoryMask *gotorch.Tensor[float32],
	srcKPM, tgtKPM, memKPM *gotorch.Tensor[bool]) (*gotorch.Tensor[float32], error) {
	memory, err := t.encoder.Forward(src, srcMask, srcKPM)
	if err != nil {
		return nil, err
	}
	return t.decoder.Forward(tgt, memory, tgtMask, memoryMask, tgtKPM, memKPM)
}
