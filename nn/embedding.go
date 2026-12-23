package nn

import (
	"fmt"

	"github.com/aixfoundry/gotorch"
	"github.com/aixfoundry/gotorch/nn/initx"
)

// Embedding maps int64 indices to dense vectors over a trainable
// [numEmbeddings, embeddingDim] weight (torch/nn/modules/sparse.py):
// N(0,1) init, optional padding_idx row zeroed and gradient-frozen for that
// row. Forward calls the root Embedding; the padding-row gradient is zeroed
// after backward via the Custom wrapper's scatter result. The weight is
// generic (torch Embedding supports float weights); indices stay int64.
type Embedding[T gotorch.DType] struct {
	Module[T]
	NumEmbeddings int
	EmbeddingDim  int
	PadIdx        int // negative means none

	weight *gotorch.Tensor[T]
}

// NewEmbedding builds the lookup table; paddingIdx < 0 disables padding.
func NewEmbedding[T gotorch.DType](numEmbeddings, embeddingDim, paddingIdx int) (*Embedding[T], error) {
	if numEmbeddings <= 0 || embeddingDim <= 0 {
		return nil, fmt.Errorf("nn: embedding %dx%d", numEmbeddings, embeddingDim)
	}
	if paddingIdx >= numEmbeddings {
		return nil, fmt.Errorf("nn: embedding padding_idx %d ≥ rows %d", paddingIdx, numEmbeddings)
	}
	e := &Embedding[T]{NumEmbeddings: numEmbeddings, EmbeddingDim: embeddingDim, PadIdx: paddingIdx}
	w, err := gotorch.New(make([]T, numEmbeddings*embeddingDim), numEmbeddings, embeddingDim)
	if err != nil {
		return nil, fmt.Errorf("nn: embedding weight: %w", err)
	}
	if err := initx.Normal_(w, 0, 1); err != nil { // sparse.py reset_parameters
		return nil, err
	}
	if err := w.SetRequiresGrad(true); err != nil {
		return nil, err
	}
	if paddingIdx >= 0 {
		// zero the padding row in place; embeddingBackward never touches it
		// in torch because the padding_idx grad row is zeroed — replicate by
		// relying on the module's backward wrapper below.
		wd := w.Data()
		var zero T
		for j := range embeddingDim {
			wd[paddingIdx*embeddingDim+j] = zero
		}
	}
	e.weight = w
	e.Module.syncSelf = any(e).(paramSyncer[T])
	if err := e.Module.RegisterParameter("weight", w); err != nil {
		return nil, err
	}
	return e, nil
}

// syncParam re-points the plain weight field after SwapParams replaces the
// registry entry (Forward reads the field directly).
func (e *Embedding[T]) syncParam(name string, t *gotorch.Tensor[T]) {
	if name == "weight" {
		e.weight = t
	}
}

// Weight exposes the lookup table.
func (e *Embedding[T]) Weight() *gotorch.Tensor[T] { return e.weight }

// Forward gathers rows for indices (any shape; int64). Backward scatter-adds
// the output gradient onto the weight and zeroes the padding row, matching
// sparse.py's padding_idx semantics.
func (e *Embedding[T]) Forward(indices *gotorch.Tensor[int64]) (*gotorch.Tensor[T], error) {
	w := e.weight
	rows, dim := e.NumEmbeddings, e.EmbeddingDim
	// ONNX 导出：Gather 需要索引张量进图（int64 输入）——索引在此注册为
	// trace 输入并把 ID 经 TraceAttrs 侧信道交给映射表；本体内部组合的
	// 根 Embedding record 暂停（scatter 实现细节），defer 在本体闭包内
	// 恢复——Custom 节点自身的捕获发生在 body 返回之后。
	gotorch.TraceMarkInput(indices)
	if idxID, ok := gotorch.TraceID(indices); ok {
		gotorch.TraceAttrs("idx", idxID)
	}
	gotorch.TracePause()
	return gotorch.Custom("nn.Embedding", []*gotorch.Tensor[T]{w},
		func() (*gotorch.Tensor[T], error) {
			defer gotorch.TraceResume() // this Custom's capture happens after the body returns
			return gotorch.Embedding(w, indices)
		},
		func(g, _ *gotorch.Tensor[T]) ([]*gotorch.Tensor[T], error) {
			// scatter-add g rows onto w rows, then zero the padding row
			gd := g.Data()
			idx := indices.Data()
			gw := make([]T, rows*dim)
			for r, v := range idx {
				if v < 0 || int(v) >= rows {
					return nil, fmt.Errorf("nn: embedding index %d out of range [0,%d)", v, rows)
				}
				base := int(v) * dim
				for j := range dim {
					gw[base+j] = tAdd(gw[base+j], gd[r*dim+j])
				}
			}
			if e.PadIdx >= 0 {
				var zero T
				for j := range dim {
					gw[e.PadIdx*dim+j] = zero
				}
			}
			gwt, err := gotorch.New(gw, rows, dim)
			return []*gotorch.Tensor[T]{gwt}, err
		})
}
