package nn

import (
	"fmt"

	"github.com/aixfoundry/gotorch"
)

// Embedding maps int64 indices to dense vectors over a trainable
// [numEmbeddings, embeddingDim] weight (torch/nn/modules/sparse.py):
// N(0,1) init, optional padding_idx row zeroed and gradient-frozen for that
// row. Forward calls the root Embedding; the padding-row gradient is zeroed
// after backward via the Custom wrapper's scatter result.
type Embedding struct {
	Module
	NumEmbeddings int
	EmbeddingDim  int
	PadIdx        int // negative means none

	weight *gotorch.Tensor[float32]
}

// NewEmbedding builds the lookup table; paddingIdx < 0 disables padding.
func NewEmbedding(numEmbeddings, embeddingDim, paddingIdx int) (*Embedding, error) {
	if numEmbeddings <= 0 || embeddingDim <= 0 {
		return nil, fmt.Errorf("nn: embedding %dx%d", numEmbeddings, embeddingDim)
	}
	if paddingIdx >= numEmbeddings {
		return nil, fmt.Errorf("nn: embedding padding_idx %d ≥ rows %d", paddingIdx, numEmbeddings)
	}
	e := &Embedding{NumEmbeddings: numEmbeddings, EmbeddingDim: embeddingDim, PadIdx: paddingIdx}
	w, err := gotorch.New(make([]float32, numEmbeddings*embeddingDim), numEmbeddings, embeddingDim)
	if err != nil {
		return nil, fmt.Errorf("nn: embedding weight: %w", err)
	}
	if err := Normal_(w, 0, 1); err != nil { // sparse.py reset_parameters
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
		for j := range embeddingDim {
			wd[paddingIdx*embeddingDim+j] = 0
		}
	}
	e.weight = w
	if err := e.Module.RegisterParameter("weight", w); err != nil {
		return nil, err
	}
	return e, nil
}

// Weight exposes the lookup table.
func (e *Embedding) Weight() *gotorch.Tensor[float32] { return e.weight }

// Forward gathers rows for indices (any shape; int64). Backward scatter-adds
// the output gradient onto the weight and zeroes the padding row, matching
// sparse.py's padding_idx semantics.
func (e *Embedding) Forward(indices *gotorch.Tensor[int64]) (*gotorch.Tensor[float32], error) {
	w := e.weight
	rows, dim := e.NumEmbeddings, e.EmbeddingDim
	return gotorch.Custom("nn.Embedding", []*gotorch.Tensor[float32]{w},
		func() (*gotorch.Tensor[float32], error) {
			return gotorch.Embedding(w, indices)
		},
		func(g, _ *gotorch.Tensor[float32]) ([]*gotorch.Tensor[float32], error) {
			// scatter-add g rows onto w rows, then zero the padding row
			gd := g.Data()
			idx := indices.Data()
			gw := make([]float32, rows*dim)
			for r, v := range idx {
				if v < 0 || int(v) >= rows {
					return nil, fmt.Errorf("nn: embedding index %d out of range [0,%d)", v, rows)
				}
				base := int(v) * dim
				for j := range dim {
					gw[base+j] += gd[r*dim+j]
				}
			}
			if e.PadIdx >= 0 {
				for j := range dim {
					gw[e.PadIdx*dim+j] = 0
				}
			}
			gwt, err := gotorch.New(gw, rows, dim)
			return []*gotorch.Tensor[float32]{gwt}, err
		})
}
