package nn

import (
	"fmt"
	"math"
	"strconv"

	"github.com/aixfoundry/gotorch"
)

// RNN/LSTM/GRU family transcribed from torch/nn/modules/rnn.py (Python side is
// the semantic authority) with the CPU cell math of aten/src/ATen/native/
// RNN.cpp. Gates are composed from the root package's differentiable ops
// (MatMul/Add/Sigmoid/Tanh/Mul), so backward comes from autograd and FD
// validates the whole chain — no Custom nodes. Weight layout follows torch:
// weight_ih [chunks*H, in], gate order i,f,g,o for LSTM (RNN.cpp:834-838) and
// r,z,n for GRU.
//
// Scope: num_layers=1, bidirectional=false, no dropout (constructor keeps the
// fields but rejects non-default values; upgrade path: loop extra layers
// feeding output→input, run a reversed pass for bidirectional, and apply
// Dropout between layers). Sequence modules iterate time steps over the cell
// (one graph per step — long sequences make deep graphs, which is fine).

// rnnStdv is the torch init bound 1/sqrt(hidden_size)
// (rnn.py reset_parameters:1538 and 308-311).
func rnnStdv(hiddenSize int) float64 {
	if hiddenSize <= 0 {
		return 0
	}
	return 1 / math.Sqrt(float64(hiddenSize))
}

// rnnParam builds a [rows,cols] parameter filled U(±stdv) with grad enabled
// (uniform_ over every parameter, rnn.py:1539-1540).
func rnnParam(rows, cols int, stdv float64, name string) (*gotorch.Tensor[float32], error) {
	t, err := gotorch.New(make([]float32, rows*cols), rows, cols)
	if err != nil {
		return nil, fmt.Errorf("nn: %s: %w", name, err)
	}
	if err := Uniform_(t, -stdv, stdv); err != nil {
		return nil, err
	}
	if err := t.SetRequiresGrad(true); err != nil {
		return nil, err
	}
	return t, nil
}

// rnnParamVec is rnnParam for the 1-D biases.
func rnnParamVec(n int, stdv float64, name string) (*gotorch.Tensor[float32], error) {
	t, err := gotorch.New(make([]float32, n), n)
	if err != nil {
		return nil, fmt.Errorf("nn: %s: %w", name, err)
	}
	if err := Uniform_(t, -stdv, stdv); err != nil {
		return nil, err
	}
	if err := t.SetRequiresGrad(true); err != nil {
		return nil, err
	}
	return t, nil
}

// rnnCellBase holds the shared parameters of RNNCellBase (rnn.py:1485-1527):
// weight_ih [chunks*H, in], weight_hh [chunks*H, H or proj], bias_ih/bias_hh
// [chunks*H]; chunks = 1 (RNN), 4 (LSTM), 3 (GRU) per rnn.py:1611/1731/1843.
// projSize > 0 (LSTM only, rnn.py:151-156) adds projSize and the projection
// weight_hr [proj, H] (rnn.py:195-196): weight_hh shrinks to
// [chunks*H, proj] (rnn.py:173-175, real_hidden_size) and the returned hidden
// h' = o⊙tanh(c') (proj dim) maps to the carried state via h = h' @ weight_hrᵀ
// (aten RNN.cpp cell: state = proj(h) @ weight_hr); output is the proj-dim h'.
// It carries no Module of its own — the owning type registers the parameters
// under its torch attribute names (cells: weight_ih; sequence layers:
// weight_ih_l0, rnn.py:204-209).
type rnnCellBase struct {
	inputSize, hiddenSize, numChunks int
	projSize                         int // 0 = no projection (weight_hr nil)
	weightIH, weightHH               *gotorch.Tensor[float32]
	biasIH, biasHH                   *gotorch.Tensor[float32] // nil when bias=false
	projHR                           *gotorch.Tensor[float32] // [proj,H], nil when projSize=0
}

// newRNNCellBase creates and initializes the parameter tensors. projSize > 0
// replaces weight_hh's hidden dim with proj and adds weight_hr [proj, H]
// (rnn.py:170-207). stdv follows reset_parameters (rnn.py:308-311) — always
// 1/sqrt(hidden_size), proj included.
func newRNNCellBase(inputSize, hiddenSize, numChunks int, bias bool) (*rnnCellBase, error) {
	return newRNNCellBaseProj(inputSize, hiddenSize, numChunks, bias, 0)
}

// newRNNCellBaseProj is newRNNCellBase with the LSTM proj_size option
// (rnn.py:170-207): weight_hh [chunks*H, proj], weight_hr [proj, H].
func newRNNCellBaseProj(inputSize, hiddenSize, numChunks int, bias bool, projSize int) (*rnnCellBase, error) {
	hhCols := hiddenSize
	if projSize > 0 {
		hhCols = projSize
	}
	c := &rnnCellBase{inputSize: inputSize, hiddenSize: hiddenSize, numChunks: numChunks, projSize: projSize}
	stdv := rnnStdv(hiddenSize)
	var err error
	for _, p := range []struct {
		dst  **gotorch.Tensor[float32]
		r, c int
		vec  bool
		name string
		want bool
	}{
		{&c.weightIH, numChunks * hiddenSize, inputSize, false, "rnn weight_ih", true},
		{&c.weightHH, numChunks * hiddenSize, hhCols, false, "rnn weight_hh", true},
		{&c.biasIH, numChunks * hiddenSize, 0, true, "rnn bias_ih", bias},
		{&c.biasHH, numChunks * hiddenSize, 0, true, "rnn bias_hh", bias},
		{&c.projHR, projSize, hiddenSize, false, "rnn weight_hr", projSize > 0},
	} {
		if !p.want {
			continue
		}
		var t *gotorch.Tensor[float32]
		if p.vec {
			t, err = rnnParamVec(p.r, stdv, p.name)
		} else {
			t, err = rnnParam(p.r, p.c, stdv, p.name)
		}
		if err != nil {
			return nil, err
		}
		*p.dst = t
	}
	return c, nil
}

// registerInto registers the parameters under m with the torch attribute
// names plus suffix ("" for cells, "_l0" for layer 0 of sequence modules).
func (c *rnnCellBase) registerInto(m *Module, suffix string) error {
	entries := []struct {
		name string
		t    *gotorch.Tensor[float32]
	}{
		{"weight_ih" + suffix, c.weightIH},
		{"weight_hh" + suffix, c.weightHH},
	}
	if c.biasIH != nil {
		entries = append(entries,
			struct {
				name string
				t    *gotorch.Tensor[float32]
			}{"bias_ih" + suffix, c.biasIH},
			struct {
				name string
				t    *gotorch.Tensor[float32]
			}{"bias_hh" + suffix, c.biasHH})
	}
	if c.projHR != nil {
		entries = append(entries, struct {
			name string
			t    *gotorch.Tensor[float32]
		}{"weight_hr" + suffix, c.projHR})
	}
	for _, e := range entries {
		if err := m.RegisterParameter(e.name, e.t); err != nil {
			return err
		}
	}
	return nil
}

// WeightIH/WeightHH/BiasIH/BiasHH expose the parameters (biases nil when
// bias=false).
func (c *rnnCellBase) WeightIH() *gotorch.Tensor[float32] { return c.weightIH }
func (c *rnnCellBase) WeightHH() *gotorch.Tensor[float32] { return c.weightHH }
func (c *rnnCellBase) BiasIH() *gotorch.Tensor[float32]   { return c.biasIH }
func (c *rnnCellBase) BiasHH() *gotorch.Tensor[float32]   { return c.biasHH }

// projHidden maps the cell's projected hidden h' [*,proj] to the carried
// state h = h' @ weight_hrᵀ [*,H] (only used when projSize > 0; the gate math
// reads the carried h, torch applies the projection between steps).
func (c *rnnCellBase) projHidden(h *gotorch.Tensor[float32]) (*gotorch.Tensor[float32], error) {
	wt, err := c.projHR.T()
	if err != nil {
		return nil, err
	}
	return gotorch.MatMul(h, wt)
}

// projIH computes x @ weight_ihᵀ + bias_ih (linear_ih).
func (c *rnnCellBase) projIH(x *gotorch.Tensor[float32]) (*gotorch.Tensor[float32], error) {
	wt, err := c.weightIH.T()
	if err != nil {
		return nil, err
	}
	out, err := gotorch.MatMul(x, wt)
	if err != nil {
		return nil, err
	}
	if c.biasIH != nil {
		out, err = out.Add(c.biasIH)
		if err != nil {
			return nil, err
		}
	}
	return out, nil
}

// projHH computes h @ weight_hhᵀ + bias_hh (linear_hh).
func (c *rnnCellBase) projHH(h *gotorch.Tensor[float32]) (*gotorch.Tensor[float32], error) {
	wt, err := c.weightHH.T()
	if err != nil {
		return nil, err
	}
	out, err := gotorch.MatMul(h, wt)
	if err != nil {
		return nil, err
	}
	if c.biasHH != nil {
		out, err = out.Add(c.biasHH)
		if err != nil {
			return nil, err
		}
	}
	return out, nil
}

// gates computes the fused gate pre-activations x@W_ihᵀ+b_ih + h@W_hhᵀ+b_hh
// ([*, chunks*H]).
func (c *rnnCellBase) gates(x, h *gotorch.Tensor[float32]) (*gotorch.Tensor[float32], error) {
	ih, err := c.projIH(x)
	if err != nil {
		return nil, err
	}
	hh, err := c.projHH(h)
	if err != nil {
		return nil, err
	}
	return ih.Add(hh)
}

// rnnStep is one Elman cell: h' = tanh(gates) (rnn.py:1548) or ReLU
// (rnn.py:1550).
func (c *rnnCellBase) rnnStep(x, h *gotorch.Tensor[float32], relu bool) (*gotorch.Tensor[float32], error) {
	g, err := c.gates(x, h)
	if err != nil {
		return nil, err
	}
	if relu {
		return g.Relu()
	}
	return g.Tanh()
}

// lstmStep is one LSTM cell (RNN.cpp:830-845):
// i,f,o = σ(chunk₀,₁,₃), g = tanh(chunk₂), c' = f⊙c + i⊙g, h' = o⊙tanh(c').
// With projSize > 0 the returned "output hidden" is the proj-dim h'; the
// carried state (returned second) is h = h' @ weight_hrᵀ [*,H] with c
// unchanged [*,H] (torch cell state math with projections).
func (c *rnnCellBase) lstmStep(x, h, cell *gotorch.Tensor[float32]) (*gotorch.Tensor[float32], *gotorch.Tensor[float32], error) {
	g, err := c.gates(x, h)
	if err != nil {
		return nil, nil, err
	}
	hz := c.hiddenSize
	parts, err := g.Split([]int{hz, hz, hz, hz}, -1) // gate order i,f,g,o
	if err != nil {
		return nil, nil, err
	}
	i, err := parts[0].Sigmoid()
	if err != nil {
		return nil, nil, err
	}
	f, err := parts[1].Sigmoid()
	if err != nil {
		return nil, nil, err
	}
	gg, err := parts[2].Tanh()
	if err != nil {
		return nil, nil, err
	}
	o, err := parts[3].Sigmoid()
	if err != nil {
		return nil, nil, err
	}
	fc, err := f.Mul(cell)
	if err != nil {
		return nil, nil, err
	}
	ig, err := i.Mul(gg)
	if err != nil {
		return nil, nil, err
	}
	cy, err := fc.Add(ig)
	if err != nil {
		return nil, nil, err
	}
	cyt, err := cy.Tanh()
	if err != nil {
		return nil, nil, err
	}
	hy, err := o.Mul(cyt)
	if err != nil {
		return nil, nil, err
	}
	if c.projSize == 0 {
		return hy, cy, nil
	}
	// With projections the next step reads h = h' @ weight_hrᵀ; the step's
	// output feature stays the proj-dim h' (torch: output columns carry h',
	// the recurrent state carries the projection).
	carried, err := c.projHidden(hy)
	if err != nil {
		return nil, nil, err
	}
	return carried, cy, nil
}

// projDim reports the hidden-state feature dim of the cell's outputs
// (proj_size when projected, hidden_size otherwise; rnn.py:341-352
// get_expected_hidden_size).
func (c *rnnCellBase) projDim() int {
	if c.projSize > 0 {
		return c.projSize
	}
	return c.hiddenSize
}

// gruStep is one GRU cell (rnn.py:1777-1782, RNN.cpp:858-871):
// r = σ(gi_r+gh_r), z = σ(gi_z+gh_z), n = tanh(gi_n + r⊙gh_n),
// h' = (h−n)⊙z + n.
func (c *rnnCellBase) gruStep(x, h *gotorch.Tensor[float32]) (*gotorch.Tensor[float32], error) {
	ih, err := c.projIH(x)
	if err != nil {
		return nil, err
	}
	hh, err := c.projHH(h)
	if err != nil {
		return nil, err
	}
	hz := c.hiddenSize
	gi, err := ih.Split([]int{hz, hz, hz}, -1)
	if err != nil {
		return nil, err
	}
	gh, err := hh.Split([]int{hz, hz, hz}, -1)
	if err != nil {
		return nil, err
	}
	r, err := gi[0].Add(gh[0])
	if err != nil {
		return nil, err
	}
	r, err = r.Sigmoid()
	if err != nil {
		return nil, err
	}
	z, err := gi[1].Add(gh[1])
	if err != nil {
		return nil, err
	}
	z, err = z.Sigmoid()
	if err != nil {
		return nil, err
	}
	rn, err := r.Mul(gh[2])
	if err != nil {
		return nil, err
	}
	n, err := gi[2].Add(rn)
	if err != nil {
		return nil, err
	}
	n, err = n.Tanh()
	if err != nil {
		return nil, err
	}
	hy, err := h.Sub(n)
	if err != nil {
		return nil, err
	}
	hy, err = hy.Mul(z)
	if err != nil {
		return nil, err
	}
	return hy.Add(n)
}

// RNNCell is the Elman cell (rnn.py:1543): h' = tanh(W_ih x + b_ih + W_hh h +
// b_hh), or ReLU. x is [*, in], h is [*, H] (nil defaults to zero); the
// unbatched 1-D form returns [H].
type RNNCell struct {
	Module
	rnnCellBase
	nonlinearity string // "tanh" or "relu"
}

// NewRNNCell builds the cell (bias=true, nonlinearity "tanh"/"relu"
// defaulting to tanh; unknown names error per rnn.py:1654).
func NewRNNCell(inputSize, hiddenSize int, bias bool, nonlinearity string) (*RNNCell, error) {
	if nonlinearity == "" {
		nonlinearity = "tanh"
	}
	if nonlinearity != "tanh" && nonlinearity != "relu" {
		return nil, fmt.Errorf("nn: RNNCell: unknown nonlinearity %q (want tanh or relu)", nonlinearity)
	}
	base, err := newRNNCellBase(inputSize, hiddenSize, 1, bias)
	if err != nil {
		return nil, err
	}
	c := &RNNCell{rnnCellBase: *base, nonlinearity: nonlinearity}
	if err := base.registerInto(&c.Module, ""); err != nil {
		return nil, err
	}
	return c, nil
}

// Nonlinearity reports the cell's activation ("tanh" or "relu").
func (c *RNNCell) Nonlinearity() string { return c.nonlinearity }

// Forward runs one step (rnn.py:1614-1659).
func (c *RNNCell) Forward(x, hx *gotorch.Tensor[float32]) (*gotorch.Tensor[float32], error) {
	x, h, batched, err := cellIO(c.inputSize, c.hiddenSize, x, hx, "RNNCell")
	if err != nil {
		return nil, err
	}
	out, err := c.rnnStep(x, h, c.nonlinearity == "relu")
	if err != nil {
		return nil, err
	}
	if !batched {
		out, err = out.Squeeze(0)
		if err != nil {
			return nil, err
		}
	}
	return out, nil
}

// LSTMCell is the LSTM cell (rnn.py:1662): returns (h', c').
type LSTMCell struct {
	Module
	rnnCellBase
}

// NewLSTMCell builds the cell (num_chunks=4, rnn.py:1731).
func NewLSTMCell(inputSize, hiddenSize int, bias bool) (*LSTMCell, error) {
	base, err := newRNNCellBase(inputSize, hiddenSize, 4, bias)
	if err != nil {
		return nil, err
	}
	c := &LSTMCell{rnnCellBase: *base}
	if err := base.registerInto(&c.Module, ""); err != nil {
		return nil, err
	}
	return c, nil
}

// Forward runs one step (rnn.py:1733-1769). hx/cx are [*, H] (nil defaults to
// zero); the unbatched 1-D form returns [H] tensors.
func (c *LSTMCell) Forward(x, hx, cx *gotorch.Tensor[float32]) (*gotorch.Tensor[float32], *gotorch.Tensor[float32], error) {
	if (hx == nil) != (cx == nil) {
		return nil, nil, fmt.Errorf("nn: LSTMCell: hx and cx must both be nil or both provided")
	}
	xt, h, batched, err := cellIO(c.inputSize, c.hiddenSize, x, hx, "LSTMCell")
	if err != nil {
		return nil, nil, err
	}
	ct := cx
	if cx != nil && !batched {
		if ct, err = cx.Unsqueeze(0); err != nil {
			return nil, nil, err
		}
	}
	if ct == nil {
		if ct, err = gotorch.Zeros[float32](xt.Shape()[0], c.hiddenSize); err != nil {
			return nil, nil, err
		}
	}
	hy, cy, err := c.lstmStep(xt, h, ct)
	if err != nil {
		return nil, nil, err
	}
	if !batched {
		if hy, err = hy.Squeeze(0); err != nil {
			return nil, nil, err
		}
		if cy, err = cy.Squeeze(0); err != nil {
			return nil, nil, err
		}
	}
	return hy, cy, nil
}

// GRUCell is the GRU cell (rnn.py:1772).
type GRUCell struct {
	Module
	rnnCellBase
}

// NewGRUCell builds the cell (num_chunks=3, rnn.py:1843).
func NewGRUCell(inputSize, hiddenSize int, bias bool) (*GRUCell, error) {
	base, err := newRNNCellBase(inputSize, hiddenSize, 3, bias)
	if err != nil {
		return nil, err
	}
	c := &GRUCell{rnnCellBase: *base}
	if err := base.registerInto(&c.Module, ""); err != nil {
		return nil, err
	}
	return c, nil
}

// Forward runs one step (rnn.py:1845-1870).
func (c *GRUCell) Forward(x, hx *gotorch.Tensor[float32]) (*gotorch.Tensor[float32], error) {
	x, h, batched, err := cellIO(c.inputSize, c.hiddenSize, x, hx, "GRUCell")
	if err != nil {
		return nil, err
	}
	out, err := c.gruStep(x, h)
	if err != nil {
		return nil, err
	}
	if !batched {
		out, err = out.Squeeze(0)
		if err != nil {
			return nil, err
		}
	}
	return out, nil
}

// cellIO validates cell input/hidden shapes (ranks 1-2 per rnn.py:1615-1632)
// and returns the batched forms plus the batched flag. h may be nil (zero).
func cellIO(inputSize, hiddenSize int, x, h *gotorch.Tensor[float32], name string) (*gotorch.Tensor[float32], *gotorch.Tensor[float32], bool, error) {
	xs := x.Shape()
	if len(xs) > 2 {
		return nil, nil, false, fmt.Errorf("nn: %s: expected 1D or 2D input, got rank %d", name, len(xs))
	}
	batched := len(xs) == 2
	if !batched {
		var err error
		if x, err = x.Unsqueeze(0); err != nil {
			return nil, nil, false, err
		}
	}
	if xs[len(xs)-1] != inputSize {
		return nil, nil, false, fmt.Errorf("nn: %s: input.size(-1) must equal input_size %d, got %d", name, inputSize, xs[len(xs)-1])
	}
	if h == nil {
		hz, err := gotorch.Zeros[float32](x.Shape()[0], hiddenSize)
		if err != nil {
			return nil, nil, false, err
		}
		return x, hz, batched, nil
	}
	hs := h.Shape()
	if len(hs) > 2 {
		return nil, nil, false, fmt.Errorf("nn: %s: expected 1D or 2D hidden, got rank %d", name, len(hs))
	}
	if !batched {
		var err error
		if h, err = h.Unsqueeze(0); err != nil {
			return nil, nil, false, err
		}
	} else if len(hs) == 1 {
		return nil, nil, false, fmt.Errorf("nn: %s: batched input needs 2D hidden [batch,%d], got rank 1", name, hiddenSize)
	}
	if h.Shape()[0] != x.Shape()[0] || h.Shape()[1] != hiddenSize {
		return nil, nil, false, fmt.Errorf("nn: %s: expected hidden [batch,%d], got %v", name, hiddenSize, hs)
	}
	return x, h, batched, nil
}

// rnnLayerCell is one (layer, direction) cell: the rnnCellBase parameters of
// weight_ih_l{K}[_reverse] etc., the inter-layer output dropout (nil on layer
// 0 and the last layer, rnn.py:541-545) and its input size (input_size at
// layer 0, numDirections*hidden_size above, rnn.py:170-174).
type rnnLayerCell struct {
	rnnCellBase
	dropout *Dropout
}

// rnnCommon is the shared state of RNN/LSTM/GRU sequence modules: the per
// (layer,direction) cells in torch registration order (forward layer before
// reverse within a layer, rnn.py:167-209) plus the constructor options.
type rnnCommon struct {
	Module
	cells         []*rnnLayerCell
	NumLayers     int
	BatchFirst    bool
	Bidirectional bool
	Dropout       float64
}

// newRNNCommon builds numLayers*numDirections cells; parameters register as
// weight_ih_l{l} / weight_ih_l{l}_reverse / ... (suffix per
// rnn.py:199-205); inter-layer dropouts attach to layers 0..n-2. projSize > 0
// is the LSTM projection option (rnn.py:151-156: must be < hidden_size);
// layer l>0 input is numDirections*real_hidden_size (rnn.py:170-174).
func newRNNCommon(inputSize, hiddenSize, numLayers, numChunks int, bias bool, batchFirst bool, dropout float64, bidirectional bool, projSize int, name string) (*rnnCommon, error) {
	if numLayers < 1 {
		return nil, fmt.Errorf("nn: %s: num_layers must be >= 1, got %d", name, numLayers)
	}
	if projSize < 0 {
		return nil, fmt.Errorf("nn: %s: proj_size should be a positive integer or zero to disable projections, got %d", name, projSize)
	}
	if projSize >= hiddenSize {
		return nil, fmt.Errorf("nn: %s: proj_size has to be smaller than hidden_size (proj_size=%d, hidden_size=%d)", name, projSize, hiddenSize)
	}
	if dropout < 0 || dropout >= 1 {
		return nil, fmt.Errorf("nn: %s: dropout %v outside [0,1)", name, dropout)
	}
	c := &rnnCommon{NumLayers: numLayers, BatchFirst: batchFirst,
		Bidirectional: bidirectional, Dropout: dropout}
	dir := c.numDirections()
	realHidden := hiddenSize // proj_size if > 0, rnn.py:173
	if projSize > 0 {
		realHidden = projSize
	}
	for l := range numLayers {
		for d := range dir {
			in := inputSize
			if l > 0 {
				in = dir * realHidden
			}
			base, ierr := newRNNCellBaseProj(in, hiddenSize, numChunks, bias, projSize)
			if ierr != nil {
				return nil, ierr
			}
			cell := &rnnLayerCell{rnnCellBase: *base}
			suffix := "_l" + strconv.Itoa(l)
			if d == 1 {
				suffix += "_reverse"
			}
			if err := cell.registerInto(&c.Module, suffix); err != nil {
				return nil, err
			}
			if l < numLayers-1 && dropout > 0 {
				dp, derr := NewDropout(dropout)
				if derr != nil {
					return nil, derr
				}
				cell.dropout = dp
				// Register so Train/Eval/ZeroGrad recurse into it.
				name := "dropout_l" + strconv.Itoa(l)
				if d == 1 {
					name += "_reverse"
				}
				if err := c.Module.RegisterModule(name, dp.modulePtr()); err != nil {
					return nil, err
				}
			}
			c.cells = append(c.cells, cell)
		}
	}
	return c, nil
}

// inputSize/hiddenSize read layer 0 forward's cell dims.
func (c *rnnCommon) inputSize() int  { return c.cells[0].inputSize }
func (c *rnnCommon) hiddenSize() int { return c.cells[0].hiddenSize }

// projDim reports the hidden-state feature width carried between steps and
// exposed as hN rows (proj_size when projected, hidden_size otherwise —
// get_expected_hidden_size, rnn.py:341-352).
func (c *rnnCommon) projDim() int { return c.cells[0].projDim() }

// cell returns the (layer l, direction d) cell (registration order).
func (c *rnnCommon) cell(l, d int) *rnnLayerCell {
	return c.cells[l*c.numDirections()+d]
}

// numDirections reports the direction count.
func (c *rnnCommon) numDirections() int {
	if c.Bidirectional {
		return 2
	}
	return 1
}

// checkSeqHidden validates h0's [D*numLayers, batch, feat] shape
// (check_hidden_size, rnn.py:351-360 with get_expected_hidden_size:329-346;
// feat is proj_size when projected, hidden_size otherwise); nil passes (torch
// defaults to zeros).
func (c *rnnCommon) checkSeqHidden(h0 *gotorch.Tensor[float32], batch int, name string) error {
	if h0 == nil {
		return nil
	}
	want := []int{c.numDirections() * c.NumLayers, batch, c.projDim()}
	if !shapeEq(h0.Shape(), want) {
		return fmt.Errorf("nn: %s: expected hidden %v, got %v", name, want, h0.Shape())
	}
	return nil
}

// seqStep updates one direction's hidden and returns the layer output at t:
// slots are [h] (RNN/GRU) or [h,c] (LSTM).
type seqStep func(cell *rnnLayerCell, x *gotorch.Tensor[float32], slots []*gotorch.Tensor[float32]) ([]*gotorch.Tensor[float32], *gotorch.Tensor[float32], error)

// runSeq executes the torch recurrence (rnn.py:486 pseudo-loop): layer 0
// reads x, layer l>0 reads the previous layer's output (inter-layer dropout
// applied to it first — training only, rnn.py:541-545); each bidirectional
// layer runs a reversed time pass and concatenates the forward/backward
// feature blocks ([seq,batch,2H], output note rnn.py:817-820). initial
// supplies the zero-or-provided initial slots per (layer, direction); the
// returned stacks hold each slot index separately in registration order —
// slots are [h] (RNN/GRU: hN, cN nil) or [h,c] (LSTM: hN, cN), feature width
// proj or hidden for h, hidden for c (get_expected_hidden_size/cell_size,
// rnn.py:341-352, :1031-1055).
func runSeq(x *gotorch.Tensor[float32], seq, batch int, c *rnnCommon, step seqStep, initial func(l, d, batch int) ([]*gotorch.Tensor[float32], error), slotsPerDir int) (*gotorch.Tensor[float32], *gotorch.Tensor[float32], *gotorch.Tensor[float32], error) {
	in := x
	var layerOut *gotorch.Tensor[float32]
	dir := c.numDirections()
	finals := make([][]*gotorch.Tensor[float32], len(c.cells))
	var err error
	for l := range c.NumLayers {
		outputs := make([]*gotorch.Tensor[float32], seq)
		var bwd []*gotorch.Tensor[float32]
		for d := range dir {
			slots, ierr := initial(l, d, batch)
			if ierr != nil {
				return nil, nil, nil, ierr
			}
			finals[l*dir+d] = slots
		}
		for t := range seq {
			xt, ierr := sliceStep(in, t)
			if ierr != nil {
				return nil, nil, nil, ierr
			}
			var out *gotorch.Tensor[float32]
			finals[l*dir], out, err = step(c.cell(l, 0), xt, finals[l*dir])
			if err != nil {
				return nil, nil, nil, err
			}
			outputs[t] = out
		}
		if dir == 2 {
			bwd = make([]*gotorch.Tensor[float32], seq)
			for t := seq - 1; t >= 0; t-- {
				xt, ierr := sliceStep(in, t)
				if ierr != nil {
					return nil, nil, nil, ierr
				}
				var out *gotorch.Tensor[float32]
				finals[l*dir+1], out, err = step(c.cell(l, 1), xt, finals[l*dir+1])
				if err != nil {
					return nil, nil, nil, err
				}
				bwd[t] = out
			}
			parts := make([]*gotorch.Tensor[float32], 0, seq)
			for t := range seq {
				p, ierr := gotorch.Cat([]*gotorch.Tensor[float32]{outputs[t], bwd[t]}, -1)
				if ierr != nil {
					return nil, nil, nil, ierr
				}
				parts = append(parts, p)
			}
			if layerOut, err = gotorch.Stack(parts, 0); err != nil {
				return nil, nil, nil, err
			}
		} else if layerOut, err = gotorch.Stack(outputs, 0); err != nil {
			return nil, nil, nil, err
		}
		if l < c.NumLayers-1 {
			if dp := c.cell(l, 0).dropout; dp != nil {
				if layerOut, err = dp.Forward(layerOut); err != nil {
					return nil, nil, nil, err
				}
			}
		}
		in = layerOut
	}
	// Stack each slot index separately (torch hN/cN rows), keeping the
	// mixed feature widths of proj-LSTM slots ([h]=proj, [c]=hidden).
	hN, err := stackSlots(finals, 0)
	if err != nil {
		return nil, nil, nil, err
	}
	var cN *gotorch.Tensor[float32]
	if slotsPerDir > 1 {
		if cN, err = stackSlots(finals, 1); err != nil {
			return nil, nil, nil, err
		}
	}
	return layerOut, hN, cN, nil
}

// stackSlots stacks finals[k][slot] rows across all (layer, direction) cells
// in registration order ([numLayers*numDirections, batch, feat]).
func stackSlots(finals [][]*gotorch.Tensor[float32], slot int) (*gotorch.Tensor[float32], error) {
	rows := make([]*gotorch.Tensor[float32], 0, len(finals))
	for _, slots := range finals {
		rows = append(rows, slots[slot])
	}
	return gotorch.Stack(rows, 0)
}

// sliceStep narrows x to [batch,in] at time t and squeezes the seq dim.
func sliceStep(x *gotorch.Tensor[float32], t int) (*gotorch.Tensor[float32], error) {
	xt, err := x.Narrow(0, t, 1)
	if err != nil {
		return nil, err
	}
	return xt.Squeeze(0)
}

// RNN is the sequence module (rnn.py:481): output[t] = h_t of the last
// layer, h_t = tanh(x_t W_ihᵀ + b_ih + h_{t-1} W_hhᵀ + b_hh) per layer
// (rnn.py:504). Input x is [seq, batch, in] — batch_first=false per torch
// default; with BatchFirst it is [batch, seq, in] and the output follows the
// same convention (hidden states never do, rnn.py:542-545). h0 is
// [numLayers*numDirections, batch, H] (nil defaults to zero, expected shape
// from get_expected_hidden_size, rnn.py:329-346); returns (output, hN).
type RNN struct {
	rnnCommon
	nonlinearity string
}

// NewRNN builds the Elman sequence RNN (rnn.py:481 signature order:
// input_size, hidden_size, num_layers, nonlinearity, bias, batch_first,
// dropout, bidirectional). nonlinearity "" → tanh; unknown names error
// (rnn.py:507-513). projSize must be 0 — torch rejects it for RNN
// (rnn.py:637-639).
func NewRNN(inputSize, hiddenSize, numLayers int, nonlinearity string, bias, batchFirst bool, dropout float64, bidirectional bool, projSize int) (*RNN, error) {
	if projSize != 0 {
		return nil, fmt.Errorf("nn: RNN: proj_size argument is only supported for LSTM, not RNN or GRU (rnn.py:637-639)")
	}
	if nonlinearity == "" {
		nonlinearity = "tanh"
	}
	if nonlinearity != "tanh" && nonlinearity != "relu" {
		return nil, fmt.Errorf("nn: RNN: unknown nonlinearity %q (want tanh or relu)", nonlinearity)
	}
	c, err := newRNNCommon(inputSize, hiddenSize, numLayers, 1, bias, batchFirst, dropout, bidirectional, 0, "RNN")
	if err != nil {
		return nil, err
	}
	return &RNN{rnnCommon: *c, nonlinearity: nonlinearity}, nil
}

// Nonlinearity reports the activation ("tanh" or "relu").
func (r *RNN) Nonlinearity() string { return r.nonlinearity }

// Forward runs the recurrence (rnn.py:676-736 shape handling); h0 may be nil
// or [numLayers*numDirections, batch, H]. x may also be a *PackedSequence,
// in which case output is a *PackedSequence too (rnn.py:669-671, :799-806)
// and hN stays a tensor.
func (r *RNN) Forward(x, h0 any) (*gotorch.Tensor[float32], *gotorch.Tensor[float32], error) {
	if ps, ok := x.(*PackedSequence); ok {
		out, hN, _, err := packedForward(ps, &r.rnnCommon, "RNN", h0Tensor(h0), nil, r.nonlinearity == "relu")
		if err != nil {
			return nil, nil, err
		}
		return out.Data, hN, nil
	}
	ht := h0Tensor(h0)
	in, seq, batch, err := seqIO(r.inputSize(), r.hiddenSize(), r.BatchFirst, x.(*gotorch.Tensor[float32]), "RNN")
	if err != nil {
		return nil, nil, err
	}
	if err := r.checkSeqHidden(ht, batch, "RNN"); err != nil {
		return nil, nil, err
	}
	relu := r.nonlinearity == "relu"
	step := func(cell *rnnLayerCell, xt *gotorch.Tensor[float32], slots []*gotorch.Tensor[float32]) ([]*gotorch.Tensor[float32], *gotorch.Tensor[float32], error) {
		h, err := cell.rnnStep(xt, slots[0], relu)
		if err != nil {
			return nil, nil, err
		}
		return []*gotorch.Tensor[float32]{h}, h, nil
	}
	zeros := func(l, d, batch int) ([]*gotorch.Tensor[float32], error) {
		return []*gotorch.Tensor[float32]{rnnZero(r.projDim(), batch)}, nil
	}
	if ht != nil {
		slices, err := sliceDirRows(ht, r.numDirections(), r.NumLayers, batch, r.projDim())
		if err != nil {
			return nil, nil, err
		}
		zeros = func(l, d, batch int) ([]*gotorch.Tensor[float32], error) {
			return []*gotorch.Tensor[float32]{slices[l][d]}, nil
		}
	}
	out, hN, _, err := runSeq(in, seq, batch, &r.rnnCommon, step, zeros, 1)
	if err != nil {
		return nil, nil, err
	}
	if r.BatchFirst {
		if out, err = out.Transpose(0, 1); err != nil {
			return nil, nil, err
		}
	}
	return out, hN, nil
}

// LSTM is the sequence LSTM module (rnn.py:824): returns (output, hN, cN).
// h0/c0 are [numLayers*numDirections, batch, H].
type LSTM struct {
	rnnCommon
}

// NewLSTM builds the sequence LSTM (rnn.py:824 signature order: input_size,
// hidden_size, num_layers, bias, batch_first, dropout, bidirectional,
// proj_size). projSize > 0 enables projections (rnn.py:151-156: 0 <= projSize
// < hiddenSize).
func NewLSTM(inputSize, hiddenSize, numLayers int, bias, batchFirst bool, dropout float64, bidirectional bool, projSize int) (*LSTM, error) {
	c, err := newRNNCommon(inputSize, hiddenSize, numLayers, 4, bias, batchFirst, dropout, bidirectional, projSize, "LSTM")
	if err != nil {
		return nil, err
	}
	return &LSTM{rnnCommon: *c}, nil
}

// Forward runs the recurrence; h0/c0 may be nil or
// [numLayers*numDirections, batch, H] (torch: (h_0, c_0) tuple, rnn.py:933-950).
// x may also be a *PackedSequence (output then packs too, rnn.py:1189-1196).
func (l *LSTM) Forward(x, h0, c0 any) (*gotorch.Tensor[float32], *gotorch.Tensor[float32], *gotorch.Tensor[float32], error) {
	if (h0Tensor(h0) == nil) != (h0Tensor(c0) == nil) {
		return nil, nil, nil, fmt.Errorf("nn: LSTM: h0 and c0 must both be nil or both provided")
	}
	if ps, ok := x.(*PackedSequence); ok {
		out, hN, cN, err := packedForward(ps, &l.rnnCommon, "LSTM", h0Tensor(h0), h0Tensor(c0), false)
		if err != nil {
			return nil, nil, nil, err
		}
		return out.Data, hN, cN, nil
	}
	ht, ct := h0Tensor(h0), h0Tensor(c0)
	in, seq, batch, err := seqIO(l.inputSize(), l.hiddenSize(), l.BatchFirst, x.(*gotorch.Tensor[float32]), "LSTM")
	if err != nil {
		return nil, nil, nil, err
	}
	if err := l.checkSeqHidden(ht, batch, "LSTM"); err != nil {
		return nil, nil, nil, err
	}
	// c0 keeps the hidden_size cell width (get_expected_cell_size, rnn.py
	// LSTM:1031-1055), even when h0 is projected to proj_size (:341-352).
	if ct != nil && !shapeEq(ct.Shape(), []int{l.numDirections() * l.NumLayers, batch, l.hiddenSize()}) {
		return nil, nil, nil, fmt.Errorf("nn: LSTM: expected cell %v, got %v",
			[]int{l.numDirections() * l.NumLayers, batch, l.hiddenSize()}, ct.Shape())
	}
	hs0 := l.projDim()
	step := func(cell *rnnLayerCell, xt *gotorch.Tensor[float32], slots []*gotorch.Tensor[float32]) ([]*gotorch.Tensor[float32], *gotorch.Tensor[float32], error) {
		h, cy, err := cell.lstmStep(xt, slots[0], slots[1])
		if err != nil {
			return nil, nil, err
		}
		return []*gotorch.Tensor[float32]{h, cy}, h, nil
	}
	zeros := func(li, d, batch int) ([]*gotorch.Tensor[float32], error) {
		return []*gotorch.Tensor[float32]{rnnZero(hs0, batch), rnnZero(l.hiddenSize(), batch)}, nil
	}
	if ht != nil {
		hs, err := sliceDirRows(ht, l.numDirections(), l.NumLayers, batch, l.projDim())
		if err != nil {
			return nil, nil, nil, err
		}
		cs, err := sliceDirRows(ct, l.numDirections(), l.NumLayers, batch, l.hiddenSize())
		if err != nil {
			return nil, nil, nil, err
		}
		zeros = func(li int, d, batch int) ([]*gotorch.Tensor[float32], error) {
			return []*gotorch.Tensor[float32]{hs[li][d], cs[li][d]}, nil
		}
	}
	out, hN, cN, err := runSeq(in, seq, batch, &l.rnnCommon, step, zeros, 2)
	if err != nil {
		return nil, nil, nil, err
	}
	if l.BatchFirst {
		if out, err = out.Transpose(0, 1); err != nil {
			return nil, nil, nil, err
		}
	}
	return out, hN, cN, nil
}

// GRU is the sequence GRU module (rnn.py:1199): returns (output, hN).
type GRU struct {
	rnnCommon
}

// NewGRU builds the sequence GRU (rnn.py:1199 signature order: input_size,
// hidden_size, num_layers, bias, batch_first, dropout, bidirectional).
// projSize must be 0 — torch rejects it for GRU (rnn.py:1352-1354).
func NewGRU(inputSize, hiddenSize, numLayers int, bias, batchFirst bool, dropout float64, bidirectional bool, projSize int) (*GRU, error) {
	if projSize != 0 {
		return nil, fmt.Errorf("nn: GRU: proj_size argument is only supported for LSTM, not RNN or GRU (rnn.py:1352-1354)")
	}
	c, err := newRNNCommon(inputSize, hiddenSize, numLayers, 3, bias, batchFirst, dropout, bidirectional, 0, "GRU")
	if err != nil {
		return nil, err
	}
	return &GRU{rnnCommon: *c}, nil
}

// Forward runs the recurrence; h0 may be nil or
// [numLayers*numDirections, batch, H]. x may also be a *PackedSequence
// (output then packs too, rnn.py:1466-1473).
func (g *GRU) Forward(x, h0 any) (*gotorch.Tensor[float32], *gotorch.Tensor[float32], error) {
	if ps, ok := x.(*PackedSequence); ok {
		out, hN, _, err := packedForward(ps, &g.rnnCommon, "GRU", h0Tensor(h0), nil, false)
		if err != nil {
			return nil, nil, err
		}
		return out.Data, hN, nil
	}
	ht := h0Tensor(h0)
	in, seq, batch, err := seqIO(g.inputSize(), g.hiddenSize(), g.BatchFirst, x.(*gotorch.Tensor[float32]), "GRU")
	if err != nil {
		return nil, nil, err
	}
	if err := g.checkSeqHidden(ht, batch, "GRU"); err != nil {
		return nil, nil, err
	}
	step := func(cell *rnnLayerCell, xt *gotorch.Tensor[float32], slots []*gotorch.Tensor[float32]) ([]*gotorch.Tensor[float32], *gotorch.Tensor[float32], error) {
		h, err := cell.gruStep(xt, slots[0])
		if err != nil {
			return nil, nil, err
		}
		return []*gotorch.Tensor[float32]{h}, h, nil
	}
	zeros := func(l, d, batch int) ([]*gotorch.Tensor[float32], error) {
		return []*gotorch.Tensor[float32]{rnnZero(g.projDim(), batch)}, nil
	}
	if ht != nil {
		slices, err := sliceDirRows(ht, g.numDirections(), g.NumLayers, batch, g.projDim())
		if err != nil {
			return nil, nil, err
		}
		zeros = func(l, d, batch int) ([]*gotorch.Tensor[float32], error) {
			return []*gotorch.Tensor[float32]{slices[l][d]}, nil
		}
	}
	out, hN, _, err := runSeq(in, seq, batch, &g.rnnCommon, step, zeros, 1)
	if err != nil {
		return nil, nil, err
	}
	if g.BatchFirst {
		if out, err = out.Transpose(0, 1); err != nil {
			return nil, nil, err
		}
	}
	return out, hN, nil
}

// shapeEq compares shape slices elementwise.
func shapeEq(a, b []int) bool {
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

// rnnZero builds a [batch,H] zero tensor.
func rnnZero(h, batch int) *gotorch.Tensor[float32] {
	z, _ := gotorch.Zeros[float32](batch, h)
	return z
}

// sliceDirRows slices a [D*numLayers, batch, H] hidden into
// [layer][direction] [batch,H] views (torch row order: forward layer before
// reverse within a layer, rnn.py:167-209 registration).
func sliceDirRows(h0 *gotorch.Tensor[float32], dir, numLayers, batch, h int) ([][]*gotorch.Tensor[float32], error) {
	rows := make([][]*gotorch.Tensor[float32], numLayers)
	for l := range numLayers {
		rows[l] = make([]*gotorch.Tensor[float32], dir)
		for d := range dir {
			r, err := h0.Narrow(0, l*dir+d, 1)
			if err != nil {
				return nil, err
			}
			if r, err = r.Squeeze(0); err != nil {
				return nil, err
			}
			rows[l][d] = r
		}
	}
	return rows, nil
}

// seqIO validates sequence input shapes: 3-D [seq,batch,in] with
// batch_first=false or [batch,seq,in] with batch_first=true
// (rnn.py:703-722, 728-731); returns the internal [seq,batch,in] view.
func seqIO(inputSize, hiddenSize int, batchFirst bool, x *gotorch.Tensor[float32], name string) (*gotorch.Tensor[float32], int, int, error) {
	s := x.Shape()
	if len(s) != 3 {
		return nil, 0, 0, fmt.Errorf("nn: %s: expected 3D input, got rank %d", name, len(s))
	}
	if s[2] != inputSize {
		return nil, 0, 0, fmt.Errorf("nn: %s: input.size(-1) must equal input_size %d, got %d", name, inputSize, s[2])
	}
	in := x
	seq, batch := s[0], s[1]
	if batchFirst {
		var err error
		if in, err = x.Transpose(0, 1); err != nil {
			return nil, 0, 0, err
		}
		seq, batch = s[1], s[0]
	}
	if seq == 0 {
		return nil, 0, 0, fmt.Errorf("nn: %s: expected sequence length > 0", name)
	}
	return in, seq, batch, nil
}

// packedForward runs the packed-input forward of one module type. It mirrors
// RNNBase.forward's PackedSequence branch (rnn.py:683-698 input split and hx
// permutation, :799-806 output re-wrap and hN restore): batchSizes drives the
// per-step active batch (rows past the current count are dropped, so tail
// padding never contributes — the whole point of the packed path), the layer
// chain and dropout match runSeq, and hN rows follow the SORTED order during
// the run then permute back to the original order with unsortedIndices
// (rnn.py:687-689, :806). Bidirectional runs torch's two reverse-ordered
// packed passes (forward_packed branch of RNN.cpp:860-872 / the reverse
// direction of _VF's packed kernels): both directions consume the same pack,
// the reverse cell walks the steps in reverse time order, and the per-step
// outputs concat along features (forward block first) before re-packing.
func packedForward(ps *PackedSequence, c *rnnCommon, kind string, hx, cx *gotorch.Tensor[float32], relu bool) (*PackedSequence, *gotorch.Tensor[float32], *gotorch.Tensor[float32], error) {
	h := hx
	if h != nil {
		// permute_hidden, rnn.py:687-689: hx rows follow sorted_indices.
		var err error
		if h, err = indexRows(h, ps.SortedIndices); err != nil {
			return nil, nil, nil, err
		}
	}
	var cc *gotorch.Tensor[float32]
	if cx != nil {
		var err error
		if cc, err = indexRows(cx, ps.SortedIndices); err != nil {
			return nil, nil, nil, err
		}
	}
	outData, hn, cn, err := runSeqPacked(ps, c, kind, h, cc, relu)
	if err != nil {
		return nil, nil, nil, err
	}
	// permute_hidden(hidden, unsorted_indices), rnn.py:806.
	if hn, err = indexRows(hn, ps.UnsortedIndices); err != nil {
		return nil, nil, nil, err
	}
	if cn != nil {
		if cn, err = indexRows(cn, ps.UnsortedIndices); err != nil {
			return nil, nil, nil, err
		}
	}
	out := &PackedSequence{Data: outData, SortedIndices: ps.SortedIndices,
		UnsortedIndices: ps.UnsortedIndices, BatchSizes: ps.BatchSizes}
	return out, hn, cn, nil
}

// indexRows gathers h0's [rows, batch, H] rows along dim 1 with idx.
func indexRows(t *gotorch.Tensor[float32], idx []int64) (*gotorch.Tensor[float32], error) {
	if idx == nil {
		return t, nil
	}
	it, err := gotorch.New(idx, len(idx))
	if err != nil {
		return nil, err
	}
	return t.IndexSelect(1, it)
}

// runSeqPacked executes the layer chain over the pack: every step narrows
// the active [bs_t, in] slice (lengths shrink by BatchSizes, rnn.py:688
// max_batch_size = batch_sizes[0] with rows dropped below bs_t per step).
// The forward direction walks steps 0..T-1; the bidirectional reverse cell
// (torch's packed reverse pass, RNN.cpp packed kernels) walks T-1..0 over the
// same pack — a sorted row's last reverse step is t=0, so the reverse final
// state is the full-batch state after the t=0 step, and the per-step reverse
// outputs concat onto the forward outputs along features (forward block
// first) in the same time-major layout. Returns (outputData [ΣT,F],
// hN [D*numLayers,batch,hFeat], cN or nil) in SORTED row order;
// packedForward restores the original order.
func runSeqPacked(ps *PackedSequence, c *rnnCommon, kind string, h0, c0 *gotorch.Tensor[float32], relu bool) (*gotorch.Tensor[float32], *gotorch.Tensor[float32], *gotorch.Tensor[float32], error) {
	in := ps.Data
	dir := c.numDirections()
	// Batch size is bs[0]; rows listed in unsortedIndices beyond it (length
	// 0 rows) never appear in a step but must exist in hN with their h0/c0.
	batch := int(ps.BatchSizes[0])
	for _, v := range ps.UnsortedIndices {
		if int(v)+1 > batch {
			batch = int(v) + 1
		}
	}
	if h0 != nil && len(h0.Shape()) == 3 && h0.Shape()[0] != dir*c.NumLayers {
		return nil, nil, nil, fmt.Errorf("nn: %s: expected hidden [%d,batch,%d] for packed input, got %v", kind, dir*c.NumLayers, batch, h0.Shape())
	}
	if c0 != nil && len(c0.Shape()) == 3 && c0.Shape()[0] != dir*c.NumLayers {
		return nil, nil, nil, fmt.Errorf("nn: %s: expected cell [%d,batch,%d] for packed input, got %v", kind, dir*c.NumLayers, batch, c0.Shape())
	}
	// hRow/cRow slice the initial states to the (layer, direction) row as
	// [batch, feat] 2-D views (nil stays nil — zeros are seeded per step).
	hRow := func(l, d int) (*gotorch.Tensor[float32], error) {
		if h0 == nil {
			return nil, nil
		}
		r, err := h0.Narrow(0, l*dir+d, 1)
		if err != nil {
			return nil, err
		}
		return r.Squeeze(0)
	}
	cRow := func(l, d int) (*gotorch.Tensor[float32], error) {
		if c0 == nil {
			return nil, nil
		}
		r, err := c0.Narrow(0, l*dir+d, 1)
		if err != nil {
			return nil, err
		}
		return r.Squeeze(0)
	}
	// per (layer, direction) final hidden rows, in registration order.
	finals := make([]*gotorch.Tensor[float32], len(c.cells))
	finalC := make([]*gotorch.Tensor[float32], len(c.cells))
	var lastOut *gotorch.Tensor[float32]
	var err error
	for l := range c.NumLayers {
		// outputs[ti] holds step ti's active-batch output slice (the reverse
		// direction writes into its own slice, then pairs concat on features).
		outputs := make([]*gotorch.Tensor[float32], len(ps.BatchSizes))
		var revOutputs []*gotorch.Tensor[float32]
		for d := range dir {
			if d == 1 {
				revOutputs = outputs
				outputs = make([]*gotorch.Tensor[float32], len(ps.BatchSizes))
			}
			h, herr := hRow(l, d)
			if herr != nil {
				return nil, nil, nil, herr
			}
			cc, cerr := cRow(l, d)
			if cerr != nil {
				return nil, nil, nil, cerr
			}
			cell := c.cell(l, d)
			// advanceState writes the step's [bs,feat] prefix back onto the
			// full-batch [batch,feat] state (inactive rows keep their last
			// active value — zero before the row's first active step, or the
			// h0/c0 row when one was provided; torch packed semantics, RNN.cpp
			// step loop over batch_sizes).
			advanceState := func(full, prefix *gotorch.Tensor[float32], feat int) (*gotorch.Tensor[float32], error) {
				if prefix.Shape()[0] == batch {
					return prefix, nil
				}
				suffix, serr := full.Narrow(0, prefix.Shape()[0], batch-prefix.Shape()[0])
				if serr != nil {
					return nil, serr
				}
				return gotorch.Cat([]*gotorch.Tensor[float32]{prefix, suffix}, 0)
			}
			// The forward direction walks ti = 0..T-1; the reverse direction
			// walks ti = T-1..0 (torch packed reverse pass).
			run := func(ti int) error {
				bs := int(ps.BatchSizes[ti])
				off := 0
				for s := range ti {
					off += int(ps.BatchSizes[s])
				}
				xt, xerr := in.Narrow(0, off, bs)
				if xerr != nil {
					return xerr
				}
				// Full-batch state, zero-seeded when no h0/c0 row applies.
				if h == nil {
					if h, err = rnnZeroErr(batch, cell.projDim()); err != nil {
						return err
					}
				}
				if kind == "LSTM" && cc == nil {
					if cc, err = rnnZeroErr(batch, cell.hiddenSize); err != nil {
						return err
					}
				}
				hh := sliceState(h, bs)
				var ch *gotorch.Tensor[float32]
				if kind == "LSTM" {
					ch = sliceState(cc, bs)
				}
				var out, cy *gotorch.Tensor[float32]
				switch kind {
				case "RNN":
					hh, err = cell.rnnStep(xt, hh, relu)
					out = hh
				case "GRU":
					hh, err = cell.gruStep(xt, hh)
					out = hh
				case "LSTM":
					hh, cy, err = cell.lstmStep(xt, hh, ch)
					out = hh
				}
				if err != nil {
					return err
				}
				if h, err = advanceState(h, hh, cell.projDim()); err != nil {
					return err
				}
				if cy != nil {
					if cc, err = advanceState(cc, cy, cell.hiddenSize); err != nil {
						return err
					}
				}
				outputs[ti] = out
				return nil
			}
			if d == 0 {
				for ti := range ps.BatchSizes {
					if terr := run(ti); terr != nil {
						return nil, nil, nil, terr
					}
				}
			} else {
				for ti := len(ps.BatchSizes) - 1; ti >= 0; ti-- {
					if terr := run(ti); terr != nil {
						return nil, nil, nil, terr
					}
				}
			}
			finals[l*dir+d] = h
			if kind == "LSTM" {
				finalC[l*dir+d] = cc
			}
		}
		if revOutputs != nil {
			// Bidirectional: concat [fwd, bwd] along features per step
			// (rnn.py:817-820 note / the packed kernels' output layout).
			for ti := range ps.BatchSizes {
				p, cerr := gotorch.Cat([]*gotorch.Tensor[float32]{revOutputs[ti], outputs[ti]}, -1)
				if cerr != nil {
					return nil, nil, nil, cerr
				}
				outputs[ti] = p
			}
		}
		if l < c.NumLayers-1 {
			if dp := c.cell(l, 0).dropout; dp != nil {
				var dpd *gotorch.Tensor[float32]
				if dpd, err = dp.Forward(catRows(outputs)); err != nil {
					return nil, nil, nil, err
				}
				outputs = splitRows(dpd, len(outputs))
			}
		}
		lastOut = catRows(outputs)
		in = lastOut
	}
	hN, err := gotorch.Stack(finals, 0)
	if err != nil {
		return nil, nil, nil, err
	}
	var cn *gotorch.Tensor[float32]
	if kind == "LSTM" {
		if cn, err = gotorch.Stack(finalC, 0); err != nil {
			return nil, nil, nil, err
		}
	}
	return lastOut, hN, cn, nil
}

// sliceState cuts the full-batch [batch,feat] state to this step's active
// [bs,feat] prefix (bs <= batch, batch_sizes are non-increasing).
func sliceState(s *gotorch.Tensor[float32], bs int) *gotorch.Tensor[float32] {
	if s == nil {
		return nil
	}
	if s.Shape()[0] == bs {
		return s
	}
	p, _ := s.Narrow(0, 0, bs)
	return p
}

// rnnZeroErr is rnnZero with error propagation.
func rnnZeroErr(batch, h int) (*gotorch.Tensor[float32], error) {
	return gotorch.Zeros[float32](batch, h)
}

// h0Tensor narrows an any h0 to the tensor form (nil stays nil).
func h0Tensor(h0 any) *gotorch.Tensor[float32] {
	t, _ := h0.(*gotorch.Tensor[float32])
	return t
}

// catRows stacks [F]-featured slices into [ΣT,F].
func catRows(parts []*gotorch.Tensor[float32]) *gotorch.Tensor[float32] {
	t, _ := gotorch.Cat(parts, 0)
	return t
}

// splitRows splits [ΣT,F] back into per-step [bs_t,F] slices.
func splitRows(t *gotorch.Tensor[float32], steps int) []*gotorch.Tensor[float32] {
	parts := make([]*gotorch.Tensor[float32], steps)
	off := 0
	for s := range steps {
		p, _ := t.Narrow(0, off, 1)
		parts[s] = p
		off++
	}
	return parts
}
