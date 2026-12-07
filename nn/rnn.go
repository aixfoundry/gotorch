package nn

import (
	"fmt"
	"math"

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
// weight_ih [chunks*H, in], weight_hh [chunks*H, H], bias_ih/bias_hh
// [chunks*H]; chunks = 1 (RNN), 4 (LSTM), 3 (GRU) per rnn.py:1611/1731/1843.
// It carries no Module of its own — the owning type registers the parameters
// under its torch attribute names (cells: weight_ih; sequence layers:
// weight_ih_l0, rnn.py:204-209).
type rnnCellBase struct {
	inputSize, hiddenSize, numChunks int
	weightIH, weightHH               *gotorch.Tensor[float32]
	biasIH, biasHH                   *gotorch.Tensor[float32] // nil when bias=false
}

// newRNNCellBase creates and initializes the parameter tensors.
func newRNNCellBase(inputSize, hiddenSize, numChunks int, bias bool) (*rnnCellBase, error) {
	c := &rnnCellBase{inputSize: inputSize, hiddenSize: hiddenSize, numChunks: numChunks}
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
		{&c.weightHH, numChunks * hiddenSize, hiddenSize, false, "rnn weight_hh", true},
		{&c.biasIH, numChunks * hiddenSize, 0, true, "rnn bias_ih", bias},
		{&c.biasHH, numChunks * hiddenSize, 0, true, "rnn bias_hh", bias},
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
	return hy, cy, nil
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

// RNN is the sequence module (rnn.py:486): output[t] = h_t, h_t =
// tanh(x_t W_ihᵀ + b_ih + h_{t-1} W_hhᵀ + b_hh) (rnn.py:494). Input x is
// [seq, batch, in] — batch_first=false per torch default; with BatchFirst it
// is [batch, seq, in] and the output follows the same convention (hidden
// states never do, rnn.py:542-545). h0 is [batch, H], nil defaults to zero;
// returns (output [seq,batch,H] (or batch-first), hN).
type RNN struct {
	Module
	rnnCellBase
	NumLayers     int
	BatchFirst    bool
	Bidirectional bool
	nonlinearity  string
}

// NewRNN builds a 1-layer unidirectional RNN. numLayers≠1, bidirectional or a
// non-tanh/relu nonlinearity error (single-layer scope; upgrade path: stack
// layers by feeding output into the next cell).
func NewRNN(inputSize, hiddenSize, numLayers int, nonlinearity string, bias, batchFirst, bidirectional bool) (*RNN, error) {
	if numLayers != 1 {
		return nil, fmt.Errorf("nn: RNN: only num_layers=1 supported (multi-layer: stack cells manually), got %d", numLayers)
	}
	if bidirectional {
		return nil, fmt.Errorf("nn: RNN: bidirectional not supported (upgrade path: run the reversed sequence and concat)")
	}
	if nonlinearity == "" {
		nonlinearity = "tanh"
	}
	if nonlinearity != "tanh" && nonlinearity != "relu" {
		return nil, fmt.Errorf("nn: RNN: unknown nonlinearity %q (want tanh or relu)", nonlinearity)
	}
	base, err := newRNNCellBase(inputSize, hiddenSize, 1, bias)
	if err != nil {
		return nil, err
	}
	r := &RNN{rnnCellBase: *base, NumLayers: numLayers, BatchFirst: batchFirst,
		Bidirectional: bidirectional, nonlinearity: nonlinearity}
	if err := base.registerInto(&r.Module, "_l0"); err != nil {
		return nil, err
	}
	return r, nil
}

// Nonlinearity reports the activation ("tanh" or "relu").
func (r *RNN) Nonlinearity() string { return r.nonlinearity }

// Forward runs the recurrence over time (rnn.py:676-736 shape handling). Each
// step builds its graph slice; outputs are Stacked along dim 0.
func (r *RNN) Forward(x, h0 *gotorch.Tensor[float32]) (*gotorch.Tensor[float32], *gotorch.Tensor[float32], error) {
	in, seq, batch, err := seqIO(r.inputSize, r.hiddenSize, r.BatchFirst, x, "RNN")
	if err != nil {
		return nil, nil, err
	}
	h, err := seqHidden(r.hiddenSize, batch, h0, "RNN")
	if err != nil {
		return nil, nil, err
	}
	outs := make([]*gotorch.Tensor[float32], 0, seq)
	relu := r.nonlinearity == "relu"
	for t := range seq {
		xt, err := in.Narrow(0, t, 1)
		if err != nil {
			return nil, nil, err
		}
		xt, err = xt.Squeeze(0)
		if err != nil {
			return nil, nil, err
		}
		h, err = r.rnnStep(xt, h, relu)
		if err != nil {
			return nil, nil, err
		}
		outs = append(outs, h)
	}
	out, err := gotorch.Stack(outs, 0)
	if err != nil {
		return nil, nil, err
	}
	if r.BatchFirst {
		if out, err = out.Transpose(0, 1); err != nil {
			return nil, nil, err
		}
	}
	return out, h, nil
}

// LSTM is the sequence LSTM module (rnn.py:1008): returns (output, hN, cN).
type LSTM struct {
	Module
	rnnCellBase
	NumLayers     int
	BatchFirst    bool
	Bidirectional bool
}

// NewLSTM builds a 1-layer unidirectional LSTM (see NewRNN for scope).
func NewLSTM(inputSize, hiddenSize, numLayers int, bias, batchFirst, bidirectional bool) (*LSTM, error) {
	if numLayers != 1 {
		return nil, fmt.Errorf("nn: LSTM: only num_layers=1 supported (multi-layer: stack cells manually), got %d", numLayers)
	}
	if bidirectional {
		return nil, fmt.Errorf("nn: LSTM: bidirectional not supported (upgrade path: run the reversed sequence and concat)")
	}
	base, err := newRNNCellBase(inputSize, hiddenSize, 4, bias)
	if err != nil {
		return nil, err
	}
	l := &LSTM{rnnCellBase: *base, NumLayers: numLayers, BatchFirst: batchFirst, Bidirectional: bidirectional}
	if err := base.registerInto(&l.Module, "_l0"); err != nil {
		return nil, err
	}
	return l, nil
}

// Forward runs the recurrence; h0/c0 are [batch,H] (nil defaults to zero).
func (l *LSTM) Forward(x, h0, c0 *gotorch.Tensor[float32]) (*gotorch.Tensor[float32], *gotorch.Tensor[float32], *gotorch.Tensor[float32], error) {
	if (h0 == nil) != (c0 == nil) {
		return nil, nil, nil, fmt.Errorf("nn: LSTM: h0 and c0 must both be nil or both provided")
	}
	in, seq, batch, err := seqIO(l.inputSize, l.hiddenSize, l.BatchFirst, x, "LSTM")
	if err != nil {
		return nil, nil, nil, err
	}
	h, err := seqHidden(l.hiddenSize, batch, h0, "LSTM")
	if err != nil {
		return nil, nil, nil, err
	}
	c, err := seqHidden(l.hiddenSize, batch, c0, "LSTM")
	if err != nil {
		return nil, nil, nil, err
	}
	outs := make([]*gotorch.Tensor[float32], 0, seq)
	for t := range seq {
		xt, err := in.Narrow(0, t, 1)
		if err != nil {
			return nil, nil, nil, err
		}
		xt, err = xt.Squeeze(0)
		if err != nil {
			return nil, nil, nil, err
		}
		h, c, err = l.lstmStep(xt, h, c)
		if err != nil {
			return nil, nil, nil, err
		}
		outs = append(outs, h)
	}
	out, err := gotorch.Stack(outs, 0)
	if err != nil {
		return nil, nil, nil, err
	}
	if l.BatchFirst {
		if out, err = out.Transpose(0, 1); err != nil {
			return nil, nil, nil, err
		}
	}
	return out, h, c, nil
}

// GRU is the sequence GRU module (rnn.py:1363 area): returns (output, hN).
type GRU struct {
	Module
	rnnCellBase
	NumLayers     int
	BatchFirst    bool
	Bidirectional bool
}

// NewGRU builds a 1-layer unidirectional GRU (see NewRNN for scope).
func NewGRU(inputSize, hiddenSize, numLayers int, bias, batchFirst, bidirectional bool) (*GRU, error) {
	if numLayers != 1 {
		return nil, fmt.Errorf("nn: GRU: only num_layers=1 supported (multi-layer: stack cells manually), got %d", numLayers)
	}
	if bidirectional {
		return nil, fmt.Errorf("nn: GRU: bidirectional not supported (upgrade path: run the reversed sequence and concat)")
	}
	base, err := newRNNCellBase(inputSize, hiddenSize, 3, bias)
	if err != nil {
		return nil, err
	}
	g := &GRU{rnnCellBase: *base, NumLayers: numLayers, BatchFirst: batchFirst, Bidirectional: bidirectional}
	if err := base.registerInto(&g.Module, "_l0"); err != nil {
		return nil, err
	}
	return g, nil
}

// Forward runs the recurrence.
func (g *GRU) Forward(x, h0 *gotorch.Tensor[float32]) (*gotorch.Tensor[float32], *gotorch.Tensor[float32], error) {
	in, seq, batch, err := seqIO(g.inputSize, g.hiddenSize, g.BatchFirst, x, "GRU")
	if err != nil {
		return nil, nil, err
	}
	h, err := seqHidden(g.hiddenSize, batch, h0, "GRU")
	if err != nil {
		return nil, nil, err
	}
	outs := make([]*gotorch.Tensor[float32], 0, seq)
	for t := range seq {
		xt, err := in.Narrow(0, t, 1)
		if err != nil {
			return nil, nil, err
		}
		xt, err = xt.Squeeze(0)
		if err != nil {
			return nil, nil, err
		}
		h, err = g.gruStep(xt, h)
		if err != nil {
			return nil, nil, err
		}
		outs = append(outs, h)
	}
	out, err := gotorch.Stack(outs, 0)
	if err != nil {
		return nil, nil, err
	}
	if g.BatchFirst {
		if out, err = out.Transpose(0, 1); err != nil {
			return nil, nil, err
		}
	}
	return out, h, nil
}

// seqIO validates sequence input shapes: 3-D [seq,batch,in] with
// batch_first=false or [batch,seq,in] with batch_first=true
// (rnn.py:703-722, 728-331); returns the internal [seq,batch,in] view.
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

// seqHidden validates/defaults the initial hidden state [batch, H]
// (check_hidden_size, rnn.py:355-362).
func seqHidden(hiddenSize, batch int, h0 *gotorch.Tensor[float32], name string) (*gotorch.Tensor[float32], error) {
	if h0 == nil {
		return gotorch.Zeros[float32](batch, hiddenSize)
	}
	s := h0.Shape()
	if len(s) != 2 || s[0] != batch || s[1] != hiddenSize {
		return nil, fmt.Errorf("nn: %s: expected hidden [batch,%d] = [%d,%d], got %v", name, hiddenSize, batch, hiddenSize, s)
	}
	return h0, nil
}
