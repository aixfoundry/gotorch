package nn

import (
	"math"
	"testing"

	"github.com/aixfoundry/gotorch"
)

// RNN family tests. Hand-computed expectations use known weights (H=2, in=3)
// with the gate formulas from torch/nn/modules/rnn.py:1548 (RNNCell),
// rnn.py:1777-1782 + RNN.cpp:858-871 (GRUCell) and RNN.cpp:830-845 (LSTMCell,
// gate order i,f,g,o from RNN.cpp:834-838). FD follows the conv2d_test.go
// style: float32 central differences, eps=1e-2. Tolerance is 3e-3 relative —
// the 3-step recurrent chain has a higher float32 FD noise floor than the
// single-forward conv graph (measured ~1e-3 on near-zero grads; 5e-4 passes
// conv but sits below the floor here). Errors are pure noise: all analytic
// values track the numeric ones to ~1e-3 abs.

// setRows overwrites a [rows,cols] parameter row-major.
func setRows(t *testing.T, p *gotorch.Tensor[float32], rows [][]float32) {
	t.Helper()
	d := p.Data()
	k := 0
	for _, r := range rows {
		for _, v := range r {
			d[k] = v
			k++
		}
	}
}

// wantVec asserts out matches want elementwise.
func wantVec(t *testing.T, name string, out *gotorch.Tensor[float32], want []float32, tol float64) {
	t.Helper()
	d := out.Data()
	if len(d) != len(want) {
		t.Fatalf("%s: got %d elems, want %d", name, len(d), len(want))
	}
	for i := range want {
		if math.Abs(float64(d[i]-want[i])) > tol {
			t.Fatalf("%s[%d] = %v, want %v", name, i, d[i], want[i])
		}
	}
}

// TestRNNCellHand: x=[1,0,-1], h=[1,-1]; g0 = 1+0-1+0.5+2 = 2.5,
// g1 = 0+0+0-0.5-2+0.25 = -2.25; h' = tanh(g).
func TestRNNCellHand(t *testing.T) {
	c, err := NewRNNCell(3, 2, true, "tanh")
	if err != nil {
		t.Fatal(err)
	}
	setRows(t, c.weightIH, [][]float32{{1, 0, 1}, {0, 1, 0}})
	setRows(t, c.weightHH, [][]float32{{2, 0}, {0, 2}})
	c.biasIH.Data()[0], c.biasIH.Data()[1] = 0.5, -0.5
	c.biasHH.Data()[0], c.biasHH.Data()[1] = 0, 0.25
	x, _ := gotorch.New([]float32{1, 0, -1}, 3)
	h, _ := gotorch.New([]float32{1, -1}, 2)
	out, err := c.Forward(x, h)
	if err != nil {
		t.Fatal(err)
	}
	want := []float32{float32(math.Tanh(2.5)), float32(math.Tanh(-2.25))}
	wantVec(t, "rnn_cell", out, want, 1e-6)
}

// TestLSTMCellHandGateOrder: asymmetric weights lock the gate split order to
// i,f,g,o (RNN.cpp:834-838): rows [0..1]=i, [2..3]=f, [4..5]=g, [6..7]=o.
func TestLSTMCellHandGateOrder(t *testing.T) {
	c, err := NewLSTMCell(3, 2, true)
	if err != nil {
		t.Fatal(err)
	}
	setRows(t, c.weightIH, [][]float32{
		{1, 1, 0}, {0, 0, 1}, // i
		{2, 0, 0}, {0, 2, 0}, // f
		{1, 0, 2}, {0, 3, -1}, // g
		{0, 2, 1}, {1, 0, 2}, // o
	})
	setRows(t, c.weightHH, [][]float32{
		{2, 0}, {0, 1}, // i
		{2, 0}, {0, 1}, // f
		{1, 0}, {0, 1}, // g
		{2, 0}, {0, 2}, // o
	})
	c.biasIH.Data()[0], c.biasIH.Data()[1] = 1, -1
	c.biasIH.Data()[2], c.biasIH.Data()[3] = 1, -1
	c.biasIH.Data()[4], c.biasIH.Data()[5] = 0, 1
	c.biasIH.Data()[6], c.biasIH.Data()[7] = 0, 1
	copy(c.biasHH.Data(), []float32{0, 0, 0, 0, 0, 0, 0, 1})
	x, _ := gotorch.New([]float32{1, 2, -1}, 3)
	h, _ := gotorch.New([]float32{0.5, -2}, 2)
	cc, _ := gotorch.New([]float32{0.5, 2}, 2)
	hy, cy, err := c.Forward(x, h, cc)
	if err != nil {
		t.Fatal(err)
	}
	// Pre-activations from the weights above: i=sig(5), i2=sig(-4),
	// f=sig(3), f2=sig(2), g=tanh(-4.5)... computed externally (float64).
	wantCy := []float32{0.031982619, 1.480103146}
	wantHy := []float32{0.031396669, 0.042753823}
	wantVec(t, "lstm_cy", cy, wantCy, 1e-6)
	wantVec(t, "lstm_hy", hy, wantHy, 1e-6)
}

// TestGRUCellHand: x=[1,2,-1], h=[0.5,-2]; r=σ(gi_r+gh_r) etc., n uses
// r⊙gh_n, h' = (1−z)⊙n + z⊙h.
func TestGRUCellHand(t *testing.T) {
	c, err := NewGRUCell(3, 2, true)
	if err != nil {
		t.Fatal(err)
	}
	setRows(t, c.weightIH, [][]float32{
		{0, 1, 2}, {2, 0, 1}, // r
		{1, 0, -2}, {1, 2, 0}, // z
		{3, 0, 2}, {0, -1, 3}, // n
	})
	setRows(t, c.weightHH, [][]float32{
		{2, 0}, {0, -1}, // r
		{1, 1}, {0, 2}, // z
		{3, 0}, {0, -1}, // n
	})
	copy(c.biasIH.Data(), []float32{0.5, -1, 1, -1, 1, 0})
	copy(c.biasHH.Data(), []float32{0, 0.5, 0, -1, 1, 0.5})
	x, _ := gotorch.New([]float32{1, 2, -1}, 3)
	h, _ := gotorch.New([]float32{0.5, -2}, 2)
	out, err := c.Forward(x, h)
	if err != nil {
		t.Fatal(err)
	}
	// gate values from the weights above (float64 hand calc):
	// r=[sig(0.5+1.5), sig(-1+2)], z=[sig(1+1), sig(-1-4+2·(-1)... )] —
	// precomputed: r=[0.8176,0.9241], z=[0.9241,0.2689], n=[0.9994,-0.9908],
	// h'=[0.5379,-1.2622].
	want := []float32{0.537882491, -1.262230412}
	wantVec(t, "gru_cell", out, want, 1e-6)
}

// rnnFDCase drives a sequence module and returns loss = sum(output), used by
// checkFD for perturbation runs.
func rnnFDCase(t *testing.T, m interface {
	ForwardRNN(x, h0 *gotorch.Tensor[float32]) (*gotorch.Tensor[float32], error)
}, x, h0 *gotorch.Tensor[float32]) float32 {
	t.Helper()
	out, err := m.ForwardRNN(x, h0)
	if err != nil {
		t.Fatal(err)
	}
	s, err := out.Sum()
	if err != nil {
		t.Fatal(err)
	}
	v, _ := s.Item()
	return v
}

// fdCheckAll runs a floor-aware central-difference check over every leaf
// (x, h0 and all parameters). eps=1e-2, tolerance 3e-3 relative: the 3-step
// recurrent chain has a higher float32 FD noise floor than the single-pass
// conv graph (conv's 5e-4 sits below that floor here — measured ~1e-3 on
// small grads). Elements where both the analytic and numeric gradients are
// below floor (1e-5) are skipped: one ulp of f32 loss rounding (~5e-6 after
// the 2·eps division) is up to 100% relative error at that magnitude.
func fdCheckAll(t *testing.T, name string, lossFn func() float32, leaves map[string]*gotorch.Tensor[float32]) {
	t.Helper()
	const eps, tol, floor = 1e-2, 3e-3, 1e-5
	for lname, leaf := range leaves {
		g := leaf.Grad()
		if g == nil {
			t.Fatalf("%s: no analytic grad for %s", name, lname)
		}
		skip := make([]bool, len(leaf.Data()))
		fdCheckOne(t, name+"."+lname, leaf, g, skip, floor, eps, tol, lossFn)
	}
}

// fdCheckOne is checkFD's per-element loop with a near-zero noise floor:
// elements whose analytic and numeric gradients are both below floor are
// skipped (single-ulp f32 loss rounding, see fdCheckAll).
func fdCheckOne(t *testing.T, name string, leaf, grad *gotorch.Tensor[float32], skip []bool, floor, eps, tol float64, lossFn func() float32) {
	t.Helper()
	d := leaf.Data()
	g := grad.Data()
	for i := range d {
		if skip[i] {
			continue
		}
		saved := d[i]
		d[i] = saved + float32(eps)
		lp := float64(lossFn())
		d[i] = saved - float32(eps)
		lm := float64(lossFn())
		d[i] = saved
		num := (lp - lm) / (2 * eps)
		ana := float64(g[i])
		if math.Abs(num) < floor && math.Abs(ana) < floor {
			skip[i] = true
			continue
		}
		if denom := math.Max(math.Abs(num), math.Abs(ana)); denom > 1e-6 {
			if rel := math.Abs(num-ana) / denom; rel > tol {
				t.Fatalf("%s[%d]: analytic %v vs numeric %v (rel %v)", name, i, ana, num, rel)
			}
		} else if math.Abs(num-ana) > tol {
			t.Fatalf("%s[%d]: analytic %v vs numeric %v (abs)", name, i, ana, num)
		}
	}
}

// gradLeaves builds the leaf map after a backward pass; backward must run
// before checkFD reads Grad.
func runBackward(t *testing.T, out *gotorch.Tensor[float32]) {
	t.Helper()
	if err := out.Backward(nil); err != nil {
		t.Fatal(err)
	}
}

// TestRNNFD: 3 time steps × batch 2, loss = Σ output; FD over x, h0 and all
// four parameters.
func TestRNNFD(t *testing.T) {
	SetSeed(21)
	r, err := NewRNN(3, 2, 1, "tanh", true, false, false)
	if err != nil {
		t.Fatal(err)
	}
	x, h0 := rnnSeqInput(t, 3, 2, 3, false)
	lossFn := func() float32 { return rnnFDCase(t, fdSeq{r: r}, x, h0) }
	out, hN, err := r.Forward(x, h0)
	if err != nil {
		t.Fatal(err)
	}
	s, err := out.Sum()
	if err != nil {
		t.Fatal(err)
	}
	runBackward(t, s)
	if !equalShape(hN.Shape(), []int{2, 2}) {
		t.Fatalf("hN shape %v", hN.Shape())
	}
	fdCheckAll(t, "rnn", lossFn, map[string]*gotorch.Tensor[float32]{
		"x": x, "h0": h0,
		"weight_ih_l0": r.weightIH, "weight_hh_l0": r.weightHH,
		"bias_ih_l0": r.biasIH, "bias_hh_l0": r.biasHH,
	})
}

// TestLSTMFD: same shape, leaves are x, h0, c0 and the four parameters.
func TestLSTMFD(t *testing.T) {
	SetSeed(22)
	l, err := NewLSTM(3, 2, 1, true, false, false)
	if err != nil {
		t.Fatal(err)
	}
	x, h0 := rnnSeqInput(t, 3, 2, 3, false)
	c0, _ := gotorch.New([]float32{0.3, -0.4, -0.2, 0.6}, 2, 2)
	_ = c0.SetRequiresGrad(true)
	lossFn := func() float32 {
		out, _, _, err := l.Forward(x, h0, c0)
		if err != nil {
			t.Fatal(err)
		}
		s, err := out.Sum()
		if err != nil {
			t.Fatal(err)
		}
		v, _ := s.Item()
		return v
	}
	out, hN, cN, err := l.Forward(x, h0, c0)
	if err != nil {
		t.Fatal(err)
	}
	s, err := out.Sum()
	if err != nil {
		t.Fatal(err)
	}
	runBackward(t, s)
	if !equalShape(hN.Shape(), []int{2, 2}) || !equalShape(cN.Shape(), []int{2, 2}) {
		t.Fatalf("hN/cN shape %v/%v", hN.Shape(), cN.Shape())
	}
	fdCheckAll(t, "lstm", lossFn, map[string]*gotorch.Tensor[float32]{
		"x": x, "h0": h0, "c0": c0,
		"weight_ih_l0": l.weightIH, "weight_hh_l0": l.weightHH,
		"bias_ih_l0": l.biasIH, "bias_hh_l0": l.biasHH,
	})
}

// TestGRUFD: same shape, leaves are x, h0 and the four parameters.
func TestGRUFD(t *testing.T) {
	SetSeed(23)
	g, err := NewGRU(3, 2, 1, true, false, false)
	if err != nil {
		t.Fatal(err)
	}
	x, h0 := rnnSeqInput(t, 3, 2, 3, false)
	lossFn := func() float32 { return rnnFDCase(t, fdSeq{g: g}, x, h0) }
	out, _, err := g.Forward(x, h0)
	if err != nil {
		t.Fatal(err)
	}
	s, err := out.Sum()
	if err != nil {
		t.Fatal(err)
	}
	runBackward(t, s)
	fdCheckAll(t, "gru", lossFn, map[string]*gotorch.Tensor[float32]{
		"x": x, "h0": h0,
		"weight_ih_l0": g.weightIH, "weight_hh_l0": g.weightHH,
		"bias_ih_l0": g.biasIH, "bias_hh_l0": g.biasHH,
	})
}

// fdSeq adapts RNN/GRU to the common FD driver.
type fdSeq struct {
	r *RNN
	g *GRU
	l *LSTM
}

// ForwardRNN dispatches to the RNN or GRU sequence forward.
func (f fdSeq) ForwardRNN(x, h0 *gotorch.Tensor[float32]) (*gotorch.Tensor[float32], error) {
	if f.r != nil {
		out, _, err := f.r.Forward(x, h0)
		return out, err
	}
	out, _, err := f.g.Forward(x, h0)
	return out, err
}

// rnnSeqInput builds a deterministic probe input [seq,batch,in] (or
// [batch,seq,in] when batchFirst) and zero-init h0 with grad enabled.
func rnnSeqInput(t *testing.T, seq, batch, in int, batchFirst bool) (*gotorch.Tensor[float32], *gotorch.Tensor[float32]) {
	t.Helper()
	n := seq * batch * in
	d := make([]float32, n)
	for i := range d {
		d[i] = float32(math.Sin(float64(i+1))) * 0.5
	}
	var x *gotorch.Tensor[float32]
	var err error
	if batchFirst {
		x, err = gotorch.New(d, batch, seq, in)
	} else {
		x, err = gotorch.New(d, seq, batch, in)
	}
	if err != nil {
		t.Fatal(err)
	}
	if err := x.SetRequiresGrad(true); err != nil {
		t.Fatal(err)
	}
	h0, err := gotorch.New([]float32{0.1, -0.2, 0.3, -0.1}, batch, 2)
	if err != nil {
		t.Fatal(err)
	}
	if err := h0.SetRequiresGrad(true); err != nil {
		t.Fatal(err)
	}
	return x, h0
}

// TestRNNBatchFirstEquivalence: batch_first=false/true give transposed views
// of the same values.
func TestRNNBatchFirstEquivalence(t *testing.T) {
	SetSeed(24)
	r := makeRNNBF(t, "tanh")
	l := makeLSTMBF(t, false)
	g := makeGRUBF(t, false)
	seq, batch, in := 3, 2, 3
	xs, _ := rnnSeqInput(t, seq, batch, in, false)
	h0, _ := gotorch.New([]float32{0.1, -0.2, 0.3, -0.1}, batch, 2)
	// forward seq-major
	outS, _, err := r.Forward(xs, h0)
	if err != nil {
		t.Fatal(err)
	}
	// same weights, batch-first input is the transpose
	xb, err := xs.Transpose(0, 1)
	if err != nil {
		t.Fatal(err)
	}
	rb := makeRNNFirst(t, "tanh")
	copyParamsOf(t, rb, r)
	outB, _, err := rb.Forward(xb.Contiguous(), h0)
	if err != nil {
		t.Fatal(err)
	}
	outBt, err := outB.Transpose(0, 1)
	if err != nil {
		t.Fatal(err)
	}
	wantVec(t, "rnn_bf", outBt.Contiguous(), outS.Data(), 1e-6)

	outs, _, _, err := l.Forward(xs, nil, nil)
	if err != nil {
		t.Fatal(err)
	}
	lb := makeLSTMBF(t, true)
	copyParamsOf(t, lb, l)
	outb, _, _, err := lb.Forward(xb.Contiguous(), nil, nil)
	if err != nil {
		t.Fatal(err)
	}
	outbt, err := outb.Transpose(0, 1)
	if err != nil {
		t.Fatal(err)
	}
	wantVec(t, "lstm_bf", outbt.Contiguous(), outs.Data(), 1e-6)

	outgs, _, err := g.Forward(xs, h0)
	if err != nil {
		t.Fatal(err)
	}
	gb := makeGRUBF(t, true)
	copyParamsOf(t, gb, g)
	outgb, _, err := gb.Forward(xb.Contiguous(), h0)
	if err != nil {
		t.Fatal(err)
	}
	outgbt, err := outgb.Transpose(0, 1)
	if err != nil {
		t.Fatal(err)
	}
	wantVec(t, "gru_bf", outgbt.Contiguous(), outgs.Data(), 1e-6)
}

// makeRNNBF/makeLSTMBF/makeGRUBF build seq-major and batch-first pairs share
// the same seed so weights match before copyParams.
func makeRNNBF(t *testing.T, nonlin string) *RNN {
	t.Helper()
	SetSeed(77)
	r, err := NewRNN(3, 2, 1, nonlin, true, false, false)
	if err != nil {
		t.Fatal(err)
	}
	return r
}

func makeRNNFirst(t *testing.T, nonlin string) *RNN {
	t.Helper()
	SetSeed(77)
	r, err := NewRNN(3, 2, 1, nonlin, true, true, false)
	if err != nil {
		t.Fatal(err)
	}
	return r
}

func makeLSTMBF(t *testing.T, batchFirst bool) *LSTM {
	t.Helper()
	SetSeed(78)
	l, err := NewLSTM(3, 2, 1, true, batchFirst, false)
	if err != nil {
		t.Fatal(err)
	}
	return l
}

func makeGRUBF(t *testing.T, batchFirst bool) *GRU {
	t.Helper()
	SetSeed(79)
	g, err := NewGRU(3, 2, 1, true, batchFirst, false)
	if err != nil {
		t.Fatal(err)
	}
	return g
}

// copyParams copies parameter data from src names to dst (same names).
func copyParams(t *testing.T, dst, src *Module) {
	t.Helper()
	for name, sp := range src.params {
		dp := dst.params[name]
		if dp == nil {
			t.Fatalf("missing dst param %s", name)
		}
		copy(dp.Data(), sp.Data())
	}
}

func copyParamsOf(t *testing.T, dst, src interface{ modulePtr() *Module }) {
	copyParams(t, dst.modulePtr(), src.modulePtr())
}

// TestRNNHNMatchesLastOutput: hN equals output's last time step.
func TestRNNHNMatchesLastOutput(t *testing.T) {
	SetSeed(25)
	r, _ := NewRNN(3, 2, 1, "tanh", true, false, false)
	l, _ := NewLSTM(3, 2, 1, true, false, false)
	g, _ := NewGRU(3, 2, 1, true, false, false)
	x, h0 := rnnSeqInput(t, 3, 2, 3, false)
	c0, _ := gotorch.New([]float32{0.2, -0.3, 0.1, 0.4}, 2, 2)
	outR, hNR, err := r.Forward(x, h0)
	if err != nil {
		t.Fatal(err)
	}
	wantVec(t, "rnn_hN", hNR, outR.Data()[8:12], 1e-7)
	outL, hNL, _, err := l.Forward(x, h0, c0)
	_ = outL
	if err != nil {
		t.Fatal(err)
	}
	wantVec(t, "lstm_hN", hNL, outL.Data()[8:12], 1e-7)
	outG, hNG, err := g.Forward(x, h0)
	if err != nil {
		t.Fatal(err)
	}
	wantVec(t, "gru_hN", hNG, outG.Data()[8:12], 1e-7)
}

// TestRNNShapeSemantics checks output shapes for both conventions.
func TestRNNShapeSemantics(t *testing.T) {
	SetSeed(26)
	r, _ := NewRNN(3, 2, 1, "tanh", true, false, false)
	l, _ := NewLSTM(3, 2, 1, true, false, false)
	g, _ := NewGRU(3, 2, 1, true, false, false)
	x, h0 := rnnSeqInput(t, 3, 2, 3, false)
	outR, _, _ := r.Forward(x, h0)
	if !equalShape(outR.Shape(), []int{3, 2, 2}) {
		t.Fatalf("rnn out %v", outR.Shape())
	}
	outL, _, _, _ := l.Forward(x, nil, nil)
	if !equalShape(outL.Shape(), []int{3, 2, 2}) {
		t.Fatalf("lstm out %v", outL.Shape())
	}
	outG, _, _ := g.Forward(x, h0)
	if !equalShape(outG.Shape(), []int{3, 2, 2}) {
		t.Fatalf("gru out %v", outG.Shape())
	}
	rb, err := NewRNN(3, 2, 1, "tanh", true, true, false)
	if err != nil {
		t.Fatal(err)
	}
	xb, _ := rnnSeqInput(t, 3, 2, 3, true)
	outB, _, err := rb.Forward(xb, nil)
	if err != nil {
		t.Fatal(err)
	}
	if !equalShape(outB.Shape(), []int{2, 3, 2}) {
		t.Fatalf("rnn batch-first out %v", outB.Shape())
	}
}

// TestRNNErrorPaths: num_layers≠1, bidirectional, bad input ranks/sizes —
// errors, no panics.
func TestRNNErrorPaths(t *testing.T) {
	if _, err := NewRNN(3, 2, 2, "tanh", true, false, false); err == nil {
		t.Fatal("RNN num_layers=2 must error")
	}
	if _, err := NewLSTM(3, 2, 2, true, false, false); err == nil {
		t.Fatal("LSTM num_layers=2 must error")
	}
	if _, err := NewGRU(3, 2, 2, true, false, false); err == nil {
		t.Fatal("GRU num_layers=2 must error")
	}
	if _, err := NewRNN(3, 2, 1, "tanh", true, false, true); err == nil {
		t.Fatal("RNN bidirectional must error")
	}
	if _, err := NewLSTM(3, 2, 1, true, false, true); err == nil {
		t.Fatal("LSTM bidirectional must error")
	}
	if _, err := NewRNNCell(3, 2, true, "gelu"); err == nil {
		t.Fatal("RNNCell unknown nonlinearity must error")
	}
	r, _ := NewRNN(3, 2, 1, "tanh", true, false, false)
	bad, _ := gotorch.New(make([]float32, 2*3*5), 2, 3, 5) // in=5 ≠ 3
	if _, _, err := r.Forward(bad, nil); err == nil {
		t.Fatal("RNN input.size(-1) mismatch must error")
	}
	rank2, _ := gotorch.New(make([]float32, 3*3), 3, 3)
	if _, _, err := r.Forward(rank2, nil); err == nil {
		t.Fatal("RNN 2D input must error")
	}
	c, _ := NewRNNCell(3, 2, true, "tanh")
	badCell, _ := gotorch.New(make([]float32, 5), 5)
	if _, err := c.Forward(badCell, nil); err == nil {
		t.Fatal("RNNCell input_size mismatch must error")
	}
	badH, _ := gotorch.New(make([]float32, 4), 4)
	if _, err := c.Forward(badCell, badH); err == nil {
		t.Fatal("RNNCell hidden size mismatch must error")
	}
	l, _ := NewLSTM(3, 2, 1, true, false, false)
	ok, _ := gotorch.New(make([]float32, 4*3), 4, 3)
	hOnly, _ := gotorch.New(make([]float32, 4*2), 4, 2)
	if _, _, _, err := l.Forward(ok, hOnly, nil); err == nil {
		t.Fatal("LSTMCell hx without cx must error")
	}
	g, _ := NewGRU(3, 2, 1, true, false, false)
	badH0, _ := gotorch.New(make([]float32, 3*2), 3, 2) // batch 3 ≠ 2
	xok, _ := gotorch.New(make([]float32, 3*2*3), 3, 2, 3)
	if _, _, err := g.Forward(xok, badH0); err == nil {
		t.Fatal("GRU h0 batch mismatch must error")
	}
}

// silence unused warnings for the placeholder loop removed during review.
var _ = math.Abs
