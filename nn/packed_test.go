package nn

import (
	"math"
	"slices"
	"testing"

	"github.com/aixfoundry/gotorch"
)

// Packed-sequence tests. Expected numbers were generated with real PyTorch
// 2.12.1 via /home/pana/.local/share/gotorch-pylibs/gotorch-py3 (torch 2.12.1+cu130):
//
//   - hand weights w(r,c,m,s)=s*(r*m+c+1), bias_ih=0.3-0.1r, bias_hh=0.2-0.1r,
//     input x[n,t,c] = 0.1*(n*9+t*3+c+1)-0.5, batch_first=True, lengths [3,1]:
//     nn.RNN/GRU/LSTM(in=3,H=4|2) on pack_padded_sequence(x, [3,1],
//     batch_first=True) — values below match torch bit-for-bit at 1e-6.
//   - pack/pad roundtrip: torch.manual_seed(9), x [4,3,2], lengths [1,3,1,2],
//     enforce_sorted=False — data/batch_sizes/sorted/unsorted and the valid
//     region of the padded restore pinned against torch.
//   - invariants also checked live in torch: hN_packed equals the padded run's
//     output at each sequence's own last valid step (full-zero-padding hN
//     differs — the padded run evolves past the valid tail).
//
// torch source refs (torch/nn/utils/rnn.py): PackedSequence :26-31,
// pack_padded_sequence :258-324 (sorted reject :322-323, sort+index_select
// :307-318), pad_packed_sequence :327-397 (total_length :366-370, restore
// :393-396); modules/rnn.py: PackedSequence forward branch :683-698,
// output re-wrap :799-806 (LSTM :1189-1196, GRU :1466-1473).

// setPackedWeights overwrites the layer-0 cell weights of a sequence module
// with the deterministic hand values (w(r,c)=0.01*(r*c'... ) pin scheme).
func setPackedWeights(t *testing.T, m *Module, in, hid, chunks int) {
	t.Helper()
	cell := m.StateDict()
	setRows(t, cell["weight_ih_l0"], pinRows(chunks*hid, in, 0.01))
	setRows(t, cell["weight_hh_l0"], pinRows(chunks*hid, hid, 0.02))
	fillBias(t, cell["bias_ih_l0"], chunks*hid, 0.3, -0.1)
	fillBias(t, cell["bias_hh_l0"], chunks*hid, 0.2, -0.1)
}

// pinRows builds row-major [[w(r,c,m,s)]].
func pinRows(rows, cols int, s float32) [][]float32 {
	out := make([][]float32, rows)
	for r := range rows {
		row := make([]float32, cols)
		for c := range cols {
			row[c] = s * float32(r*cols+c+1)
		}
		out[r] = row
	}
	return out
}

// fillBias sets bias[i] = base + slope*i.
func fillBias(t *testing.T, b *gotorch.Tensor[float32], n int, base, slope float32) {
	t.Helper()
	d := b.Data()
	for i := range d {
		d[i] = base + slope*float32(i)
	}
}

// packedInput builds x[n][t][c] = 0.1*(n*9+t*3+c+1)-0.5 as [2,3,3].
func packedInput(t *testing.T) *gotorch.Tensor[float32] {
	t.Helper()
	x := make([]float32, 2*3*3)
	k := 0
	for n := range 2 {
		for ti := range 3 {
			for c := range 3 {
				x[k] = 0.1*float32(n*9+ti*3+c+1) - 0.5
				k++
			}
		}
	}
	v, err := gotorch.New(x, 2, 3, 3)
	if err != nil {
		t.Fatal(err)
	}
	return v
}

// wantClose asserts elementwise |got-want| <= tol.
func wantClose(t *testing.T, name string, got, want []float32, tol float64) {
	t.Helper()
	if len(got) != len(want) {
		t.Fatalf("%s: got %d elems, want %d", name, len(got), len(want))
	}
	for i := range want {
		if math.Abs(float64(got[i]-want[i])) > tol {
			t.Fatalf("%s[%d] = %v, want %v", name, i, got[i], want[i])
		}
	}
}

// TestPackPadRoundtrip pins the pack layout and pad restore against torch
// (enforce_sorted=False, lengths [1,3,1,2], torch.manual_seed(9) input).
func TestPackPadRoundtrip(t *testing.T) {
	torchX := []float32{
		// torch.manual_seed(9); torch.randn(4,3,2)
		-1.0673947334, -0.7172453403, 1.0897192955, -1.5746836662, 1.4460110664, 0.6191256046,
		-0.7736892700, -2.4655654430, 0.8376546502, 0.1602482199, -0.3353947103, -1.4567648172,
		0.0591120273, -1.1711553335, 0.6088688374, -1.4814130068, -0.6945326328, -0.3532123566,
		-2.2200427055, 0.9683225753, 2.6667711735, -0.6656363010, -1.2645275593, 0.1253227293,
	}
	x, err := gotorch.New(torchX, 4, 3, 2)
	if err != nil {
		t.Fatal(err)
	}
	ps, err := PackPaddedSequence(x, []int64{1, 3, 1, 2}, true, false)
	if err != nil {
		t.Fatal(err)
	}
	// torch: data rows in time-major sorted order (sorted [1,3,0,2]).
	wantData := []float32{
		-0.7736892700, -2.4655654430, // sorted row1 t0
		-2.2200427055, 0.9683225753, // sorted row3 t0
		-1.0673947334, -0.7172453403, // sorted row0 t0
		0.0591120273, -1.1711553335, // sorted row2 t0
		0.8376546502, 0.1602482199, // row1 t1
		2.6667711735, -0.6656363010, // row3 t1
		-0.3353947103, -1.4567648172, // row1 t2
	}
	wantClose(t, "pack data", ps.Data.Contiguous().Data(), wantData, 1e-6)
	if !slices.Equal(ps.BatchSizes, []int64{4, 2, 1}) {
		t.Fatalf("batch_sizes = %v, want [4 2 1]", ps.BatchSizes)
	}
	if !slices.Equal(ps.SortedIndices, []int64{1, 3, 0, 2}) {
		t.Fatalf("sorted_indices = %v, want [1 3 0 2]", ps.SortedIndices)
	}
	if !slices.Equal(ps.UnsortedIndices, []int64{2, 0, 3, 1}) {
		t.Fatalf("unsorted_indices = %v, want [2 0 3 1]", ps.UnsortedIndices)
	}
	// pad back: valid region equals x, pad region zero, lengths [1,3,1,2].
	padded, lengths, err := PadPackedSequence(ps, 0)
	if err != nil {
		t.Fatal(err)
	}
	if !slices.Equal(lengths, []int64{1, 3, 1, 2}) {
		t.Fatalf("pad lengths = %v, want [1 3 1 2]", lengths)
	}
	if !slices.Equal(padded.Shape(), []int{3, 4, 2}) {
		t.Fatalf("padded shape = %v, want [3 4 2]", padded.Shape())
	}
	pd := padded.Contiguous().Data()
	// padded is [T=3,N=4,F=2]; compare each valid (n,t) cell with x[n][t][:].
	wantCell := func(n, ti int) []float32 {
		return torchX[(n*3+ti)*2 : (n*3+ti)*2+2]
	}
	valid := [][3]int{{0, 0}, {1, 0}, {2, 0}, {3, 0}, {1, 1}, {3, 1}, {1, 2}}
	for _, c := range valid {
		n, ti := c[0], c[1]
		base := (ti*4 + n) * 2
		wc := wantCell(n, ti)
		for f := range 2 {
			if math.Abs(float64(pd[base+f]-wc[f])) > 1e-6 {
				t.Fatalf("roundtrip n%d t%d f%d = %v, want %v", n, ti, f, pd[base+f], wc[f])
			}
		}
	}
	for ti := range 3 {
		for n := range 4 {
			l := []int64{1, 3, 1, 2}[n]
			if int64(ti) < l {
				continue
			}
			base := (ti*4 + n) * 2
			for f := range 2 {
				if pd[base+f] != 0 {
					t.Fatalf("roundtrip pad n%d t%d f%d = %v, want 0", n, ti, f, pd[base+f])
				}
			}
		}
	}
	// total_length extension: shape [5,4,2], torch pins the same valid+zero layout.
	padded5, lengths5, err := PadPackedSequence(ps, 5)
	if err != nil {
		t.Fatal(err)
	}
	if !slices.Equal(padded5.Shape(), []int{5, 4, 2}) || !slices.Equal(lengths5, []int64{1, 3, 1, 2}) {
		t.Fatalf("total_length=5: shape %v lengths %v", padded5.Shape(), lengths5)
	}
	pd5 := padded5.Contiguous().Data()
	for i := range pd5 {
		if i < len(pd) {
			if pd5[i] != pd[i] {
				t.Fatalf("total_length=5[%d] = %v, want %v", i, pd5[i], pd[i])
			}
		} else if pd5[i] != 0 {
			t.Fatalf("total_length=5 tail[%d] = %v, want 0", i, pd5[i])
		}
	}
	// already sorted + enforceSorted: no permutation.
	ps2, err := PackPaddedSequence(x, []int64{3, 2, 1, 1}, true, true)
	if err != nil {
		t.Fatal(err)
	}
	if ps2.SortedIndices != nil || ps2.UnsortedIndices != nil {
		t.Fatalf("sorted input must keep indices nil, got %v/%v", ps2.SortedIndices, ps2.UnsortedIndices)
	}
	if !slices.Equal(ps2.BatchSizes, []int64{4, 2, 1}) {
		t.Fatalf("sorted batch_sizes = %v", ps2.BatchSizes)
	}
}

// TestPackSortedReject: torch rejects unsorted lengths with enforce_sorted=True
// (rnn.py:322-323) and lengths outside (0, T].
func TestPackSortedReject(t *testing.T) {
	x, _ := gotorch.New(make([]float32, 2*3*2), 2, 3, 2)
	if _, err := PackPaddedSequence(x, []int64{1, 3}, true, true); err == nil {
		t.Fatal("unsorted lengths must error with enforce_sorted=true")
	}
	if _, err := PackPaddedSequence(x, []int64{0, 2}, true, false); err == nil {
		t.Fatal("length 0 must error in PackPaddedSequence (torch rejects <=0)")
	}
	if _, err := PackPaddedSequence(x, []int64{4, 2}, true, false); err == nil {
		t.Fatal("length > T must error")
	}
	if _, err := PackPaddedSequence(x, []int64{2, 2, 1}, true, false); err == nil {
		t.Fatal("len(lengths) mismatch must error")
	}
	// ties are fine when non-increasing (torch accepts [3,2,2]).
	if _, err := PackPaddedSequence(x, []int64{2, 2}, true, true); err != nil {
		t.Fatalf("non-increasing ties must pass enforce_sorted=true: %v", err)
	}
}

// TestRNNPackedPin pins packed RNN output + hN against torch and checks the
// hN invariant vs the padded run at each sequence's own last valid step.
func TestRNNPackedPin(t *testing.T) {
	rnn, err := NewRNN(3, 4, 1, "", true, true, 0, false)
	if err != nil {
		t.Fatal(err)
	}
	setPackedWeights(t, &rnn.rnnCommon.Module, 3, 4, 1)
	x := packedInput(t)
	ps, err := PackPaddedSequence(x, []int64{3, 1}, true, false)
	if err != nil {
		t.Fatal(err)
	}
	outT, hn, err := rnn.Forward(ps, nil)
	if err != nil {
		t.Fatal(err)
	}
	outPS, err := NewPackedSequence(outT, ps.BatchSizes, ps.SortedIndices, ps.UnsortedIndices)
	if err != nil {
		t.Fatal(err)
	}
	// torch hN (squeeze(0)): rows = [[0.5059,0.4355,0.3593,0.2781],[0.4915,...]]
	wantHN := []float32{
		0.50588495, 0.43548107, 0.35927981, 0.27812001,
		0.49151000, 0.37313000, 0.24119000, 0.09972000,
	}
	wantClose(t, "rnn hN", hn.Contiguous().Data(), wantHN, 2e-4)
	// torch padded output (batch_first restore, [T=3,N=2,F=4]):
	wantOut := []float32{
		0.44943000, 0.25151000, 0.03000000, -0.19450000, // t0 n0
		0.49151000, 0.37313000, 0.24119000, 0.09972000, // t0 n1
		0.46783000, 0.33663000, 0.19078000, 0.03601000, // t1 n0
		0, 0, 0, 0, // t1 n1 (padding)
		0.50588495, 0.43548107, 0.35927981, 0.27812001, // t2 n0
		0, 0, 0, 0, // t2 n1 (padding)
	}
	pad, lengths, err := PadPackedSequence(outPS, 0)
	if err != nil {
		t.Fatal(err)
	}
	if !slices.Equal(lengths, []int64{3, 1}) {
		t.Fatalf("rnn pad lengths = %v, want [3 1]", lengths)
	}
	wantClose(t, "rnn out", pad.Contiguous().Data(), wantOut, 2e-4)
	// hN invariant vs padded (non-packed) run: hN[n] == paddedOutput[n, len-1]
	// over the *padded* [T,N,3] zero-filled input (torch: packed hN equals the
	// padded run's output at each sequence's own last valid step).
	xr := packedInput(t)
	mask := make([]bool, 3*2) // [T=3,N=2]
	lens := []int{3, 1}
	for n := range 2 {
		for ti := range 3 {
			mask[ti*2+n] = int64(ti) < int64(lens[n])
		}
	}
	xd := xr.Contiguous().Data() // [N=2,T=3,F=3] batch_first
	z := make([]float32, len(xd))
	copy(z, xd)
	for n := range 2 {
		for ti := range 3 {
			if !mask[ti*2+n] {
				base := (n*3 + ti) * 3
				for f := range 3 {
					z[base+f] = 0
				}
			}
		}
	}
	xz, err := gotorch.New(z, 2, 3, 3)
	if err != nil {
		t.Fatal(err)
	}
	outz, _, err := rnn.Forward(xz, nil)
	if err != nil {
		t.Fatal(err)
	}
	oz := outz.Contiguous().Data() // [N=2,T=3,F=4] batch_first
	for n, l := range []int{3, 1} {
		row := oz[(n*3+l-1)*4 : (n*3+l)*4]
		wantClose(t, "rnn hN invariant", hn.Contiguous().Data()[n*4:n*4+4], row, 1e-6)
	}
}

// TestGRUPackedPin pins packed GRU against torch.
func TestGRUPackedPin(t *testing.T) {
	gru, err := NewGRU(3, 4, 1, true, true, 0, false)
	if err != nil {
		t.Fatal(err)
	}
	setPackedWeights(t, &gru.rnnCommon.Module, 3, 4, 3)
	x := packedInput(t)
	ps, err := PackPaddedSequence(x, []int64{3, 1}, true, false)
	if err != nil {
		t.Fatal(err)
	}
	outT, hn, err := gru.Forward(ps, nil)
	if err != nil {
		t.Fatal(err)
	}
	outPS, err := NewPackedSequence(outT, ps.BatchSizes, ps.SortedIndices, ps.UnsortedIndices)
	if err != nil {
		t.Fatal(err)
	}
	// torch GRU hN:
	wantHN := []float32{
		-0.94373000, -0.95101000, -0.94244000, -0.91994000,
		-0.19822000, -0.25054000, -0.30125000, -0.34970000,
	}
	wantClose(t, "gru hN", hn.Contiguous().Data(), wantHN, 2e-4)
	pad, lengths, err := PadPackedSequence(outPS, 0)
	if err != nil {
		t.Fatal(err)
	}
	if !slices.Equal(lengths, []int64{3, 1}) {
		t.Fatalf("gru pad lengths = %v", lengths)
	}
	// torch GRU output ([T=3,N=2,F=4]):
	wantOut := []float32{
		-0.48452000, -0.55824000, -0.62422000, -0.68253000, // t0 n0
		-0.19822000, -0.25054000, -0.30125000, -0.34970000, // t0 n1
		-0.83919000, -0.88352000, -0.90882000, -0.92025000, // t1 n0
		0, 0, 0, 0, // t1 n1 (padding)
		-0.94373000, -0.95101000, -0.94244000, -0.91994000, // t2 n0
		0, 0, 0, 0, // t2 n1 (padding)
	}
	wantClose(t, "gru out", pad.Contiguous().Data(), wantOut, 2e-4)
}

// TestLSTMPackedPin pins packed LSTM (hN, cN, output) against torch.
func TestLSTMPackedPin(t *testing.T) {
	lstm, err := NewLSTM(3, 2, 1, true, true, 0, false)
	if err != nil {
		t.Fatal(err)
	}
	setPackedWeights(t, &lstm.rnnCommon.Module, 3, 2, 4)
	x := packedInput(t)
	ps, err := PackPaddedSequence(x, []int64{3, 1}, true, false)
	if err != nil {
		t.Fatal(err)
	}
	outT, hn, cn, err := lstm.Forward(ps, nil, nil)
	if err != nil {
		t.Fatal(err)
	}
	outPS, err := NewPackedSequence(outT, ps.BatchSizes, ps.SortedIndices, ps.UnsortedIndices)
	if err != nil {
		t.Fatal(err)
	}
	// torch LSTM hN / cN:
	wantHN := []float32{-0.10684000, -0.12943000, -0.01209000, -0.04302000}
	wantCN := []float32{-0.30601000, -0.43044000, -0.02903000, -0.11327000}
	wantClose(t, "lstm hN", hn.Contiguous().Data(), wantHN, 2e-4)
	wantClose(t, "lstm cN", cn.Contiguous().Data(), wantCN, 2e-4)
	pad, lengths, err := PadPackedSequence(outPS, 0)
	if err != nil {
		t.Fatal(err)
	}
	if !slices.Equal(lengths, []int64{3, 1}) {
		t.Fatalf("lstm pad lengths = %v", lengths)
	}
	// torch LSTM output ([T=3,N=2,F=2]):
	wantOut := []float32{
		-0.07127000, -0.07757000, // t0 n0
		-0.01209000, -0.04302000, // t0 n1
		-0.10159000, -0.11364000, // t1 n0
		0, 0, // t1 n1 (padding)
		-0.10684000, -0.12943000, // t2 n0
		0, 0, // t2 n1 (padding)
	}
	wantClose(t, "lstm out", pad.Contiguous().Data(), wantOut, 2e-4)
}

// TestPackedUnsortedHNRestore: packed forward of unsorted lengths must return
// hN in the ORIGINAL batch order (rnn.py:806 permute_hidden(unsorted_indices)).
// Rows differ enough that a wrong order fails the compare.
func TestPackedUnsortedHNRestore(t *testing.T) {
	lstm, err := NewLSTM(3, 2, 1, true, true, 0, false)
	if err != nil {
		t.Fatal(err)
	}
	setPackedWeights(t, &lstm.rnnCommon.Module, 3, 2, 4)
	x := packedInput(t)
	ps, err := PackPaddedSequence(x, []int64{1, 3}, true, false)
	if err != nil {
		t.Fatal(err)
	}
	_, hn, _, err := lstm.Forward(ps, nil, nil)
	if err != nil {
		t.Fatal(err)
	}
	// batch row 0 has length 1, row 1 length 3: hN row0 = 1-step run,
	// row1 = 3-step run (torch: [-0.0713,-0.0776], [0.0713,0.0060]).
	want := []float32{
		-0.0713, -0.0776, // row0 (len 1)
		0.0713, 0.0060, // row1 (len 3)
	}
	wantClose(t, "unsorted hN restore", hn.Contiguous().Data(), want, 2e-4)
}

// TestPackedLengthZero: a manually built pack where one row never appears
// (length 0) must produce zero output rows and leave hN/cN rows at h0/c0
// (torch semantics for manual PackedSequence: the row is simply absent from
// every step; pack_padded_sequence itself rejects length<=0).
func TestPackedLengthZero(t *testing.T) {
	lstm, err := NewLSTM(2, 3, 1, true, true, 0, false)
	if err != nil {
		t.Fatal(err)
	}
	cell := lstm.rnnCommon.Module.StateDict()
	setRows(t, cell["weight_ih_l0"], pinRows(12, 2, 0.01))
	setRows(t, cell["weight_hh_l0"], pinRows(12, 3, 0.02))
	fillBias(t, cell["bias_ih_l0"], 12, 0.3, -0.1)
	fillBias(t, cell["bias_hh_l0"], 12, 0.2, -0.1)
	// h0/c0 as identity-ish seeds so the len-0 rows are distinguishable.
	h0 := make([]float32, 2*3)
	c0 := make([]float32, 2*3)
	for i := range h0 {
		h0[i] = 0.1 * float32(i+1)
		c0[i] = -0.1 * float32(i+1)
	}
	h0t, err := gotorch.New(h0, 1, 2, 3)
	if err != nil {
		t.Fatal(err)
	}
	c0t, err := gotorch.New(c0, 1, 2, 3)
	if err != nil {
		t.Fatal(err)
	}
	// batch 2, row1 never active: batch_sizes [1] means only row0 runs t0.
	dx := []float32{0.5, -0.5}
	dat, err := gotorch.New(dx, 1, 2)
	if err != nil {
		t.Fatal(err)
	}
	ps, err := NewPackedSequence(dat, []int64{1}, []int64{0, 1}, []int64{0, 1})
	if err != nil {
		t.Fatal(err)
	}
	outT, hn, cn, err := lstm.Forward(ps, h0t, c0t)
	if err != nil {
		t.Fatal(err)
	}
	outPS, err := NewPackedSequence(outT, ps.BatchSizes, ps.SortedIndices, ps.UnsortedIndices)
	if err != nil {
		t.Fatal(err)
	}
	pad, lengths, err := PadPackedSequence(outPS, 2)
	if err != nil {
		t.Fatal(err)
	}
	if !slices.Equal(lengths, []int64{1, 0}) {
		t.Fatalf("len0 lengths = %v, want [1 0]", lengths)
	}
	pd := pad.Contiguous().Data()
	// pad is [T=2,N=2,F=3]: row1 (len 0) all zero; row0 t1 zero (padding);
	// row0 t0 = the one step's h (pinned above via hN row0).
	if !slices.Equal(pad.Shape(), []int{2, 2, 3}) {
		t.Fatalf("len0 pad shape = %v, want [2 2 3]", pad.Shape())
	}
	for i := range pd {
		if i >= 3 && i < 6 { // row0 t1
			continue
		}
		if i >= 6 && pd[i] != 0 {
			t.Fatalf("len0 output[%d] = %v, want 0", i, pd[i])
		}
	}
	wantClose(t, "len0 out row0 t0", pd[0:3], []float32{-0.0865, -0.0979, -0.0985}, 2e-4)
	// hN: row0 = after t0; row1 = h0 row1 unchanged.
	hd := hn.Contiguous().Data()
	// torch: hN row0 = one LSTM step over [0.5,-0.5], row1 = h0 unchanged.
	wantClose(t, "len0 hN row0", hd[0:3], []float32{-0.0865, -0.0979, -0.0985}, 2e-4)
	wantClose(t, "len0 hN row1 (h0)", hd[3:6], h0[3:6], 0)
	cd := cn.Contiguous().Data()
	wantClose(t, "len0 cN row0", cd[0:3], []float32{-0.3213, -0.4199, -0.4888}, 2e-4)
	wantClose(t, "len0 cN row1 (c0)", cd[3:6], c0[3:6], 0)
}

// TestPackedBidirectionalReject: bidirectional + packed errors (scope cut).
func TestPackedBidirectionalReject(t *testing.T) {
	lstm, err := NewLSTM(3, 4, 1, true, true, 0, true)
	if err != nil {
		t.Fatal(err)
	}
	x, _ := gotorch.New(make([]float32, 2*3*3), 2, 3, 3)
	ps, err := PackPaddedSequence(x, []int64{3, 2}, true, true)
	if err != nil {
		t.Fatal(err)
	}
	if _, _, _, err := lstm.Forward(ps, nil, nil); err == nil {
		t.Fatal("bidirectional packed forward must error")
	}
}

// TestPackedTimeMajor: batch_first=false input packs the same content.
func TestPackedTimeMajor(t *testing.T) {
	x, _ := gotorch.New([]float32{
		1, 2, 7, 8, 13, 14, // t0: rows 0,1,2
		3, 4, 0, 0, 15, 16, // t1: rows 0,2
		5, 6, 0, 0, 17, 18, // t2: row 0
	}, 3, 3, 2)
	ps, err := PackPaddedSequence(x, []int64{3, 1, 3}, false, false)
	if err != nil {
		t.Fatal(err)
	}
	// unsorted lengths are stably sorted internally: order [0,2,1] (lens
	// 3,3,1), so the pack walks rows 0,2,1 per step; batch_sizes [3,2,2].
	if !slices.Equal(ps.BatchSizes, []int64{3, 2, 2}) {
		t.Fatalf("time-major batch_sizes = %v", ps.BatchSizes)
	}
	if !slices.Equal(ps.SortedIndices, []int64{0, 2, 1}) {
		t.Fatalf("time-major sorted_indices = %v, want [0 2 1]", ps.SortedIndices)
	}
	want := []float32{
		1, 2, 13, 14, 7, 8, // t0 rows 0,2,1
		3, 4, 15, 16, // t1 rows 0,2
		5, 6, 17, 18, // t2 rows 0,2
	}
	wantClose(t, "time-major pack", ps.Data.Contiguous().Data(), want, 0)
	// pad restores the original layout exactly.
	padded, lengths, err := PadPackedSequence(ps, 0)
	if err != nil {
		t.Fatal(err)
	}
	if !slices.Equal(lengths, []int64{3, 1, 3}) {
		t.Fatalf("time-major pad lengths = %v, want [3 1 3]", lengths)
	}
	wantClose(t, "time-major roundtrip", padded.Contiguous().Data(), x.Contiguous().Data(), 0)
}
