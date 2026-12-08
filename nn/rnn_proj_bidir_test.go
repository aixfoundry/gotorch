package nn

import (
	"slices"
	"testing"

	"github.com/aixfoundry/gotorch"
)

// Tests for the two RNN upgrades: bidirectional + PackedSequence and LSTM
// proj_size. Expected numbers were generated with real PyTorch 2.12.1 via
// /home/pana/.local/share/gotorch-pylibs/gotorch-py3 (torch 2.12.1+cu130),
// using the same pin scheme as packed_test.go: weights
// w(r,c)=s*(r*cols+c+1) (s=0.01 weight_ih, 0.02 weight_hh, 0.03 weight_hr),
// bias_ih=0.3-0.1r, bias_hh=0.2-0.1r, input x[n,t,c]=0.1*(n*9+t*3+c+1)-0.5.
//
// torch source refs (torch/nn/modules/rnn.py): proj validation :151-156,
// weight shapes (real_hidden_size, weight_hr) :170-207, expected hidden size
// proj :341-352, RNN/GRU proj rejection :637-639 and :1352-1354, packed
// forward branch :683-698 + re-wrap :799-806 (LSTM :1189-1196).

// bidirPackedInput builds x[3][6][3] with the pin formula (batch_first) and
// zeroes every padded cell (torch packs only valid cells; the Go pack drops
// them as well, but zeroing keeps the unpadded comparison meaningful).
func bidirPackedInput(t *testing.T) *gotorch.Tensor[float32] {
	t.Helper()
	x := make([]float32, 3*6*3)
	k := 0
	lens := []int{6, 4, 2}
	for n := range 3 {
		for ti := range 6 {
			for c := range 3 {
				if ti < lens[n] {
					x[k] = 0.1*float32(n*9+ti*3+c+1) - 0.5
				} else {
					x[k] = 0
				}
				k++
			}
		}
	}
	v, err := gotorch.New(x, 3, 6, 3)
	if err != nil {
		t.Fatal(err)
	}
	return v
}

// setLSTMBiWeights overwrites the (both-direction) layer-0 weights of a
// bidirectional LSTM with the deterministic pin values.
func setLSTMBiWeights(t *testing.T, m *Module[float32], in, hid int) {
	t.Helper()
	cell := m.StateDict()
	for _, suf := range []string{"", "_reverse"} {
		setRows(t, cell["weight_ih_l0"+suf], pinRows(4*hid, in, 0.01))
		setRows(t, cell["weight_hh_l0"+suf], pinRows(4*hid, hid, 0.02))
		fillBias(t, cell["bias_ih_l0"+suf], 4*hid, 0.3, -0.1)
		fillBias(t, cell["bias_hh_l0"+suf], 4*hid, 0.2, -0.1)
	}
}

// TestLSTMBidirPackedPin: bidirectional LSTM (in=3,H=5) over a packed
// T=6/N=3 batch with lengths [6,4,2] (enforce_sorted=false → already
// descending, no permutation). Pins the packed output data, hN and cN
// elementwise against torch. torch:
//
//	out.data [12,10], batch_sizes [3,3,2,2,1,1],
//	hn [2,3,5] rows = [fwd_n0..2, bwd_n0..2], cn [2,3,5].
func TestLSTMBidirPackedPin(t *testing.T) {
	const ins, hid = 3, 5
	lstm, err := NewLSTM[float32](ins, hid, 1, true, true, 0, true, 0)
	if err != nil {
		t.Fatal(err)
	}
	setLSTMBiWeights(t, &lstm.rnnCommon.Module, ins, hid)
	ps, err := PackPaddedSequence[float32](bidirPackedInput(t), []int64{6, 4, 2}, true, false)
	if err != nil {
		t.Fatal(err)
	}
	if !slices.Equal(ps.SortedIndices, []int64{0, 1, 2}) {
		t.Fatalf("descending lengths keep the identity permutation, got %v", ps.SortedIndices)
	}
	outT, hn, cn, err := lstm.Forward(ps, nil, nil)
	if err != nil {
		t.Fatal(err)
	}
	if !shapeEq(outT.Shape(), []int{12, 10}) {
		t.Fatalf("packed out data shape %v, want [12 10]", outT.Shape())
	}
	if !shapeEq(hn.Shape(), []int{2, 3, 5}) || !shapeEq(cn.Shape(), []int{2, 3, 5}) {
		t.Fatalf("hn/cn shape %v/%v, want [2 3 5]", hn.Shape(), cn.Shape())
	}
	// torch out.data [12,10] (time-major, features [fwd(5) | bwd(5)]).
	wantOut := []float32{
		-0.02690195, -0.02042470, -0.01518859, -0.01107834, -0.00793442, -0.03002909, -0.02167876, -0.01530311, -0.01058496, -0.00718992,
		-0.06902862, -0.06234291, -0.05488764, -0.04734838, -0.04015850, -0.07209677, -0.05985540, -0.04859620, -0.03869003, -0.03026682,
		-0.01511455, -0.02993988, -0.04250645, -0.05285381, -0.06107928, 0.10303838, 0.08047604, 0.05900041, 0.03875108, 0.01984309,
		-0.04437765, -0.03414436, -0.02574886, -0.01906134, -0.01387399, -0.04178991, -0.03150051, -0.02323110, -0.01679532, -0.01192923,
		-0.09358866, -0.08267123, -0.07138958, -0.06050906, -0.05047332, -0.07631353, -0.06707849, -0.05741189, -0.04809076, -0.03954625,
		-0.00533446, -0.02955195, -0.05021193, -0.06735829, -0.08115141, 0.07416135, 0.06038745, 0.04714924, 0.03450077, 0.02249004,
		-0.06413218, -0.05080815, -0.03952289, -0.03024121, -0.02280092, -0.05474805, -0.04312186, -0.03323977, -0.02512353, -0.01865459,
		-0.12477222, -0.11303049, -0.10020318, -0.08730412, -0.07496389, -0.08101343, -0.08461002, -0.08420248, -0.08099137, -0.07594145,
		-0.08597040, -0.07041200, -0.05672733, -0.04503540, -0.03528720, -0.07071130, -0.05888127, -0.04795790, -0.03831141, -0.03007667,
		-0.14268562, -0.13263778, -0.12059554, -0.10778693, -0.09500256, -0.01511455, -0.02993988, -0.04250645, -0.05285381, -0.06107928,
		-0.10897669, -0.09239648, -0.07715262, -0.06356161, -0.05173646, -0.07390516, -0.06574608, -0.05695465, -0.04829692, -0.04022167,
		-0.13112953, -0.11519137, -0.09967976, -0.08514892, -0.07190640, -0.06475674, -0.07217129, -0.07629016, -0.07768509, -0.07691826,
	}
	wantClose(t, "bidir packed out", outT.Contiguous().Data(), wantOut, 2e-4)
	// torch hn rows: [fwd n0, n1, n2, bwd n0, n1, n2].
	wantHN := []float32{
		-0.13112953, -0.11519137, -0.09967976, -0.08514892, -0.07190640,
		-0.14268562, -0.13263778, -0.12059554, -0.10778693, -0.09500256,
		-0.00533446, -0.02955195, -0.05021193, -0.06735829, -0.08115141,
		-0.03002909, -0.02167876, -0.01530311, -0.01058496, -0.00718992,
		-0.07209677, -0.05985540, -0.04859620, -0.03869003, -0.03026682,
		0.10303838, 0.08047604, 0.05900041, 0.03875108, 0.01984309,
	}
	wantClose(t, "bidir packed hN", hn.Contiguous().Data(), wantHN, 2e-4)
	wantCN := []float32{
		-0.81487918, -0.78805423, -0.74917793, -0.70305610, -0.65317398,
		-0.69043666, -0.70535982, -0.70137691, -0.68345803, -0.65578848,
		-0.01236951, -0.07097352, -0.12524207, -0.17487183, -0.21965319,
		-0.88039428, -0.76211244, -0.65047348, -0.54910588, -0.45924896,
		-0.79444623, -0.76174116, -0.71153164, -0.65138626, -0.58701020,
		0.21050417, 0.16698280, 0.12455282, 0.08336777, 0.04357385,
	}
	wantClose(t, "bidir packed cN", cn.Contiguous().Data(), wantCN, 2e-4)
	// The re-packed output pads back to the same valid values (data stays
	// time-major valid-only).
	outPS, err := NewPackedSequence[float32](outT, ps.BatchSizes, ps.SortedIndices, ps.UnsortedIndices)
	if err != nil {
		t.Fatal(err)
	}
	pad, lengths, err := PadPackedSequence[float32](outPS, 0)
	if err != nil {
		t.Fatal(err)
	}
	if !slices.Equal(lengths, []int64{6, 4, 2}) || !shapeEq(pad.Shape(), []int{6, 3, 10}) {
		t.Fatalf("pad lengths %v shape %v", lengths, pad.Shape())
	}
	// hN invariants: fwd row n = packed fwd output at t = len-1; bwd row n =
	// packed bwd output at t = 0 (the reverse pass's last step).
	pd := pad.Contiguous().Data()
	for n, l := range []int{6, 4, 2} {
		base := ((l-1)*3 + n) * 10
		row := pd[base : base+5]
		wantClose(t, "bidir hN fwd invariant", hn.Contiguous().Data()[n*5:n*5+5], row, 1e-6)
	}
	for n := range 3 {
		row := pd[n*10+5 : n*10+10]
		wantClose(t, "bidir hN bwd invariant", hn.Contiguous().Data()[15+n*5:15+n*5+5], row, 1e-6)
	}
}

// setProjWeights overwrites a proj LSTM's weights (weight_hh is [4H,proj],
// weight_hr [proj,H]).
func setProjWeights(t *testing.T, m *Module[float32], in, hid, proj int, suffixes ...string) {
	t.Helper()
	cell := m.StateDict()
	if len(suffixes) == 0 {
		suffixes = []string{""}
	}
	for _, suf := range suffixes {
		setRows(t, cell["weight_ih_l0"+suf], pinRows(4*hid, in, 0.01))
		setRows(t, cell["weight_hh_l0"+suf], pinRows(4*hid, proj, 0.02))
		fillBias(t, cell["bias_ih_l0"+suf], 4*hid, 0.3, -0.1)
		fillBias(t, cell["bias_hh_l0"+suf], 4*hid, 0.2, -0.1)
		setRows(t, cell["weight_hr_l0"+suf], pinRows(proj, hid, 0.03))
	}
}

// projInput builds x[2][T][3] with the pin formula (batch_first).
func projInput(t *testing.T, steps int) *gotorch.Tensor[float32] {
	t.Helper()
	x := make([]float32, 2*steps*3)
	k := 0
	for n := range 2 {
		for ti := range steps {
			for c := range 3 {
				x[k] = 0.1*float32(n*9+ti*3+c+1) - 0.5
				k++
			}
		}
	}
	v, err := gotorch.New(x, 2, steps, 3)
	if err != nil {
		t.Fatal(err)
	}
	return v
}

// TestLSTMProjPin: proj_size=3, H=5, single step T=1 N=2. Pins output (proj
// dim), hN (proj dim), cN (hidden dim) against torch (rnn.py get_expected_
// hidden_size :341-352 keeps h_n at proj; c_n stays hidden_size :1041-1055).
func TestLSTMProjPin(t *testing.T) {
	const ins, hid, proj = 3, 5, 3
	lstm, err := NewLSTM[float32](ins, hid, 1, true, true, 0, false, proj)
	if err != nil {
		t.Fatal(err)
	}
	setProjWeights(t, &lstm.rnnCommon.Module, ins, hid, proj)
	// torch weight shapes: w_ih (20,3), w_hh (20,3), w_hr (3,5).
	sd := lstm.rnnCommon.Module.StateDict()
	if !shapeEq(sd["weight_hh_l0"].Shape(), []int{20, proj}) {
		t.Fatalf("weight_hh shape %v, want [20 %d]", sd["weight_hh_l0"].Shape(), proj)
	}
	if !shapeEq(sd["weight_hr_l0"].Shape(), []int{proj, hid}) {
		t.Fatalf("weight_hr shape %v, want [%d %d]", sd["weight_hr_l0"].Shape(), proj, hid)
	}
	x := projInput(t, 1)
	out, hn, cn, err := lstm.Forward(x, nil, nil)
	if err != nil {
		t.Fatal(err)
	}
	if !shapeEq(out.Shape(), []int{2, 1, proj}) || !shapeEq(hn.Shape(), []int{1, 2, proj}) || !shapeEq(cn.Shape(), []int{1, 2, hid}) {
		t.Fatalf("shapes out %v hn %v cn %v", out.Shape(), hn.Shape(), cn.Shape())
	}
	wantOut := []float32{
		-0.00591908, -0.01814828, -0.03037748,
		-0.02245690, -0.06352180, -0.10458669,
	}
	wantClose(t, "proj out", out.Contiguous().Data(), wantOut, 2e-4)
	wantClose(t, "proj hN", hn.Contiguous().Data(), wantOut, 2e-4) // T=1: hN == out
	wantCN := []float32{
		-0.58487231, -0.54412544, -0.49612495, -0.44446409, -0.39196011,
		-0.45888963, -0.47067174, -0.47020873, -0.46008810, -0.44269353,
	}
	wantClose(t, "proj cN", cn.Contiguous().Data(), wantCN, 2e-4)
}

// TestLSTMProjThreeStepPin: proj LSTM over T=3 (torch pins, hn proj-dim, cn
// hidden-dim, output columns proj).
func TestLSTMProjThreeStepPin(t *testing.T) {
	const ins, hid, proj = 3, 5, 3
	lstm, err := NewLSTM[float32](ins, hid, 1, true, true, 0, false, proj)
	if err != nil {
		t.Fatal(err)
	}
	setProjWeights(t, &lstm.rnnCommon.Module, ins, hid, proj)
	x := projInput(t, 3)
	out, hn, cn, err := lstm.Forward(x, nil, nil)
	if err != nil {
		t.Fatal(err)
	}
	if !shapeEq(out.Shape(), []int{2, 3, proj}) {
		t.Fatalf("out shape %v", out.Shape())
	}
	wantOut := []float32{
		-0.00591908, -0.01814828, -0.03037748,
		-0.01097915, -0.03328691, -0.05559468,
		-0.01782199, -0.05306007, -0.08829816,
		-0.02245690, -0.06352180, -0.10458671,
		-0.03651295, -0.10261539, -0.16871783,
		-0.05111546, -0.14144793, -0.23178039,
	}
	wantClose(t, "proj 3-step out", out.Contiguous().Data(), wantOut, 2e-4)
	wantHN := []float32{
		-0.01782199, -0.05306007, -0.08829816,
		-0.05111546, -0.14144793, -0.23178039,
	}
	wantClose(t, "proj 3-step hN", hn.Contiguous().Data(), wantHN, 2e-4)
	wantCN := []float32{
		-0.85429204, -0.78373516, -0.70755255, -0.63115627, -0.55786270,
		-0.62867045, -0.65282512, -0.65864062, -0.65019763, -0.63115674,
	}
	wantClose(t, "proj 3-step cN", cn.Contiguous().Data(), wantCN, 2e-4)
}

// TestLSTMProjBidirectionalPin: proj_size=3 + bidirectional, T=4 N=2 padded.
// Output columns [fwd proj | bwd proj] = 6; hN [2,2,3]; cN [2,2,5].
func TestLSTMProjBidirectionalPin(t *testing.T) {
	const ins, hid, proj = 3, 5, 3
	lstm, err := NewLSTM[float32](ins, hid, 1, true, true, 0, true, proj)
	if err != nil {
		t.Fatal(err)
	}
	setProjWeights(t, &lstm.rnnCommon.Module, ins, hid, proj, "", "_reverse")
	x := projInput(t, 4)
	out, hn, cn, err := lstm.Forward(x, nil, nil)
	if err != nil {
		t.Fatal(err)
	}
	if !shapeEq(out.Shape(), []int{2, 4, 2 * proj}) || !shapeEq(hn.Shape(), []int{2, 2, proj}) || !shapeEq(cn.Shape(), []int{2, 2, hid}) {
		t.Fatalf("shapes out %v hn %v cn %v", out.Shape(), hn.Shape(), cn.Shape())
	}
	wantOut := []float32{
		-0.00591908, -0.01814828, -0.03037748, -0.00669510, -0.02090030, -0.03510550, // t0n0
		-0.01097915, -0.03328691, -0.05559468, -0.01052381, -0.03201515, -0.05350649, // t1n0
		-0.01782199, -0.05306007, -0.08829816, -0.01527274, -0.04517386, -0.07507499, // t2n0
		-0.02721704, -0.07939386, -0.13157070, -0.02245690, -0.06352180, -0.10458671, // t3n0
		-0.02245690, -0.06352180, -0.10458671, -0.02365566, -0.06843653, -0.11321738, // t0n1
		-0.03651295, -0.10261539, -0.16871783, -0.03189325, -0.08916072, -0.14642820, // t1n1
		-0.05111546, -0.14144793, -0.23178039, -0.03900129, -0.10301421, -0.16702713, // t2n1
		-0.06367350, -0.17273466, -0.28179583, -0.02157976, -0.05180385, -0.08202795, // t3n1
	}
	wantClose(t, "proj bi out", out.Contiguous().Data(), wantOut, 2e-4)
	wantHN := []float32{
		-0.02721704, -0.07939386, -0.13157070,
		-0.06367350, -0.17273466, -0.28179583,
		-0.00669510, -0.02090030, -0.03510550,
		-0.02365566, -0.06843653, -0.11321738,
	}
	wantClose(t, "proj bi hN", hn.Contiguous().Data(), wantHN, 2e-4)
	wantCN := []float32{
		-0.86055607, -0.80443609, -0.74036658, -0.67364275, -0.60766214,
		-0.53842849, -0.57827967, -0.60132980, -0.61076862, -0.60945237,
		-0.86864126, -0.76195067, -0.65736103, -0.55986553, -0.47183666,
		-0.74416721, -0.73442477, -0.70396882, -0.65971529, -0.60734314,
	}
	wantClose(t, "proj bi cN", cn.Contiguous().Data(), wantCN, 2e-4)
}

// TestLSTMProjBidirectionalPacked: proj + bidirectional + packed input pinned
// against torch directly (out.data [6,6], hN, cN; batch_sizes [2,2,1,1]),
// plus the pad restore against the padded-run values.
func TestLSTMProjBidirectionalPacked(t *testing.T) {
	const ins, hid, proj = 3, 5, 3
	lstm, err := NewLSTM[float32](ins, hid, 1, true, true, 0, true, proj)
	if err != nil {
		t.Fatal(err)
	}
	setProjWeights(t, &lstm.rnnCommon.Module, ins, hid, proj, "", "_reverse")
	ps, err := PackPaddedSequence[float32](projInput(t, 4), []int64{4, 2}, true, false)
	if err != nil {
		t.Fatal(err)
	}
	outT, hn, cn, err := lstm.Forward(ps, nil, nil)
	if err != nil {
		t.Fatal(err)
	}
	if !shapeEq(outT.Shape(), []int{6, 6}) {
		t.Fatalf("packed out data shape %v, want [6 6]", outT.Shape())
	}
	// torch out.data [6,6]: rows are t-major blocks [n0 t0, n1 t0, n0 t1, ...]
	// (batch_sizes [2,2,1,1]), features [fwd(3) | bwd(3)].
	wantOut := []float32{
		-0.00591908, -0.01814828, -0.03037748, -0.00669510, -0.02090030, -0.03510550,
		-0.02245690, -0.06352180, -0.10458671, -0.02225176, -0.06410414, -0.10595651,
		-0.01097915, -0.03328691, -0.05559468, -0.01052381, -0.03201515, -0.05350649,
		-0.03651295, -0.10261539, -0.16871783, -0.03054271, -0.08356296, -0.13658321,
		-0.01782199, -0.05306007, -0.08829816, -0.01527274, -0.04517386, -0.07507499,
		-0.02721704, -0.07939386, -0.13157070, -0.02245690, -0.06352180, -0.10458671,
	}
	wantClose(t, "proj bi packed out", outT.Contiguous().Data(), wantOut, 2e-4)
	// torch hN / cN ([2,2,3] / [2,2,5], rows [fwd n0, fwd n1, bwd n0, bwd n1]).
	wantHN := []float32{
		-0.02721704, -0.07939386, -0.13157070,
		-0.03651295, -0.10261539, -0.16871783,
		-0.00669510, -0.02090030, -0.03510550,
		-0.02225176, -0.06410414, -0.10595651,
	}
	wantClose(t, "proj bi packed hN", hn.Contiguous().Data(), wantHN, 2e-4)
	wantCN := []float32{
		-0.86055607, -0.80443609, -0.74036658, -0.67364275, -0.60766214,
		-0.62250906, -0.63580924, -0.63174558, -0.61444926, -0.58763075,
		-0.86864126, -0.76195067, -0.65736103, -0.55986553, -0.47183666,
		-0.65306854, -0.65148425, -0.63233989, -0.60060120, -0.56055599,
	}
	wantClose(t, "proj bi packed cN", cn.Contiguous().Data(), wantCN, 2e-4)
	// The re-packed output pads back: valid cells reproduce the packed data
	// rows in [t,n] layout (packed ≠ padded runs for bi/proj — the padded
	// run feeds the padding steps to the cells; pin D covers the values),
	// padding cells are zero, lengths [4,2].
	outPS, err := NewPackedSequence[float32](outT, ps.BatchSizes, ps.SortedIndices, ps.UnsortedIndices)
	if err != nil {
		t.Fatal(err)
	}
	pad, lengths, err := PadPackedSequence[float32](outPS, 0)
	if err != nil {
		t.Fatal(err)
	}
	if !slices.Equal(lengths, []int64{4, 2}) || !shapeEq(pad.Shape(), []int{4, 2, 6}) {
		t.Fatalf("pad lengths %v shape %v", lengths, pad.Shape())
	}
	pd := pad.Contiguous().Data()
	// walk the pack: step ti's block rows [0,bs) land at [t=ti, n=0..bs-1]
	off := 0
	for ti := range ps.BatchSizes {
		bs := int(ps.BatchSizes[ti])
		for b := range bs {
			base := (ti*2 + b) * 6
			src := outT.Contiguous().Data()[off*6 : off*6+6]
			for f := range 6 {
				if pd[base+f] != src[f] {
					t.Fatalf("pad t%d n%d f%d = %v, want %v", ti, b, f, pd[base+f], src[f])
				}
			}
			off++
		}
	}
	// row n=1 t≥2 is zero padding
	for ti := 2; ti < 4; ti++ {
		for f := range 6 {
			if pd[(ti*2+1)*6+f] != 0 {
				t.Fatalf("pad t%d n1 f%d = %v, want 0", ti, f, pd[(ti*2+1)*6+f])
			}
		}
	}
}

// TestProjErrorPaths: torch's proj_size constraints (rnn.py:151-156) and the
// RNN/GRU rejection (:637-639, :1352-1354).
func TestProjErrorPaths(t *testing.T) {
	if _, err := NewLSTM[float32](3, 5, 1, true, false, 0, false, 5); err == nil {
		t.Fatal("proj_size >= hidden_size must error (rnn.py:155-156)")
	}
	if _, err := NewLSTM[float32](3, 5, 1, true, false, 0, false, -1); err == nil {
		t.Fatal("negative proj_size must error (rnn.py:151-153)")
	}
	if _, err := NewRNN[float32](3, 5, 1, "", true, false, 0, false, 3); err == nil {
		t.Fatal("RNN proj_size must error (rnn.py:637-639)")
	}
	if _, err := NewGRU[float32](3, 5, 1, true, false, 0, false, 3); err == nil {
		t.Fatal("GRU proj_size must error (rnn.py:1352-1354)")
	}
	// proj h0 shape must be [D*numLayers, batch, proj].
	lstm, _ := NewLSTM[float32](3, 5, 1, true, false, 0, false, 3)
	x, _ := gotorch.New(make([]float32, 2*3*3), 2, 3, 3)
	badH0, _ := gotorch.New(make([]float32, 2*5), 1, 2, 5) // hidden-dim, want proj-dim
	if _, _, _, err := lstm.Forward(x, badH0, nil); err == nil {
		t.Fatal("proj LSTM h0 with hidden_size last dim must error")
	}
}
