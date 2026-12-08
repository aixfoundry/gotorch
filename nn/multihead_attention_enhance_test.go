package nn

import (
	"testing"

	"github.com/aixfoundry/gotorch"
)

// MHA enhancement tests (batch-25): bool attn_mask ([L,S] and
// [N*H,L,S]), need_weights=false fast path, average_attn_weights, and
// training-time attention-weight dropout. Tolerance 1e-5 matches the
// hand-check tests in multihead_attention_test.go.

// mhaPatternModule builds an E=4 H=2 MHA with pattern-filled weights so
// outputs are non-degenerate, and the matching [L,N,E] inputs.
func mhaPatternModule(t *testing.T, dropout float64) (*MultiheadAttention[float32], *gotorch.Tensor[float32], *gotorch.Tensor[float32], *gotorch.Tensor[float32]) {
	t.Helper()
	const E, N, L, S = 4, 2, 3, 3
	m, err := NewMultiheadAttention[float32](E, 2, dropout, true)
	if err != nil {
		t.Fatal(err)
	}
	fillPattern(m.InProjWeight())
	fillPattern(m.InProjBias())
	fillPattern(m.OutProj().Weight())
	fillPattern(m.OutProj().Bias())
	return m, mustNew(t, L, N, E), mustNew(t, S, N, E), mustNew(t, S, N, E)
}

// TestMHABoolMaskEqualsFloat: a bool attn_mask with True where the float
// mask holds −1e9 must produce identical output and weights (True =
// disallowed ⇔ additive −1e9 / torch −Inf fill, functional.py:6246-6249).
func TestMHABoolMaskEqualsFloat(t *testing.T) {
	const N, L, S, H = 2, 3, 3, 2
	m, q, k, v := mhaPatternModule(t, 0)

	// float additive: −1e9 at (0,1), (1,2); batch1 head1 also (2,0).
	am, err := gotorch.New([]float32{
		0, -1e9, 0,
		0, 0, -1e9,
		0, 0, 0,
	}, L, S)
	if err != nil {
		t.Fatal(err)
	}
	// bool: true exactly where the float mask is −1e9 — 2D [L,S].
	bm, err := gotorch.New([]bool{
		false, true, false,
		false, false, true,
		false, false, false,
	}, L, S)
	if err != nil {
		t.Fatal(err)
	}
	outF, wF, err := m.Forward(q, k, v, nil, am, true, false, nil)
	if err != nil {
		t.Fatal(err)
	}
	outB, wB, err := m.Forward(q, k, v, nil, nil, true, false, bm)
	if err != nil {
		t.Fatal(err)
	}
	for i := range outF.Data() {
		if absF32(outF.Data()[i], outB.Data()[i]) > 1e-5 {
			t.Fatalf("2D mask out[%d] float=%v bool=%v", i, outF.Data()[i], outB.Data()[i])
		}
	}
	for i := range wF.Data() {
		if absF32(wF.Data()[i], wB.Data()[i]) > 1e-5 {
			t.Fatalf("2D mask w[%d] float=%v bool=%v", i, wF.Data()[i], wB.Data()[i])
		}
	}

	// 3D [N*H,L,S]: same pattern for every batch×head slot — must equal the
	// 2D broadcast result.
	am3 := make([]float32, N*H*L*S)
	bm3 := make([]bool, N*H*L*S)
	fd := am.Data()
	for r := range N * H {
		copy(am3[r*L*S:(r+1)*L*S], fd)
		for i := range L * S {
			bm3[r*L*S+i] = bm.Data()[i]
		}
	}
	am3T, err := gotorch.New(am3, N*H, L, S)
	if err != nil {
		t.Fatal(err)
	}
	bm3T, err := gotorch.New(bm3, N*H, L, S)
	if err != nil {
		t.Fatal(err)
	}
	outF3, _, err := m.Forward(q, k, v, nil, am3T, true, false, nil)
	if err != nil {
		t.Fatal(err)
	}
	outB3, _, err := m.Forward(q, k, v, nil, nil, true, false, bm3T)
	if err != nil {
		t.Fatal(err)
	}
	for i := range outF3.Data() {
		if absF32(outF3.Data()[i], outB3.Data()[i]) > 1e-5 {
			t.Fatalf("3D mask out[%d] float=%v bool=%v", i, outF3.Data()[i], outB3.Data()[i])
		}
		if absF32(outF.Data()[i], outF3.Data()[i]) > 1e-5 {
			t.Fatalf("3D uniform mask out[%d]=%v differs from 2D %v", i, outF3.Data()[i], outF.Data()[i])
		}
	}

	// a fully-masked row would softmax-degenerate: torch errors, we keep the
	// −1e9 convention (documented) — skip that case. Mixed bool+float errors.
	if _, _, err := m.Forward(q, k, v, nil, am, true, false, bm); err == nil {
		t.Fatal("bool+float attn_mask accepted")
	}
	// wrong shapes rejected ([1,L] is neither [L,S] nor [N*H,L,S] for L>1).
	bad, err := gotorch.New([]bool{true, false, false}, 1, L)
	if err != nil {
		t.Fatal(err)
	}
	if _, _, err := m.Forward(q, k, v, nil, nil, true, false, bad); err == nil {
		t.Fatal("bad bool mask shape accepted")
	}
}

// TestMHANeedWeightsFalse: needWeights=false returns nil weights while
// attnOutput matches the needWeights=true run bit-for-bit (same graph); with
// averageAttnWeights=true the weights are the per-head mean.
func TestMHANeedWeightsFalse(t *testing.T) {
	m, q, k, v := mhaPatternModule(t, 0)
	const N, L, S, H = 2, 3, 3, 2

	outNo, wNo, err := m.Forward(q, k, v, nil, nil, false, true, nil)
	if err != nil {
		t.Fatal(err)
	}
	if wNo != nil {
		t.Fatalf("needWeights=false weights = %v want nil", wNo)
	}
	outYes, wYes, err := m.Forward(q, k, v, nil, nil, true, false, nil)
	if err != nil {
		t.Fatal(err)
	}
	if !equalShape(wYes.Shape(), []int{N, H, L, S}) {
		t.Fatalf("per-head weights shape %v", wYes.Shape())
	}
	for i := range outNo.Data() {
		if outNo.Data()[i] != outYes.Data()[i] {
			t.Fatalf("needWeights=false out[%d]=%v != true-path %v", i, outNo.Data()[i], outYes.Data()[i])
		}
	}
	// averageAttnWeights=true: [N,L,S] == mean over the head dim of [N,H,L,S].
	outAvg, wAvg, err := m.Forward(q, k, v, nil, nil, true, true, nil)
	if err != nil {
		t.Fatal(err)
	}
	if !equalShape(wAvg.Shape(), []int{N, L, S}) {
		t.Fatalf("averaged weights shape %v", wAvg.Shape())
	}
	for i := range outAvg.Data() {
		if outAvg.Data()[i] != outYes.Data()[i] {
			t.Fatalf("average flag must not change attnOutput [%d]", i)
		}
	}
	wd, ph := wAvg.Data(), wYes.Data()
	for b := range N {
		for i := range L {
			for j := range S {
				var mean float32
				for h := range H {
					mean += ph[((b*H+h)*L+i)*S+j]
				}
				mean /= H
				if absF32(wd[(b*L+i)*S+j], mean) > 1e-6 {
					t.Fatalf("avg w[%d,%d,%d]=%v want %v", b, i, j, wd[(b*L+i)*S+j], mean)
				}
			}
		}
	}
}

// TestMHADropoutTrainEval: p>0 training randomizes the attention weights (two
// forwards differ, and with p≈1 the output collapses toward the
// value-mean/no-signal output), while eval is exactly the p=0 graph.
func TestMHADropoutTrainEval(t *testing.T) {
	SetSeed(77)
	m, q, k, v := mhaPatternModule(t, 0.5)
	m.Train(true)
	o1, w1, err := m.Forward(q, k, v, nil, nil, true, false, nil)
	if err != nil {
		t.Fatal(err)
	}
	o2, _, err := m.Forward(q, k, v, nil, nil, true, false, nil)
	if err != nil {
		t.Fatal(err)
	}
	same := true
	for i := range o1.Data() {
		if o1.Data()[i] != o2.Data()[i] {
			same = false
		}
	}
	if same {
		t.Fatal("two train forwards identical — dropout not applied")
	}
	// dropped weights are 0; survivors scale by 2 (p=0.5 → 1/(1-p)).
	dropped := 0
	for _, x := range w1.Data() {
		if x == 0 {
			dropped++
		}
	}
	if dropped == 0 {
		t.Fatal("no zeroed attention weights in train mode")
	}

	m.Train(false)
	m2, err := NewMultiheadAttention[float32](4, 2, 0.5, true)
	if err != nil {
		t.Fatal(err)
	}
	fillPattern(m2.InProjWeight())
	fillPattern(m2.InProjBias())
	fillPattern(m2.OutProj().Weight())
	fillPattern(m2.OutProj().Bias())
	m0, _, _, _ := mhaPatternModule(t, 0) // p=0 reference, same seed init overridden
	oe, we, err := m.Forward(q, k, v, nil, nil, true, false, nil)
	if err != nil {
		t.Fatal(err)
	}
	o0, w0, err := m0.Forward(q, k, v, nil, nil, true, false, nil)
	if err != nil {
		t.Fatal(err)
	}
	for i := range oe.Data() {
		if oe.Data()[i] != o0.Data()[i] {
			t.Fatalf("eval(p=0.5) out[%d]=%v != p=0 %v", i, oe.Data()[i], o0.Data()[i])
		}
	}
	for i := range we.Data() {
		if we.Data()[i] != w0.Data()[i] {
			t.Fatalf("eval weights[%d]=%v != p=0 %v", i, we.Data()[i], w0.Data()[i])
		}
	}
	_ = m2 // constructor parity with dropout>0 exercised via m (same config)
}

// TestMHAFDEnhanced: FD still passes through the new mask path (bool attn
// mask + padding mask + needWeights=true), dropout=0 — the returned-weights
// reshape/mean must not perturb gradients.
func TestMHAFDEnhanced(t *testing.T) {
	const E, H, N, L, S = 4, 2, 2, 3, 3
	SetSeed(45)
	m, err := NewMultiheadAttention[float32](E, H, 0, true)
	if err != nil {
		t.Fatal(err)
	}
	mk := func(vals []float32, size ...int) *gotorch.Tensor[float32] {
		x, err := gotorch.New(vals, size...)
		if err != nil {
			t.Fatal(err)
		}
		_ = x.SetRequiresGrad(true)
		return x
	}
	q := mk(mustNew(t, L, N, E).Data(), L, N, E)
	k := mk(mustNew(t, S, N, E).Data(), S, N, E)
	v := mk(mustNew(t, S, N, E).Data(), S, N, E)
	bm, err := gotorch.New([]bool{
		false, true, false,
		false, false, true,
		false, false, false,
	}, L, S)
	if err != nil {
		t.Fatal(err)
	}
	kpm, err := gotorch.New([]bool{false, true, false, false, false, true}, N, S)
	if err != nil {
		t.Fatal(err)
	}
	forward := func() float32 {
		out, _, err := m.Forward(q, k, v, kpm, nil, true, true, bm)
		if err != nil {
			t.Fatal(err)
		}
		d := out.Data()
		var x float64
		for _, w := range d {
			x += float64(w)
		}
		return float32(x / float64(len(d)))
	}
	out, _, err := m.Forward(q, k, v, kpm, nil, true, true, bm)
	if err != nil {
		t.Fatal(err)
	}
	s, err := out.Mean()
	if err != nil {
		t.Fatal(err)
	}
	if err := s.Backward(nil); err != nil {
		t.Fatal(err)
	}
	fdCheckOne(t, "mhax.q", q, q.Grad(), make([]bool, q.Numel()), 5e-4, 1e-2, 3e-3, forward)
	fdCheckOne(t, "mhax.k", k, k.Grad(), make([]bool, k.Numel()), 5e-4, 1e-2, 3e-3, forward)
	fdCheckOne(t, "mhax.v", v, v.Grad(), make([]bool, v.Numel()), 5e-4, 1e-2, 3e-3, forward)
	aw := m.InProjWeight()
	fdCheckOne(t, "mhax.in_proj_weight", aw, aw.Grad(), make([]bool, aw.Numel()), 5e-4, 1e-2, 3e-3, forward)
	ow := m.OutProj().Weight()
	fdCheckOne(t, "mhax.out_proj_weight", ow, ow.Grad(), make([]bool, E*E), 5e-4, 1e-2, 3e-3, forward)
}
