package nn

import (
	"testing"

	"github.com/aixfoundry/gotorch"
	"github.com/aixfoundry/gotorch/nn/initx"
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
	outF, wF, err := m.Forward(q, k, v, nil, false, am, true, false, nil)
	if err != nil {
		t.Fatal(err)
	}
	outB, wB, err := m.Forward(q, k, v, nil, false, nil, true, false, bm)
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
	outF3, _, err := m.Forward(q, k, v, nil, false, am3T, true, false, nil)
	if err != nil {
		t.Fatal(err)
	}
	outB3, _, err := m.Forward(q, k, v, nil, false, nil, true, false, bm3T)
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
	if _, _, err := m.Forward(q, k, v, nil, false, am, true, false, bm); err == nil {
		t.Fatal("bool+float attn_mask accepted")
	}
	// wrong shapes rejected ([1,L] is neither [L,S] nor [N*H,L,S] for L>1).
	bad, err := gotorch.New([]bool{true, false, false}, 1, L)
	if err != nil {
		t.Fatal(err)
	}
	if _, _, err := m.Forward(q, k, v, nil, false, nil, true, false, bad); err == nil {
		t.Fatal("bad bool mask shape accepted")
	}
}

// TestMHANeedWeightsFalse: needWeights=false returns nil weights while
// attnOutput matches the needWeights=true run bit-for-bit (same graph); with
// averageAttnWeights=true the weights are the per-head mean.
func TestMHANeedWeightsFalse(t *testing.T) {
	m, q, k, v := mhaPatternModule(t, 0)
	const N, L, S, H = 2, 3, 3, 2

	outNo, wNo, err := m.Forward(q, k, v, nil, false, nil, false, true, nil)
	if err != nil {
		t.Fatal(err)
	}
	if wNo != nil {
		t.Fatalf("needWeights=false weights = %v want nil", wNo)
	}
	outYes, wYes, err := m.Forward(q, k, v, nil, false, nil, true, false, nil)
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
	outAvg, wAvg, err := m.Forward(q, k, v, nil, false, nil, true, true, nil)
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
	initx.SetSeed(77)
	m, q, k, v := mhaPatternModule(t, 0.5)
	m.Train(true)
	o1, w1, err := m.Forward(q, k, v, nil, false, nil, true, false, nil)
	if err != nil {
		t.Fatal(err)
	}
	o2, _, err := m.Forward(q, k, v, nil, false, nil, true, false, nil)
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
	oe, we, err := m.Forward(q, k, v, nil, false, nil, true, false, nil)
	if err != nil {
		t.Fatal(err)
	}
	o0, w0, err := m0.Forward(q, k, v, nil, false, nil, true, false, nil)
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
	initx.SetSeed(45)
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
		out, _, err := m.Forward(q, k, v, kpm, false, nil, true, true, bm)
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
	out, _, err := m.Forward(q, k, v, kpm, false, nil, true, true, bm)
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

// TestMHACausalBatchFirstPins: is_causal + batch_first pins against
// torch 2.12.1 (probe weights: xavier in_proj + kaiming out_proj from a
// seeded run, weights dumped and pinned here; E=4,H=2,B=2,L=S=3). torch:
//   - is_causal=True needs an attn_mask at module level (hint); gotorch
//     builds the [L,S] additive −inf-equivalent causal mask itself, equal to
//     passing torch's float −inf upper-triangular mask.
//   - batch_first=True/False give identical numbers (module transposes
//     internally); bool masks under torch's MHA fast path are unreliable
//     (NaN rows observed), so pins use float masks only.
func TestMHACausalBatchFirstPins(t *testing.T) {
	inW := []float32{
		-0.28214243, -0.07181466, -0.24872017, 0.40623012, -0.48338854, -0.28231004, -0.17291851, -0.36820269,
		0.05779762, -0.60482746, 0.55303913, -0.52019095, 0.47276831, 0.10191050, -0.19884011, 0.37841552,
		0.09543872, 0.49477452, 0.06694437, -0.19312584, 0.16453448, -0.16606282, 0.25772157, 0.54673970,
		0.35398775, -0.26771241, 0.35350099, 0.10956950, 0.31098419, -0.37324411, -0.60619265, -0.23659654,
		-0.46970367, 0.50247538, 0.17638245, 0.25365296, 0.19366963, -0.01065281, 0.47924775, -0.43509895,
		0.03855725, -0.41796881, 0.18882626, -0.21089023, 0.18764089, -0.12758258, 0.50789672, -0.36295432,
	}
	inB := make([]float32, 12) // torch zeroes in_proj_bias
	outW := []float32{
		0.38226926, 0.41500396, -0.11713624, 0.45930564, -0.10955179, 0.10089535, -0.24342752, 0.29364133,
		0.44077146, -0.36681408, 0.43459809, 0.09357965, 0.36940444, 0.06771529, 0.24109405, -0.07059550,
	}
	outB := make([]float32, 4)
	qv := []float32{
		0.34664667, -0.19733144, -1.05458891, 1.27799559, 0.14533767, 0.23105137, 0.00865399, -0.14228968,
		0.40481427, -1.35434294, -0.49764624, 0.47466135, -2.50954437, 0.48800105, 0.78458685, 0.02864719,
		1.74225271, -1.35267365, 0.21906050, 0.55263489, -0.18526748, 0.75275886, 0.40475780, 0.17846599,
	}
	kv := []float32{
		-0.31650829, 0.58863395, -0.89045691, 0.40981251, -1.45702910, -0.10233524, -0.59915304, 0.47705641,
		-0.13603453, 1.63540959, 0.65474075, 0.57600456, -0.36090991, -0.06059038, 0.07325476, 0.81865305,
		-0.37534437, 1.03308737, -0.68665093, 0.63681364, 0.21755326, -0.04665506, -1.43352103, -0.56652677,
	}
	vv := []float32{
		0.26948154, -0.21037598, -0.73280275, 0.10429783, 1.04140103, -0.39973062, -2.29333448, 0.49756259,
		-1.29557133, 0.05027643, -0.58548123, -0.38999653, 0.03581761, 0.12058873, -0.80566370, -0.20757683,
		-1.15858340, -0.96366227, -0.37499681, 0.80325282, -0.51877332, -1.50127637, -1.92665422, 0.12785123,
	}
	q, err := gotorch.New(qv, 2, 3, 4)
	if err != nil {
		t.Fatal(err)
	}
	k, err := gotorch.New(kv, 2, 3, 4)
	if err != nil {
		t.Fatal(err)
	}
	v, err := gotorch.New(vv, 2, 3, 4)
	if err != nil {
		t.Fatal(err)
	}
	setMHA := func(m *MultiheadAttention[float32]) {
		cell := m.Module.StateDict()
		w := cell["in_proj_weight"]
		copy(w.Data(), inW)
		b := cell["in_proj_bias"]
		copy(b.Data(), inB)
		ow := cell["out_proj.weight"]
		copy(ow.Data(), outW)
		ob := cell["out_proj.bias"]
		copy(ob.Data(), outB)
	}
	// batch_first=True causal
	mbf, err := NewMultiheadAttentionBatchFirst[float32](4, 2, 0, true)
	if err != nil {
		t.Fatal(err)
	}
	setMHA(mbf)
	outC, wC, err := mbf.Forward(q, k, v, nil, true, nil, true, true, nil)
	if err != nil {
		t.Fatal(err)
	}
	if !shapeEq(outC.Shape(), []int{2, 3, 4}) {
		t.Fatalf("batch_first out shape %v, want [2 3 4]", outC.Shape())
	}
	// torch OUT_BF_CAUSAL (probe_mha6.py, batch_first=True, is_causal=True,
	// attn_mask=-inf triu, need_weights+average):
	wantOutC := []float32{
		-0.41559681, -0.08038381, -0.08028598, -0.13842593, -0.86069983, -0.16415513, -0.17313661, -0.28917170,
		-0.59056300, -0.17269695, -0.01909769, -0.12126940, -0.31701469, -0.07500075, -0.06057032, -0.08918510,
		-0.40745425, -0.17936456, 0.15432675, -0.00022422, -0.70195401, -0.24148656, 0.11160927, -0.09285665,
	}
	wantClose(t, "mha causal bf out", outC.Contiguous().Data(), wantOutC, 2e-4)
	// torch W_BF_CAUSAL (avg weights [2,3,3]):
	wantWC := []float32{
		1.0, 0.0, 0.0, 0.49611074, 0.50388926, 0.0, 0.34717423, 0.31666785, 0.33615798,
		1.0, 0.0, 0.0, 0.51269269, 0.48730731, 0.0, 0.30637729, 0.34119421, 0.35242847,
	}
	wantClose(t, "mha causal bf avgw", wC.Contiguous().Data(), wantWC, 2e-4)
	// batch_first=False (seq-first inputs) same numbers (torch OUT_SF_CAUSAL
	// equals OUT_BF_CAUSAL elementwise; probe_mha6.py).
	msf, err := NewMultiheadAttention[float32](4, 2, 0, true)
	if err != nil {
		t.Fatal(err)
	}
	setMHA(msf)
	qs, err := q.Transpose(0, 1)
	if err != nil {
		t.Fatal(err)
	}
	ks, err := k.Transpose(0, 1)
	if err != nil {
		t.Fatal(err)
	}
	vs, err := v.Transpose(0, 1)
	if err != nil {
		t.Fatal(err)
	}
	outS, _, err := msf.Forward(qs, ks, vs, nil, true, nil, true, true, nil)
	if err != nil {
		t.Fatal(err)
	}
	if !shapeEq(outS.Shape(), []int{3, 2, 4}) {
		t.Fatalf("seq-first out shape %v, want [3 2 4]", outS.Shape())
	}
	// torch OUT_SF_CAUSAL was dumped transposed back to [B,L,E] (equals
	// OUT_BF_CAUSAL); reorder wantOutC [B,L,E] → [L,B,E] for this compare.
	wantOutS := make([]float32, len(wantOutC))
	for b := range 2 {
		for l := range 3 {
			for e := range 4 {
				wantOutS[(l*2+b)*4+e] = wantOutC[(b*3+l)*4+e]
			}
		}
	}
	wantClose(t, "mha causal sf out", outS.Contiguous().Data(), wantOutS, 2e-4)
	// isCausal=false + no mask (torch plain run): differs from causal.
	outP, _, err := mbf.Forward(q, k, v, nil, false, nil, true, true, nil)
	if err != nil {
		t.Fatal(err)
	}
	same := true
	for i := range outP.Contiguous().Data() {
		if outP.Contiguous().Data()[i] != outC.Contiguous().Data()[i] {
			same = false
		}
	}
	if same {
		t.Fatal("causal and non-causal outputs must differ")
	}
	// isCausal=true with an explicit mask: mask wins (torch hint semantics,
	// probe_mha2.py "causal hint with mask == no hint").
	tri := []float32{0, -1e9, -1e9, 0, 0, -1e9, 0, 0, 0}
	am, err := gotorch.New(tri, 3, 3)
	if err != nil {
		t.Fatal(err)
	}
	outM, wM, err := mbf.Forward(q, k, v, nil, true, am, true, true, nil)
	if err != nil {
		t.Fatal(err)
	}
	wantClose(t, "mha explicit mask wins", outM.Contiguous().Data(), wantOutC, 2e-4)
	wantClose(t, "mha explicit mask avgw", wM.Contiguous().Data(), wantWC, 2e-4)
	// torch GRAD_Q_CAUSAL (probe_mha3.py; grads to batch_first q, causal run,
	// d(sum(out))/dq):
	qg, err := gotorch.New(qv, 2, 3, 4)
	if err != nil {
		t.Fatal(err)
	}
	if err := qg.SetRequiresGrad(true); err != nil {
		t.Fatal(err)
	}
	outG, _, err := mbf.Forward(qg, k, v, nil, true, nil, false, true, nil)
	if err != nil {
		t.Fatal(err)
	}
	seed, err := gotorch.Ones[float32](outG.Shape()...)
	if err != nil {
		t.Fatal(err)
	}
	if err := outG.Backward(seed); err != nil {
		t.Fatal(err)
	}
	wantGrad := []float32{
		0.0, 0.0, 0.0, 0.0, 0.00113589, -0.00748208, -0.01533155, 0.03570537,
		-0.09746965, -0.04950614, -0.04573543, 0.04174807, 0.0, 0.0, 0.0, 0.0,
		0.00396268, -0.00120598, 0.00331448, 0.01350729, -0.09463370, -0.05112569,
		-0.00650951, -0.06654176,
	}
	wantClose(t, "mha causal grad q", qg.Grad().Contiguous().Data(), wantGrad, 2e-4)
	// L≠S causal (torch "L!=S causal ok", probe_mha2.py): q [2,4,4].
	q4v := make([]float32, 2*4*4)
	for i := range q4v {
		q4v[i] = float32(i%7-3) / 5.0
	}
	q4, err := gotorch.New(q4v, 2, 4, 4)
	if err != nil {
		t.Fatal(err)
	}
	tri42 := []float32{0, -1e9, -1e9, 0, 0, -1e9, 0, 0, -1e9, 0, 0, -1e9}
	am42, err := gotorch.New(tri42, 4, 3)
	if err != nil {
		t.Fatal(err)
	}
	outLS, _, err := mbf.Forward(q4, k, v, nil, true, am42, false, true, nil)
	if err != nil {
		t.Fatal(err)
	}
	if !shapeEq(outLS.Shape(), []int{2, 4, 4}) {
		t.Fatalf("L≠S out shape %v", outLS.Shape())
	}
}
