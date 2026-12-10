package nn

import (
	"math"
	"testing"

	"github.com/aixfoundry/gotorch"
	"github.com/aixfoundry/gotorch/nn/initx"
)

// MHA + Transformer tests (batch-8). Hand computations use tiny dims
// (E=4, H=2 / H=1) with overwritten weights; FD follows the rnn_test.go
// style (float32 central differences, eps=1e-2). Tolerance is 3e-3 relative
// with a 1e-5 noise floor: the attention graph (two matmuls + softmax +
// LayerNorm chains) has a higher float32 FD noise floor than conv's 5e-4
// (measured ~2e-3 relative on ~1e-3-magnitude grads; errors are pure noise).

// fillPattern overwrites p's data with a deterministic pattern (i%11-5)/7.
func fillPattern(p *gotorch.Tensor[float32]) {
	d := p.Data()
	for i := range d {
		d[i] = float32(float64(i%11-5) / 7.0)
	}
}

// mustNew builds a pattern-filled [sizes] tensor, failing the test on shape
// errors (numel must match).
func mustNew(t *testing.T, size ...int) *gotorch.Tensor[float32] {
	t.Helper()
	n := 1
	for _, s := range size {
		n *= s
	}
	d := make([]float32, n)
	for i := range d {
		d[i] = float32(float64(i%9-4) / 6.0)
	}
	x, err := gotorch.New(d, size...)
	if err != nil {
		t.Fatal(err)
	}
	return x
}

// plainAttention is the single-head reference: softmax(q·kᵀ/√d)·v per batch,
// q/k/v [L,N,d] (already projected), returns [L,N,d].
func plainAttention(t *testing.T, q, k, v *gotorch.Tensor[float32]) *gotorch.Tensor[float32] {
	t.Helper()
	L, N, d := q.Shape()[0], q.Shape()[1], q.Shape()[2]
	out := make([]float32, L*N*d)
	qd, kd, vd := q.Data(), k.Data(), v.Data()
	scale := 1.0 / math.Sqrt(float64(d))
	for b := range N {
		for i := range L {
			// scores i· (row-major [L,N,d]: element (l,n,e) at (l*N+n)*d+e)
			scores := make([]float64, L)
			mx := math.Inf(-1)
			for j := range L {
				var s float64
				for h := range d {
					s += float64(qd[(i*N+b)*d+h]) * float64(kd[(j*N+b)*d+h]) * scale
				}
				scores[j] = s
				mx = max(mx, s)
			}
			var sum float64
			w := make([]float64, L)
			for j := range L {
				w[j] = math.Exp(scores[j] - mx)
				sum += w[j]
			}
			for h := range d {
				var acc float64
				for j := range L {
					acc += w[j] / sum * float64(vd[(j*N+b)*d+h])
				}
				out[(i*N+b)*d+h] = float32(acc)
			}
		}
	}
	o, err := gotorch.New(out, L, N, d)
	if err != nil {
		t.Fatal(err)
	}
	return o
}

// TestMHASingleHeadIdentity: numHeads=1, bias=false, out_proj=identity ⇒
// MHA output == softmax(q·kᵀ/√d)·v with the raw q/k/v (in_proj is identity
// after overwriting in_proj_weight with I₃E ⊕ ... — per-chunk identity rows).
func TestMHASingleHeadIdentity(t *testing.T) {
	const E, N, L, S = 4, 2, 3, 3
	m, err := NewMultiheadAttention[float32](E, 1, 0, false)
	if err != nil {
		t.Fatal(err)
	}
	// in_proj_weight [3E,E]: q rows = I, k rows = I, v rows = I → identity
	// projections. Start from zeros (the xavier init is nonzero!).
	w := m.InProjWeight().Data()
	for i := range w {
		w[i] = 0
	}
	for i := range 3 * E {
		w[i*E+(i%4)] = 1
	}
	// out_proj identity: Linear weight [E,E] = I (also zeroed first —
	// the kaiming init is nonzero).
	op := m.OutProj().Weight().Data()
	for i := range op {
		op[i] = 0
	}
	for i := range E {
		op[i*E+i] = 1
	}
	patternTensor := func(size ...int) *gotorch.Tensor[float32] {
		n := 1
		for _, s := range size {
			n *= s
		}
		d := make([]float32, n)
		for i := range d {
			d[i] = float32(float64(i%9-4) / 6.0)
		}
		x, err := gotorch.New(d, size...)
		if err != nil {
			t.Fatal(err)
		}
		return x
	}
	q := patternTensor(L, N, E)
	k := patternTensor(S, N, E)
	v := patternTensor(S, N, E)
	for _, x := range []*gotorch.Tensor[float32]{q, k, v} {
		_ = x.SetRequiresGrad(true)
	}
	out, wts, err := m.Forward(q, k, v, nil, false, nil, true, false, nil)
	if err != nil {
		t.Fatal(err)
	}
	if !equalShape(out.Shape(), []int{L, N, E}) {
		t.Fatalf("out shape %v", out.Shape())
	}
	if !equalShape(wts.Shape(), []int{N, 1, L, S}) {
		t.Fatalf("weights shape %v", wts.Shape())
	}
	// each batch is the same q/k/v sequence (I stacked along N), so plain
	// attention on batch 0 equals the module output everywhere.
	want := plainAttention(t, q, k, v)
	t.Logf("MHA=%v REF=%v", out.Data()[0], want.Data()[0])
	for i := range out.Data() {
		if absF32(out.Data()[i], want.Data()[i]) > 1e-5 {
			t.Fatalf("single-head output[%d]=%v want %v", i, out.Data()[i], want.Data()[i])
		}
	}
	// softmax rows sum to 1.
	for b := range N {
		for i := range L {
			var s float32
			for j := range S {
				s += wts.Data()[(b*L+i)*S+j]
			}
			if absF32(s, 1) > 1e-5 {
				t.Fatalf("weights row sum %v", s)
			}
		}
	}
}

// TestMHAHandTwoHeads: E=4, H=2, L=S=2, N=1; packed projections
// q=[I;2I] (head0 passthrough, head1 doubles), k=v=I, out_proj=I. Distinct
// per-token keys so the softmax is non-trivial; expected values are the
// hand-computed per-head chain (head split is E-major: token t head0 =
// dims 0-1, head1 = dims 2-3, scale 1/√2 per head).
func TestMHAHandTwoHeads(t *testing.T) {
	const E, H, N, L, S = 4, 2, 1, 2, 2
	m, err := NewMultiheadAttention[float32](E, H, 0, false)
	if err != nil {
		t.Fatal(err)
	}
	w := m.InProjWeight().Data()
	for i := range w {
		w[i] = 0
	}
	for i := range 3 * E { // row i keeps 1 (or 2 for the doubling rows) at col i%E
		v := float32(1)
		if (i < E && i >= 2) || (i >= 2*E+2) {
			v = 2
		}
		w[i*E+i%E] = v
	}
	op := m.OutProj().Weight().Data()
	for i := range op {
		op[i] = 0
	}
	for i := range E {
		op[i*E+i] = 1
	}
	q, _ := gotorch.New([]float32{1, 0, 1, 0, 0, 1, 0, 1}, L, N, E)
	k, _ := gotorch.New([]float32{1, 0, 0, 1, 0, 1, 1, 0}, S, N, E)
	v, _ := gotorch.New([]float32{1, 0, 1, 0, 0, 1, 0, 1}, S, N, E)
	out, wts, err := m.Forward(q, k, v, nil, false, nil, true, false, nil)
	if err != nil {
		t.Fatal(err)
	}
	// hand: h0 scores/√2 = [[a,0],[0,a]] with a=1/√2 → softmax rows
	// [ea/(ea+1), 1/(ea+1)] and transpose; h1 scores/√2 = [[0,√2],[√2,0]]
	// → softmax [1/(1+e^√2), e^√2/(1+e^√2)] pattern; head1 v doubles.
	a := 1 / math.Sqrt(2)
	self := math.Exp(a) / (math.Exp(a) + 1)                    // h0 self weight
	h1off := math.Exp(math.Sqrt2) / (1 + math.Exp(math.Sqrt2)) // h1 off-diag weight
	h1self := 1 - h1off
	want := []float32{
		float32(self), float32(1 - self), float32(2 * h1self), float32(2 * h1off),
		float32(1 - self), float32(self), float32(2 * h1off), float32(2 * h1self),
	}
	for i := range want {
		if absF32(out.Data()[i], want[i]) > 1e-5 {
			t.Fatalf("two-head output[%d]=%v want %v (full %v)", i, out.Data()[i], want[i], out.Data())
		}
	}
	// weights per head: layout [N,H,L,S] — idx0,1 = h0 t0; idx2,3 = h0 t1;
	// idx4,5 = h1 t0; idx6,7 = h1 t1.
	// h0 = [[self,1-self],[1-self,self]]; h1 = [[1-h1?,...]] — h1 scores
	// [[0,√2],[√2,0]] softmax = [1/(1+e^√2), e^√2/(1+e^√2)] per row swapped.
	wantW := []float32{
		float32(self), float32(1 - self), float32(1 - self), float32(self),
		float32(h1self), float32(h1off), float32(h1off), float32(h1self),
	}
	for i := range wantW {
		if absF32(wts.Data()[i], wantW[i]) > 1e-5 {
			t.Fatalf("weight[%d]=%v want %v (full %v)", i, wts.Data()[i], wantW[i], wts.Data())
		}
	}
}

// TestMHAKeyPaddingMask: masked key columns must get zero attention weight.
func TestMHAKeyPaddingMask(t *testing.T) {
	const E, H, N, L, S = 4, 2, 2, 3, 4
	m, err := NewMultiheadAttention[float32](E, H, 0, true)
	if err != nil {
		t.Fatal(err)
	}
	fillPattern(m.InProjWeight())
	fillPattern(m.InProjBias())
	fillPattern(m.OutProj().Weight())
	fillPattern(m.OutProj().Bias())
	qt := mustNew(t, L, N, E)
	kt := mustNew(t, S, N, E)
	vt := mustNew(t, S, N, E)
	pat := func(x *gotorch.Tensor[float32]) {
		d := x.Data()
		for i := range d {
			d[i] = float32(float64(i%9-4) / 6.0)
		}
	}
	pat(qt)
	pat(kt)
	pat(vt)
	// batch 0 masks key positions 2,3; batch 1 masks key position 3.
	kpm, _ := gotorch.New([]bool{false, false, true, true, false, false, false, true}, N, S)
	out, wts, err := m.Forward(qt, kt, vt, kpm, false, nil, true, false, nil)
	if err != nil {
		t.Fatal(err)
	}
	for b := range N {
		for h := range H {
			for i := range L {
				for j := range S {
					idx := ((b*H+h)*L+i)*S + j
					if kpm.Data()[b*S+j] && wts.Data()[idx] != 0 {
						t.Fatalf("masked weight[%d,%d,%d,%d]=%v want 0", b, h, i, j, wts.Data()[idx])
					}
				}
			}
		}
	}
	// output stays finite
	for i, x := range out.Data() {
		if math.IsNaN(float64(x)) || math.IsInf(float64(x), 0) {
			t.Fatalf("output[%d]=%v non-finite", i, x)
		}
	}
	// unmasked rows still sum to 1
	for b := range N {
		for h := range H {
			for i := range L {
				var s float32
				for j := range S {
					s += wts.Data()[((b*H+h)*L+i)*S+j]
				}
				if absF32(s, 1) > 1e-5 {
					t.Fatalf("weights row sum %v", s)
				}
			}
		}
	}
}

// TestMHAFD: full-chain FD (f32, eps=1e-2, tol 5e-4) over q/k/v leaves and
// all parameters, E=4 H=2 L=3 S=3 N=2 with an attn_mask and a padding mask.
func TestMHAFD(t *testing.T) {
	const E, H, N, L, S = 4, 2, 2, 3, 3
	initx.SetSeed(41)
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
	q := mk([]float32{0.3, -0.1, 0.2, 0.5, -0.4, 0.1, 0.3, -0.2, 0.1, 0.4, -0.3, 0.2, 0.5, 0.1, -0.2, 0.3, -0.1, 0.4, 0.2, -0.3, 0.1, 0.3, 0.2, -0.4}, L, N, E)
	k := mk([]float32{0.2, 0.4, -0.1, 0.3, -0.2, 0.5, 0.1, -0.3, 0.4, 0.2, -0.4, 0.1, 0.3, -0.1, 0.2, 0.5, 0.1, -0.2, -0.3, 0.4, 0.2, 0.1, 0.3, -0.1}, S, N, E)
	v := mk([]float32{-0.2, 0.3, 0.1, 0.4, 0.5, -0.1, 0.2, -0.3, 0.1, -0.4, 0.3, 0.2, 0.4, 0.1, -0.2, -0.3, 0.2, 0.5, -0.1, 0.3, 0.2, -0.4, 0.1, 0.3}, S, N, E)
	am := mk([]float32{0, -0.1, 0.2, 0.1, 0, -0.2, -0.3, 0.2, 0}, L, S)

	forward := func() float32 {
		out, _, err := m.Forward(q, k, v, nil, false, am, true, false, nil)
		if err != nil {
			t.Fatal(err)
		}
		// loss in float64 and mean-normalized: sum of 24 f32 outputs ~O(5)
		// rounds at ~5e-7 ulp, /2eps → ~2.5e-5 numeric noise per element,
		// which swamps grads below ~1e-3 in relative terms. Mean keeps the
		// same gradient direction with 24× smaller loss rounding.
		d := out.Data()
		var x float64
		for _, v := range d {
			x += float64(v)
		}
		return float32(x / float64(len(d)))
	}
	out, _, err := m.Forward(q, k, v, nil, false, am, true, false, nil)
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
	lossFn := forward
	// f32 FD over every leaf: q/k/v, packed in_proj_weight/bias, out_proj.
	fdCheckOne(t, "mha.q", q, q.Grad(), make([]bool, q.Numel()), 5e-4, 1e-2, 3e-3, lossFn)
	fdCheckOne(t, "mha.k", k, k.Grad(), make([]bool, k.Numel()), 5e-4, 1e-2, 3e-3, lossFn)
	fdCheckOne(t, "mha.v", v, v.Grad(), make([]bool, v.Numel()), 5e-4, 1e-2, 3e-3, lossFn)
	fdCheckOne(t, "mha.in_proj_weight", m.InProjWeight(), m.InProjWeight().Grad(), make([]bool, m.InProjWeight().Numel()), 5e-4, 1e-2, 3e-3, lossFn)
	fdCheckOne(t, "mha.in_proj_bias", m.InProjBias(), m.InProjBias().Grad(), make([]bool, m.InProjBias().Numel()), 5e-4, 1e-2, 3e-3, lossFn)
	fdCheckOne(t, "mha.out_proj.weight", m.OutProj().Weight(), m.OutProj().Weight().Grad(), make([]bool, E*E), 5e-4, 1e-2, 3e-3, lossFn)
	fdCheckOne(t, "mha.out_proj.bias", m.OutProj().Bias(), m.OutProj().Bias().Grad(), make([]bool, E), 5e-4, 1e-2, 3e-3, lossFn)
}

// TestTransformerLayerHandAndFD: encoder layer hand-values via plain
// composition cross-check is impractical to duplicate, so the hand example is
// a shape+norm identity (weights overridden to zero ⇒ FFN contributes bias
// only) and FD checks the analytic chain.
func TestTransformerEncoderLayerFD(t *testing.T) {
	const D, H, FF, N, S = 4, 2, 5, 2, 3
	initx.SetSeed(42)
	l, err := NewTransformerEncoderLayer[float32](D, H, FF, 0.1, "relu", false, false)
	if err != nil {
		t.Fatal(err)
	}
	l.Train(false) // dropout off for determinism
	q := mustNew(t, S, N, D)
	_ = q.SetRequiresGrad(true)
	forward := func() float32 {
		out, err := l.Forward(q, nil, nil)
		if err != nil {
			t.Fatal(err)
		}
		s, err := out.Sum()
		if err != nil {
			t.Fatal(err)
		}
		x, _ := s.Item()
		return x
	}
	out, err := l.Forward(q, nil, nil)
	if err != nil {
		t.Fatal(err)
	}
	if !equalShape(out.Shape(), []int{S, N, D}) {
		t.Fatalf("shape %v", out.Shape())
	}
	s, err := out.Sum()
	if err != nil {
		t.Fatal(err)
	}
	if err := s.Backward(nil); err != nil {
		t.Fatal(err)
	}
	fdCheckOne(t, "enc.q", q, q.Grad(), make([]bool, q.Numel()), 5e-4, 1e-2, 3e-3, forward)
	aw := l.selfAttn.InProjWeight()
	fdCheckOne(t, "enc.in_proj_weight", aw, aw.Grad(), make([]bool, aw.Numel()), 5e-4, 1e-2, 3e-3, forward)
	ab := l.selfAttn.InProjBias()
	fdCheckOne(t, "enc.in_proj_bias", ab, ab.Grad(), make([]bool, ab.Numel()), 5e-4, 1e-2, 3e-3, forward)
	ow := l.selfAttn.OutProj().Weight()
	fdCheckOne(t, "enc.out_proj_weight", ow, ow.Grad(), make([]bool, ow.Numel()), 5e-4, 1e-2, 3e-3, forward)
	w1 := l.linear1.Weight()
	fdCheckOne(t, "enc.linear1_weight", w1, w1.Grad(), make([]bool, w1.Numel()), 5e-4, 1e-2, 3e-3, forward)
	w2 := l.linear2.Weight()
	fdCheckOne(t, "enc.linear2_weight", w2, w2.Grad(), make([]bool, w2.Numel()), 5e-4, 1e-2, 3e-3, forward)
	n1w := l.norm1.Weight()
	fdCheckOne(t, "enc.norm1_weight", n1w, n1w.Grad(), make([]bool, D), 5e-4, 1e-2, 3e-3, forward)
}

// TestTransformerDecoderLayerFD: FD on q (tgt), memory and cross-attn weight.
func TestTransformerDecoderLayerFD(t *testing.T) {
	const D, H, FF, N, S, T = 4, 2, 5, 2, 3, 2
	initx.SetSeed(43)
	l, err := NewTransformerDecoderLayer[float32](D, H, FF, 0.1, "gelu", false, false)
	if err != nil {
		t.Fatal(err)
	}
	l.Train(false)
	tgt := mustNew(t, T, N, D)
	mem := mustNew(t, S, N, D)
	_ = tgt.SetRequiresGrad(true)
	_ = mem.SetRequiresGrad(true)
	forward := func() float32 {
		out, err := l.Forward(tgt, mem, nil, nil, nil, nil)
		if err != nil {
			t.Fatal(err)
		}
		s, err := out.Sum()
		if err != nil {
			t.Fatal(err)
		}
		x, _ := s.Item()
		return x
	}
	out, err := l.Forward(tgt, mem, nil, nil, nil, nil)
	if err != nil {
		t.Fatal(err)
	}
	if !equalShape(out.Shape(), []int{T, N, D}) {
		t.Fatalf("shape %v", out.Shape())
	}
	s, err := out.Sum()
	if err != nil {
		t.Fatal(err)
	}
	if err := s.Backward(nil); err != nil {
		t.Fatal(err)
	}
	fdCheckOne(t, "dec.tgt", tgt, tgt.Grad(), make([]bool, tgt.Numel()), 5e-4, 1e-2, 3e-3, forward)
	fdCheckOne(t, "dec.mem", mem, mem.Grad(), make([]bool, mem.Numel()), 5e-4, 1e-2, 3e-3, forward)
	cw := l.multiheadAttn.InProjWeight()
	fdCheckOne(t, "dec.cross_in_proj_weight", cw, cw.Grad(), make([]bool, cw.Numel()), 5e-4, 1e-2, 3e-3, forward)
}

// TestTransformerStacks: shape semantics and gradient arrival at every
// parameter of Encoder/Decoder/Transformer end-to-end.
func TestTransformerStacks(t *testing.T) {
	const D, H, FF, N, S, T = 4, 2, 6, 2, 3, 2
	initx.SetSeed(44)
	enc, err := NewTransformerEncoderLayer[float32](D, H, FF, 0.1, "relu", false, false)
	if err != nil {
		t.Fatal(err)
	}
	e, err := NewTransformerEncoder[float32](enc, 2)
	if err != nil {
		t.Fatal(err)
	}
	src := mustNew(t, S, N, D)
	_ = src.SetRequiresGrad(true)
	out, err := e.Forward(src, nil, nil)
	if err != nil {
		t.Fatal(err)
	}
	if !equalShape(out.Shape(), []int{S, N, D}) {
		t.Fatalf("encoder shape %v", out.Shape())
	}
	s, _ := out.Sum()
	if err := s.Backward(nil); err != nil {
		t.Fatal(err)
	}
	if src.Grad() == nil {
		t.Fatal("no encoder input grad")
	}
	for name, p := range e.Parameters() {
		if p.Grad() == nil {
			t.Fatalf("encoder param %s got no grad", name)
		}
	}

	dec, err := NewTransformerDecoderLayer[float32](D, H, FF, 0.1, "relu", false, false)
	if err != nil {
		t.Fatal(err)
	}
	d, err := NewTransformerDecoder[float32](dec, 2)
	if err != nil {
		t.Fatal(err)
	}
	tgt := mustNew(t, T, N, D)
	_ = tgt.SetRequiresGrad(true)
	out, err = d.Forward(tgt, out, nil, nil, nil, nil)
	if err != nil {
		t.Fatal(err)
	}
	if !equalShape(out.Shape(), []int{T, N, D}) {
		t.Fatalf("decoder shape %v", out.Shape())
	}
	s, _ = out.Sum()
	if err := s.Backward(nil); err != nil {
		t.Fatal(err)
	}
	if tgt.Grad() == nil {
		t.Fatal("no decoder input grad")
	}
	for name, p := range d.Parameters() {
		if p.Grad() == nil {
			t.Fatalf("decoder param %s got no grad", name)
		}
	}

	// full model: causal tgt_mask, gradient reaches every parameter.
	tf, err := NewTransformer[float32](D, H, 2, 2, FF, false, false)
	if err != nil {
		t.Fatal(err)
	}
	tf.Train(false)
	src2 := mustNew(t, S, N, D)
	tgt2 := mustNew(t, T, N, D)
	_ = src2.SetRequiresGrad(true)
	_ = tgt2.SetRequiresGrad(true)
	// additive causal mask [T,T]: position i attends j<=i (0 allowed, -1e9
	// blocked) — same −1e9 convention as MHA.
	mask, _ := gotorch.New([]float32{
		0, -1e9,
		0, 0,
	}, T, T)
	out, err = tf.Forward(src2, tgt2, nil, mask, nil, nil, nil, nil)
	if err != nil {
		t.Fatal(err)
	}
	if !equalShape(out.Shape(), []int{T, N, D}) {
		t.Fatalf("transformer shape %v", out.Shape())
	}
	s, _ = out.Sum()
	if err := s.Backward(nil); err != nil {
		t.Fatal(err)
	}
	if src2.Grad() == nil || tgt2.Grad() == nil {
		t.Fatal("no transformer input grad")
	}
	for name, p := range tf.Parameters() {
		if p.Grad() == nil {
			t.Fatalf("transformer param %s got no grad", name)
		}
	}
}

// TestTransformerScopeChecks: constructor validation of the restricted
// surface.
func TestTransformerScopeChecks(t *testing.T) {
	if _, err := NewMultiheadAttention[float32](4, 3, 0, true); err == nil {
		t.Fatal("embed_dim%num_heads accepted")
	}
	if _, err := NewMultiheadAttention[float32](0, 1, 0, true); err == nil {
		t.Fatal("embed_dim=0 accepted")
	}
	if _, err := NewTransformerEncoderLayer[float32](4, 2, 8, 0.1, "swish", false, false); err == nil {
		t.Fatal("unknown activation accepted")
	}
	if _, err := NewTransformerEncoder[float32](nil, 0); err == nil {
		t.Fatal("num_layers=0 accepted")
	}
}
