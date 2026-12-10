package nn

import (
	"testing"

	"github.com/aixfoundry/gotorch"
	"github.com/aixfoundry/gotorch/nn/initx"
)

// BatchFirst + norm_first (pre-LN) tests for the transformer family
// (transformer.py:938-948 encoder, 1119-1140 decoder branches; batch_first
// per transformer.py:688-696).

// TestTransformerLayerPreLN: norm_first forward ≠ post-norm forward on the
// same weights (LN inside vs outside the residual), and pre-LN is stable
// when both LN weight/bias are zero → x + attn(ln(x)) with ln = identity
// (weight 1, bias 0) equals post-norm only if norms were outside… the
// deterministic assertion: pre-LN output at norm γ=1,β=0 matches hand math
// with attn/ff zeroed (sa = out_proj bias 0 → 0, ff = linear2 bias 0 → 0):
// x_out = x + 0 + 0 = x. Post-norm with zeroed attn/ff gives
// norm1(x), norm2(...) ≠ x.
func TestTransformerLayerPreLN(t *testing.T) {
	const D, H, FF, N, S = 4, 2, 6, 2, 3
	build := func(normFirst bool) *TransformerEncoderLayer[float32] {
		l, err := NewTransformerEncoderLayer[float32](D, H, FF, 0.0, "relu", false, normFirst)
		if err != nil {
			t.Fatal(err)
		}
		l.Train(false)
		// zero every parameter → attn output 0 (out_proj zeroed), ff output 0.
		for _, p := range l.Parameters() {
			zeroF32(p.Data())
		}
		return l
	}
	x := mustNew(t, S, N, D)
	fillSeq(x, 0.25)
	pre := build(true)
	outPre, err := pre.Forward(x, nil, nil)
	if err != nil {
		t.Fatal(err)
	}
	// pre-LN with zero attn/ff: x = x + sa(ln1(x)) = x + 0; x = x + ff(ln2(x)) = x.
	wantVec(t, "preln", outPre, x.Data(), 1e-7)

	post := build(false)
	outPost, err := post.Forward(x, nil, nil)
	if err != nil {
		t.Fatal(err)
	}
	same := true
	for i := range outPre.Data() {
		if outPre.Data()[i] != outPost.Data()[i] {
			same = false
		}
	}
	if same {
		t.Fatal("pre-LN and post-norm must differ on identical weights")
	}
	// post-norm zeroed: norm1(x + 0) with γ=β=0 → 0, then norm2 → 0.
	wantVec(t, "postnorm", outPost, rep(0, S*N*D), 1e-7)
}

// TestTransformerBatchFirstLayerEquivalence: batch_first layer equals the
// seq-first layer on transposed input (same weights).
func TestTransformerBatchFirstLayerEquivalence(t *testing.T) {
	const D, H, FF, N, S = 4, 2, 6, 2, 3
	initx.SetSeed(101)
	seqLayer, err := NewTransformerEncoderLayer[float32](D, H, FF, 0.1, "relu", false, false)
	if err != nil {
		t.Fatal(err)
	}
	seqLayer.Train(false)
	bfLayer, err := NewTransformerEncoderLayer[float32](D, H, FF, 0.1, "relu", true, false)
	if err != nil {
		t.Fatal(err)
	}
	bfLayer.Train(false)
	// deep-copy every parameter including child modules (out_proj).
	for name, sp := range seqLayer.modulePtr().Parameters() {
		dp, ok := paramName(bfLayer.modulePtr(), name)
		if !ok {
			t.Fatalf("missing bf param %s", name)
		}
		copy(dp.Data(), sp.Data())
	}
	xs := mustNew(t, S, N, D)
	fillSeq(xs, 0.1)
	xb, err := xs.Transpose(0, 1)
	if err != nil {
		t.Fatal(err)
	}
	outS, err := seqLayer.Forward(xs, nil, nil)
	if err != nil {
		t.Fatal(err)
	}
	outB, err := bfLayer.Forward(xb.Contiguous(), nil, nil)
	if err != nil {
		t.Fatal(err)
	}
	outBt, err := outB.Transpose(0, 1)
	if err != nil {
		t.Fatal(err)
	}
	if !equalShape(outB.Shape(), []int{N, S, D}) {
		t.Fatalf("batch-first out %v", outB.Shape())
	}
	wantVec(t, "bf_layer", outBt.Contiguous(), outS.Data(), 1e-6)
}

// TestTransformerPreLNBatchFirstFD: combined pre-LN + batch_first FD on the
// encoder layer over q and two weights (dropout off via eval).
func TestTransformerPreLNBatchFirstFD(t *testing.T) {
	const D, H, FF, N, S = 4, 2, 6, 2, 3
	initx.SetSeed(102)
	l, err := NewTransformerEncoderLayer[float32](D, H, FF, 0.1, "gelu", true, true)
	if err != nil {
		t.Fatal(err)
	}
	l.Train(false)
	q := mustNew(t, N, S, D)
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
		v, _ := s.Item()
		return v
	}
	out, err := l.Forward(q, nil, nil)
	if err != nil {
		t.Fatal(err)
	}
	if !equalShape(out.Shape(), []int{N, S, D}) {
		t.Fatalf("shape %v", out.Shape())
	}
	s, _ := out.Sum()
	if err := s.Backward(nil); err != nil {
		t.Fatal(err)
	}
	// eps=5e-3: the pre-LN+bf graph is one LN deeper than post-norm; 1e-2 sits
	// past the float32 FD sweet spot (measured O(eps²) convergence to the
	// analytic value in an eps sweep).
	fdCheckOne(t, "preln_bf.q", q, q.Grad(), make([]bool, q.Numel()), 5e-4, 5e-3, 3e-3, forward)
	w1 := l.linear1.Weight()
	fdCheckOne(t, "preln_bf.linear1_w", w1, w1.Grad(), make([]bool, w1.Numel()), 5e-4, 5e-3, 3e-3, forward)
	nw := l.norm1.Weight()
	fdCheckOne(t, "preln_bf.norm1_w", nw, nw.Grad(), make([]bool, nw.Numel()), 5e-4, 5e-3, 3e-3, forward)
}

// TestTransformerFullPreLNBatchFirst: end-to-end Transformer with
// batch_first + norm_first: shapes, mask passthrough, grads everywhere.
func TestTransformerFullPreLNBatchFirst(t *testing.T) {
	const D, H, FF, N, S, T = 4, 2, 6, 2, 3, 2
	initx.SetSeed(103)
	tf, err := NewTransformer[float32](D, H, 2, 2, FF, true, true)
	if err != nil {
		t.Fatal(err)
	}
	tf.Train(false)
	src := mustNew(t, N, S, D)
	tgt := mustNew(t, N, T, D)
	_ = src.SetRequiresGrad(true)
	_ = tgt.SetRequiresGrad(true)
	mask, _ := gotorch.New([]float32{
		0, -1e9,
		0, 0,
	}, T, T)
	out, err := tf.Forward(src, tgt, nil, mask, nil, nil, nil, nil)
	if err != nil {
		t.Fatal(err)
	}
	if !equalShape(out.Shape(), []int{N, T, D}) {
		t.Fatalf("transformer bf out %v", out.Shape())
	}
	s, _ := out.Sum()
	if err := s.Backward(nil); err != nil {
		t.Fatal(err)
	}
	if src.Grad() == nil || tgt.Grad() == nil {
		t.Fatal("no bf/pre-LN input grad")
	}
	for name, p := range tf.Parameters() {
		if p.Grad() == nil {
			t.Fatalf("param %s got no grad", name)
		}
	}
	// Decoder layer batch-first shape check.
	dl, err := NewTransformerDecoderLayer[float32](D, H, FF, 0.0, "relu", true, true)
	if err != nil {
		t.Fatal(err)
	}
	dl.Train(false)
	dout, err := dl.Forward(tgt, src, nil, nil, nil, nil)
	if err != nil {
		t.Fatal(err)
	}
	if !equalShape(dout.Shape(), []int{N, T, D}) {
		t.Fatalf("decoder bf out %v", dout.Shape())
	}
}

// paramName finds a parameter by dotted name (Parameters order).
func paramName(m *Module[float32], want string) (*gotorch.Tensor[float32], bool) {
	for name, p := range m.Parameters() {
		if name == want {
			return p, true
		}
	}
	return nil, false
}

// zeroF32 fills the slice with 0.
func zeroF32(d []float32) {
	for i := range d {
		d[i] = 0
	}
}

// fillSeq writes v*sin(i) style deterministic values.
func fillSeq(x *gotorch.Tensor[float32], amp float32) {
	d := x.Data()
	for i := range d {
		d[i] = amp * float32(1+((i*37)%11)) * 0.1
	}
}

// rep builds a constant slice.
func rep(v float32, n int) []float32 {
	out := make([]float32, n)
	for i := range out {
		out[i] = v
	}
	return out
}
