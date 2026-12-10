package nn

import (
	"math"
	"testing"

	"github.com/aixfoundry/gotorch"
)

// asmFixedWeights loads the pinned weights for the in=4, nClasses=8,
// cutoffs=[4] layout (torch 2.12.1 probe session; head [5,4], tail [1,4]→
// [4,1] with hsz=floor(4/4)=1, osz=4).
func asmFixedWeights(t *testing.T, m *AdaptiveLogSoftmaxWithLoss[float32]) {
	t.Helper()
	hw := []float32{0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 1.0, 0.1, 0.2, 0.3, 0.2, 0.9, 0.1, 0.4, 0.3, 0.3, 0.3, 0.3}
	copy(m.head.weight.Data(), hw)
	copy(m.tail[0].i2h.weight.Data(), []float32{0.4, -0.2, 0.1, 0.5})
	copy(m.tail[0].h2o.weight.Data(), []float32{0.2, 0.1, -0.3, 0.6})
}

// asmX builds the pinned input [4,4] (fixed probe values, torch session).
func asmX() *gotorch.Tensor[float32] {
	x, _ := gotorch.New([]float32{
		1.0, -1.0, 0.5, 0.25,
		0.3, 0.7, -0.2, 1.0,
		0.1, 0.1, 0.1, 0.1,
		-0.5, 0.2, 0.8, -0.3,
	}, 4, 4)
	return x
}

// TestAdaptiveLogSoftmax covers the 1-cluster layout: shape pins, forward
// loss/output values, log_prob and predict, autograd gradient pins (torch
// 2.12.1 reference), error paths and FD over every parameter group.
func TestAdaptiveLogSoftmax(t *testing.T) {
	t.Run("layout", func(t *testing.T) {
		m, err := NewAdaptiveLogSoftmaxWithLoss[float32](4, 8, []int64{4}, 4.0, false)
		if err != nil {
			t.Fatal(err)
		}
		// torch pin: shortlist 4, n_clusters 1, head_size 5, head [5,4],
		// tail i2h [1,4], tail h2o [4,1], cutoffsEx [4,8]
		if m.ShortlistSize != 4 || m.NClusters != 1 || m.HeadSize != 5 {
			t.Fatalf("sizes %d/%d/%d want 4/1/5", m.ShortlistSize, m.NClusters, m.HeadSize)
		}
		if !equalShape(m.head.weight.Shape(), []int{5, 4}) {
			t.Fatalf("head %v want [5 4]", m.head.weight.Shape())
		}
		if !equalShape(m.tail[0].i2h.weight.Shape(), []int{1, 4}) {
			t.Fatalf("i2h %v want [1 4]", m.tail[0].i2h.weight.Shape())
		}
		if !equalShape(m.tail[0].h2o.weight.Shape(), []int{4, 1}) {
			t.Fatalf("h2o %v want [4 1]", m.tail[0].h2o.weight.Shape())
		}
		if len(m.Cutoffs) != 1 || m.Cutoffs[0] != 4 {
			t.Fatalf("Cutoffs %v want [4]", m.Cutoffs)
		}
		// head_bias=true registers a [5] bias
		mb, _ := NewAdaptiveLogSoftmaxWithLoss[float32](4, 8, []int64{4}, 4.0, true)
		if !equalShape(mb.head.bias.Shape(), []int{5}) {
			t.Fatalf("bias %v want [5]", mb.head.bias.Shape())
		}
		// parameters register under head./tail. keys
		names := map[string]bool{}
		for k := range m.Parameters() {
			names[k] = true
		}
		for _, want := range []string{"head.weight", "0.0.weight", "0.1.weight"} {
			if !names[want] {
				t.Fatalf("parameter %q missing (have %v)", want, names)
			}
		}
		// two clusters: in=16, nClasses=12, cutoffs=[4,8] → tail shapes
		// (probe: [4,16]/[4,4] and [1,16]/[4,1])
		m2, _ := NewAdaptiveLogSoftmaxWithLoss[float32](16, 12, []int64{4, 8}, 4.0, false)
		if m2.NClusters != 2 || m2.HeadSize != 6 {
			t.Fatalf("2cl sizes %d/%d", m2.NClusters, m2.HeadSize)
		}
		if !equalShape(m2.tail[0].i2h.weight.Shape(), []int{4, 16}) || !equalShape(m2.tail[0].h2o.weight.Shape(), []int{4, 4}) {
			t.Fatalf("2cl tail0 %v/%v", m2.tail[0].i2h.weight.Shape(), m2.tail[0].h2o.weight.Shape())
		}
		if !equalShape(m2.tail[1].i2h.weight.Shape(), []int{1, 16}) || !equalShape(m2.tail[1].h2o.weight.Shape(), []int{4, 1}) {
			t.Fatalf("2cl tail1 %v/%v", m2.tail[1].i2h.weight.Shape(), m2.tail[1].h2o.weight.Shape())
		}
	})

	t.Run("forwardPins", func(t *testing.T) {
		m, _ := NewAdaptiveLogSoftmaxWithLoss[float32](4, 8, []int64{4}, 4.0, false)
		asmFixedWeights(t, m)
		x := asmX()
		// targets [0,2] shortlist, [5,7] in cluster 0 (torch pins)
		out, err := m.Forward(x, []int64{0, 2, 5, 7})
		if err != nil {
			t.Fatal(err)
		}
		wantOut := []float32{-1.86349, -1.820619, -3.041604, -3.098351}
		for i, w := range wantOut {
			if absF32(out.Output.Data()[i], w) > 1e-5 {
				t.Fatalf("out[%d]=%v want %v", i, out.Output.Data()[i], w)
			}
		}
		if v, _ := out.Loss.Item(); absF32(v, 2.456016) > 1e-5 {
			t.Fatalf("loss %v want 2.456016", v)
		}
		// head-only targets: loss = mean(−head_logprob[target]) (torch pin
		// semantics re-verified against the same weights, values recomputed)
		out2, err := m.Forward(x, []int64{0, 2, 3, 1})
		if err != nil {
			t.Fatal(err)
		}
		var sum float64
		for _, v := range out2.Output.Data() {
			sum += float64(v)
		}
		if v, _ := out2.Loss.Item(); absF32(v, float32(-sum/4)) > 1e-6 {
			t.Fatalf("head-only loss %v want %v", v, -sum/4)
		}
	})

	t.Run("logProbPredict", func(t *testing.T) {
		m, _ := NewAdaptiveLogSoftmaxWithLoss[float32](4, 8, []int64{4}, 4.0, false)
		asmFixedWeights(t, m)
		x := asmX()
		lp, err := m.FullLogProb(x)
		if err != nil {
			t.Fatal(err)
		}
		if !equalShape(lp.Shape(), []int{4, 8}) {
			t.Fatalf("logprob shape %v", lp.Shape())
		}
		// torch pin row0: [-1.86349, -1.56349, -0.93849, -2.56349, -3.166653,
		// -3.244153, -3.554152, -2.856652]
		want0 := []float32{-1.86349, -1.56349, -0.93849, -2.56349, -3.166653, -3.244153, -3.554152, -2.856652}
		for j, w := range want0 {
			if absF32(lp.Data()[j], w) > 1e-5 {
				t.Fatalf("logprob[0,%d]=%v want %v", j, lp.Data()[j], w)
			}
		}
		// probabilities sum to 1 per row (softmax consistency)
		for r := range 4 {
			var s float64
			for j := range 8 {
				s += expf64(lp.Data()[r*8+j])
			}
			if absf64(s-1, 1e-4) {
				t.Fatalf("row %d prob sum %v", r, s)
			}
		}
		p, err := m.Predict(x)
		if err != nil {
			t.Fatal(err)
		}
		// torch pin: predict = [2,1,1,1] (head argmax for every row here)
		for i, w := range []int64{2, 1, 1, 1} {
			if p.Data()[i] != w {
				t.Fatalf("predict[%d]=%d want %d", i, p.Data()[i], w)
			}
		}
		// predict agrees with argmax(log_prob) — the mixed-path invariant
		for r := range 4 {
			best, bi := float64(lp.Data()[r*8]), 0
			for j := 1; j < 8; j++ {
				if v := float64(lp.Data()[r*8+j]); v > best {
					best, bi = v, j
				}
			}
			if p.Data()[r] != int64(bi) {
				t.Fatalf("predict[%d]=%d vs logprob argmax %d", r, p.Data()[r], bi)
			}
		}
	})

	t.Run("gradPins", func(t *testing.T) {
		m, _ := NewAdaptiveLogSoftmaxWithLoss[float32](4, 8, []int64{4}, 4.0, false)
		asmFixedWeights(t, m)
		x := asmX()
		_ = x.SetRequiresGrad(true)
		out, err := m.Forward(x, []int64{0, 2, 5, 7})
		if err != nil {
			t.Fatal(err)
		}
		if err := out.Loss.Backward(nil); err != nil {
			t.Fatal(err)
		}
		// torch autograd pins: input grads (4×4, row-major)
		wantGX := []float32{
			0.119251, 0.028821, 0.007308, 0.00698,
			-0.145377, 0.098155, 0.037885, 0.046757,
			0.037405, 0.02891, 0.008547, 0.044555,
			-0.02956, 0.060561, -0.001773, -0.019938,
		}
		for i, w := range wantGX {
			if absF32(x.Grad().Data()[i], w) > 1e-5 {
				t.Fatalf("gx[%d]=%v want %v", i, x.Grad().Data()[i], w)
			}
		}
		// head weight per-row sums (torch pin)
		wantHW := []float32{-0.064019, 0.205978, -0.277294, 0.157774, -0.02244}
		for i, w := range wantHW {
			var s float32
			for j := range 4 {
				s += m.head.weight.Grad().Data()[i*4+j]
			}
			if absF32(s, w) > 1e-5 {
				t.Fatalf("ghw row %d = %v want %v", i, s, w)
			}
		}
		// tail i2h [1,4] (torch pin)
		wantT00 := []float32{0.06167003, -0.022631045, -0.094889112, 0.037584011}
		for i, w := range wantT00 {
			if absF32(m.tail[0].i2h.weight.Grad().Data()[i], w) > 1e-6 {
				t.Fatalf("gt00[%d]=%v want %v", i, m.tail[0].i2h.weight.Grad().Data()[i], w)
			}
		}
		// tail h2o [4,1] (torch pin)
		wantT01 := []float32{-0.013965, -0.034603, -0.017344, 0.065912}
		for i, w := range wantT01 {
			if absF32(m.tail[0].h2o.weight.Grad().Data()[i], w) > 1e-6 {
				t.Fatalf("gt01[%d]=%v want %v", i, m.tail[0].h2o.weight.Grad().Data()[i], w)
			}
		}
	})

	t.Run("errors", func(t *testing.T) {
		// constructor validation (torch ValueError paths)
		if _, err := NewAdaptiveLogSoftmaxWithLoss[float32](4, 8, nil, 4.0, false); err == nil {
			t.Fatal("empty cutoffs must error")
		}
		for _, bad := range [][]int64{{5, 3}, {0}, {8}, {9}, {4, 4}} {
			if _, err := NewAdaptiveLogSoftmaxWithLoss[float32](4, 8, bad, 4.0, false); err == nil {
				t.Fatalf("cutoffs %v must error", bad)
			}
		}
		m, _ := NewAdaptiveLogSoftmaxWithLoss[float32](4, 8, []int64{4}, 4.0, false)
		asmFixedWeights(t, m)
		x := asmX()
		// target out of range (torch: "Target values should be in [0, 7]")
		if _, err := m.Forward(x, []int64{0, 1, 2, 8}); err == nil {
			t.Fatal("out-of-range target must error")
		}
		// batch mismatch
		if _, err := m.Forward(x, []int64{0, 1}); err == nil {
			t.Fatal("batch mismatch must error")
		}
		// non-2D input
		x1, _ := gotorch.New([]float32{1, 2, 3, 4}, 4)
		if _, err := m.Forward(x1, []int64{0}); err == nil {
			t.Fatal("1-D input must error")
		}
	})

	t.Run("fdGrads", func(t *testing.T) {
		// two-cluster layout, both clusters engaged: FD over input, head and
		// every cluster projection (sum-loss seed keeps FD simple)
		m, _ := NewAdaptiveLogSoftmaxWithLoss[float32](8, 12, []int64{4, 8}, 4.0, true)
		// weights stay away from the degenerate uniform softmax so analytic
		// grads are large enough for float32 central differences
		hd := make([]float32, 36)
		for i := range hd {
			hd[i] = float32(i%7)*0.9 - 2.7
		}
		copy(m.head.weight.Data(), hd)
		copy(m.head.bias.Data(), []float32{0.5, -1.0, 2.0, 0.0, 3.0, -2.0})
		t0 := []float32{0.4, -0.2, 0.1, 0.5, -0.3, 0.6, 0.2, -0.5, 0.1, 0.3, -0.2, 0.4, 0.5, -0.1, 0.3, 0.2, -2.4, 0.1, 1.6, 0.2, -0.6, 0.1, 1.2, -2.0, 2.8, -3.6, 0.4, 3.2, -2.8, 1.6, -1.2, 2.4}
		copy(m.tail[0].i2h.weight.Data(), t0[:16])
		copy(m.tail[0].h2o.weight.Data(), t0[16:32])
		copy(m.tail[1].i2h.weight.Data(), t0[16:24])
		copy(m.tail[1].h2o.weight.Data(), t0[28:32])
		x := mustG(t, []float32{0.5, -1, 2, 1.5, 0.25, -0.75, -2, 1, 0.5, 0.3, -0.6, 1.7, -1.2, 0.8, 2.1, -0.4, 1.1, -1.6, 0.9, 0.2, -0.3, 1.4, -2.2, 0.6}, 3, 8)
		// second input drawn from a different magnitude band keeps the FD
		// check off the degenerate near-uniform softmax ridge
		targets := []int64{2, 5, 9} // shortlist + cluster0 + cluster1
		fn := func() float32 {
			o, err := m.Forward(x, targets)
			if err != nil {
				t.Fatal(err)
			}
			v, _ := o.Loss.Item()
			return v
		}
		o, err := m.Forward(x, targets)
		if err != nil {
			t.Fatal(err)
		}
		if err := o.Loss.Backward(nil); err != nil {
			t.Fatal(err)
		}
		// float32 FD noise on log-softmax chains: eps 1e-1, rel tol 1e-1
		// (analytic-vs-numeric agreement at ~1e-3 absolute for the smallest
		// cells, which is float32 central-difference noise floor).
		checkFD(t, "asm.x", x, x.Grad(), 1e-1, 1e-1, fn)
		checkFD(t, "asm.head.w", m.head.weight, m.head.weight.Grad(), 1e-1, 1e-1, fn)
		checkFD(t, "asm.head.b", m.head.bias, m.head.bias.Grad(), 1e-1, 1e-1, fn)
		checkFD(t, "asm.t0i2h", m.tail[0].i2h.weight, m.tail[0].i2h.weight.Grad(), 1e-1, 1e-1, fn)
		checkFD(t, "asm.t0h2o", m.tail[0].h2o.weight, m.tail[0].h2o.weight.Grad(), 1e-1, 1e-1, fn)
		checkFD(t, "asm.t1i2h", m.tail[1].i2h.weight, m.tail[1].i2h.weight.Grad(), 1e-1, 1e-1, fn)
		checkFD(t, "asm.t1h2o", m.tail[1].h2o.weight, m.tail[1].h2o.weight.Grad(), 1e-1, 1e-1, fn)
	})

	t.Run("lossPinsTwoCluster", func(t *testing.T) {
		// torch 2.12.1 pin session: zero weights + selective bias/proj spikes,
		// targets [5, 11] (both clusters), loss = 0.81852, output per-row pins
		m, _ := NewAdaptiveLogSoftmaxWithLoss[float32](16, 12, []int64{4, 8}, 4.0, true)
		for i := range m.head.weight.Data() {
			m.head.weight.Data()[i] = 0
		}
		copy(m.head.bias.Data(), []float32{0, 0, 0, 0, 3, 3})
		for i := range m.tail[0].i2h.weight.Data() {
			m.tail[0].i2h.weight.Data()[i] = 0
		}
		m.tail[0].i2h.weight.Data()[0] = 1
		for i := range m.tail[0].h2o.weight.Data() {
			m.tail[0].h2o.weight.Data()[i] = 0
		}
		m.tail[0].h2o.weight.Data()[1*4+0] = 4 // h2o is [4,4]: row1, col0
		for i := range m.tail[1].i2h.weight.Data() {
			m.tail[1].i2h.weight.Data()[i] = 0
		}
		m.tail[1].i2h.weight.Data()[5] = 1
		for i := range m.tail[1].h2o.weight.Data() {
			m.tail[1].h2o.weight.Data()[i] = 0
		}
		m.tail[1].h2o.weight.Data()[3] = 6 // class 11 dominant in cluster 1
		x, _ := gotorch.New([]float32{
			1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
			0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
		}, 2, 16)
		out, err := m.Forward(x, []int64{5, 11})
		if err != nil {
			t.Fatal(err)
		}
		wantOut := []float32{-0.841561, -0.795479}
		for i, w := range wantOut {
			if absF32(out.Output.Data()[i], w) > 1e-5 {
				t.Fatalf("out[%d]=%v want %v", i, out.Output.Data()[i], w)
			}
		}
		if v, _ := out.Loss.Item(); absF32(v, 0.81852) > 1e-5 {
			t.Fatalf("loss %v want 0.81852", v)
		}
		// predict resolves both rows through the cluster path (torch pin [5,11])
		p, err := m.Predict(x)
		if err != nil {
			t.Fatal(err)
		}
		if p.Data()[0] != 5 || p.Data()[1] != 11 {
			t.Fatalf("predict %v want [5 11]", p.Data())
		}
	})
}

// mustG builds a requires-grad tensor (test helper).
func mustG(t *testing.T, data []float32, size ...int) *gotorch.Tensor[float32] {
	t.Helper()
	x, err := gotorch.New(data, size...)
	if err != nil {
		t.Fatal(err)
	}
	if err := x.SetRequiresGrad(true); err != nil {
		t.Fatal(err)
	}
	return x
}

// expf64/absf64 are tiny float64 helpers for the prob-sum check.
func expf64(v float32) float64 { return math.Exp(float64(v)) }

func absf64(d, tol float64) bool { return d < -tol || d > tol }
