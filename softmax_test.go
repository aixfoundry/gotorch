package gotorch

import (
	"math"
	"testing"
)

// Softmax/LogSoftmax tests: hand-computed values, large-logit stability,
// dim variants, FD (float64, the autograd_fd_test.go harness) and the
// logsumexp+log_softmax identity against the root LogSumExp op.

// TestSoftmaxHand: [1,2,3] along dim -1 and dim 0 of a [3,2] tensor —
// softmax([1,2,3]) = e·[1,e,e²]/Z with Z = e(1+e+e²).
func TestSoftmaxHand(t *testing.T) {
	x := fdLeafT([]float64{1, 2, 3}, 3)
	out, err := x.Softmax(-1)
	if err != nil {
		t.Fatal(err)
	}
	e := math.E
	z := e * (1 + e + e*e)
	want := []float64{e / z, e * e / z, e * e * e / z}
	for i, w := range want {
		if got := out.impl.data[i]; math.Abs(got-w) > 1e-12 {
			t.Fatalf("softmax[%d]=%v want %v", i, got, w)
		}
	}
}

// TestSoftmaxStable: logits shifted by +1000 must give identical
// probabilities (max subtraction kills the overflow e^1000).
func TestSoftmaxStable(t *testing.T) {
	base := []float64{1, -2, 0.5, 3}
	xa := fdLeafT(append([]float64{}, base...), 4)
	xb := fdLeafT([]float64{1001, 998, 1000.5, 1003}, 4)
	sa, err := xa.Softmax(-1)
	if err != nil {
		t.Fatal(err)
	}
	sb, err := xb.Softmax(-1)
	if err != nil {
		t.Fatal(err)
	}
	for i := range 4 {
		if math.Abs(sa.impl.data[i]-sb.impl.data[i]) > 1e-12 {
			t.Fatalf("shifted softmax[%d]: %v vs %v", i, sa.impl.data[i], sb.impl.data[i])
		}
	}
}

// TestSoftmaxDim0: softmax along dim 0 of [3,2] is independent per column.
func TestSoftmaxDim0(t *testing.T) {
	x := fdLeafT([]float64{1, 10, 2, 20, 3, 30}, 3, 2)
	out, err := x.Softmax(0)
	if err != nil {
		t.Fatal(err)
	}
	// column 0: exp([1,2,3])/(e+e²+e³); column 1: exp([10,20,30]) analog.
	for c, vals := range map[int][]float64{0: {1, 2, 3}, 1: {10, 20, 30}} {
		var sum float64
		exp := make([]float64, 3)
		for j, v := range vals {
			exp[j] = math.Exp(v)
			sum += exp[j]
		}
		for j := range 3 {
			if got := out.impl.data[j*2+c]; math.Abs(got-exp[j]/sum) > 1e-12 {
				t.Fatalf("softmax dim0 [%d,%d]=%v want %v", j, c, got, exp[j]/sum)
			}
		}
	}
}

// TestSoftmaxFD: full-chain finite difference on a [2,3] tensor, dim -1.
func TestSoftmaxFD(t *testing.T) {
	x := fdLeafT([]float64{0.3, -1.2, 2.1, 0.8, 0.1, -0.4}, 2, 3)
	runFD(t, "softmax", []*Tensor[float64]{x}, func(ls []*Tensor[float64]) (*Tensor[float64], error) {
		return ls[0].Softmax(-1)
	})
}

// TestSoftmaxDim1FD: the inner-dim loop path (dim 1 of rank 3) against FD.
func TestSoftmaxDim1FD(t *testing.T) {
	x := fdLeafT([]float64{0.5, -0.3, 1.1, 0.2, -1.0, 0.7, 0.9, 0.4}, 2, 2, 2)
	runFD(t, "softmax_dim1", []*Tensor[float64]{x}, func(ls []*Tensor[float64]) (*Tensor[float64], error) {
		return ls[0].Softmax(1)
	})
}

// TestLogSoftmaxHand: log_softmax([1,2,3]) = [1,2,3] − log(e+e²+e³).
func TestLogSoftmaxHand(t *testing.T) {
	x := fdLeafT([]float64{1, 2, 3}, 3)
	out, err := x.LogSoftmax(-1)
	if err != nil {
		t.Fatal(err)
	}
	logZ := math.Log(math.E * (1 + math.E + math.E*math.E))
	want := []float64{1 - logZ, 2 - logZ, 3 - logZ}
	for i, w := range want {
		if got := out.impl.data[i]; math.Abs(got-w) > 1e-12 {
			t.Fatalf("log_softmax[%d]=%v want %v", i, got, w)
		}
	}
}

// TestLogSoftmaxStable: +1000 shift identical, and exp(log_softmax) sums to 1.
func TestLogSoftmaxStable(t *testing.T) {
	xa := fdLeafT([]float64{1, -2, 0.5, 3}, 4)
	xb := fdLeafT([]float64{1001, 998, 1000.5, 1003}, 4)
	la, err := xa.LogSoftmax(-1)
	if err != nil {
		t.Fatal(err)
	}
	lb, err := xb.LogSoftmax(-1)
	if err != nil {
		t.Fatal(err)
	}
	var sum float64
	for i := range 4 {
		if math.Abs(la.impl.data[i]-lb.impl.data[i]) > 1e-12 {
			t.Fatalf("shifted log_softmax[%d]: %v vs %v", i, la.impl.data[i], lb.impl.data[i])
		}
		sum += math.Exp(la.impl.data[i])
	}
	if math.Abs(sum-1) > 1e-12 {
		t.Fatalf("exp(log_softmax) sums to %v, want 1", sum)
	}
}

// TestLogSoftmaxFD: FD on a [2,3] tensor, dim -1.
func TestLogSoftmaxFD(t *testing.T) {
	x := fdLeafT([]float64{0.3, -1.2, 2.1, 0.8, 0.1, -0.4}, 2, 3)
	runFD(t, "log_softmax", []*Tensor[float64]{x}, func(ls []*Tensor[float64]) (*Tensor[float64], error) {
		return ls[0].LogSoftmax(-1)
	})
}

// TestLogSoftmaxDim1FD: inner-dim variant of rank 3.
func TestLogSoftmaxDim1FD(t *testing.T) {
	x := fdLeafT([]float64{0.5, -0.3, 1.1, 0.2, -1.0, 0.7, 0.9, 0.4}, 2, 2, 2)
	runFD(t, "log_softmax_dim1", []*Tensor[float64]{x}, func(ls []*Tensor[float64]) (*Tensor[float64], error) {
		return ls[0].LogSoftmax(1)
	})
}

// TestLogSoftmaxLSEIdentity: log_softmax(x, d) slice + logsumexp(x, d)
// scalar reproduces the x slice — cross-validates the two ops' stable
// reductions (logsumexp + log_softmax identity).
func TestLogSoftmaxLSEIdentity(t *testing.T) {
	cases := []struct {
		data []float64
		size []int
		dim  int // normalized dim
	}{
		{[]float64{0.3, -1.2, 2.1, 0.8, 0.1, -0.4}, []int{2, 3}, 1},
		{[]float64{5, -3, 1, 0, 2, -7, 4, -0.5}, []int{2, 2, 2}, 2},
		{[]float64{12, -9, 0.01, 3.3, -1, 7}, []int{2, 3}, 0},
	}
	for ci, tt := range cases {
		x := fdLeafT(tt.data, tt.size...)
		d := tt.dim
		if d < 0 {
			d += len(tt.size)
		}
		ls, err := x.LogSoftmax(tt.dim)
		if err != nil {
			t.Fatal(err)
		}
		// per-slice expected lse, computed stably in float64; iterate the
		// row-major odometer over sizes and group elements by the slice id
		// (all dims except d).
		dn := tt.size[d]
		outer := len(tt.data) / dn
		idx := make([]int, len(tt.size))
		sliceStride := make([]int, len(tt.size))
		mul := 1
		for i := len(tt.size) - 1; i >= 0; i-- {
			sliceStride[i] = mul
			mul *= tt.size[i]
		}
		for o := range outer {
			// expected lse for this slice, read via proper element index
			mx := math.Inf(-1)
			for j := range dn {
				elem := 0
				for i := range tt.size {
					if i == d {
						elem += j * sliceStride[i]
					} else {
						elem += idx[i] * sliceStride[i]
					}
				}
				mx = max(mx, tt.data[elem])
			}
			var s float64
			for j := range dn {
				elem := 0
				for i := range tt.size {
					if i == d {
						elem += j * sliceStride[i]
					} else {
						elem += idx[i] * sliceStride[i]
					}
				}
				s += math.Exp(tt.data[elem] - mx)
			}
			lse := mx + math.Log(s)
			for j := range dn {
				elem := 0
				for i := range tt.size {
					if i == d {
						elem += j * sliceStride[i]
					} else {
						elem += idx[i] * sliceStride[i]
					}
				}
				want := tt.data[elem] - lse
				if got := ls.impl.data[elem]; math.Abs(got-want) > 1e-10 {
					t.Fatalf("case %d identity at slice %d elem %d: %v vs %v", ci, o, j, got, want)
				}
			}
			increment(idx, tt.size)
		}
		// op-level: logsumexp over the same dim matches per-slice lse;
		// keepdims output keeps the input order, so walk the odometer and
		// read the (stride-0) reduced dim flat slot directly.
		lseT, err := x.LogSumExp([]int{d}, true)
		if err != nil {
			t.Fatal(err)
		}
		ld := lseT.impl.data
		drop := make([]bool, len(tt.size))
		drop[d] = true
		for i := range idx {
			idx[i] = 0
		}
		for o := range outer {
			// expected lse for this slice, read via proper element index
			mx := math.Inf(-1)
			for j := range dn {
				elem := 0
				for i := range tt.size {
					if i == d {
						elem += j * sliceStride[i]
					} else {
						elem += idx[i] * sliceStride[i]
					}
				}
				mx = max(mx, tt.data[elem])
			}
			var s float64
			for j := range dn {
				elem := 0
				for i := range tt.size {
					if i == d {
						elem += j * sliceStride[i]
					} else {
						elem += idx[i] * sliceStride[i]
					}
				}
				s += math.Exp(tt.data[elem] - mx)
			}
			if math.Abs(float64(ld[o])-(mx+math.Log(s))) > 1e-10 {
				t.Fatalf("case %d logsumexp slice %d mismatch: %v vs %v", ci, o, ld[o], mx+math.Log(s))
			}
			// advance the odometer over non-reduced dims only
			for i := len(tt.size) - 1; i >= 0; i-- {
				if i == d {
					continue
				}
				idx[i]++
				if idx[i] < tt.size[i] {
					break
				}
				idx[i] = 0
			}
		}
	}
}
