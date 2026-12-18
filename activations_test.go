package gotorch

import (
	"errors"
	"math"
	"slices"
	"testing"
)

// matching torch/nn/functional.py definitions.
func TestForward(t *testing.T) {
	x := f64T(t, []float64{-3.5, -2.0, -1.0, -0.5, 0.5, 1.0, 2.0, 3.5}, 8)
	tests := []struct {
		name string
		got  func() ([]float64, error)
		want []float64
	}{
		{"silu", func() ([]float64, error) {
			y, err := x.SiLU()
			return y.Data(), err
		}, []float64{
			-3.5 * (1 / (1 + math.Exp(3.5))), -2.0 * (1 / (1 + math.Exp(2))),
			-1.0 * (1 / (1 + math.Exp(1))), -0.5 * (1 / (1 + math.Exp(0.5))),
			0.5 * (1 / (1 + math.Exp(-0.5))), 1.0 * (1 / (1 + math.Exp(-1))),
			2.0 * (1 / (1 + math.Exp(-2))), 3.5 * (1 / (1 + math.Exp(-3.5))),
		}},
		{"mish", func() ([]float64, error) {
			y, err := x.Mish()
			return y.Data(), err
		}, func() []float64 {
			out := make([]float64, 8)
			for i, v := range x.Data() {
				out[i] = v * math.Tanh(math.Log1p(math.Exp(v)))
			}
			return out
		}()},
		{"hardswish", func() ([]float64, error) {
			y, err := x.Hardswish()
			return y.Data(), err
		}, func() []float64 {
			out := make([]float64, 8)
			for i, v := range x.Data() {
				out[i] = v * min(max(v+3, 0), 6) / 6
			}
			return out
		}()},
		{"softsign", func() ([]float64, error) {
			y, err := x.Softsign()
			return y.Data(), err
		}, func() []float64 {
			out := make([]float64, 8)
			for i, v := range x.Data() {
				out[i] = v / (1 + math.Abs(v))
			}
			return out
		}()},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			got, err := tt.got()
			if err != nil {
				t.Fatal(err)
			}
			if !approxF(got, tt.want, 1e-12) {
				t.Fatalf("%s %v want %v", tt.name, got, tt.want)
			}
		})
	}
	t.Run("hardtanh", func(t *testing.T) {
		h, err := x.Hardtanh(-1, 1)
		if err != nil {
			t.Fatal(err)
		}
		if !approxF(h.Data(), []float64{-1, -1, -1, -0.5, 0.5, 1, 1, 1}, 0) {
			t.Fatalf("hardtanh %v", h.Data())
		}
	})
	t.Run("leakyRelu", func(t *testing.T) {
		l, err := x.LeakyReLU(0.1)
		if err != nil {
			t.Fatal(err)
		}
		want := []float64{-0.35, -0.2, -0.1, -0.05, 0.5, 1, 2, 3.5}
		if !approxF(l.Data(), want, 1e-12) {
			t.Fatalf("leaky %v want %v", l.Data(), want)
		}
	})
	t.Run("elu", func(t *testing.T) {
		e, err := x.ELU(1)
		if err != nil {
			t.Fatal(err)
		}
		want := []float64{math.Expm1(-3.5), math.Expm1(-2), math.Expm1(-1), math.Expm1(-0.5), 0.5, 1, 2, 3.5}
		if !approxF(e.Data(), want, 1e-12) {
			t.Fatalf("elu %v want %v", e.Data(), want)
		}
	})
	t.Run("eluAlpha2", func(t *testing.T) {
		e, err := f64T(t, []float64{-1, 0, 2}, 3).ELU(2)
		if err != nil {
			t.Fatal(err)
		}
		if !approxF(e.Data(), []float64{2 * math.Expm1(-1), 0, 2}, 1e-12) {
			t.Fatalf("elu a=2 %v", e.Data())
		}
	})
	t.Run("erf erfc match stdlib", func(t *testing.T) {
		e, err := x.Erf()
		if err != nil {
			t.Fatal(err)
		}
		for i, v := range x.Data() {
			if math.Abs(e.Data()[i]-math.Erf(v)) > 1e-15 {
				t.Fatalf("erf[%d] %v want %v", i, e.Data()[i], math.Erf(v))
			}
		}
		c, err := x.Erfc()
		if err != nil {
			t.Fatal(err)
		}
		for i, v := range x.Data() {
			if math.Abs(c.Data()[i]-math.Erfc(v)) > 1e-15 {
				t.Fatalf("erfc[%d] %v want %v", i, c.Data()[i], math.Erfc(v))
			}
		}
	})
	t.Run("f32 activation", func(t *testing.T) {
		x32, _ := New([]float32{-1.5, 0.5, 2.5}, 3)
		y, err := x32.SiLU()
		if err != nil {
			t.Fatal(err)
		}
		f := float64(-1.5)
		want := float32(f * (1 / (1 + math.Exp(-f))))
		if absF32F(y.Data()[0], want) > 1e-6 {
			t.Fatalf("f32 silu %v want %v", y.Data()[0], want)
		}
	})
}

// absF32F compares two float32 values with a tolerance.
func absF32F(a, b float32) float64 { return math.Abs(float64(a - b)) }

// TestFDActivationsKinked FD coverage over positive and negative inputs plus
// near-kink band points. The spec's ±1-ulp-off-the-kink points are not FD
// checkable — the central difference straddles the branch and averages the
// two one-sided derivatives — so kink branch selection is asserted directly in
// TestKinkBranches below.
func TestFDActivationsKinked(t *testing.T) {
	cases := []struct {
		name string
		data []float64
		expr func(a *Tensor[float64]) (*Tensor[float64], error)
	}{
		{"silu", []float64{-2.5, -0.8, 0.3, 1.9}, func(a *Tensor[float64]) (*Tensor[float64], error) { return a.SiLU() }},
		{"mish", []float64{-2.5, -0.8, 0.3, 1.9}, func(a *Tensor[float64]) (*Tensor[float64], error) { return a.Mish() }},
		{"hardswish", []float64{-3.2, -1.4, 0.6, 2.4, 3.4}, func(a *Tensor[float64]) (*Tensor[float64], error) { return a.Hardswish() }},
		{"hardswishBandEdges", []float64{-2.5, 2.5}, func(a *Tensor[float64]) (*Tensor[float64], error) { return a.Hardswish() }},
		{"hardtanh", []float64{-0.7, -0.2, 0.3, 0.85}, func(a *Tensor[float64]) (*Tensor[float64], error) { return a.Hardtanh(-1, 1) }},
		{"hardtanhBandEdges", []float64{-0.995, 0.995}, func(a *Tensor[float64]) (*Tensor[float64], error) { return a.Hardtanh(-1, 1) }},
		{"leakyRelu", []float64{-1.7, -0.2, 0.4, 2.1}, func(a *Tensor[float64]) (*Tensor[float64], error) { return a.LeakyReLU(0.1) }},
		{"elu", []float64{-1.9, -0.4, 0.2, 1.6}, func(a *Tensor[float64]) (*Tensor[float64], error) { return a.ELU(1) }},
		{"eluAlpha", []float64{2.2, -2.2}, func(a *Tensor[float64]) (*Tensor[float64], error) { return a.ELU(1.5) }},
		{"softsign", []float64{-2.3, -0.9, 0.4, 1.8}, func(a *Tensor[float64]) (*Tensor[float64], error) { return a.Softsign() }},
		{"erf", []float64{-1.5, -0.3, 0.4, 1.7}, func(a *Tensor[float64]) (*Tensor[float64], error) { return a.Erf() }},
		{"erfc", []float64{-1.5, -0.3, 0.4, 1.7}, func(a *Tensor[float64]) (*Tensor[float64], error) { return a.Erfc() }},
	}
	for _, tt := range cases {
		t.Run(tt.name, func(t *testing.T) {
			a := fdLeafT(tt.data, len(tt.data))
			runFDAll(t, tt.name, []*Tensor[float64]{a}, func(ls []*Tensor[float64]) (*Tensor[float64], error) {
				return tt.expr(ls[0])
			})
		})
	}
}

// TestKinkBranches asserts the analytic gradient at points ±1 ulp off
// the piecewise kinks against the exact one-sided derivative (central FD is
// meaningless across a discontinuous derivative).
func TestKinkBranches(t *testing.T) {
	run := func(name string, x []float64, expr func(*Tensor[float64]) (*Tensor[float64], error), want []float64) {
		t.Run(name, func(t *testing.T) {
			a := fdLeafT(x, len(x))
			out, err := expr(a)
			if err != nil {
				t.Fatal(err)
			}
			s, err := out.Sum()
			if err != nil {
				t.Fatal(err)
			}
			if err := s.Backward(nil); err != nil {
				t.Fatal(err)
			}
			if !approxF(a.Grad().Data(), want, 1e-12) {
				t.Fatalf("%s grad %v want %v", name, a.Grad().Data(), want)
			}
		})
	}
	// Hardtanh ±1 ulp 外（出区间）→ 0；±1 ulp 内 → 1。同样用 nextafter 取邻点。
	run("hardtanh just outside", []float64{math.Nextafter(-1, -2), math.Nextafter(1, 2)},
		func(a *Tensor[float64]) (*Tensor[float64], error) { return a.Hardtanh(-1, 1) }, []float64{0, 0})
	run("hardtanh just inside", []float64{math.Nextafter(-1, 0), math.Nextafter(1, 0)},
		func(a *Tensor[float64]) (*Tensor[float64], error) { return a.Hardtanh(-1, 1) }, []float64{1, 1})
	// kink ±1 ulp 用 nextafter 取精确邻点（3 附近的 ulp 比 1 附近大一倍，
	// 3.0+nextafter(1,2) 会舍回 3.0）。
	lo := math.Nextafter(-3, -4) // -3 下一 ulp：出带
	hi := math.Nextafter(-3, -2) // -3 上一 ulp：入带
	h3 := math.Nextafter(3, 4)   // 3 上一 ulp：出带
	b3 := math.Nextafter(3, 2)   // 3 下一 ulp：带内
	run("hardswish just below -3", []float64{lo},
		func(a *Tensor[float64]) (*Tensor[float64], error) { return a.Hardswish() }, []float64{0})
	run("hardswish just above -3", []float64{hi},
		func(a *Tensor[float64]) (*Tensor[float64], error) { return a.Hardswish() }, []float64{hi/3 + 0.5})
	run("hardswish just below 3", []float64{b3},
		func(a *Tensor[float64]) (*Tensor[float64], error) { return a.Hardswish() }, []float64{b3/3 + 0.5})
	run("hardswish just above 3", []float64{h3},
		func(a *Tensor[float64]) (*Tensor[float64], error) { return a.Hardswish() }, []float64{1})
	// ELU 0±1 ulp：x>0 → 1；x<0 → alpha·eˣ。
	run("elu just below 0", []float64{math.Nextafter(0, -1)},
		func(a *Tensor[float64]) (*Tensor[float64], error) { return a.ELU(1.5) }, []float64{1.5})
	run("elu just above 0", []float64{math.Nextafter(0, 1)},
		func(a *Tensor[float64]) (*Tensor[float64], error) { return a.ELU(1.5) }, []float64{1})
}

// Batch-11 activations + spatial rearrange ops. Forward values hand-computed;
// FD coverage f64 tol 1e-5 (fdTol). Boundary branch semantics verified against
// torch 2.12.1: softshrink/hardshrink map |x|==lambd to 0 with grad 0;
// threshold passes grad only where x > threshold; PReLU gives grad 1 at x==0.

// TestForwardGated hand-computed forward values.
func TestForwardGated(t *testing.T) {
	sig := func(x float64) float64 { return 1 / (1 + math.Exp(-x)) }
	t.Run("glu", func(t *testing.T) {
		// dim=-1 on [2,4]: a=[[1,2,3,-4],[9,8,7,6]], b=[[0.5,-0.5,2,1],[-1,0,3,-2]]
		x := f64T(t, []float64{1, 2, 3, -4, 0.5, -0.5, 2, 1, 9, 8, 7, 6, -1, 0, 3, -2}, 2, 8)
		y, err := x.GLU(-1)
		if err != nil {
			t.Fatal(err)
		}
		want := []float64{
			1 * sig(0.5), 2 * sig(-0.5), 3 * sig(2), -4 * sig(1),
			9 * sig(-1), 8 * sig(0), 7 * sig(3), 6 * sig(-2),
		}
		if !slicesEq(y.Shape(), []int{2, 4}) {
			t.Fatalf("glu shape %v", y.Shape())
		}
		if !approxF(y.Data(), want, 1e-12) {
			t.Fatalf("glu %v want %v", y.Data(), want)
		}
	})
	t.Run("gluDim0", func(t *testing.T) {
		// column split: a=[[1],[0.5]], b=[[3],[2]] → a·σ(b)
		x := f64T(t, []float64{1, 0.5, 3, 2}, 4, 1)
		y, err := x.GLU(0)
		if err != nil {
			t.Fatal(err)
		}
		want := []float64{1 * sig(3), 0.5 * sig(2)}
		if !approxF(y.Data(), want, 1e-12) {
			t.Fatalf("glu dim0 %v want %v", y.Data(), want)
		}
	})
	t.Run("celu", func(t *testing.T) {
		// alpha=1.5: x>0 → x; x≤0 → 1.5(e^(x/1.5)−1)
		x := f64T(t, []float64{-3, -0.75, 0, 2.25}, 4)
		y, err := x.CELU(1.5)
		if err != nil {
			t.Fatal(err)
		}
		want := []float64{1.5 * math.Expm1(-2), 1.5 * math.Expm1(-0.5), 0, 2.25}
		if !approxF(y.Data(), want, 1e-12) {
			t.Fatalf("celu %v want %v", y.Data(), want)
		}
	})
	t.Run("softshrink", func(t *testing.T) {
		// lambd=0.5: x>.5 → x−.5; x<−.5 → x+.5; else 0 (|x|==.5 → 0)
		x := f64T(t, []float64{-2, -0.5, -0.3, 0, 0.4, 0.5, 1.5}, 7)
		y, err := x.Softshrink(0.5)
		if err != nil {
			t.Fatal(err)
		}
		want := []float64{-1.5, 0, 0, 0, 0, 0, 1}
		if !approxF(y.Data(), want, 1e-12) {
			t.Fatalf("softshrink %v want %v", y.Data(), want)
		}
	})
	t.Run("hardshrink", func(t *testing.T) {
		x := f64T(t, []float64{-2, -0.5, -0.3, 0, 0.4, 0.5, 1.5}, 7)
		y, err := x.Hardshrink(0.5)
		if err != nil {
			t.Fatal(err)
		}
		want := []float64{-2, 0, 0, 0, 0, 0, 1.5}
		if !approxF(y.Data(), want, 1e-12) {
			t.Fatalf("hardshrink %v want %v", y.Data(), want)
		}
	})
	t.Run("threshold", func(t *testing.T) {
		// threshold=0.25, value=-9: x>.25 → x, else −9 (x==.25 → −9)
		x := f64T(t, []float64{-1, 0.25, 0.2501, 3}, 4)
		y, err := x.Threshold(0.25, -9)
		if err != nil {
			t.Fatal(err)
		}
		want := []float64{-9, -9, 0.2501, 3}
		if !approxF(y.Data(), want, 1e-12) {
			t.Fatalf("threshold %v want %v", y.Data(), want)
		}
	})
	t.Run("prelu", func(t *testing.T) {
		// weight 0.25: x<0 → 0.25x, else x
		x := f64T(t, []float64{-2, -0.4, 0, 3}, 4)
		w := f64T(t, []float64{0.25}, 1)
		y, err := x.PReLU(w)
		if err != nil {
			t.Fatal(err)
		}
		want := []float64{-0.5, -0.1, 0, 3}
		if !approxF(y.Data(), want, 1e-12) {
			t.Fatalf("prelu %v want %v", y.Data(), want)
		}
	})
	t.Run("pixelShuffle", func(t *testing.T) {
		// [1,4,2,2] = arange(16), r=2 (values verified against torch 2.12.1)
		x := f64T(t, []float64{0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15}, 1, 4, 2, 2)
		y, err := x.PixelShuffle(2)
		if err != nil {
			t.Fatal(err)
		}
		if !slicesEq(y.Shape(), []int{1, 1, 4, 4}) {
			t.Fatalf("pixel_shuffle shape %v", y.Shape())
		}
		want := []float64{0, 4, 1, 5, 8, 12, 9, 13, 2, 6, 3, 7, 10, 14, 11, 15}
		if !approxF(y.Data(), want, 0) {
			t.Fatalf("pixel_shuffle %v want %v", y.Data(), want)
		}
	})
	t.Run("pixelUnshuffle", func(t *testing.T) {
		// inverse of the pixelShuffle output above (torch-verified mapping)
		x := f64T(t, []float64{0, 4, 1, 5, 8, 12, 9, 13, 2, 6, 3, 7, 10, 14, 11, 15}, 1, 1, 4, 4)
		y, err := x.PixelUnshuffle(2)
		if err != nil {
			t.Fatal(err)
		}
		if !slicesEq(y.Shape(), []int{1, 4, 2, 2}) {
			t.Fatalf("pixel_unshuffle shape %v", y.Shape())
		}
		want := []float64{0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15}
		if !approxF(y.Data(), want, 0) {
			t.Fatalf("pixel_unshuffle %v want %v", y.Data(), want)
		}
	})
	t.Run("pixelRoundTrip", func(t *testing.T) {
		x := f64T(t, []float64{5, 3, 8, 1, 9, 2, 7, 4, 6, 0, 11, 13, 10, 12, 15, 14}, 1, 4, 2, 2)
		y, err := x.PixelShuffle(2)
		if err != nil {
			t.Fatal(err)
		}
		z, err := y.PixelUnshuffle(2)
		if err != nil {
			t.Fatal(err)
		}
		if !approxF(z.Data(), x.Data(), 0) {
			t.Fatalf("roundtrip %v want %v", z.Data(), x.Data())
		}
	})
	t.Run("channelShuffle", func(t *testing.T) {
		// torch doc example: [1,4,2,2] groups=2 → channel order [c0,c2,c1,c3]
		x := f64T(t, []float64{1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16}, 1, 4, 2, 2)
		y, err := x.ChannelShuffle(2)
		if err != nil {
			t.Fatal(err)
		}
		if !slicesEq(y.Shape(), []int{1, 4, 2, 2}) {
			t.Fatalf("channel_shuffle shape %v", y.Shape())
		}
		// channels now: [1..4],[9..12],[5..8],[13..16]
		want := []float64{1, 2, 3, 4, 9, 10, 11, 12, 5, 6, 7, 8, 13, 14, 15, 16}
		if !approxF(y.Contiguous().Data(), want, 0) {
			t.Fatalf("channel_shuffle %v want %v", y.Contiguous().Data(), want)
		}
	})
	t.Run("channelShuffleRank3", func(t *testing.T) {
		x := f64T(t, []float64{0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15}, 2, 4, 2)
		y, err := x.ChannelShuffle(2)
		if err != nil {
			t.Fatal(err)
		}
		// verified against torch 2.12.1: per batch [[0,1],[4,5],[2,3],[6,7]]
		want := []float64{0, 1, 4, 5, 2, 3, 6, 7, 8, 9, 12, 13, 10, 11, 14, 15}
		if !approxF(y.Data(), want, 0) {
			t.Fatalf("channel_shuffle rank3 %v want %v", y.Data(), want)
		}
	})
}

// slicesEq compares two int slices (test-local, avoids importing slices here).
func slicesEq(a, b []int) bool {
	if len(a) != len(b) {
		return false
	}
	for i := range a {
		if a[i] != b[i] {
			return false
		}
	}
	return true
}

// TestFDGated full FD coverage over the differentiable batch-11 ops, f64,
// tol 1e-5. Kink points are excluded from FD data (central difference
// straddles the branch); branch selection is asserted in TestForwardGated
// and the grad-mask checks below.
func TestFDGated(t *testing.T) {
	t.Run("glu", func(t *testing.T) {
		a := fdLeafT([]float64{1.2, -0.7, 0.4, -1.6}, 4)
		b := fdLeafT([]float64{0.5, -0.3, 1.1, -0.9}, 4)
		runFDAll(t, "glu", []*Tensor[float64]{a, b}, func(ls []*Tensor[float64]) (*Tensor[float64], error) {
			cat, err := Cat([]*Tensor[float64]{ls[0], ls[1]}, 0)
			if err != nil {
				return nil, err
			}
			return cat.GLU(0)
		})
	})
	t.Run("celu", func(t *testing.T) {
		a := fdLeafT([]float64{-2.5, -0.8, 0.3, 1.9}, 4)
		runFDAll(t, "celu", []*Tensor[float64]{a}, func(ls []*Tensor[float64]) (*Tensor[float64], error) {
			return ls[0].CELU(1.5)
		})
	})
	t.Run("celuAlpha1", func(t *testing.T) {
		a := fdLeafT([]float64{-1.3, 0.6}, 2)
		runFDAll(t, "celuAlpha1", []*Tensor[float64]{a}, func(ls []*Tensor[float64]) (*Tensor[float64], error) {
			return ls[0].CELU(1)
		})
	})
	t.Run("softshrink", func(t *testing.T) {
		a := fdLeafT([]float64{-1.7, -0.2, 0.6, 2.1}, 4)
		runFDAll(t, "softshrink", []*Tensor[float64]{a}, func(ls []*Tensor[float64]) (*Tensor[float64], error) {
			return ls[0].Softshrink(0.5)
		})
	})
	t.Run("hardshrink", func(t *testing.T) {
		a := fdLeafT([]float64{-1.7, -0.2, 0.6, 2.1}, 4)
		runFDAll(t, "hardshrink", []*Tensor[float64]{a}, func(ls []*Tensor[float64]) (*Tensor[float64], error) {
			return ls[0].Hardshrink(0.5)
		})
	})
	t.Run("threshold", func(t *testing.T) {
		a := fdLeafT([]float64{-0.9, 0.1, 0.6, 2.2}, 4)
		runFDAll(t, "threshold", []*Tensor[float64]{a}, func(ls []*Tensor[float64]) (*Tensor[float64], error) {
			return ls[0].Threshold(0.25, -3)
		})
	})
	t.Run("prelu", func(t *testing.T) {
		// double-leaf FD: input AND the shared weight
		a := fdLeafT([]float64{-2.2, -0.6, 0.4, 1.8}, 4)
		w := fdLeafT([]float64{0.35}, 1)
		runFDAll(t, "prelu", []*Tensor[float64]{a, w}, func(ls []*Tensor[float64]) (*Tensor[float64], error) {
			return ls[0].PReLU(ls[1])
		})
	})
	t.Run("pixelShuffleGrad", func(t *testing.T) {
		// rearrange op: gradient must flow elementwise to the source positions
		a := fdLeafT([]float64{0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, -0.1, -0.2, -0.3, -0.4, -0.5, -0.6, -0.7, -0.8}, 1, 4, 2, 2)
		runFDAll(t, "pixelShuffle", []*Tensor[float64]{a}, func(ls []*Tensor[float64]) (*Tensor[float64], error) {
			y, err := ls[0].PixelShuffle(2)
			if err != nil {
				return nil, err
			}
			// weight the output so the rearrange is actually probed
			return y.Mul(y)
		})
	})
	t.Run("channelShuffleGrad", func(t *testing.T) {
		a := fdLeafT([]float64{0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, -0.1, -0.2, -0.3, -0.4}, 1, 6, 1, 2)
		runFDAll(t, "channelShuffle", []*Tensor[float64]{a}, func(ls []*Tensor[float64]) (*Tensor[float64], error) {
			y, err := ls[0].ChannelShuffle(2)
			if err != nil {
				return nil, err
			}
			return y.Mul(y)
		})
	})
}

// TestGradMasks asserts kink-branch backward selection directly (FD
// cannot check branch boundaries — see TestFDActivationsKinked note).
func TestGradMasks(t *testing.T) {
	t.Run("shrinkBoundary", func(t *testing.T) {
		// |x| == lambd → out 0, grad 0 (torch semantics)
		x := fdLeafT([]float64{0.5, -0.5, 0.499999, -0.499999, 0.500001}, 5)
		y, err := x.Softshrink(0.5)
		if err != nil {
			t.Fatal(err)
		}
		s, _ := y.Sum()
		if err := s.Backward(nil); err != nil {
			t.Fatal(err)
		}
		g := x.Grad().Data()
		want := []float64{0, 0, 0, 0, 1}
		for i := range want {
			if math.Abs(g[i]-want[i]) > 1e-12 {
				t.Fatalf("softshrink grad[%d]=%v want %v", i, g[i], want[i])
			}
		}
		hx := fdLeafT([]float64{0.5, -0.5, 1.5}, 3)
		h, err := hx.Hardshrink(0.5)
		if err != nil {
			t.Fatal(err)
		}
		s, _ = h.Sum()
		if err := s.Backward(nil); err != nil {
			t.Fatal(err)
		}
		hg := hx.Grad().Data()
		hwant := []float64{0, 0, 1}
		for i := range hwant {
			if hg[i] != hwant[i] {
				t.Fatalf("hardshrink grad[%d]=%v want %v", i, hg[i], hwant[i])
			}
		}
	})
	t.Run("thresholdBoundary", func(t *testing.T) {
		x := fdLeafT([]float64{0.25, 0.250001, -0.25}, 3)
		y, err := x.Threshold(0.25, 7)
		if err != nil {
			t.Fatal(err)
		}
		s, _ := y.Sum()
		if err := s.Backward(nil); err != nil {
			t.Fatal(err)
		}
		g := x.Grad().Data()
		want := []float64{0, 1, 0}
		for i := range want {
			if g[i] != want[i] {
				t.Fatalf("threshold grad[%d]=%v want %v", i, g[i], want[i])
			}
		}
	})
	t.Run("preluKink", func(t *testing.T) {
		// x==0 kink：torch 2.12.1 实测 gx = w（0.25）；x<0 处 gx=w 且
		// weight grad 累加 g·x；x>0 处 gx=1。
		x := fdLeafT([]float64{0, -1, 1}, 3)
		w := fdLeafT([]float64{0.25}, 1)
		y, err := x.PReLU(w)
		if err != nil {
			t.Fatal(err)
		}
		s, _ := y.Sum()
		if err := s.Backward(nil); err != nil {
			t.Fatal(err)
		}
		gx := x.Grad().Data()
		wantX := []float64{0.25, 0.25, 1}
		for i := range wantX {
			if math.Abs(gx[i]-wantX[i]) > 1e-12 {
				t.Fatalf("prelu gx[%d]=%v want %v", i, gx[i], wantX[i])
			}
		}
		// weight grad = Σ g·x over x<0 = −1
		if math.Abs(w.Grad().Data()[0]-(-1)) > 1e-12 {
			t.Fatalf("prelu gw=%v want -1", w.Grad().Data()[0])
		}
	})
}

// TestErrors error paths for the batch-11 ops.
func TestErrors(t *testing.T) {
	x := f64T(t, []float64{1, 2, 3}, 3)
	if _, err := x.GLU(-1); !errors.Is(err, ErrShapeMismatch) {
		t.Fatalf("glu odd dim: %v", err)
	}
	if _, err := x.GLU(7); !errors.Is(err, ErrDimInvalid) {
		t.Fatalf("glu dim 7: %v", err)
	}
	// pixel_shuffle: channels not divisible by r²
	x4 := f64T(t, make([]float64, 1*3*2*2), 1, 3, 2, 2)
	if _, err := x4.PixelShuffle(2); !errors.Is(err, ErrShapeMismatch) {
		t.Fatalf("pixel_shuffle 3%%4: %v", err)
	}
	if _, err := x4.PixelShuffle(0); !errors.Is(err, ErrDimInvalid) {
		t.Fatalf("pixel_shuffle factor 0: %v", err)
	}
	// pixel_unshuffle: spatial not divisible by r
	xu := f64T(t, make([]float64, 1*1*3*2), 1, 1, 3, 2)
	if _, err := xu.PixelUnshuffle(2); !errors.Is(err, ErrShapeMismatch) {
		t.Fatalf("pixel_unshuffle 3%%2: %v", err)
	}
	// channel_shuffle: channels not divisible by groups
	if _, err := f64T(t, make([]float64, 16), 1, 4, 2, 2).ChannelShuffle(3); !errors.Is(err, ErrShapeMismatch) {
		t.Fatalf("channel_shuffle 4%%3: %v", err)
	}
	if _, err := x4.ChannelShuffle(0); !errors.Is(err, ErrDimInvalid) {
		t.Fatalf("channel_shuffle groups 0: %v", err)
	}
	if _, err := x.PReLU(nil); !errors.Is(err, ErrShapeMismatch) {
		t.Fatalf("prelu nil weight: %v", err)
	}
	if _, err := x.PReLU(f64T(t, []float64{0.1, 0.2}, 2)); !errors.Is(err, ErrShapeMismatch) {
		t.Fatalf("prelu multi-element weight: %v", err)
	}
	if _, err := x.CELU(0); !errors.Is(err, ErrDimInvalid) {
		t.Fatalf("celu alpha 0: %v", err)
	}
	if _, err := x.Softshrink(-1); !errors.Is(err, ErrDimInvalid) {
		t.Fatalf("softshrink lambd<0: %v", err)
	}
	if _, err := x.Hardshrink(-1); !errors.Is(err, ErrDimInvalid) {
		t.Fatalf("hardshrink lambd<0: %v", err)
	}
}

func TestActivationForward(t *testing.T) {
	x, _ := New([]float64{0, 1}, 2)
	th, err := x.Tanh()
	if err != nil {
		t.Fatal(err)
	}
	// tanh(1)：poly 基线实测差 8e-15，容差 1e-15→2e-14
	// （2026-12-19 s=8 Estrin 基线，见 transcendental_test.go）。
	if math.Abs(th.Data()[0]) > 1e-15 || math.Abs(th.Data()[1]-math.Tanh(1)) > 2e-14 {
		t.Fatalf("tanh %v", th.Data())
	}
	g, _ := x.GELU()
	if math.Abs(g.Data()[0]) > 1e-15 || math.Abs(g.Data()[1]-0.8413447460685429) > 1e-12 {
		t.Fatalf("gelu %v", g.Data())
	}
	r, _ := New([]float64{4}, 1)
	rs, _ := r.Rsqrt()
	if math.Abs(rs.Data()[0]-0.5) > 1e-15 {
		t.Fatalf("rsqrt %v", rs.Data())
	}
	rc, _ := New([]float64{2}, 1)
	re, _ := rc.Reciprocal()
	if math.Abs(re.Data()[0]-0.5) > 1e-15 {
		t.Fatalf("reciprocal %v", re.Data())
	}
}

func TestFDActivations(t *testing.T) {
	cases := []struct {
		name string
		data []float64
		expr func(a *Tensor[float64]) (*Tensor[float64], error)
	}{
		{"tanh", []float64{-1.2, 0.4, 0.9}, func(a *Tensor[float64]) (*Tensor[float64], error) { return a.Tanh() }},
		{"gelu", []float64{-1.1, 0.3, 1.7}, func(a *Tensor[float64]) (*Tensor[float64], error) { return a.GELU() }},
		{"rsqrt", []float64{0.5, 1.5, 4}, func(a *Tensor[float64]) (*Tensor[float64], error) { return a.Rsqrt() }},
		{"reciprocal", []float64{0.5, -1.5, 2}, func(a *Tensor[float64]) (*Tensor[float64], error) { return a.Reciprocal() }},
	}
	for _, tt := range cases {
		t.Run(tt.name, func(t *testing.T) {
			a := fdLeafT(tt.data, len(tt.data))
			runFDAll(t, tt.name, []*Tensor[float64]{a}, func(ls []*Tensor[float64]) (*Tensor[float64], error) {
				return tt.expr(ls[0])
			})
		})
	}
}

// Selu / Celu / Softmin root ops: torch 2.12.1 pinned values (F.selu,
// F.celu, F.softmin) + FD backward + error paths. 来源：
// /home/pana/.local/share/gotorch-pylibs/gotorch-py3。

func TestSeluCeluSoftminForward(t *testing.T) {
	t.Run("seluPinned", func(t *testing.T) {
		// torch: F.selu([-2,-1,-0.5,0,0.5,1,2]) =
		// [-1.5201664685956948, -1.1113307378125625, -0.6917581878028713, 0,
		//  0.5253504936777402, 1.0507009873554805, 2.101401974710961]
		x, _ := New([]float64{-2.0, -1.0, -0.5, 0.0, 0.5, 1.0, 2.0}, 7)
		o, err := Selu(x)
		if err != nil {
			t.Fatal(err)
		}
		want := []float64{-1.5201664685956948, -1.1113307378125625, -0.6917581878028713, 0.0,
			0.5253504936777402, 1.0507009873554805, 2.101401974710961}
		if !approxF64(o.Data(), want, 1e-12) {
			t.Fatalf("selu %v want %v", o.Data(), want)
		}
	})
	t.Run("celuPinnedAlpha1", func(t *testing.T) {
		// torch: F.celu(x, alpha=1) = [-0.8646647167633873, -0.6321205588285577,
		// -0.3934693402873666, 0, 0.5, 1, 2]
		x, _ := New([]float64{-2.0, -1.0, -0.5, 0.0, 0.5, 1.0, 2.0}, 7)
		o, err := CELU(x, 1.0)
		if err != nil {
			t.Fatal(err)
		}
		want := []float64{-0.8646647167633873, -0.6321205588285577, -0.3934693402873666, 0.0, 0.5, 1.0, 2.0}
		if !approxF64(o.Data(), want, 1e-12) {
			t.Fatalf("celu %v want %v", o.Data(), want)
		}
	})
	t.Run("celuPinnedAlpha1_5", func(t *testing.T) {
		// torch: F.celu(x, alpha=1.5) = [-1.10460429282641, -0.729874321451112,
		// -0.4252030341393161, 0, 0.5, 1, 2]
		x, _ := New([]float64{-2.0, -1.0, -0.5, 0.0, 0.5, 1.0, 2.0}, 7)
		o, err := CELU(x, 1.5)
		if err != nil {
			t.Fatal(err)
		}
		want := []float64{-1.10460429282641, -0.729874321451112, -0.4252030341393161, 0.0, 0.5, 1.0, 2.0}
		if !approxF64(o.Data(), want, 1e-12) {
			t.Fatalf("celu %v want %v", o.Data(), want)
		}
	})
	t.Run("softminPinned", func(t *testing.T) {
		// torch: F.softmin([-2..2 step .5], dim=-1) = softmax(-x) =
		// [0.5328977525336415, 0.19604212740359359, 0.11890556086556975,
		//  0.07211986827529471, 0.04374291128340272, 0.02653141683847345,
		//  0.009760362800024206]
		x, _ := New([]float64{-2.0, -1.0, -0.5, 0.0, 0.5, 1.0, 2.0}, 7)
		o, err := Softmin(x, -1)
		if err != nil {
			t.Fatal(err)
		}
		want := []float64{0.5328977525336415, 0.19604212740359359, 0.11890556086556975,
			0.07211986827529471, 0.04374291128340272, 0.02653141683847345, 0.009760362800024206}
		if !approxF64(o.Data(), want, 1e-9) {
			t.Fatalf("softmin %v want %v", o.Data(), want)
		}
	})
	t.Run("softmin2dDim1", func(t *testing.T) {
		// torch: F.softmin([[1,-2,3],[0.5,-0.5,2]], dim=1)
		x, _ := New([]float64{1, -2, 3, 0.5, -0.5, 2.0}, 2, 3)
		o, err := Softmin(x, 1)
		if err != nil {
			t.Fatal(err)
		}
		want := []float64{0.047123416524664154, 0.9464991225528937, 0.006377460922442298,
			0.25371618163502524, 0.6896720861245036, 0.05661173224047129}
		if !approxF64(o.Data(), want, 1e-9) {
			t.Fatalf("softmin %v want %v", o.Data(), want)
		}
	})
	t.Run("celuAlphaZeroError", func(t *testing.T) {
		x, _ := New([]float64{1, -1}, 2)
		if _, err := CELU(x, 0); err == nil {
			t.Fatal("celu alpha=0 must error")
		}
	})
}

func TestSeluCeluSoftminFD(t *testing.T) {
	t.Run("seluFD", func(t *testing.T) {
		// x=0 is a kink (central difference straddles both branches), so the
		// FD input keeps away from 0; the exact kink value is pinned below.
		runFD(t, "seluFD", []*Tensor[float64]{fdLeaf64([]float64{-1.2, -0.3, 0.4, 1.1}, 4)},
			func(ls []*Tensor[float64]) (*Tensor[float64], error) { return Selu(ls[0]) })
	})
	t.Run("celuFD", func(t *testing.T) {
		runFD(t, "celuFD", []*Tensor[float64]{fdLeaf64([]float64{-1.2, -0.3, 0.4, 1.1}, 4)},
			func(ls []*Tensor[float64]) (*Tensor[float64], error) { return CELU(ls[0], 1.5) })
	})
	t.Run("softminFD", func(t *testing.T) {
		runFD(t, "softminFD", []*Tensor[float64]{fdLeaf64([]float64{0.3, -1.1, 2.2, -0.4, 0.9}, 5)},
			func(ls []*Tensor[float64]) (*Tensor[float64], error) { return Softmin(ls[0], -1) })
	})
	t.Run("seluKinkGrad", func(t *testing.T) {
		// torch 实测（wrapper 钉值）：x=0 处 selu grad = λα = 1.7580993408473768，
		// x=-1 处 = λαe⁻¹ = 0.6467686030348141，x=1 处 = λ。
		x, _ := New([]float64{0.0, 1.0, -1.0}, 3)
		_ = x.SetRequiresGrad(true)
		o, err := Selu(x)
		if err != nil {
			t.Fatal(err)
		}
		ones, oerr := Ones[float64](o.Shape()...)
		if oerr != nil {
			t.Fatal(oerr)
		}
		if err := o.Backward(ones); err != nil {
			t.Fatal(err)
		}
		want := []float64{1.7580993408473768, 1.0507009873554805, 0.6467686030348141}
		if !approxF64(x.Grad().Data(), want, 1e-12) {
			t.Fatalf("grad %v want %v", x.Grad().Data(), want)
		}
	})
	t.Run("dualForm", func(t *testing.T) {
		x, _ := New([]float64{1, -1, 0.5}, 3)
		dualCheck(t, "Selu", func() (*Tensor[float64], error) { return Selu(x) })
		m, errM := x.Selu()
		f, errF := Selu(x)
		assertSameF64(t, "Selu bitwise", m, f, errM, errF)
		sm, errM := x.Softmin(0)
		sf, errF := Softmin(x, 0)
		assertSameF64(t, "Softmin bitwise", sm, sf, errM, errF)
	})
	t.Run("softminDimError", func(t *testing.T) {
		x, _ := New([]float64{1, -1}, 2)
		if _, err := Softmin(x, 5); err == nil {
			t.Fatal("softmin dim out of range must error")
		}
	})
}

// TestRReluWithNoisePins: 探针 train 态 noise 写入 slope（x<0）、1（x≥0），
// eval 态 noise 不动 slope=(l+u)/2；backward grad=g·slope。
func TestRReluWithNoisePins(t *testing.T) {
	x := f64T(t, []float64{-2, 3, -0.5}, 3)
	noise := f64T(t, []float64{0, 0, 0}, 3)
	out, err := RReluWithNoise(x, 0.1, 0.3, false, noise)
	if err != nil {
		t.Fatal(err)
	}
	// eval 探针 slope=0.2：out=[-0.4, 3, -0.1]，noise 不动。
	if !approxF(out.Data(), []float64{-0.4, 3, -0.1}, 1e-12) {
		t.Fatalf("rrelu eval %v", out.Data())
	}
	if !slices.Equal(noise.Data(), []float64{0, 0, 0}) {
		t.Fatalf("eval noise untouched %v", noise.Data())
	}
	// train 态：noise 缓冲 slope ∈ [0.1,0.3]、正位 1。
	xt := f64T(t, []float64{-2, 3, -0.5}, 3)
	nt := f64T(t, []float64{0, 0, 0}, 3)
	outT, err := RReluWithNoise(xt, 0.1, 0.3, true, nt)
	if err != nil {
		t.Fatal(err)
	}
	for i, v := range outT.Data() {
		if i == 1 {
			if v != 3 {
				t.Fatalf("train pos %v", outT.Data())
			}
			if nt.Data()[1] != 1 {
				t.Fatalf("train noise pos must be 1: %v", nt.Data())
			}
			continue
		}
		if v >= 0 || !approxF([]float64{v}, []float64{xt.Data()[i] * nt.Data()[i]}, 1e-12) {
			t.Fatalf("train neg out=%v noise=%v", outT.Data(), nt.Data())
		}
		if s := nt.Data()[i]; s < 0.1 || s > 0.3 {
			t.Fatalf("slope %v out of [0.1,0.3]", s)
		}
	}
	// FD：backward 对保存 slope 可微（train 态 slope 随机但与 noise 一致，
	// FD 用 eval 态钉 slope=(l+u)/2 路径）。
	leaf := fdLeafT([]float64{-0.4, 0.6, -1.2}, 3)
	nn := f64T(t, []float64{0, 0, 0}, 3)
	runFDAll(t, "rreluNoise", []*Tensor[float64]{leaf}, func(ls []*Tensor[float64]) (*Tensor[float64], error) {
		return RReluWithNoise(ls[0], 0.1, 0.3, false, nn)
	})
	// noise 形状失配报错。
	if _, err := RReluWithNoise(x, 0.1, 0.3, true, f64T(t, []float64{0, 0}, 2)); err == nil {
		t.Fatal("noise shape mismatch must error")
	}
	// l>u 报错。
	if _, err := RReluWithNoise(x, 0.5, 0.3, true, f64T(t, []float64{0, 0, 0}, 3)); err == nil {
		t.Fatal("lower>upper must error")
	}
	// 双形态。
	o2, err := x.RReluWithNoise(0.1, 0.3, false, noise)
	if err != nil || !slices.Equal(o2.Data(), out.Data()) {
		t.Fatalf("rrelu dual %v", err)
	}
}

// TestSDPAPins: torch 2.12.1 F.scaled_dot_product_attention f32 探针钉值。
// TestSDPAFD: 可微全链 FD（q/k/v 三叶）。
// TestSDPADropoutTrain: train 态 dropout 落在 softmax 权重上（torch math 路径
// 同构）；统计断言：输出 ≤ 无 dropout 输出 + 零位出现（幸存缩放 1/(1−p)）。
// TestLstmCellPin: torch LSTMCell 门公式（i,f,g,o 顺序）f32 探针钉值。

func TestRRelu(t *testing.T) {
	mid := (1.0/8 + 1.0/3) / 2
	xe, _ := tensorFrom([]float64{-2, -0.5, 3}, []int{3})
	_ = xe.SetRequiresGrad(true)
	oe, err := xe.RRelu(1.0/8, 1.0/3, false)
	if err != nil {
		t.Fatalf("rrelu eval: %v", err)
	}
	want := []float64{-2 * mid, -0.5 * mid, 3}
	checkPinsF64(t, "rrelu eval", oe.Data(), want, 1e-9)
	oeSum, serr := oe.Sum()
	if serr != nil {
		t.Fatalf("rrelu sum: %v", serr)
	}
	if err := oeSum.Backward(nil); err != nil {
		t.Fatalf("rrelu eval backward: %v", err)
	}
	checkPinsF64(t, "rrelu eval grad", xe.Grad().Data(), []float64{mid, mid, 1}, 1e-9)
	// train：负位 slope 在界内（x/out 反推）。
	Seed(11)
	xt, _ := tensorFrom([]float64{-2, -0.5, 3}, []int{3})
	_ = xt.SetRequiresGrad(true)
	ot, err := xt.RRelu(1.0/8, 1.0/3, true)
	if err != nil {
		t.Fatalf("rrelu train: %v", err)
	}
	in := xt.Data()
	out := ot.Data()
	for i, iv := range in {
		f := asFloat64(iv)
		if f >= 0 {
			if math.Abs(asFloat64(out[i])-f) > 1e-12 {
				t.Fatalf("positive lane passthrough %v vs %v", out[i], f)
			}
			continue
		}
		slope := asFloat64(out[i]) / f
		if slope < 1.0/8-1e-9 || slope > 1.0/3+1e-9 {
			t.Fatalf("slope %v outside [1/8,1/3]", slope)
		}
	}
	otSum, otserr := ot.Sum()
	if otserr != nil {
		t.Fatalf("rrelu train sum: %v", otserr)
	}
	if err := otSum.Backward(nil); err != nil {
		t.Fatalf("rrelu train backward: %v", err)
	}
	g := xt.Grad().Data()
	for i, iv := range in {
		f := asFloat64(iv)
		if f < 0 {
			slope := asFloat64(out[i]) / f
			if math.Abs(asFloat64(g[i])-slope) > 1e-12 {
				t.Fatalf("grad %v want sampled slope %v (rrelu_with_noise 语义)", g[i], slope)
			}
		}
	}
	// FD（eval — slope 固定，FD 全链）。
	xf := fdLeafT([]float64{-1.5, 2.0}, 2)
	runFD(t, "rrelu FD", []*Tensor[float64]{xf}, func(ls []*Tensor[float64]) (*Tensor[float64], error) {
		return ls[0].RRelu(0.125, 0.3, false)
	})
	// 错误路径。
	if _, err := RRelu(xt, 0.5, 0.3, true); err == nil {
		t.Fatal("lower>upper should error")
	}
	if _, err := RRelu(xt, -0.1, 0.3, true); err == nil {
		t.Fatal("lower<0 should error")
	}
	// in-place：eval 中点写回。
	xi, _ := tensorFrom([]float64{-4, 4}, []int{2})
	if _, err := xi.RReluInplace(0, 1, false); err != nil {
		t.Fatalf("rrelu_ eval: %v", err)
	}
	checkPinsF64(t, "rrelu_ eval", xi.Data(), []float64{-2, 4}, 1e-9)
	// in-place 图内张量被拒（inplaceGuard）。
	xg2, _ := tensorFrom([]float64{-1}, []int{1})
	_ = xg2.SetRequiresGrad(true)
	tr, _ := xg2.Relu()
	if _, err := RReluInplace(tr, 0, 1, true); err == nil {
		t.Fatal("in-place on graph tensor should error")
	}
}

// TestRelu6Pins: torch relu6 f32 探针钉值 + 闭式梯度。

func TestRelu6Pins(t *testing.T) {
	x, _ := tensorFrom([]float64{-1, 0, 3.5, 6, 7}, []int{5})
	_ = x.SetRequiresGrad(true)
	out, err := x.Relu6()
	if err != nil {
		t.Fatalf("relu6: %v", err)
	}
	checkPinsF64(t, "relu6", out.Data(), []float64{0, 0, 3.5, 6, 6}, 0)
	outSum, o6err := out.Sum()
	if o6err != nil {
		t.Fatalf("relu6 sum: %v", o6err)
	}
	if err := outSum.Backward(nil); err != nil {
		t.Fatalf("relu6 backward: %v", err)
	}
	checkPinsF64(t, "relu6 grad", x.Grad().Data(), []float64{0, 0, 1, 0, 0}, 0)
	// FD。
	xf := fdLeafT([]float64{-0.5, 2.0, 6.5}, 3)
	runFD(t, "relu6 FD", []*Tensor[float64]{xf}, func(ls []*Tensor[float64]) (*Tensor[float64], error) {
		return ls[0].Relu6()
	})
	// in-place。
	xi, _ := tensorFrom([]float64{-2, 3, 9}, []int{3})
	if _, err := xi.Relu6Inplace(); err != nil {
		t.Fatalf("relu6_: %v", err)
	}
	checkPinsF64(t, "relu6_", xi.Data(), []float64{0, 3, 6}, 0)
}
