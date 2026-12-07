package gotorch

import (
	"errors"
	"math"
	"slices"
	"testing"
)

// TestBatch10Forward hand-computed forward values for the activation batch,
// matching torch/nn/functional.py definitions.
func TestBatch10Forward(t *testing.T) {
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

// TestFDBatch10Activations FD coverage over positive and negative inputs plus
// near-kink band points. The spec's ±1-ulp-off-the-kink points are not FD
// checkable — the central difference straddles the branch and averages the
// two one-sided derivatives — so kink branch selection is asserted directly in
// TestBatch10KinkBranches below.
func TestFDBatch10Activations(t *testing.T) {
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

// TestBatch10SpecialValues the NaN/Inf comparison family.
func TestBatch10SpecialValues(t *testing.T) {
	x := f64T(t, []float64{1, math.NaN(), math.Inf(1), math.Inf(-1), 0, -2}, 6)
	t.Run("isnan isinf isfinite", func(t *testing.T) {
		n, _ := x.IsNaN()
		if !slices.Equal(n.Data(), []bool{false, true, false, false, false, false}) {
			t.Fatalf("isnan %v", n.Data())
		}
		i, _ := x.IsInf()
		if !slices.Equal(i.Data(), []bool{false, false, true, true, false, false}) {
			t.Fatalf("isinf %v", i.Data())
		}
		f, _ := x.IsFinite()
		if !slices.Equal(f.Data(), []bool{true, false, false, false, true, true}) {
			t.Fatalf("isfinite %v", f.Data())
		}
	})
	t.Run("isclose", func(t *testing.T) {
		y := f64T(t, []float64{1.00004, 2, math.NaN(), math.Inf(1), 1, 0}, 6)
		c, err := x.IsClose(y, 0, 1e-4, false)
		if err != nil {
			t.Fatal(err)
		}
		// a=(1,NaN,+Inf,-Inf,0,-2) b=(1.00004,2,NaN,+Inf,1,0)
		want := []bool{true, false, false, false, false, false}
		if !slices.Equal(c.Data(), want) {
			t.Fatalf("isclose %v want %v", c.Data(), want)
		}
	})
	t.Run("isclose rtol", func(t *testing.T) {
		a := f64T(t, []float64{100, 1}, 2)
		b := f64T(t, []float64{100.001, 2}, 2)
		c, err := a.IsClose(b, 1e-4, 0, false)
		if err != nil {
			t.Fatal(err)
		}
		// |100-100.001|=0.001 <= 1e-4*100.001=0.0100001 → true; |1-2|=1 > 2e-4 → false
		if !slices.Equal(c.Data(), []bool{true, false}) {
			t.Fatalf("isclose rtol %v", c.Data())
		}
	})
	t.Run("isclose equalNaN", func(t *testing.T) {
		a := f64T(t, []float64{math.NaN(), math.NaN(), 1}, 3)
		b := f64T(t, []float64{math.NaN(), 5, 1}, 3)
		c, err := a.IsClose(b, 0, 0, true)
		if err != nil {
			t.Fatal(err)
		}
		// NaN==NaN close (equalNaN)，NaN vs 5 不 close。
		if !slices.Equal(c.Data(), []bool{true, false, true}) {
			t.Fatalf("isclose equalNaN %v", c.Data())
		}
	})
	t.Run("isclose broadcast", func(t *testing.T) {
		a := f64T(t, []float64{1, 2, 3, 4}, 2, 2)
		b := f64T(t, []float64{1, 2.1}, 2)
		c, err := a.IsClose(b, 0, 0.2, false)
		if err != nil {
			t.Fatal(err)
		}
		// a=[[1,2],[3,4]] b=[1,2.1]：第 1 行 |2−2.1|=0.1≤0.2，第 2 行 |4−2.1|=1.9。
		if !slices.Equal(c.Shape(), []int{2, 2}) || !slices.Equal(c.Data(), []bool{true, true, false, false}) {
			t.Fatalf("isclose bcast %v shape %v", c.Data(), c.Shape())
		}
	})
	t.Run("isclose inf opposite sign", func(t *testing.T) {
		a := f64T(t, []float64{math.Inf(1), math.Inf(-1), math.Inf(1)}, 3)
		b := f64T(t, []float64{math.Inf(-1), math.Inf(-1), 1}, 3)
		c, _ := a.IsClose(b, 1, 1, false)
		if !slices.Equal(c.Data(), []bool{false, true, false}) {
			t.Fatalf("isclose inf %v", c.Data())
		}
	})
	t.Run("no graph", func(t *testing.T) {
		l := fdLeafT([]float64{1, math.NaN()}, 2)
		out, err := l.IsNaN()
		if err != nil {
			t.Fatal(err)
		}
		if out.impl.gradFn != nil || out.impl.requiresGrad {
			t.Fatal("isnan must not build a graph")
		}
	})
}

// TestBatch10Reduce amax/amin/median forward, tie scatter, and FD.
func TestBatch10Reduce(t *testing.T) {
	t.Run("amax amin dims", func(t *testing.T) {
		x := f64T(t, []float64{1, 5, 3, 2, 5, 0}, 2, 3)
		mx, err := x.Amax([]int{1}, false)
		if err != nil {
			t.Fatal(err)
		}
		if !approxF(mx.Data(), []float64{5, 5}, 0) || !slices.Equal(mx.Shape(), []int{2}) {
			t.Fatalf("amax %v shape %v", mx.Data(), mx.Shape())
		}
		mn, _ := x.Amin([]int{1}, false)
		if !approxF(mn.Data(), []float64{1, 0}, 0) {
			t.Fatalf("amin %v", mn.Data())
		}
		mk, _ := x.Amax([]int{1}, true)
		if !slices.Equal(mk.Shape(), []int{2, 1}) {
			t.Fatalf("amax keepdims shape %v", mk.Shape())
		}
		all, _ := x.Amax(nil, false)
		if v, _ := all.Item(); v != 5 {
			t.Fatalf("amax all %v", v)
		}
	})
	t.Run("amax tie scatter", func(t *testing.T) {
		// 两个相等最大值（5）都必须收到完整梯度。
		a := fdLeafT([]float64{1, 5, 3, 5}, 4)
		m, err := a.Amax(nil, false)
		if err != nil {
			t.Fatal(err)
		}
		s, _ := m.Mul(scalarTensor(2.0))
		if err := s.Backward(nil); err != nil {
			t.Fatal(err)
		}
		g := a.Grad().Data()
		if !approxF(g, []float64{0, 2, 0, 2}, 0) {
			t.Fatalf("amax tie grad %v want [0 2 0 2]", g)
		}
	})
	t.Run("amin tie scatter", func(t *testing.T) {
		a := fdLeafT([]float64{3, -1, 2, -1}, 4)
		m, err := a.Amin(nil, false)
		if err != nil {
			t.Fatal(err)
		}
		if err := m.Backward(nil); err != nil {
			t.Fatal(err)
		}
		if !approxF(a.Grad().Data(), []float64{0, 1, 0, 1}, 0) {
			t.Fatalf("amin tie grad %v", a.Grad().Data())
		}
	})
	t.Run("amax fd dims", func(t *testing.T) {
		// 值全部互异：散射到唯一极值位，FD 可验证。两张叶子避免 grad 累积串扰。
		a := fdLeafT([]float64{0.3, 2.2, 1.1, -0.8, 0.5, 1.9}, 2, 3)
		b := fdLeafT([]float64{0.3, 2.2, 1.1, -0.8, 0.5, 1.9}, 2, 3)
		runFDAll(t, "amaxDim", []*Tensor[float64]{a}, func(ls []*Tensor[float64]) (*Tensor[float64], error) {
			return ls[0].Amax([]int{1}, false)
		})
		runFDAll(t, "aminDim", []*Tensor[float64]{b}, func(ls []*Tensor[float64]) (*Tensor[float64], error) {
			return ls[0].Amin([]int{0}, false)
		})
	})
	t.Run("median lower middle", func(t *testing.T) {
		// 偶数长度 [1,3,5,7]：下中位 3。
		x := f64T(t, []float64{7, 1, 5, 3}, 4)
		m, err := x.Median()
		if err != nil {
			t.Fatal(err)
		}
		if v, _ := m.Item(); v != 3 {
			t.Fatalf("median %v want 3", v)
		}
		// 奇数长度取正中位。
		y := f64T(t, []float64{4, 9, 2}, 3)
		my, _ := y.Median()
		if v, _ := my.Item(); v != 4 {
			t.Fatalf("median odd %v want 4", v)
		}
	})
	t.Run("median backward first median", func(t *testing.T) {
		// 两个 3（中位值），梯度只落到第一个 3。
		a := fdLeafT([]float64{7, 3, 5, 3}, 4)
		m, err := a.Median()
		if err != nil {
			t.Fatal(err)
		}
		if err := m.Backward(nil); err != nil {
			t.Fatal(err)
		}
		if !approxF(a.Grad().Data(), []float64{0, 1, 0, 0}, 0) {
			t.Fatalf("median grad %v", a.Grad().Data())
		}
	})
	t.Run("median fd", func(t *testing.T) {
		a := fdLeafT([]float64{0.3, -1.1, 2.2}, 3)
		runFDAll(t, "median", []*Tensor[float64]{a}, func(ls []*Tensor[float64]) (*Tensor[float64], error) {
			return ls[0].Median()
		})
	})
	t.Run("errors", func(t *testing.T) {
		e := f64T(t, []float64{}, 0)
		if _, err := e.Amax(nil, false); !errors.Is(err, ErrShapeMismatch) {
			t.Fatalf("amax empty must error, got %v", err)
		}
		if _, err := e.Median(); !errors.Is(err, ErrShapeMismatch) {
			t.Fatalf("median empty must error, got %v", err)
		}
		x := f64T(t, []float64{1}, 1)
		if _, err := x.Amax([]int{5}, false); !errors.Is(err, ErrDimInvalid) {
			t.Fatalf("amax bad dim must error, got %v", err)
		}
	})
}

// TestBatch10Split chunk/tensor_split 余量分布（手算）+ FD。
func TestBatch10Split(t *testing.T) {
	t.Run("chunk even", func(t *testing.T) {
		x := f64T(t, []float64{1, 2, 3, 4, 5, 6}, 6)
		cs, err := x.Chunk(3, 0)
		if err != nil {
			t.Fatal(err)
		}
		if len(cs) != 3 || !slices.Equal(cs[0].Shape(), []int{2}) {
			t.Fatalf("chunk3 count %d shape %v", len(cs), cs[0].Shape())
		}
		for i, want := range [][]float64{{1, 2}, {3, 4}, {5, 6}} {
			if !approxF(logical(cs[i]), want, 0) {
				t.Fatalf("chunk3[%d] %v want %v", i, logical(cs[i]), want)
			}
		}
	})
	t.Run("chunk remainder to front", func(t *testing.T) {
		// torch.chunk([0..6], 3)：ceil(7/3)=3 → [0,1,2][3,4,5][6]。
		x := f64T(t, []float64{0, 1, 2, 3, 4, 5, 6}, 7)
		cs, err := x.Chunk(3, 0)
		if err != nil {
			t.Fatal(err)
		}
		want := [][]float64{{0, 1, 2}, {3, 4, 5}, {6}}
		if len(cs) != len(want) {
			t.Fatalf("chunk7x3 count %d", len(cs))
		}
		for i := range want {
			if !approxF(logical(cs[i]), want[i], 0) {
				t.Fatalf("chunk7x3[%d] %v want %v", i, logical(cs[i]), want[i])
			}
		}
	})
	t.Run("chunk drops empty", func(t *testing.T) {
		// torch.chunk(x of 2, 4) → 每块 ceil(2/4)=1，只有 2 块。
		x := f64T(t, []float64{5, 6}, 2)
		cs, err := x.Chunk(4, 0)
		if err != nil {
			t.Fatal(err)
		}
		if len(cs) != 2 {
			t.Fatalf("chunk2x4 count %d want 2", len(cs))
		}
	})
	t.Run("chunk 2d dim1", func(t *testing.T) {
		x := f64T(t, []float64{1, 2, 3, 4, 5, 6, 7, 8}, 2, 4)
		cs, err := x.Chunk(2, 1)
		if err != nil {
			t.Fatal(err)
		}
		if len(cs) != 2 || !slices.Equal(cs[0].Shape(), []int{2, 2}) {
			t.Fatalf("chunk2d shapes %v", cs[0].Shape())
		}
		if !approxF(logical(cs[1]), []float64{3, 4, 7, 8}, 0) {
			t.Fatalf("chunk2d part1 %v", logical(cs[1]))
		}
	})
	t.Run("tensorSplit first r bigger", func(t *testing.T) {
		// torch.tensor_split(7, 3)：前 7%3=1 段大 1 → [0,1,2][3,4][5,6]。
		x := f64T(t, []float64{0, 1, 2, 3, 4, 5, 6}, 7)
		ps, err := x.TensorSplit(3, 0)
		if err != nil {
			t.Fatal(err)
		}
		want := [][]float64{{0, 1, 2}, {3, 4}, {5, 6}}
		if len(ps) != 3 {
			t.Fatalf("split count %d", len(ps))
		}
		for i := range want {
			if !approxF(logical(ps[i]), want[i], 0) {
				t.Fatalf("split[%d] %v want %v", i, logical(ps[i]), want[i])
			}
		}
		// 余量为 0：等分。
		y := f64T(t, []float64{1, 2, 3, 4}, 4)
		ps4, _ := y.TensorSplit(2, 0)
		if !slices.Equal(ps4[0].Shape(), []int{2}) || !slices.Equal(ps4[1].Shape(), []int{2}) {
			t.Fatalf("split even shapes %v %v", ps4[0].Shape(), ps4[1].Shape())
		}
	})
	t.Run("split fd", func(t *testing.T) {
		// 两张叶子：chunk 与 tensorSplit 各自独立 backward，避免 grad 累积串扰。
		a := fdLeafT([]float64{0.3, -1.1, 2.2, 0.8, 1.5, 0.6, -0.4, 0.9}, 2, 4)
		b := fdLeafT([]float64{0.3, -1.1, 2.2, 0.8, 1.5, 0.6, -0.4, 0.9}, 2, 4)
		runFDAll(t, "chunk", []*Tensor[float64]{a}, func(ls []*Tensor[float64]) (*Tensor[float64], error) {
			parts, err := ls[0].Chunk(3, 1)
			if err != nil {
				return nil, err
			}
			total, err := parts[0].Sum()
			if err != nil {
				return nil, err
			}
			for _, p := range parts[1:] {
				s, err := p.Sum()
				if err != nil {
					return nil, err
				}
				if total, err = total.Add(s); err != nil {
					return nil, err
				}
			}
			return total, nil
		})
		runFDAll(t, "tensorSplit", []*Tensor[float64]{b}, func(ls []*Tensor[float64]) (*Tensor[float64], error) {
			parts, err := ls[0].TensorSplit(3, 1)
			if err != nil {
				return nil, err
			}
			total, err := parts[0].Sum()
			if err != nil {
				return nil, err
			}
			for _, p := range parts[1:] {
				s, err := p.Sum()
				if err != nil {
					return nil, err
				}
				if total, err = total.Add(s); err != nil {
					return nil, err
				}
			}
			return total, nil
		})
	})
	t.Run("errors", func(t *testing.T) {
		x := f64T(t, []float64{1, 2, 3}, 3)
		if _, err := x.Chunk(0, 0); !errors.Is(err, ErrDimInvalid) {
			t.Fatalf("chunk n=0 must error, got %v", err)
		}
		if _, err := x.Chunk(-1, 0); !errors.Is(err, ErrDimInvalid) {
			t.Fatalf("chunk n<0 must error, got %v", err)
		}
		if _, err := x.Chunk(2, 7); !errors.Is(err, ErrDimInvalid) {
			t.Fatalf("chunk bad dim must error, got %v", err)
		}
		if _, err := x.TensorSplit(0, 0); !errors.Is(err, ErrDimInvalid) {
			t.Fatalf("split sections=0 must error, got %v", err)
		}
		if _, err := x.TensorSplit(5, 0); !errors.Is(err, ErrShapeMismatch) {
			t.Fatalf("split sections>size must error, got %v", err)
		}
	})
}

// TestBatch10Creation linspace/logspace with boundary cases.
func TestBatch10Creation(t *testing.T) {
	t.Run("linspace", func(t *testing.T) {
		x, err := Linspace[float64](0, 1, 5)
		if err != nil {
			t.Fatal(err)
		}
		if !approxF(x.Data(), []float64{0, 0.25, 0.5, 0.75, 1}, 1e-12) {
			t.Fatalf("linspace %v", x.Data())
		}
		one, _ := Linspace[float64](2, 9, 1)
		if !approxF(one.Data(), []float64{2}, 0) {
			t.Fatalf("linspace steps=1 %v want [2]", one.Data())
		}
		same, _ := Linspace[float64](3, 3, 4)
		if !approxF(same.Data(), []float64{3, 3, 3, 3}, 0) {
			t.Fatalf("linspace start==stop %v", same.Data())
		}
	})
	t.Run("logspace", func(t *testing.T) {
		x, err := Logspace[float64](0, 2, 3, 10)
		if err != nil {
			t.Fatal(err)
		}
		if !approxF(x.Data(), []float64{1, 10, 100}, 1e-9) {
			t.Fatalf("logspace %v", x.Data())
		}
		one, _ := Logspace[float64](0, 5, 1, 2)
		if !approxF(one.Data(), []float64{1}, 1e-12) {
			t.Fatalf("logspace steps=1 %v want [1]", one.Data())
		}
		b2, _ := Logspace[float64](1, 3, 3, 2)
		if !approxF(b2.Data(), []float64{2, 4, 8}, 1e-12) {
			t.Fatalf("logspace base2 %v", b2.Data())
		}
	})
	t.Run("f32", func(t *testing.T) {
		x, err := Linspace[float32](0, 4, 3)
		if err != nil {
			t.Fatal(err)
		}
		if !approxF(x.Data(), []float32{0, 2, 4}, 1e-6) {
			t.Fatalf("linspace f32 %v", x.Data())
		}
	})
	t.Run("errors", func(t *testing.T) {
		if _, err := Linspace[float64](0, 1, 0); !errors.Is(err, ErrShapeMismatch) {
			t.Fatalf("linspace steps=0 must error, got %v", err)
		}
		if _, err := Linspace[float64](0, 1, -2); !errors.Is(err, ErrShapeMismatch) {
			t.Fatalf("linspace steps<0 must error, got %v", err)
		}
		if _, err := Logspace[float64](0, 1, 2, 0); !errors.Is(err, ErrShapeMismatch) {
			t.Fatalf("logspace base=0 must error, got %v", err)
		}
		if _, err := Logspace[float64](0, 1, 2, -10); !errors.Is(err, ErrShapeMismatch) {
			t.Fatalf("logspace base<0 must error, got %v", err)
		}
	})
}

// TestBatch10KinkBranches asserts the analytic gradient at points ±1 ulp off
// the piecewise kinks against the exact one-sided derivative (central FD is
// meaningless across a discontinuous derivative).
func TestBatch10KinkBranches(t *testing.T) {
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
