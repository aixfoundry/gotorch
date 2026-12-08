package gotorch

import (
	"errors"
	"math"
	"slices"
	"testing"
)

func TestReductions(t *testing.T) {
	t.Run("f64 sum all and dims", func(t *testing.T) {
		x, _ := New([]float64{1, 2, 3, 4, 5, 6}, 2, 3)
		s, err := x.Sum()
		if err != nil {
			t.Fatal(err)
		}
		if v, _ := s.Item(); v != 21 {
			t.Fatalf("sum %v want 21", v)
		}
		s0, _ := x.Sum(0) // 消去行 → 列和 [1+4,2+5,3+6]
		if !approxF(s0.Data(), []float64{5, 7, 9}, 1e-6) || len(s0.Shape()) != 1 {
			t.Fatalf("sum(0) %v shape %v", s0.Data(), s0.Shape())
		}
		s1, _ := x.Sum(1) // 消去列 → 行和 [6,15]
		if !approxF(s1.Data(), []float64{6, 15}, 1e-6) {
			t.Fatalf("sum(1) %v want [6 15]", s1.Data())
		}
		sN, _ := x.Sum(-1)
		if !approxF(sN.Data(), []float64{6, 15}, 1e-6) {
			t.Fatalf("sum(-1) %v", sN.Data())
		}
	})
	t.Run("f32 mean all and dims", func(t *testing.T) {
		x, _ := New([]float32{1, 2, 3, 4}, 2, 2)
		m, _ := x.Mean()
		if v, _ := m.Item(); v != 2.5 {
			t.Fatalf("mean %v want 2.5", v)
		}
		m1, _ := x.Mean(0)
		if !approxF(m1.Data(), []float32{2, 3}, 1e-6) {
			t.Fatalf("mean(0) %v", m1.Data())
		}
	})
	t.Run("i64 sum", func(t *testing.T) {
		x, _ := New([]int64{1, 2, 3}, 3)
		s, _ := x.Sum()
		if v, _ := s.Item(); v != 6 {
			t.Fatalf("sum %v", v)
		}
	})
	t.Run("max min", func(t *testing.T) {
		x, _ := New([]float64{3, -1, 4, 1}, 2, 2)
		mx, _ := x.Max()
		if v, _ := mx.Item(); v != 4 {
			t.Fatalf("max %v", v)
		}
		mn, _ := x.Min()
		if v, _ := mn.Item(); v != -1 {
			t.Fatalf("min %v", v)
		}
	})
	t.Run("argmax first occurrence", func(t *testing.T) {
		x, _ := New([]float32{1, 5, 5, 2}, 4)
		a, err := x.ArgMax()
		if err != nil {
			t.Fatal(err)
		}
		if v, _ := a.Item(); v != 1 {
			t.Fatalf("argmax %v want 1 (first of ties)", v)
		}
	})
	t.Run("errors", func(t *testing.T) {
		x, _ := New([]float64{1, 2}, 2)
		if _, err := x.Sum(5); err == nil {
			t.Fatal("dim 5 of 1-dim must error")
		}
		e, _ := New([]float64{}, 0)
		if _, err := e.ArgMax(); err == nil {
			t.Fatal("argmax of empty must error")
		}
		if _, err := e.Mean(); err == nil {
			t.Fatal("mean of empty must error")
		}
	})
	t.Run("reduce over expanded view", func(t *testing.T) {
		b, _ := New([]float64{1, 2, 3}, 3)
		e, _ := b.Expand(2, 3)
		s, _ := e.Sum(0)
		if !approxF(s.Data(), []float64{2, 4, 6}, 1e-6) {
			t.Fatalf("sum over stride0 dim %v want [2 4 6]", s.Data())
		}
	})
}

// TestKeepDimsP1 note: P1 reduce drops dims (PyTorch keepdims 默认 False)；
// keepdims 变体随 P2 的 out 机制一并补。
func TestKeepDimsP1(t *testing.T) {
	x, _ := New([]float64{1, 2, 3, 4}, 2, 2)
	s, _ := x.Sum(0)
	if len(s.Shape()) != 1 || s.Shape()[0] != 2 {
		t.Fatalf("sum(0) shape %v want [2]", s.Shape())
	}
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

// TestFDLogCumSumExp checks the suffix-softmax backward against FD.
func TestFDLogCumSumExp(t *testing.T) {
	x := fdLeafT([]float64{-1, 0.5, 2, -0.3, 1.1, 0.2}, 2, 3)
	runFDAll(t, "logcumsumexp", []*Tensor[float64]{x}, func(ls []*Tensor[float64]) (*Tensor[float64], error) {
		return ls[0].LogCumSumExp(1)
	})
	x2 := fdLeafT([]float64{0.3, -2, 1.5, 0.7}, 4)
	runFD(t, "logcumsumexp1d", []*Tensor[float64]{x2}, func(ls []*Tensor[float64]) (*Tensor[float64], error) {
		return ls[0].LogCumSumExp(-1)
	})
}

// TestLogCumSumExpHand: 手算对照 torch.logcumsumexp 2.12.1 表值（f64）：
// lane [1,2,3] → [1, log(e+e²), log(e+e²+e³)]；lane [3,1,2] →
// [3, log(e³+e), log(e³+e+e²)]（末位 = 3.4076059644443806）。
func TestLogCumSumExpHand(t *testing.T) {
	x := f64T(t, []float64{1, 2, 3, 3, 1, 2}, 2, 3)
	out, err := NoGradErr(func() (*Tensor[float64], error) { return x.LogCumSumExp(1) })
	if err != nil {
		t.Fatal(err)
	}
	want := []float64{1, 2.3132616875182226, 3.4076059644443806, 3, 3.1269280110429727, 3.4076059644443806}
	if !approxF(out.Data(), want, 1e-12) {
		t.Fatalf("logcumsumexp %v, want %v", out.Data(), want)
	}
	// 稳定性：大数不溢出。exp(1000) 会溢出，log 域结果应 ≈ 1000+log(k)。
	big := f64T(t, []float64{1000, 1000, 1000}, 3)
	bout, err := NoGradErr(func() (*Tensor[float64], error) { return big.LogCumSumExp(0) })
	if err != nil {
		t.Fatal(err)
	}
	bw := bout.Data()
	if !approxF(bw, []float64{1000, 1000 + math.Log(2), 1000 + math.Log(3)}, 1e-9) {
		t.Fatalf("logcumsumexp big %v", bw)
	}
}

// TestCountNonzero: 全量与按维手算；int64 输出；dims 校验。
func TestCountNonzero(t *testing.T) {
	x := f64T(t, []float64{1, 0, 2, 0, 0, 3}, 2, 3)
	all, err := CountNonzero(x)
	if err != nil {
		t.Fatal(err)
	}
	if v, _ := all.Item(); v != 3 {
		t.Fatalf("count_nonzero all %v", v)
	}
	if len(all.Shape()) != 0 {
		t.Fatalf("count_nonzero shape %v", all.Shape())
	}
	d0, err := CountNonzero(x, 0)
	if err != nil {
		t.Fatal(err)
	}
	if !eqInt64s(d0.Data(), []int64{1, 0, 2}) {
		t.Fatalf("count dim0 %v", d0.Data())
	}
	d1, err := CountNonzero(x, -1)
	if err != nil {
		t.Fatal(err)
	}
	if !eqInt64s(d1.Data(), []int64{2, 1}) {
		t.Fatalf("count dim1 %v", d1.Data())
	}
	// 多维 dims。
	xyz, _ := New([]int64{0, 1, 2, 0, 3, 0, 0, 0, 0, 1, 0, 1}, 2, 2, 3)
	cnt, err := CountNonzero(xyz, 1, 2)
	if err != nil {
		t.Fatal(err)
	}
	if !eqInt64s(cnt.Data(), []int64{3, 2}) {
		t.Fatalf("count dims(1,2) %v", cnt.Data())
	}
	if _, err := CountNonzero(x, 2); err == nil {
		t.Fatal("dim out of range must error")
	}
	// 无梯度：非 leaf 不建图（count_nonzero 不可微）。
	if _, err := CountNonzero(f64T(t, []float64{0}, 1)); err != nil {
		t.Fatal(err)
	}
}

func eqInt64s(a, b []int64) bool {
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
func TestArgMinCumSum(t *testing.T) {
	t.Run("argmin first of ties", func(t *testing.T) {
		x, _ := New([]float64{3, 1, 1, 2}, 4)
		a, err := x.ArgMin()
		if err != nil {
			t.Fatal(err)
		}
		if v, _ := a.Item(); v != 1 {
			t.Fatalf("argmin %v want 1", v)
		}
		e, _ := New([]float64{}, 0)
		if _, err := e.ArgMin(); err == nil {
			t.Fatal("argmin of empty must error")
		}
	})
	t.Run("cumsum dims", func(t *testing.T) {
		x, _ := New([]float64{1, 2, 3, 4, 5, 6}, 2, 3)
		c0, err := x.CumSum(0)
		if err != nil {
			t.Fatal(err)
		}
		if !approxF(c0.Data(), []float64{1, 2, 3, 5, 7, 9}, 0) {
			t.Fatalf("cumsum0 %v", c0.Data())
		}
		c1, _ := x.CumSum(-1)
		if !approxF(c1.Data(), []float64{1, 3, 6, 4, 9, 15}, 0) {
			t.Fatalf("cumsum-1 %v", c1.Data())
		}
		if _, err := x.CumSum(2); err == nil {
			t.Fatal("cumsum dim 2 must error")
		}
	})
}

func TestLogSumExpVarForward(t *testing.T) {
	t.Run("logsumexp rows", func(t *testing.T) {
		x, _ := New([]float64{1, 2, 3, 4}, 2, 2)
		l, err := x.LogSumExp([]int{1}, false)
		if err != nil {
			t.Fatal(err)
		}
		want := []float64{
			math.Log(math.Exp(1) + math.Exp(2)),
			math.Log(math.Exp(3) + math.Exp(4)),
		}
		if !approxF(l.Data(), want, 1e-9) || len(l.Shape()) != 1 {
			t.Fatalf("lse %v shape %v", l.Data(), l.Shape())
		}
		lk, _ := x.LogSumExp([]int{1}, true)
		if len(lk.Shape()) != 2 || lk.Shape()[0] != 2 || lk.Shape()[1] != 1 {
			t.Fatalf("lse keepdims shape %v", lk.Shape())
		}
		all, _ := x.LogSumExp(nil, false)
		wantAll := 0.0
		for _, v := range x.Data() {
			wantAll += math.Exp(v)
		}
		if v, _ := all.Item(); math.Abs(v-math.Log(wantAll)) > 1e-9 {
			t.Fatalf("lse all %v", v)
		}
	})
	t.Run("var all biased and unbiased", func(t *testing.T) {
		x, _ := New([]float64{1, 2, 3, 4}, 4)
		vb, err := x.Var(nil, false)
		if err != nil {
			t.Fatal(err)
		}
		if v, _ := vb.Item(); math.Abs(v-1.25) > 1e-9 {
			t.Fatalf("biased var %v want 1.25", v)
		}
		vu, _ := x.Var(nil, true)
		if v, _ := vu.Item(); math.Abs(v-5.0/3.0) > 1e-9 {
			t.Fatalf("unbiased var %v want 5/3", v)
		}
	})
	t.Run("var per dim", func(t *testing.T) {
		x, _ := New([]float64{1, 2, 3, 4}, 2, 2)
		v0, _ := x.Var([]int{0}, false)
		if !approxF(v0.Data(), []float64{1, 1}, 1e-9) {
			t.Fatalf("var0 %v", v0.Data())
		}
		v1, _ := x.Var([]int{1}, true)
		if !approxF(v1.Data(), []float64{0.5, 0.5}, 1e-9) {
			t.Fatalf("var1 %v", v1.Data())
		}
	})
}

func TestFDReduceExtra(t *testing.T) {
	xdata := []float64{0.3, -1.1, 2.2, 0.8, 1.5, 0.6}
	t.Run("cumsum0", func(t *testing.T) {
		a := fdLeafT(xdata, 2, 3)
		runFDAll(t, "cumsum0", []*Tensor[float64]{a}, func(ls []*Tensor[float64]) (*Tensor[float64], error) {
			return ls[0].CumSum(0)
		})
	})
	t.Run("cumsum1", func(t *testing.T) {
		a := fdLeafT(xdata, 2, 3)
		runFDAll(t, "cumsum1", []*Tensor[float64]{a}, func(ls []*Tensor[float64]) (*Tensor[float64], error) {
			return ls[0].CumSum(-1)
		})
	})
	t.Run("logsumexp dim", func(t *testing.T) {
		a := fdLeafT(xdata, 2, 3)
		runFDAll(t, "logsumexpDim", []*Tensor[float64]{a}, func(ls []*Tensor[float64]) (*Tensor[float64], error) {
			return ls[0].LogSumExp([]int{1}, false)
		})
	})
	t.Run("logsumexp keepdims", func(t *testing.T) {
		a := fdLeafT(xdata, 2, 3)
		runFDAll(t, "logsumexpKeep", []*Tensor[float64]{a}, func(ls []*Tensor[float64]) (*Tensor[float64], error) {
			return ls[0].LogSumExp([]int{0}, true)
		})
	})
	t.Run("logsumexp all", func(t *testing.T) {
		a := fdLeafT(xdata, 2, 3)
		runFDAll(t, "logsumexpAll", []*Tensor[float64]{a}, func(ls []*Tensor[float64]) (*Tensor[float64], error) {
			return ls[0].LogSumExp(nil, false)
		})
	})
	t.Run("var unbiased dim0", func(t *testing.T) {
		a := fdLeafT(xdata, 2, 3)
		runFDAll(t, "varUnbiased", []*Tensor[float64]{a}, func(ls []*Tensor[float64]) (*Tensor[float64], error) {
			return ls[0].Var([]int{0}, true)
		})
	})
	t.Run("var biased dim1", func(t *testing.T) {
		a := fdLeafT(xdata, 2, 3)
		runFDAll(t, "varBiased", []*Tensor[float64]{a}, func(ls []*Tensor[float64]) (*Tensor[float64], error) {
			return ls[0].Var([]int{1}, false)
		})
	})
	t.Run("var all", func(t *testing.T) {
		a := fdLeafT(xdata, 2, 3)
		runFDAll(t, "varAll", []*Tensor[float64]{a}, func(ls []*Tensor[float64]) (*Tensor[float64], error) {
			return ls[0].Var(nil, false)
		})
	})
}
