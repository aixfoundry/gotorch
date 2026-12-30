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

// TestKeepDims note: reduce drops dims (PyTorch keepdims 默认 False)；
// keepdims 变体暂未提供。
func TestKeepDims(t *testing.T) {
	x, _ := New([]float64{1, 2, 3, 4}, 2, 2)
	s, _ := x.Sum(0)
	if len(s.Shape()) != 1 || s.Shape()[0] != 2 {
		t.Fatalf("sum(0) shape %v want [2]", s.Shape())
	}
}

// TestReduce amax/amin/median forward, tie scatter, and FD.
func TestReduce(t *testing.T) {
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
		// torch 2.11.0+cu130 实测（parity_gen 同版本）：平局均分梯度——
		// 2 平局各 0.5（×2 种子 → 1）；旧钉「平局各收全量」不符 2.11。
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
		if !approxF(g, []float64{0, 1, 0, 1}, 0) {
			t.Fatalf("amax tie grad %v want [0 1 0 1]", g)
		}
	})
	t.Run("amin tie scatter", func(t *testing.T) {
		// 同 amax：torch 2.11 平局均分（2 平局各 0.5）。
		a := fdLeafT([]float64{3, -1, 2, -1}, 4)
		m, err := a.Amin(nil, false)
		if err != nil {
			t.Fatal(err)
		}
		if err := m.Backward(nil); err != nil {
			t.Fatal(err)
		}
		if !approxF(a.Grad().Data(), []float64{0, 0.5, 0, 0.5}, 0) {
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

func TestGradientForms(t *testing.T) {
	y := f64X(t, []float64{1, 4, 9, 16}, 4) // torch y values
	// A: default spacing 1 (torch [3,4,6,7])
	g, err := Gradient(y, nil, nil, nil, nil)
	if err != nil {
		t.Fatal(err)
	}
	if len(g) != 1 || !approxF(g[0].Data(), []float64{3, 4, 6, 7}, 1e-12) {
		t.Fatalf("gradient default %v", g[0].Data())
	}
	// B: scalar tensor spacing 2 (torch [1.5,2,3,3.5])
	sp := f64X(t, []float64{2}, 1)
	gb, _ := Gradient(y, sp, nil, nil, nil)
	if !approxF(gb[0].Data(), []float64{1.5, 2, 3, 3.5}, 1e-12) {
		t.Fatalf("gradient spacing=2 %v", gb[0].Data())
	}
	// C: coordinate tensor (torch [3, 2.8333, 2.4333, 2.3333])
	x := f64X(t, []float64{0, 1, 3, 6}, 4)
	gc, _ := Gradient(y, nil, nil, []*Tensor[float64]{x}, []int{0})
	if !approxF(gc[0].Data(), []float64{3, 17.0 / 6.0, 73.0 / 30.0, 2.3333333333333335}, 1e-12) {
		t.Fatalf("gradient coords %v", gc[0].Data())
	}
	// D: 2-D default dims (torch dy/dx0=[[8,12],[8,12]], dy/dx1=[[3,3],[7,7]])
	y2 := f64X(t, []float64{1, 4, 9, 16}, 2, 2)
	gd, _ := Gradient(y2, nil, nil, nil, nil)
	if len(gd) != 2 ||
		!approxF(gd[0].Data(), []float64{8, 12, 8, 12}, 1e-12) ||
		!approxF(gd[1].Data(), []float64{3, 3, 7, 7}, 1e-12) {
		t.Fatalf("gradient 2d default %v %v", gd[0].Data(), gd[1].Data())
	}
	// E: dim=1 only (torch [[3,3],[7,7]])
	g1, _ := Gradient(y2, nil, nil, nil, []int{1})
	if len(g1) != 1 || !approxF(g1[0].Data(), []float64{3, 3, 7, 7}, 1e-12) {
		t.Fatalf("gradient dim=1 %v", g1[0].Data())
	}
	// F: spacing list (torch spacing=(2,3): dy/dx0=[[4,6],[4,6]], dy/dx1=[[1,1],[2.3333,2.3333]])
	gf, _ := Gradient(y2, nil, []float64{2, 3}, nil, nil)
	if !approxF(gf[0].Data(), []float64{4, 6, 4, 6}, 1e-12) ||
		!approxF(gf[1].Data(), []float64{1, 1, 7.0 / 3.0, 7.0 / 3.0}, 1e-12) {
		t.Fatalf("gradient spacing list %v %v", gf[0].Data(), gf[1].Data())
	}
	// H: spacing scalar + dim (torch spacing=0.5 dim=0: [6,8,12,14])
	gs, _ := Gradient(y, sp, nil, nil, nil)
	_ = gs
	gsd, _ := Gradient(f64X(t, []float64{1, 4, 9, 16}, 4), f64X(t, []float64{0.5}, 1), nil, nil, []int{0})
	if !approxF(gsd[0].Data(), []float64{6, 8, 12, 14}, 1e-12) {
		t.Fatalf("gradient spacing .5 %v", gsd[0].Data())
	}
	// error paths: dim size < 2, bad spacing, coords mismatch
	if _, err := Gradient(f64X(t, []float64{1}, 1), nil, nil, nil, nil); err == nil {
		t.Fatal("gradient size-1 dim must error")
	}
	if _, err := Gradient(y, nil, []float64{0}, nil, nil); err == nil {
		t.Fatal("gradient spacing 0 must error")
	}
	if _, err := Gradient(y, nil, []float64{1, 2}, nil, nil); err == nil {
		t.Fatal("gradient spacing count mismatch must error")
	}
	if _, err := Gradient(y, nil, nil, []*Tensor[float64]{f64X(t, []float64{0, 1}, 2)}, nil); err == nil {
		t.Fatal("gradient coords numel mismatch must error")
	}
	// method form consistency
	gm, err := y.Gradient(sp, nil, nil, nil)
	if err != nil || !approxF(gm[0].Data(), gb[0].Data(), 1e-12) {
		t.Fatalf("gradient method form mismatch")
	}
}

func TestTrapezoidForms(t *testing.T) {
	y := f64X(t, []float64{1, 4, 9, 16}, 4)
	// dx=2 (torch 43)
	t1, err := y.Trapezoid(nil, 2, 0)
	if err != nil {
		t.Fatal(err)
	}
	if !approxF(t1.Data(), []float64{43}, 1e-12) || !slices.Equal(t1.Shape(), []int{}) {
		t.Fatalf("trapz dx=2 %v %v", t1.Data(), t1.Shape())
	}
	// coordinates x=[0,1,3,6] (torch 53)
	x := f64X(t, []float64{0, 1, 3, 6}, 4)
	t2, _ := y.Trapezoid(x, 0, 0)
	if !approxF(t2.Data(), []float64{53}, 1e-12) {
		t.Fatalf("trapz x %v", t2.Data())
	}
	// dim=1 on 2x3 dx=1 (torch [9, 6.5])
	y2 := f64X(t, []float64{1, 4, 9, 2, 3, 5}, 2, 3)
	t3, _ := y2.Trapezoid(nil, 1, 1)
	if !approxF(t3.Data(), []float64{9, 6.5}, 1e-12) || !slices.Equal(t3.Shape(), []int{2}) {
		t.Fatalf("trapz dim1 %v %v", t3.Data(), t3.Shape())
	}
	// dim=0 dx=2 (torch [3, 7, 14])
	t4, _ := y2.Trapezoid(nil, 2, 0)
	if !approxF(t4.Data(), []float64{3, 7, 14}, 1e-12) {
		t.Fatalf("trapz dim0 %v", t4.Data())
	}
	// 1-D x shared across lanes dim=1 (torch [15.5, 10.5])
	x3 := f64X(t, []float64{0, 1, 3}, 3)
	t5, _ := y2.Trapezoid(x3, 0, 1)
	if !approxF(t5.Data(), []float64{15.5, 10.5}, 1e-12) {
		t.Fatalf("trapz x1d %v", t5.Data())
	}
	// per-lane x (torch [15.5, 17])
	x2 := f64X(t, []float64{0, 1, 3, 0, 2, 5}, 2, 3)
	t6, _ := y2.Trapezoid(x2, 0, 1)
	if !approxF(t6.Data(), []float64{15.5, 17}, 1e-12) {
		t.Fatalf("trapz x2d %v", t6.Data())
	}
	// error: dim size < 2, bad dx, wrong x shape
	if _, err := f64X(t, []float64{1}, 1).Trapezoid(nil, 1, 0); err == nil {
		t.Fatal("trapz size-1 must error")
	}
	if _, err := y.Trapezoid(nil, -1, 0); err == nil {
		t.Fatal("trapz dx<0 must error")
	}
	if _, err := y.Trapezoid(f64X(t, []float64{0, 1}, 2), 0, 0); err == nil {
		t.Fatal("trapz x numel mismatch must error")
	}
}

func TestCumulativeTrapezoidForms(t *testing.T) {
	y := f64X(t, []float64{1, 4, 9, 16}, 4)
	// C1: dx=1 (torch [2.5, 9, 21.5])
	c1, err := CumulativeTrapezoid(y, nil, 1, 0)
	if err != nil {
		t.Fatal(err)
	}
	if !approxF(c1.Data(), []float64{2.5, 9, 21.5}, 1e-12) || !slices.Equal(c1.Shape(), []int{3}) {
		t.Fatalf("cumtrapz dx=1 %v %v", c1.Data(), c1.Shape())
	}
	// C2: 2x3 dx=2 dim=0 (torch [[3, 7, 14]])
	y2 := f64X(t, []float64{1, 4, 9, 2, 3, 5}, 2, 3)
	c2, _ := CumulativeTrapezoid(y2, nil, 2, 0)
	if !approxF(c2.Data(), []float64{3, 7, 14}, 1e-12) || !slices.Equal(c2.Shape(), []int{1, 3}) {
		t.Fatalf("cumtrapz dim0 %v %v", c2.Data(), c2.Shape())
	}
	// C3: per-lane x dim=1 (torch [[2.5,15.5],[5,17]])
	x2 := f64X(t, []float64{0, 1, 3, 0, 2, 5}, 2, 3)
	c3, _ := CumulativeTrapezoid(y2, x2, 0, 1)
	if !approxF(c3.Data(), []float64{2.5, 15.5, 5, 17}, 1e-12) || !slices.Equal(c3.Shape(), []int{2, 2}) {
		t.Fatalf("cumtrapz x2d %v %v", c3.Data(), c3.Shape())
	}
	// C4: 1-D shared x (torch [[5, 11.5], [5, 9]])
	x33 := f64X(t, []float64{0, 2, 3}, 3)
	c4, _ := CumulativeTrapezoid(y2, x33, 0, 1)
	if !approxF(c4.Data(), []float64{5, 11.5, 5, 9}, 1e-12) {
		t.Fatalf("cumtrapz x1d %v", c4.Data())
	}
}

// TestTrapzAutogradFD for differentiable members of the lane.
func TestTrapzAutogradFD(t *testing.T) {
	// torch autograd pin: trapz dx=1 of [1,4,9] gives dy=[0.5,1,0.5];
	// cumtrapz gives [1, 1.5, 0.5].
	a := fdLeafT([]float64{1, 4, 9}, 3)
	tz, err := a.Trapezoid(nil, 1, 0)
	if err != nil {
		t.Fatal(err)
	}
	s, _ := tz.Sum()
	if err := s.Backward(nil); err != nil {
		t.Fatal(err)
	}
	if !approxF(a.Grad().Data(), []float64{0.5, 1, 0.5}, 1e-12) {
		t.Fatalf("trapz grad %v", a.Grad().Data())
	}
	b := fdLeafT([]float64{1, 4, 9}, 3)
	ct, _ := b.CumulativeTrapezoid(nil, 1, 0)
	s2, _ := ct.Sum()
	if err := s2.Backward(nil); err != nil {
		t.Fatal(err)
	}
	if !approxF(b.Grad().Data(), []float64{1, 1.5, 0.5}, 1e-12) {
		t.Fatalf("cumtrapz grad %v", b.Grad().Data())
	}
	// FD cross-check on the coordinate form (y only — x is a constant
	// coordinate input here; torch also differentiates w.r.t. x
	// (dx_i = .5*(y_{i-1}+y_i)), a reported simplification in this lane).
	runFD(t, "trapz_x_y", []*Tensor[float64]{fdLeafT([]float64{1, 4, 9}, 3)},
		func(ls []*Tensor[float64]) (*Tensor[float64], error) {
			return ls[0].Trapezoid(f64X(t, []float64{0, 1, 3}, 3), 0, 0)
		})
}

func TestAminmaxForms(t *testing.T) {
	tt := f64X(t, []float64{1, 7, 4, 2}, 2, 2)
	// global (torch min=1 max=7, 0-dim)
	mn, mx, err := AminmaxGlobal(tt)
	if err != nil {
		t.Fatal(err)
	}
	if !approxF(mn.Data(), []float64{1}, 1e-12) || !approxF(mx.Data(), []float64{7}, 1e-12) ||
		len(mn.Shape()) != 0 {
		t.Fatalf("aminmax global %v %v %v", mn.Data(), mx.Data(), mn.Shape())
	}
	// dim=1 (torch min=[1,2] max=[7,4])
	m1, x1, _ := tt.Aminmax(1, false)
	if !approxF(m1.Data(), []float64{1, 2}, 1e-12) || !approxF(x1.Data(), []float64{7, 4}, 1e-12) ||
		!slices.Equal(m1.Shape(), []int{2}) {
		t.Fatalf("aminmax dim1 %v %v", m1.Data(), x1.Data())
	}
	// dim=0 keepdim (torch min=[[1,2]] max=[[4,7]])
	m0, x0, _ := Aminmax(tt, 0, true)
	if !approxF(m0.Data(), []float64{1, 2}, 1e-12) || !approxF(x0.Data(), []float64{4, 7}, 1e-12) ||
		!slices.Equal(m0.Shape(), []int{1, 2}) {
		t.Fatalf("aminmax dim0 keepdim %v %v %v", m0.Data(), x0.Data(), m0.Shape())
	}
	// negative dim
	mn2, mx2, _ := Aminmax(tt, -1, false)
	if !approxF(mn2.Data(), m1.Data(), 0) || !approxF(mx2.Data(), x1.Data(), 0) {
		t.Fatal("aminmax negative dim mismatch")
	}
	// error path
	if _, _, err := Aminmax(tt, 5, false); err == nil {
		t.Fatal("aminmax dim out of range must error")
	}
	// autograd pin (torch probe): global aminmax backward scatters grad_min
	// to the argmin and grad_max to the argmax only — [[1,1],[0,0]] for
	// equal grads over [[1,7],[4,2]].
	ag := fdLeafT([]float64{1, 7, 4, 2}, 2, 2)
	g, x, _ := AminmaxGlobal(ag)
	s, err := g.Add(x)
	if err != nil {
		t.Fatal(err)
	}
	ss, _ := s.Sum()
	if err := ss.Backward(nil); err != nil {
		t.Fatal(err)
	}
	if !approxF(ag.Grad().Data(), []float64{1, 1, 0, 0}, 1e-12) {
		t.Fatalf("aminmax global grad %v", ag.Grad().Data())
	}
	// torch probe: (mm*[1,1] + mx*[2,2]).sum() backward over [[1,7],[4,2]]
	// gives [[1,2],[2,1]] = min-scatter([1,1]) + max-scatter([2,2]).
	ad := fdLeafT([]float64{1, 7, 4, 2}, 2, 2)
	gd, xd, _ := ad.Aminmax(1, false)
	ones, _ := New([]float64{1, 1}, 2)
	twos, _ := New([]float64{2, 2}, 2)
	s1, _ := gd.Mul(ones)
	s2, _ := xd.Mul(twos)
	st, _ := s1.Add(s2)
	sts, _ := st.Sum()
	if err := sts.Backward(nil); err != nil {
		t.Fatal(err)
	}
	if !approxF(ad.Grad().Data(), []float64{1, 2, 2, 1}, 1e-12) {
		t.Fatalf("aminmax dim1 grad %v", ad.Grad().Data())
	}
}

func TestCumProdForward(t *testing.T) {
	x, _ := New([]float64{1, 2, 3, 4, 5, 6}, 2, 3)
	c1, err := x.CumProd(1)
	if err != nil {
		t.Fatal(err)
	}
	if !approxF(c1.Data(), []float64{1, 2, 6, 4, 20, 120}, 0) {
		t.Fatalf("cumprod dim1 %v", c1.Data())
	}
	c0, _ := x.CumProd(0)
	if !approxF(c0.Data(), []float64{1, 2, 3, 4, 10, 18}, 0) {
		t.Fatalf("cumprod dim0 %v", c0.Data())
	}
	if _, err := x.CumProd(2); err == nil {
		t.Fatal("cumprod bad dim must error")
	}
	if _, err := x.CumProd(-3); err == nil {
		t.Fatal("cumprod negative out-of-range dim must error")
	}
}

func TestFDCumProd(t *testing.T) {
	t.Run("noZero", func(t *testing.T) {
		a := fdLeafT([]float64{1.2, 0.7, 1.5, 2.1, 0.9, 1.3}, 2, 3)
		runFDAll(t, "cumprodNoZero", []*Tensor[float64]{a}, func(ls []*Tensor[float64]) (*Tensor[float64], error) {
			return ls[0].CumProd(-1)
		})
	})
	t.Run("dim0", func(t *testing.T) {
		a := fdLeafT([]float64{1.2, 0.7, 1.5, 2.1, 0.9, 1.3}, 3, 2)
		runFDAll(t, "cumprodDim0", []*Tensor[float64]{a}, func(ls []*Tensor[float64]) (*Tensor[float64], error) {
			return ls[0].CumProd(0)
		})
	})
	t.Run("withZero", func(t *testing.T) {
		a := fdLeafT([]float64{2, 0, 3, 4}, 4)
		runFDAll(t, "cumprodZero", []*Tensor[float64]{a}, func(ls []*Tensor[float64]) (*Tensor[float64], error) {
			return ls[0].CumProd(0)
		})
	})
}

// --- Diff ---

// torch: diff([1,3,5]) = [2,2]; n=2 = [0]; grad（探针）= [-1,0,1]。
func TestDiffBasic(t *testing.T) {
	x, _ := New([]float64{1, 3, 5}, 3)
	d1, err := Diff(x, 1, -1, nil, nil)
	if err != nil {
		t.Fatalf("Diff: %v", err)
	}
	wantF64(t, "diff n1", d1, []float64{2, 2}, 1e-12)
	d2, err := Diff(x, 2, 0, nil, nil)
	if err != nil {
		t.Fatalf("Diff n2: %v", err)
	}
	wantF64(t, "diff n2", d2, []float64{0}, 1e-12)
	// int64 沿 torch（diff int = 同语义）。
	xi, _ := New([]int64{1, 4, 9}, 3)
	di, err := Diff(xi, 1, 0, nil, nil)
	if err != nil {
		t.Fatalf("Diff int: %v", err)
	}
	for i, w := range []int64{3, 5} {
		if flatValue(di, i) != w {
			t.Errorf("diff int[%d] = %v, want %v", i, flatValue(di, i), w)
		}
	}
}

// torch: diff([1,3,5,7,9], prepend=[0], append=[0]) = [1,2,2,2,2,-9]；
// n=2 双侧各补 2 个 = [1,1,0,0,0,-11,9]（探针）。
func TestDiffEdges(t *testing.T) {
	x, _ := New([]float64{1, 3, 5, 7, 9}, 5)
	p, _ := New([]float64{0}, 1)
	a, _ := New([]float64{0}, 1)
	d, err := Diff(x, 1, 0, p, a)
	if err != nil {
		t.Fatalf("Diff edges: %v", err)
	}
	wantF64(t, "diff edges", d, []float64{1, 2, 2, 2, 2, -9}, 1e-12)
	p2, _ := New([]float64{0, 0}, 2)
	a2, _ := New([]float64{0, 0}, 2)
	d2, err := Diff(x, 2, 0, p2, a2)
	if err != nil {
		t.Fatalf("Diff n2 edges: %v", err)
	}
	wantF64(t, "diff n2 edges", d2, []float64{1, 1, 0, 0, 0, -11, 9}, 1e-12)
	// edges 只拼一次（探针 diff([1,3,5], n=2, pp=[9]) = [10,0]，非 [-17,10,0]）。
	p9, _ := New([]float64{9}, 1)
	x3, _ := New([]float64{1, 3, 5}, 3)
	d3, err := Diff(x3, 2, 0, p9, nil)
	if err != nil {
		t.Fatalf("Diff once-only: %v", err)
	}
	wantF64(t, "diff once-only", d3, []float64{10, 0}, 1e-12)
}

// torch: diff(arange(6).reshape(2,3), dim=1) = 全 1（2,2）；dim=0 → [3,3,3]；
// prepend 沿 dim0 [[7,8]] → [[-7,-7],[2,2]]。
func TestDiffDim(t *testing.T) {
	x, _ := New([]float64{0, 1, 2, 3, 4, 5}, 2, 3)
	d1, err := Diff(x, 1, 1, nil, nil)
	if err != nil {
		t.Fatalf("Diff dim1: %v", err)
	}
	wantF64(t, "diff dim1", d1, []float64{1, 1, 1, 1}, 1e-12)
	d0, err := Diff(x, 1, 0, nil, nil)
	if err != nil {
		t.Fatalf("Diff dim0: %v", err)
	}
	wantF64(t, "diff dim0", d0, []float64{3, 3, 3}, 1e-12)
	pp, _ := New([]float64{7, 8, 9}, 1, 3)
	dd, err := Diff(x, 1, 0, pp, nil)
	if err != nil {
		t.Fatalf("Diff dim0 pp: %v", err)
	}
	wantF64(t, "diff dim0 pp", dd, []float64{-7, -7, -7, 3, 3, 3}, 1e-12)
}

// torch 探针：n<0 报错；diff([1.]) → 空（shape [0]，无错）；
// edge rank 不匹配报错；2D 非 dim 维不匹配报错；rank1 dim0 时 edge 长度自由。
func TestDiffErrors(t *testing.T) {
	x, _ := New([]float64{1, 2}, 2)
	if _, err := Diff(x, -1, 0, nil, nil); !errors.Is(err, ErrShapeMismatch) {
		t.Errorf("diff n<0: %v", err)
	}
	s, _ := New([]float64{1}, 1)
	d, err := Diff(s, 1, 0, nil, nil)
	if err != nil {
		t.Fatalf("diff len1: %v", err)
	}
	if len(d.Impl.Sizes) != 1 || d.Impl.Sizes[0] != 0 {
		t.Errorf("diff len1 shape %v, want [0]", d.Impl.Sizes)
	}
	bad, _ := New([]float64{9}, 1, 1)
	if _, err := Diff(x, 1, 0, bad, nil); !errors.Is(err, ErrShapeMismatch) {
		t.Errorf("diff rank mismatch: %v", err)
	}
	// 2D 非 dim 维不匹配（torch 文案 "except along the differencing dimension"）。
	x2, _ := New([]float64{1, 2, 3, 4}, 2, 2)
	bad2, _ := New([]float64{9, 8, 7}, 3, 1)
	if _, err := Diff(x2, 1, 1, bad2, nil); !errors.Is(err, ErrShapeMismatch) {
		t.Errorf("diff non-dim size mismatch: %v", err)
	}
	// rank1 dim0：edge 长度自由（探针 pp=[9,8] → [-1,-7,1]）。
	p2, _ := New([]float64{9, 8}, 2)
	d2, err := Diff(x, 1, 0, p2, nil)
	if err != nil {
		t.Fatalf("diff edge free dim: %v", err)
	}
	wantF64(t, "diff edge free", d2, []float64{-1, -7, 1}, 1e-12)
}

// torch 探针：diff([1,3,5]) backward → grad [-1,0,1]。
func TestDiffGrad(t *testing.T) {
	x, _ := New([]float64{1, 3, 5}, 3)
	_ = x.SetRequiresGrad(true)
	d, err := Diff(x, 1, 0, nil, nil)
	if err != nil {
		t.Fatalf("Diff: %v", err)
	}
	sum, err := d.Sum()
	if err != nil {
		t.Fatalf("Sum: %v", err)
	}
	if err := sum.Backward(nil); err != nil {
		t.Fatalf("Backward: %v", err)
	}
	g := x.Grad()
	for i, w := range []float64{-1, 0, 1} {
		if math.Abs(flatValue(g, i)-w) > 1e-12 {
			t.Errorf("diff grad[%d] = %v, want %v", i, flatValue(g, i), w)
		}
	}
}

// TestSegmentReducePins: torch segment_reduce 探针钉值（lengths/offsets、
// sum/max/mean、initial）。

func TestSegmentReducePins(t *testing.T) {
	data, _ := tensorFrom([]float64{1, 2, 3, 4, 5}, []int{5})
	lengths, _ := tensorFrom([]int64{2, 1, 2}, []int{3})
	s, err := SegmentReduce(data, "sum", lengths, nil, 0)
	if err != nil {
		t.Fatalf("segment sum: %v", err)
	}
	checkPinsF64(t, "segment sum", s.Data(), []float64{3, 3, 9}, 0)
	mx, err := SegmentReduce(data, "max", lengths, nil, 0)
	if err != nil {
		t.Fatalf("segment max: %v", err)
	}
	checkPinsF64(t, "segment max", mx.Data(), []float64{2, 3, 5}, 0)
	mn, err := SegmentReduce(data, "mean", lengths, nil, 0)
	if err != nil {
		t.Fatalf("segment mean: %v", err)
	}
	checkPinsF64(t, "segment mean", mn.Data(), []float64{1.5, 3, 4.5}, 0)
	offsets, _ := tensorFrom([]int64{0, 2, 3}, []int{3})
	so, err := SegmentReduce(data, "sum", nil, offsets, 0)
	if err != nil {
		t.Fatalf("segment offsets: %v", err)
	}
	checkPinsF64(t, "segment offsets", so.Data(), []float64{3, 3}, 0)
	// initial 值语义（sum 加 initial）。
	si, err := SegmentReduce(data, "sum", lengths, nil, 10)
	if err != nil {
		t.Fatalf("segment initial: %v", err)
	}
	checkPinsF64(t, "segment initial", si.Data(), []float64{13, 13, 19}, 0)
	// 错误路径：非法 reduction、双参、越界。
	if _, err := SegmentReduce(data, "prod", lengths, nil, 0); err == nil {
		t.Fatal("bad reduction should error")
	}
	if _, err := SegmentReduce(data, "sum", lengths, offsets, 0); err == nil {
		t.Fatal("lengths+offsets should error")
	}
	badOff, _ := tensorFrom([]int64{0, 99}, []int{2})
	if _, err := SegmentReduce(data, "sum", nil, badOff, 0); err == nil {
		t.Fatal("offsets out of range should error")
	}
}

// TestCumMaxMin forward values, first-seen tie indices and scatter backward.
func TestCumMaxMin(t *testing.T) {
	x := f64T(t, []float64{3, 1, 3, 2}, 4)
	cm, im, err := x.CumMax(0)
	if err != nil {
		t.Fatal(err)
	}
	if !approxF(cm.Data(), []float64{3, 3, 3, 3}, 0) {
		t.Fatalf("cummax %v", cm.Data())
	}
	// tie at index 2 (value 3) keeps the first-seen index 0.
	if !slices.Equal(im.Data(), []int64{0, 0, 0, 0}) {
		t.Fatalf("cummax idx %v", im.Data())
	}
	cn, in, err := x.CumMin(0)
	if err != nil {
		t.Fatal(err)
	}
	if !approxF(cn.Data(), []float64{3, 1, 1, 1}, 0) {
		t.Fatalf("cummin %v", cn.Data())
	}
	if !slices.Equal(in.Data(), []int64{0, 1, 1, 1}) {
		t.Fatalf("cummin idx %v", in.Data())
	}
	// 2-D along dim 1 (row lanes).
	y := f64T(t, []float64{5, 2, 8, 2}, 2, 2)
	cm2, im2, err := y.CumMax(1)
	if err != nil {
		t.Fatal(err)
	}
	// row0 [5,2] → [5,5] idx [0,0]; row1 [8,2] → [8,8] idx [0,0].
	if !approxF(cm2.Data(), []float64{5, 5, 8, 8}, 0) || !slices.Equal(im2.Data(), []int64{0, 0, 0, 0}) {
		t.Fatalf("cummax2 %v %v", cm2.Data(), im2.Data())
	}
	// backward scatters through indices: row lane.
	a := fdLeafT([]float64{1, 3, 2}, 3)
	v, _, _ := a.CumMax(0)
	if err := v.Backward(fdLeafT([]float64{10, 20, 30}, 3)); err != nil {
		t.Fatal(err)
	}
	// cummax = [1,3,3], idx = [0,1,1]: grad [10,0,0]+[0,20,0]+[0,0,30] → [10,50,0].
	if !approxF(a.Grad().Data(), []float64{10, 50, 0}, 0) {
		t.Fatalf("cummax grad %v", a.Grad().Data())
	}
	if _, _, err := x.CumMax(5); err == nil {
		t.Fatal("bad dim must error")
	}
}

// TestFDCumMaxMin FD over cummax/cummin on a lane with interior extrema.
func TestFDCumMaxMin(t *testing.T) {
	a := fdLeafT([]float64{0.3, 1.4, 0.9, 1.1}, 4)
	runFDAll(t, "cummax", []*Tensor[float64]{a}, func(ls []*Tensor[float64]) (*Tensor[float64], error) {
		v, _, err := ls[0].CumMax(0)
		return v, err
	})
	b := fdLeafT([]float64{2.2, -0.6, -1.1, 0.8}, 4)
	runFDAll(t, "cummin", []*Tensor[float64]{b}, func(ls []*Tensor[float64]) (*Tensor[float64], error) {
		v, _, err := ls[0].CumMin(0)
		return v, err
	})
	// 2-D along a middle dim.
	c := fdLeafT([]float64{0.5, 1.2, 0.3, 1.8, -0.4, 1.0}, 2, 3)
	runFDAll(t, "cummaxDim", []*Tensor[float64]{c}, func(ls []*Tensor[float64]) (*Tensor[float64], error) {
		v, _, err := ls[0].CumMax(1)
		return v, err
	})
}

// --- 极值归约直访内核：torch 探针钉值 + 位级并行（reduce_extreme） ---

// TestReduceExtremeTorchPins torch 2.4.0+cu121 探针钉值（2026-12 实测，
// max/min/argmax/argmin 与 f16/f32/f64/bf16 一致）：
//   - max/min：NaN 恒胜（结果=最后一个 NaN）、平局保留后值（±0 取后者）；
//   - argmax/argmin：值大者胜，tie 与 NaN 取更小索引（NaN 算极值）。
func TestReduceExtremeTorchPins(t *testing.T) {
	nanB := math.Float64bits(math.NaN())
	pz, nz := math.Float64bits(0), math.Float64bits(math.Copysign(0, -1))
	cases := []struct {
		name       string
		data       []float64
		maxB, minB uint64
		amax, amin int64
	}{
		{"tie", []float64{1, 5, 5, 2}, math.Float64bits(5), math.Float64bits(1), 1, 0},
		{"nan_mid", []float64{1, math.NaN(), 3}, nanB, nanB, 1, 1},
		{"nan_lead_dup", []float64{math.NaN(), math.NaN(), 3}, nanB, nanB, 0, 0},
		{"nan_vs_inf", []float64{1, math.Inf(1), math.Inf(-1), math.NaN()}, nanB, nanB, 3, 3},
		{"negzero_then_zero", []float64{math.Copysign(0, -1), 0}, pz, pz, 0, 0},
		{"zero_then_negzero", []float64{0, math.Copysign(0, -1)}, nz, nz, 0, 0},
		{"inf_max", []float64{1, math.Inf(1), 2}, math.Float64bits(math.Inf(1)), math.Float64bits(1), 1, 0},
		{"inf_min", []float64{math.Inf(-1), 1, 2}, math.Float64bits(2), math.Float64bits(math.Inf(-1)), 2, 0},
	}
	for _, c := range cases {
		t.Run(c.name, func(t *testing.T) {
			x := f64T(t, c.data, len(c.data))
			mx, err := x.Max()
			if err != nil {
				t.Fatal(err)
			}
			mn, _ := x.Min()
			am, _ := x.ArgMax()
			an, _ := x.ArgMin()
			if v, _ := mx.Item(); math.Float64bits(v) != c.maxB {
				t.Fatalf("max bits %x want %x", math.Float64bits(v), c.maxB)
			}
			if v, _ := mn.Item(); math.Float64bits(v) != c.minB {
				t.Fatalf("min bits %x want %x", math.Float64bits(v), c.minB)
			}
			if v, _ := am.Item(); v != c.amax {
				t.Fatalf("argmax %d want %d", v, c.amax)
			}
			if v, _ := an.Item(); v != c.amin {
				t.Fatalf("argmin %d want %d", v, c.amin)
			}
		})
	}
	t.Run("int64 argmax", func(t *testing.T) {
		x, _ := New([]int64{3, 1, 4, 1}, 4)
		am, _ := x.ArgMax()
		if v, _ := am.Item(); v != 2 {
			t.Fatalf("int argmax %d want 2", v)
		}
		an, _ := x.ArgMin()
		if v, _ := an.Item(); v != 1 {
			t.Fatalf("int argmin %d want 1", v)
		}
	})
}

// TestReduceExtremePinsF32 mirrors the pinned matrix in f32 (half 域经
// boxed fold，规则同 f32 探针).
func TestReduceExtremePinsF32(t *testing.T) {
	x, _ := New([]float32{1, 5, 5, 2}, 4)
	am, _ := x.ArgMax()
	if v, _ := am.Item(); v != 1 {
		t.Fatalf("argmax %v want 1", v)
	}
	nz := math.Float32bits(float32(math.Copysign(0, -1)))
	y, _ := New([]float32{0, float32(math.Copysign(0, -1))}, 2)
	mx, _ := y.Max()
	if v, _ := mx.Item(); math.Float32bits(v) != nz {
		t.Fatalf("max(+0,-0) bits %x want -0", math.Float32bits(v))
	}
}

// TestReduceProdPins prod 数值参考（torch 探针：容差显式——乘序舍入差异
// 限 1e-6 相对）与特殊值（0/NaN/Inf 传播与顺序无关）.
func TestReduceProdPins(t *testing.T) {
	x := f64T(t, []float64{1.1, 2.2, 3.3}, 3)
	p, _ := x.Prod()
	if v, _ := p.Item(); !approxF([]float64{v}, []float64{7.986000000000001}, 1e-12) {
		t.Fatalf("prod f64 %v", v)
	}
	x32, _ := New([]float32{1.1, 2.2, 3.3}, 3)
	p32, _ := x32.Prod()
	if v, _ := p32.Item(); !approxF([]float32{v}, []float32{7.986000061035156}, 1e-6) {
		t.Fatalf("prod f32 %v", v)
	}
	pd, _ := ProdDims(f64T(t, []float64{1.1, 2.2, 3.3, 4.4}, 2, 2), []int{0}, false)
	if !approxF(pd.Data(), []float64{3.6300000000000003, 9.680000000000001}, 1e-12) {
		t.Fatalf("prod dim0 %v", pd.Data())
	}
	z, _ := New([]float64{2, 0, 3}, 3)
	pz, _ := z.Prod()
	if v, _ := pz.Item(); v != 0 {
		t.Fatalf("prod zero %v", v)
	}
	n, _ := New([]float64{1.5, math.NaN(), 2.5}, 3)
	pn, _ := n.Prod()
	if v, _ := pn.Item(); !math.IsNaN(v) {
		t.Fatalf("prod nan %v", v)
	}
	i, _ := New([]float64{math.Inf(1), 2, 0.5}, 3)
	pi, _ := i.Prod()
	if v, _ := pi.Item(); !math.IsInf(v, 1) {
		t.Fatalf("prod inf %v", v)
	}
}

// TestReduceExtremeBitwiseParallel 强制并行（threshold=1、4 workers）与
// 串行内核逐位一致：det 数据 + NaN/±0/±Inf/dup-max 对抗数据，contig 直访
// 与 strided 回退两路.
func TestReduceExtremeBitwiseParallel(t *testing.T) {
	det := detTensor[float64](t, []int{3, 5, 7})
	runSerialParallel(t, "max_det", func() (*Tensor[float64], error) { return det.Max() })
	runSerialParallel(t, "min_det", func() (*Tensor[float64], error) { return det.Min() })
	runSerialParallel(t, "argmax_det", func() (*Tensor[int64], error) { return det.ArgMax() })
	runSerialParallel(t, "argmin_det", func() (*Tensor[int64], error) { return det.ArgMin() })
	runSerialParallel(t, "prod_all_det", func() (*Tensor[float64], error) { return det.Prod() })
	runSerialParallel(t, "prod_dim0_det", func() (*Tensor[float64], error) { return ProdDims(det, []int{0}, false) })
	runSerialParallel(t, "prod_dim1_keep_det", func() (*Tensor[float64], error) { return ProdDims(det, []int{1}, true) })
	runSerialParallel(t, "prod_dim_all_det", func() (*Tensor[float64], error) { return ProdDims(det, nil, false) })

	// 对抗值：NaN 首中尾、重复极值、±0、±Inf（无舍入类逐位、prod 只走
	// 槽内串行序——同序即同位）。
	adv := f64T(t, []float64{
		5, math.NaN(), 5, 0, math.Copysign(0, -1),
		math.Inf(1), math.Inf(-1), math.NaN(), 5, -9,
	}, 2, 5)
	runSerialParallel(t, "max_adv", func() (*Tensor[float64], error) { return adv.Max() })
	runSerialParallel(t, "min_adv", func() (*Tensor[float64], error) { return adv.Min() })
	runSerialParallel(t, "argmax_adv", func() (*Tensor[int64], error) { return adv.ArgMax() })
	runSerialParallel(t, "argmin_adv", func() (*Tensor[int64], error) { return adv.ArgMin() })

	// strided 回退（Transpose 视图）与 contig 直访结果一致。
	sq := f64T(t, []float64{1, 5, 5, 2}, 2, 2)
	tr, _ := sq.Transpose(0, 1)
	cf := tr.Contiguous()
	m1, _ := tr.Max()
	m2, _ := cf.Max()
	bitsEqual(t, "max_strided", m2, m1)
	a1, _ := tr.ArgMax()
	a2, _ := cf.ArgMax()
	bitsEqual(t, "argmax_strided", a2, a1)
	p1, _ := ProdDims(tr, []int{0}, false)
	p2, _ := ProdDims(cf, []int{0}, false)
	bitsEqual(t, "prod_strided", p2, p1)
}

// TestReduceExtremeWorkerMatrix 合并律钉值：任意 worker 数（含非整除块）
// 的并行结果与串行逐位一致——tie→后块、NaN→最后一个 NaN、argmax 首现.
func TestReduceExtremeWorkerMatrix(t *testing.T) {
	oldT := parallelThreshold
	parallelThreshold = 1
	t.Cleanup(func() { parallelThreshold = oldT })
	// n=977 素数 → 块长非整除；数据埋入首/中/尾 NaN 与重复极值。
	n := 977
	data := make([]float64, n)
	for i := range data {
		data[i] = float64((i*97)%131) - 65
	}
	data[0] = math.Copysign(0, -1)
	data[1] = 5
	data[488] = 5
	data[489] = 0
	data[975] = math.NaN()
	data[976] = 5
	x := f64T(t, data, n)
	setParallelKnob(t, 1)
	refMax, _ := x.Max()
	refMin, _ := x.Min()
	refAM, _ := x.ArgMax()
	refAN, _ := x.ArgMin()
	for _, k := range []int{2, 3, 5, 8, 16} {
		setParallelKnob(t, k)
		mx, _ := x.Max()
		bitsEqual(t, "max", refMax, mx)
		mn, _ := x.Min()
		bitsEqual(t, "min", refMin, mn)
		am, _ := x.ArgMax()
		bitsEqual(t, "argmax", refAM, am)
		an, _ := x.ArgMin()
		bitsEqual(t, "argmin", refAN, an)
	}
	// max/min 语义钉值（并行合并律成立的前提）：NaN 在 975 恒胜 → argmax
	// 首现 NaN 索引。
	if v, _ := refMax.Item(); !math.IsNaN(v) {
		t.Fatalf("max %v want NaN", v)
	}
	if v, _ := refAM.Item(); v != 975 {
		t.Fatalf("argmax %d want 975", v)
	}
}
