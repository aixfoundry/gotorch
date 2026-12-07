package gotorch

import (
	"math"
	"testing"
)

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
