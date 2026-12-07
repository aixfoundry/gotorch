package gotorch

import (
	"math"
	"testing"
)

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

func TestStdForward(t *testing.T) {
	x, _ := New([]float64{1, 2, 3, 4}, 4)
	sb, err := x.Std(nil, false)
	if err != nil {
		t.Fatal(err)
	}
	if v, _ := sb.Item(); math.Abs(v-math.Sqrt(1.25)) > 1e-12 {
		t.Fatalf("std biased %v", v)
	}
	su, _ := x.Std(nil, true)
	if v, _ := su.Item(); math.Abs(v-math.Sqrt(5.0/3.0)) > 1e-12 {
		t.Fatalf("std unbiased %v", v)
	}
	y, _ := New([]float64{1, 2, 3, 4}, 2, 2)
	s0, _ := y.Std([]int{0}, false)
	if !approxF(s0.Data(), []float64{1, 1}, 1e-12) {
		t.Fatalf("std dim0 %v", s0.Data())
	}
}

func TestStdZeroGrad(t *testing.T) {
	x := fdLeafT([]float64{2, 2, 2}, 3)
	s, err := x.Std(nil, false)
	if err != nil {
		t.Fatal(err)
	}
	if err := s.Backward(nil); err != nil {
		t.Fatal(err)
	}
	if !approxF(x.Grad().Data(), []float64{0, 0, 0}, 0) {
		t.Fatalf("std zero grad %v", x.Grad().Data())
	}
}

func TestFDStd(t *testing.T) {
	data := []float64{0.3, -1.1, 2.2, 0.8, 1.5, 0.6}
	t.Run("allBiased", func(t *testing.T) {
		a := fdLeafT(data, 2, 3)
		runFDAll(t, "stdAllBiased", []*Tensor[float64]{a}, func(ls []*Tensor[float64]) (*Tensor[float64], error) {
			return ls[0].Std(nil, false)
		})
	})
	t.Run("allUnbiased", func(t *testing.T) {
		a := fdLeafT(data, 2, 3)
		runFDAll(t, "stdAllUnbiased", []*Tensor[float64]{a}, func(ls []*Tensor[float64]) (*Tensor[float64], error) {
			return ls[0].Std(nil, true)
		})
	})
	t.Run("dim0Unbiased", func(t *testing.T) {
		a := fdLeafT(data, 2, 3)
		runFDAll(t, "stdDim0", []*Tensor[float64]{a}, func(ls []*Tensor[float64]) (*Tensor[float64], error) {
			return ls[0].Std([]int{0}, true)
		})
	})
	t.Run("dim1Biased", func(t *testing.T) {
		a := fdLeafT(data, 2, 3)
		runFDAll(t, "stdDim1", []*Tensor[float64]{a}, func(ls []*Tensor[float64]) (*Tensor[float64], error) {
			return ls[0].Std([]int{1}, false)
		})
	})
}
