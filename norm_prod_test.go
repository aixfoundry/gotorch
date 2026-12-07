package gotorch

import (
	"math"
	"slices"
	"testing"
)

func TestNormForward(t *testing.T) {
	x, _ := New([]float64{1, -2, 3, -4, 5, -6}, 2, 3)
	one, err := x.Norm(1, []int{1}, false)
	if err != nil {
		t.Fatal(err)
	}
	if !approxF(one.Data(), []float64{6, 15}, 1e-12) {
		t.Fatalf("norm1 %v", one.Data())
	}
	two, _ := x.Norm(2, []int{1}, true)
	if !slices.Equal(two.Shape(), []int{2, 1}) ||
		!approxF(two.Data(), []float64{math.Sqrt(14), math.Sqrt(77)}, 1e-12) {
		t.Fatalf("norm2 keep %v shape %v", two.Data(), two.Shape())
	}
	inf, _ := x.Norm(math.Inf(1), []int{1}, false)
	if !approxF(inf.Data(), []float64{3, 6}, 1e-12) {
		t.Fatalf("normInf %v", inf.Data())
	}
	all, _ := x.Norm(1, nil, false)
	if v, _ := all.Item(); math.Abs(v-21) > 1e-12 {
		t.Fatalf("norm1 all %v", v)
	}
	if _, err := x.Norm(3, []int{1}, false); err == nil {
		t.Fatal("norm p=3 must error")
	}
	if _, err := x.Norm(0, nil, false); err == nil {
		t.Fatal("norm p=0 must error")
	}
}

func TestFDNorm(t *testing.T) {
	cases := []struct {
		name string
		p    float64
		dims []int
		keep bool
	}{
		{"p1dim", 1, []int{1}, false},
		{"p2dim", 2, []int{1}, false},
		{"p2keep", 2, []int{0}, true},
		{"pInfdim", math.Inf(1), []int{1}, false},
		{"pInfall", math.Inf(1), nil, false},
	}
	for _, tt := range cases {
		t.Run(tt.name, func(t *testing.T) {
			a := fdLeafT([]float64{0.3, -1.1, 2.2, 0.8, 1.5, -0.6}, 2, 3)
			runFDAll(t, tt.name, []*Tensor[float64]{a}, func(ls []*Tensor[float64]) (*Tensor[float64], error) {
				return ls[0].Norm(tt.p, tt.dims, tt.keep)
			})
		})
	}
}

// TestNormZeroGrad checks the p=2 subgradient at x=0 is zero.
func TestNormZeroGrad(t *testing.T) {
	x := fdLeafT([]float64{-1, 0, 1}, 3)
	n, err := x.Norm(2, nil, false)
	if err != nil {
		t.Fatal(err)
	}
	if err := n.Backward(nil); err != nil {
		t.Fatal(err)
	}
	want := []float64{-1 / math.Sqrt2, 0, 1 / math.Sqrt2}
	if !approxF(x.Grad().Data(), want, 1e-12) {
		t.Fatalf("norm2 zero grad %v want %v", x.Grad().Data(), want)
	}
}

func TestProd(t *testing.T) {
	x, _ := New([]float64{2, 3, 4}, 3)
	p, err := x.Prod()
	if err != nil {
		t.Fatal(err)
	}
	if v, _ := p.Item(); v != 24 {
		t.Fatalf("prod %v", v)
	}
}

// TestProdZeroGrad verifies the cofactor product stays exact with zeros.
func TestProdZeroGrad(t *testing.T) {
	x := fdLeafT([]float64{0, 2, 3}, 3)
	p, err := x.Prod()
	if err != nil {
		t.Fatal(err)
	}
	if err := p.Backward(nil); err != nil {
		t.Fatal(err)
	}
	if !approxF(x.Grad().Data(), []float64{6, 0, 0}, 0) {
		t.Fatalf("prod grad with zero %v", x.Grad().Data())
	}
}

func TestFDProd(t *testing.T) {
	t.Run("distinct", func(t *testing.T) {
		a := fdLeafT([]float64{0.5, -1.2, 2.0}, 3)
		runFDAll(t, "prod", []*Tensor[float64]{a}, func(ls []*Tensor[float64]) (*Tensor[float64], error) {
			return ls[0].Prod()
		})
	})
	t.Run("withZero", func(t *testing.T) {
		a := fdLeafT([]float64{0, 2, 3}, 3)
		runFDAll(t, "prodZero", []*Tensor[float64]{a}, func(ls []*Tensor[float64]) (*Tensor[float64], error) {
			return ls[0].Prod()
		})
	})
}
