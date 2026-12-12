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

// TestNormExceptDimPinsFD: 探针 r2 dim0 → (2,1) [3.7416,8.7749]、dim1 →
// (1,3) [4.1231,5.3852,6.7082]、dim=-1 → 标量 9.5394、r1 dim0 → |x| 逐元；
// keepdim=false 压维 (3,)；dim 越界报 torch 文本；FD（p=2 公式）。
func TestNormExceptDimPinsFD(t *testing.T) {
	a := fdLeafT([]float64{1, 2, 3, 4, 5, 6}, 2, 3)
	runFDAll(t, "ned", []*Tensor[float64]{a}, func(ls []*Tensor[float64]) (*Tensor[float64], error) {
		return NormExceptDim(ls[0], 0, true)
	})
	runFDAll(t, "ned-r1", []*Tensor[float64]{fdLeafT([]float64{1, -2, 3}, 3)}, func(ls []*Tensor[float64]) (*Tensor[float64], error) {
		return NormExceptDim(ls[0], 0, false)
	})
	v := f64T(t, []float64{1, 2, 3, 4, 5, 6}, 2, 3)
	n0, err := v.NormExceptDim(0, true)
	if err != nil || !slices.Equal(n0.Shape(), []int{2, 1}) {
		t.Fatalf("ned dim0 shape %v err %v", n0.Shape(), err)
	}
	if !approxF(n0.Data(), []float64{3.7416573867739413, 8.774964387392123}, 1e-12) {
		t.Fatalf("ned dim0 %v", n0.Data())
	}
	n1, _ := v.NormExceptDim(1, true)
	if !slices.Equal(n1.Shape(), []int{1, 3}) || !approxF(n1.Data(), []float64{4.123105625617661, 5.385164807134504, 6.708203932499369}, 1e-12) {
		t.Fatalf("ned dim1 %v %v", n1.Shape(), n1.Data())
	}
	ns, _ := v.NormExceptDim(-1, true)
	if len(ns.Shape()) != 0 || !approxF(ns.Data(), []float64{9.539392014169456}, 1e-12) {
		t.Fatalf("ned dim-1 %v %v", ns.Shape(), ns.Data())
	}
	n0k, _ := v.NormExceptDim(0, false)
	if !slices.Equal(n0k.Shape(), []int{2}) {
		t.Fatalf("ned keepdim=false %v", n0k.Shape())
	}
	r1 := f64T(t, []float64{0, 1, 2, 3}, 4)
	nr1, _ := r1.NormExceptDim(0, false)
	if !slices.Equal(nr1.Shape(), []int{4}) || !approxF(nr1.Data(), []float64{0, 1, 2, 3}, 1e-12) {
		t.Fatalf("ned rank1 %v", nr1.Data())
	}
	if _, err := v.NormExceptDim(2, true); err == nil {
		t.Fatal("dim out of range must error")
	}
}

// TestRenormForward hand-computed rescaling, including a column that needs
// it (aten::renorm norms over all dims except `dim`, so dim=1 rescales
// columns).
func TestRenormForward(t *testing.T) {
	m := f64T(t, []float64{3, 4, 1, 1}, 2, 2)
	r, err := m.Renorm(2, 1, 2.5)
	if err != nil {
		t.Fatal(err)
	}
	// col0 [3,1] norm √10 > 2.5 → ×2.5/√10 → [2.3717, 0.7906];
	// col1 [4,1] norm √17 → ×2.5/√17 → [2.4254, 0.6063].
	want := []float64{2.5 / math.Sqrt(10) * 3, 2.5 / math.Sqrt(17) * 4,
		2.5 / math.Sqrt(10) * 1, 2.5 / math.Sqrt(17) * 1}
	if !approxF(r.Data(), want, 1e-12) {
		t.Fatalf("renorm %v", r.Data())
	}
	// p=1, dim=0: row rescale.
	c := f64T(t, []float64{2, 4, 1, 1}, 2, 2)
	r1, err := c.Renorm(1, 0, 3)
	if err != nil {
		t.Fatal(err)
	}
	// row0 sum 6 > 3 → ×0.5 → [1,2]; row1 sum 2 → unchanged.
	if !approxF(r1.Data(), []float64{1, 2, 1, 1}, 1e-12) {
		t.Fatalf("renorm1 %v", r1.Data())
	}
	if _, err := m.Renorm(3, 1, 2.5); err == nil {
		t.Fatal("p=3 must error")
	}
	if _, err := m.Renorm(2, 1, 0); err == nil {
		t.Fatal("maxnorm 0 must error")
	}
	if _, err := m.Renorm(2, 7, 2.5); err == nil {
		t.Fatal("bad dim must error")
	}
}

// TestFDRenorm FD over rows/columns that need rescaling, for p=1,2,+Inf.
func TestFDRenorm(t *testing.T) {
	cases := []struct {
		name    string
		p       float64
		maxnorm float64
		data    []float64
		size    []int
	}{
		{"p2row", 2, 1.0, []float64{0.3, 1.4, 0.2, -0.5}, []int{2, 2}},
		{"p1row", 1, 1.2, []float64{0.9, 0.4, -0.7, 0.2}, []int{2, 2}},
		{"p2col", 2, 0.8, []float64{0.9, 0.4, -0.7, 0.2}, []int{2, 2}},
		{"pInfrow", math.Inf(1), 0.7, []float64{0.8, 0.2, -0.6, 0.5}, []int{2, 2}},
		{"noRescale", 2, 100.0, []float64{0.3, -1.1, 2.2, 0.8}, []int{2, 2}},
	}
	for _, tt := range cases {
		t.Run(tt.name, func(t *testing.T) {
			a := fdLeafT(tt.data, tt.size...)
			runFDAll(t, "renorm"+tt.name, []*Tensor[float64]{a}, func(ls []*Tensor[float64]) (*Tensor[float64], error) {
				return ls[0].Renorm(tt.p, len(tt.size)-1, tt.maxnorm)
			})
		})
	}
}
