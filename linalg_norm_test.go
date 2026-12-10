package gotorch

import (
	"math"
	"slices"
	"testing"
)

// TestLinalgNormsPinned: matrix_norm/vector_norm/norm/cond（torch 钉值）。
func TestLinalgNormsPinned(t *testing.T) {
	m43 := linMat(t, pinM43)
	cases := []struct {
		name string
		ord  string
		num  float64
		useN bool
		want float64
	}{
		{"fro", "fro", 0, false, 1.943787932395935},
		{"1", "", 1, true, 2.3300890922546387},
		{"inf", "inf", 0, false, 1.8976147174835205},
		{"nuc", "nuc", 0, false, 3.253349781036377},
		{"2", "", 2, true, 1.4002615213394165},
		{"-1", "1", -1, true, 1.3309316635131836},
		{"-inf", "inf", math.Inf(-1), true, 1.1723560094833374},
		{"-2", "2", -2, true, 0.7022556662559509},
	}
	for _, tc := range cases {
		mn, err := m43.MatrixNorm(tc.ord, tc.num, tc.useN, false)
		if err != nil {
			t.Fatalf("%s: %v", tc.name, err)
		}
		got, _ := mn.Item()
		if math.Abs(got-tc.want) > tolCompose {
			t.Fatalf("%s = %v want %v", tc.name, got, tc.want)
		}
	}
	// fro 梯度（组合闭式；FD 复核）。
	mg := linMat(t, pinM43)
	if err := mg.SetRequiresGrad(true); err != nil {
		t.Fatal(err)
	}
	fn, err := mg.FrobeniusNorm(false)
	if err != nil {
		t.Fatal(err)
	}
	if err := fn.Backward(nil); err != nil {
		t.Fatal(err)
	}
	fdCheckRealLeaf(t, "fro norm FD", mg, func() float64 {
		f2, _ := mg.FrobeniusNorm(false)
		s, _ := f2.Sum()
		v, _ := s.Item()
		return v
	})
	// vector_norm（torch 钉值）。
	vn, err := m43.LinalgVectorNorm(2, nil, false)
	if err != nil {
		t.Fatal(err)
	}
	vnv, _ := vn.Item()
	if math.Abs(vnv-1.943787932395935) > tolCompose {
		t.Fatalf("vector_norm %v", vnv)
	}
	vn1, err := m43.LinalgVectorNorm(1, nil, false)
	if err != nil {
		t.Fatal(err)
	}
	vn1v, _ := vn1.Item()
	if math.Abs(vn1v-5.882678508758545) > tolCompose {
		t.Fatalf("vector_norm_1 %v", vn1v)
	}
	// linalg.norm 分发（1-D → 向量；2-D → fro；3-D → 全元素 fro）。
	v5, err := New([]float64{-0.520385742188, -0.910863995552, -0.396149516106, -0.722995281219, 0.582601666451}, 5)
	if err != nil {
		t.Fatal(err)
	}
	n1, err := LinalgNorm(v5, "", 2, true, nil, false)
	if err != nil {
		t.Fatal(err)
	}
	n1v, _ := n1.Item()
	if math.Abs(n1v-1.455869436264038) > tolCompose {
		t.Fatalf("norm 1d %v want 1.455869436264038", n1v)
	}
	n2, err := LinalgNorm(m43, "", 0, false, nil, false)
	if err != nil {
		t.Fatal(err)
	}
	n2v, _ := n2.Item()
	if math.Abs(n2v-1.943787932395935) > tolCompose {
		t.Fatalf("norm 2d %v", n2v)
	}
	// cond（p=2/1/inf/nuc/-1；torch 钉值）。
	m33 := linMat(t, pinM33)
	c2, err := m33.Cond("", 0, false)
	if err != nil {
		t.Fatal(err)
	}
	c2v, _ := c2.Item()
	if math.Abs(c2v-13.277129173278809) > 1e-4 {
		t.Fatalf("cond2 %v want 13.277129173278809", c2v)
	}
	cn, err := m33.Cond("nuc", 0, false)
	if err != nil {
		t.Fatal(err)
	}
	cnv, _ := cn.Item()
	if math.Abs(cnv-26.214632034301758) > 1e-4 {
		t.Fatalf("cond nuc %v want 26.214632034301758", cnv)
	}
	c1, err := m33.Cond("", 1, true)
	if err != nil {
		t.Fatal(err)
	}
	c1v, _ := c1.Item()
	if math.Abs(c1v-25.467626571655273) > 1e-4 {
		t.Fatalf("cond 1 %v want 25.467626571655273", c1v)
	}
	ci, err := m33.Cond("", math.Inf(1), true)
	if err != nil {
		t.Fatal(err)
	}
	civ, _ := ci.Item()
	if math.Abs(civ-20.752229690551758) > 1e-4 {
		t.Fatalf("cond inf %v want 20.752229690551758", civ)
	}
	cm1, err := m33.Cond("", -1, true)
	if err != nil {
		t.Fatal(err)
	}
	cm1v, _ := cm1.Item()
	if math.Abs(cm1v-1.0451635122299194) > 1e-4 {
		t.Fatalf("cond -1 %v want 1.0451635122299194", cm1v)
	}
	// cond 梯度（p=1 组合闭式；FD 复核）。
	if err := m33.SetRequiresGrad(true); err != nil {
		t.Fatal(err)
	}
	cg, err := m33.Cond("", 1, true)
	if err != nil {
		t.Fatal(err)
	}
	if err := cg.Backward(nil); err != nil {
		t.Fatal(err)
	}
	fdCheckRealLeaf(t, "cond-1 FD", m33, func() float64 {
		c, err := m33.Cond("", 1, true)
		if err != nil {
			t.Fatal(err)
		}
		s, _ := c.Sum()
		v, _ := s.Item()
		return v
	})
	// 非法 p。
	if _, err := m33.Cond("xyz", 0, false); err == nil {
		t.Fatal("cond invalid p should error")
	}
}

func TestCdistPinned(t *testing.T) {
	a := f64X(t, []float64{0, 0, 1, 1}, 1, 2, 2)
	b := f64X(t, []float64{1, 1, 3, 3}, 1, 2, 2)
	// CD p2 (torch [[1.4142135, 4.2426407], [0, 2.8284271]])
	c2, err := Cdist(a, b, 2)
	if err != nil {
		t.Fatal(err)
	}
	if !approxF(c2.Data(), []float64{1.4142135623730951, 4.242640687119285, 0, 2.8284271247461903}, 1e-12) ||
		!slices.Equal(c2.Shape(), []int{1, 2, 2}) {
		t.Fatalf("cdist p2 %v %v", c2.Data(), c2.Shape())
	}
	// CD p1 (torch [[2,6],[0,4]])
	c1, _ := Cdist(a, b, 1)
	if !approxF(c1.Data(), []float64{2, 6, 0, 4}, 1e-12) {
		t.Fatalf("cdist p1 %v", c1.Data())
	}
	// CD pinf (torch [[1,3],[0,2]])
	ci, _ := Cdist(a, b, math.Inf(1))
	if !approxF(ci.Data(), []float64{1, 3, 0, 2}, 1e-12) {
		t.Fatalf("cdist pinf %v", ci.Data())
	}
	// batch broadcast (torch (1,3,2) vs (2,2,2) -> (2,3,2))
	a2 := f64X(t, []float64{0, 0, 1, 1, 1, 0}, 1, 3, 2)
	b2 := f64X(t, []float64{1, 1, 3, 3, 0, 2, 2, 2}, 2, 2, 2)
	cb, err := Cdist(a2, b2, 2)
	if err != nil {
		t.Fatal(err)
	}
	if !slices.Equal(cb.Shape(), []int{2, 3, 2}) {
		t.Fatalf("cdist batch shape %v", cb.Shape())
	}
	// batch-slot values spot-check vs torch: batch0 x1=[0,0] vs b2[0] rows.
	row0 := cb.Data()[:2] // batch 0, point [0,0] vs [1,1],[3,3]
	if !approxF(row0, []float64{1.4142135623730951, 4.242640687119285}, 1e-12) {
		t.Fatalf("cdist batch row0 %v", row0)
	}
	// error paths: p<1 rejected (lane restriction), P mismatch, 1-D input
	if _, err := Cdist(a, b, 0.5); err == nil {
		t.Fatal("cdist p=0.5 must error")
	}
	if _, err := Cdist(a, b, 0); err == nil {
		t.Fatal("cdist p=0 must error")
	}
	if _, err := Cdist(f64X(t, []float64{0, 1, 2, 3, 4, 5}, 3, 2), f64X(t, []float64{0, 1, 2, 3, 4, 5}, 2, 3), 2); err == nil {
		t.Fatal("cdist P mismatch must error")
	}
	if _, err := Cdist(f64X(t, []float64{0, 1}, 2), b, 2); err == nil {
		t.Fatal("cdist 1-D input must error")
	}
	// FD p2 (torch grad pin [[-1.4142,-1.4142],[-0.7071,-0.7071]])
	runFDAll(t, "cdist_p2", []*Tensor[float64]{fdLeafT([]float64{0, 0, 1, 1}, 1, 2, 2), fdLeafT([]float64{1, 1, 3, 3}, 1, 2, 2)},
		func(ls []*Tensor[float64]) (*Tensor[float64], error) { return Cdist(ls[0], ls[1], 2) })
	runFDAll(t, "cdist_p1", []*Tensor[float64]{fdLeafT([]float64{0, 0, 1, 1}, 1, 2, 2), fdLeafT([]float64{1, 1, 3, 3}, 1, 2, 2)},
		func(ls []*Tensor[float64]) (*Tensor[float64], error) { return Cdist(ls[0], ls[1], 1) })
	runFDAll(t, "cdist_pinf", []*Tensor[float64]{fdLeafT([]float64{0, 1, 2, 0}, 1, 2, 2), fdLeafT([]float64{3, 3, 3, 3}, 1, 2, 2)},
		func(ls []*Tensor[float64]) (*Tensor[float64], error) { return Cdist(ls[0], ls[1], math.Inf(1)) })
	// method form
	m, _ := a.Cdist(b, 2)
	if !approxF(m.Data(), c2.Data(), 0) {
		t.Fatal("cdist method form mismatch")
	}
}

func TestPdistPinned(t *testing.T) {
	x := f64X(t, []float64{0, 0, 1, 1, 4, 0}, 3, 2)
	// PD p2 (torch [1.4142135, 4, 3.1622777])
	p2, err := Pdist(x, 2)
	if err != nil {
		t.Fatal(err)
	}
	if !approxF(p2.Data(), []float64{1.4142135623730951, 4, 3.1622776601683795}, 1e-12) ||
		!slices.Equal(p2.Shape(), []int{3}) {
		t.Fatalf("pdist p2 %v %v", p2.Data(), p2.Shape())
	}
	// PD p1 (torch [2, 4, 4])
	p1, _ := Pdist(x, 1)
	if !approxF(p1.Data(), []float64{2, 4, 4}, 1e-12) {
		t.Fatalf("pdist p1 %v", p1.Data())
	}
	// PD pinf (torch [1, 4, 3])
	pi, _ := Pdist(x, math.Inf(1))
	if !approxF(pi.Data(), []float64{1, 4, 3}, 1e-12) {
		t.Fatalf("pdist pinf %v", pi.Data())
	}
	// error paths
	if _, err := Pdist(x, 0.5); err == nil {
		t.Fatal("pdist p=0.5 must error")
	}
	if _, err := Pdist(f64X(t, []float64{1, 2, 3}, 3), 2); err == nil {
		t.Fatal("pdist 1-D must error")
	}
	// autograd/FD (torch pin: p2 grad [[-1.7071,-0.7071],[-0.2416,1.0233],[1.9487,-0.3162]])
	runFDAll(t, "pdist_p2", []*Tensor[float64]{fdLeafT([]float64{0, 0, 1, 1, 4, 0}, 3, 2)},
		func(ls []*Tensor[float64]) (*Tensor[float64], error) { return ls[0].Pdist(2) })
	runFDAll(t, "pdist_p1", []*Tensor[float64]{fdLeafT([]float64{0, 0, 1, 1, 4, 0}, 3, 2)},
		func(ls []*Tensor[float64]) (*Tensor[float64], error) { return ls[0].Pdist(1) })
	// method form
	m, _ := x.Pdist(2)
	if !approxF(m.Data(), p2.Data(), 0) {
		t.Fatal("pdist method form mismatch")
	}
}

// TestDist hand values for each supported p.
func TestDist(t *testing.T) {
	x := f64T(t, []float64{1, 2, 2}, 3)
	y := f64T(t, []float64{0, 2, 0}, 3)
	d2, err := x.Dist(y, 2)
	if err != nil {
		t.Fatal(err)
	}
	if v, _ := d2.Item(); math.Abs(v-math.Sqrt(1+4)) > 1e-12 {
		t.Fatalf("dist2 %v", v)
	}
	d1, _ := x.Dist(y, 1)
	if v, _ := d1.Item(); v != 3 {
		t.Fatalf("dist1 %v", v)
	}
	di, _ := x.Dist(y, math.Inf(1))
	if v, _ := di.Item(); v != 2 {
		t.Fatalf("distInf %v", v)
	}
	if _, err := x.Dist(y, 3); err == nil {
		t.Fatal("p=3 must error")
	}
	if _, err := x.Dist(y, -math.Inf(1)); err == nil {
		t.Fatal("p=-Inf must error")
	}
}

// TestFDDist FD over all p values, both leaves (norm backward on x−y).
func TestFDDist(t *testing.T) {
	cases := []struct {
		name string
		p    float64
	}{
		{"p1", 1}, {"p2", 2}, {"pInf", math.Inf(1)},
	}
	for _, tt := range cases {
		t.Run(tt.name, func(t *testing.T) {
			x := fdLeafT([]float64{0.3, -1.1, 2.2}, 3)
			y := fdLeafT([]float64{0.8, 0.5, -0.4}, 3)
			runFDAll(t, "dist"+tt.name, []*Tensor[float64]{x, y}, func(ls []*Tensor[float64]) (*Tensor[float64], error) {
				return ls[0].Dist(ls[1], tt.p)
			})
		})
	}
}
