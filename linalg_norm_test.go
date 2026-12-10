package gotorch

import (
	"math"
	"slices"
	"testing"
)

// TestLinalgNormsPinned: matrix_norm/vector_norm/norm/cond（torch 钉值）。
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
