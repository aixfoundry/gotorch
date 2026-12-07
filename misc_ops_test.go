package gotorch

import (
	"math"
	"slices"
	"testing"
)

// TestMeshgridIJ hand-computed "ij" grids, the aten default.
func TestMeshgridIJ(t *testing.T) {
	a := f64T(t, []float64{1, 2}, 2)
	b := f64T(t, []float64{10, 20, 30}, 3)
	gs, err := Meshgrid([]*Tensor[float64]{a, b})
	if err != nil {
		t.Fatal(err)
	}
	if len(gs) != 2 {
		t.Fatalf("meshgrid count %d", len(gs))
	}
	if !slices.Equal(gs[0].Shape(), []int{2, 3}) || !slices.Equal(gs[1].Shape(), []int{2, 3}) {
		t.Fatalf("meshgrid shapes %v %v", gs[0].Shape(), gs[1].Shape())
	}
	// ij: a varies along dim0, b along dim1.
	if !approxF(gs[0].Data(), []float64{1, 1, 1, 2, 2, 2}, 0) {
		t.Fatalf("ij a %v", gs[0].Data())
	}
	if !approxF(gs[1].Data(), []float64{10, 20, 30, 10, 20, 30}, 0) {
		t.Fatalf("ij b %v", gs[1].Data())
	}
}

// TestMeshgridXY checks the first-two-dims swap and explicit indexing.
func TestMeshgridXY(t *testing.T) {
	a := f64T(t, []float64{1, 2}, 2)
	b := f64T(t, []float64{10, 20, 30}, 3)
	gs, err := Meshgrid([]*Tensor[float64]{a, b}, "xy")
	if err != nil {
		t.Fatal(err)
	}
	// xy: out [3,2], a along dim1, b along dim0.
	if !slices.Equal(gs[0].Shape(), []int{3, 2}) {
		t.Fatalf("xy shape %v", gs[0].Shape())
	}
	if !approxF(gs[0].Data(), []float64{1, 2, 1, 2, 1, 2}, 0) {
		t.Fatalf("xy a %v", gs[0].Data())
	}
	if !approxF(gs[1].Data(), []float64{10, 10, 20, 20, 30, 30}, 0) {
		t.Fatalf("xy b %v", gs[1].Data())
	}
}

// TestMeshgridErrors covers empty input and bad indexing.
func TestMeshgridErrors(t *testing.T) {
	a := f64T(t, []float64{1}, 1)
	if _, err := Meshgrid([]*Tensor[float64]{}); err == nil {
		t.Fatal("empty input must error")
	}
	if _, err := Meshgrid([]*Tensor[float64]{a}, "yz"); err == nil {
		t.Fatal("bad indexing must error")
	}
	if _, err := Meshgrid([]*Tensor[float64]{f64T(t, []float64{1, 2, 3, 4}, 2, 2)}); err == nil {
		t.Fatal("non 1-D input must error")
	}
}

// TestTrace hand value and the diagonal-scatter backward.
func TestTrace(t *testing.T) {
	m := f64T(t, []float64{1, 2, 3, 4, 5, 6}, 2, 3)
	tr, err := m.Trace()
	if err != nil {
		t.Fatal(err)
	}
	if v, _ := tr.Item(); v != 1+5 {
		t.Fatalf("trace %v", v)
	}
	a := fdLeafT([]float64{1, 2, 3, 4, 5, 6}, 2, 3)
	out, _ := a.Trace()
	if err := out.Backward(nil); err != nil {
		t.Fatal(err)
	}
	// gradient lands on the diagonal only.
	if !approxF(a.Grad().Data(), []float64{1, 0, 0, 0, 1, 0}, 0) {
		t.Fatalf("trace grad %v", a.Grad().Data())
	}
}

// TestDiagonal hand values with offset over a 3-D tensor.
func TestDiagonal(t *testing.T) {
	m := f64T(t, []float64{
		1, 2, 3,
		4, 5, 6,
		7, 8, 9,
	}, 3, 3)
	d, err := m.Diagonal(0, 0, 1)
	if err != nil {
		t.Fatal(err)
	}
	if !approxF(d.Data(), []float64{1, 5, 9}, 0) {
		t.Fatalf("diag %v", d.Data())
	}
	// offset=1: [2,6]; offset=-1: [4,8].
	d1, _ := m.Diagonal(1, 0, 1)
	if !approxF(d1.Data(), []float64{2, 6}, 0) {
		t.Fatalf("diag+1 %v", d1.Data())
	}
	dm1, _ := m.Diagonal(-1, 0, 1)
	if !approxF(dm1.Data(), []float64{4, 8}, 0) {
		t.Fatalf("diag-1 %v", dm1.Data())
	}
	// 3-D: dims (0,2) of a [2,2,2] tensor: kept dim1 first, diag trailing
	// → out[j,i] = c[i,j,i] = [1,6,3,8].
	c := f64T(t, []float64{1, 2, 3, 4, 5, 6, 7, 8}, 2, 2, 2)
	d3, err := c.Diagonal(0, 0, 2)
	if err != nil {
		t.Fatal(err)
	}
	if !slices.Equal(d3.Shape(), []int{2, 2}) || !approxF(d3.Data(), []float64{1, 6, 3, 8}, 0) {
		t.Fatalf("diag3 %v %v", d3.Shape(), d3.Data())
	}
}

// TestDiagonalGrad checks backward scatters onto diagonal positions.
func TestDiagonalGrad(t *testing.T) {
	a := fdLeafT([]float64{1, 2, 3, 4, 5, 6, 7, 8, 9}, 3, 3)
	out, err := a.Diagonal(0, 0, 1)
	if err != nil {
		t.Fatal(err)
	}
	if err := out.Backward(fdLeafT([]float64{10, 20, 30}, 3)); err != nil {
		t.Fatal(err)
	}
	want := []float64{10, 0, 0, 0, 20, 0, 0, 0, 30}
	if !approxF(a.Grad().Data(), want, 0) {
		t.Fatalf("diag grad %v", a.Grad().Data())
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

// TestFDTrace FD over the trace of a non-square matrix.
func TestFDTrace(t *testing.T) {
	a := fdLeafT([]float64{0.3, -1.1, 2.2, 0.8, 1.5, -0.6}, 2, 3)
	runFDAll(t, "trace", []*Tensor[float64]{a}, func(ls []*Tensor[float64]) (*Tensor[float64], error) {
		return ls[0].Trace()
	})
}

// TestFDDiagonal FD over offsets on 2-D and 3-D inputs.
func TestFDDiagonal(t *testing.T) {
	a := fdLeafT([]float64{0.3, -1.1, 2.2, 0.8, 1.5, -0.6}, 2, 3)
	runFDAll(t, "diagOffset1", []*Tensor[float64]{a}, func(ls []*Tensor[float64]) (*Tensor[float64], error) {
		return ls[0].Diagonal(1, 0, 1)
	})
	b := fdLeafT([]float64{0.5, 1.2, 0.3, 1.8, -0.4, 1.0, 0.7, 2.1}, 2, 2, 2)
	runFDAll(t, "diag3D", []*Tensor[float64]{b}, func(ls []*Tensor[float64]) (*Tensor[float64], error) {
		return ls[0].Diagonal(0, 0, 2)
	})
	c := fdLeafT([]float64{0.3, -1.1, 2.2, 0.8, 1.5, -0.6}, 2, 3)
	runFDAll(t, "diagNegOffset", []*Tensor[float64]{c}, func(ls []*Tensor[float64]) (*Tensor[float64], error) {
		return ls[0].Diagonal(-1, 0, 1)
	})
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

// TestCross hand-computed 3-D cross product and antisymmetric backward.
func TestCross(t *testing.T) {
	a := f64T(t, []float64{1, 2, 3}, 3)
	b := f64T(t, []float64{4, 5, 6}, 3)
	c, err := a.Cross(b, 0)
	if err != nil {
		t.Fatal(err)
	}
	// (1,2,3)×(4,5,6) = (2·6−3·5, 3·4−1·6, 1·5−2·4) = (−3, 6, −3).
	if !approxF(c.Data(), []float64{-3, 6, -3}, 0) {
		t.Fatalf("cross %v", c.Data())
	}
	// batched along the last dim.
	x := f64T(t, []float64{1, 0, 0, 0, 1, 0}, 2, 3)
	y := f64T(t, []float64{0, 1, 0, 0, 0, 1}, 2, 3)
	z, err := x.Cross(y, 1)
	if err != nil {
		t.Fatal(err)
	}
	// ex×ey = ez; ey×ez = ex.
	if !approxF(z.Data(), []float64{0, 0, 1, 1, 0, 0}, 0) {
		t.Fatalf("cross batch %v", z.Data())
	}
	if _, err := a.Cross(f64T(t, []float64{1, 2}, 2), 0); err == nil {
		t.Fatal("shape mismatch must error")
	}
	if _, err := f64T(t, []float64{1, 2, 3, 4}, 4).Cross(f64T(t, []float64{1, 2, 3, 4}, 4), 0); err == nil {
		t.Fatal("cross dim size 4 must error")
	}
	if _, err := a.Cross(b, 3); err == nil {
		t.Fatal("bad dim must error")
	}
}

// TestCrossGrad asserts the antisymmetry backward by hand:
// da = b×g, db = g×a.
func TestCrossGrad(t *testing.T) {
	a := fdLeafT([]float64{1, 2, 3}, 3)
	b := fdLeafT([]float64{4, 5, 6}, 3)
	g := fdLeafT([]float64{7, 8, 9}, 3)
	out, err := a.Cross(b, 0)
	if err != nil {
		t.Fatal(err)
	}
	if err := out.Backward(g); err != nil {
		t.Fatal(err)
	}
	// da = b×g = (5·9−6·8, 6·7−4·9, 4·8−5·7) = (−3, 6, −3).
	if !approxF(a.Grad().Data(), []float64{-3, 6, -3}, 0) {
		t.Fatalf("cross da %v", a.Grad().Data())
	}
	// db = g×a = (8·3−9·2, 9·1−7·3, 7·2−8·1) = (6, −12, 6).
	if !approxF(b.Grad().Data(), []float64{6, -12, 6}, 0) {
		t.Fatalf("cross db %v", b.Grad().Data())
	}
}

// TestFDCross FD over a batched 3-D cross (last dim).
func TestFDCross(t *testing.T) {
	x := fdLeafT([]float64{0.3, -1.1, 2.2, 0.8, 1.5, -0.6}, 2, 3)
	y := fdLeafT([]float64{0.5, 1.2, -0.4, 1.8, 0.7, 2.1}, 2, 3)
	runFDAll(t, "cross", []*Tensor[float64]{x, y}, func(ls []*Tensor[float64]) (*Tensor[float64], error) {
		return ls[0].Cross(ls[1], 1)
	})
	// 1-D single cross product too.
	a := fdLeafT([]float64{1.0, -0.5, 2.0}, 3)
	b := fdLeafT([]float64{0.7, 0.3, -1.2}, 3)
	runFDAll(t, "cross1D", []*Tensor[float64]{a, b}, func(ls []*Tensor[float64]) (*Tensor[float64], error) {
		return ls[0].Cross(ls[1], 0)
	})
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

// TestClampMinMax forward and strict-mask backward.
func TestClampMinMax(t *testing.T) {
	x := f64T(t, []float64{-2, 0.5, 3}, 3)
	lo, err := x.ClampMin(-1)
	if err != nil {
		t.Fatal(err)
	}
	if !approxF(lo.Data(), []float64{-1, 0.5, 3}, 0) {
		t.Fatalf("clampMin %v", lo.Data())
	}
	hi, _ := x.ClampMax(1)
	if !approxF(hi.Data(), []float64{-2, 0.5, 1}, 0) {
		t.Fatalf("clampMax %v", hi.Data())
	}
	a := fdLeafT([]float64{-2, 0.5, 3}, 3)
	out, _ := a.ClampMin(-1)
	if err := out.Backward(fdLeafT([]float64{1, 1, 1}, 3)); err != nil {
		t.Fatal(err)
	}
	// strict mask: x == min passes nothing.
	if !approxF(a.Grad().Data(), []float64{0, 1, 1}, 0) {
		t.Fatalf("clampMin grad %v", a.Grad().Data())
	}
}

// TestFDClampMinMax FD over clamped and free regions.
func TestFDClampMinMax(t *testing.T) {
	a := fdLeafT([]float64{-0.8, 0.2, 1.5}, 3)
	runFDAll(t, "clampMin", []*Tensor[float64]{a}, func(ls []*Tensor[float64]) (*Tensor[float64], error) {
		return ls[0].ClampMin(0.0)
	})
	b := fdLeafT([]float64{-0.8, 0.2, 1.5}, 3)
	runFDAll(t, "clampMax", []*Tensor[float64]{b}, func(ls []*Tensor[float64]) (*Tensor[float64], error) {
		return ls[0].ClampMax(0.7)
	})
}

// TestFDPowS FD over the scalar-exponent pow.
func TestFDPowS(t *testing.T) {
	a := fdLeafT([]float64{0.5, 1.2, 2.0}, 3)
	runFDAll(t, "powS3", []*Tensor[float64]{a}, func(ls []*Tensor[float64]) (*Tensor[float64], error) {
		return ls[0].PowS(3)
	})
	b := fdLeafT([]float64{0.9, 1.4, 2.5}, 3)
	runFDAll(t, "powSHalf", []*Tensor[float64]{b}, func(ls []*Tensor[float64]) (*Tensor[float64], error) {
		return ls[0].PowS(0.5)
	})
}

// TestPowSForward checks the exponent-0 edge (grad zero) hand-computed.
func TestPowSForward(t *testing.T) {
	x := f64T(t, []float64{2, 3}, 2)
	p, err := x.PowS(2)
	if err != nil {
		t.Fatal(err)
	}
	if !approxF(p.Data(), []float64{4, 9}, 0) {
		t.Fatalf("powS %v", p.Data())
	}
	a := fdLeafT([]float64{2, 3}, 2)
	p0, _ := a.PowS(0)
	s, _ := p0.Sum()
	if err := s.Backward(nil); err != nil {
		t.Fatal(err)
	}
	if !approxF(a.Grad().Data(), []float64{0, 0}, 0) {
		t.Fatalf("powS0 grad %v", a.Grad().Data())
	}
}

// TestTraceDiagonalErrors covers the rank error paths required by spec.
func TestTraceDiagonalErrors(t *testing.T) {
	v := f64T(t, []float64{1, 2}, 2)
	if _, err := v.Trace(); err == nil {
		t.Fatal("trace on 1-D must error")
	}
	if _, err := v.Unfold(3, 1, 1); err == nil {
		t.Fatal("unfold bad dim must error")
	}
	m := f64T(t, []float64{1, 2, 3, 4}, 2, 2)
	if _, err := m.Diagonal(0, 0, 0); err == nil {
		t.Fatal("diagonal same dims must error")
	}
	if _, err := m.Diagonal(0, 0, 5); err == nil {
		t.Fatal("diagonal bad dims must error")
	}
	// diagonal on 1-D errors (normDim(-1) guard).
	if _, err := v.Diagonal(0, 0, 1); err == nil {
		t.Fatal("diagonal on 1-D must error")
	}
}
