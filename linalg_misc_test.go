package gotorch

import (
	"slices"
	"testing"
)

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
