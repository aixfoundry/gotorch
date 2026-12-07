package gotorch

import (
	"math"
	"testing"
)

func TestActivationForward(t *testing.T) {
	x, _ := New([]float64{0, 1}, 2)
	th, err := x.Tanh()
	if err != nil {
		t.Fatal(err)
	}
	if math.Abs(th.Data()[0]) > 1e-15 || math.Abs(th.Data()[1]-math.Tanh(1)) > 1e-15 {
		t.Fatalf("tanh %v", th.Data())
	}
	g, _ := x.GELU()
	if math.Abs(g.Data()[0]) > 1e-15 || math.Abs(g.Data()[1]-0.8413447460685429) > 1e-12 {
		t.Fatalf("gelu %v", g.Data())
	}
	r, _ := New([]float64{4}, 1)
	rs, _ := r.Rsqrt()
	if math.Abs(rs.Data()[0]-0.5) > 1e-15 {
		t.Fatalf("rsqrt %v", rs.Data())
	}
	rc, _ := New([]float64{2}, 1)
	re, _ := rc.Reciprocal()
	if math.Abs(re.Data()[0]-0.5) > 1e-15 {
		t.Fatalf("reciprocal %v", re.Data())
	}
}

func TestFDActivations(t *testing.T) {
	cases := []struct {
		name string
		data []float64
		expr func(a *Tensor[float64]) (*Tensor[float64], error)
	}{
		{"tanh", []float64{-1.2, 0.4, 0.9}, func(a *Tensor[float64]) (*Tensor[float64], error) { return a.Tanh() }},
		{"gelu", []float64{-1.1, 0.3, 1.7}, func(a *Tensor[float64]) (*Tensor[float64], error) { return a.GELU() }},
		{"rsqrt", []float64{0.5, 1.5, 4}, func(a *Tensor[float64]) (*Tensor[float64], error) { return a.Rsqrt() }},
		{"reciprocal", []float64{0.5, -1.5, 2}, func(a *Tensor[float64]) (*Tensor[float64], error) { return a.Reciprocal() }},
	}
	for _, tt := range cases {
		t.Run(tt.name, func(t *testing.T) {
			a := fdLeafT(tt.data, len(tt.data))
			runFDAll(t, tt.name, []*Tensor[float64]{a}, func(ls []*Tensor[float64]) (*Tensor[float64], error) {
				return tt.expr(ls[0])
			})
		})
	}
}

func TestAddMVForward(t *testing.T) {
	in, _ := New([]float64{1, 1}, 2)
	mat, _ := New([]float64{1, 2, 3, 4}, 2, 2)
	vec, _ := New([]float64{1, 1}, 2)
	out, err := AddMV(in, mat, vec, 1, 2)
	if err != nil {
		t.Fatal(err)
	}
	if !approxF(out.Data(), []float64{7, 15}, 0) {
		t.Fatalf("addmv %v", out.Data())
	}
}

func TestFDAddMVOuter(t *testing.T) {
	t.Run("addmv", func(t *testing.T) {
		in := fdLeafT([]float64{0.3, -1.1}, 2)
		mat := fdLeafT([]float64{0.1, 0.9, 0.3, 0.4}, 2, 2)
		vec := fdLeafT([]float64{0.7, 0.5}, 2)
		runFDAll(t, "addmv", []*Tensor[float64]{in, mat, vec}, func(ls []*Tensor[float64]) (*Tensor[float64], error) {
			return AddMV(ls[0], ls[1], ls[2], 1.5, 2.5)
		})
	})
	t.Run("addmvScalarInput", func(t *testing.T) {
		in := fdLeafT([]float64{0.7})
		mat := fdLeafT([]float64{0.1, 0.9, 0.3, 0.4}, 2, 2)
		vec := fdLeafT([]float64{0.7, 0.5}, 2)
		runFDAll(t, "addmvScalar", []*Tensor[float64]{in, mat, vec}, func(ls []*Tensor[float64]) (*Tensor[float64], error) {
			return AddMV(ls[0], ls[1], ls[2], 1, 1)
		})
	})
	t.Run("outer", func(t *testing.T) {
		a := fdLeafT([]float64{0.3, -1.1, 0.8}, 3)
		b := fdLeafT([]float64{0.7, 0.5}, 2)
		runFDAll(t, "outer", []*Tensor[float64]{a, b}, func(ls []*Tensor[float64]) (*Tensor[float64], error) {
			return Outer(ls[0], ls[1])
		})
	})
}

func TestOuterForward(t *testing.T) {
	a, _ := New([]float64{1, 2}, 2)
	b, _ := New([]float64{3, 4}, 2)
	out, err := Outer(a, b)
	if err != nil {
		t.Fatal(err)
	}
	if !approxF(out.Data(), []float64{3, 4, 6, 8}, 0) {
		t.Fatalf("outer %v", out.Data())
	}
}

func TestAddMVOuterErrors(t *testing.T) {
	in, _ := New([]float64{1, 1}, 2)
	mat, _ := New([]float64{1, 2, 3, 4}, 2, 2)
	vec, _ := New([]float64{1, 1, 1}, 3)
	if _, err := AddMV(in, mat, vec, 1, 1); err == nil {
		t.Fatal("addmv mat@vec mismatch must error")
	}
	m1, _ := New([]float64{1, 2}, 2)
	if _, err := AddMV(in, m1, vec, 1, 1); err == nil {
		t.Fatal("addmv non-2-D mat must error")
	}
	m2, _ := New([]float64{1, 2, 3, 4}, 2, 2)
	if _, err := Outer(m2, m1); err == nil {
		t.Fatal("outer non-1-D must error")
	}
}
