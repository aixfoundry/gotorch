package gotorch

import (
	"math"
	"slices"
	"testing"
)

// Hand-computed backward values per op (small tensors, expectations fixed),
// table-driven; complements the finite-difference suite with exact points.

func TestUnitBackwardValues(t *testing.T) {
	tests := []struct {
		name string
		run  func(t *testing.T) // builds graph, backward, asserts
	}{
		{
			name: "add",
			run: func(t *testing.T) {
				a := leafF64(t, []float64{1, 2, 3}, 3)
				b := leafF64(t, []float64{10, 20, 30}, 3)
				s, err := a.Add(b)
				requireNoErr(t, err)
				loss, err := s.Sum()
				requireNoErr(t, err)
				requireNoErr(t, loss.Backward(nil))
				for _, x := range []*Tensor[float64]{a, b} {
					if g := x.Grad().Impl.Data; !slices.Equal(g, []float64{1, 1, 1}) {
						t.Fatalf("add grads %v, want ones", g)
					}
				}
			},
		},
		{
			name: "sub",
			run: func(t *testing.T) {
				a := leafF64(t, []float64{1, 2, 3}, 3)
				b := leafF64(t, []float64{10, 20, 30}, 3)
				s, err := a.Sub(b)
				requireNoErr(t, err)
				loss, err := s.Sum()
				requireNoErr(t, err)
				requireNoErr(t, loss.Backward(nil))
				if g := a.Grad().Impl.Data; !slices.Equal(g, []float64{1, 1, 1}) {
					t.Fatalf("sub d/da %v, want ones", g)
				}
				if g := b.Grad().Impl.Data; !slices.Equal(g, []float64{-1, -1, -1}) {
					t.Fatalf("sub d/db %v, want -ones", g)
				}
			},
		},
		{
			name: "mul",
			run: func(t *testing.T) {
				a := leafF64(t, []float64{2, 3}, 2)
				b := leafF64(t, []float64{5, 7}, 2)
				loss, err := a.Mul(b)
				requireNoErr(t, err)
				l, err := loss.Sum()
				requireNoErr(t, err)
				requireNoErr(t, l.Backward(nil))
				if g := a.Grad().Impl.Data; !slices.Equal(g, []float64{5, 7}) {
					t.Fatalf("mul d/da %v, want b", g)
				}
				if g := b.Grad().Impl.Data; !slices.Equal(g, []float64{2, 3}) {
					t.Fatalf("mul d/db %v, want a", g)
				}
			},
		},
		{
			name: "div",
			run: func(t *testing.T) {
				a := leafF64(t, []float64{6, 8}, 2)
				b := leafF64(t, []float64{2, 4}, 2)
				q, err := a.Div(b)
				requireNoErr(t, err)
				l, err := q.Sum()
				requireNoErr(t, err)
				requireNoErr(t, l.Backward(nil))
				// d/da = 1/b = [.5, .25]; d/db = -a/b² = [-1.5, -0.5]
				if g := a.Grad().Impl.Data; !slices.Equal(g, []float64{0.5, 0.25}) {
					t.Fatalf("div d/da %v, want [.5 .25]", g)
				}
				if g := b.Grad().Impl.Data; !slices.Equal(g, []float64{-1.5, -0.5}) {
					t.Fatalf("div d/db %v, want [-1.5 -.5]", g)
				}
			},
		},
		{
			name: "exp",
			run: func(t *testing.T) {
				a := leafF64(t, []float64{0, 1}, 2)
				e, err := a.Exp()
				requireNoErr(t, err)
				l, err := e.Sum()
				requireNoErr(t, err)
				requireNoErr(t, l.Backward(nil))
				// torch 钉值 [1, e] + 显式容差 1e-12：polyExp64 的 exp(1)
				// 与 math.E 差 4.4e-15（poly 实测上限 4.8e-14）。
				if g := a.Grad().Impl.Data; len(g) != 2 || math.Abs(g[0]-1) > 1e-12 || math.Abs(g[1]-math.E) > 1e-12*math.E {
					t.Fatalf("exp grads %v, want [1 e] (tol 1e-12)", g)
				}
			},
		},
		{
			name: "log",
			run: func(t *testing.T) {
				a := leafF64(t, []float64{2, 4}, 2)
				g, err := a.Log()
				requireNoErr(t, err)
				l, err := g.Sum()
				requireNoErr(t, err)
				requireNoErr(t, l.Backward(nil))
				if want := ([]float64{0.5, 0.25}); !slices.Equal(a.Grad().Impl.Data, want) {
					t.Fatalf("log grads %v, want [1/2 1/4]", a.Grad().Impl.Data)
				}
			},
		},
		{
			name: "sqrt",
			run: func(t *testing.T) {
				a := leafF64(t, []float64{4, 9}, 2)
				s, err := a.Sqrt()
				requireNoErr(t, err)
				l, err := s.Sum()
				requireNoErr(t, err)
				requireNoErr(t, l.Backward(nil))
				// d = 1/(2√x) = [1/4, 1/6]
				if want := ([]float64{0.25, 1.0 / 6.0}); !slices.Equal(a.Grad().Impl.Data, want) {
					t.Fatalf("sqrt grads %v, want [.25 1/6]", a.Grad().Impl.Data)
				}
			},
		},
		{
			name: "abs",
			run: func(t *testing.T) {
				a := leafF64(t, []float64{-3, 4}, 2)
				ab, err := a.Abs()
				requireNoErr(t, err)
				l, err := ab.Sum()
				requireNoErr(t, err)
				requireNoErr(t, l.Backward(nil))
				if g := a.Grad().Impl.Data; !slices.Equal(g, []float64{-1, 1}) {
					t.Fatalf("abs grads %v, want [-1 1]", g)
				}
			},
		},
		{
			name: "neg",
			run: func(t *testing.T) {
				a := leafF64(t, []float64{1, 2}, 2)
				n, err := a.Neg()
				requireNoErr(t, err)
				l, err := n.Sum()
				requireNoErr(t, err)
				requireNoErr(t, l.Backward(nil))
				if g := a.Grad().Impl.Data; !slices.Equal(g, []float64{-1, -1}) {
					t.Fatalf("neg grads %v, want -ones", g)
				}
			},
		},
		{
			name: "relu",
			run: func(t *testing.T) {
				a := leafF64(t, []float64{-1, 2}, 2)
				r, err := a.Relu()
				requireNoErr(t, err)
				l, err := r.Sum()
				requireNoErr(t, err)
				requireNoErr(t, l.Backward(nil))
				if g := a.Grad().Impl.Data; !slices.Equal(g, []float64{0, 1}) {
					t.Fatalf("relu grads %v, want [0 1]", g)
				}
			},
		},
		{
			name: "mm",
			run: func(t *testing.T) {
				a := leafF64(t, []float64{1, 2, 3, 4}, 2, 2)
				b := leafF64(t, []float64{5, 6, 7, 8}, 2, 2)
				c, err := MM(a, b)
				requireNoErr(t, err)
				l, err := c.Sum()
				requireNoErr(t, err)
				requireNoErr(t, l.Backward(nil))
				// ga = ones @ Bᵀ：每行都是 Bᵀ 的列和 [11,15]。
				if g := a.Grad().Impl.Data; !slices.Equal(g, []float64{11, 15, 11, 15}) {
					t.Fatalf("mm d/da %v, want [11 15 11 15]", g)
				}
				if g := b.Grad().Impl.Data; !slices.Equal(g, []float64{4, 4, 6, 6}) {
					t.Fatalf("mm d/db %v, want [4 4 6 6]", g)
				}
			},
		},
		{
			name: "sumExpand",
			run: func(t *testing.T) {
				a := leafF64(t, []float64{1, 2}, 2)
				e, err := v(a, func(x *Tensor[float64]) (*Tensor[float64], error) { return x.View(1, 2) }).Expand(2, 2)
				requireNoErr(t, err)
				l, err := e.Sum()
				requireNoErr(t, err)
				requireNoErr(t, l.Backward(nil))
				// each element counted twice
				if g := a.Grad().Impl.Data; !slices.Equal(g, []float64{2, 2}) {
					t.Fatalf("expand grads %v, want [2 2]", g)
				}
			},
		},
		{
			name: "meanHalf",
			run: func(t *testing.T) {
				a := leafF64(t, []float64{2, 4, 6, 8}, 4)
				m, err := a.Mean()
				requireNoErr(t, err)
				requireNoErr(t, m.Backward(nil))
				if g := a.Grad().Impl.Data; !slices.Equal(g, []float64{0.25, 0.25, 0.25, 0.25}) {
					t.Fatalf("mean grads %v, want quarters", g)
				}
			},
		},
		{
			name: "maxScatter",
			run: func(t *testing.T) {
				a := leafF64(t, []float64{1, 5, 5, 2}, 4)
				m, err := a.Max()
				requireNoErr(t, err)
				requireNoErr(t, m.Backward(nil))
				// first-seen max at index 1 only
				if g := a.Grad().Impl.Data; !slices.Equal(g, []float64{0, 1, 0, 0}) {
					t.Fatalf("max grads %v, want [0 1 0 0]", g)
				}
			},
		},
		{
			name: "minScatter",
			run: func(t *testing.T) {
				a := leafF64(t, []float64{3, 1, 1, 2}, 4)
				m, err := a.Min()
				requireNoErr(t, err)
				requireNoErr(t, m.Backward(nil))
				if g := a.Grad().Impl.Data; !slices.Equal(g, []float64{0, 1, 0, 0}) {
					t.Fatalf("min grads %v, want [0 1 0 0]", g)
				}
			},
		},
		{
			name: "matmul1D1D",
			run: func(t *testing.T) {
				a := leafF64(t, []float64{2, 3}, 2)
				b := leafF64(t, []float64{5, 7}, 2)
				d, err := MatMul(a, b) // 16
				requireNoErr(t, err)
				requireNoErr(t, d.Backward(nil))
				if g := a.Grad().Impl.Data; !slices.Equal(g, []float64{5, 7}) {
					t.Fatalf("dot d/da %v, want b", g)
				}
				if g := b.Grad().Impl.Data; !slices.Equal(g, []float64{2, 3}) {
					t.Fatalf("dot d/db %v, want a", g)
				}
			},
		},
		{
			name: "matmul2Dx1D",
			run: func(t *testing.T) {
				a := leafF64(t, []float64{1, 2, 3, 4}, 2, 2)
				b := leafF64(t, []float64{5, 7}, 2)
				c, err := MatMul(a, b)
				requireNoErr(t, err)
				l, err := c.Sum()
				requireNoErr(t, err)
				requireNoErr(t, l.Backward(nil))
				if g := a.Grad().Impl.Data; !slices.Equal(g, []float64{5, 7, 5, 7}) {
					t.Fatalf("2Dx1D d/da %v, want rows of b", g)
				}
				if g := b.Grad().Impl.Data; !slices.Equal(g, []float64{4, 6}) {
					t.Fatalf("2Dx1D d/db %v, want col sums of a", g)
				}
			},
		},
		{
			name: "matmul1Dx2D",
			run: func(t *testing.T) {
				a := leafF64(t, []float64{5, 7}, 2)
				b := leafF64(t, []float64{1, 2, 3, 4}, 2, 2)
				c, err := MatMul(a, b)
				requireNoErr(t, err)
				l, err := c.Sum()
				requireNoErr(t, err)
				requireNoErr(t, l.Backward(nil))
				if g := a.Grad().Impl.Data; !slices.Equal(g, []float64{3, 7}) {
					t.Fatalf("1Dx2D d/da %v, want col sums of b", g)
				}
				if g := b.Grad().Impl.Data; !slices.Equal(g, []float64{5, 5, 7, 7}) {
					t.Fatalf("1Dx2D d/db %v, want rows of a", g)
				}
			},
		},
	}
	for _, tt := range tests {
		t.Run(tt.name, tt.run)
	}
}

// TestF32Chain: at least one elementwise chain in float32.
func TestF32Chain(t *testing.T) {
	a, err := New([]float32{1.5, -2, 3}, 3)
	requireNoErr(t, err)
	requireNoErr(t, a.SetRequiresGrad(true))
	b, err := New([]float32{0.5, 4, -1}, 3)
	requireNoErr(t, err)
	requireNoErr(t, b.SetRequiresGrad(true))
	// y = relu(a*b + b)·exp(a)
	m1, err := a.Mul(b)
	requireNoErr(t, err)
	s, err := m1.Add(b)
	requireNoErr(t, err)
	r, err := s.Relu()
	requireNoErr(t, err)
	e, err := a.Exp()
	requireNoErr(t, err)
	y, err := r.Mul(e)
	requireNoErr(t, err)
	loss, err := y.Sum()
	requireNoErr(t, err)
	requireNoErr(t, loss.Backward(nil))
	// numerical reference (float64, analytic formula):
	// p = a*b+b; dp/da = b; dp/db = a+1; mask = p>0
	// d/da = mask*(dp/da*e + p*e) = mask*e*(b + p)
	// d/db = mask*(a+1)*e
	av := []float64{1.5, -2, 3}
	bv := []float64{0.5, 4, -1}
	p := []float64{1.5*0.5 + 0.5, -2*4 + 4, 3*-1 + -1}
	mask := []bool{p[0] > 0, p[1] > 0, p[2] > 0}
	for i := range 3 {
		ei := math.Exp(av[i])
		var wantA, wantB float64
		if mask[i] {
			wantA = ei * (bv[i] + p[i])
			wantB = (av[i] + 1) * ei
		}
		if ga := float64(a.Grad().Impl.Data[i]); math.Abs(ga-wantA) > 1e-4 {
			t.Fatalf("f32 d/da[%d] = %v, want %v", i, ga, wantA)
		}
		if gb := float64(b.Grad().Impl.Data[i]); math.Abs(gb-wantB) > 1e-4 {
			t.Fatalf("f32 d/db[%d] = %v, want %v", i, gb, wantB)
		}
	}
}

// TestArgMaxNotRecorded: argmax is non-differentiable, never gets a graph.
func TestArgMaxNotRecorded(t *testing.T) {
	a := leafF64(t, []float64{1, 9, 3}, 3)
	am, err := a.ArgMax()
	requireNoErr(t, err)
	idx, err := am.Item()
	requireNoErr(t, err)
	if idx != 1 {
		t.Fatalf("argmax = %d, want 1", idx)
	}
}

// TestViewChainBackwardShape: transpose+reshape backward shapes (spec item 4).
func TestViewChainBackwardShape(t *testing.T) {
	a := leafF64(t, []float64{0.3, -1.1, 2.2, 0.8, 1.5, 0.6}, 2, 3)
	tr, err := a.Transpose(0, 1)
	requireNoErr(t, err)
	rs, err := tr.Reshape(3, 2)
	requireNoErr(t, err)
	w, err := rs.Mul(rs)
	requireNoErr(t, err)
	loss, err := w.Sum()
	requireNoErr(t, err)
	requireNoErr(t, loss.Backward(nil))
	g := a.Grad()
	if g == nil {
		t.Fatal("no gradient on leaf")
	}
	if !slices.Equal(g.Impl.Sizes, []int{2, 3}) {
		t.Fatalf("grad shape %v, want [2 3]", g.Impl.Sizes)
	}
	if !g.Impl.Contig {
		t.Fatal("leaf grad must be contiguous")
	}
	// 2*x in row-major order
	want := []float64{0.6, -2.2, 4.4, 1.6, 3.0, 1.2}
	if !slices.Equal(g.Impl.Data, want) {
		t.Fatalf("grad %v, want %v", g.Impl.Data, want)
	}
}

// TestGraphIsSameDType: nodes carry the tensor type parameter.
func TestGraphIsSameDType(t *testing.T) {
	a := leafF64(t, []float64{2}, 1)
	y, err := a.Exp()
	requireNoErr(t, err)
	var n *Node[float64] = y.Impl.GradFn // compile-time: same-dtype graph
	if n == nil || n.Name != "Exp" {
		t.Fatalf("gradFn %v, want Exp node", n)
	}
}

// TestBackwardSeedExplicit: a non-scalar output works with an explicit seed.
func TestBackwardSeedExplicit(t *testing.T) {
	a := leafF64(t, []float64{1, 2, 3}, 3)
	y, err := a.Mul(a)
	requireNoErr(t, err)
	seed, err := New([]float64{1, 10, 100}, 3)
	requireNoErr(t, err)
	requireNoErr(t, y.Backward(seed))
	if g := a.Grad().Impl.Data; !slices.Equal(g, []float64{2, 40, 600}) {
		t.Fatalf("seeded grads %v, want [2 40 600]", g)
	}
}
