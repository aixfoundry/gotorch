package gotorch

import (
	"fmt"
	"math"
	"testing"
)

// Finite-difference gradient checking (P2 acceptance): central difference
// vs analytic backward, relative error < 1e-5 (explicit in each case).

const (
	fdEps    = 1e-6 // perturbation for central differences
	fdTol    = 1e-5 // max allowed relative error (spec, hardcoded)
	fdDenomE = 1e-8 // jitter added to division operands to avoid Inf
)

// checkGrad numerically verifies d(loss)/dx for one leaf.
func checkGrad(t *testing.T, name string, loss func() (float64, error), x *Tensor[float64]) {
	t.Helper()
	ana := x.Grad()
	if ana == nil {
		t.Fatalf("%s: no analytic grad", name)
	}
	for i := range x.Impl.Numel {
		saved := x.Impl.Data[x.Impl.Offset+i]
		x.Impl.Data[x.Impl.Offset+i] = saved + fdEps
		lp, err := loss()
		if err != nil {
			t.Fatalf("%s: loss(+eps) at %d: %v", name, i, err)
		}
		x.Impl.Data[x.Impl.Offset+i] = saved - fdEps
		lm, err := loss()
		if err != nil {
			t.Fatalf("%s: loss(-eps) at %d: %v", name, i, err)
		}
		x.Impl.Data[x.Impl.Offset+i] = saved
		num := (lp - lm) / (2 * fdEps)
		want := ana.Impl.Data[ana.Impl.Offset+i]
		if denom := math.Max(math.Abs(num), math.Abs(want)); denom > 1e-8 {
			if rel := math.Abs(num-want) / denom; rel > fdTol {
				t.Fatalf("%s: d/dx[%d] analytic %v vs numeric %v (rel %v)", name, i, want, num, rel)
			}
		} else if math.Abs(num-want) > fdTol {
			t.Fatalf("%s: d/dx[%d] analytic %v vs numeric %v (abs)", name, i, want, num)
		}
	}
}

// fdCase builds leaves, runs forward+backward once, then checks each leaf.
type fdLeaf struct {
	data []float64
	size []int
}

func runFD(t *testing.T, name string, leaves []*Tensor[float64], expr func([]*Tensor[float64]) (*Tensor[float64], error)) {
	t.Helper()
	loss, err := expr(leaves)
	if err != nil {
		t.Fatalf("%s: forward: %v", name, err)
	}
	// 求和封口：保证标量 loss，用 ones 扩展等价于对每个输出位求导。
	loss, err = loss.Sum()
	if err != nil {
		t.Fatalf("%s: sum wrap: %v", name, err)
	}
	if err := loss.Backward(nil); err != nil {
		t.Fatalf("%s: backward: %v", name, err)
	}
	checkGrad(t, name, func() (float64, error) {
		l, err := expr(leaves)
		if err != nil {
			return 0, err
		}
		s, err := l.Sum()
		if err != nil {
			return 0, err
		}
		return s.Item()
	}, leaves[0])
	if len(leaves) > 1 {
		checkGrad(t, name+"[1]", func() (float64, error) {
			l, err := expr(leaves)
			if err != nil {
				return 0, err
			}
			s, err := l.Sum()
			if err != nil {
				return 0, err
			}
			return s.Item()
		}, leaves[1])
	}
}

// leaf builds a requires-grad leaf from a case entry.
func fdLeafT(data []float64, size ...int) *Tensor[float64] {
	x, _ := New(append([]float64{}, data...), size...)
	_ = x.SetRequiresGrad(true)
	return x
}

// TestFDUnary ops: each formula against its derivative at safe points.
func TestFDUnary(t *testing.T) {
	cases := []struct {
		name string
		data []float64
		expr func(a *Tensor[float64]) (*Tensor[float64], error)
	}{
		{"exp", []float64{0.2, -0.5, 1.1}, func(a *Tensor[float64]) (*Tensor[float64], error) { return a.Exp() }},
		{"log", []float64{0.7, 1.4, 2.2}, func(a *Tensor[float64]) (*Tensor[float64], error) { return a.Log() }},
		{"sqrt", []float64{0.8, 1.3, 2.5}, func(a *Tensor[float64]) (*Tensor[float64], error) { return a.Sqrt() }},
		{"abs", []float64{-1.2, 0.9, -0.3}, func(a *Tensor[float64]) (*Tensor[float64], error) { return a.Abs() }},
		{"neg", []float64{0.6, -1.7, 2.4}, func(a *Tensor[float64]) (*Tensor[float64], error) { return a.Neg() }},
		{"relu", []float64{-0.8, 0.5, 1.6}, func(a *Tensor[float64]) (*Tensor[float64], error) { return a.Relu() }},
	}
	for _, tt := range cases {
		t.Run(tt.name, func(t *testing.T) {
			a := fdLeafT(tt.data, len(tt.data))
			runFD(t, tt.name, []*Tensor[float64]{a}, func(ls []*Tensor[float64]) (*Tensor[float64], error) {
				return tt.expr(ls[0])
			})
		})
	}
}

// TestFDBinary elementwise broadcast pairs.
func TestFDBinary(t *testing.T) {
	cases := []struct {
		name string
		ad   []float64
		as   []int
		bd   []float64
		bs   []int
		expr func(a, b *Tensor[float64]) (*Tensor[float64], error)
	}{
		{"add", []float64{0.3, -1.1, 2.2}, []int{3}, []float64{0.7, 0.4, -0.9}, []int{3},
			func(a, b *Tensor[float64]) (*Tensor[float64], error) { return a.Add(b) }},
		{"sub", []float64{0.3, -1.1, 2.2}, []int{3}, []float64{0.7, 0.4, -0.9}, []int{3},
			func(a, b *Tensor[float64]) (*Tensor[float64], error) { return a.Sub(b) }},
		{"mul", []float64{0.3, -1.1, 2.2}, []int{3}, []float64{0.7, 0.4, -0.9}, []int{3},
			func(a, b *Tensor[float64]) (*Tensor[float64], error) { return a.Mul(b) }},
		{"div", []float64{0.3, -1.1, 2.2}, []int{3}, []float64{1.7, 0.4, -0.9}, []int{3},
			func(a, b *Tensor[float64]) (*Tensor[float64], error) { return a.Div(b) }},
		{"addBroadcast", []float64{0.3, -1.1, 2.2, 0.5, 1.3, -0.2}, []int{2, 3}, []float64{0.7, 0.4, -0.9}, []int{3},
			func(a, b *Tensor[float64]) (*Tensor[float64], error) { return a.Add(b) }},
		{"mulBroadcast", []float64{0.3, -1.1, 2.2, 0.5, 1.3, -0.2}, []int{2, 3}, []float64{0.7, 0.4, -0.9}, []int{3},
			func(a, b *Tensor[float64]) (*Tensor[float64], error) { return a.Mul(b) }},
		{"divBroadcast", []float64{0.3, -1.1, 2.2, 0.5, 1.3, -0.2}, []int{2, 3}, []float64{1.7, 0.4, -0.9}, []int{3},
			func(a, b *Tensor[float64]) (*Tensor[float64], error) { return a.Div(b) }},
	}
	for _, tt := range cases {
		t.Run(tt.name, func(t *testing.T) {
			a, b := fdLeafT(tt.ad, tt.as...), fdLeafT(tt.bd, tt.bs...)
			runFD(t, tt.name, []*Tensor[float64]{a, b}, func(ls []*Tensor[float64]) (*Tensor[float64], error) {
				return tt.expr(ls[0], ls[1])
			})
		})
	}
}

// TestFDReduce reductions over leaf tensors.
func TestFDReduce(t *testing.T) {
	cases := []struct {
		name string
		data []float64
		size []int
		expr func(a *Tensor[float64]) (*Tensor[float64], error)
	}{
		{"sum", []float64{0.3, -1.1, 2.2}, []int{3},
			func(a *Tensor[float64]) (*Tensor[float64], error) { return a.Sum() }},
		{"mean", []float64{0.3, -1.1, 2.2, 0.8}, []int{2, 2},
			func(a *Tensor[float64]) (*Tensor[float64], error) { return a.Mean() }},
		{"sumDim", []float64{0.3, -1.1, 2.2, 0.8}, []int{2, 2},
			func(a *Tensor[float64]) (*Tensor[float64], error) { return a.Sum(0) }},
		{"meanDim", []float64{0.3, -1.1, 2.2, 0.8}, []int{2, 2},
			func(a *Tensor[float64]) (*Tensor[float64], error) { return a.Mean(1) }},
	}
	for _, tt := range cases {
		t.Run(tt.name, func(t *testing.T) {
			a := fdLeafT(tt.data, tt.size...)
			runFD(t, tt.name, []*Tensor[float64]{a}, func(ls []*Tensor[float64]) (*Tensor[float64], error) {
				return tt.expr(ls[0])
			})
		})
	}
}

// TestFDMaxMin checks scatter-to-first-seen gradients (values distinct).
func TestFDMaxMin(t *testing.T) {
	t.Run("max", func(t *testing.T) {
		a := fdLeafT([]float64{0.3, 2.2, 1.1}, 3)
		runFD(t, "max", []*Tensor[float64]{a}, func(ls []*Tensor[float64]) (*Tensor[float64], error) {
			return ls[0].Max()
		})
	})
	t.Run("min", func(t *testing.T) {
		a := fdLeafT([]float64{0.3, -2.2, 1.1}, 3)
		runFD(t, "min", []*Tensor[float64]{a}, func(ls []*Tensor[float64]) (*Tensor[float64], error) {
			return ls[0].Min()
		})
	})
}

// v is a test helper chaining fallible view ops: f(v(x)).
func v[T DType](x *Tensor[T], f func(*Tensor[T]) (*Tensor[T], error)) *Tensor[T] {
	y, err := f(x)
	if err != nil {
		panic(err)
	}
	return y
}

// TestFDViewBackward shape transforms stay gradient-neutral.
func TestFDViewBackward(t *testing.T) {
	cases := []struct {
		name string
		data []float64
		expr func(a *Tensor[float64]) (*Tensor[float64], error)
	}{
		{"view", []float64{0.3, -1.1, 2.2, 0.8}, func(a *Tensor[float64]) (*Tensor[float64], error) {
			return v(a, func(x *Tensor[float64]) (*Tensor[float64], error) { return x.View(2, 2) }).Sum()
		}},
		{"reshape", []float64{0.3, -1.1, 2.2, 0.8}, func(a *Tensor[float64]) (*Tensor[float64], error) {
			return v(a, func(x *Tensor[float64]) (*Tensor[float64], error) { return x.Reshape(4) }).Sum()
		}},
		{"transpose", []float64{0.3, -1.1, 2.2, 0.8, 1.5, 0.6}, func(a *Tensor[float64]) (*Tensor[float64], error) {
			return v(v(a, func(x *Tensor[float64]) (*Tensor[float64], error) { return x.View(2, 3) }), func(x *Tensor[float64]) (*Tensor[float64], error) { return x.Transpose(0, 1) }).Sum()
		}},
		{"t", []float64{0.3, -1.1, 2.2, 0.8}, func(a *Tensor[float64]) (*Tensor[float64], error) {
			return v(v(a, func(x *Tensor[float64]) (*Tensor[float64], error) { return x.View(2, 2) }), func(x *Tensor[float64]) (*Tensor[float64], error) { return x.T() }).Sum()
		}},
		{"squeeze", []float64{0.3, -1.1, 2.2}, func(a *Tensor[float64]) (*Tensor[float64], error) {
			return v(v(a, func(x *Tensor[float64]) (*Tensor[float64], error) { return x.View(3, 1) }), func(x *Tensor[float64]) (*Tensor[float64], error) { return x.Squeeze(1) }).Sum()
		}},
		{"unsqueeze", []float64{0.3, -1.1, 2.2}, func(a *Tensor[float64]) (*Tensor[float64], error) {
			return v(a, func(x *Tensor[float64]) (*Tensor[float64], error) { return x.Unsqueeze(0) }).Sum()
		}},
		{"expand", []float64{0.3, -1.1, 2.2}, func(a *Tensor[float64]) (*Tensor[float64], error) {
			return v(v(a, func(x *Tensor[float64]) (*Tensor[float64], error) { return x.View(1, 3) }), func(x *Tensor[float64]) (*Tensor[float64], error) { return x.Expand(2, 3) }).Sum()
		}},
		{"contiguous", []float64{0.3, -1.1, 2.2, 0.8}, func(a *Tensor[float64]) (*Tensor[float64], error) {
			return v(v(a, func(x *Tensor[float64]) (*Tensor[float64], error) { return x.View(2, 2) }), func(x *Tensor[float64]) (*Tensor[float64], error) { return x.Transpose(0, 1) }).Contiguous().Sum()
		}},
		{"clone", []float64{0.3, -1.1, 2.2, 0.8}, func(a *Tensor[float64]) (*Tensor[float64], error) { return a.Clone().Sum() }},
	}
	for _, tt := range cases {
		t.Run(tt.name, func(t *testing.T) {
			a := fdLeafT(tt.data, len(tt.data))
			runFD(t, tt.name, []*Tensor[float64]{a}, func(ls []*Tensor[float64]) (*Tensor[float64], error) {
				return tt.expr(ls[0])
			})
		})
	}
}

// TestFDMatMul all matmul dimension combinations.
func TestFDMatMul(t *testing.T) {
	cases := []struct {
		name string
		ad   []float64
		as   []int
		bd   []float64
		bs   []int
	}{
		{"mm2D2D", []float64{0.3, -1.1, 2.2, 0.8, 1.5, 0.6}, []int{2, 3}, []float64{0.7, 0.4, -0.9, 1.3, 0.2, 0.5}, []int{3, 2}},
		{"dot1D1D", []float64{0.3, -1.1, 2.2}, []int{3}, []float64{0.7, 0.4, -0.9}, []int{3}},
		{"2Dx1D", []float64{0.3, -1.1, 2.2, 0.8, 1.5, 0.6}, []int{2, 3}, []float64{0.7, 0.4, -0.9}, []int{3}},
		{"1Dx2D", []float64{0.3, -1.1, 2.2}, []int{3}, []float64{0.7, 0.4, -0.9, 1.3, 0.2, 0.5}, []int{3, 2}},
		{"batchBroadcast", []float64{0.3, -1.1, 2.2, 0.8, 1.5, 0.6, 0.4, -0.7}, []int{2, 2, 2}, []float64{0.7, 0.4, -0.9, 1.3}, []int{2, 2}},
	}
	for _, tt := range cases {
		t.Run(tt.name, func(t *testing.T) {
			a, b := fdLeafT(tt.ad, tt.as...), fdLeafT(tt.bd, tt.bs...)
			runFD(t, tt.name, []*Tensor[float64]{a, b}, func(ls []*Tensor[float64]) (*Tensor[float64], error) {
				return MatMul(ls[0], ls[1])
			})
		})
	}
}

// TestFDComposite the compound expressions from the spec.
func TestFDComposite(t *testing.T) {
	t.Run("a*b+2 sum", func(t *testing.T) {
		a := fdLeafT([]float64{0.3, -1.1, 2.2}, 3)
		b := fdLeafT([]float64{0.7, 0.4, -0.9}, 3)
		runFD(t, "mulAddSum", []*Tensor[float64]{a, b}, func(ls []*Tensor[float64]) (*Tensor[float64], error) {
			ab, err := ls[0].Mul(ls[1])
			if err != nil {
				return nil, err
			}
			c, err := New([]float64{2, 2, 2}, 3)
			if err != nil {
				return nil, err
			}
			s, err := ab.Add(c)
			if err != nil {
				return nil, err
			}
			return s.Sum()
		})
	})
	t.Run("(a@b).exp().mean()", func(t *testing.T) {
		a := fdLeafT([]float64{0.3, -1.1, 2.2, 0.8, 1.5, 0.6}, 2, 3)
		b := fdLeafT([]float64{0.7, 0.4, -0.9, 1.3, 0.2, 0.5}, 3, 2)
		runFD(t, "mmExpMean", []*Tensor[float64]{a, b}, func(ls []*Tensor[float64]) (*Tensor[float64], error) {
			m, err := MatMul(ls[0], ls[1])
			if err != nil {
				return nil, err
			}
			e, err := m.Exp()
			if err != nil {
				return nil, err
			}
			return e.Mean()
		})
	})
	t.Run("broadcast add sum", func(t *testing.T) {
		a := fdLeafT([]float64{0.3, -1.1, 2.2, 0.5, 1.3, -0.2}, 2, 3)
		b := fdLeafT([]float64{0.7, 0.4, -0.9}, 3)
		runFD(t, "bcastAddSum", []*Tensor[float64]{a, b}, func(ls []*Tensor[float64]) (*Tensor[float64], error) {
			s, err := ls[0].Add(ls[1])
			if err != nil {
				return nil, err
			}
			return s.Sum()
		})
	})
	t.Run("relu gate chain", func(t *testing.T) {
		a := fdLeafT([]float64{-0.8, 0.5, 1.6, -2.0}, 4)
		runFD(t, "reluChain", []*Tensor[float64]{a}, func(ls []*Tensor[float64]) (*Tensor[float64], error) {
			r, err := ls[0].Relu()
			if err != nil {
				return nil, err
			}
			sq, err := r.Mul(r)
			if err != nil {
				return nil, err
			}
			return sq.Mean()
		})
	})
	t.Run("sqrt log chain", func(t *testing.T) {
		a := fdLeafT([]float64{2.0, 3.5, 0.9, 1.7}, 4)
		runFD(t, "sqrtLogChain", []*Tensor[float64]{a}, func(ls []*Tensor[float64]) (*Tensor[float64], error) {
			s, err := ls[0].Sqrt()
			if err != nil {
				return nil, err
			}
			l, err := s.Log()
			if err != nil {
				return nil, err
			}
			return l.Sum()
		})
	})
}

// TestFDViewChainTransposeReshape: spec case 4 — transpose+reshape backward
// shape correctness through the finite-difference lens.
func TestFDViewChainTransposeReshape(t *testing.T) {
	a := fdLeafT([]float64{0.3, -1.1, 2.2, 0.8, 1.5, 0.6}, 2, 3)
	runFD(t, "viewChain", []*Tensor[float64]{a}, func(ls []*Tensor[float64]) (*Tensor[float64], error) {
		tr, err := ls[0].Transpose(0, 1)
		if err != nil {
			return nil, err
		}
		rs, err := tr.Reshape(3, 2)
		if err != nil {
			return nil, err
		}
		// 用带符号权重保持 loss 对 x 单调可微（x² 也能微，但权重更丰富）。
		w, err := New([]float64{1, -2, 3, -1, 2, -3}, 3, 2)
		if err != nil {
			return nil, err
		}
		p, err := rs.Mul(w)
		if err != nil {
			return nil, err
		}
		return p.Sum()
	})
}

// runFDAll is runFD generalized to every leaf (multi-input ops such as AddMM
// and Dot need more than the first two checked).
func runFDAll(t *testing.T, name string, leaves []*Tensor[float64], expr func([]*Tensor[float64]) (*Tensor[float64], error)) {
	t.Helper()
	loss, err := expr(leaves)
	if err != nil {
		t.Fatalf("%s: forward: %v", name, err)
	}
	loss, err = loss.Sum()
	if err != nil {
		t.Fatalf("%s: sum wrap: %v", name, err)
	}
	if err := loss.Backward(nil); err != nil {
		t.Fatalf("%s: backward: %v", name, err)
	}
	for i := range leaves {
		checkGrad(t, fmt.Sprintf("%s[%d]", name, i), func() (float64, error) {
			l, err := expr(leaves)
			if err != nil {
				return 0, err
			}
			s, err := l.Sum()
			if err != nil {
				return 0, err
			}
			return s.Item()
		}, leaves[i])
	}
}

// ---- 以下为原 fft_fd_test.go 的跨域共享 helper 副本（fft 域迁 gotorch/fft
// 后，root 的 linalg/ops_math 测试仍引用，这里留一份；fft 侧同名各自维护）----

// realDot: Σₖ seedₖ·zₖ（实 z）。
func realDot(z, seed *Tensor[float64]) float64 {
	zc, sc := z.Contiguous(), seed.Contiguous()
	total := 0.0
	for i := range zc.Impl.Numel {
		total += sc.Impl.Data[i] * zc.Impl.Data[i]
	}
	return total
}

// fdCheckRealLeaf: real 叶子的全元素 FD（解析梯度已写入 .grad）。
func fdCheckRealLeaf(t *testing.T, name string, x *Tensor[float64], loss func() float64) {
	t.Helper()
	ana := x.Grad()
	if ana == nil {
		t.Fatalf("%s: no analytic grad", name)
	}
	for i := range x.Impl.Numel {
		saved := x.Impl.Data[x.Impl.Offset+i]
		x.Impl.Data[x.Impl.Offset+i] = saved + fdEps
		lp := loss()
		x.Impl.Data[x.Impl.Offset+i] = saved - fdEps
		lm := loss()
		x.Impl.Data[x.Impl.Offset+i] = saved
		num := (lp - lm) / (2 * fdEps)
		want := ana.Impl.Data[ana.Impl.Offset+i]
		if denom := maxAbs(num, want); denom > 1e-8 {
			if rel := absF64(num-want) / denom; rel > fdTol {
				t.Fatalf("%s: d/dx[%d] analytic %v vs numeric %v (rel %v)", name, i, want, num, rel)
			}
		}
	}
}

// maxAbs returns the larger magnitude of a, b.
func maxAbs(a, b float64) float64 {
	if a < 0 {
		a = -a
	}
	if b < 0 {
		b = -b
	}
	if a > b {
		return a
	}
	return b
}

// absF64 is math.Abs for floats without the import.
func absF64(v float64) float64 {
	if v < 0 {
		return -v
	}
	return v
}
