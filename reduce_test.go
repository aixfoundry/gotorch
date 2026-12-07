package gotorch

import "testing"

func TestReductions(t *testing.T) {
	t.Run("f64 sum all and dims", func(t *testing.T) {
		x, _ := New([]float64{1, 2, 3, 4, 5, 6}, 2, 3)
		s, err := x.Sum()
		if err != nil {
			t.Fatal(err)
		}
		if v, _ := s.Item(); v != 21 {
			t.Fatalf("sum %v want 21", v)
		}
		s0, _ := x.Sum(0) // 消去行 → 列和 [1+4,2+5,3+6]
		if !approxF(s0.Data(), []float64{5, 7, 9}, 1e-6) || len(s0.Shape()) != 1 {
			t.Fatalf("sum(0) %v shape %v", s0.Data(), s0.Shape())
		}
		s1, _ := x.Sum(1) // 消去列 → 行和 [6,15]
		if !approxF(s1.Data(), []float64{6, 15}, 1e-6) {
			t.Fatalf("sum(1) %v want [6 15]", s1.Data())
		}
		sN, _ := x.Sum(-1)
		if !approxF(sN.Data(), []float64{6, 15}, 1e-6) {
			t.Fatalf("sum(-1) %v", sN.Data())
		}
	})
	t.Run("f32 mean all and dims", func(t *testing.T) {
		x, _ := New([]float32{1, 2, 3, 4}, 2, 2)
		m, _ := x.Mean()
		if v, _ := m.Item(); v != 2.5 {
			t.Fatalf("mean %v want 2.5", v)
		}
		m1, _ := x.Mean(0)
		if !approxF(m1.Data(), []float32{2, 3}, 1e-6) {
			t.Fatalf("mean(0) %v", m1.Data())
		}
	})
	t.Run("i64 sum", func(t *testing.T) {
		x, _ := New([]int64{1, 2, 3}, 3)
		s, _ := x.Sum()
		if v, _ := s.Item(); v != 6 {
			t.Fatalf("sum %v", v)
		}
	})
	t.Run("max min", func(t *testing.T) {
		x, _ := New([]float64{3, -1, 4, 1}, 2, 2)
		mx, _ := x.Max()
		if v, _ := mx.Item(); v != 4 {
			t.Fatalf("max %v", v)
		}
		mn, _ := x.Min()
		if v, _ := mn.Item(); v != -1 {
			t.Fatalf("min %v", v)
		}
	})
	t.Run("argmax first occurrence", func(t *testing.T) {
		x, _ := New([]float32{1, 5, 5, 2}, 4)
		a, err := x.ArgMax()
		if err != nil {
			t.Fatal(err)
		}
		if v, _ := a.Item(); v != 1 {
			t.Fatalf("argmax %v want 1 (first of ties)", v)
		}
	})
	t.Run("errors", func(t *testing.T) {
		x, _ := New([]float64{1, 2}, 2)
		if _, err := x.Sum(5); err == nil {
			t.Fatal("dim 5 of 1-dim must error")
		}
		e, _ := New([]float64{}, 0)
		if _, err := e.ArgMax(); err == nil {
			t.Fatal("argmax of empty must error")
		}
		if _, err := e.Mean(); err == nil {
			t.Fatal("mean of empty must error")
		}
	})
	t.Run("reduce over expanded view", func(t *testing.T) {
		b, _ := New([]float64{1, 2, 3}, 3)
		e, _ := b.Expand(2, 3)
		s, _ := e.Sum(0)
		if !approxF(s.Data(), []float64{2, 4, 6}, 1e-6) {
			t.Fatalf("sum over stride0 dim %v want [2 4 6]", s.Data())
		}
	})
}

// TestKeepDimsP1 note: P1 reduce drops dims (PyTorch keepdims 默认 False)；
// keepdims 变体随 P2 的 out 机制一并补。
func TestKeepDimsP1(t *testing.T) {
	x, _ := New([]float64{1, 2, 3, 4}, 2, 2)
	s, _ := x.Sum(0)
	if len(s.Shape()) != 1 || s.Shape()[0] != 2 {
		t.Fatalf("sum(0) shape %v want [2]", s.Shape())
	}
}
