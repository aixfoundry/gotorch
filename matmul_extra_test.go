package gotorch

import "testing"

func TestDotAddMM(t *testing.T) {
	t.Run("dot", func(t *testing.T) {
		a, _ := New([]float64{1, 2, 3}, 3)
		b, _ := New([]float64{4, 5, 6}, 3)
		d, err := Dot(a, b)
		if err != nil {
			t.Fatal(err)
		}
		if v, _ := d.Item(); v != 32 || len(d.Shape()) != 0 {
			t.Fatalf("dot %v shape %v", v, d.Shape())
		}
	})
	t.Run("dot errors", func(t *testing.T) {
		a, _ := New([]float64{1, 2, 3}, 3)
		b, _ := New([]float64{4, 5}, 2)
		if _, err := Dot(a, b); err == nil {
			t.Fatal("dot length mismatch must error")
		}
		m, _ := New([]float64{1, 2, 3, 4}, 2, 2)
		if _, err := Dot(m, a); err == nil {
			t.Fatal("dot 2D must error")
		}
	})
	t.Run("addmm", func(t *testing.T) {
		m1, _ := New([]float64{1, 2, 3, 4}, 2, 2)
		m2, _ := New([]float64{5, 6, 7, 8}, 2, 2)
		in, _ := New([]float64{1, 1, 1, 1}, 2, 2)
		out, err := AddMM(2, 3, m1, m2, in)
		if err != nil {
			t.Fatal(err)
		}
		// mm = [[19,22],[43,50]]; out = 2*1 + 3*mm.
		want := []float64{59, 68, 131, 152}
		if !approxF(out.Data(), want, 1e-9) {
			t.Fatalf("addmm %v want %v", out.Data(), want)
		}
	})
	t.Run("addmm scalar input", func(t *testing.T) {
		m1, _ := New([]float64{1, 2, 3, 4}, 2, 2)
		m2, _ := New([]float64{1, 0, 0, 1}, 2, 2)
		in, _ := New([]float64{10})
		out, err := AddMM(1, 1, m1, m2, in)
		if err != nil {
			t.Fatal(err)
		}
		if !approxF(out.Data(), []float64{11, 12, 13, 14}, 1e-9) {
			t.Fatalf("addmm scalar %v", out.Data())
		}
	})
}

func TestFDMatMulExtra(t *testing.T) {
	t.Run("dot", func(t *testing.T) {
		a := fdLeafT([]float64{0.3, -1.1, 2.2}, 3)
		b := fdLeafT([]float64{0.7, 0.4, -0.9}, 3)
		runFDAll(t, "dot", []*Tensor[float64]{a, b}, func(ls []*Tensor[float64]) (*Tensor[float64], error) {
			return Dot(ls[0], ls[1])
		})
	})
	t.Run("addmm", func(t *testing.T) {
		m1 := fdLeafT([]float64{0.3, -1.1, 2.2, 0.8, 1.5, 0.6}, 2, 3)
		m2 := fdLeafT([]float64{0.7, 0.4, -0.9, 1.3, 0.2, 0.5}, 3, 2)
		in := fdLeafT([]float64{0.5, -0.2, 1.1, 0.9}, 2, 2)
		runFDAll(t, "addmm", []*Tensor[float64]{m1, m2, in}, func(ls []*Tensor[float64]) (*Tensor[float64], error) {
			return AddMM(0.5, 1.5, ls[0], ls[1], ls[2])
		})
	})
	t.Run("addmm scalar input", func(t *testing.T) {
		m1 := fdLeafT([]float64{0.3, -1.1, 2.2, 0.8, 1.5, 0.6}, 2, 3)
		m2 := fdLeafT([]float64{0.7, 0.4, -0.9, 1.3, 0.2, 0.5}, 3, 2)
		in := fdLeafT([]float64{0.5})
		runFDAll(t, "addmmScalar", []*Tensor[float64]{m1, m2, in}, func(ls []*Tensor[float64]) (*Tensor[float64], error) {
			return AddMM(0.7, 1.2, ls[0], ls[1], ls[2])
		})
	})
}
