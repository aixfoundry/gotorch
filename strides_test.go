package gotorch

import (
	"slices"
	"testing"
)

// appx compares float64 slices with tolerance.
func appx(a, b []float64, tol float64) bool { return approxF(a, b, tol) }

// logicalEq compares row-major logical order (view-safe) against floats.
func logicalEq(t *Tensor[float64], want []float64) bool {
	return approxF(logical(t), want, 0)
}

// AsStrided 三件 — torch 2.12.1 钉值见各 case 注释。

func TestAsStrided(t *testing.T) {
	x, _ := New([]float64{0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11}, 3, 4)
	t.Run("viewValues", func(t *testing.T) {
		v, err := AsStrided(x, []int{2, 3}, []int{4, 1}, 1)
		if err != nil {
			t.Fatal(err)
		}
		if !slices.Equal(v.Shape(), []int{2, 3}) || !logicalEq(v, []float64{1, 2, 3, 5, 6, 7}) {
			t.Fatalf("as_strided %v %v", logical(v), v.Shape())
		}
		// 零拷贝：写视图应影响 base（视图语义探针）。
		w, _ := AsStrided(x, []int{2, 3}, []int{4, 1}, 1)
		w.impl.data[w.impl.offset] = 99
		if x.impl.data[1] != 99 {
			t.Fatal("as_strided must alias base storage")
		}
		x.impl.data[1] = 1
	})
	t.Run("illegalCombos", func(t *testing.T) {
		if _, err := AsStrided(x, []int{2}, []int{-1}, 0); err == nil {
			t.Fatal("negative stride must error")
		}
		if _, err := AsStrided(x, []int{2}, []int{1}, -3); err == nil {
			t.Fatal("negative offset must error")
		}
		// torch: setStorage ... requiring storage of 50 out of bounds.
		if _, err := AsStrided(x, []int{50}, []int{1}, 0); err == nil {
			t.Fatal("offset/stride span beyond storage must error")
		}
		if _, err := AsStrided(x, []int{2, 3}, []int{4}, 0); err == nil {
			t.Fatal("stride/sizes rank mismatch must error")
		}
	})
	t.Run("stride0Legal", func(t *testing.T) {
		// torch pin: strides (0,0) is legal (all cells alias).
		v, err := AsStrided(x, []int{3, 4}, []int{0, 0}, 0)
		if err != nil {
			t.Fatal(err)
		}
		if !logicalEq(v, []float64{0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0}) {
			t.Fatalf("stride0 view %v", logical(v))
		}
	})
	t.Run("backwardScattersToOffset", func(t *testing.T) {
		// torch pin: xx.as_strided((2,3),(4,1),1).backward(ones) -> grad at
		// storage cells 1,2,3,5,6,7 each 1.
		a := fdLeafT([]float64{0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11}, 12)
		v, err := a.AsStrided([]int{2, 3}, []int{4, 1}, 1)
		if err != nil {
			t.Fatal(err)
		}
		seed, _ := Ones[float64](2, 3)
		if err := v.Backward(seed); err != nil {
			t.Fatal(err)
		}
		want := []float64{0, 1, 1, 1, 0, 1, 1, 1, 0, 0, 0, 0}
		if !appx(a.Grad().Data(), want, 0) {
			t.Fatalf("as_strided grad %v, want %v", a.Grad().Data(), want)
		}
	})
	t.Run("backwardOverlapAccumulates", func(t *testing.T) {
		// torch pin: (2,2) strides (1,1) over 3 elems -> grad [1,2,1].
		a := fdLeafT([]float64{0, 0, 0}, 3)
		v, err := a.AsStrided([]int{2, 2}, []int{1, 1}, 0)
		if err != nil {
			t.Fatal(err)
		}
		seed, _ := Ones[float64](2, 2)
		if err := v.Backward(seed); err != nil {
			t.Fatal(err)
		}
		if !appx(a.Grad().Data(), []float64{1, 2, 1}, 0) {
			t.Fatalf("overlap grad %v", a.Grad().Data())
		}
	})
	t.Run("fdView", func(t *testing.T) {
		a := fdLeafT([]float64{1, 2, 3, 4, 5, 6}, 2, 3)
		runFDAll(t, "AsStrided", []*Tensor[float64]{a}, func(ls []*Tensor[float64]) (*Tensor[float64], error) {
			return ls[0].AsStrided([]int{3}, []int{2}, 1)
		})
	})
}

func TestAsStridedCopy(t *testing.T) {
	x, _ := New([]float64{0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11}, 3, 4)
	t.Run("materialized", func(t *testing.T) {
		c, err := AsStridedCopy(x, []int{2, 3}, []int{4, 1}, 1)
		if err != nil {
			t.Fatal(err)
		}
		if !slices.Equal(c.Shape(), []int{2, 3}) || !appx(c.Data(), []float64{1, 2, 3, 5, 6, 7}, 0) {
			t.Fatalf("copy %v", c.Data())
		}
		if &c.impl.data[0] == &x.impl.data[1] {
			t.Fatal("as_strided_copy must materialize fresh storage")
		}
	})
	t.Run("overlapCopyLegalOnBigBase", func(t *testing.T) {
		// torch pin: (4,4),(1,1) on 12 elements requires 7 -> legal, values read
		// per logical position: row i = [i, i+1, i+2, i+3].
		wc, err := AsStridedCopy(x, []int{4, 4}, []int{1, 1}, 0)
		if err != nil {
			t.Fatal(err)
		}
		want := []float64{0, 1, 2, 3, 1, 2, 3, 4, 2, 3, 4, 5, 3, 4, 5, 6}
		if !appx(wc.Data(), want, 0) {
			t.Fatalf("overlap copy %v, want %v", wc.Data(), want)
		}
	})
	t.Run("errors", func(t *testing.T) {
		// torch pin: (4,4) strides (1,1) on 5 elements requires 7 -> error.
		y, _ := New([]float64{0, 1, 2, 3, 4}, 5)
		if _, err := AsStridedCopy(y, []int{4, 4}, []int{1, 1}, 0); err == nil {
			t.Fatal("overlapping beyond storage must error like torch")
		}
		if _, err := AsStridedCopy(x, []int{2}, []int{-1}, 0); err == nil {
			t.Fatal("negative stride must error")
		}
	})
	t.Run("backwardAndFD", func(t *testing.T) {
		a := fdLeafT([]float64{0, 1, 2, 3, 4, 5}, 6)
		c, err := a.AsStridedCopy([]int{2, 2}, []int{3, 1}, 0)
		if err != nil {
			t.Fatal(err)
		}
		seed, _ := Ones[float64](2, 2)
		if err := c.Backward(seed); err != nil {
			t.Fatal(err)
		}
		// torch probe: region (2,2),(3,1) covers cells 0,1,3,4 once each ->
		// grad [1,1,0,1,1,0].
		if !appx(a.Grad().Data(), []float64{1, 1, 0, 1, 1, 0}, 0) {
			t.Fatalf("copy grad %v", a.Grad().Data())
		}
		// torch probe: overlapping logical visits accumulate — (2,2),(1,1) on 4
		// visits cell 1 twice -> grad [1,2,1,0].
		d := fdLeafT([]float64{0, 1, 2, 3}, 4)
		cd, err := d.AsStridedCopy([]int{2, 2}, []int{1, 1}, 0)
		if err != nil {
			t.Fatal(err)
		}
		seed2, _ := Ones[float64](2, 2)
		if err := cd.Backward(seed2); err != nil {
			t.Fatal(err)
		}
		if !appx(d.Grad().Data(), []float64{1, 2, 1, 0}, 0) {
			t.Fatalf("diag copy grad %v", d.Grad().Data())
		}
		// FD on a duplicate-free region（用新 leaf，避免累积 grad 干扰）。
		fresh := fdLeafT([]float64{0, 1, 2, 3, 4, 5}, 6)
		runFDAll(t, "AsStridedCopy", []*Tensor[float64]{fresh}, func(ls []*Tensor[float64]) (*Tensor[float64], error) {
			return ls[0].AsStridedCopy([]int{2, 2}, []int{3, 1}, 0)
		})
	})
}

func TestAsStridedScatter(t *testing.T) {
	x, _ := New([]float64{0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11}, 3, 4)
	src, _ := New([]float64{9, 9, 9, 8, 8, 8}, 2, 3)
	t.Run("newTensorBaseUnchanged", func(t *testing.T) {
		s, err := AsStridedScatter(x, src, []int{2, 3}, []int{4, 1}, 1)
		if err != nil {
			t.Fatal(err)
		}
		// torch pin: [[0,9,9,9],[4,8,8,8],[8,9,10,11]], base untouched.
		want := []float64{0, 9, 9, 9, 4, 8, 8, 8, 8, 9, 10, 11}
		if !slices.Equal(s.Shape(), []int{3, 4}) || !appx(s.Data(), want, 0) {
			t.Fatalf("scatter %v", s.Data())
		}
		if !appx(x.Data(), []float64{0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11}, 0) {
			t.Fatal("as_strided_scatter must not modify base")
		}
	})
	t.Run("shapeMismatch", func(t *testing.T) {
		bad, _ := New([]float64{1, 2}, 2)
		if _, err := AsStridedScatter(x, bad, []int{2, 3}, []int{4, 1}, 1); err == nil {
			t.Fatal("src shape mismatch must error")
		}
		if _, err := AsStridedScatter(x, src, []int{2, 3}, []int{-1, 1}, 1); err == nil {
			t.Fatal("negative stride must error")
		}
	})
	t.Run("backwardAndFD", func(t *testing.T) {
		a := fdLeafT([]float64{0, 1, 2, 3, 4, 5}, 2, 3)
		b := fdLeafT([]float64{7, 8, 9, 10, 11, 12}, 2, 3)
		runFDAll(t, "AsStridedScatter", []*Tensor[float64]{a, b}, func(ls []*Tensor[float64]) (*Tensor[float64], error) {
			return ls[0].AsStridedScatter(ls[1], []int{2, 3}, []int{3, 1}, 0)
		})
	})
}

// 双形态一致性补充（AsStrided 族）。

func TestIndexMoreDualForm(t *testing.T) {
	x, _ := New([]float64{0, 1, 2, 3}, 2, 2)
	m, err := AsStrided(x, []int{3}, []int{1}, 0)
	if err != nil {
		t.Fatal(err)
	}
	f, err := x.AsStrided([]int{3}, []int{1}, 0)
	if err != nil {
		t.Fatal(err)
	}
	if !slices.Equal(m.Data(), f.Data()) || !slices.Equal(m.Shape(), f.Shape()) {
		t.Fatal("as_strided dual form mismatch")
	}
}
