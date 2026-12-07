package gotorch

import (
	"errors"
	"math"
	"slices"
	"testing"
)

// TestPointwiseBatch9 hand-computed forward values.
func TestPointwiseBatch9(t *testing.T) {
	t.Run("logAddExp", func(t *testing.T) {
		a := f64T(t, []float64{0, 1, -1}, 3)
		b := f64T(t, []float64{0, 2, 1}, 3)
		out, err := LogAddExp(a, b)
		if err != nil {
			t.Fatal(err)
		}
		// log(e^0+e^0)=ln2；log(e^1+e^2)=1+ln(1+e)；log(e^-1+e^1)=1+ln(1+e^-2)
		want := math.Log(2)
		if !approxF(out.Data(), []float64{want, 1 + math.Log(1+math.E), 1 + math.Log(1+math.Exp(-2))}, 1e-9) {
			t.Fatalf("logaddexp %v", out.Data())
		}
	})
	t.Run("softplus", func(t *testing.T) {
		x := f64T(t, []float64{0, 1, -1, 25}, 4)
		out, err := x.Softplus()
		if err != nil {
			t.Fatal(err)
		}
		// 阈值 20 以上直通 x。
		if !approxF(out.Data(), []float64{math.Log(2), math.Log(1 + math.E), math.Log(1 + 1/math.E), 25}, 1e-9) {
			t.Fatalf("softplus %v", out.Data())
		}
	})
	t.Run("asinh acosh atanh", func(t *testing.T) {
		x := f64T(t, []float64{0.5, -1.5}, 2)
		as, err := x.Asinh()
		if err != nil {
			t.Fatal(err)
		}
		if !approxF(as.Data(), []float64{math.Asinh(0.5), math.Asinh(-1.5)}, 1e-9) {
			t.Fatalf("asinh %v", as.Data())
		}
		one := f64T(t, []float64{1, 2.5}, 2)
		ac, err := one.Acosh()
		if err != nil {
			t.Fatal(err)
		}
		if !approxF(ac.Data(), []float64{0, math.Acosh(2.5)}, 1e-9) {
			t.Fatalf("acosh %v", ac.Data())
		}
		h := f64T(t, []float64{0, 0.9}, 2)
		at, err := h.Atanh()
		if err != nil {
			t.Fatal(err)
		}
		if !approxF(at.Data(), []float64{0, math.Atanh(0.9)}, 1e-9) {
			t.Fatalf("atanh %v", at.Data())
		}
	})
	t.Run("floorDivide int64", func(t *testing.T) {
		// floor 语义：7/2=3、-7/2=-4（Go 截断 -3）、7/-2=-4、-7/-2=3。
		a := int64T(t, []int64{7, -7, 7, -7}, 4)
		b := int64T(t, []int64{2, 2, -2, -2}, 4)
		out, err := a.FloorDivide(b)
		if err != nil {
			t.Fatal(err)
		}
		if !slices.Equal(out.Data(), []int64{3, -4, -4, 3}) {
			t.Fatalf("floor_divide %v (torch floor 语义)", out.Data())
		}
	})
	t.Run("floorDivide float", func(t *testing.T) {
		a := f64T(t, []float64{7.5, -7.5}, 2)
		b := f64T(t, []float64{2, -2}, 2)
		out, err := a.FloorDivide(b)
		if err != nil {
			t.Fatal(err)
		}
		if !approxF(out.Data(), []float64{3, 3}, 0) {
			t.Fatalf("floor_divide float %v", out.Data())
		}
	})
	t.Run("errors", func(t *testing.T) {
		if _, err := f64T(t, []float64{0.5}, 1).Acosh(); !errors.Is(err, ErrDimInvalid) {
			t.Fatalf("acosh domain must error, got %v", err)
		}
		if _, err := f64T(t, []float64{0.5, 1}, 2).Atanh(); !errors.Is(err, ErrDimInvalid) {
			t.Fatalf("atanh domain must error, got %v", err)
		}
		if _, err := int64T(t, []int64{1}, 1).FloorDivide(int64T(t, []int64{0}, 1)); !errors.Is(err, ErrDimInvalid) {
			t.Fatalf("floor_divide by zero must error, got %v", err)
		}
	})
}

// TestFDPointwiseBatch9 FD coverage (f64, 1e-5).
func TestFDPointwiseBatch9(t *testing.T) {
	t.Run("logAddExp", func(t *testing.T) {
		a := fdLeafT([]float64{0.3, -1.1, 2.2}, 3)
		b := fdLeafT([]float64{0.7, 0.4, -0.9}, 3)
		runFDAll(t, "logAddExp", []*Tensor[float64]{a, b}, func(ls []*Tensor[float64]) (*Tensor[float64], error) {
			return LogAddExp(ls[0], ls[1])
		})
	})
	t.Run("logAddExpBroadcast", func(t *testing.T) {
		a := fdLeafT([]float64{0.3, -1.1, 2.2, 0.5}, 2, 2)
		b := fdLeafT([]float64{0.7, -0.4}, 2)
		runFDAll(t, "logAddExpBcast", []*Tensor[float64]{a, b}, func(ls []*Tensor[float64]) (*Tensor[float64], error) {
			return LogAddExp(ls[0], ls[1])
		})
	})
	t.Run("softplus", func(t *testing.T) {
		a := fdLeafT([]float64{0.3, -1.1, 2.2, 0.5}, 4)
		runFDAll(t, "softplus", []*Tensor[float64]{a}, func(ls []*Tensor[float64]) (*Tensor[float64], error) {
			return ls[0].Softplus()
		})
	})
	t.Run("asinh", func(t *testing.T) {
		a := fdLeafT([]float64{0.3, -1.1, 2.2}, 3)
		runFDAll(t, "asinh", []*Tensor[float64]{a}, func(ls []*Tensor[float64]) (*Tensor[float64], error) {
			return ls[0].Asinh()
		})
	})
	t.Run("acosh", func(t *testing.T) {
		a := fdLeafT([]float64{1.3, 2.2, 1.05}, 3)
		runFDAll(t, "acosh", []*Tensor[float64]{a}, func(ls []*Tensor[float64]) (*Tensor[float64], error) {
			return ls[0].Acosh()
		})
	})
	t.Run("atanh", func(t *testing.T) {
		a := fdLeafT([]float64{0.3, -0.7, 0.95}, 3)
		runFDAll(t, "atanh", []*Tensor[float64]{a}, func(ls []*Tensor[float64]) (*Tensor[float64], error) {
			return ls[0].Atanh()
		})
	})
}

// TestUnfold forward shape/values and overlapping-window backward.
func TestUnfold(t *testing.T) {
	t.Run("forward", func(t *testing.T) {
		x := f64T(t, []float64{1, 2, 3, 4, 5}, 1, 5)
		out, err := x.Unfold(1, 3, 1)
		if err != nil {
			t.Fatal(err)
		}
		// shape [1,3,3]，窗口 [1,2,3] [2,3,4] [3,4,5]
		if !slices.Equal(out.Shape(), []int{1, 3, 3}) {
			t.Fatalf("unfold shape %v", out.Shape())
		}
		want := []float64{1, 2, 3, 2, 3, 4, 3, 4, 5}
		// strided view 逐逻辑元素拷贝读值（Data() 暴露整个共享存储）。
		c := out.Clone()
		if !approxF(c.Data(), want, 0) {
			t.Fatalf("unfold %v", c.Data())
		}
	})
	t.Run("step2", func(t *testing.T) {
		x := f64T(t, []float64{1, 2, 3, 4, 5}, 5)
		out, err := x.Unfold(0, 2, 2)
		if err != nil {
			t.Fatal(err)
		}
		if !slices.Equal(out.Shape(), []int{2, 2}) {
			t.Fatalf("unfold step2 shape %v", out.Shape())
		}
		c := out.Clone()
		if !slices.Equal(c.Shape(), []int{2, 2}) || !approxF(c.Data(), []float64{1, 2, 3, 4}, 0) {
			t.Fatalf("unfold step2 %v %v", c.Shape(), c.Data())
		}
	})
	t.Run("backwardOverlap", func(t *testing.T) {
		a := fdLeafT([]float64{1, 2, 3, 4, 5}, 5)
		out, _ := a.Unfold(0, 3, 1)
		s, _ := out.Sum()
		if err := s.Backward(nil); err != nil {
			t.Fatal(err)
		}
		// step<size 重叠：窗口 [1,2,3][2,3,4][3,4,5]，x[1..3] 各落 2-3 个窗口。
		if !approxF(a.Grad().Data(), []float64{1, 2, 3, 2, 1}, 0) {
			t.Fatalf("unfold grad %v", a.Grad().Data())
		}
	})
	t.Run("errors", func(t *testing.T) {
		x := f64T(t, []float64{1, 2, 3}, 3)
		if _, err := x.Unfold(0, 4, 1); err == nil {
			t.Fatal("window > dim must error")
		}
		if _, err := x.Unfold(0, 2, 0); err == nil {
			t.Fatal("step 0 must error")
		}
		if _, err := x.Unfold(5, 1, 1); err == nil {
			t.Fatal("bad dim must error")
		}
	})
}

// TestFDUnfold FD over overlapping windows (step < size).
func TestFDUnfold(t *testing.T) {
	a := fdLeafT([]float64{0.3, -1.1, 2.2, 0.8, 1.5}, 5)
	runFDAll(t, "unfoldOverlap", []*Tensor[float64]{a}, func(ls []*Tensor[float64]) (*Tensor[float64], error) {
		return ls[0].Unfold(0, 3, 1)
	})
}
