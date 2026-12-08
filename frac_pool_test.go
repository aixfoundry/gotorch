package gotorch

import (
	"slices"
	"testing"
)

// FractionalMaxPool2d: torch 2.12.1 CPU pinned values (FracPin in the report;
// _random_samples semantics verified against ATen FractionalMaxPool2d.cpp —
// sample[0]→W, sample[1]→H, α=(in−k)/(out−1), start=int((i+U)·α)−int(U·α),
// last window at in−k).
func TestFractionalMaxPool2d(t *testing.T) {
	t.Run("torchPinnedWindows", func(t *testing.T) {
		// torch: F.fractional_max_pool2d(arange(49).view(1,1,7,7), 2,
		// output_size=(3,3), _random_samples=rs) — window non-overlap check:
		// 7x7, k=2, o=3 windows must tile rows/cols without sharing a cell.
		cases := []struct {
			uH, uW float64
			want   []float64
		}{
			{0.0, 0.0, []float64{8, 10, 13, 22, 24, 27, 43, 45, 48}},   // starts (0,2,5)²
			{0.3, 0.3, []float64{8, 11, 13, 29, 32, 34, 43, 46, 48}},   // starts (0,3,5)²
			{0.2, 0.9, []float64{8, 11, 13, 22, 25, 27, 43, 46, 48}},   // rows (0,2,5) cols (0,3,5)
			{0.9, 0.2, []float64{8, 10, 13, 29, 31, 34, 43, 45, 48}},   // rows (0,3,5) cols (0,2,5)
			{0.5, 0.5, []float64{8, 10, 13, 22, 24, 27, 43, 45, 48}},   // starts (0,2,5)²
			{0.99, 0.01, []float64{8, 10, 13, 22, 24, 27, 43, 45, 48}}, // starts (0,2,5)²
		}
		for _, tt := range cases {
			rs, _ := New([]float64{tt.uH, tt.uW}, 1, 1, 2)
			rs, _ = rs.Reshape(1, 1, 2)
			x, _ := New(arangeF64(49), 1, 1, 7, 7)
			y, err := FractionalMaxPool2d(x, []int{2, 2}, []int{3, 3}, rs)
			if err != nil {
				t.Fatal(err)
			}
			if !approxF(y.Data(), tt.want, 1e-12) {
				t.Fatalf("U=(%v,%v) %v want %v", tt.uH, tt.uW, y.Data(), tt.want)
			}
		}
	})

	t.Run("nonOverlap", func(t *testing.T) {
		// decode argmax flat indices from the backward scatter: 7x7 k=2 o=3
		// with U=(0,0) puts each window's max at row/col start+1; three
		// disjoint windows per axis ⇒ nine disjoint argmax positions.
		rs, _ := New([]float64{0.0, 0.0}, 1, 1, 2)
		rs, _ = rs.Reshape(1, 1, 2)
		x, _ := New(arangeF64(49), 1, 1, 7, 7)
		_ = x.SetRequiresGrad(true)
		y, err := FractionalMaxPool2d(x, []int{2, 2}, []int{3, 3}, rs)
		if err != nil {
			t.Fatal(err)
		}
		if err := y.Backward(OnesValue(y)); err != nil {
			t.Fatal(err)
		}
		g := x.Grad()
		hits := 0
		for i, v := range g.Data() {
			if v == 1 {
				hits++
				r, c := i/7, i%7
				// starts (0,2,5): the nine argmax cells sit on the
				// bottom-right corner of each disjoint window:
				// rows/cols {1,3,6}
				if !(r == 1 || r == 3 || r == 6) || !(c == 1 || c == 3 || c == 6) {
					t.Fatalf("argmax (%d,%d) outside expected disjoint cells", r, c)
				}
			}
		}
		if hits != 9 {
			t.Fatalf("argmax scatter hits %d, want 9", hits)
		}
	})

	t.Run("seedReproducible", func(t *testing.T) {
		// α=(in−k)/(out−1) non-integer so the windows actually depend on U;
		// 6x6 with o=2 gives α=4 (integer) → seeds can't move the windows.
		x, _ := New(arangeF64(49), 1, 1, 7, 7)
		Seed(77)
		a, err := FractionalMaxPool2d(x, []int{2, 2}, []int{3, 3}, nil)
		if err != nil {
			t.Fatal(err)
		}
		Seed(77)
		b, err := FractionalMaxPool2d(x, []int{2, 2}, []int{3, 3}, nil)
		if err != nil {
			t.Fatal(err)
		}
		if !slices.Equal(a.Data(), b.Data()) {
			t.Fatalf("same seed must reproduce: %v vs %v", a.Data(), b.Data())
		}
		// different seed should (overwhelmingly) differ
		Seed(78)
		c, _ := FractionalMaxPool2d(x, []int{2, 2}, []int{3, 3}, nil)
		if slices.Equal(a.Data(), c.Data()) {
			t.Fatalf("different seed gave identical output")
		}
	})

	t.Run("fd", func(t *testing.T) {
		// FD vs analytic backward with fixed samples (2x2 → 3x3 on 5x5)
		rs, _ := New([]float64{0.3, 0.6}, 1, 1, 2)
		rs, _ = rs.Reshape(1, 1, 2)
		a := fdLeaf64([]float64{
			0.1, 0.9, 0.3, 0.4, 0.2,
			0.8, 0.7, 0.5, 0.6, 1.1,
			1.3, 0.45, 0.15, 0.95, -0.2,
			0.35, 0.65, 0.75, 0.85, 0.05,
			-0.4, 0.55, 0.25, 0.75, 1.05,
		}, 1, 1, 5, 5)
		runFDAll(t, "fracPoolFD", []*Tensor[float64]{a}, func(ls []*Tensor[float64]) (*Tensor[float64], error) {
			return FractionalMaxPool2d(ls[0], []int{2, 2}, []int{3, 3}, rs)
		})
	})

	t.Run("errors", func(t *testing.T) {
		x, _ := New([]float64{1, 2, 3, 4}, 1, 1, 2, 2)
		if _, err := FractionalMaxPool2d(x, []int{2, 2}, []int{3, 3}, nil); err == nil {
			t.Fatal("output+kernel exceeding input must error")
		}
		if _, err := FractionalMaxPool2d(x, []int{2}, []int{1, 1}, nil); err == nil {
			t.Fatal("bad kernel arity must error")
		}
		if _, err := FractionalMaxPool2d(x, []int{1, 1}, []int{0, 1}, nil); err == nil {
			t.Fatal("zero output size must error")
		}
		bad, _ := New([]float64{1, 2, 3}, 3)
		if _, err := FractionalMaxPool2d(bad, []int{1, 1}, []int{1, 1}, nil); err == nil {
			t.Fatal("non-4D input must error")
		}
		good, _ := New([]float64{1, 2, 3, 4}, 1, 1, 2, 2)
		badRS, _ := New([]float64{1, 2, 3}, 1, 3)
		if _, err := FractionalMaxPool2d(good, []int{1, 1}, []int{1, 1}, badRS); err == nil {
			t.Fatal("bad _random_samples shape must error")
		}
	})
}

// arangeF64 returns 0..n-1 as float64.
func arangeF64(n int) []float64 {
	d := make([]float64, n)
	for i := range d {
		d[i] = float64(i)
	}
	return d
}

// OnesValue builds an all-ones seed of t's shape.
func OnesValue[T DType](t *Tensor[T]) *Tensor[T] {
	s, _ := Ones[T](t.impl.sizes...)
	return s
}
