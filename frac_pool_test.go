package gotorch

import (
	"math"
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

// TestFractionalMaxPool3d: torch 2.12.1 CPU pins (FMP3D probe: sample[0]→W,
// sample[1]→H, sample[2]→D; α=(in−k)/(out−1) per axis; indices int64
// per-plane flat positions).
func TestFractionalMaxPool3d(t *testing.T) {
	t.Run("torchPinned", func(t *testing.T) {
		cases := []struct {
			uD, uH, uW float64
			out        []float64
			ind        []int64
		}{
			// torch: F.fractional_max_pool3d(arange(125).view(1,1,5,5,5), 2,
			// output_size=(3,3,3), _random_samples=rs, return_indices=True)
			{0, 0, 0,
				[]float64{31, 32, 34, 36, 37, 39, 46, 47, 49, 56, 57, 59, 61, 62, 64, 71, 72, 74, 106, 107, 109, 111, 112, 114, 121, 122, 124},
				[]int64{31, 32, 34, 36, 37, 39, 46, 47, 49, 56, 57, 59, 61, 62, 64, 71, 72, 74, 106, 107, 109, 111, 112, 114, 121, 122, 124}},
			{0, 0.5, 0,
				[]float64{31, 32, 34, 41, 42, 44, 46, 47, 49, 56, 57, 59, 66, 67, 69, 71, 72, 74, 106, 107, 109, 116, 117, 119, 121, 122, 124},
				[]int64{31, 32, 34, 41, 42, 44, 46, 47, 49, 56, 57, 59, 66, 67, 69, 71, 72, 74, 106, 107, 109, 116, 117, 119, 121, 122, 124}},
			{0.5, 0, 0,
				[]float64{31, 32, 34, 36, 37, 39, 46, 47, 49, 81, 82, 84, 86, 87, 89, 96, 97, 99, 106, 107, 109, 111, 112, 114, 121, 122, 124},
				[]int64{31, 32, 34, 36, 37, 39, 46, 47, 49, 81, 82, 84, 86, 87, 89, 96, 97, 99, 106, 107, 109, 111, 112, 114, 121, 122, 124}},
			{0, 0, 0.5,
				[]float64{31, 33, 34, 36, 38, 39, 46, 48, 49, 56, 58, 59, 61, 63, 64, 71, 73, 74, 106, 108, 109, 111, 113, 114, 121, 123, 124},
				[]int64{31, 33, 34, 36, 38, 39, 46, 48, 49, 56, 58, 59, 61, 63, 64, 71, 73, 74, 106, 108, 109, 111, 113, 114, 121, 123, 124}},
		}
		for _, tc := range cases {
			x, _ := New(arangeF64(125), 1, 1, 5, 5, 5)
			rs, _ := New([]float64{tc.uD, tc.uH, tc.uW}, 1, 1, 3)
			y, ind, err := FractionalMaxPool3dWithIndices(x, []int{2, 2, 2}, []int{3, 3, 3}, rs)
			if err != nil {
				t.Fatal(err)
			}
			if !approxF(y.Data(), tc.out, 1e-12) {
				t.Fatalf("U=(%v,%v,%v) out %v want %v", tc.uD, tc.uH, tc.uW, y.Data(), tc.out)
			}
			if !slices.Equal(ind.Data(), tc.ind) {
				t.Fatalf("U=(%v,%v,%v) ind %v want %v", tc.uD, tc.uH, tc.uW, ind.Data(), tc.ind)
			}
			// ind is Tensor[int64] by construction — the type system pins
			// the aten indices dtype; shape check here:
			if !slices.Equal(ind.Shape(), []int{1, 1, 3, 3, 3}) {
				t.Fatalf("indices shape %v want [1,1,3,3,3]", ind.Shape())
			}
		}
	})

	t.Run("batchAndChannelPlanes", func(t *testing.T) {
		// torch pins: N=2 with per-plane samples; C=2 with per-plane samples.
		x2, _ := New(arangeF64(250), 2, 1, 5, 5, 5)
		rs2, _ := New([]float64{0, 0, 0, 0.7, 0.4, 0.6}, 2, 1, 3)
		_, ind2, err := FractionalMaxPool3dWithIndices(x2, []int{2, 2, 2}, []int{3, 3, 3}, rs2)
		if err != nil {
			t.Fatal(err)
		}
		n1, err := ind2.View(2, 27)
		if err != nil {
			t.Fatal(err)
		}
		p1, err := n1.Narrow(0, 1, 1)
		if err != nil {
			t.Fatal(err)
		}
		if !slices.Equal(p1.Data(), []int64{31, 33, 34, 41, 43, 44, 46, 48, 49, 56, 58, 59, 66, 68, 69, 71, 73, 74, 106, 108, 109, 116, 118, 119, 121, 123, 124}) {
			t.Fatalf("N=2 plane 1 indices %v", p1.Data())
		}
		x3, _ := New(arangeF64(250), 1, 2, 5, 5, 5)
		rs3, _ := New([]float64{0, 0, 0, 0.3, 0.6, 0.9}, 1, 2, 3)
		_, ind3, err := FractionalMaxPool3dWithIndices(x3, []int{2, 2, 2}, []int{3, 3, 3}, rs3)
		if err != nil {
			t.Fatal(err)
		}
		c1v, err := ind3.View(2, 27)
		if err != nil {
			t.Fatal(err)
		}
		c1, err := c1v.Narrow(0, 1, 1)
		if err != nil {
			t.Fatal(err)
		}
		if !slices.Equal(c1.Data(), []int64{31, 32, 34, 41, 42, 44, 46, 47, 49, 56, 57, 59, 66, 67, 69, 71, 72, 74, 106, 107, 109, 116, 117, 119, 121, 122, 124}) {
			t.Fatalf("C=2 plane 1 indices %v", c1.Data())
		}
	})

	t.Run("nonIntegerAlpha", func(t *testing.T) {
		// in=7,k=2,out=3 → α=2.5; samples (D,H,W)=(0.2,0.9,0.4) give
		// starts (0,2,5) per axis — pinned against torch rs=[0.2,0.9,0.4]
		// (samples order [D,H,W]).
		x, _ := New(arangeF64(343), 1, 1, 7, 7, 7)
		rs, _ := New([]float64{0.2, 0.9, 0.4}, 1, 1, 3)
		y, ind, err := FractionalMaxPool3dWithIndices(x, []int{2, 2, 2}, []int{3, 3, 3}, rs)
		if err != nil {
			t.Fatal(err)
		}
		want := []int64{57, 59, 62, 71, 73, 76, 92, 94, 97, 204, 206, 209, 218, 220, 223, 239, 241, 244, 302, 304, 307, 316, 318, 321, 337, 339, 342}
		wantF := []float64{57, 59, 62, 71, 73, 76, 92, 94, 97, 204, 206, 209, 218, 220, 223, 239, 241, 244, 302, 304, 307, 316, 318, 321, 337, 339, 342}
		if !approxF(y.Data(), wantF, 1e-12) {
			t.Fatalf("nonint out %v want %v", y.Data(), wantF)
		}
		if !slices.Equal(ind.Data(), want) {
			t.Fatalf("nonint ind %v want %v", ind.Data(), want)
		}
		// asymmetric output (4,3,3): torch pin with same rs
		ya, inda, err := FractionalMaxPool3dWithIndices(x, []int{2, 2, 2}, []int{4, 3, 3}, rs)
		if err != nil {
			t.Fatal(err)
		}
		wantA := []int64{57, 59, 62, 71, 73, 76, 92, 94, 97, 155, 157, 160, 169, 171, 174, 190, 192, 195, 204, 206, 209, 218, 220, 223, 239, 241, 244, 302, 304, 307, 316, 318, 321, 337, 339, 342}
		wantAF := []float64{57, 59, 62, 71, 73, 76, 92, 94, 97, 155, 157, 160, 169, 171, 174, 190, 192, 195, 204, 206, 209, 218, 220, 223, 239, 241, 244, 302, 304, 307, 316, 318, 321, 337, 339, 342}
		if !approxF(ya.Data(), wantAF, 1e-12) || !slices.Equal(inda.Data(), wantA) {
			t.Fatalf("asym out %v want %v", ya.Data(), wantAF)
		}
	})

	t.Run("nanWins", func(t *testing.T) {
		// torch: NaN in window wins the max (val > max || isnan(val))
		data := make([]float64, 125)
		for i := range data {
			data[i] = 1
		}
		data[0] = math.NaN()
		x, _ := New(data, 1, 1, 5, 5, 5)
		rs, _ := New([]float64{0, 0, 0}, 1, 1, 3)
		y, _, err := FractionalMaxPool3dWithIndices(x, []int{2, 2, 2}, []int{2, 2, 2}, rs)
		if err != nil {
			t.Fatal(err)
		}
		if !math.IsNaN(y.Data()[0]) {
			t.Fatalf("NaN window %v", y.Data()[0])
		}
	})

	t.Run("fd", func(t *testing.T) {
		rs, _ := New([]float64{0.2, 0.6, 0.3}, 1, 1, 3)
		data := make([]float64, 125)
		for i := range data {
			data[i] = math.Sin(float64(i)*0.7) * (1 + math.Cos(float64(i)))
		}
		a := fdLeaf64(data, 1, 1, 5, 5, 5)
		runFDAll(t, "fracPool3dFD", []*Tensor[float64]{a}, func(ls []*Tensor[float64]) (*Tensor[float64], error) {
			return FractionalMaxPool3d(ls[0], []int{2, 2, 2}, []int{3, 3, 3}, rs)
		})
	})

	t.Run("errors", func(t *testing.T) {
		x, _ := New(arangeF64(27), 1, 1, 3, 3, 3)
		if _, err := FractionalMaxPool3d(x, []int{2, 2, 2}, []int{3, 3, 3}, nil); err == nil {
			t.Fatal("output+kernel exceeding input must error")
		}
		if _, err := FractionalMaxPool3d(x, []int{2, 2}, []int{1, 1, 1}, nil); err == nil {
			t.Fatal("bad kernel arity must error")
		}
		if _, err := FractionalMaxPool3d(x, []int{1, 1, 1}, []int{0, 1, 1}, nil); err == nil {
			t.Fatal("zero output size must error")
		}
		bad, _ := New([]float64{1, 2, 3}, 3)
		if _, err := FractionalMaxPool3d(bad, []int{1, 1, 1}, []int{1, 1, 1}, nil); err == nil {
			t.Fatal("non-5D input must error")
		}
		good, _ := New(arangeF64(8), 1, 1, 2, 2, 2)
		badRS, _ := New([]float64{1, 2}, 1, 1, 2)
		if _, err := FractionalMaxPool3d(good, []int{1, 1, 1}, []int{1, 1, 1}, badRS); err == nil {
			t.Fatal("bad _random_samples shape must error")
		}
	})

	t.Run("seedReproducible", func(t *testing.T) {
		x, _ := New(arangeF64(343), 1, 1, 7, 7, 7)
		Seed(77)
		a, err := FractionalMaxPool3d(x, []int{2, 2, 2}, []int{3, 3, 3}, nil)
		if err != nil {
			t.Fatal(err)
		}
		Seed(77)
		b, _ := FractionalMaxPool3d(x, []int{2, 2, 2}, []int{3, 3, 3}, nil)
		if !slices.Equal(a.Data(), b.Data()) {
			t.Fatalf("same seed must reproduce")
		}
		Seed(78)
		c, _ := FractionalMaxPool3d(x, []int{2, 2, 2}, []int{3, 3, 3}, nil)
		if slices.Equal(a.Data(), c.Data()) {
			t.Fatalf("different seed gave identical output")
		}
	})

	t.Run("dualForm", func(t *testing.T) {
		x, _ := New(arangeF64(125), 1, 1, 5, 5, 5)
		rs, _ := New([]float64{0.2, 0.6, 0.3}, 1, 1, 3)
		yf, err := FractionalMaxPool3d(x, []int{2, 2, 2}, []int{3, 3, 3}, rs)
		if err != nil {
			t.Fatal(err)
		}
		ym, err := x.FractionalMaxPool3d([]int{2, 2, 2}, []int{3, 3, 3}, rs)
		if err != nil || !slices.Equal(yf.Data(), ym.Data()) {
			t.Fatalf("dual form mismatch err=%v", err)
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
