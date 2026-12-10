package gotorch

import (
	"math"
	"slices"
	"testing"
)

// TestAffineGrid: torch pins for grid values and θ gradients, both
// alignCorners states.
func TestAffineGrid(t *testing.T) {
	theta := []float64{0.5, 0, -0.2, 0, 0.5, 0.1}
	up := make([]float64, 24)
	for i := range up {
		up[i] = float64(i + 1)
	}

	t.Run("torchPinnedGrid", func(t *testing.T) {
		th, _ := New(append([]float64{}, theta...), 1, 2, 3)
		g, err := AffineGrid(th, []int{3, 4}, true)
		if err != nil {
			t.Fatal(err)
		}
		moreCheck(t, "grid", g.Data(), []float64{
			-0.7, -0.4, -0.3666666666666667, -0.4, -0.033333333333333326, -0.4, 0.3, -0.4,
			-0.7, 0.1, -0.3666666666666667, 0.1, -0.033333333333333326, 0.1, 0.3, 0.1,
			-0.7, 0.6, -0.3666666666666667, 0.6, -0.033333333333333326, 0.6, 0.3, 0.6}, 1e-9)
		// 半像素网格（ac=false）第一行 y=-2/3、x 从 -0.575 起。
		g2, err := AffineGrid(th, []int{3, 4}, false)
		if err != nil {
			t.Fatal(err)
		}
		if math.Abs(g2.Data()[0]-(-0.575)) > 1e-9 || math.Abs(g2.Data()[1]-(-0.2333333333333333)) > 1e-9 {
			t.Fatalf("acF grid %v %v", g2.Data()[0], g2.Data()[1])
		}
	})

	t.Run("torchPinnedThetaGrad", func(t *testing.T) {
		th := moreF64(t, theta, 1, 2, 3)
		g, err := AffineGrid(th, []int{3, 4}, true)
		if err != nil {
			t.Fatal(err)
		}
		gu, _ := New(up, 1, 3, 4, 2)
		if err := g.Backward(gu); err != nil {
			t.Fatal(err)
		}
		moreCheck(t, "gθ acT", th.Grad().Data(), []float64{20, 64, 144, 20, 64, 156}, 1e-9)
		th2 := moreF64(t, theta, 1, 2, 3)
		g2, err := AffineGrid(th2, []int{3, 4}, false)
		if err != nil {
			t.Fatal(err)
		}
		if err := g2.Backward(gu); err != nil {
			t.Fatal(err)
		}
		moreCheck(t, "gθ acF", th2.Grad().Data(), []float64{15, 42.666666666666664, 144, 15, 42.666666666666664, 156}, 1e-9)
	})

	t.Run("identityTheta", func(t *testing.T) {
		th, _ := New([]float64{1, 0, 0, 0, 1, 0}, 1, 2, 3)
		g, err := AffineGrid(th, []int{4, 4}, true)
		if err != nil {
			t.Fatal(err)
		}
		moreCheck(t, "corners", g.Data()[:8], []float64{
			-1, -1, -0.33333333333333337, -1, 0.33333333333333337, -1, 1, -1}, 1e-9)
	})

	t.Run("errorAndDualForm", func(t *testing.T) {
		bad, _ := New(make([]float64, 6), 1, 3, 2)
		if _, err := AffineGrid(bad, []int{3, 4}, true); err == nil {
			t.Fatal("theta rank should error")
		}
		th, _ := New(append([]float64{}, theta...), 1, 2, 3)
		yf, err := AffineGrid(th, []int{3, 4}, true)
		if err != nil {
			t.Fatal(err)
		}
		ym, err := th.AffineGrid([]int{3, 4}, true)
		if err != nil || !slices.Equal(yf.Data(), ym.Data()) {
			t.Fatalf("dual form mismatch err=%v", err)
		}
	})
}

// TestGridSample: torch pins for forward + both gradients across the three
// padding modes and both alignCorners states.
func TestGridSample(t *testing.T) {
	x := []float64{0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11}
	grid := []float64{-0.5, 0.5, 0.5, -0.5, 0.6, -0.7, -0.9, 0.8}
	up := []float64{1, 2, 3, 4, 5, 6, 7, 8}

	cases := []struct {
		pm        string
		ac        bool
		out       []float64
		gx, ggrid []float64
	}{
		{"zeros", true,
			[]float64{2.75, 2.25, 2.05, 2.8, 8.75, 8.25, 8.05, 8.8},
			[]float64{0.485, 1.935, 2.28, 3.615, 1.165, 0.52, 1.345, 5.335, 5.82, 8.355, 3.765, 1.38},
			[]float64{6, 9, 8, 12, 10, 15, 12, 18}},
		{"zeros", false,
			[]float64{3.25, 1.75, 1.52, 1.365, 9.25, 7.75, 6.32, 4.095},
			[]float64{0, 0.74, 3.66, 2.57, 0.25, 0, 0, 2.06, 9.54, 7.39, 1.25, 0},
			[]float64{9, -49.5, 12, 24, 12, 61, 88.2, -54.6}},
		{"border", true,
			[]float64{2.75, 2.25, 2.05, 2.8, 8.75, 8.25, 8.05, 8.8},
			[]float64{0.485, 1.935, 2.28, 3.615, 1.165, 0.52, 1.345, 5.335, 5.82, 8.355, 3.765, 1.38},
			[]float64{6, 9, 8, 12, 10, 15, 12, 18}},
		{"border", false,
			[]float64{3.25, 1.75, 1.9, 3, 9.25, 7.75, 7.9, 9},
			[]float64{0, 0.8, 4.2, 4.75, 0.25, 0, 0, 2.2, 10.8, 11.75, 1.25, 0},
			[]float64{9, 0, 12, 0, 15, 0, 0, 0}},
		{"reflection", true,
			[]float64{2.75, 2.25, 2.05, 2.8, 8.75, 8.25, 8.05, 8.8},
			[]float64{0.485, 1.935, 2.28, 3.615, 1.165, 0.52, 1.345, 5.335, 5.82, 8.355, 3.765, 1.38},
			[]float64{6, 9, 8, 12, 10, 15, 12, 18}},
		{"reflection", false,
			[]float64{3.25, 1.75, 1.9, 3, 9.25, 7.75, 7.9, 9},
			[]float64{0, 0.8, 4.2, 4.75, 0.25, 0, 0, 2.2, 10.8, 11.75, 1.25, 0},
			[]float64{9, 0, 12, 0, 15, 0, 0, 0}},
	}
	for _, tc := range cases {
		t.Run(tc.pm+"/ac", func(t *testing.T) {
			xt := moreF64(t, x, 1, 2, 2, 3)
			gt := moreF64(t, grid, 1, 2, 2, 2)
			y, err := GridSample(xt, gt, tc.pm, tc.ac)
			if err != nil {
				t.Fatal(err)
			}
			moreCheck(t, "fwd", y.Data(), tc.out, 1e-9)
			gu, _ := New(up, 1, 2, 2, 2)
			if err := y.Backward(gu); err != nil {
				t.Fatal(err)
			}
			moreCheck(t, "gx", xt.Grad().Data(), tc.gx, 1e-9)
			moreCheck(t, "ggrid", gt.Grad().Data(), tc.ggrid, 1e-9)
		})
	}

	t.Run("reflectionModel", func(t *testing.T) {
		// 反射探针：img [0,1,2,3]，torch pin（模型 = 中心平移折叠）。
		img, _ := New([]float64{0, 1, 2, 3}, 1, 1, 1, 4)
		for _, tc := range []struct {
			x    float64
			want float64
		}{
			{-3, 3}, {-1, 0}, {-0.5, 0.75}, {0, 1.5}, {0.5, 2.25}, {0.75, 2.625},
			{1, 3}, {1.2, 2.7}, {2, 1.5}, {3, 0},
		} {
			g, _ := New([]float64{tc.x, 0}, 1, 1, 1, 2)
			y, err := GridSample(img, g, "reflection", true)
			if err != nil {
				t.Fatal(err)
			}
			if math.Abs(y.Data()[0]-tc.want) > 1e-9 {
				t.Fatalf("refl(%v)=%v want %v", tc.x, y.Data()[0], tc.want)
			}
		}
	})

	t.Run("errorPaths", func(t *testing.T) {
		x4, _ := New(make([]float64, 12), 1, 2, 2, 3)
		g4, _ := New(make([]float64, 8), 1, 2, 2, 2)
		if _, err := GridSample(x4, g4, "bogus", true); err == nil {
			t.Fatal("bad padding mode should error")
		}
		g8, _ := New(make([]float64, 16), 2, 2, 2, 2)
		if _, err := GridSample(x4, g8, "zeros", true); err == nil {
			t.Fatal("batch mismatch should error")
		}
	})

	t.Run("dualForm", func(t *testing.T) {
		x4, _ := New(x, 1, 2, 2, 3)
		g4, _ := New(grid, 1, 2, 2, 2)
		yf, err := GridSample(x4, g4, "zeros", true)
		if err != nil {
			t.Fatal(err)
		}
		ym, err := x4.GridSample(g4, "zeros", true)
		if err != nil || !slices.Equal(yf.Data(), ym.Data()) {
			t.Fatalf("dual form mismatch err=%v", err)
		}
	})

	t.Run("finiteDifference", func(t *testing.T) {
		// 内部网格点上双向 FD（输入与网格都有梯度）。
		runFDAll(t, "grid_sample", []*Tensor[float64]{
			moreF64(t, x, 1, 2, 2, 3),
			moreF64(t, []float64{-0.5, 0.5, 0.5, -0.5, 0.4, -0.6, -0.8, 0.7}, 1, 2, 2, 2),
		}, func(ls []*Tensor[float64]) (*Tensor[float64], error) {
			return GridSample(ls[0], ls[1], "zeros", true)
		})
	})
}

// TestGridSampler3d: torch pins for forward + both gradients across the
// three padding modes and both alignCorners states (5-D trilinear, grid
// last dim ordered (d,h,w) — pinned via axis-only probes).
func TestGridSampler3d(t *testing.T) {
	x := []float64{0, 1, 2, 3, 4, 5, 6, 7}
	grid := []float64{-0.5, 0.5, 0.0, 0.6, -0.7, 0.0, 0.0, 0.0, 0.9, 0.0, 0.0, -1.2}
	cases := []struct {
		pm        string
		ac        bool
		out       []float64
		gx, ggrid []float64
	}{
		{"zeros", true,
			[]float64{3.75, 3.1, 5.3, 1.35},
			[]float64{0.41625, 0.60875, 0.53375, 0.39125, 0.41625, 0.60875, 0.53375, 0.39125},
			[]float64{0.5, 1.0, 2.0, 0.5, 1.0, 2.0, 0.5, 1.0, 2.0, 0.45, 0.9, 0.75}},
		{"zeros", false,
			[]float64{4.0, 2.16, 3.3, 0.45},
			[]float64{0.075, 0.435, 0.575, 0.075, 0.15, 0.51, 0.65, 0.15},
			[]float64{1.0, -4.0, 4.0, -2.4, 2.7, 2.88, 0.6, 1.2, -5.5, 0.3, 0.6, 1.5}},
		{"border", true,
			[]float64{3.75, 3.1, 5.3, 1.5},
			[]float64{0.44125, 0.63375, 0.55875, 0.41625, 0.41625, 0.60875, 0.53375, 0.39125},
			[]float64{0.5, 1.0, 2.0, 0.5, 1.0, 2.0, 0.5, 1.0, 2.0, 0.5, 1.0, 0.0}},
		{"border", false,
			[]float64{4.0, 3.0, 5.5, 1.5},
			[]float64{0.25, 0.75, 0.75, 0.25, 0.25, 0.75, 0.75, 0.25},
			[]float64{0.0, -0.0, 4.0, -0.0, 0.0, 4.0, 1.0, 2.0, -0.0, 1.0, 2.0, 0.0}},
		{"reflection", true,
			[]float64{3.75, 3.1, 5.3, 1.9},
			[]float64{0.41625, 0.60875, 0.53375, 0.39125, 0.44125, 0.63375, 0.55875, 0.41625},
			[]float64{0.5, 1.0, 2.0, 0.5, 1.0, 2.0, 0.5, 1.0, 2.0, 0.5, 1.0, -2.0}},
		{"reflection", false,
			[]float64{4.0, 3.0, 5.5, 1.5},
			[]float64{0.25, 0.75, 0.75, 0.25, 0.25, 0.75, 0.75, 0.25},
			[]float64{0.0, -0.0, 4.0, -0.0, 0.0, 4.0, 1.0, 2.0, -0.0, 1.0, 2.0, -0.0}},
	}
	for _, tc := range cases {
		t.Run(tc.pm+"/ac", func(t *testing.T) {
			xt := moreF64(t, x, 1, 1, 2, 2, 2)
			gt := moreF64(t, grid, 1, 1, 2, 2, 3)
			y, err := GridSampler3d(xt, gt, tc.pm, tc.ac)
			if err != nil {
				t.Fatal(err)
			}
			moreCheck(t, "fwd", y.Data(), tc.out, 1e-9)
			gu, _ := New([]float64{1, 1, 1, 1}, 1, 1, 1, 2, 2)
			if err := y.Backward(gu); err != nil {
				t.Fatal(err)
			}
			moreCheck(t, "gx", xt.Grad().Data(), tc.gx, 1e-9)
			moreCheck(t, "ggrid", gt.Grad().Data(), tc.ggrid, 1e-9)
		})
	}

	t.Run("axisOrderProbe", func(t *testing.T) {
		// torch pin: the first grid component drives W (value = w), the
		// third drives D (value = d); axis-only inputs at g=0.5, ac=true.
		wOnly := make([]float64, 8) // value = w
		for d := range 2 {
			for h := range 2 {
				wOnly[(d*2+h)*2+1] = 1
			}
		}
		dOnly := make([]float64, 8) // value = d (1 on the d=1 planes)
		copy(dOnly[4:], []float64{1, 1, 1, 1})
		oneCell := func(xv []float64, comps []float64) float64 {
			xt, _ := New(xv, 1, 1, 2, 2, 2)
			g, _ := New(comps, 1, 1, 1, 1, 3)
			y, err := GridSampler3d(xt, g, "zeros", true)
			if err != nil {
				t.Fatal(err)
			}
			return y.Data()[0]
		}
		if v := oneCell(wOnly, []float64{0.5, 0, 0}); math.Abs(v-0.75) > 1e-9 {
			t.Fatalf("w-axis via first comp %v want 0.75", v)
		}
		if v := oneCell(wOnly, []float64{0, 0, 0.5}); math.Abs(v-0.5) > 1e-9 {
			t.Fatalf("w-axis via third comp %v want 0.5 (must not vary)", v)
		}
		if v := oneCell(dOnly, []float64{0, 0, 0.5}); math.Abs(v-0.75) > 1e-9 {
			t.Fatalf("d-axis via third comp %v want 0.75", v)
		}
	})

	t.Run("reflectionFold", func(t *testing.T) {
		// torch pins: 2-size axis (img [0,1] = value w), g folds — model
		// identical to the pinned 4-D reflection (t=g·half+half, period
		// 2·span, ac=F re-centers −0.5).
		wOnly := make([]float64, 8)
		for d := range 2 {
			for h := range 2 {
				wOnly[(d*2+h)*2+1] = 1
			}
		}
		one := func(g float64, ac bool) float64 {
			xt, _ := New(wOnly, 1, 1, 2, 2, 2)
			gt, _ := New([]float64{g, 0, 0}, 1, 1, 1, 1, 3)
			y, err := GridSampler3d(xt, gt, "reflection", ac)
			if err != nil {
				t.Fatal(err)
			}
			return y.Data()[0]
		}
		// torch pins (W axis, sz=2): value=w weight.
		if v := one(-3, true); math.Abs(v-1.0) > 1e-9 {
			t.Fatalf("refl ac=T g=-3 → %v want 1", v)
		}
		if v := one(-1, true); math.Abs(v-0.0) > 1e-9 {
			t.Fatalf("refl ac=T g=-1 → %v want 0", v)
		}
		if v := one(1.5, true); math.Abs(v-0.75) > 1e-9 {
			t.Fatalf("refl ac=T g=1.5 → %v want 0.75", v)
		}
		if v := one(-3, false); math.Abs(v-1.0) > 1e-9 {
			t.Fatalf("refl ac=F g=-3 → %v want 1", v)
		}
		if v := one(0.5, false); math.Abs(v-1.0) > 1e-9 {
			t.Fatalf("refl ac=F g=0.5 → %v want 1", v)
		}
		if v := one(-0.5, false); math.Abs(v-0.0) > 1e-9 {
			t.Fatalf("refl ac=F g=-0.5 → %v want 0", v)
		}
	})

	t.Run("errorPaths", func(t *testing.T) {
		x5, _ := New(make([]float64, 8), 1, 1, 2, 2, 2)
		g5, _ := New(make([]float64, 12), 1, 1, 2, 2, 3)
		if _, err := GridSampler3d(x5, g5, "bogus", true); err == nil {
			t.Fatal("bad padding mode should error")
		}
		g6, _ := New(make([]float64, 48), 2, 2, 2, 2, 3)
		if _, err := GridSampler3d(x5, g6, "zeros", true); err == nil {
			t.Fatal("batch mismatch should error")
		}
		g4, _ := New(make([]float64, 8), 1, 2, 2, 2)
		if _, err := GridSampler3d(x5, g4, "zeros", true); err == nil {
			t.Fatal("4-D grid should error on 5-D input")
		}
	})

	t.Run("dualForm", func(t *testing.T) {
		x5, _ := New(x, 1, 1, 2, 2, 2)
		g5, err := New(grid, 1, 1, 2, 2, 3)
		if err != nil {
			t.Fatal(err)
		}
		yf, err := GridSampler3d(x5, g5, "zeros", true)
		if err != nil {
			t.Fatal(err)
		}
		ym, err := x5.GridSampler3d(g5, "zeros", true)
		if err != nil || !slices.Equal(yf.Data(), ym.Data()) {
			t.Fatalf("dual form mismatch err=%v", err)
		}
	})

	t.Run("finiteDifference", func(t *testing.T) {
		// interior grid points, both leaves (input & grid gradients).
		runFDAll(t, "grid_sampler3d", []*Tensor[float64]{
			moreF64(t, x, 1, 1, 2, 2, 2),
			moreF64(t, []float64{-0.4, 0.5, -0.3, 0.6, -0.7, 0.1, -0.1, 0.2, 0.8, 0.0, 0.0, -0.9}, 1, 1, 2, 2, 3),
		}, func(ls []*Tensor[float64]) (*Tensor[float64], error) {
			return GridSampler3d(ls[0], ls[1], "zeros", true)
		})
		runFDAll(t, "grid_sampler3d_reflection", []*Tensor[float64]{
			moreF64(t, x, 1, 1, 2, 2, 2),
			// interior points off the reflection fold kinks and off the
			// sz−1 clip boundary (0.5 on a 2-size axis lands exactly on
			// the boundary where the analytic grad is one-sided).
			moreF64(t, []float64{-0.4, 0.4, -0.3, 0.6, -0.7, 0.1, -0.1, 0.2, 0.8, 0.0, 0.0, -0.6}, 1, 1, 2, 2, 3),
		}, func(ls []*Tensor[float64]) (*Tensor[float64], error) {
			return GridSampler3d(ls[0], ls[1], "reflection", false)
		})
	})
}
