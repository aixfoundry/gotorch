package gotorch

import (
	"slices"
	"testing"
)

func TestUpsampleNearestBackwardPins(t *testing.T) {
	t.Run("n1d", func(t *testing.T) {
		self, _ := New([]float64{0, 1, 2, 3, 4, 5}, 1, 2, 3)
		grad := seedFrom(t, []float64{0, 1.0 / 12, 2.0 / 12, 3.0 / 12, 4.0 / 12, 5.0 / 12, 6.0 / 12, 7.0 / 12, 8.0 / 12, 9.0 / 12, 10.0 / 12, 11.0 / 12}, 1, 2, 6)
		got, err := UpsampleNearest1dBackward(grad, self, []int{6}, nil)
		if err != nil {
			t.Fatal(err)
		}
		// torch: aten::upsample_nearest1d_backward
		approxPool(t, "un1d", got, []float64{
			0.083333333, 0.416666667, 0.75,
			1.083333333, 1.416666667, 1.75,
		})
	})
	t.Run("n2d", func(t *testing.T) {
		self, _ := New([]float64{0, 1, 2, 3, 4, 5}, 1, 1, 2, 3)
		grad := seedFrom(t, func() []float64 {
			d := make([]float64, 24)
			for i := range d {
				d[i] = float64(i) / 24
			}
			return d
		}(), 1, 1, 4, 6)
		got, err := UpsampleNearest2dBackward(grad, self, []int{4, 6}, nil, nil)
		if err != nil {
			t.Fatal(err)
		}
		// torch: aten::upsample_nearest2d_backward
		approxPool(t, "un2d", got, []float64{
			0.583333333, 0.916666667, 1.25,
			2.583333333, 2.916666667, 3.25,
		})
	})
	t.Run("n3d", func(t *testing.T) {
		self, _ := New([]float64{0, 1, 2, 3, 4, 5, 6, 7}, 1, 1, 2, 2, 2)
		grad := seedFrom(t, func() []float64 {
			d := make([]float64, 16)
			for i := range d {
				d[i] = float64(i) / 16
			}
			return d
		}(), 1, 1, 2, 2, 4)
		got, err := UpsampleNearest3dBackward(grad, self, []int{2, 2, 4}, nil, nil, nil)
		if err != nil {
			t.Fatal(err)
		}
		// torch: aten::upsample_nearest3d_backward
		approxPool(t, "un3d", got, []float64{
			0.0625, 0.3125, 0.5625, 0.8125,
			1.0625, 1.3125, 1.5625, 1.8125,
		})
	})
	t.Run("exactNonInteger", func(t *testing.T) {
		// 非整数倍 nearest vs exact 索引分化（探针钉 exact 索引）：
		// torch F.interpolate nearest / nearest-exact 3x4 → 5x7 backward
		self, _ := New([]float64{0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11}, 1, 1, 3, 4)
		grad := seedFrom(t, func() []float64 {
			d := make([]float64, 35)
			for i := range d {
				d[i] = float64(i) / 35
			}
			return d
		}(), 1, 1, 5, 7)
		gn, err := UpsampleNearest2dBackward(grad, self, []int{5, 7}, nil, nil)
		if err != nil {
			t.Fatal(err)
		}
		approxPool(t, "nearest57", gn, []float64{
			0.457142857, 0.685714286, 0.914285714, 0.542857143,
			2.057142857, 2.285714286, 2.514285714, 1.342857143,
			1.628571429, 1.742857143, 1.857142857, 0.971428571,
		})
		ge, err := UpsampleNearestExact2dBackward(grad, self, []int{5, 7}, nil, nil)
		if err != nil {
			t.Fatal(err)
		}
		approxPool(t, "exact57", ge, []float64{
			0.457142857, 0.314285714, 0.8, 1.028571429,
			0.828571429, 0.457142857, 1.0, 1.114285714,
			2.857142857, 1.514285714, 3.2, 3.428571429,
		})
	})
	t.Run("exact1d", func(t *testing.T) {
		// torch: F.interpolate nearest-exact 1d 4→6 backward
		self, _ := New([]float64{0, 1, 2, 3}, 1, 1, 4)
		grad := seedFrom(t, []float64{0, 1.0 / 6, 2.0 / 6, 3.0 / 6, 4.0 / 6, 5.0 / 6}, 1, 1, 6)
		got, err := UpsampleNearestExact1dBackward(grad, self, []int{6}, nil)
		if err != nil {
			t.Fatal(err)
		}
		approxPool(t, "e1d46", got, []float64{0, 0.5, 0.5, 1.5})
	})
	t.Run("sameCoreAsGraph", func(t *testing.T) {
		x, _ := New([]float64{0, 1, 2, 3, 4, 5}, 1, 1, 2, 3)
		if err := x.SetRequiresGrad(true); err != nil {
			t.Fatal(err)
		}
		y, err := x.UpsampleNearest2d(4, 6)
		if err != nil {
			t.Fatal(err)
		}
		grad := seedFrom(t, func() []float64 {
			d := make([]float64, 24)
			for i := range d {
				d[i] = float64(i) / 24
			}
			return d
		}(), 1, 1, 4, 6)
		if err := y.Backward(grad); err != nil {
			t.Fatal(err)
		}
		got, err := UpsampleNearest2dBackward(grad, x, []int{4, 6}, nil, nil)
		if err != nil {
			t.Fatal(err)
		}
		if !slices.Equal(x.Grad().Data(), got.Data()) {
			t.Fatalf("same-core mismatch")
		}
	})
}

func TestUpsampleAABackwardPins(t *testing.T) {
	t.Run("bilAAUp", func(t *testing.T) {
		// torch: F.interpolate(x, (3,4), bilinear, antialias=True).backward(g)
		self, _ := New([]float64{0, 1, 2, 3, 4, 5}, 1, 1, 2, 3)
		grad := seedFrom(t, func() []float64 {
			d := make([]float64, 12)
			for i := range d {
				d[i] = float64(i) / 8
			}
			return d
		}(), 1, 1, 3, 4)
		got, err := UpsampleBilinear2dAABackward(grad, self, []int{3, 4}, false, nil, nil)
		if err != nil {
			t.Fatal(err)
		}
		approxPool(t, "aa_bil_up", got, []float64{0.4140625, 0.6640625, 1.046875, 1.7890625, 1.9140625, 2.421875})
	})
	t.Run("bilAADown", func(t *testing.T) {
		// torch: F.interpolate(x, (2,3), bilinear, antialias=True).backward(g)
		self, _ := New([]float64{0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11}, 1, 1, 3, 4)
		grad := seedFrom(t, []float64{0, 0.125, 0.25, 0.375, 0.5, 0.625}, 1, 1, 2, 3)
		got, err := UpsampleBilinear2dAABackward(grad, self, []int{2, 3}, false, nil, nil)
		if err != nil {
			t.Fatal(err)
		}
		approxPool(t, "aa_bil_down", got, []float64{
			0, 0.0390625, 0.0859375, 0.109375,
			0.0984375, 0.159375, 0.215625, 0.2296875,
			0.1640625, 0.2265625, 0.2734375, 0.2734375,
		})
	})
	t.Run("bicAAUp", func(t *testing.T) {
		// torch: F.interpolate(x, (3,4), bicubic, antialias=True).backward(g)
		// keys cubic a=-0.5, per-axis normalized ATen window tables
		self, _ := New([]float64{0, 1, 2, 3, 4, 5}, 1, 1, 2, 3)
		grad := seedFrom(t, func() []float64 {
			d := make([]float64, 12)
			for i := range d {
				d[i] = float64(i) / 8
			}
			return d
		}(), 1, 1, 3, 4)
		got, err := UpsampleBicubic2dAABackward(grad, self, []int{3, 4}, false, nil, nil)
		if err != nil {
			t.Fatal(err)
		}
		approxPool(t, "aa_bic_up", got, []float64{
			0.293339274, 0.600140782, 0.968362049,
			1.826997420, 2.059140280, 2.502020195,
		})
	})
	t.Run("interArea", func(t *testing.T) {
		// torch: F.interpolate(x, (2,3), mode="area").backward — == adaptive avg pool backward
		self, _ := New([]float64{0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11}, 1, 1, 3, 4)
		grad := seedFrom(t, []float64{0, 0.125, 0.25, 0.375, 0.5, 0.625}, 1, 1, 2, 3)
		got, err := UpsampleInterArea2dBackward(grad, self, 2, 3)
		if err != nil {
			t.Fatal(err)
		}
		approxPool(t, "interarea", got, []float64{
			0, 0.03125, 0.09375, 0.0625,
			0.09375, 0.25, 0.375, 0.21875,
			0.09375, 0.21875, 0.28125, 0.15625,
		})
	})
	t.Run("sameCoreBilAA", func(t *testing.T) {
		// .grad_input 同核：UpsampleBilinear2dAA 图 Backward 与公式算子一致
		x, _ := New([]float64{0, 1, 2, 3, 4, 5}, 1, 1, 2, 3)
		if err := x.SetRequiresGrad(true); err != nil {
			t.Fatal(err)
		}
		y, err := x.UpsampleBilinear2dAA(3, 4, false)
		if err != nil {
			t.Fatal(err)
		}
		grad := seedFrom(t, func() []float64 {
			d := make([]float64, 12)
			for i := range d {
				d[i] = float64(i) / 8
			}
			return d
		}(), 1, 1, 3, 4)
		if err := y.Backward(grad); err != nil {
			t.Fatal(err)
		}
		got, err := UpsampleBilinear2dAABackward(grad, x, []int{3, 4}, false, nil, nil)
		if err != nil {
			t.Fatal(err)
		}
		if !approxF64(x.Grad().Data(), got.Data(), 1e-12) {
			t.Fatalf("same-core mismatch: graph %v vs formula %v", x.Grad().Data(), got.Data())
		}
	})
}

func TestGridSamplerBackwardPins(t *testing.T) {
	t.Run("gs2", func(t *testing.T) {
		// torch: aten::grid_sampler_2d_backward(g, x, grid, 0, {0,1,2}, ac, [T,T])
		self, _ := New([]float64{1, 2, 3, 4, 5, 6, 7, 8, 9}, 1, 1, 3, 3)
		grid, _ := New([]float64{
			-0.8, -0.6, 0.4, 0.5,
			0.9, -0.2, 0.2, 0.8,
		}, 1, 2, 2, 2)
		grad := seedFrom(t, []float64{1, 2, 3, 4}, 1, 1, 2, 2)
		cases := []struct {
			pm int
			ac bool
			gx []float64
			gg []float64
		}{
			{0, false,
				[]float64{0.72, 0, 0.585, 0.08, 0.2, 1.665, 0, 2.84, 1.86},
				[]float64{1.95, 3.6, 3.0, 9.0, -22.95, 8.775, 4.8, -49.8}},
			{0, true,
				[]float64{0.48, 0.18, 0.54, 0.32, 1.56, 2.72, 0, 3.16, 1.04},
				[]float64{1.0, 3.0, 2.0, 6.0, 3.0, 9.0, 4.0, 12.0}},
			{1, false,
				[]float64{0.9, 0, 0.9, 0.1, 0.2, 2.4, 0, 3.4, 2.1},
				[]float64{0, 4.5, 3.0, 9.0, 0, 13.5, 6.0, 0}},
			{1, true,
				[]float64{0.48, 0.18, 0.54, 0.32, 1.56, 2.72, 0, 3.16, 1.04},
				[]float64{1.0, 3.0, 2.0, 6.0, 3.0, 9.0, 4.0, 12.0}},
			{2, false,
				[]float64{0.9, 0, 0.9, 0.1, 0.2, 2.4, 0, 3.4, 2.1},
				[]float64{0, 4.5, 3.0, 9.0, 0, 13.5, 6.0, 0}},
			{2, true,
				[]float64{0.48, 0.18, 0.54, 0.32, 1.56, 2.72, 0, 3.16, 1.04},
				[]float64{1.0, 3.0, 2.0, 6.0, 3.0, 9.0, 4.0, 12.0}},
		}
		for _, c := range cases {
			gx, gg, err := GridSampler2dBackward(grad, self, grid, 0, c.pm, c.ac, [2]bool{true, true})
			if err != nil {
				t.Fatal(err)
			}
			approxPool(t, "gs2_gx", gx, c.gx)
			approxPool(t, "gs2_gg", gg, c.gg)
		}
	})
	t.Run("gs2Mask", func(t *testing.T) {
		// torch: output_mask [False, True] → gx None
		self, _ := New([]float64{1, 2, 3, 4, 5, 6, 7, 8, 9}, 1, 1, 3, 3)
		grid, _ := New([]float64{-0.8, -0.6, 0.4, 0.5, 0.9, -0.2, 0.2, 0.8}, 1, 2, 2, 2)
		grad := seedFrom(t, []float64{1, 2, 3, 4}, 1, 1, 2, 2)
		gx, gg, err := GridSampler2dBackward(grad, self, grid, 0, 0, false, [2]bool{false, true})
		if err != nil {
			t.Fatal(err)
		}
		if gx != nil {
			t.Fatal("masked gx must be nil")
		}
		approxPool(t, "gs2_mask_gg", gg, []float64{1.95, 3.6, 3.0, 9.0, -22.95, 8.775, 4.8, -49.8})
	})
	t.Run("gs3", func(t *testing.T) {
		// torch: aten::grid_sampler_3d_backward(1, x, grid, 0, pm, ac, [T,T])
		self, _ := New([]float64{1, 2, 3, 4, 5, 6, 7, 8}, 1, 1, 2, 2, 2)
		grid, _ := New([]float64{0.5, -0.3, 0.2}, 1, 1, 1, 1, 3)
		grad := seedFrom(t, []float64{1}, 1, 1, 1, 1, 1)
		cases := []struct {
			pm int
			ac bool
			gx []float64
			gg []float64
		}{
			{0, false, []float64{0, 0.24, 0, 0.06, 0, 0.56, 0, 0.14}, []float64{-5.2, 2.0, 4.0}},
			{0, true, []float64{0.065, 0.195, 0.035, 0.105, 0.0975, 0.2925, 0.0525, 0.1575}, []float64{0.5, 1.0, 2.0}},
			{1, false, []float64{0, 0.24, 0, 0.06, 0, 0.56, 0, 0.14}, []float64{0, 2.0, 4.0}},
			{2, false, []float64{0, 0.24, 0, 0.06, 0, 0.56, 0, 0.14}, []float64{0, 2.0, 4.0}},
		}
		for _, c := range cases {
			gx, gg, err := GridSampler3dBackward(grad, self, grid, 0, c.pm, c.ac, [2]bool{true, true})
			if err != nil {
				t.Fatal(err)
			}
			approxPool(t, "gs3_gx", gx, c.gx)
			approxPool(t, "gs3_gg", gg, c.gg)
		}
	})
}

// ---------------------------------------------------------------------------
// 二、线性插值上采样 backward
// ---------------------------------------------------------------------------

// TestUpsampleLinearFamilyBackwardPins：torch aten upsample_*_backward 钉值
// （非 AA；AA 版在 backward_pool_test.go）。
func TestUpsampleLinearFamilyBackwardPins(t *testing.T) {
	t.Run("linear1d", func(t *testing.T) {
		self := f64leaf(t, []float64{1, 2, 4}, 1, 1, 3)
		grad := f64leaf(t, []float64{1.0, -2.0, 3.0, 0.25, -1.0, 0.5, -0.5, 2.0}, 1, 1, 8)
		o, err := UpsampleLinear1dBackward(grad, self, []int{8}, false, nil)
		if err != nil {
			t.Fatal(err)
		}
		// torch: aten::upsample_linear1d_backward align_corners=False
		bfCheck(t, "ul1d acF", o.Data(), []float64{0.859375, 0.765625, 1.625})
		g5 := f64leaf(t, []float64{1.0, -2.0, 3.0, 0.25, -1.0}, 1, 1, 5)
		o, _ = UpsampleLinear1dBackward(g5, self, []int{5}, true, nil)
		bfCheck(t, "ul1d acT", o.Data(), []float64{0.0, 2.125, -0.875})
		gS := f64leaf(t, []float64{1.0, -2.0, 3.0, 0.25, -1.0, 0.5, -0.5, 2.0}, 1, 1, 8)
		o, _ = UpsampleLinear1dBackward(gS, f64leaf(t, []float64{1, 2, 3, 4}, 1, 1, 4), nil, false, []float64{2.0})
		// torch: F.interpolate(scale_factor=2, linear) autograd
		bfCheck(t, "ul1d scales", o.Data(), []float64{0.25, 1.6875, -0.4375, 1.75})
	})
	t.Run("bilinear2d", func(t *testing.T) {
		self := f64leaf(t, iotaRange(30), 1, 1, 5, 6)
		grad := f64leaf(t, iotaRange(12), 1, 1, 3, 4)
		o, err := UpsampleBilinear2dBackward(grad, self, []int{3, 4}, true, nil, nil)
		if err != nil {
			t.Fatal(err)
		}
		// torch: aten::upsample_bilinear2d_backward align_corners=True 5x6→3x4
		bfCheck(t, "ub2d acT", o.Data(), []float64{
			0.0, 0.33333333333333326, 0.6666666666666667, 1.333333333333333,
			0.666666666666667, 3.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
			4.0, 1.6666666666666663, 3.333333333333334, 3.999999999999999,
			2.000000000000001, 7.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
			8.0, 2.999999999999999, 6.000000000000001, 6.666666666666665,
			3.333333333333335, 11.0,
		})
		self2 := f64leaf(t, []float64{1, 2, 3, 4}, 1, 1, 2, 2)
		grad2 := f64leaf(t, iotaRange(30), 1, 1, 5, 6)
		o, _ = UpsampleBilinear2dBackward(grad2, self2, []int{5, 6}, false, nil, nil)
		// torch: 2x2→5x6 align_corners=False
		bfCheck(t, "ub2d acF", o.Data(), []float64{47.933333333333316, 68.76666666666665, 148.73333333333332, 169.5666666666667})
	})
	t.Run("trilinear3d", func(t *testing.T) {
		self := f64leaf(t, []float64{1, 2, 3, 4}, 1, 1, 1, 2, 2)
		grad := f64leaf(t, iotaRange(40), 1, 1, 2, 4, 5)
		o, err := UpsampleTrilinear3dBackward(grad, self, []int{2, 4, 5}, false, nil, nil, nil)
		if err != nil {
			t.Fatal(err)
		}
		// torch: aten::upsample_trilinear3d_backward 1x1x2x2→2x4x5
		bfCheck(t, "ut3d", o.Data(), []float64{140.05, 162.45, 227.54999999999998, 249.95})
	})
	t.Run("bicubic2d", func(t *testing.T) {
		self := f64leaf(t, iotaRange(30), 1, 1, 5, 6)
		grad := f64leaf(t, iotaRange(48), 1, 1, 6, 8)
		o, err := UpsampleBicubic2dBackward(grad, self, []int{6, 8}, false, nil, nil)
		if err != nil {
			t.Fatal(err)
		}
		// torch: aten::upsample_bicubic2d_backward 5x6→6x8 a=-0.75
		bfCheck(t, "ubc2d", o.Data(), []float64{
			0.9588758680555639, 3.2002427842882044, 5.336314731174056, 7.477618747287341,
			9.73577287462024, 11.75645277235245, 16.29952437789352, 18.806073224103013,
			20.793824937608516, 22.934098985460075, 25.338459721318, 27.091907642505795,
			31.601571542245367, 34.34802020037614, 36.16408906159576, 38.27964387116608,
			40.804960462782105, 42.269307454427064, 47.64211697048608, 50.69264729817706,
			52.37947308575662, 54.519747133608185, 57.22503379539204, 58.43450023509834,
			63.01353624131943, 66.33192274305554, 67.872196621365, 70.01350063747829,
			72.86745283338757, 73.8111131456163,
		})
	})
	t.Run("errPath", func(t *testing.T) {
		self := f64leaf(t, []float64{1, 2, 3, 4, 5, 6}, 1, 2, 3)
		grad := f64leaf(t, iotaRange(6), 1, 2, 3)
		if _, err := UpsampleLinear1dBackward(grad, self, nil, false, nil); err == nil {
			t.Fatal("no output_size/scales should error")
		}
	})
}
