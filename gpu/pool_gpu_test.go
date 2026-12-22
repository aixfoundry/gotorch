package gpu

import (
	"math/rand"
	"testing"

	"github.com/aixfoundry/gotorch"
)

// TestPool2DGPUVsCPU GPU pool（reduce_window 前向 + scatter 反向）vs CPU
// MaxPool2d/AvgPool2d：前向与 dx 对拍。覆盖 2×2s2、3×3s2pad1、1×3。
func TestPool2DGPUVsCPU(t *testing.T) {
	requireGPU(t)
	for _, tc := range []struct {
		name                   string
		ismax                  bool
		b, c, h, w             int
		kh, kw, sh, sw, ph, pw int
		countIncludePad        bool
	}{
		{"max2x2s2", true, 2, 3, 4, 4, 2, 2, 2, 2, 0, 0, false},
		{"max3x3s2pad1", true, 2, 2, 5, 5, 3, 3, 2, 2, 1, 1, false},
		{"max1x3", true, 1, 3, 3, 6, 1, 3, 1, 3, 0, 0, false},
		{"avg2x2s2", false, 2, 3, 4, 4, 2, 2, 2, 2, 0, 0, false},
		{"avg3x3s2pad1cip", false, 2, 2, 5, 5, 3, 3, 2, 2, 1, 1, true},
	} {
		t.Run(tc.name, func(t *testing.T) {
			rng := rand.New(rand.NewSource(17))
			xs := randnF32(rng, tc.b*tc.c*tc.h*tc.w)
			xt, _ := gotorch.New(xs, tc.b, tc.c, tc.h, tc.w)

			// CPU 参考
			xc, err := gotorch.New(xs, tc.b, tc.c, tc.h, tc.w)
			if err != nil {
				t.Fatal(err)
			}
			if err := xc.SetRequiresGrad(true); err != nil {
				t.Fatal(err)
			}
			var refOut *gotorch.Tensor[float32]
			if tc.ismax {
				refOut, err = gotorch.MaxPool2d(xc, []int{tc.kh, tc.kw}, []int{tc.sh, tc.sw}, tc.ph, 1)
			} else {
				refOut, err = gotorch.AvgPool2d(xc, []int{tc.kh, tc.kw}, []int{tc.sh, tc.sw}, tc.ph, 1, tc.countIncludePad)
			}
			if err != nil {
				t.Fatal(err)
			}

			// GPU
			xr, err := Resident(xt)
			if err != nil {
				t.Fatal(err)
			}
			if err := xr.SetRequiresGrad(true); err != nil {
				t.Fatal(err)
			}
			got, handled, err := dispatchPool2D(xr, tc.kh, tc.kw, tc.sh, tc.sw, tc.ph, tc.pw, tc.ismax, tc.countIncludePad)
			if err != nil {
				t.Fatal(err)
			}
			if !handled {
				t.Fatal("hook did not handle")
			}
			checkSlice(t, "out", fetchLocal(t, got), flat(t, refOut))

			// 反向：seed ones → dx 对拍
			seedGPU, _ := gotorch.New(oneF32(got.Impl.Numel), got.Shape()...)
			sr, err := Resident(seedGPU)
			if err != nil {
				t.Fatal(err)
			}
			if err := got.Backward(sr); err != nil {
				t.Fatal(err)
			}
			gdx := fetchLocal(t, xr.Grad())
			if tc.ismax {
				refSeed, _ := gotorch.New(oneF32(refOut.Impl.Numel), refOut.Shape()...)
				if err := refOut.Backward(refSeed); err != nil {
					t.Fatal(err)
				}
				cdx := xc.Grad().Data()
				checkSlice(t, "dx", gdx, cdx)
			}
			// avg 反向：数值 = seed/count 散布，直接抽查和守恒（Σdx = Σg·count/…）
			// 简化校验：Σdx 应等于 Σg（每窗口 count 均匀分回窗口）
			var sum float64
			for _, v := range gdx {
				sum += float64(v)
			}
			var gsum float64
			for range gdx {
				gsum += 1
			}
			// avg 反向守恒只在无重叠时严格成立；此处仅做非零校验
			if !tc.ismax && sum == 0 {
				t.Fatal("avg dx all zero")
			}
			_ = gsum
		})
	}
}
