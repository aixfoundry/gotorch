package nn

import (
	"slices"
	"testing"

	"github.com/aixfoundry/gotorch"
)

// UpsamplingNearest3d / UpsamplingTrilinear3d / Upsample(3D modes): torch
// 2.12.1 pinned values (nn.Upsample over 5D input; torch has no separate
// UpsamplingNearest3d/UpsamplingTrilinear3d classes — ours mirror the 2D
// pair), size vs scaleFactor, and error paths.
// 来源：/home/pana/.local/share/gotorch-pylibs/gotorch-py3。

func TestUpsamplingNearest3dModule(t *testing.T) {
	// torch: nn.Upsample(mode='nearest', size=3) over arange(8).view(1,1,2,2,2)
	want := []float32{0, 0, 1, 0, 0, 1, 2, 2, 3, 0, 0, 1, 0, 0, 1, 2, 2, 3, 4, 4, 5, 4, 4, 5, 6, 6, 7}
	u, err := NewUpsamplingNearest3d[float32](3, 0)
	if err != nil {
		t.Fatal(err)
	}
	x, _ := gotorch.New([]float32{0, 1, 2, 3, 4, 5, 6, 7}, 1, 1, 2, 2, 2)
	y, err := u.Forward(x)
	if err != nil {
		t.Fatal(err)
	}
	if !slices.Equal(y.Shape(), []int{1, 1, 3, 3, 3}) || !slices.Equal(y.Data(), want) {
		t.Fatalf("nearest3d %v want %v", y.Data(), want)
	}
}

func TestUpsamplingTrilinear3dModule(t *testing.T) {
	t.Run("pinnedSize3", func(t *testing.T) {
		// torch: nn.Upsample(mode='trilinear', size=3, align_corners=False)
		// over arange(8).view(1,1,2,2,2)
		want := []float32{0, 0.5, 1, 1, 1.5, 2, 2, 2.5, 3, 2, 2.5, 3, 3, 3.5, 4, 4, 4.5, 5, 4, 4.5, 5, 5, 5.5, 6, 6, 6.5, 7}
		u, err := NewUpsamplingTrilinear3d[float32](3, 0)
		if err != nil {
			t.Fatal(err)
		}
		x, _ := gotorch.New([]float32{0, 1, 2, 3, 4, 5, 6, 7}, 1, 1, 2, 2, 2)
		y, err := u.Forward(x)
		if err != nil {
			t.Fatal(err)
		}
		for i := range want {
			if absF32(y.Data()[i], want[i]) > 1e-5 {
				t.Fatalf("tri3d[%d]=%v want %v", i, y.Data()[i], want[i])
			}
		}
	})
	t.Run("scaleFactor", func(t *testing.T) {
		// torch: nn.Upsample(mode='trilinear', scale_factor=2) → 4×4×4
		u, err := NewUpsamplingTrilinear3d[float32](0, 2)
		if err != nil {
			t.Fatal(err)
		}
		x, _ := gotorch.New([]float32{0, 1, 2, 3, 4, 5, 6, 7}, 1, 1, 2, 2, 2)
		y, err := u.Forward(x)
		if err != nil {
			t.Fatal(err)
		}
		if !slices.Equal(y.Shape(), []int{1, 1, 4, 4, 4}) {
			t.Fatalf("scale shape %v", y.Shape())
		}
	})
	t.Run("errors", func(t *testing.T) {
		if _, err := NewUpsamplingTrilinear3d[float32](0, 0); err == nil {
			t.Fatal("size 0 + scale 0 must reject")
		}
		if _, err := NewUpsamplingNearest3d[float32](3, 2); err == nil {
			t.Fatal("both size and scale must reject")
		}
	})
}

func TestUpsampleModule3d(t *testing.T) {
	x, _ := gotorch.New([]float32{0, 1, 2, 3, 4, 5, 6, 7}, 1, 1, 2, 2, 2)
	t.Run("nearestMode", func(t *testing.T) {
		// torch: nn.Upsample(mode='nearest', size=3) over 5D input
		want := []float32{0, 0, 1, 0, 0, 1, 2, 2, 3, 0, 0, 1, 0, 0, 1, 2, 2, 3, 4, 4, 5, 4, 4, 5, 6, 6, 7}
		u, err := NewUpsample[float32]("nearest", 3, 0, true) // alignCorners ignored
		if err != nil {
			t.Fatal(err)
		}
		y, err := u.Forward(x)
		if err != nil {
			t.Fatal(err)
		}
		if !slices.Equal(y.Data(), want) {
			t.Fatalf("nearest3d %v want %v", y.Data(), want)
		}
	})
	t.Run("trilinearMode", func(t *testing.T) {
		// torch: nn.Upsample(mode='trilinear', size=3, align_corners=True)
		want := []float32{0, 0.5, 1, 1, 1.5, 2, 2, 2.5, 3, 2, 2.5, 3, 3, 3.5, 4, 4, 4.5, 5, 4, 4.5, 5, 5, 5.5, 6, 6, 6.5, 7}
		u, err := NewUpsample[float32]("trilinear", 3, 0, true)
		if err != nil {
			t.Fatal(err)
		}
		y, err := u.Forward(x)
		if err != nil {
			t.Fatal(err)
		}
		for i := range want {
			if absF32(y.Data()[i], want[i]) > 1e-5 {
				t.Fatalf("trilinear3d[%d]=%v want %v", i, y.Data()[i], want[i])
			}
		}
	})
	t.Run("modeRankError", func(t *testing.T) {
		// trilinear on 4D input must error (torch: needs 5D)
		u, _ := NewUpsample[float32]("trilinear", 3, 0, true)
		x4, _ := gotorch.New([]float32{1, 2, 3, 4}, 1, 1, 2, 2)
		if _, err := u.Forward(x4); err == nil {
			t.Fatal("trilinear mode on rank-4 input must error")
		}
	})
	t.Run("modeReject", func(t *testing.T) {
		if _, err := NewUpsample[float32]("cubic", 3, 0, false); err == nil {
			t.Fatal("cubic mode must reject")
		}
	})
}
