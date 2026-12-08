package gotorch

import (
	"math"
	"testing"
)

// High-dimensional upsampling: torch 2.12.1 pinned values (F.interpolate),
// index mapping, hand-computed seven/eight-point weights, and FD backward.
// 来源：/home/pana/.local/share/gotorch-pylibs/gotorch-py3 (torch 2.12.1)
// F.interpolate(mode=...) 钉值，具体命令见各子测试注释。

func TestUpsampleNearest3d(t *testing.T) {
	t.Run("pinned2to3", func(t *testing.T) {
		// torch: F.interpolate(arange(8).view(1,1,2,2,2), size=(3,3,3), mode='nearest')
		x, _ := New([]float64{0, 1, 2, 3, 4, 5, 6, 7}, 1, 1, 2, 2, 2)
		y, err := UpsampleNearest3d(x, 3, 3, 3)
		if err != nil {
			t.Fatal(err)
		}
		want := []float64{0, 0, 1, 0, 0, 1, 2, 2, 3, 0, 0, 1, 0, 0, 1, 2, 2, 3, 4, 4, 5, 4, 4, 5, 6, 6, 7}
		if !approxF64(y.Data(), want, 1e-12) {
			t.Fatalf("nearest3d %v want %v", y.Data(), want)
		}
	})
	t.Run("nonIntegerRank", func(t *testing.T) {
		// torch: F.interpolate(arange(12).view(1,1,3,2,2), size=(5,3,3), mode='nearest')
		x, _ := New([]float64{0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11}, 1, 1, 3, 2, 2)
		y, err := UpsampleNearest3d(x, 5, 3, 3)
		if err != nil {
			t.Fatal(err)
		}
		want := []float64{0, 0, 1, 0, 0, 1, 2, 2, 3, 0, 0, 1, 0, 0, 1, 2, 2, 3, 4, 4, 5, 4, 4, 5, 6, 6, 7, 4, 4, 5, 4, 4, 5, 6, 6, 7, 8, 8, 9, 8, 8, 9, 10, 10, 11}
		if !approxF64(y.Data(), want, 1e-12) {
			t.Fatalf("nearest3d noninteger %v", y.Data())
		}
	})
	t.Run("rankError", func(t *testing.T) {
		x, _ := New([]float64{1, 2, 3, 4}, 1, 1, 2, 2)
		if _, err := UpsampleNearest3d(x, 3, 3, 3); err == nil {
			t.Fatal("rank-4 input to UpsampleNearest3d must error")
		}
	})
	t.Run("fd", func(t *testing.T) {
		a := fdLeaf64([]float64{0.3, -1.1, 2.2, 0.8, 1.5, 0.6, -0.4, 1.2}, 1, 1, 2, 2, 2)
		runFD(t, "upsampleNearest3d", []*Tensor[float64]{a}, func(ls []*Tensor[float64]) (*Tensor[float64], error) {
			return UpsampleNearest3d(ls[0], 3, 3, 4)
		})
	})
}

func TestUpsampleNearestExact3d(t *testing.T) {
	// torch: F.interpolate(arange(8).view(1,1,2,2,2), size=(4,4,3), mode='nearest-exact')
	x, _ := New([]float64{0, 1, 2, 3, 4, 5, 6, 7}, 1, 1, 2, 2, 2)
	y, err := UpsampleNearestExact3d(x, 4, 4, 3)
	if err != nil {
		t.Fatal(err)
	}
	want := []float64{0, 1, 1, 0, 1, 1, 2, 3, 3, 2, 3, 3, 0, 1, 1, 0, 1, 1, 2, 3, 3, 2, 3, 3, 4, 5, 5, 4, 5, 5, 6, 7, 7, 6, 7, 7, 4, 5, 5, 4, 5, 5, 6, 7, 7, 6, 7, 7}
	if !approxF64(y.Data(), want, 1e-12) {
		t.Fatalf("nearestExact3d %v want %v", y.Data(), want)
	}
}

func TestUpsampleTrilinear(t *testing.T) {
	t.Run("handACTrue", func(t *testing.T) {
		// alignCorners=true, 2→3 per dim: scale=1/2, taps at src 0,½,1 —
		// the seven distinct weights: endpoints (1,0), edges (½,½), face
		// centers (½,½,¼,¼), body center (⅛×8). torch pin matches.
		x, _ := New([]float64{0, 1, 2, 3, 4, 5, 6, 7}, 1, 1, 2, 2, 2)
		y, err := UpsampleTrilinear(x, 3, 3, 3, true)
		if err != nil {
			t.Fatal(err)
		}
		want := []float64{0, 0.5, 1, 1, 1.5, 2, 2, 2.5, 3, 2, 2.5, 3, 3, 3.5, 4, 4, 4.5, 5, 4, 4.5, 5, 5, 5.5, 6, 6, 6.5, 7}
		if !approxF64(y.Data(), want, 1e-12) {
			t.Fatalf("trilinear ac=true %v want %v", y.Data(), want)
		}
	})
	t.Run("handWeights", func(t *testing.T) {
		// 七点权重手算一例（八点张量的独立权重）：x 值 0.3,-1.1,2.2,0.8 /
		// 1.5,0.6,-0.4,1.2，alignCorners=true 2→3。d=1,h=1,w=1 位置：三个
		// 方向各取 (½,½) → 8 tap 各 ⅛，输出 = 均值 0.6375（torch 钉值）。
		x, _ := New([]float64{0.3, -1.1, 2.2, 0.8, 1.5, 0.6, -0.4, 1.2}, 1, 1, 2, 2, 2)
		y, err := UpsampleTrilinear(x, 3, 3, 3, true)
		if err != nil {
			t.Fatal(err)
		}
		mean := (0.3 - 1.1 + 2.2 + 0.8 + 1.5 + 0.6 - 0.4 + 1.2) / 8
		if math.Abs(y.Data()[13]-mean) > 1e-12 { // flat index (1,1,1)
			t.Fatalf("body center %v want %v", y.Data()[13], mean)
		}
		// 边中点 (d=0,h=0,w=1)：w 方向 (½,½) → (x000+x001)/2 = (0.3-1.1)/2
		if math.Abs(y.Data()[1]-(-0.4)) > 1e-12 {
			t.Fatalf("edge midpoint %v want -0.4", y.Data()[1])
		}
		// d=2,h=0,w=0 复现 (x000+x100)/2 = (0.3+1.5)/2（torch 钉值 1.5）
		if math.Abs(y.Data()[18]-1.5) > 1e-12 {
			t.Fatalf("corner tap %v want 1.5", y.Data()[18])
		}
	})
	t.Run("pinnedACFalse", func(t *testing.T) {
		// torch: F.interpolate(arange(8).view(1,1,2,2,2), size=(4,4,4),
		// mode='trilinear', align_corners=False)
		x, _ := New([]float64{0, 1, 2, 3, 4, 5, 6, 7}, 1, 1, 2, 2, 2)
		y, err := UpsampleTrilinear(x, 4, 4, 4, false)
		if err != nil {
			t.Fatal(err)
		}
		want := []float64{0.0, 0.25, 0.75, 1.0, 0.5, 0.75, 1.25, 1.5, 1.5, 1.75, 2.25, 2.5, 2.0, 2.25, 2.75, 3.0, 1.0, 1.25, 1.75, 2.0, 1.5, 1.75, 2.25, 2.5, 2.5, 2.75, 3.25, 3.5, 3.0, 3.25, 3.75, 4.0, 3.0, 3.25, 3.75, 4.0, 3.5, 3.75, 4.25, 4.5, 4.5, 4.75, 5.25, 5.5, 5.0, 5.25, 5.75, 6.0, 4.0, 4.25, 4.75, 5.0, 4.5, 4.75, 5.25, 5.5, 5.5, 5.75, 6.25, 6.5, 6.0, 6.25, 6.75, 7.0}
		if !approxF64(y.Data(), want, 1e-9) {
			t.Fatalf("trilinear ac=false %v", y.Data())
		}
	})
	t.Run("pinnedACFalseNonCube", func(t *testing.T) {
		// torch: F.interpolate(arange(8).view(1,1,2,2,2), size=(3,4,5),
		// mode='trilinear', align_corners=False)
		x, _ := New([]float64{0, 1, 2, 3, 4, 5, 6, 7}, 1, 1, 2, 2, 2)
		y, err := UpsampleTrilinear(x, 3, 4, 5, false)
		if err != nil {
			t.Fatal(err)
		}
		want := []float64{0.0, 0.1, 0.5, 0.9, 1.0, 0.5, 0.6, 1.0, 1.4, 1.5, 1.5, 1.6, 2.0, 2.4, 2.5, 2.0, 2.1, 2.5, 2.9, 3.0, 2.0, 2.1, 2.5, 2.9, 3.0, 2.5, 2.6, 3.0, 3.4, 3.5, 3.5, 3.6, 4.0, 4.4, 4.5, 4.0, 4.1, 4.5, 4.9, 5.0, 4.0, 4.1, 4.5, 4.9, 5.0, 4.5, 4.6, 5.0, 5.4, 5.5, 5.5, 5.6, 6.0, 6.4, 6.5, 6.0, 6.1, 6.5, 6.9, 7.0}
		if !approxF64(y.Data(), want, 1e-9) {
			t.Fatalf("trilinear noncube %v", y.Data())
		}
	})
	t.Run("rankError", func(t *testing.T) {
		x, _ := New([]float64{1, 2, 3, 4}, 1, 1, 2, 2)
		if _, err := UpsampleTrilinear(x, 3, 3, 3, false); err == nil {
			t.Fatal("rank-4 input to UpsampleTrilinear must error")
		}
	})
	t.Run("fd", func(t *testing.T) {
		runFD(t, "upsampleTrilinearFD", []*Tensor[float64]{fdLeaf64([]float64{0.3, -1.1, 2.2, 0.8, 1.5, 0.6, -0.4, 1.2}, 1, 1, 2, 2, 2)},
			func(ls []*Tensor[float64]) (*Tensor[float64], error) {
				return UpsampleTrilinear(ls[0], 3, 3, 4, true)
			})
		runFD(t, "upsampleTrilinearFDHalf", []*Tensor[float64]{fdLeaf64([]float64{0.3, -1.1, 2.2, 0.8, 1.5, 0.6, -0.4, 1.2}, 1, 1, 2, 2, 2)},
			func(ls []*Tensor[float64]) (*Tensor[float64], error) {
				return UpsampleTrilinear(ls[0], 3, 4, 5, false)
			})
	})
}

func TestUpsampleLinear1d(t *testing.T) {
	t.Run("pinnedACTrue", func(t *testing.T) {
		// torch: F.interpolate([[[0.3,-1.1,2.2,0.8]]], size=6, mode='linear',
		// align_corners=True)
		x, _ := New([]float64{0.3, -1.1, 2.2, 0.8}, 1, 1, 4)
		y, err := UpsampleLinear1d(x, 6, true)
		if err != nil {
			t.Fatal(err)
		}
		want := []float64{0.3, -0.54, -0.44, 1.54, 1.64, 0.8}
		if !approxF64(y.Data(), want, 1e-12) {
			t.Fatalf("linear1d ac=true %v want %v", y.Data(), want)
		}
	})
	t.Run("pinnedACFalse", func(t *testing.T) {
		// torch: F.interpolate([[[0.3,-1.1,2.2,0.8]]], size=6, mode='linear',
		// align_corners=False)
		x, _ := New([]float64{0.3, -1.1, 2.2, 0.8}, 1, 1, 4)
		y, err := UpsampleLinear1d(x, 6, false)
		if err != nil {
			t.Fatal(err)
		}
		want := []float64{0.3, -0.4, -0.55, 1.65, 1.5, 0.8}
		if !approxF64(y.Data(), want, 1e-12) {
			t.Fatalf("linear1d ac=false %v want %v", y.Data(), want)
		}
	})
	t.Run("nearestPinned", func(t *testing.T) {
		// torch: F.interpolate(arange(4).view(1,1,4), size=6, mode='nearest')
		x, _ := New([]float64{0, 1, 2, 3}, 1, 1, 4)
		y, err := UpsampleNearest1d(x, 6)
		if err != nil {
			t.Fatal(err)
		}
		want := []float64{0, 0, 1, 2, 2, 3}
		if !approxF64(y.Data(), want, 1e-12) {
			t.Fatalf("nearest1d %v want %v", y.Data(), want)
		}
	})
	t.Run("nearestExactPinned", func(t *testing.T) {
		// torch: F.interpolate(arange(4).view(1,1,4), size=6, mode='nearest-exact')
		x, _ := New([]float64{0, 1, 2, 3}, 1, 1, 4)
		y, err := UpsampleNearestExact1d(x, 6)
		if err != nil {
			t.Fatal(err)
		}
		want := []float64{0, 1, 1, 2, 3, 3}
		if !approxF64(y.Data(), want, 1e-12) {
			t.Fatalf("nearestExact1d %v want %v", y.Data(), want)
		}
	})
	t.Run("rankError", func(t *testing.T) {
		x, _ := New([]float64{1, 2, 3, 4}, 1, 1, 2, 2)
		if _, err := UpsampleLinear1d(x, 6, true); err == nil {
			t.Fatal("rank-4 input to UpsampleLinear1d must error")
		}
	})
	t.Run("fd", func(t *testing.T) {
		runFD(t, "upsampleLinear1dFD", []*Tensor[float64]{fdLeaf64([]float64{0.3, -1.1, 2.2, 0.8, 1.5, 0.6}, 1, 2, 3)},
			func(ls []*Tensor[float64]) (*Tensor[float64], error) {
				return UpsampleLinear1d(ls[0], 5, true)
			})
		runFD(t, "upsampleNearest1dFD", []*Tensor[float64]{fdLeaf64([]float64{0.3, -1.1, 2.2, 0.8, 1.5, 0.6}, 1, 2, 3)},
			func(ls []*Tensor[float64]) (*Tensor[float64], error) {
				return UpsampleNearest1d(ls[0], 5)
			})
	})
}

func TestUpsampleNearestExact2d(t *testing.T) {
	// torch: F.interpolate(arange(12).view(1,1,3,4), size=(5,8), mode='nearest-exact')
	x, _ := New([]float64{0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11}, 1, 1, 3, 4)
	y, err := UpsampleNearestExact2d(x, 5, 8)
	if err != nil {
		t.Fatal(err)
	}
	want := []float64{0, 0, 1, 1, 2, 2, 3, 3, 0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6, 7, 7, 8, 8, 9, 9, 10, 10, 11, 11, 8, 8, 9, 9, 10, 10, 11, 11}
	if !approxF64(y.Data(), want, 1e-12) {
		t.Fatalf("nearestExact2d %v want %v", y.Data(), want)
	}
}
