package gotorch

import (
	"math"
	"testing"
)

// UpsampleBilinear2d alignCorners=true: torch 2.12.1 pinned values
// (F.interpolate mode='bilinear', align_corners=True), corner identity, and
// FD backward.
func TestUpsampleBilinear2dAlignCorners(t *testing.T) {
	t.Run("cornerIdentity", func(t *testing.T) {
		// 2×2 → 3×3: src=dst·(in−1)/(out−1) maps dst 0→0, 2→1 so the input
		// corners appear exactly at the output corners; center is the mean.
		x, _ := New([]float64{1, 2, 3, 4}, 1, 1, 2, 2)
		y, err := UpsampleBilinear2d(x, 3, 3, true)
		if err != nil {
			t.Fatal(err)
		}
		want := []float64{1, 1.5, 2, 2, 2.5, 3, 3, 3.5, 4}
		if !approxF(y.Data(), want, 1e-12) {
			t.Fatalf("alignCorners %v want %v", y.Data(), want)
		}
	})

	t.Run("identity", func(t *testing.T) {
		// same in/out with alignCorners=true is the identity (scale=1)
		x, _ := New([]float64{1, 2, 3, 4}, 1, 1, 2, 2)
		y, err := UpsampleBilinear2d(x, 2, 2, true)
		if err != nil {
			t.Fatal(err)
		}
		if !approxF(y.Data(), []float64{1, 2, 3, 4}, 1e-12) {
			t.Fatalf("identity %v", y.Data())
		}
	})

	t.Run("nonSquarePinned", func(t *testing.T) {
		// torch: F.interpolate(arange(6).view(1,1,2,3), size=(3,5),
		// mode='bilinear', align_corners=True)
		x, _ := New([]float64{0, 1, 2, 3, 4, 5}, 1, 1, 2, 3)
		y, err := UpsampleBilinear2d(x, 3, 5, true)
		if err != nil {
			t.Fatal(err)
		}
		want := []float64{0.0, 0.5, 1.0, 1.5, 2.0, 1.5, 2.0, 2.5, 3.0, 3.5, 3.0, 3.5, 4.0, 4.5, 5.0}
		if !approxF(y.Data(), want, 1e-12) {
			t.Fatalf("nonSquare %v want %v", y.Data(), want)
		}
	})

	t.Run("downsamplePinned", func(t *testing.T) {
		// torch: F.interpolate(arange(16).view(1,1,4,4), size=(2,2),
		// mode='bilinear', align_corners=True) → corner taps only
		x, _ := New([]float64{0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15}, 1, 1, 4, 4)
		y, err := UpsampleBilinear2d(x, 2, 2, true)
		if err != nil {
			t.Fatal(err)
		}
		if !approxF(y.Data(), []float64{0, 3, 12, 15}, 1e-12) {
			t.Fatalf("downsample %v want [0 3 12 15]", y.Data())
		}
	})

	t.Run("outOne", func(t *testing.T) {
		// out=1 maps src→0: reads the first row only (torch agrees:
		// [1, 1.5, 2] for 2×2 → (1,3))
		x, _ := New([]float64{1, 2, 3, 4}, 1, 1, 2, 2)
		y, err := UpsampleBilinear2d(x, 1, 3, true)
		if err != nil {
			t.Fatal(err)
		}
		if !approxF(y.Data(), []float64{1, 1.5, 2}, 1e-12) {
			t.Fatalf("outOne %v want [1 1.5 2]", y.Data())
		}
	})

	t.Run("falseVsTrueDiffer", func(t *testing.T) {
		// 2×2 → 4×4: alignCorners=true uses (in−1)/(out−1)=1/3 taps at
		// 0,⅓,⅔,1; false uses half-pixel mapping — the two must differ.
		x, _ := New([]float64{1, 2, 3, 4}, 1, 1, 2, 2)
		yt, _ := UpsampleBilinear2d(x, 4, 4, true)
		yf, _ := UpsampleBilinear2d(x, 4, 4, false)
		wantT := []float64{
			1, 4.0 / 3, 5.0 / 3, 2,
			5.0 / 3, 2, 7.0 / 3, 8.0 / 3,
			7.0 / 3, 8.0 / 3, 3, 10.0 / 3,
			3, 10.0 / 3, 11.0 / 3, 4,
		}
		if !approxF(yt.Data(), wantT, 1e-12) {
			t.Fatalf("true %v want %v", yt.Data(), wantT)
		}
		same := true
		for i := range yt.Data() {
			if math.Abs(yt.Data()[i]-yf.Data()[i]) > 1e-9 {
				same = false
			}
		}
		if same {
			t.Fatal("true and false outputs must differ for 2→4")
		}
	})

	t.Run("fd", func(t *testing.T) {
		// FD backward: torch pin for 2×2→3×3 with g=1..9 gives
		// [5.25, 8.25, 14.25, 17.25]; FD verifies the analytic form.
		runFD(t, "upsampleAlignFD", []*Tensor[float64]{fdLeaf64([]float64{0.3, -1.1, 2.2, 0.8}, 1, 1, 2, 2)},
			func(ls []*Tensor[float64]) (*Tensor[float64], error) {
				return UpsampleBilinear2d(ls[0], 3, 3, true)
			})
		runFD(t, "upsampleAlignFDNonSquare", []*Tensor[float64]{fdLeaf64([]float64{0.3, -1.1, 2.2, 0.8, 1.5, 0.6}, 1, 1, 2, 3)},
			func(ls []*Tensor[float64]) (*Tensor[float64], error) {
				return UpsampleBilinear2d(ls[0], 4, 5, true)
			})
	})
}
