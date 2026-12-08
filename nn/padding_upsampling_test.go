package nn

import (
	"slices"
	"testing"

	"github.com/aixfoundry/gotorch"
)

// Padding and upsampling modules: forward values, pad→crop round trip
// (negative padding restores the input exactly), nested traversal prefixes,
// and the Sequential end-to-end already covered in TestSequentialWithContainers.
func TestZeroPadNd(t *testing.T) {
	t.Run("pad1d", func(t *testing.T) {
		z, _ := NewZeroPad1d[float32]([2]int{1, 2})
		x, _ := gotorch.New([]float32{1, 2, 3}, 1, 3)
		out, err := z.Forward(x)
		if err != nil {
			t.Fatal(err)
		}
		if !slices.Equal(out.Shape(), []int{1, 6}) {
			t.Fatalf("shape %v want [1,6]", out.Shape())
		}
		if !slices.Equal(out.Data(), []float32{0, 1, 2, 3, 0, 0}) {
			t.Fatalf("data %v", out.Data())
		}
	})

	t.Run("pad2dRoundTrip", func(t *testing.T) {
		// pad (1,1,2,0) then crop (−1,−1,−2,0) restores x; note pairs go
		// last-dim-first: [0],[1] pad W, [2],[3] pad H
		pad, _ := NewZeroPad2d[float32]([4]int{1, 1, 2, 0})
		crop, _ := NewZeroPad2d[float32]([4]int{-1, -1, -2, 0})
		x, _ := gotorch.New([]float32{
			1, 2, 3,
			4, 5, 6,
		}, 1, 2, 3)
		p, err := pad.Forward(x)
		if err != nil {
			t.Fatal(err)
		}
		if !slices.Equal(p.Shape(), []int{1, 4, 5}) {
			t.Fatalf("padded shape %v want [1,4,5]", p.Shape())
		}
		// spot-check the padded band: H+2 rows, W+2 cols, zeros around
		wantP := []float32{
			0, 0, 0, 0, 0,
			0, 0, 0, 0, 0,
			0, 1, 2, 3, 0,
			0, 4, 5, 6, 0,
		}
		if !slices.Equal(p.Data(), wantP) {
			t.Fatalf("padded %v want %v", p.Data(), wantP)
		}
		back, err := crop.Forward(p)
		if err != nil {
			t.Fatal(err)
		}
		if !slices.Equal(back.Shape(), x.Shape()) || !slices.Equal(back.Data(), x.Data()) {
			t.Fatalf("round trip %v shape %v want %v", back.Data(), back.Shape(), x.Shape())
		}
	})

	t.Run("pad3d", func(t *testing.T) {
		z, _ := NewZeroPad3d[float32]([6]int{1, 1, 0, 0, 0, 0})
		x, _ := gotorch.New([]float32{7}, 1, 1, 1, 1)
		out, err := z.Forward(x)
		if err != nil {
			t.Fatal(err)
		}
		// x is rank 4, so only its three trailing dims pad: [1,1,1,3]
		if !slices.Equal(out.Shape(), []int{1, 1, 1, 3}) {
			t.Fatalf("shape %v", out.Shape())
		}
		if !slices.Equal(out.Data(), []float32{0, 7, 0}) {
			t.Fatalf("data %v", out.Data())
		}
		// rank-5 input pads all three target dims then crops back
		pad, _ := NewZeroPad3d[float32]([6]int{1, 1, 1, 1, 1, 1})
		crop, _ := NewZeroPad3d[float32]([6]int{-1, -1, -1, -1, -1, -1})
		x5, _ := gotorch.New([]float32{9}, 1, 1, 1, 1, 1)
		p, err := pad.Forward(x5)
		if err != nil {
			t.Fatal(err)
		}
		if !slices.Equal(p.Shape(), []int{1, 1, 3, 3, 3}) {
			t.Fatalf("padded shape %v want [1,1,3,3,3]", p.Shape())
		}
		back, err := crop.Forward(p)
		if err != nil {
			t.Fatal(err)
		}
		if !slices.Equal(back.Data(), x5.Data()) {
			t.Fatalf("round trip %v want %v", back.Data(), x5.Data())
		}
		// an all-negative pair that would empty a dim errors at forward
		kill, _ := NewZeroPad3d[float32]([6]int{-2, -2, 0, 0, 0, 0})
		if _, err := kill.Forward(x5); err == nil {
			t.Fatal("pad emptying a dim must error at forward")
		}
	})

	t.Run("emptyDimReject", func(t *testing.T) {
		// zero pad accepts negative (crop) pairs; a pair emptying a dim
		// errors inside ConstantPadNd at forward
		z, _ := NewZeroPad1d[float32]([2]int{-2, -2})
		x, _ := gotorch.New([]float32{1}, 1, 1)
		if _, err := z.Forward(x); err == nil {
			t.Fatal("pad emptying the dim must error at forward")
		}
	})
}

func TestConstantPadNdModule(t *testing.T) {
	t.Run("values", func(t *testing.T) {
		// value=-1, tuple (1,0,0,1) is last-dim-first: W pads (1 before, 0
		// after), H pads (0 before, 1 after) → [2,2] becomes [3,3]
		c, err := NewConstantPadNd[float32]([]int{1, 0, 0, 1}, -1)
		if err != nil {
			t.Fatal(err)
		}
		x, _ := gotorch.New([]float32{5, 6, 7, 8}, 2, 2)
		out, err := c.Forward(x)
		if err != nil {
			t.Fatal(err)
		}
		if !slices.Equal(out.Shape(), []int{3, 3}) {
			t.Fatalf("shape %v want [3,3]", out.Shape())
		}
		want := []float32{
			-1, 5, 6,
			-1, 7, 8,
			-1, -1, -1,
		}
		if !slices.Equal(out.Data(), want) {
			t.Fatalf("data %v want %v", out.Data(), want)
		}
	})

	t.Run("roundTripAndNestedPrefix", func(t *testing.T) {
		pad, _ := NewConstantPadNd[float32]([]int{1, -1}, 3) // shift last dim by one
		crop, _ := NewConstantPadNd[float32]([]int{-1, 1}, 3)
		x, _ := gotorch.New([]float32{1, 2, 3}, 3)
		p, err := pad.Forward(x)
		if err != nil {
			t.Fatal(err)
		}
		wantP := []float32{3, 1, 2} // before 1, after −1: value at pos 0
		if !slices.Equal(p.Data(), wantP) {
			t.Fatalf("padded %v want %v", p.Data(), wantP)
		}
		back, err := crop.Forward(p)
		if err != nil {
			t.Fatal(err)
		}
		if !slices.Equal(back.Data(), x.Data()) {
			t.Fatalf("round trip %v want %v", back.Data(), x.Data())
		}
		// nested traversal prefix through Sequential
		seq, err := NewSequential[float32](pad)
		if err != nil {
			t.Fatal(err)
		}
		var names []string
		for name := range seq.Modules() {
			names = append(names, name)
		}
		if !slices.Equal(names, []string{"", "0"}) {
			t.Fatalf("module names %v", names)
		}
	})

	t.Run("badPadding", func(t *testing.T) {
		if _, err := NewConstantPadNd[float32]([]int{1}, 0); err == nil {
			t.Fatal("odd-length padding must reject")
		}
		if _, err := NewConstantPadNd[float32](nil, 0); err == nil {
			t.Fatal("empty padding must reject")
		}
	})
}

func TestUpsamplingModules(t *testing.T) {
	// 1×1×2×2 source: nearest replicates corners, bilinear smooths
	src := []float32{
		1, 2,
		3, 4,
	}
	t.Run("nearestBySize", func(t *testing.T) {
		u, err := NewUpsamplingNearest2d[float32](4, 0)
		if err != nil {
			t.Fatal(err)
		}
		x, _ := gotorch.New(src, 1, 1, 2, 2)
		out, err := u.Forward(x)
		if err != nil {
			t.Fatal(err)
		}
		if !slices.Equal(out.Shape(), []int{1, 1, 4, 4}) {
			t.Fatalf("shape %v", out.Shape())
		}
		want := []float32{
			1, 1, 2, 2,
			1, 1, 2, 2,
			3, 3, 4, 4,
			3, 3, 4, 4,
		}
		if !slices.Equal(out.Data(), want) {
			t.Fatalf("data %v want %v", out.Data(), want)
		}
	})

	t.Run("nearestByScaleFactor", func(t *testing.T) {
		u, err := NewUpsamplingNearest2d[float32](0, 2)
		if err != nil {
			t.Fatal(err)
		}
		x, _ := gotorch.New(src, 1, 1, 2, 2)
		out, err := u.Forward(x)
		if err != nil {
			t.Fatal(err)
		}
		if !slices.Equal(out.Shape(), []int{1, 1, 4, 4}) {
			t.Fatalf("shape %v", out.Shape())
		}
	})

	t.Run("bilinearBySize", func(t *testing.T) {
		u, err := NewUpsamplingBilinear2d[float32](4, 0)
		if err != nil {
			t.Fatal(err)
		}
		x, _ := gotorch.New(src, 1, 1, 2, 2)
		out, err := u.Forward(x)
		if err != nil {
			t.Fatal(err)
		}
		// alignCorners=false bilinear: corners keep source values, centers mix
		want := []float32{
			1, 1.25, 1.75, 2,
			1.5, 1.75, 2.25, 2.5,
			2.5, 2.75, 3.25, 3.5,
			3, 3.25, 3.75, 4,
		}
		const tol = 1e-5
		for i := range 16 {
			if absF32(out.Data()[i], want[i]) > tol {
				t.Fatalf("out[%d]=%v want %v", i, out.Data()[i], want[i])
			}
		}
	})

	t.Run("mutuallyExclusive", func(t *testing.T) {
		if _, err := NewUpsamplingNearest2d[float32](4, 2); err == nil {
			t.Fatal("size and scaleFactor together must reject")
		}
		if _, err := NewUpsamplingNearest2d[float32](0, 0); err == nil {
			t.Fatal("neither size nor scaleFactor must reject")
		}
		if _, err := NewUpsamplingBilinear2d[float32](4, 1.5); err == nil {
			t.Fatal("bilinear must also enforce exclusivity")
		}
	})

	t.Run("nonIntegerScaleReject", func(t *testing.T) {
		u, _ := NewUpsamplingNearest2d[float32](0, 1.3)
		x, _ := gotorch.New(src, 1, 1, 2, 2)
		if _, err := u.Forward(x); err == nil {
			t.Fatal("non-integer scale output must reject")
		}
	})
}
