package nn

import (
	"slices"
	"testing"

	"github.com/aixfoundry/gotorch"
)

// FractionalMaxPool2d / LocalResponseNorm / Upsample modules: torch-pinned
// forwards (torch 2.12.1 CPU), seed reproducibility, and Sequential chaining.
func TestFractionalMaxPool2dModule(t *testing.T) {
	t.Run("torchPinned", func(t *testing.T) {
		// torch: F.fractional_max_pool2d(arange(49).view(1,1,7,7), 2,
		// output_size=(3,3), _random_samples=tensor([[[0.3,0.3]]]))
		// → [8,11,13,29,32,34,43,46,48]; sample[0]→W, sample[1]→H (ATen CPU).
		f, err := NewFractionalMaxPool2d[float32]([2]int{2, 2}, [2]int{3, 3})
		if err != nil {
			t.Fatal(err)
		}
		rs, _ := gotorch.New([]float32{0.3, 0.3}, 1, 1, 2)
		f.SetRandomSamples(rs)
		x, _ := gotorch.New(arangeF32(49), 1, 1, 7, 7)
		y, err := f.Forward(x)
		if err != nil {
			t.Fatal(err)
		}
		want := []float32{8, 11, 13, 29, 32, 34, 43, 46, 48}
		for i := range 9 {
			if absF32(y.Data()[i], want[i]) > 1e-5 {
				t.Fatalf("frac[%d]=%v want %v", i, y.Data()[i], want[i])
			}
		}
	})

	t.Run("seedReproducible", func(t *testing.T) {
		gotorch.Seed(31)
		f, _ := NewFractionalMaxPool2d[float32]([2]int{2, 2}, [2]int{3, 3})
		x, _ := gotorch.New(arangeF32(49), 1, 1, 7, 7)
		a, err := f.Forward(x)
		if err != nil {
			t.Fatal(err)
		}
		gotorch.Seed(31)
		b, err := f.Forward(x)
		if err != nil {
			t.Fatal(err)
		}
		if !slices.Equal(a.Data(), b.Data()) {
			t.Fatalf("same seed must reproduce")
		}
	})

	t.Run("badArgs", func(t *testing.T) {
		if _, err := NewFractionalMaxPool2d[float32]([2]int{0, 2}, [2]int{1, 1}); err == nil {
			t.Fatal("zero kernel must reject")
		}
		if _, err := NewFractionalMaxPool2d[float32]([2]int{2, 2}, [2]int{0, 1}); err == nil {
			t.Fatal("zero output must reject")
		}
	})
}

// arangeF32 returns 0..n-1 as float32.
func arangeF32(n int) []float32 {
	d := make([]float32, n)
	for i := range d {
		d[i] = float32(i)
	}
	return d
}

func TestLocalResponseNormModule(t *testing.T) {
	t.Run("torchPinned", func(t *testing.T) {
		// torch: F.local_response_norm([[[[1]],[[2]],…[[5]]]], 3, 0.5, 0.75, 1.0)
		l, err := NewLocalResponseNorm[float32](3, 0.5, 0.75, 1.0)
		if err != nil {
			t.Fatal(err)
		}
		x, _ := gotorch.New([]float32{1, 2, 3, 4, 5}, 1, 5, 1, 1)
		y, err := l.Forward(x)
		if err != nil {
			t.Fatal(err)
		}
		want := []float32{0.6347006, 0.8107201, 0.7992519, 0.7490873, 1.0678495}
		for i := range 5 {
			if absF32(y.Data()[i], want[i]) > 1e-5 {
				t.Fatalf("lrn[%d]=%v want %v", i, y.Data()[i], want[i])
			}
		}
	})

	t.Run("defaultsAndBadArgs", func(t *testing.T) {
		if _, err := NewLocalResponseNorm[float32](0, 1e-4, 0.75, 1); err == nil {
			t.Fatal("size 0 must reject")
		}
	})
}

func TestUpsampleModule(t *testing.T) {
	src := []float32{1, 2, 3, 4} // 1×1×2×2
	t.Run("nearestBySize", func(t *testing.T) {
		u, err := NewUpsample[float32]("nearest", 4, 0, true) // alignCorners ignored
		if err != nil {
			t.Fatal(err)
		}
		x, _ := gotorch.New(src, 1, 1, 2, 2)
		y, err := u.Forward(x)
		if err != nil {
			t.Fatal(err)
		}
		if !slices.Equal(y.Shape(), []int{1, 1, 4, 4}) {
			t.Fatalf("shape %v", y.Shape())
		}
		want := []float32{1, 1, 2, 2, 1, 1, 2, 2, 3, 3, 4, 4, 3, 3, 4, 4}
		if !slices.Equal(y.Data(), want) {
			t.Fatalf("nearest %v want %v", y.Data(), want)
		}
	})

	t.Run("bilinearAlignTrueCorners", func(t *testing.T) {
		// torch: F.interpolate(x, (3,3), bilinear, align_corners=True)
		// → corners keep 1,2,3,4
		u, err := NewUpsample[float32]("bilinear", 3, 0, true)
		if err != nil {
			t.Fatal(err)
		}
		x, _ := gotorch.New(src, 1, 1, 2, 2)
		y, err := u.Forward(x)
		if err != nil {
			t.Fatal(err)
		}
		want := []float32{1, 1.5, 2, 2, 2.5, 3, 3, 3.5, 4}
		for i := range 9 {
			if absF32(y.Data()[i], want[i]) > 1e-5 {
				t.Fatalf("align[%d]=%v want %v", i, y.Data()[i], want[i])
			}
		}
	})

	t.Run("bilinearAlignFalseMatchesLegacy", func(t *testing.T) {
		// alignCorners=false forwards must equal the legacy module
		u, _ := NewUpsample[float32]("bilinear", 4, 0, false)
		legacy, _ := NewUpsamplingBilinear2d[float32](4, 0)
		x, _ := gotorch.New(src, 1, 1, 2, 2)
		a, err := u.Forward(x)
		if err != nil {
			t.Fatal(err)
		}
		b, err := legacy.Forward(x)
		if err != nil {
			t.Fatal(err)
		}
		if !slices.Equal(a.Data(), b.Data()) {
			t.Fatalf("alignCorners=false must match UpsamplingBilinear2d")
		}
	})

	t.Run("bilinearByScaleFactor", func(t *testing.T) {
		u, err := NewUpsample[float32]("bilinear", 0, 2, true)
		if err != nil {
			t.Fatal(err)
		}
		x, _ := gotorch.New(src, 1, 1, 2, 2)
		y, err := u.Forward(x)
		if err != nil {
			t.Fatal(err)
		}
		if !slices.Equal(y.Shape(), []int{1, 1, 4, 4}) {
			t.Fatalf("shape %v", y.Shape())
		}
	})

	t.Run("badArgs", func(t *testing.T) {
		if _, err := NewUpsample[float32]("cubic", 4, 0, false); err == nil {
			t.Fatal("mode cubic must reject")
		}
		if _, err := NewUpsample[float32]("nearest", 4, 2, false); err == nil {
			t.Fatal("size+scaleFactor must reject")
		}
		if _, err := NewUpsample[float32]("nearest", 0, 0, false); err == nil {
			t.Fatal("neither must reject")
		}
	})
}

func TestFracLrnUpsampleSequential(t *testing.T) {
	// Sequential: frac pool → LRN → upsample, all with fixed samples/seed.
	pool, _ := NewFractionalMaxPool2d[float32]([2]int{2, 2}, [2]int{3, 3})
	rs, _ := gotorch.New([]float32{0.3, 0.3}, 1, 1, 2)
	pool.SetRandomSamples(rs)
	lrn, _ := NewLocalResponseNorm[float32](3, 0.5, 0.75, 1.0)
	up, _ := NewUpsample[float32]("bilinear", 6, 0, true)
	seq, err := NewSequential[float32](pool, lrn, up)
	if err != nil {
		t.Fatal(err)
	}
	x, _ := gotorch.New(arangeF32(49), 1, 1, 7, 7)
	y, err := seq.Forward(x)
	if err != nil {
		t.Fatal(err)
	}
	if !slices.Equal(y.Shape(), []int{1, 1, 6, 6}) {
		t.Fatalf("shape %v want [1,1,6,6]", y.Shape())
	}
	// torch 2.12.1: same chain (pool → LRN → bilinear align=true 6×6) gives
	// corners 1.2673013 (= 8/(1+64/6)^0.75, the C=1 LRN of the pooled
	// corner) and 0.55226266, with the corner identity carrying them to the
	// output corners.
	if absF32(y.Data()[0], 1.2673013) > 1e-5 || absF32(y.Data()[35], 0.55226266) > 1e-5 {
		t.Fatalf("seq corners %v %v want 1.2673013 0.55226266", y.Data()[0], y.Data()[35])
	}
	// module traversal covers all three stages
	names := 0
	for range seq.Modules() {
		names++
	}
	if names != 4 { // self + 3 children
		t.Fatalf("modules count %d want 4", names)
	}
}
