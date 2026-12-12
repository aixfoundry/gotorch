package gotorch

import (
	"testing"
)

// TestFPadPins: F.pad pins per mode × rank (torch 2.12.1), error paths, FD.
func TestFPadPins(t *testing.T) {
	t.Run("constant1d", func(t *testing.T) {
		// torch: F.pad(arange(4).view(1,1,4), (1,2), 'constant', 9.)
		x, _ := New([]float64{0, 1, 2, 3}, 1, 1, 4)
		y, err := FPad(x, []int{1, 2}, "constant", 9)
		if err != nil {
			t.Fatal(err)
		}
		want := []float64{9, 0, 1, 2, 3, 9, 9}
		if !approxF64(y.Data(), want, 1e-12) {
			t.Fatalf("const1d %v want %v", y.Data(), want)
		}
	})
	t.Run("reflect1d", func(t *testing.T) {
		// torch: F.pad(arange(4).view(1,1,4), (1,2), 'reflect')
		x, _ := New([]float64{0, 1, 2, 3}, 1, 1, 4)
		y, err := FPad(x, []int{1, 2}, "reflect", 0)
		if err != nil {
			t.Fatal(err)
		}
		want := []float64{1, 0, 1, 2, 3, 2, 1}
		if !approxF64(y.Data(), want, 1e-12) {
			t.Fatalf("reflect1d %v want %v", y.Data(), want)
		}
	})
	t.Run("replicate1d", func(t *testing.T) {
		// torch: F.pad(arange(4).view(1,1,4), (1,2), 'replicate')
		x, _ := New([]float64{0, 1, 2, 3}, 1, 1, 4)
		y, err := FPad(x, []int{1, 2}, "replicate", 0)
		if err != nil {
			t.Fatal(err)
		}
		want := []float64{0, 0, 1, 2, 3, 3, 3}
		if !approxF64(y.Data(), want, 1e-12) {
			t.Fatalf("replicate1d %v want %v", y.Data(), want)
		}
	})
	t.Run("circular1d", func(t *testing.T) {
		// torch: F.pad(arange(4).view(1,1,4), (1,2), 'circular')
		x, _ := New([]float64{0, 1, 2, 3}, 1, 1, 4)
		y, err := FPad(x, []int{1, 2}, "circular", 0)
		if err != nil {
			t.Fatal(err)
		}
		want := []float64{3, 0, 1, 2, 3, 0, 1}
		if !approxF64(y.Data(), want, 1e-12) {
			t.Fatalf("circular1d %v want %v", y.Data(), want)
		}
	})
	t.Run("reflect2d", func(t *testing.T) {
		// torch: F.pad(arange(6).view(1,1,2,3), (1,1,1,0), 'reflect')
		x, _ := New([]float64{0, 1, 2, 3, 4, 5}, 1, 1, 2, 3)
		y, err := FPad(x, []int{1, 1, 1, 0}, "reflect", 0)
		if err != nil {
			t.Fatal(err)
		}
		want := []float64{4, 3, 4, 5, 4, 1, 0, 1, 2, 1, 4, 3, 4, 5, 4}
		if !approxF64(y.Data(), want, 1e-12) {
			t.Fatalf("reflect2d %v want %v", y.Data(), want)
		}
	})
	t.Run("replicate2d", func(t *testing.T) {
		// torch: F.pad(arange(6).view(1,1,2,3), (1,1,1,0), 'replicate')
		x, _ := New([]float64{0, 1, 2, 3, 4, 5}, 1, 1, 2, 3)
		y, err := FPad(x, []int{1, 1, 1, 0}, "replicate", 0)
		if err != nil {
			t.Fatal(err)
		}
		want := []float64{0, 0, 1, 2, 2, 0, 0, 1, 2, 2, 3, 3, 4, 5, 5}
		if !approxF64(y.Data(), want, 1e-12) {
			t.Fatalf("replicate2d %v want %v", y.Data(), want)
		}
	})
	t.Run("circular2d", func(t *testing.T) {
		// torch: F.pad(arange(6).view(1,1,2,3), (1,1,1,0), 'circular')
		x, _ := New([]float64{0, 1, 2, 3, 4, 5}, 1, 1, 2, 3)
		y, err := FPad(x, []int{1, 1, 1, 0}, "circular", 0)
		if err != nil {
			t.Fatal(err)
		}
		want := []float64{5, 3, 4, 5, 3, 2, 0, 1, 2, 0, 5, 3, 4, 5, 3}
		if !approxF64(y.Data(), want, 1e-12) {
			t.Fatalf("circular2d %v want %v", y.Data(), want)
		}
	})
	t.Run("constant2d", func(t *testing.T) {
		// torch: F.pad(arange(6).view(1,1,2,3), (1,1,1,0), 'constant', -1.)
		x, _ := New([]float64{0, 1, 2, 3, 4, 5}, 1, 1, 2, 3)
		y, err := FPad(x, []int{1, 1, 1, 0}, "constant", -1)
		if err != nil {
			t.Fatal(err)
		}
		want := []float64{-1, -1, -1, -1, -1, -1, 0, 1, 2, -1, -1, 3, 4, 5, -1}
		if !approxF64(y.Data(), want, 1e-12) {
			t.Fatalf("const2d %v want %v", y.Data(), want)
		}
	})
	t.Run("reflect3d", func(t *testing.T) {
		// torch: F.pad(arange(8).view(1,1,2,2,2), (1,0,1,0,1,0), 'reflect')
		x, _ := New([]float64{0, 1, 2, 3, 4, 5, 6, 7}, 1, 1, 2, 2, 2)
		y, err := FPad(x, []int{1, 0, 1, 0, 1, 0}, "reflect", 0)
		if err != nil {
			t.Fatal(err)
		}
		want := []float64{7, 6, 7, 5, 4, 5, 7, 6, 7, 3, 2, 3, 1, 0, 1, 3, 2, 3, 7, 6, 7, 5, 4, 5, 7, 6, 7}
		if !approxF64(y.Data(), want, 1e-12) {
			t.Fatalf("reflect3d %v want %v", y.Data(), want)
		}
	})
	t.Run("circular3d", func(t *testing.T) {
		// torch: F.pad(arange(8).view(1,1,2,2,2), (1,0,1,0,1,0), 'circular')
		x, _ := New([]float64{0, 1, 2, 3, 4, 5, 6, 7}, 1, 1, 2, 2, 2)
		y, err := FPad(x, []int{1, 0, 1, 0, 1, 0}, "circular", 0)
		if err != nil {
			t.Fatal(err)
		}
		want := []float64{7, 6, 7, 5, 4, 5, 7, 6, 7, 3, 2, 3, 1, 0, 1, 3, 2, 3, 7, 6, 7, 5, 4, 5, 7, 6, 7}
		if !approxF64(y.Data(), want, 1e-12) {
			t.Fatalf("circular3d %v want %v", y.Data(), want)
		}
	})
	t.Run("replicate3d", func(t *testing.T) {
		// torch: F.pad(arange(8).view(1,1,2,2,2), (1,0,1,0,1,0), 'replicate')
		x, _ := New([]float64{0, 1, 2, 3, 4, 5, 6, 7}, 1, 1, 2, 2, 2)
		y, err := FPad(x, []int{1, 0, 1, 0, 1, 0}, "replicate", 0)
		if err != nil {
			t.Fatal(err)
		}
		want := []float64{0, 0, 1, 0, 0, 1, 2, 2, 3, 0, 0, 1, 0, 0, 1, 2, 2, 3, 4, 4, 5, 4, 4, 5, 6, 6, 7}
		if !approxF64(y.Data(), want, 1e-12) {
			t.Fatalf("replicate3d %v want %v", y.Data(), want)
		}
	})
	t.Run("negativePadCrop", func(t *testing.T) {
		// torch: F.pad(arange(4).view(1,1,4), (-1,1), 'constant', 5.) → [1,2,3,5]
		x, _ := New([]float64{0, 1, 2, 3}, 1, 1, 4)
		y, err := FPad(x, []int{-1, 1}, "constant", 5)
		if err != nil {
			t.Fatal(err)
		}
		if !approxF64(y.Data(), []float64{1, 2, 3, 5}, 1e-12) {
			t.Fatalf("neg const %v", y.Data())
		}
		// torch: F.pad(..., (0,-1), 'replicate') → pure crop [0,1,2]
		y2, err := FPad(x, []int{0, -1}, "replicate", 0)
		if err != nil {
			t.Fatal(err)
		}
		if !approxF64(y2.Data(), []float64{0, 1, 2}, 1e-12) {
			t.Fatalf("neg repl crop %v", y2.Data())
		}
		// torch: F.pad(..., (0,-1), 'reflect') → [0,1,2]
		y3, err := FPad(x, []int{0, -1}, "reflect", 0)
		if err != nil {
			t.Fatal(err)
		}
		if !approxF64(y3.Data(), []float64{0, 1, 2}, 1e-12) {
			t.Fatalf("neg refl crop %v", y3.Data())
		}
		// torch: F.pad(..., (2,-1), 'circular') → crop [0,1,2], wrap [1,2,0,1,2]
		y4, err := FPad(x, []int{2, -1}, "circular", 0)
		if err != nil {
			t.Fatal(err)
		}
		if !approxF64(y4.Data(), []float64{1, 2, 0, 1, 2}, 1e-12) {
			t.Fatalf("neg circ crop %v", y4.Data())
		}
	})
	t.Run("padEnumShells", func(t *testing.T) {
		x, _ := New([]float64{0, 1, 2, 3}, 1, 1, 4)
		c, err := _PadEnum(x, []int{1, 2}, padConstant, 9)
		if err != nil {
			t.Fatal(err)
		}
		viaFPad, _ := FPad(x, []int{1, 2}, "constant", 9)
		if !approxF64(c.Data(), viaFPad.Data(), 0) {
			t.Fatal("_PadEnum constant mismatch")
		}
		cir, err := _PadCircular(x, []int{1, 2})
		if err != nil {
			t.Fatal(err)
		}
		if !approxF64(cir.Data(), []float64{3, 0, 1, 2, 3, 0, 1}, 1e-12) {
			t.Fatalf("_PadCircular %v", cir.Data())
		}
		// torch: aten::_pad_enum(..., 3) — circular via the enum shell
		cir2, err := _PadEnum(x, []int{1, 2}, padCircular, 0)
		if err != nil {
			t.Fatal(err)
		}
		if !approxF64(cir2.Data(), cir.Data(), 0) {
			t.Fatal("_PadEnum circular vs _PadCircular mismatch")
		}
	})
	t.Run("methodForm", func(t *testing.T) {
		x, _ := New([]float64{0, 1, 2, 3}, 1, 1, 4)
		a, err := x.FPad([]int{1, 2}, "reflect", 0)
		if err != nil {
			t.Fatal(err)
		}
		b, err := FPad(x, []int{1, 2}, "reflect", 0)
		if err != nil {
			t.Fatal(err)
		}
		if !approxF64(a.Data(), b.Data(), 0) {
			t.Fatal("method vs function mismatch")
		}
	})
	t.Run("fd", func(t *testing.T) {
		for _, m := range []string{"reflect", "replicate", "circular"} {
			runFD(t, "fPad"+m+"FD", []*Tensor[float64]{fdLeaf64([]float64{0.3, -1.1, 2.2, 0.8, 1.5, -0.6}, 2, 3)},
				func(ls []*Tensor[float64]) (*Tensor[float64], error) {
					return FPad(ls[0], []int{1, 1, 1, 0}, m, 0)
				})
		}
	})
	t.Run("errors", func(t *testing.T) {
		// torch: reflect pad ≥ dim size raises
		x, _ := New([]float64{0, 1, 2, 3}, 1, 1, 4)
		if _, err := FPad(x, []int{4, 0}, "reflect", 0); err == nil {
			t.Error("reflect pad ≥ size must error")
		}
		// circular wrap > once raises
		if _, err := FPad(x, []int{5, 0}, "circular", 0); err == nil {
			t.Error("circular pad > size must error")
		}
		// invalid mode name
		if _, err := FPad(x, []int{1, 1}, "symmetric", 0); err == nil {
			t.Error("bad mode must error")
		}
		// odd pad length
		if _, err := FPad(x, []int{1}, "reflect", 0); err == nil {
			t.Error("odd pad must error")
		}
		// emptying dim
		if _, err := FPad(x, []int{-4, 0}, "replicate", 0); err == nil {
			t.Error("crop-to-empty must error")
		}
	})
}

// TestPadSequencePins: torch.nn.utils.rnn.pad_sequence pins.
func TestPadSequencePins(t *testing.T) {
	t.Run("timeMajor", func(t *testing.T) {
		// torch: pad_sequence([arange(3), arange(2), arange(5)]) [T,B]
		a, _ := New([]float64{0, 1, 2}, 3)
		b, _ := New([]float64{0, 1}, 2)
		c, _ := New([]float64{0, 1, 2, 3, 4}, 5)
		y, err := PadSequence([]*Tensor[float64]{a, b, c}, false, 0)
		if err != nil {
			t.Fatal(err)
		}
		if !slicesEq(y.Shape(), []int{5, 3}) {
			t.Fatalf("shape %v", y.Shape())
		}
		want := []float64{0, 0, 0, 1, 1, 1, 2, 0, 2, 0, 0, 3, 0, 0, 4}
		if !approxF64(y.Data(), want, 1e-12) {
			t.Fatalf("timeMajor %v want %v", y.Data(), want)
		}
	})
	t.Run("batchFirstValue", func(t *testing.T) {
		// torch: pad_sequence([...], batch_first=True, padding_value=-1)
		a, _ := New([]float64{0, 1, 2}, 3)
		b, _ := New([]float64{0, 1}, 2)
		c, _ := New([]float64{0, 1, 2, 3, 4}, 5)
		y, err := PadSequence([]*Tensor[float64]{a, b, c}, true, -1)
		if err != nil {
			t.Fatal(err)
		}
		if !slicesEq(y.Shape(), []int{3, 5}) {
			t.Fatalf("shape %v", y.Shape())
		}
		want := []float64{0, 1, 2, -1, -1, 0, 1, -1, -1, -1, 0, 1, 2, 3, 4}
		if !approxF64(y.Data(), want, 1e-12) {
			t.Fatalf("batchFirst %v want %v", y.Data(), want)
		}
	})
	t.Run("trailingDims", func(t *testing.T) {
		// torch: pad_sequence([arange(4).view(2,2), arange(2).view(1,2)], True)
		a, _ := New([]float64{0, 1, 2, 3}, 2, 2)
		b, _ := New([]float64{0, 1}, 1, 2)
		y, err := PadSequence([]*Tensor[float64]{a, b}, true, 0)
		if err != nil {
			t.Fatal(err)
		}
		if !slicesEq(y.Shape(), []int{2, 2, 2}) {
			t.Fatalf("shape %v", y.Shape())
		}
		want := []float64{0, 1, 2, 3, 0, 1, 0, 0}
		if !approxF64(y.Data(), want, 1e-12) {
			t.Fatalf("trailing %v want %v", y.Data(), want)
		}
	})
	t.Run("fd", func(t *testing.T) {
		a := fdLeaf64([]float64{0.3, -1.1}, 2)
		b := fdLeaf64([]float64{2.2}, 1)
		runFDAll(t, "padSequenceFD", []*Tensor[float64]{a, b}, func(ls []*Tensor[float64]) (*Tensor[float64], error) {
			return PadSequence([]*Tensor[float64]{ls[0], ls[1]}, true, 0.5)
		})
	})
	t.Run("errors", func(t *testing.T) {
		if _, err := PadSequence([]*Tensor[float64]{}, true, 0); err == nil {
			t.Error("empty list must error")
		}
		a, _ := New([]float64{0, 1}, 2)
		b, _ := New([]float64{0, 1}, 2, 1)
		if _, err := PadSequence([]*Tensor[float64]{a, b}, true, 0); err == nil {
			t.Error("rank mismatch must error")
		}
		c, _ := New([]float64{0, 1, 2, 3}, 2, 2)
		e, _ := New([]float64{0, 1, 2, 3, 4, 5}, 2, 3)
		if _, err := PadSequence([]*Tensor[float64]{c, e}, true, 0); err == nil {
			t.Error("trailing dim mismatch must error")
		}
	})
}
