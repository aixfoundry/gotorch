package gotorch

import (
	"math/rand/v2"
	"testing"
)

// TestReflectionPad1dHand: x=[0..4], pad (2,1). Mirror about edge pixels:
// out = [2,1,0,1,2,3,4,3]. Pinned on torch 2.12.1
// (F.pad(x,(2,1),mode='reflect')). Backward: out positions 1..3 and 5..7
// fold back → grad = [1,2,2,2,1] (pinned via torch backward).
func TestReflectionPad1dHand(t *testing.T) {
	x, _ := New([]float64{0, 1, 2, 3, 4}, 1, 1, 5)
	y, err := ReflectionPad1d(x, 2, 1)
	if err != nil {
		t.Fatal(err)
	}
	want := []float64{2, 1, 0, 1, 2, 3, 4, 3}
	if !approxF64(y.Data(), want, 1e-12) {
		t.Fatalf("reflect1d %v want %v", y.Data(), want)
	}
	if !equalInts(y.Shape(), []int{1, 1, 8}) {
		t.Fatalf("shape %v", y.Shape())
	}
	// backward: leaf + FD
	a := fdLeaf64([]float64{0.3, -1.1, 2.2, 0.8, 1.5}, 1, 1, 5)
	runFD(t, "reflect1d", []*Tensor[float64]{a}, func(ls []*Tensor[float64]) (*Tensor[float64], error) {
		return ReflectionPad1d(ls[0], 2, 1)
	})
}

// TestReplicationPad1dHand: x=[0..4], pad (2,1): out =
// [0,0,0,1,2,3,4,4] (torch pin). Grad = [3,1,1,1,2] (torch backward pin).
func TestReplicationPad1dHand(t *testing.T) {
	x, _ := New([]float64{0, 1, 2, 3, 4}, 1, 1, 5)
	y, err := ReplicationPad1d(x, 2, 1)
	if err != nil {
		t.Fatal(err)
	}
	want := []float64{0, 0, 0, 1, 2, 3, 4, 4}
	if !approxF64(y.Data(), want, 1e-12) {
		t.Fatalf("replicate1d %v want %v", y.Data(), want)
	}
	a := fdLeaf64([]float64{0.3, -1.1, 2.2, 0.8, 1.5}, 1, 1, 5)
	runFD(t, "replicate1d", []*Tensor[float64]{a}, func(ls []*Tensor[float64]) (*Tensor[float64], error) {
		return ReplicationPad1d(ls[0], 2, 1)
	})
}

// TestReflectionPad2dHand: x=[[0,1,2],[3,4,5]], pad (1,1,1,1). torch pin:
// [[4,3,4,5,4],[1,0,1,2,1],[4,3,4,5,4],[1,0,1,2,1]].
func TestReflectionPad2dHand(t *testing.T) {
	x, _ := New([]float64{0, 1, 2, 3, 4, 5}, 1, 1, 2, 3)
	y, err := ReflectionPad2d(x, []int{1, 1, 1, 1})
	if err != nil {
		t.Fatal(err)
	}
	want := []float64{4, 3, 4, 5, 4, 1, 0, 1, 2, 1, 4, 3, 4, 5, 4, 1, 0, 1, 2, 1}
	if !approxF64(y.Data(), want, 1e-12) {
		t.Fatalf("reflect2d %v want %v", y.Data(), want)
	}
	a := fdLeaf64([]float64{0.3, -1.1, 2.2, 0.8, 1.5, 0.6}, 1, 1, 2, 3)
	runFD(t, "reflect2d", []*Tensor[float64]{a}, func(ls []*Tensor[float64]) (*Tensor[float64], error) {
		return ReflectionPad2d(ls[0], []int{1, 1, 1, 1})
	})
}

// TestReplicationPad2dHand: torch pin
// [[0,0,1,2,2],[0,0,1,2,2],[3,3,4,5,5],[3,3,4,5,5]].
func TestReplicationPad2dHand(t *testing.T) {
	x, _ := New([]float64{0, 1, 2, 3, 4, 5}, 1, 1, 2, 3)
	y, err := ReplicationPad2d(x, []int{1, 1, 1, 1})
	if err != nil {
		t.Fatal(err)
	}
	want := []float64{0, 0, 1, 2, 2, 0, 0, 1, 2, 2, 3, 3, 4, 5, 5, 3, 3, 4, 5, 5}
	if !approxF64(y.Data(), want, 1e-12) {
		t.Fatalf("replicate2d %v want %v", y.Data(), want)
	}
	a := fdLeaf64([]float64{0.3, -1.1, 2.2, 0.8, 1.5, 0.6}, 1, 1, 2, 3)
	runFD(t, "replicate2d", []*Tensor[float64]{a}, func(ls []*Tensor[float64]) (*Tensor[float64], error) {
		return ReplicationPad2d(ls[0], []int{1, 1, 1, 1})
	})
}

// TestReplicationPad3dHand: 1×1×1×2×3 input, pad (1,1,1,1,1,1): every
// padding side replicates its nearest edge slab. torch pin (values from
// F.pad mode='replicate' with [0..5] input, shape [1,1,1,2,3]).
func TestReplicationPad3dHand(t *testing.T) {
	x, _ := New([]float64{0, 1, 2, 3, 4, 5}, 1, 1, 1, 2, 3)
	y, err := ReplicationPad3d(x, []int{1, 1, 1, 1, 1, 1})
	if err != nil {
		t.Fatal(err)
	}
	if !equalInts(y.Shape(), []int{1, 1, 3, 4, 5}) {
		t.Fatalf("shape %v", y.Shape())
	}
	// depth (front/back) replicates the single depth slab; height/width
	// replicate edge rows/cols → corners equal corner values.
	// torch pin: rows (h from front..back) = [[0,0,1,2,2],[0,0,1,2,2],
	// [3,3,4,5,5],[3,3,4,5,5]] per depth slice, front slice == back slice.
	want := []float64{
		0, 0, 1, 2, 2, 0, 0, 1, 2, 2, 3, 3, 4, 5, 5, 3, 3, 4, 5, 5, // front
		0, 0, 1, 2, 2, 0, 0, 1, 2, 2, 3, 3, 4, 5, 5, 3, 3, 4, 5, 5, // mid
		0, 0, 1, 2, 2, 0, 0, 1, 2, 2, 3, 3, 4, 5, 5, 3, 3, 4, 5, 5, // back
	}
	if !approxF64(y.Data(), want, 1e-12) {
		t.Fatalf("replicate3d %v want %v", y.Data(), want)
	}
	a := fdLeaf64([]float64{0.3, -1.1, 2.2, 0.8, 1.5, 0.6}, 1, 1, 1, 2, 3)
	runFD(t, "replicate3d", []*Tensor[float64]{a}, func(ls []*Tensor[float64]) (*Tensor[float64], error) {
		return ReplicationPad3d(ls[0], []int{1, 1, 1, 1, 1, 1})
	})
}

// TestReflectPadBoundary: reflect pad == size-1 is legal (torch pin:
// x=[0..4] pad 4 → [4,3,2,1,0,1,2,3,4,3,2,1,0]), pad == size errors.
func TestReflectPadBoundary(t *testing.T) {
	x, _ := New([]float64{0, 1, 2, 3, 4}, 1, 1, 5)
	y, err := ReflectionPad1d(x, 4, 4)
	if err != nil {
		t.Fatal(err)
	}
	want := []float64{4, 3, 2, 1, 0, 1, 2, 3, 4, 3, 2, 1, 0}
	if !approxF64(y.Data(), want, 1e-12) {
		t.Fatalf("reflect max pad %v want %v", y.Data(), want)
	}
	if _, err := ReflectionPad1d(x, 5, 0); err == nil {
		t.Fatal("reflect pad == size must error (torch: Padding size should be less than the corresponding input dimension)")
	}
	x2, _ := New([]float64{0, 1, 2, 3, 4}, 1, 1, 1, 5)
	if _, err := ReflectionPad2d(x2, []int{5, 0, 0, 0}); err == nil {
		t.Fatal("reflect 2d pad == size must error")
	}
}

// TestReplicatePadCrop: negative pads crop (torch pin: [0..4] pad (-1,1)
// replicate → [1,2,3,4,4]; reflect → [1,2,3,4,3]).
func TestReplicatePadCrop(t *testing.T) {
	x, _ := New([]float64{0, 1, 2, 3, 4}, 1, 1, 5)
	r, err := ReplicationPad1d(x, -1, 1)
	if err != nil {
		t.Fatal(err)
	}
	if !approxF64(r.Data(), []float64{1, 2, 3, 4, 4}, 1e-12) {
		t.Fatalf("replicate crop %v", r.Data())
	}
	f, err := ReflectionPad1d(x, -1, 1)
	if err != nil {
		t.Fatal(err)
	}
	if !approxF64(f.Data(), []float64{1, 2, 3, 4, 3}, 1e-12) {
		t.Fatalf("reflect crop %v", f.Data())
	}
	// FD through the crop (negative before shifts indices)
	a := fdLeaf64([]float64{0.3, -1.1, 2.2, 0.8, 1.5}, 1, 1, 5)
	runFD(t, "replicateCrop", []*Tensor[float64]{a}, func(ls []*Tensor[float64]) (*Tensor[float64], error) {
		return ReplicationPad1d(ls[0], -1, 1)
	})
}

// TestReflectReplicateFD3d: FD over a rank-4 input exercising axis-composed
// mappings (both trailing dims padded, pad < dim size as torch requires).
func TestReflectReplicateFD3d(t *testing.T) {
	rng := rand.New(rand.NewPCG(11, 11))
	data36 := make([]float64, 36)
	for i := range data36 {
		data36[i] = rng.Float64()*2 - 1
	}
	a := fdLeaf64(data36, 1, 3, 4, 3)
	runFD(t, "reflect2drand", []*Tensor[float64]{a}, func(ls []*Tensor[float64]) (*Tensor[float64], error) {
		return ReflectionPad2d(ls[0], []int{2, 1, 1, 2})
	})
	data12 := make([]float64, 12)
	for i := range data12 {
		data12[i] = rng.Float64()*2 - 1
	}
	b := fdLeaf64(data12, 1, 3, 2, 2)
	runFD(t, "replicate2drand", []*Tensor[float64]{b}, func(ls []*Tensor[float64]) (*Tensor[float64], error) {
		return ReplicationPad2d(ls[0], []int{2, 1, 1, 2})
	})
}

// TestReflectSmallSize: reflect on a size-2 dim with pad 1 (torch pin:
// [[0,1],[2,3]] pad (1,1,1,1) → [[3,2,3,2],[1,0,1,0],[3,2,3,2],[1,0,1,0]]).
func TestReflectSmallSize(t *testing.T) {
	x, _ := New([]float64{0, 1, 2, 3}, 1, 1, 2, 2)
	y, err := ReflectionPad2d(x, []int{1, 1, 1, 1})
	if err != nil {
		t.Fatal(err)
	}
	want := []float64{3, 2, 3, 2, 1, 0, 1, 0, 3, 2, 3, 2, 1, 0, 1, 0}
	if !approxF64(y.Data(), want, 1e-12) {
		t.Fatalf("reflect 2x2 %v want %v", y.Data(), want)
	}
	a := fdLeaf64([]float64{0.3, -1.1, 2.2, 0.8}, 1, 1, 2, 2)
	runFD(t, "reflectSmall", []*Tensor[float64]{a}, func(ls []*Tensor[float64]) (*Tensor[float64], error) {
		return ReflectionPad2d(ls[0], []int{1, 1, 1, 1})
	})
}

// TestReflectSinglePixel: a size-1 dim rejects any reflect pad (torch:
// "Padding size should be less than the corresponding input dimension").
func TestReflectSinglePixel(t *testing.T) {
	x, _ := New([]float64{7}, 1, 1, 1)
	if _, err := ReflectionPad1d(x, 2, 2); err == nil {
		t.Fatal("reflect pad on size-1 dim must error (torch raises)")
	}
}

// TestReflectionPad3dPins: torch F.pad reflect 3-D（aten::reflection_pad3d）
// 前向探针：对称 (1,1,1,1,1,1)、非对称 (1,0,1,1,0,1)、sum 反向散点。
func TestReflectionPad3dPins(t *testing.T) {
	// fixture A：arange(8)/4 [1,1,2,2,2]（torch 钉值内嵌）。
	x8 := make([]float64, 8)
	for i := range x8 {
		x8[i] = float64(i) / 4
	}
	xa := tF64(x8, 1, 1, 2, 2, 2)
	sym, err := ReflectionPad3d(xa, []int{1, 1, 1, 1, 1, 1})
	if err != nil {
		t.Fatal(err)
	}
	wantNear(t, "pad3 sym", logicalFloats(sym), []float64{
		1.75, 1.5, 1.75, 1.5, 1.25, 1, 1.25, 1,
		1.75, 1.5, 1.75, 1.5, 1.25, 1, 1.25, 1,
		0.75, 0.5, 0.75, 0.5, 0.25, 0, 0.25, 0,
		0.75, 0.5, 0.75, 0.5, 0.25, 0, 0.25, 0,
		1.75, 1.5, 1.75, 1.5, 1.25, 1, 1.25, 1,
		1.75, 1.5, 1.75, 1.5, 1.25, 1, 1.25, 1,
		0.75, 0.5, 0.75, 0.5, 0.25, 0, 0.25, 0,
		0.75, 0.5, 0.75, 0.5, 0.25, 0, 0.25, 0}, 1e-15)
	asym, err := ReflectionPad3d(xa, []int{1, 0, 1, 1, 0, 1})
	if err != nil {
		t.Fatal(err)
	}
	wantNear(t, "pad3 asym", logicalFloats(asym), []float64{
		0.75, 0.5, 0.75, 0.25, 0, 0.25, 0.75, 0.5, 0.75,
		0.25, 0, 0.25, 1.75, 1.5, 1.75, 1.25, 1, 1.25,
		1.75, 1.5, 1.75, 1.25, 1, 1.25, 0.75, 0.5, 0.75,
		0.25, 0, 0.25, 0.75, 0.5, 0.75, 0.25, 0, 0.25}, 1e-15)
	// pad ≥ dim 报错（torch: "Padding size should be less than ..."）。
	if _, err := ReflectionPad3d(xa, []int{2, 1, 0, 1, 1, 2}); err == nil {
		t.Fatal("pad >= dim should error")
	}
	if _, err := ReflectionPad3d(xa, []int{1, 1, 1}); err == nil {
		t.Fatal("pad value count != 6 should error")
	}

	// fixture B：arange(54)/8 [1,2,3,3,3] sum 反向（torch 探针逐位）。
	xb := make([]float64, 54)
	for i := range xb {
		xb[i] = float64(i) / 8
	}
	xg := tF64(xb, 1, 2, 3, 3, 3)
	_ = xg.SetRequiresGrad(true)
	out, err := ReflectionPad3d(xg, []int{1, 1, 1, 1, 1, 1})
	if err != nil {
		t.Fatal(err)
	}
	s, err := out.Sum()
	if err != nil {
		t.Fatal(err)
	}
	if err := s.Backward(nil); err != nil {
		t.Fatal(err)
	}
	wantNear(t, "pad3 gx", logicalFloats(xg.Grad()), []float64{
		1, 3, 1, 3, 9, 3, 1, 3, 1,
		3, 9, 3, 9, 27, 9, 3, 9, 3,
		1, 3, 1, 3, 9, 3, 1, 3, 1,
		1, 3, 1, 3, 9, 3, 1, 3, 1,
		3, 9, 3, 9, 27, 9, 3, 9, 3,
		1, 3, 1, 3, 9, 3, 1, 3, 1}, 1e-12)
}
