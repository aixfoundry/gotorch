package nn

import (
	"slices"
	"testing"

	"github.com/aixfoundry/gotorch"
)

// Pooling extensions (batch 8): MaxUnpool2d, LPPool1d, LPPool2d modules.
// Hand checks against torch 2.12.1 references + Sequential composition.

// TestMaxUnpool2dModule: scatter through indices from the root pool op.
func TestMaxUnpool2dModule(t *testing.T) {
	m, err := NewMaxUnpool2d[float32]([2]int{4, 4})
	if err != nil {
		t.Fatal(err)
	}
	o, _ := gotorch.New([]float32{6, 8, 14, 16}, 1, 1, 2, 2)
	idx, _ := gotorch.New([]int64{5, 7, 13, 15}, 1, 1, 2, 2)
	u, err := m.Unpool(o, idx)
	if err != nil {
		t.Fatal(err)
	}
	if !equalShape(u.Shape(), []int{1, 1, 4, 4}) {
		t.Fatalf("shape %v", u.Shape())
	}
	want := make([]float32, 16)
	for _, p := range []int64{5, 7, 13, 15} {
		want[p] = float32(p + 1)
	}
	if !slices.Equal(u.Data(), want) {
		t.Fatalf("unpool %v", u.Data())
	}
	if _, err := NewMaxUnpool2d[float32]([2]int{0, 4}); err == nil {
		t.Fatal("zero output size must error")
	}
}

// TestLPPoolModules: forward hand checks for both norm types.
func TestLPPoolModules(t *testing.T) {
	m1, err := NewLPPool1d[float32](2, 0, 1)
	if err != nil {
		t.Fatal(err)
	}
	x1, _ := gotorch.New([]float32{1, -2, 3, -4, 5, 6}, 1, 1, 6)
	o1, err := m1.Forward(x1)
	if err != nil {
		t.Fatal(err)
	}
	// signed window sums: [1,-2]→-1, [3,-4]→-1, [5,6]→11
	for i, want := range []float32{-1, -1, 11} {
		if absF32(o1.Data()[i], want) > 1e-5 {
			t.Fatalf("lp1d p1[%d]=%v want %v", i, o1.Data()[i], want)
		}
	}
	m2, _ := NewLPPool1d[float32](2, 0, 2)
	o2, _ := m2.Forward(x1)
	// norms sqrt(5), 5, sqrt(61)
	want2 := []float32{2.2360680, 5, 7.8102497}
	for i := range want2 {
		if absF32(o2.Data()[i], want2[i]) > 1e-5 {
			t.Fatalf("lp1d p2[%d]=%v want %v", i, o2.Data()[i], want2[i])
		}
	}
	// 2d p=2 on [1,-2 / 3,-4]: sqrt(30) (torch 5.4772256)
	m2d, _ := NewLPPool2d[float32]([2]int{2, 2}, [2]int{0, 0}, 2)
	x2, _ := gotorch.New([]float32{1, -2, 3, -4}, 1, 1, 2, 2)
	o2d, err := m2d.Forward(x2)
	if err != nil {
		t.Fatal(err)
	}
	if !equalShape(o2d.Shape(), []int{1, 1, 1, 1}) || absF32(o2d.Data()[0], 5.4772256) > 1e-5 {
		t.Fatalf("lp2d p2 %v", o2d.Data())
	}
	// bad norm types rejected at construction
	if _, err := NewLPPool1d[float32](2, 0, 3); err == nil {
		t.Fatal("norm_type 3 must error")
	}
	if _, err := NewLPPool2d[float32]([2]int{2, 2}, [2]int{0, 0}, 0.5); err == nil {
		t.Fatal("norm_type 0.5 must error")
	}
	if _, err := NewLPPool1d[float32](0, 0, 2); err == nil {
		t.Fatal("kernel 0 must error")
	}
}

// TestLPPoolSequential: LPPool2d composes inside Sequential (Forwarder[float32]).
func TestLPPoolSequential(t *testing.T) {
	pool, _ := NewLPPool2d[float32]([2]int{2, 2}, [2]int{0, 0}, 2)
	seq, err := NewSequential[float32](pool)
	if err != nil {
		t.Fatal(err)
	}
	x, _ := gotorch.New([]float32{1, -2, 3, -4}, 1, 1, 2, 2)
	out, err := seq.Forward(x)
	if err != nil {
		t.Fatal(err)
	}
	if !equalShape(out.Shape(), []int{1, 1, 1, 1}) || absF32(out.Data()[0], 5.4772256) > 1e-5 {
		t.Fatalf("seq lp2d %v", out.Data())
	}
	lp1, _ := NewLPPool1d[float32](2, 0, 1)
	if _, err := NewSequential[float32](lp1); err != nil {
		t.Fatalf("LPPool1d in Sequential: %v", err)
	}
	mu, _ := NewMaxUnpool2d[float32]([2]int{2, 2})
	if _, err := NewSequential[float32](mu); err != nil {
		t.Fatalf("MaxUnpool2d in Sequential: %v", err)
	}
}

// TestMaxUnpoolRoundtripModule: maxpool→unpool through Sequential with
// SetIndices wiring restores the sparse maxima (root op roundtrip, f32).
func TestMaxUnpoolRoundtripModule(t *testing.T) {
	x, _ := gotorch.New([]float32{
		1, 2, 3, 4,
		5, 6, 7, 8,
		9, 10, 11, 12,
		13, 14, 15, 16,
	}, 1, 1, 4, 4)
	out, idx, err := gotorch.MaxPool2dWithIndices(x, []int{2, 2}, nil, 0, 0)
	if err != nil {
		t.Fatal(err)
	}
	pool, _ := NewMaxPool2d[float32]([2]int{2, 2}, [2]int{0, 0}, 0)
	unpool, _ := NewMaxUnpool2d[float32]([2]int{4, 4})
	unpool.SetIndices(idx)
	seq, err := NewSequential[float32](pool, unpool)
	if err != nil {
		t.Fatal(err)
	}
	u, err := seq.Forward(x)
	if err != nil {
		t.Fatal(err)
	}
	if !equalShape(u.Shape(), []int{1, 1, 4, 4}) {
		t.Fatalf("shape %v", u.Shape())
	}
	want := make([]float32, 16)
	for _, p := range []int64{5, 7, 13, 15} {
		want[p] = float32(p + 1)
	}
	if !slices.Equal(u.Data(), want) {
		t.Fatalf("roundtrip %v", u.Data())
	}
	// Forward without indices must error (trust boundary of the module API)
	bare, _ := NewMaxUnpool2d[float32]([2]int{4, 4})
	if _, err := bare.Forward(out); err == nil {
		t.Fatal("Forward without indices must error")
	}
}
