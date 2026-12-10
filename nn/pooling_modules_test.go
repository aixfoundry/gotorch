package nn

import (
	"testing"

	"github.com/aixfoundry/gotorch"
)

// Batch-6 nn modules: forward hand-checks, parameter registration, and the
// Sequential end-to-end wiring. float32 tol 1e-5 unless noted.

func TestMaxPool2dModule(t *testing.T) {
	m, err := NewMaxPool2d[float32]([2]int{2, 2}, [2]int{0, 0}, 0)
	if err != nil {
		t.Fatal(err)
	}
	// stride defaults to kernel: 2×2 windows over 4×4, first of each wins
	x, _ := gotorch.New([]float32{
		1, 2, 5, 6,
		3, 4, 7, 8,
		9, 10, 13, 14,
		11, 12, 15, 16,
	}, 1, 1, 4, 4)
	out, err := m.Forward(x)
	if err != nil {
		t.Fatal(err)
	}
	if !equalShape(out.Shape(), []int{1, 1, 2, 2}) {
		t.Fatalf("shape %v", out.Shape())
	}
	want := []float32{4, 8, 12, 16}
	for i := range want {
		if absF32(out.Data()[i], want[i]) > 1e-5 {
			t.Fatalf("maxpool[%d]=%v want %v", i, out.Data()[i], want[i])
		}
	}
	// gradient flows to the argmax positions (input needs requires_grad)
	x2, _ := gotorch.New([]float32{
		1, 2, 5, 6,
		3, 4, 7, 8,
		9, 10, 13, 14,
		11, 12, 15, 16,
	}, 1, 1, 4, 4)
	_ = x2.SetRequiresGrad(true)
	out, _ = m.Forward(x2)
	s, _ := out.Sum()
	if err := s.Backward(nil); err != nil {
		t.Fatal(err)
	}
	g := x2.Grad().Data()
	for i, v := range g {
		wantG := float32(0)
		// argmax of each 2×2 window: 5,7,13,15
		if i == 5 || i == 7 || i == 13 || i == 15 {
			wantG = 1
		}
		if absF32(v, wantG) > 1e-5 {
			t.Fatalf("grad[%d]=%v want %v", i, v, wantG)
		}
	}
}

func TestAvgPool2dModule(t *testing.T) {
	t.Run("countIncludePad", func(t *testing.T) {
		m, _ := NewAvgPool2d[float32]([2]int{2, 2}, [2]int{0, 0}, 1, true)
		x, _ := gotorch.New([]float32{1, 2, 3, 4}, 1, 1, 2, 2)
		out, err := m.Forward(x)
		if err != nil {
			t.Fatal(err)
		}
		// padded 4×4, stride 2: each 2×2 window holds one input cell → /4
		want := []float32{0.25, 0.5, 0.75, 1}
		if !equalShape(out.Shape(), []int{1, 1, 2, 2}) {
			t.Fatalf("shape %v", out.Shape())
		}
		for i := range want {
			if absF32(out.Data()[i], want[i]) > 1e-5 {
				t.Fatalf("avg[%d]=%v want %v", i, out.Data()[i], want[i])
			}
		}
	})
	t.Run("excludePad", func(t *testing.T) {
		m, _ := NewAvgPool2d[float32]([2]int{2, 2}, [2]int{0, 0}, 1, false)
		x, _ := gotorch.New([]float32{1, 2, 3, 4}, 1, 1, 2, 2)
		out, err := m.Forward(x)
		if err != nil {
			t.Fatal(err)
		}
		// divisor = in-bounds count: every window sees exactly one cell → 1
		want := []float32{1, 2, 3, 4}
		for i := range want {
			if absF32(out.Data()[i], want[i]) > 1e-5 {
				t.Fatalf("avg[%d]=%v want %v", i, out.Data()[i], want[i])
			}
		}
	})
}

func TestAdaptiveAvgPool2dModule(t *testing.T) {
	m, err := NewAdaptiveAvgPool2d[float32]([2]int{1, 1})
	if err != nil {
		t.Fatal(err)
	}
	x, _ := gotorch.New([]float32{1, 2, 3, 4}, 1, 1, 2, 2)
	out, err := m.Forward(x)
	if err != nil {
		t.Fatal(err)
	}
	if v, _ := out.Item(); absF32(v, 2.5) > 1e-5 {
		t.Fatalf("adaptive mean %v want 2.5", v)
	}
	// 2×2 → 2×3: adaptive column bounds for in=2, out=3 are
	// [0,1),[1,2),[2,2)→[2,2)? No: floor start, ceil end → (0,1),(1,2),(2,2)
	// collapses to the last column only, so col2 averages col 1 again —
	// actually PyTorch adaptive gives widths (1,1,2→clamped)… verified
	// against the root adaptiveBounds formula below.
	m2, _ := NewAdaptiveAvgPool2d[float32]([2]int{2, 3})
	out2, _ := m2.Forward(x)
	// adaptiveBounds: d0=(0,1), d1=(1,2), d2=(2,2)→empty guard → PyTorch
	// uses ceil for end: (0,1),(1,3)? Root formula: start=⌊i·2/3⌋=(0,0,1),
	// end=⌈(i+1)·2/3⌉=(1,2,2) → widths (1,2,1) with starts (0,0,1):
	// col0=[1], col1=[1,2], col2=[2] → rows [1,1.5,2] and [3,3.5,4]
	want := []float32{1, 1.5, 2, 3, 3.5, 4}
	if !equalShape(out2.Shape(), []int{1, 1, 2, 3}) {
		t.Fatalf("shape %v", out2.Shape())
	}
	for i := range want {
		if absF32(out2.Data()[i], want[i]) > 1e-5 {
			t.Fatalf("adaptive2[%d]=%v want %v", i, out2.Data()[i], want[i])
		}
	}
}
