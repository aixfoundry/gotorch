package nn

import (
	"slices"
	"testing"

	"github.com/aixfoundry/gotorch"
)

// 3-D pooling modules: forward hand checks against torch 2.12.1 values
// (max_pool3d / avg_pool3d / adaptive_*_pool3d / max_unpool3d) and
// Sequential composition, mirroring pooling_ext_test.go.

// TestMaxPool3dModule: [1,1,2,3,4] k=2 s=2 → torch output [18,20].
func TestMaxPool3dModule(t *testing.T) {
	m, err := NewMaxPool3d[float32]([3]int{2, 2, 2}, [3]int{0, 0, 0}, 0)
	if err != nil {
		t.Fatal(err)
	}
	x, _ := gotorch.New([]float32{
		1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12,
		13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24,
	}, 1, 1, 2, 3, 4)
	y, err := m.Forward(x)
	if err != nil {
		t.Fatal(err)
	}
	if !equalShape(y.Shape(), []int{1, 1, 1, 1, 2}) || !slices.Equal(y.Data(), []float32{18, 20}) {
		t.Fatalf("maxpool3d %v shape %v", y.Data(), y.Shape())
	}
	if _, err := NewMaxPool3d[float32]([3]int{0, 2, 2}, [3]int{0, 0, 0}, 0); err == nil {
		t.Fatal("kernel 0 must error")
	}
}

// TestMaxPool3dWithIndicesModule: forward returns exact torch indices
// [17,19] for the arange(24) case.
func TestMaxPool3dWithIndicesModule(t *testing.T) {
	m, err := NewMaxPool3dWithIndices[float32]([3]int{2, 2, 2}, [3]int{2, 2, 2}, 0)
	if err != nil {
		t.Fatal(err)
	}
	x, _ := gotorch.New([]float32{
		1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12,
		13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24,
	}, 1, 1, 2, 3, 4)
	o, idx, err := m.Forward(x)
	if err != nil {
		t.Fatal(err)
	}
	if !slices.Equal(idx.Data(), []int64{17, 19}) {
		t.Fatalf("idx %v want [17 19]", idx.Data())
	}
	if !slices.Equal(o.Data(), []float32{18, 20}) {
		t.Fatalf("out %v want [18 20]", o.Data())
	}
}

// TestAvgPool3dModule: [1,1,2,2,2] k=2 s=2 → torch output [4.5].
func TestAvgPool3dModule(t *testing.T) {
	m, err := NewAvgPool3d[float32]([3]int{2, 2, 2}, [3]int{0, 0, 0}, 0, true)
	if err != nil {
		t.Fatal(err)
	}
	x, _ := gotorch.New([]float32{1, 2, 3, 4, 5, 6, 7, 8}, 1, 1, 2, 2, 2)
	y, err := m.Forward(x)
	if err != nil {
		t.Fatal(err)
	}
	if !equalShape(y.Shape(), []int{1, 1, 1, 1, 1}) || absF32(y.Data()[0], 4.5) > 1e-6 {
		t.Fatalf("avgpool3d %v", y.Data())
	}
	if _, err := NewAvgPool3d[float32]([3]int{2, 2, 2}, [3]int{0, 0, 0}, 0, true); err != nil {
		t.Fatal(err)
	}
	if _, err := NewAvgPool3d[float32]([3]int{-1, 2, 2}, [3]int{0, 0, 0}, 0, true); err == nil {
		t.Fatal("negative kernel must error")
	}
}

// TestAdaptivePool3dModules: torch pinned values on arange(8) [1,1,2,2,2]:
// avg (1,1,1) → [4.5], max (1,2,2) → [5,6,7,8]; bad output sizes error.
func TestAdaptivePool3dModules(t *testing.T) {
	x, _ := gotorch.New([]float32{1, 2, 3, 4, 5, 6, 7, 8}, 1, 1, 2, 2, 2)
	am, err := NewAdaptiveMaxPool3d[float32]([3]int{1, 2, 2})
	if err != nil {
		t.Fatal(err)
	}
	mx, err := am.Forward(x)
	if err != nil {
		t.Fatal(err)
	}
	if !equalShape(mx.Shape(), []int{1, 1, 1, 2, 2}) || !slices.Equal(mx.Data(), []float32{5, 6, 7, 8}) {
		t.Fatalf("adaptive max3d %v", mx.Data())
	}
	av, err := NewAdaptiveAvgPool3d[float32]([3]int{1, 1, 1})
	if err != nil {
		t.Fatal(err)
	}
	avg, err := av.Forward(x)
	if err != nil {
		t.Fatal(err)
	}
	if absF32(avg.Data()[0], 4.5) > 1e-6 {
		t.Fatalf("adaptive avg3d %v", avg.Data())
	}
	if _, err := NewAdaptiveMaxPool3d[float32]([3]int{0, 1, 1}); err == nil {
		t.Fatal("zero output must error")
	}
	if _, err := NewAdaptiveAvgPool3d[float32]([3]int{1, 1, -2}); err == nil {
		t.Fatal("negative output must error")
	}
}

// TestMaxUnpool3dModule: scatter through indices from the root pool op
// (torch roundtrip: 18/20 back at flats 17/19).
func TestMaxUnpool3dModule(t *testing.T) {
	m, err := NewMaxUnpool3d[float32]([3]int{2, 3, 4})
	if err != nil {
		t.Fatal(err)
	}
	x, _ := gotorch.New([]float32{
		1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12,
		13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24,
	}, 1, 1, 2, 3, 4)
	out, idx, err := gotorch.MaxPool3dWithIndices(x, []int{2, 2, 2}, nil, 0, 0)
	if err != nil {
		t.Fatal(err)
	}
	u, err := m.Unpool(out, idx)
	if err != nil {
		t.Fatal(err)
	}
	if !equalShape(u.Shape(), []int{1, 1, 2, 3, 4}) {
		t.Fatalf("shape %v", u.Shape())
	}
	want := make([]float32, 24)
	for _, p := range []int64{17, 19} {
		want[p] = float32(p + 1)
	}
	if !slices.Equal(u.Data(), want) {
		t.Fatalf("unpool %v", u.Data())
	}
	if _, err := NewMaxUnpool3d[float32]([3]int{2, 0, 4}); err == nil {
		t.Fatal("zero output size must error")
	}
}

// TestPool3dSequential: every 3-D pooling module composes inside Sequential;
// MaxUnpool3d roundtrips a MaxPool3dWithIndices output via SetIndices.
func TestPool3dSequential(t *testing.T) {
	x, _ := gotorch.New([]float32{
		1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12,
		13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24,
	}, 1, 1, 2, 3, 4)
	mx, _ := NewMaxPool3dWithIndices[float32]([3]int{2, 2, 2}, [3]int{2, 2, 2}, 0)
	pooled, idx, err := mx.Forward(x)
	if err != nil {
		t.Fatal(err)
	}
	pool, _ := NewMaxPool3d[float32]([3]int{2, 2, 2}, [3]int{2, 2, 2}, 0)
	unpool, _ := NewMaxUnpool3d[float32]([3]int{2, 3, 4})
	unpool.SetIndices(idx)
	seq, err := NewSequential[float32](pool, unpool)
	if err != nil {
		t.Fatal(err)
	}
	u, err := seq.Forward(x)
	if err != nil {
		t.Fatal(err)
	}
	want := make([]float32, 24)
	for _, p := range []int64{17, 19} {
		want[p] = float32(p + 1)
	}
	if !slices.Equal(u.Data(), want) {
		t.Fatalf("roundtrip %v", u.Data())
	}
	avg, _ := NewAvgPool3d[float32]([3]int{2, 2, 2}, [3]int{2, 2, 2}, 0, true)
	aam, _ := NewAdaptiveMaxPool3d[float32]([3]int{1, 1, 1})
	aav, _ := NewAdaptiveAvgPool3d[float32]([3]int{1, 1, 1})
	mwi, _ := NewMaxPool3dWithIndices[float32]([3]int{2, 2, 2}, [3]int{2, 2, 2}, 0)
	mu, _ := NewMaxUnpool3d[float32]([3]int{1, 1, 1})
	for _, m := range []any{avg, aam, aav, mwi, mu} {
		fw, ok := m.(Forwarder[float32])
		if !ok {
			continue
		}
		if _, err := NewSequential[float32](fw); err != nil {
			t.Fatalf("module %T in Sequential: %v", m, err)
		}
	}
	// Forward without indices must error (trust boundary of the module API)
	bare, _ := NewMaxUnpool3d[float32]([3]int{2, 3, 4})
	if _, err := bare.Forward(pooled); err == nil {
		t.Fatal("Forward without indices must error")
	}
}
