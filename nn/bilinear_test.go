package nn

import (
	"math"
	"slices"
	"testing"

	"github.com/aixfoundry/gotorch"
	"github.com/aixfoundry/gotorch/nn/initx"
)

// mustF64 builds a float64 tensor (test-local helper).
func mustF64(t *testing.T, data []float64, size ...int) *gotorch.Tensor[float64] {
	t.Helper()
	x, err := gotorch.New(append([]float64{}, data...), size...)
	if err != nil {
		t.Fatal(err)
	}
	return x
}

// mustF64G builds a float64 requires-grad leaf.
func mustF64G(t *testing.T, data []float64, size ...int) *gotorch.Tensor[float64] {
	t.Helper()
	x := mustF64(t, data, size...)
	if err := x.SetRequiresGrad(true); err != nil {
		t.Fatal(err)
	}
	return x
}

func eqF64(a, b []float64, tol float64) bool {
	if len(a) != len(b) {
		return false
	}
	for i := range a {
		if math.Abs(a[i]-b[i]) > tol {
			return false
		}
	}
	return true
}

// TestBilinearModuleForward: torch 2.12.1 F.bilinear pinned values through
// the module (weights overwritten to the pin).
func TestBilinearModuleForward(t *testing.T) {
	m, err := NewBilinear[float64](3, 4, 2, true)
	if err != nil {
		t.Fatal(err)
	}
	for i := range 24 {
		m.weight.Data()[i] = float64(i)*0.1 - 0.5
	}
	copy(m.bias.Data(), []float64{0.1, -0.2})
	x1 := mustF64(t, []float64{1, 2, 3, 4, 5, 6}, 2, 3)
	x2 := mustF64(t, []float64{10, 11, 12, 13, 14, 15, 16, 17}, 2, 4)
	y, err := m.Forward(x1, x2)
	if err != nil {
		t.Fatal(err)
	}
	want := []float64{53.7, 384.6, 103.7, 1219.4}
	if !eqF64(y.Data(), want, 1e-9) {
		t.Fatalf("forward %v want %v", y.Data(), want)
	}
}

// TestBilinearModuleGradients: torch-pinned gradient values via an MSE-like
// loss Σ(y−t)²; module parameters receive grads through the graph.
func TestBilinearModuleGradients(t *testing.T) {
	initx.SetSeed(3)
	m, err := NewBilinear[float64](3, 4, 2, true)
	if err != nil {
		t.Fatal(err)
	}
	for i := range 24 {
		m.weight.Data()[i] = float64(i)*0.1 - 0.5
	}
	copy(m.bias.Data(), []float64{0.1, -0.2})
	x1 := mustF64G(t, []float64{1, 2, 3, 4, 5, 6}, 2, 3)
	x2 := mustF64G(t, []float64{10, 11, 12, 13, 14, 15, 16, 17}, 2, 4)
	y, err := m.Forward(x1, x2)
	if err != nil {
		t.Fatal(err)
	}
	tgt := mustF64(t, []float64{1, 0, 0, 1}, 2, 2)
	d, err := y.Sub(tgt)
	if err != nil {
		t.Fatal(err)
	}
	d2, err := d.Mul(d)
	if err != nil {
		t.Fatal(err)
	}
	loss, err := d2.Sum()
	if err != nil {
		t.Fatal(err)
	}
	if err := loss.Backward(nil); err != nil {
		t.Fatal(err)
	}
	gx1 := []float64{28816.08, 44908.72, 61001.36, 125240.88, 190817.04, 256393.2}
	gx2 := []float64{5713.16, 6237.92, 6762.68, 7287.44, 42011.46, 45977.76, 49944.06, 53910.36}
	gb := []float64{312.80000000000007, 3206.0000000000005}
	if !eqF64(m.bias.Grad().Data(), gb, 1e-6) {
		t.Fatalf("gb %v want %v", m.bias.Grad().Data(), gb)
	}
	// x1/x2 梯度抽查（torch pin 全量太长，取首尾各一）。
	g := x1.Grad().Data()
	if math.Abs(g[0]-gx1[0]) > 1e-6 || math.Abs(g[5]-gx1[5]) > 1e-6 {
		t.Fatalf("gx1 %v want[0]=%v want[5]=%v", g, gx1[0], gx1[5])
	}
	g2 := x2.Grad().Data()
	if math.Abs(g2[0]-gx2[0]) > 1e-6 || math.Abs(g2[7]-gx2[7]) > 1e-6 {
		t.Fatalf("gx2 %v want[0]=%v want[7]=%v", g2, gx2[0], gx2[7])
	}
	// weight 梯度抽查。
	gw := m.weight.Grad().Data()
	wantW0 := 12668.400000000003
	wantW23 := 278552.4
	if math.Abs(gw[0]-wantW0) > 1e-6 || math.Abs(gw[23]-wantW23) > 1e-6 {
		t.Fatalf("gw[0]=%v gw[23]=%v want %v/%v", gw[0], gw[23], wantW0, wantW23)
	}
}

// TestBilinearModuleInit: kaiming_uniform_(W, a=√5) 与 bias U(±1/√fan_in)
// 的分布界（torch linear.py reset_parameters）；fan_in = in1·in2。
func TestBilinearModuleInit(t *testing.T) {
	initx.SetSeed(11)
	m, err := NewBilinear[float32](3, 4, 2, true)
	if err != nil {
		t.Fatal(err)
	}
	// kaiming uniform 上界 = gain·sqrt(3/fan_in)，gain=sqrt(2/(1+a²))=1/√6（a=√5）。
	// torch linear.py: bound = sqrt(6/((1+a²)·fan_in)) = sqrt(6/(6·12)) = sqrt(1/12)。
	wBound := 1 / math.Sqrt(12)
	for _, v := range m.weight.Data() {
		if math.Abs(float64(v)) > wBound+1e-6 {
			t.Fatalf("weight %v beyond kaiming bound %v", v, wBound)
		}
	}
	bBound := 1 / math.Sqrt(12)
	for _, v := range m.bias.Data() {
		if math.Abs(float64(v)) > bBound+1e-6 {
			t.Fatalf("bias %v beyond bound %v", v, bBound)
		}
	}
	// 参数已注册且 requiresGrad。
	names := []string{}
	for name := range m.Parameters() {
		names = append(names, name)
	}
	slices.Sort(names)
	if !slices.Equal(names, []string{"bias", "weight"}) {
		t.Fatalf("params %v", names)
	}
	// requiresGrad 的直接探针：反传后应有 grad 字段。
	x1f := mustF32(t, []float32{1, 2, 3, 4, 5, 6}, 2, 3)
	x2f := mustF32(t, make([]float32, 8), 2, 4)
	y0, err := m.Forward(x1f, x2f)
	if err != nil {
		t.Fatal(err)
	}
	l0, err := y0.Sum()
	if err != nil {
		t.Fatal(err)
	}
	if err := l0.Backward(nil); err != nil {
		t.Fatal(err)
	}
	if m.Weight().Grad() == nil {
		t.Fatal("weight grad missing after backward")
	}
	// no-bias 形态。
	mb, err := NewBilinear[float32](3, 4, 2, false)
	if err != nil {
		t.Fatal(err)
	}
	if mb.Bias() != nil {
		t.Fatal("bias should be nil")
	}
}

// TestFoldModule: Fold/Unfold modules against the root ops (torch pins).
func TestFoldModule(t *testing.T) {
	f, err := NewFold[float64]([2]int{4, 4}, [2]int{2, 2}, [2]int{1, 1}, [2]int{0, 0}, [2]int{1, 1})
	if err != nil {
		t.Fatal(err)
	}
	u, err := NewUnfold[float64]([2]int{2, 2}, [2]int{1, 1}, [2]int{0, 0}, [2]int{1, 1})
	if err != nil {
		t.Fatal(err)
	}
	data := make([]float64, 72)
	for i := range data {
		data[i] = float64(i)
	}
	x := mustF64(t, data, 1, 8, 9)
	y, err := f.Forward(x)
	if err != nil {
		t.Fatal(err)
	}
	want := []float64{
		0, 10, 12, 11, 21, 62, 66, 43, 27, 74, 78, 49, 24, 58, 60, 35,
		36, 82, 84, 47, 93, 206, 210, 115, 99, 218, 222, 121, 60, 130, 132, 71}
	if !eqF64(y.Data(), want, 1e-9) {
		t.Fatalf("fold %v", y.Data())
	}
	// Unfold(im2col) → Fold 往返（torch F.unfold/F.fold 一致性）。
	img := mustF64(t, []float64{1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16}, 1, 1, 4, 4)
	cols, err := u.Forward(img)
	if err != nil {
		t.Fatal(err)
	}
	if !slices.Equal(cols.Shape(), []int{1, 4, 9}) {
		t.Fatalf("unfold shape %v", cols.Shape())
	}
	back, err := f.Forward(cols)
	if err != nil {
		t.Fatal(err)
	}
	wantRT := []float64{1, 4, 6, 4, 10, 24, 28, 16, 18, 40, 44, 24, 13, 28, 30, 16}
	if !eqF64(back.Data(), wantRT, 1e-9) {
		t.Fatalf("roundtrip %v", back.Data())
	}
	// 错误路径：L 不匹配。
	bad := mustF64(t, make([]float64, 56), 1, 8, 7)
	if _, err := f.Forward(bad); err == nil {
		t.Fatal("L mismatch should error")
	}
	// 模块形状校验在构造期。
	if _, err := NewFold[float64]([2]int{4, 4}, [2]int{0, 2}, [2]int{1, 1}, [2]int{0, 0}, [2]int{1, 1}); err == nil {
		t.Fatal("kernel 0 should error")
	}
}
