package gotorch

import (
	"errors"
	"math"
	"slices"
	"testing"
)

// enableGradFor wraps a leaf creation with requires_grad=true.
func leafF64(t *testing.T, data []float64, sizes ...int) *Tensor[float64] {
	t.Helper()
	x, err := New(data, sizes...)
	if err != nil {
		t.Fatalf("New: %v", err)
	}
	if err := x.SetRequiresGrad(true); err != nil {
		t.Fatalf("SetRequiresGrad: %v", err)
	}
	return x
}

// requireNoErr fails the test on err.
func requireNoErr(t *testing.T, err error) {
	t.Helper()
	if err != nil {
		t.Fatalf("unexpected error: %v", err)
	}
}

// TestGradModeIsolation resets the global grad flag around each test.
func TestGradModeIsolation(t *testing.T) {
	if !IsGradEnabled() {
		t.Fatal("grad should be enabled by default")
	}
	saved := IsGradEnabled()
	SetGradEnabled(false)
	if IsGradEnabled() {
		t.Fatal("SetGradEnabled(false) had no effect")
	}
	SetGradEnabled(saved)
}

func TestNoGradRestoresMode(t *testing.T) {
	a := leafF64(t, []float64{1, 2}, 2)
	out := NoGrad(func() *Tensor[float64] {
		y, err := a.Mul(a)
		if err != nil {
			t.Fatalf("Mul: %v", err)
		}
		return y
	})
	if out.Impl.GradFn != nil {
		t.Fatal("NoGrad must not build a graph: gradFn != nil")
	}
	if !IsGradEnabled() {
		t.Fatal("NoGrad did not restore the previous mode")
	}
}

func TestNoGradReturnValue(t *testing.T) {
	got := NoGrad(func() int { return 7 })
	if got != 7 {
		t.Fatalf("NoGrad lost the return value: %d", got)
	}
}

func TestSetRequiresGradOnNonLeafErrors(t *testing.T) {
	a := leafF64(t, []float64{2}, 1)
	out, err := a.Exp()
	requireNoErr(t, err)
	err = out.SetRequiresGrad(true)
	if !errors.Is(err, ErrNonLeafSetGrad) {
		t.Fatalf("want ErrNonLeafSetGrad, got %v", err)
	}
}

func TestBackwardNoGradFnErrors(t *testing.T) {
	a, err := New([]float64{1, 2}, 2)
	requireNoErr(t, err)
	err = a.Backward(nil)
	if !errors.Is(err, ErrNoGradFn) {
		t.Fatalf("want ErrNoGradFn, got %v", err)
	}
}

func TestBackwardNonScalarWithoutSeedErrors(t *testing.T) {
	a := leafF64(t, []float64{1, 2, 3}, 3)
	out, err := a.Mul(a)
	requireNoErr(t, err)
	err = out.Backward(nil)
	if !errors.Is(err, ErrNonScalarSeed) {
		t.Fatalf("want ErrNonScalarSeed, got %v", err)
	}
}

func TestBackwardSeedShapeMismatchErrors(t *testing.T) {
	a := leafF64(t, []float64{1, 2, 3}, 3)
	out, err := a.Mul(a)
	requireNoErr(t, err)
	seed, err := Ones[float64](2)
	requireNoErr(t, err)
	err = out.Backward(seed)
	if !errors.Is(err, ErrShapeMismatch) {
		t.Fatalf("want ErrShapeMismatch, got %v", err)
	}
}

// TestGradLazyNil checks Grad() is nil before any backward.
func TestGradLazyNil(t *testing.T) {
	a := leafF64(t, []float64{1}, 1)
	if a.Grad() != nil {
		t.Fatal("Grad must be nil before backward")
	}
}

// TestDiamondAggregatesTwoPaths: c = a*b; d = c+a; loss = d.Sum().
// dLoss/da picks up the direct edge and the diamond path (b+1).
func TestDiamondAggregatesTwoPaths(t *testing.T) {
	a := leafF64(t, []float64{2}, 1)
	b := leafF64(t, []float64{3}, 1)
	c, err := a.Mul(b)
	requireNoErr(t, err)
	d, err := c.Add(a)
	requireNoErr(t, err)
	loss, err := d.Sum()
	requireNoErr(t, err)
	requireNoErr(t, loss.Backward(nil))
	// d/da = b + 1 = 4; d/db = a = 2
	if g := a.Grad().Impl.Data[0]; g != 4 {
		t.Fatalf("diamond d/da = %v, want 4", g)
	}
	if g := b.Grad().Impl.Data[0]; g != 2 {
		t.Fatalf("diamond d/db = %v, want 2", g)
	}
}

// TestBackwardAccumulates: two backwards add into the same leaf Grad
// (PyTorch .grad accumulation semantics).
func TestBackwardAccumulates(t *testing.T) {
	a := leafF64(t, []float64{2}, 1)
	y, err := a.Mul(a) // y = a²
	requireNoErr(t, err)
	loss, err := y.Sum()
	requireNoErr(t, err)
	requireNoErr(t, loss.Backward(nil)) // d/da = 2a = 4
	requireNoErr(t, loss.Backward(nil)) // accumulates → 8
	if g := a.Grad().Impl.Data[0]; g != 8 {
		t.Fatalf("accumulated grad = %v, want 8", g)
	}
}

// TestScalarSeedOnes checks the implicit ones seed for scalar outputs.
func TestScalarSeedOnes(t *testing.T) {
	a := leafF64(t, []float64{5}, 1)
	y, err := a.Exp()
	requireNoErr(t, err)
	loss, err := y.Sum()
	requireNoErr(t, err)
	requireNoErr(t, loss.Backward(nil))
	want := math.Exp(5)
	// 容差 1e-12（poly exp 基线实测差 1e-14 量级：backward = polyExp(5)）。
	if g := a.Grad().Impl.Data[0]; math.Abs(g-want) > 1e-12*math.Abs(want) {
		t.Fatalf("d(exp)/da = %v, want %v", g, want)
	}
}

// TestConstantInputDropsGradient: a requires grad, b is a constant.
func TestConstantInputDropsGradient(t *testing.T) {
	a := leafF64(t, []float64{2, 4}, 2)
	b, err := New([]float64{1, 2}, 2) // constant leaf
	requireNoErr(t, err)
	out, err := a.Mul(b)
	requireNoErr(t, err)
	loss, err := out.Sum()
	requireNoErr(t, err)
	requireNoErr(t, loss.Backward(nil))
	if got := a.Grad().Impl.Data; !slices.Equal(got, []float64{1, 2}) {
		t.Fatalf("const-mul d/da = %v, want [1 2]", got)
	}
	if b.Grad() != nil {
		t.Fatal("constant input must not accumulate a gradient")
	}
}

// TestSumToShapeTable drives the broadcast-reduce primitive directly.
func TestSumToShapeTable(t *testing.T) {
	tests := []struct {
		name  string
		gData []float64
		gSize []int
		want  []float64
		wSize []int
	}{
		{"identity", []float64{1, 2, 3}, []int{3}, []float64{1, 2, 3}, []int{3}},
		{"leadingSum", []float64{1, 2, 3, 4}, []int{2, 2}, []float64{4, 6}, []int{2}},
		{"trailingBroadcastSum", []float64{1, 2, 3, 4}, []int{2, 2}, []float64{3, 7}, []int{2, 1}},
		{"rowSumToRank1", []float64{1, 2, 3, 4, 5, 6}, []int{2, 3}, []float64{5, 7, 9}, []int{3}},
		// 展开支（g 秩更低，右对齐补 1 后逐位复制——torch sum_to_size 只缩
		// 不展，此向是 gotorch 对低秩梯度的容错约定，与 recorded 侧
		// sumToShapeG 的 ones 广播 Mul 逐位一致，探针 2026-12 对拍）。
		{"expandBackScalar", []float64{7}, []int{1}, []float64{7, 7, 7, 7}, []int{2, 2}},
		{"expandBackRank1", []float64{7, 9}, []int{2}, []float64{7, 9, 7, 9, 7, 9}, []int{3, 2}},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			g, err := New(tt.gData, tt.gSize...)
			requireNoErr(t, err)
			out, err := sumToShape(g, tt.wSize)
			requireNoErr(t, err)
			if !slices.Equal(out.Impl.Sizes, tt.wSize) {
				t.Fatalf("shape %v, want %v", out.Impl.Sizes, tt.wSize)
			}
			if !slices.Equal(out.Impl.Data, tt.want) {
				t.Fatalf("values %v, want %v", out.Impl.Data, tt.want)
			}
		})
	}
}

func TestSumToShapeRejectsIncompatible(t *testing.T) {
	g, err := New([]float64{1, 2, 3, 4}, 2, 2)
	requireNoErr(t, err)
	_, err = sumToShape(g, []int{3})
	if !errors.Is(err, ErrShapeMismatch) {
		t.Fatalf("want ErrShapeMismatch, got %v", err)
	}
}

// TestSumToShapeRawMatchesRecorded：裸核 sumToShape 与 createGraph 侧
// sumToShapeG 在同形下逐位一致（二阶对拍：[k]→[n,k] 形态 recorded
// 已验，裸核经探针补验——无 OOB，含 offset-view 输入；2026-12）。
func TestSumToShapeRawMatchesRecorded(t *testing.T) {
	cases := []struct {
		data  []float64
		gSize []int
		tSize []int
	}{
		{[]float64{1, 2, 3, 4, 5, 6}, []int{2, 3}, []int{3}},
		{[]float64{1, 2, 3, 4, 5, 6}, []int{2, 3}, []int{1, 3}},
		{[]float64{7}, []int{1}, []int{2, 2}},
		{[]float64{7, 9}, []int{2}, []int{3, 2}},
	}
	for i, c := range cases {
		g, err := New(c.data, c.gSize...)
		requireNoErr(t, err)
		raw, err := sumToShape(g, c.tSize)
		requireNoErr(t, err)
		rec, err := sumToShapeG(g, c.tSize)
		requireNoErr(t, err)
		if !slices.Equal(raw.Impl.Sizes, rec.Impl.Sizes) {
			t.Fatalf("case %d: raw shape %v, recorded %v", i, raw.Impl.Sizes, rec.Impl.Sizes)
		}
		if !slices.Equal(raw.Impl.Data, rec.Impl.Data) {
			t.Fatalf("case %d: raw %v, recorded %v", i, raw.Impl.Data, rec.Impl.Data)
		}
	}
}

// TestGradFlagFamily: requires_grad_ 薄壳、retain_grad no-op、retains_grad、
// set_data 沿 Set_ 语义。
func TestGradFlagFamily(t *testing.T) {
	x := f64T(t, []float64{1, 2}, 2)
	if err := x.RequiresGradSet(true); err != nil {
		t.Fatal(err)
	}
	if !requiresGradOf(x) {
		t.Fatal("requires_grad_ true")
	}
	x.RetainGrad() // no-op
	if x.RetainsGrad() {
		t.Fatal("leaf retains_grad must be false (torch pin)")
	}
	if err := x.RequiresGradSet(false); err != nil {
		t.Fatal(err)
	}
	// 非 leaf requires_grad_ 报错（torch 探针 "you can only change requires
	// grad flags of leaf variables"）。
	y := fdLeafT([]float64{1, 2}, 2)
	wrong, err := y.Mul(Scalar(2.0))
	if err != nil {
		t.Fatal(err)
	}
	if err := wrong.RequiresGradSet(false); err == nil {
		t.Fatal("non-leaf requires_grad_ must error")
	}
	// 非 leaf retains_grad：本仓库非 leaf 恒 True（doc 差异）。
	if !wrong.RetainsGrad() {
		t.Fatal("non-leaf retains_grad true in this repo")
	}
	// set_data：内容拷贝+形状替换（探针 set_ shape swap (3,)→(2,2)）。
	sd := f64T(t, []float64{0, 0, 0}, 3)
	src := f64T(t, []float64{1, 2, 3, 4}, 2, 2)
	if _, err := sd.SetData(src); err != nil {
		t.Fatal(err)
	}
	if !slices.Equal(sd.Shape(), []int{2, 2}) || !slices.Equal(sd.Data(), []float64{1, 2, 3, 4}) {
		t.Fatalf("set_data %v %v", sd.Shape(), sd.Data())
	}
	// src 修改不影响 sd（内容拷贝语义）。
	src.WriteFlat(0, 99)
	if sd.Data()[0] != 1 {
		t.Fatal("set_data must copy")
	}
}
