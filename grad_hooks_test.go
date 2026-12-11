package gotorch

// 梯度钩子 + clip_grad_norm_ + retain_graph 语义探针钉值（torch 2.4.0 实测，
// wrapper /home/pana/.local/share/gotorch-pylibs/gotorch-py3）。每个测试对应
// 一条探针结论，期望值优先取探针输出。

import (
	"errors"
	"math"
	"slices"
	"testing"
)

// hookEvents records hook firings in engine order.
type hookEvents struct {
	names []string
	grads []*Tensor[float64]
}

func (h *hookEvents) hook(name string) func(*Tensor[float64]) *Tensor[float64] {
	return func(g *Tensor[float64]) *Tensor[float64] {
		h.names = append(h.names, name)
		h.grads = append(h.grads, g)
		return nil
	}
}

// sumBackward reduces y over dim 0 to a scalar and runs Backward on it.
func sumBackward[T DType](t *testing.T, y *Tensor[T]) {
	t.Helper()
	s, err := y.Sum(0)
	requireNoErr(t, err)
	requireNoErr(t, s.Backward(nil))
}

// leafF32/leafF16 mirror leafF64 for dtype-coverage pins.
func leafF32(t *testing.T, data []float32, sizes ...int) *Tensor[float32] {
	t.Helper()
	x, err := New(data, sizes...)
	if err != nil {
		t.Fatalf("New: %v", err)
	}
	requireNoErr(t, x.SetRequiresGrad(true))
	return x
}

func leafF16(t *testing.T, data []Float16, sizes ...int) *Tensor[Float16] {
	t.Helper()
	x, err := New(data, sizes...)
	if err != nil {
		t.Fatalf("New: %v", err)
	}
	requireNoErr(t, x.SetRequiresGrad(true))
	return x
}

func wantGradF64(t *testing.T, name string, got *Tensor[float64], want []float64) {
	t.Helper()
	if got == nil {
		t.Fatalf("%s: grad is nil", name)
	}
	if !slices.Equal(got.Impl.Data, want) {
		t.Fatalf("%s: grad = %v, want %v", name, got.Impl.Data, want)
	}
}

// 探针(1)(10): hooks fire non-leaf first (incoming grad), leaf last; the
// non-leaf hook sees the gradient w.r.t. that tensor, before its Apply.
func TestGradHookOrderNonLeafBeforeLeaf(t *testing.T) {
	a := leafF64(t, []float64{1, 2}, 2)
	b, err := a.MulS(2)
	requireNoErr(t, err)
	c, err := b.MulS(3)
	requireNoErr(t, err)
	ev := &hookEvents{}
	b.RegisterHook(ev.hook("nonleaf-b"))
	a.RegisterHook(ev.hook("leaf-a"))
	sumBackward(t, c)
	want := []string{"nonleaf-b", "leaf-a"}
	if !slices.Equal(ev.names, want) {
		t.Fatalf("hook order = %v, want %v", ev.names, want)
	}
	wantGradF64(t, "nonleaf-b incoming", ev.grads[0], []float64{3, 3})
	wantGradF64(t, "leaf-a accumulated", ev.grads[1], []float64{6, 6})
}

// 探针(2): hooks on one tensor chain in registration order; each hook's
// return feeds the next.
func TestGradHookChainRegistrationOrder(t *testing.T) {
	h := leafF64(t, []float64{1}, 1)
	y, err := h.MulS(2)
	requireNoErr(t, err)
	order := []string{}
	y.RegisterHook(func(g *Tensor[float64]) *Tensor[float64] {
		order = append(order, "first")
		one, _ := Ones[float64](1)
		sum, err := binaryOp(nil, g, one, arith[float64]().add)
		requireNoErr(t, err)
		return sum
	})
	y.RegisterHook(func(g *Tensor[float64]) *Tensor[float64] {
		order = append(order, "second")
		out, err := g.MulS(100)
		requireNoErr(t, err)
		return out
	})
	sumBackward(t, y)
	if !slices.Equal(order, []string{"first", "second"}) {
		t.Fatalf("chain order = %v, want first→second", order)
	}
	// (1+1)*100 = 200 再乘 mul 的 2 → 400（torch 探针同构钉值: +10 版给 2200）。
	wantGradF64(t, "chained leaf grad", h.Grad(), []float64{400})
}

// 探针(3): a hook's returned gradient replaces the gradient for both the
// node's Apply and further propagation.
func TestGradHookReturnReplacesDownstream(t *testing.T) {
	a := leafF64(t, []float64{1}, 1)
	b, err := a.MulS(3)
	requireNoErr(t, err)
	c, err := b.MulS(4)
	requireNoErr(t, err)
	b.RegisterHook(func(g *Tensor[float64]) *Tensor[float64] {
		out, err := g.MulS(2)
		requireNoErr(t, err)
		return out
	})
	sumBackward(t, c)
	wantGradF64(t, "a.grad", a.Grad(), []float64{24}) // (4*2)*3
}

// 探针(9): a multi-branch leaf hook fires exactly once with the accumulated
// sum (engine buffers leaf grads like torch's InputBuffer).
func TestGradHookLeafFiresOnceWithAccumulated(t *testing.T) {
	a := leafF64(t, []float64{1, 1}, 2)
	ev := &hookEvents{}
	a.RegisterHook(ev.hook("leaf"))
	p1, err := a.MulS(2)
	requireNoErr(t, err)
	p2, err := a.MulS(3)
	requireNoErr(t, err)
	s1, err := p1.Sum(0)
	requireNoErr(t, err)
	s2, err := p2.Sum(0)
	requireNoErr(t, err)
	s, err := s1.Add(s2)
	requireNoErr(t, err)
	requireNoErr(t, s.Backward(nil))
	if len(ev.names) != 1 {
		t.Fatalf("leaf hook fired %d times, want 1", len(ev.names))
	}
	wantGradF64(t, "accumulated incoming", ev.grads[0], []float64{5, 5})
	wantGradF64(t, "a.grad", a.Grad(), []float64{5, 5})
}

// 探针(12): a leaf hook's return value becomes .grad.
func TestGradHookLeafReturnBecomesGrad(t *testing.T) {
	a := leafF64(t, []float64{1, 2}, 2)
	a.RegisterHook(func(g *Tensor[float64]) *Tensor[float64] {
		out, err := g.MulS(10)
		requireNoErr(t, err)
		return out
	})
	y, err := a.MulS(3)
	requireNoErr(t, err)
	sumBackward(t, y)
	wantGradF64(t, "a.grad", a.Grad(), []float64{30, 30})
}

// 探针(13): in-place edits inside a hook propagate even when it returns nil.
func TestGradHookInPlaceEditPropagates(t *testing.T) {
	a := leafF64(t, []float64{1, 2}, 2)
	a.RegisterHook(func(g *Tensor[float64]) *Tensor[float64] {
		for i := range g.Impl.Data {
			g.Impl.Data[i] *= 2
		}
		return nil
	})
	y, err := a.MulS(3)
	requireNoErr(t, err)
	sumBackward(t, y)
	wantGradF64(t, "a.grad", a.Grad(), []float64{6, 6})
}

// 探针(6): Remove stops firing; double Remove is a no-op.
func TestGradHookRemoveStopsFiring(t *testing.T) {
	a := leafF64(t, []float64{1}, 1)
	y, err := a.MulS(2)
	requireNoErr(t, err)
	calls := 0
	handle := y.RegisterHook(func(*Tensor[float64]) *Tensor[float64] { calls++; return nil })
	sumBackward(t, y)
	if calls != 1 {
		t.Fatalf("calls = %d, want 1", calls)
	}
	handle.Remove()
	handle.Remove() // idempotent
	sumBackward(t, y)
	if calls != 1 {
		t.Fatalf("after Remove calls = %d, want still 1", calls)
	}
}

// 探针(5): a hook panic aborts Backward and unwinds to the caller.
func TestGradHookPanicPropagates(t *testing.T) {
	a := leafF64(t, []float64{1}, 1)
	y, err := a.MulS(2)
	requireNoErr(t, err)
	y.RegisterHook(func(*Tensor[float64]) *Tensor[float64] { panic("boom") })
	defer func() {
		r := recover()
		if r != "boom" {
			t.Fatalf("recover = %v, want boom", r)
		}
		if a.Grad() != nil {
			t.Fatal("leaf grad must stay unset after hook panic")
		}
	}()
	_, _ = y.Sum(0)
	_ = y.Backward(nil)
	t.Fatal("Backward must panic through the hook")
}

// 探针(7)+三(retain): the graph is never freed, so repeated Backward runs
// re-fire hooks and reproduce identical gradients (torch retain_graph=True
// semantics are the natural state; no flag exists).
func TestGradHookFiresEachBackward(t *testing.T) {
	a := leafF64(t, []float64{1, 2}, 2)
	y, err := a.MulS(2)
	requireNoErr(t, err)
	calls := 0
	y.RegisterHook(func(*Tensor[float64]) *Tensor[float64] { calls++; return nil })
	sumBackward(t, y)
	first := append([]float64(nil), a.Grad().Impl.Data...)
	a.ZeroGrad()
	sumBackward(t, y)
	if calls != 2 {
		t.Fatalf("hook calls after 2 backwards = %d, want 2", calls)
	}
	wantGradF64(t, "second backward grad", a.Grad(), first)
}

// 探针(14): hook returns must keep the tensor dtype — Go enforces this at
// compile time via the signature; here we pin that f32/f16 hooks work.
func TestGradHookDtypeCoverage(t *testing.T) {
	f32 := leafF32(t, []float32{1, 2}, 2)
	f32.RegisterHook(func(g *Tensor[float32]) *Tensor[float32] {
		out, err := g.MulS(4)
		requireNoErr(t, err)
		return out
	})
	y32, err := f32.MulS(3)
	requireNoErr(t, err)
	sumBackward(t, y32)
	if !slices.Equal(f32.Grad().Impl.Data, []float32{12, 12}) {
		t.Fatalf("f32 grad = %v, want [12 12]", f32.Grad().Impl.Data)
	}

	f16 := leafF16(t, []Float16{F16(1), F16(2)}, 2)
	f16.RegisterHook(func(g *Tensor[Float16]) *Tensor[Float16] {
		out, err := g.MulS(F16(10))
		requireNoErr(t, err)
		return out
	})
	y16, err := f16.MulS(F16(3))
	requireNoErr(t, err)
	sumBackward(t, y16)
	if AsFloat64(f16.Grad().Impl.Data[0]) != 30 || AsFloat64(f16.Grad().Impl.Data[1]) != 30 {
		t.Fatalf("f16 grad = %v/%v, want 30/30",
			AsFloat64(f16.Grad().Impl.Data[0]), AsFloat64(f16.Grad().Impl.Data[1]))
	}
}

// --- clip_grad_norm_（torch 2.4 探针钉值）---

func gradOf(t *testing.T, p *Tensor[float64], data []float64) {
	t.Helper()
	requireNoErr(t, p.SetGrad(data))
}

func wantNearS(t *testing.T, name string, got, want, tol float64) {
	t.Helper()
	if math.Abs(got-want) > tol {
		t.Fatalf("%s = %v, want %v (tol %v)", name, got, want, tol)
	}
}

// 探针: joint total norm across params; scale = maxNorm/(total+1e-6); return
// value is the pre-clip total norm.
func TestClipGradNormScalesJointNorm(t *testing.T) {
	p1 := leafF64(t, []float64{3, 4}, 2)    // grad ‖·‖=5
	p2 := leafF64(t, []float64{1, 2, 2}, 3) // grad ‖·‖=3
	requireNoErr(t, p1.SetGrad([]float64{3, 4}))
	requireNoErr(t, p2.SetGrad([]float64{1, 2, 2}))
	total, err := ClipGradNorm([]*Tensor[float64]{p1, p2}, 4)
	requireNoErr(t, err)
	wantNearS(t, "total", total, math.Sqrt(34), 1e-12)
	scale := 4 / (math.Sqrt(34) + 1e-6)
	for i, want := range []float64{3 * scale, 4 * scale} {
		wantNearS(t, "p1.grad", p1.Grad().Impl.Data[i], want, 1e-12)
	}
	for i, want := range []float64{1, 2, 2} {
		wantNearS(t, "p2.grad", p2.Grad().Impl.Data[i], want*scale, 1e-12)
	}
}

// 探针: total < max leaves grads untouched; total == max still rescales by
// m/(m+1e-6) (coef < 1).
func TestClipGradNormBelowAndAtBoundary(t *testing.T) {
	p := leafF64(t, []float64{1, 1}, 2)
	requireNoErr(t, p.SetGrad([]float64{1, 1}))
	total, err := ClipGradNorm([]*Tensor[float64]{p}, 2)
	requireNoErr(t, err)
	wantNearS(t, "total", total, math.Sqrt2, 1e-12)
	if !slices.Equal(p.Grad().Impl.Data, []float64{1, 1}) {
		t.Fatalf("below max: grad = %v, want unchanged", p.Grad().Impl.Data)
	}
	total, err = ClipGradNorm([]*Tensor[float64]{p}, math.Sqrt2)
	requireNoErr(t, err)
	wantNearS(t, "total at boundary", total, math.Sqrt2, 1e-12)
	scale := math.Sqrt2 / (math.Sqrt2 + 1e-6)
	wantNearS(t, "grad at boundary", p.Grad().Impl.Data[0], scale, 1e-12)
}

// 探针: norm_type 1 / +Inf / -Inf shapes.
func TestClipGradNormNormTypes(t *testing.T) {
	p := leafF64(t, []float64{3, 4}, 2)
	requireNoErr(t, p.SetGrad([]float64{3, 4}))
	total, err := ClipGradNormWith([]*Tensor[float64]{p}, 0.5, 1, false)
	requireNoErr(t, err)
	wantNearS(t, "L1 total", total, 7, 1e-12)
	wantNearS(t, "L1 scaled", p.Grad().Impl.Data[0], 3*(0.5/(7+1e-6)), 1e-12)

	p2 := leafF64(t, []float64{1}, 1)
	requireNoErr(t, p2.SetGrad([]float64{5}))
	total, err = ClipGradNormWith([]*Tensor[float64]{p2}, 10, math.Inf(1), false)
	requireNoErr(t, err)
	if total != 5 {
		t.Fatalf("L∞ total = %v, want 5", total)
	}
	if !slices.Equal(p2.Grad().Impl.Data, []float64{5}) {
		t.Fatalf("L∞ no-clip grad = %v", p2.Grad().Impl.Data)
	}
	total, err = ClipGradNormWith([]*Tensor[float64]{p2}, 10, math.Inf(-1), false)
	requireNoErr(t, err)
	if total != 5 {
		t.Fatalf("L-∞ total = %v, want 5", total)
	}
}

// 探针: nil-grad params are skipped; all-nil → total 0, no error.
func TestClipGradNormSkipsNilGrads(t *testing.T) {
	p1 := leafF64(t, []float64{3, 4}, 2)
	p2 := leafF64(t, []float64{1, 2}, 2)
	requireNoErr(t, p1.SetGrad([]float64{3, 4})) // p2.grad stays nil
	total, err := ClipGradNorm([]*Tensor[float64]{p1, p2}, 1)
	requireNoErr(t, err)
	wantNearS(t, "total", total, 5, 1e-12)
	if p2.Grad() != nil {
		t.Fatal("nil-grad param must stay nil")
	}
	total, err = ClipGradNorm([]*Tensor[float64]{p2}, 1)
	requireNoErr(t, err)
	if total != 0 {
		t.Fatalf("all-nil total = %v, want 0", total)
	}
	total, err = ClipGradNorm([]*Tensor[float64]{}, 1)
	requireNoErr(t, err)
	if total != 0 {
		t.Fatalf("empty list total = %v, want 0", total)
	}
}

// 探针: error_if_nonfinite errors on non-finite totals; without the flag a
// NaN total leaves grads untouched (NaN < 1 false) and +Inf total scales by
// zero (grad ×0; Inf ×0 = NaN, IEEE — torch 同值).
func TestClipGradNormNonFinite(t *testing.T) {
	pinf := leafF64(t, []float64{1}, 1)
	pok := leafF64(t, []float64{1}, 1)
	requireNoErr(t, pinf.SetGrad([]float64{math.Inf(1)}))
	requireNoErr(t, pok.SetGrad([]float64{1}))
	_, err := ClipGradNormWith([]*Tensor[float64]{pinf, pok}, 1, 2, true)
	if !errors.Is(err, ErrNonFiniteGrad) {
		t.Fatalf("want ErrNonFiniteGrad, got %v", err)
	}
	_, err = ClipGradNormWith([]*Tensor[float64]{pinf, pok}, 1, 2, false)
	requireNoErr(t, err)
	if pok.Grad().Impl.Data[0] != 0 {
		t.Fatalf("finite grad under +Inf total = %v, want 0", pok.Grad().Impl.Data[0])
	}
	if !math.IsNaN(pinf.Grad().Impl.Data[0]) {
		t.Fatalf("inf grad under +Inf total = %v, want NaN", pinf.Grad().Impl.Data[0])
	}
	pnan := leafF64(t, []float64{1}, 1)
	requireNoErr(t, pnan.SetGrad([]float64{math.NaN()}))
	total, err := ClipGradNormWith([]*Tensor[float64]{pnan}, 1, 2, false)
	requireNoErr(t, err)
	if !math.IsNaN(total) {
		t.Fatalf("NaN total = %v", total)
	}
	if !math.IsNaN(pnan.Grad().Impl.Data[0]) {
		t.Fatal("NaN grad must stay untouched")
	}
}

// f32 钉值（容差按 dtype 显式写）: scale formula on f32 grads.
func TestClipGradNormF32(t *testing.T) {
	p := leafF32(t, []float32{1, 2}, 2)
	requireNoErr(t, p.SetGrad([]float32{3, 4}))
	total, err := ClipGradNorm([]*Tensor[float32]{p}, 1)
	requireNoErr(t, err)
	wantNearS(t, "f32 total", total, 5, 1e-6)
	scale := float32(1 / (5 + 1e-6))
	wantNearS(t, "f32 grad", float64(p.Grad().Impl.Data[0]), float64(3*scale), 1e-5)
}

// f16 钩子/裁剪 dtype 无关性抽查（红线：f32+f64+f16 覆盖）。
func TestClipGradNormF16(t *testing.T) {
	p := leafF16(t, []Float16{F16(3), F16(4)}, 2)
	requireNoErr(t, p.SetGrad([]Float16{F16(3), F16(4)}))
	total, err := ClipGradNorm([]*Tensor[Float16]{p}, 1)
	requireNoErr(t, err)
	wantNearS(t, "f16 total", total, 5, 1e-6)
	// f16 RNE: 3*(1/5) = 0.6 落在 f16 可精确邻域内, 容差放宽到 0.01。
	wantNearS(t, "f16 grad", AsFloat64(p.Grad().Impl.Data[0]), 0.6, 0.01)
}

// SetGrad seeds a leaf's gradient directly (torch grad_ assignment; engine
// AccumulateGrad stores contiguous tensors, so this keeps the same layout).
func (t *Tensor[T]) SetGrad(data []T) error {
	g, err := New(data, t.Impl.Sizes...)
	if err != nil {
		return err
	}
	t.Impl.Grad = g
	return nil
}

// TestLeakyReLUTSlopeCreateGraph: T-slope LeakyReLU backward 与二阶（torch 探针）。
func TestLeakyReLUTSlopeCreateGraph(t *testing.T) {
	g, _ := tensorFrom([]float64{0.2578203682561862, 0.16833973297496307, -0.2648017508152366, 1.6984974559866777, -0.23266759487777053}, []int{5})
	x, _ := tensorFrom([]float64{-2.0, -0.5, 0.0, 1.0, 3.0}, []int{5})
	if err := x.SetRequiresGrad(true); err != nil {
		t.Fatal(err)
	}
	y, err := x.LeakyReLU(fromFloat64[float64](0.25))
	if err != nil {
		t.Fatal(err)
	}
	SetCreateGraph(true)
	defer SetCreateGraph(false)
	if err := y.Backward(g); err != nil {
		t.Fatal(err)
	}
	// gx = seed·slope（x<0 支），x≥0 支 = seed（torch g·mask 同语义）
	gx := []float64{0.06445509206404655, 0.04208493324374077, -0.2648017508152366, 1.6984974559866777, -0.23266759487777053}
	for i, want := range gx {
		if got := x.Impl.Grad.Data()[i]; got != want {
			t.Fatalf("gx[%d]=%v want %v", i, got, want)
		}
	}
	if x.Impl.Grad.Impl.GradFn == nil {
		t.Fatal("createGraph: grad should retain graph")
	}
	// 二阶 = 0（slope 常数槽，torch 探针零）
	seed, err := tensorFrom([]float64{0.2578, 0.2578, 0.2578, 0.2578, 0.2578}, []int{5})
	if err != nil {
		t.Fatal(err)
	}
	if err := x.Impl.Grad.Backward(seed); err != nil {
		t.Fatal(err)
	}
	for i := range 5 {
		if got := x.Impl.Grad.Impl.Grad.Data()[i]; got != 0 {
			t.Fatalf("d2[%d]=%v want 0", i, got)
		}
	}
}
