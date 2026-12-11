package nn

import (
	"slices"
	"testing"

	"github.com/aixfoundry/gotorch"
)

// Module-level forward hooks (torch 2.4 probe semantics, pinned here):
// pre hooks run in registration order before Forward and a non-nil return
// replaces the input entering Forward; forward hooks run in registration
// order after Forward, chain over each other's replacements, and a non-nil
// return replaces the output reaching the caller and parent containers;
// nil returns keep the value; handles remove idempotently; every Call
// fires again; hook panics propagate; nested containers fire children
// depth-first before the container's own forward hooks.

// newX2x is the shared input [[1,-2],[3,-4]].
func newX2x[T gotorch.DType](t *testing.T) *gotorch.Tensor[T] {
	t.Helper()
	raw := []float64{1, -2, 3, -4}
	d := make([]T, len(raw))
	for i, v := range raw {
		d[i] = gotorch.FromFloat64[T](v)
	}
	x, err := gotorch.New(d, 2, 2)
	if err != nil {
		t.Fatal(err)
	}
	return x
}

// twiceHook is a pre hook returning input*2 (elementwise on the flat data).
func twiceHook[T gotorch.DType](m *Module[T], in *gotorch.Tensor[T]) *gotorch.Tensor[T] {
	return scale2x(in)
}

// scaleHook builds a forward hook returning output*s.
func scaleHook[T gotorch.DType](s T, log *[]string) ForwardHook[T] {
	return func(m *Module[T], _, out *gotorch.Tensor[T]) *gotorch.Tensor[T] {
		d := out.Data()
		o := make([]T, len(d))
		for i := range d {
			o[i] = scaleT(d[i], toF64(s))
		}
		w, _ := gotorch.New(o, out.Shape()...)
		return w
	}
}

// TestModulePreHookModifiesInput: the pre hook's replacement enters Forward
// (torch probe: m(pre(x)) == plain m(x*2)).
func TestModulePreHookModifiesInput(t *testing.T) {
	for _, tt := range []struct {
		name string
		run  func(t *testing.T)
	}{
		{"f32", func(t *testing.T) {
			l, _ := NewLinear[float32](2, 2, false)
			l.RegisterForwardPreHook(twiceHook[float32])
			x := newX2x[float32](t)
			got, err := Call[float32](l, x)
			if err != nil {
				t.Fatal(err)
			}
			want, _ := l.Forward(scale2x(x))
			if !slices.Equal(got.Data(), want.Data()) {
				t.Fatalf("got %v want %v", got.Data(), want.Data())
			}
		}},
		{"f64", func(t *testing.T) {
			l, _ := NewLinear[float64](2, 2, false)
			l.RegisterForwardPreHook(twiceHook[float64])
			x := newX2x[float64](t)
			got, err := Call(l, x)
			if err != nil {
				t.Fatal(err)
			}
			want, _ := l.Forward(scale2x(x))
			if !slices.Equal(got.Data(), want.Data()) {
				t.Fatalf("got %v want %v", got.Data(), want.Data())
			}
		}},
	} {
		t.Run(tt.name, tt.run)
	}
}

// scale2x returns a new tensor with the flat data doubled (test helper).
func scale2x[T gotorch.DType](x *gotorch.Tensor[T]) *gotorch.Tensor[T] {
	d := x.Data()
	o := make([]T, len(d))
	for i := range d {
		o[i] = scaleT(d[i], 2)
	}
	w, _ := gotorch.New(o, x.Shape()...)
	return w
}

// TestModuleForwardHookModifiesOutputAndChains: caller (and parent containers)
// see the replaced output; a second hook sees the first hook's replacement.
func TestModuleForwardHookModifiesOutputAndChains(t *testing.T) {
	l, _ := NewLinear[float32](2, 2, true)
	base, _ := l.Forward(newX2x[float32](t))
	var seen []float32
	l.RegisterForwardHook(scaleHook[float32](10, nil))
	l.RegisterForwardHook(func(m *Module[float32], _, out *gotorch.Tensor[float32]) *gotorch.Tensor[float32] {
		seen = out.Data()
		return nil // torch probe: nil keeps the chained value
	})
	got, err := Call(l, newX2x[float32](t))
	if err != nil {
		t.Fatal(err)
	}
	for i := range seen {
		if want := base.Data()[i] * 10; seen[i] != want {
			t.Fatalf("chained hook saw %v, want %v", seen, want)
		}
	}
	for i := range got.Data() {
		if want := base.Data()[i] * 10; got.Data()[i] != want {
			t.Fatalf("caller got %v, want %v", got.Data(), want)
		}
	}
}

// TestModuleHookOrder: pre1, pre2 → Forward → fh1, fh2 (registration order;
// torch probe: ['pre1','pre2','fh1','fh2']).
func TestModuleHookOrder(t *testing.T) {
	l, _ := NewLinear[float32](2, 2, false)
	var order []string
	log := func(tag string) ForwardPreHook[float32] {
		return func(*Module[float32], *gotorch.Tensor[float32]) *gotorch.Tensor[float32] {
			order = append(order, tag)
			return nil
		}
	}
	l.RegisterForwardPreHook(log("pre1"))
	l.RegisterForwardPreHook(log("pre2"))
	l.RegisterForwardHook(func(m *Module[float32], _, _ *gotorch.Tensor[float32]) *gotorch.Tensor[float32] {
		order = append(order, "fh1")
		return nil
	})
	l.RegisterForwardHook(func(m *Module[float32], _, _ *gotorch.Tensor[float32]) *gotorch.Tensor[float32] {
		order = append(order, "fh2")
		return nil
	})
	if _, err := Call(l, newX2x[float32](t)); err != nil {
		t.Fatal(err)
	}
	if !slices.Equal(order, []string{"pre1", "pre2", "fh1", "fh2"}) {
		t.Fatalf("order %v", order)
	}
}

// TestModuleHookNilPreKeepsInput: a nil-returning pre hook forwards the
// original input (torch probe: None return keeps it).
func TestModuleHookNilPreKeepsInput(t *testing.T) {
	l, _ := NewLinear[float32](2, 2, false)
	l.RegisterForwardPreHook(func(*Module[float32], *gotorch.Tensor[float32]) *gotorch.Tensor[float32] {
		return nil
	})
	x := newX2x[float32](t)
	got, err := Call(l, x)
	if err != nil {
		t.Fatal(err)
	}
	want, _ := l.Forward(x)
	if !slices.Equal(got.Data(), want.Data()) {
		t.Fatalf("got %v want %v", got.Data(), want.Data())
	}
}

// TestModuleHookRemoveAndRefire: remove is idempotent (double Remove ok,
// torch probe), removed hooks stop firing, remaining hooks fire on every
// later Call.
func TestModuleHookRemoveAndRefire(t *testing.T) {
	l, _ := NewLinear[float32](2, 2, false)
	var n int
	h := l.RegisterForwardHook(func(m *Module[float32], _, _ *gotorch.Tensor[float32]) *gotorch.Tensor[float32] {
		n++
		return nil
	})
	for range 2 { // fires on every call
		if _, err := Call(l, newX2x[float32](t)); err != nil {
			t.Fatal(err)
		}
	}
	if n != 2 {
		t.Fatalf("n=%d", n)
	}
	h.Remove()
	h.Remove() // idempotent
	if _, err := Call(l, newX2x[float32](t)); err != nil {
		t.Fatal(err)
	}
	if n != 2 {
		t.Fatalf("hook fired after remove: n=%d", n)
	}
}

// TestModuleHookPanicPropagates: a panicking hook unwinds Call (torch raises
// out of the forward).
func TestModuleHookPanicPropagates(t *testing.T) {
	l, _ := NewLinear[float32](2, 2, false)
	l.RegisterForwardHook(func(m *Module[float32], _, _ *gotorch.Tensor[float32]) *gotorch.Tensor[float32] {
		panic("hook boom")
	})
	defer func() {
		if r := recover(); r != "hook boom" {
			t.Fatalf("recover %v", r)
		}
	}()
	_, _ = Call(l, newX2x[float32](t))
}

// TestSequentialHookDepthFirstOrder: with outer=Seq(inner=Seq(l1,l2), l3),
// torch probe order is 0.0, 0.1, 0, 1 — children before the container's own
// forward hooks, the container's pre hooks before its children.
func TestSequentialHookDepthFirstOrder(t *testing.T) {
	l1, _ := NewLinear[float32](2, 2, false)
	l2, _ := NewLinear[float32](2, 2, false)
	l3, _ := NewLinear[float32](2, 2, false)
	inner, _ := NewSequential[float32](l1, l2)
	outer, _ := NewSequential[float32](inner, l3)
	var order []string
	tag := func(name string) ForwardHook[float32] {
		return func(m *Module[float32], _, _ *gotorch.Tensor[float32]) *gotorch.Tensor[float32] {
			order = append(order, name)
			return nil
		}
	}
	l1.RegisterForwardHook(tag("0.0"))
	l2.RegisterForwardHook(tag("0.1"))
	inner.RegisterForwardHook(tag("0"))
	l3.RegisterForwardHook(tag("1"))
	outer.RegisterForwardPreHook(func(*Module[float32], *gotorch.Tensor[float32]) *gotorch.Tensor[float32] {
		order = append(order, "pre-outer")
		return nil
	})
	if _, err := Call(outer, newX2x[float32](t)); err != nil {
		t.Fatal(err)
	}
	if !slices.Equal(order, []string{"pre-outer", "0.0", "0.1", "0", "1"}) {
		t.Fatalf("order %v", order)
	}
}

// TestSequentialHookOutputReachesParent: a stage's output replacement is what
// the next stage (and the caller) receives.
func TestSequentialHookOutputReachesParent(t *testing.T) {
	l1, _ := NewLinear[float32](2, 2, false)
	relu := NewReLU[float32]()
	seq, _ := NewSequential[float32](l1, relu)
	base, _ := l1.Forward(newX2x[float32](t))
	l1.RegisterForwardHook(scaleHook[float32](3, nil))
	got, err := seq.Forward(newX2x[float32](t))
	if err != nil {
		t.Fatal(err)
	}
	for i := range got.Data() {
		if want := max(base.Data()[i]*3, 0); got.Data()[i] != want { // ReLU consumed the replaced output
			t.Fatalf("got %v want %v", got.Data(), want)
		}
	}
}

// TestContainerStageHooksFire: ModuleList and ModuleDict hops run stage hooks
// too.
func TestContainerStageHooksFire(t *testing.T) {
	l, _ := NewLinear[float32](2, 2, false)
	base, _ := l.Forward(newX2x[float32](t))
	l.RegisterForwardHook(scaleHook[float32](5, nil))
	lst, _ := NewModuleList[float32](l)
	got, err := lst.Forward(newX2x[float32](t))
	if err != nil {
		t.Fatal(err)
	}
	for i := range got.Data() {
		if want := base.Data()[i] * 5; got.Data()[i] != want {
			t.Fatalf("ModuleList got %v want %v", got.Data(), want)
		}
	}
	d, _ := NewModuleDict[float32](map[string]Forwarder[float32]{"a": l})
	got, err = d.Forward(newX2x[float32](t))
	if err != nil {
		t.Fatal(err)
	}
	for i := range got.Data() {
		if want := base.Data()[i] * 5; got.Data()[i] != want {
			t.Fatalf("ModuleDict got %v want %v", got.Data(), want)
		}
	}
}

// TestCallNoHookPassthrough: with no hooks registered Call is a bare Forward
// passthrough — byte-identical results (zero-change red line).
func TestCallNoHookPassthrough(t *testing.T) {
	l32, _ := NewLinear[float32](2, 2, true)
	x32 := newX2x[float32](t)
	direct, _ := l32.Forward(x32)
	viaCall, err := Call(l32, x32)
	if err != nil {
		t.Fatal(err)
	}
	if !slices.Equal(direct.Data(), viaCall.Data()) {
		t.Fatalf("f32 got %v want %v", viaCall.Data(), direct.Data())
	}
	l64, _ := NewLinear[float64](2, 2, true)
	x64 := newX2x[float64](t)
	direct64, _ := l64.Forward(x64)
	viaCall64, err := Call(l64, x64)
	if err != nil {
		t.Fatal(err)
	}
	if !slices.Equal(direct64.Data(), viaCall64.Data()) {
		t.Fatalf("f64 got %v want %v", viaCall64.Data(), direct64.Data())
	}
}
