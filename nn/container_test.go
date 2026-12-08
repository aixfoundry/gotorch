package nn

import (
	"slices"
	"strconv"
	"testing"

	"github.com/aixfoundry/gotorch"
)

// Container modules (container.py): forward values, registry traversal with
// named prefixes, insert renumbering, and a Sequential end-to-end path.
func TestModuleList(t *testing.T) {
	l, err := NewModuleList[float32](NewReLU[float32](), NewSigmoid[float32](), NewReLU[float32]())
	if err != nil {
		t.Fatal(err)
	}

	t.Run("childKeysAndOrder", func(t *testing.T) {
		want := []string{"0", "1", "2"}
		var got []string
		for name := range l.Modules() {
			if name != "" {
				got = append(got, name)
			}
		}
		if !slices.Equal(got, want) {
			t.Fatalf("child keys %v want %v", got, want)
		}
		// Iter yields the same children in index order (self excluded)
		var itered []string
		for m := range l.Iter() {
			for name, c := range l.Module.children {
				if c == m {
					itered = append(itered, name)
				}
			}
		}
		if !slices.Equal(itered, want) {
			t.Fatalf("Iter order %v want %v", itered, want)
		}
	})

	t.Run("insertRenumbers", func(t *testing.T) {
		if err := l.Insert(1, NewSigmoid[float32]()); err != nil {
			t.Fatal(err)
		}
		if l.Len() != 4 {
			t.Fatalf("len %d want 4", l.Len())
		}
		want := []string{"0", "1", "2", "3"}
		var got []string
		for name := range l.Modules() {
			if name != "" {
				got = append(got, name)
			}
		}
		if !slices.Equal(got, want) {
			t.Fatalf("after insert keys %v want %v", got, want)
		}
		// list is now relu,sigmoid,sigmoid,relu (four stages); x=(1,−1):
		// relu(1)=1 → σ(1)≈0.7310586 → σ(σ(1))≈0.6750375
		// relu(−1)=0 → σ(0)=0.5 → σ(0.5)≈0.6224593
		x, _ := gotorch.New([]float32{1, -1}, 1, 2)
		out, err := l.Forward(x)
		if err != nil {
			t.Fatal(err)
		}
		wantV := []float32{0.6750375, 0.6224593}
		for i := range 2 {
			if absF32(out.Data()[i], wantV[i]) > 1e-6 {
				t.Fatalf("out[%d]=%v want %v", i, out.Data()[i], wantV[i])
			}
		}
		// insert at 0: keys renumber again, all five present
		if err := l.Insert(0, NewReLU[float32]()); err != nil {
			t.Fatal(err)
		}
		if l.Len() != 5 {
			t.Fatalf("len after second insert %d want 5", l.Len())
		}
		for i := range 5 {
			if _, ok := l.Module.children[strconv.Itoa(i)]; !ok {
				t.Fatalf("child key %q missing after insert", strconv.Itoa(i))
			}
		}
	})

	t.Run("nonModuleStage", func(t *testing.T) {
		if _, err := NewModuleList[float32](nil); err == nil {
			t.Fatal("nil stage must error")
		}
	})
}

func TestModuleDict(t *testing.T) {
	d, err := NewModuleDict[float32](map[string]Forwarder[float32]{
		"act":    NewReLU[float32](),
		"squash": NewSigmoid[float32](),
	})
	if err != nil {
		t.Fatal(err)
	}

	t.Run("putGetNamedPrefix", func(t *testing.T) {
		if _, ok := d.Get("act"); !ok {
			t.Fatal("Get(act) missing")
		}
		if _, ok := d.Get("nope"); ok {
			t.Fatal("Get(nope) must miss")
		}
		if !slices.Equal(d.Keys(), []string{"act", "squash"}) {
			t.Fatalf("keys %v", d.Keys())
		}
		// traversal prefixes: "act", "squash" (self "" excluded)
		var got []string
		for name := range d.Modules() {
			if name != "" {
				got = append(got, name)
			}
		}
		if !slices.Equal(got, []string{"act", "squash"}) {
			t.Fatalf("module names %v", got)
		}
	})

	t.Run("duplicateName", func(t *testing.T) {
		if err := d.Put("act", NewReLU[float32]()); err == nil {
			t.Fatal("duplicate name must error")
		}
	})

	t.Run("forwardInsertionOrder", func(t *testing.T) {
		// insertion order act→squash: relu then sigmoid
		x, _ := gotorch.New([]float32{1, -1}, 2)
		out, err := d.Forward(x)
		if err != nil {
			t.Fatal(err)
		}
		wantV := []float32{0.7310586, 0.5}
		for i := range 2 {
			if absF32(out.Data()[i], wantV[i]) > 1e-6 {
				t.Fatalf("out[%d]=%v want %v", i, out.Data()[i], wantV[i])
			}
		}
	})
}

func TestParameterListDict(t *testing.T) {
	t.Run("listNamedPrefix", func(t *testing.T) {
		p0, _ := gotorch.Zeros[float32](2)
		p1, _ := gotorch.Zeros[float32](3)
		l := NewParameterList[float32]()
		if err := l.Append(p0); err != nil {
			t.Fatal(err)
		}
		if err := l.Append(p1); err != nil {
			t.Fatal(err)
		}
		if err := l.Insert(0, p0); err != nil {
			t.Fatal(err)
		}
		if l.Len() != 3 {
			t.Fatalf("len %d want 3", l.Len())
		}
		// insert at 0 gives [p0, p0, p1]: p1 renumbers to "2"
		var got []string
		for name, p := range l.Parameters() {
			got = append(got, name)
			if p == p1 && name != "2" {
				t.Fatalf("p1 under %q want \"2\"", name)
			}
		}
		if !slices.Equal(got, []string{"0", "1", "2"}) {
			t.Fatalf("param keys %v", got)
		}
		var itered int
		for range l.Iter() {
			itered++
		}
		if itered != 3 {
			t.Fatalf("Iter yielded %d", itered)
		}
		// nested in a parent: prefix "plist." (the named-prefix contract)
		var parent Module[float32]
		if err := parent.RegisterModule("plist", l.modulePtr()); err != nil {
			t.Fatal(err)
		}
		var names []string
		for name := range parent.Parameters() {
			names = append(names, name)
		}
		want := []string{"plist.0", "plist.1", "plist.2"}
		if !slices.Equal(names, want) {
			t.Fatalf("nested names %v want %v", names, want)
		}
	})

	t.Run("dictNamedPrefix", func(t *testing.T) {
		d := NewParameterDict[float32]()
		pa, _ := gotorch.Zeros[float32](2)
		pb, _ := gotorch.Zeros[float32](4)
		if err := d.Put("alpha", pa); err != nil {
			t.Fatal(err)
		}
		if err := d.Put("beta", pb); err != nil {
			t.Fatal(err)
		}
		if err := d.Put("alpha", pb); err == nil {
			t.Fatal("duplicate name must error")
		}
		if !slices.Equal(d.Keys(), []string{"alpha", "beta"}) {
			t.Fatalf("keys %v", d.Keys())
		}
		if got, ok := d.Get("beta"); !ok || got != pb {
			t.Fatalf("Get(beta) got %v %v", got, ok)
		}
		// nested prefix through a parent
		var parent Module[float32]
		if err := parent.RegisterModule("pd", d.modulePtr()); err != nil {
			t.Fatal(err)
		}
		var names []string
		for name := range parent.Parameters() {
			names = append(names, name)
		}
		if !slices.Equal(names, []string{"pd.alpha", "pd.beta"}) {
			t.Fatalf("nested names %v", names)
		}
	})

	t.Run("noForward", func(t *testing.T) {
		x, _ := gotorch.Zeros[float32](1)
		if _, err := NewParameterList[float32]().Forward(x); err == nil {
			t.Fatal("ParameterList.Forward must error")
		}
		if _, err := NewParameterDict[float32]().Forward(x); err == nil {
			t.Fatal("ParameterDict.Forward must error")
		}
	})
}

// TestSequentialWithContainers: end-to-end Sequential path through a
// ModuleList stage with named traversal across both containers.
func TestSequentialWithContainers(t *testing.T) {
	inner, _ := NewModuleList[float32](NewReLU[float32](), NewSigmoid[float32]())
	pl := NewParameterList[float32]()
	pw, _ := gotorch.Zeros[float32](1)
	if err := pl.Append(pw); err != nil {
		t.Fatal(err)
	}
	zp, _ := NewZeroPad2d[float32]([4]int{1, 1, 1, 1})
	fl, _ := NewFlatten[float32](1, -1)
	// ParameterList is a container, not a stage: registered as a child under
	// "params" (Python composes containers the same way)
	seq, err := NewSequential[float32](inner, zp, fl)
	if err != nil {
		t.Fatal(err)
	}
	if err := seq.RegisterModule("params", pl.modulePtr()); err != nil {
		t.Fatal(err)
	}
	// named traversal across the whole tree
	var names []string
	for name := range seq.Modules() {
		names = append(names, name)
	}
	want := []string{"", "0", "0.0", "0.1", "1", "2", "params"}
	if !slices.Equal(names, want) {
		t.Fatalf("module names %v want %v", names, want)
	}
	var pnames []string
	for name := range seq.Parameters() {
		pnames = append(pnames, name)
	}
	if !slices.Equal(pnames, []string{"params.0"}) {
		t.Fatalf("param names %v want [params.0]", pnames)
	}

	x, _ := gotorch.New([]float32{1, -2, 3, -4}, 1, 1, 2, 2)
	out, err := seq.Forward(x)
	if err != nil {
		t.Fatal(err)
	}
	// relu: [1,0,3,0] → sigmoid: [0.7310586,0.5,0.9525741,0.5] → zeropad to
	// 4×4 (values at inner 2×2) → flatten to 16
	sig := []float32{0.7310586, 0.5, 0.95257413, 0.5}
	wantFlat := make([]float32, 16)
	for i := range 2 {
		for j := range 2 {
			wantFlat[(i+1)*4+(j+1)] = sig[i*2+j]
		}
	}
	if got := out.Data(); !slices.Equal(got, wantFlat) {
		t.Fatalf("out %v want %v", got, wantFlat)
	}
}
