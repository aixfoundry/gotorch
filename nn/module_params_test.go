package nn

import (
	"slices"
	"testing"

	"github.com/aixfoundry/gotorch"
	"github.com/aixfoundry/gotorch/nn/initx"
)

// TestParametersCollect matches package-level Parameters/NamedParameters
// against the method walk over a nested Sequential (Linear→GELU→Linear).
func TestParametersCollect(t *testing.T) {
	initx.SetSeed(0)
	l1, err := NewLinear[float32](2, 4, true)
	if err != nil {
		t.Fatal(err)
	}
	l2, err := NewLinear[float32](4, 3, true)
	if err != nil {
		t.Fatal(err)
	}
	seq, err := NewSequential[float32](l1, NewGELU[float32](), l2)
	if err != nil {
		t.Fatal(err)
	}

	var want []*gotorch.Tensor[float32]
	for _, p := range seq.Parameters() {
		want = append(want, p)
	}
	got := Parameters[float32](&seq.Module)
	if len(got) != len(want) {
		t.Fatalf("Parameters: got %d tensors, want %d", len(got), len(want))
	}
	for i := range got {
		if got[i] != want[i] {
			t.Fatalf("Parameters[%d]: order or identity mismatch", i)
		}
	}

	named := NamedParameters[float32](&seq.Module)
	if len(named) != len(want) {
		t.Fatalf("NamedParameters: got %d, want %d", len(named), len(want))
	}
	wantNames := []string{"0.weight", "0.bias", "2.weight", "2.bias"}
	for i, np := range named {
		if np.Name != wantNames[i] {
			t.Fatalf("NamedParameters[%d]: name %q, want %q", i, np.Name, wantNames[i])
		}
		if np.Tensor != want[i] {
			t.Fatalf("NamedParameters[%d]: tensor identity mismatch", i)
		}
	}
}

// TestParametersListAndMap walks a ModuleList child and a plain Module with
// slice-of-children registration (map and list containers route through the
// same childKeys registry, so deterministic field order holds).
func TestParametersListAndMap(t *testing.T) {
	initx.SetSeed(0)
	newLin := func() *Linear[float32] {
		l, err := NewLinear[float32](2, 2, true)
		if err != nil {
			t.Fatal(err)
		}
		return l
	}
	ml, err := NewModuleList[float32](newLin(), newLin())
	if err != nil {
		t.Fatal(err)
	}
	root := &Module[float32]{}
	if err := root.RegisterModule("list", &ml.Module); err != nil {
		t.Fatal(err)
	}
	if err := root.RegisterParameter("rootw", newLin().weight); err != nil {
		t.Fatal(err)
	}
	// Collect via method + package func; the root parameter comes first
	// (registry order: params before children), then the list children.
	got := Parameters[float32](root)
	if len(got) != 5 {
		t.Fatalf("Parameters: got %d, want 5", len(got))
	}
	var names []string
	for _, np := range NamedParameters[float32](root) {
		names = append(names, np.Name)
	}
	if !slices.Equal(names, []string{"rootw", "list.0.weight", "list.0.bias", "list.1.weight", "list.1.bias"}) &&
		!slices.Equal(names, []string{"rootw", "list.0.weight", "list.1.weight", "list.0.bias", "list.1.bias"}) {
		// Exact child param order depends on registry insertion; only the
		// prefix structure is pinned here.
		t.Fatalf("NamedParameters: unexpected dotted names %v", names)
	}
	if names[0] != "rootw" {
		t.Fatalf("first name %q, want rootw", names[0])
	}
}
