package gotorch

import (
	"slices"
	"testing"
)

func boolOf(t *testing.T, v *Tensor[bool]) bool {
	t.Helper()
	b, err := v.Item()
	if err != nil {
		t.Fatal(err)
	}
	return b
}

func TestAllAny(t *testing.T) {
	cases := []struct {
		name string
		data []bool
		size []int
		all  bool
		any  bool
	}{
		{"empty", []bool{}, []int{0}, true, false},
		{"allTrue", []bool{true, true, true}, []int{3}, true, true},
		{"withFalse", []bool{true, false, true}, []int{3}, false, true},
	}
	for _, tt := range cases {
		t.Run(tt.name, func(t *testing.T) {
			x, err := New(tt.data, tt.size...)
			if err != nil {
				t.Fatal(err)
			}
			if got := boolOf(t, All(x)); got != tt.all {
				t.Fatalf("All %v want %v", got, tt.all)
			}
			if got := boolOf(t, Any(x)); got != tt.any {
				t.Fatalf("Any %v want %v", got, tt.any)
			}
		})
	}
}

// --- W54: any/all 沿 dim 变体（torch 2.12.1 探针钉形状语义） ---

func TestAnyAllDim(t *testing.T) {
	b, err := New([]bool{true, false, true, false, false, true}, 2, 3)
	if err != nil {
		t.Fatal(err)
	}
	// torch.any(b, dim=0): per-column any = [true,false,true];
	// torch.all(b, dim=0) = [false,false,true]
	ad, err := AnyDim(b, 0, false)
	if err != nil {
		t.Fatal(err)
	}
	if !slices.Equal(ad.Shape(), []int{3}) || !slices.Equal(ad.Data(), []bool{true, false, true}) {
		t.Fatalf("anyDim0 %v %v", ad.Shape(), ad.Data())
	}
	al, err := AllDim(b, 0, false)
	if err != nil {
		t.Fatal(err)
	}
	if !slices.Equal(al.Data(), []bool{false, false, true}) {
		t.Fatalf("allDim0 %v", al.Data())
	}
	// dim=1: per-row any (torch [true,true]) / all (torch [false,false])
	ad1, _ := AnyDim(b, 1, false)
	if !slices.Equal(ad1.Data(), []bool{true, true}) || !slices.Equal(ad1.Shape(), []int{2}) {
		t.Fatalf("anyDim1 %v %v", ad1.Shape(), ad1.Data())
	}
	al1, _ := AllDim(b, 1, false)
	if !slices.Equal(al1.Data(), []bool{false, false}) || !slices.Equal(al1.Shape(), []int{2}) {
		t.Fatalf("allDim1 %v", al1.Data())
	}
	// negative dim (torch dim=-1 == dim=1)
	adn, _ := AnyDim(b, -1, false)
	if !slices.Equal(adn.Data(), ad1.Data()) {
		t.Fatalf("anyDim -1 %v", adn.Data())
	}
	// keepdim (torch (2,1) / (1,3))
	adk, _ := AnyDim(b, 1, true)
	if !slices.Equal(adk.Shape(), []int{2, 1}) || !slices.Equal(adk.Data(), []bool{true, true}) {
		t.Fatalf("anyDim1 keepdim %v %v", adk.Shape(), adk.Data())
	}
	alk, _ := AllDim(b, 0, true)
	if !slices.Equal(alk.Shape(), []int{1, 3}) {
		t.Fatalf("allDim0 keepdim %v", alk.Shape())
	}
	// out-of-range dim (torch: "Dimension out of range")
	if _, err := AnyDim(b, 2, false); err == nil {
		t.Fatal("anyDim dim=2 of rank 2 must error")
	}
	if _, err := AllDim(b, -3, false); err == nil {
		t.Fatal("allDim dim=-3 of rank 2 must error")
	}
	// empty lane: torch any over 0-size dim = false, all = true
	e, _ := New([]bool{}, 0, 2)
	ea, err := AnyDim(e, 0, false)
	if err != nil {
		t.Fatal(err)
	}
	if !slices.Equal(ea.Data(), []bool{false, false}) {
		t.Fatalf("anyDim empty lane %v", ea.Data())
	}
	eal, _ := AllDim(e, 0, false)
	if !slices.Equal(eal.Data(), []bool{true, true}) {
		t.Fatalf("allDim empty lane %v", eal.Data())
	}
}

func TestAnyAllDims(t *testing.T) {
	b, _ := New([]bool{true, false, true, false, false, true}, 2, 3)
	// torch.all(b, dim=[0,1]) = scalar False; any = True
	ald, err := AllDims(b, []int{0, 1})
	if err != nil {
		t.Fatal(err)
	}
	if !slices.Equal(ald.Shape(), []int{}) || ald.Data()[0] {
		t.Fatalf("allDims %v %v", ald.Shape(), ald.Data())
	}
	and, _ := AnyDims(b, []int{0, 1})
	if !slices.Equal(and.Shape(), []int{}) || !and.Data()[0] {
		t.Fatalf("anyDims %v", and.Data())
	}
	// single-dim tuple == AnyDim/AllDim (torch dim=[1] == dim=1)
	ad1, _ := AnyDims(b, []int{1})
	ref, _ := AnyDim(b, 1, false)
	if !slices.Equal(ad1.Data(), ref.Data()) {
		t.Fatalf("anyDims [1] %v vs anyDim %v", ad1.Data(), ref.Data())
	}
	// duplicate dims collapse (torch accepts dim=[0,0]); per-column any
	du, err := AnyDims(b, []int{0, 0})
	if err != nil {
		t.Fatal(err)
	}
	if !slices.Equal(du.Shape(), []int{3}) || !slices.Equal(du.Data(), []bool{true, false, true}) {
		t.Fatalf("anyDims dup %v %v", du.Shape(), du.Data())
	}
	// unsorted dims equal sorted dims result (torch all dims=[1,0] = False)
	us, _ := AllDims(b, []int{1, 0})
	if !slices.Equal(us.Shape(), []int{}) || us.Data()[0] {
		t.Fatalf("allDims unsorted %v %v", us.Shape(), us.Data())
	}
	// out-of-range
	if _, err := AnyDims(b, []int{2}); err == nil {
		t.Fatal("anyDims dim=2 must error")
	}
}
