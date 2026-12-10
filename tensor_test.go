package gotorch

import (
	"slices"
	"testing"
)

// approx reports |a-b| <= tol for float tensors.
func approxF[T float32 | float64](a, b []T, tol float64) bool {
	if len(a) != len(b) {
		return false
	}
	for i := range a {
		d := float64(a[i]) - float64(b[i])
		if d < 0 {
			d = -d
		}
		if d > tol {
			return false
		}
	}
	return true
}

func TestNewShapeMismatch(t *testing.T) {
	tests := []struct {
		name  string
		data  []float32
		sizes []int
	}{
		{"too few", []float32{1, 2}, []int{3}},
		{"too many", []float32{1, 2, 3}, []int{2, 2}},
		{"empty mismatch", []float32{1}, []int{0}},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			if _, err := New(tt.data, tt.sizes...); err == nil {
				t.Fatal("expected error")
			}
		})
	}
}

func TestConstructors(t *testing.T) {
	t.Run("f32 zeros ones full", func(t *testing.T) {
		z, _ := Zeros[float32](2, 3)
		if got := z.Shape(); got[0] != 2 || got[1] != 3 {
			t.Fatalf("shape %v", got)
		}
		o, _ := Ones[float32](2)
		if v := o.Data()[0]; v != 1 {
			t.Fatalf("ones item %v", v)
		}
		f, _ := Full[float32](7, 2, 2)
		if v, _ := f.Index(1, 0); v != 7 {
			t.Fatalf("full elem %v", v)
		}
	})
	t.Run("f64 zeros ones full", func(t *testing.T) {
		z, _ := Zeros[float64](4)
		if v, _ := z.Item(); v != 0 {
			t.Fatalf("zeros item %v", v)
		}
		o, _ := Ones[float64]()
		if v, _ := o.Item(); v != 1 {
			t.Fatalf("0-dim ones %v", v)
		}
	})
	t.Run("i64", func(t *testing.T) {
		n, _ := New([]int64{1, 2, 3, 4}, 2, 2)
		if v, _ := n.Index(0, 0); v != 1 {
			t.Fatalf("index %v", v)
		}
		if got := n.Numel(); got != 4 {
			t.Fatalf("numel %d", got)
		}
	})
	t.Run("data shares backing array", func(t *testing.T) {
		raw := []float32{1, 2, 3}
		x, _ := New(raw, 3)
		d := x.Data()
		d[0] = 99
		if raw[0] != 99 {
			t.Fatal("Data must share backing array")
		}
	})
}

func TestZeroDimAndEmpty(t *testing.T) {
	tests := []struct {
		name  string
		sizes []int
		numel int
	}{
		{"0-dim", []int{}, 1},
		{"empty", []int{0}, 0},
		{"empty 2d", []int{2, 0}, 0},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			z, err := Zeros[float32](tt.sizes...)
			if err != nil {
				t.Fatal(err)
			}
			if z.Numel() != tt.numel {
				t.Fatalf("numel %d want %d", z.Numel(), tt.numel)
			}
			if !z.IsContiguous() {
				t.Fatal("numel==0 must be contiguous")
			}
		})
	}
	one, _ := Ones[float64]()
	if v, _ := one.Item(); v != 1 {
		t.Fatalf("0-dim item %v", v)
	}
	if _, err := one.Add(one); err != nil {
		t.Fatal(err)
	}
	big, _ := Ones[float64](2)
	if _, err := big.Item(); err == nil {
		t.Fatal("Item on numel>1 must error")
	}
}

func TestIndexAndDim(t *testing.T) {
	x, _ := New([]float32{0, 1, 2, 3, 4, 5}, 2, 3)
	tests := []struct {
		idx  []int
		want float32
	}{
		{[]int{0, 0}, 0}, {[]int{1, 2}, 5}, {[]int{0, 2}, 2},
	}
	for _, tt := range tests {
		got, err := x.Index(tt.idx...)
		if err != nil || got != tt.want {
			t.Fatalf("Index(%v)=%v err=%v want %v", tt.idx, got, err, tt.want)
		}
	}
	if d, _ := x.Dim(-1); d != 3 {
		t.Fatalf("Dim(-1)=%d", d)
	}
	if _, err := x.Dim(2); err == nil {
		t.Fatal("Dim(2) must error")
	}
}

func TestDataOverlappingView(t *testing.T) {
	// Data() on a numel > storage strided view (Unfold/Expand) must not panic.
	x, _ := New([]float64{1, 2, 3, 4, 5}, 5)
	uf, err := x.Unfold(0, 2, 1)
	if err != nil {
		t.Fatal(err)
	}
	_ = uf.Data() // clamped slice, no panic
	want := []float64{1, 2, 2, 3, 3, 4, 4, 5}
	if got := uf.Contiguous().Data(); !slices.Equal(got, want) {
		t.Fatalf("contiguous unfold data = %v want %v", got, want)
	}
	e, _ := Ones[float64](1, 3)
	exp, err := e.Expand(2, 3)
	if err != nil {
		t.Fatal(err)
	}
	_ = exp.Data() // numel 6 > storage 3
}

func TestSetResize(t *testing.T) {
	// set_ content copy: shape + values adopt source (torch set_ swaps
	// storage; here the 裁量 is a content copy — doc on Set_).
	self, _ := Zeros[float64](2)
	src := f64X(t, []float64{7, 8, 9}, 3)
	r, err := self.Set_(src)
	if err != nil {
		t.Fatal(err)
	}
	if r != self {
		t.Fatal("set_ must return self")
	}
	if !slices.Equal(self.Shape(), []int{3}) || !approxF(self.Data(), []float64{7, 8, 9}, 0) {
		t.Fatalf("set_ shape/data %v %v", self.Shape(), self.Data())
	}
	// same-numel set_ keeps the data slice (views keep seeing updates)
	base := f64X(t, []float64{1, 2, 3, 4}, 4)
	view, _ := base.Narrow(0, 0, 2)
	dst := f64X(t, []float64{0, 0}, 2)
	if _, err := dst.Set_(view); err != nil {
		t.Fatal(err)
	}
	if !approxF(dst.Data(), []float64{1, 2}, 0) {
		t.Fatalf("set_ same numel %v", dst.Data())
	}
	// grow set_
	dst2 := f64X(t, []float64{0}, 1)
	if _, err := dst2.Set_(src); err != nil {
		t.Fatal(err)
	}
	if !slices.Equal(dst2.Shape(), []int{3}) || !approxF(dst2.Data(), []float64{7, 8, 9}, 0) {
		t.Fatalf("set_ grow %v %v", dst2.Shape(), dst2.Data())
	}
	// graph guard: torch forbids set_/resize_ on grad tensors
	g := fdLeafT([]float64{1, 2}, 2)
	if _, err := g.Set_(src); err == nil {
		t.Fatal("set_ on grad tensor must error")
	}
	if _, err := g.Resize_(3); err == nil {
		t.Fatal("resize_ on grad tensor must error")
	}
	// resize_ three states (torch probes: shrink keeps head, grow zero-fills)
	rs := f64X(t, []float64{0, 1, 2, 3, 4, 5}, 6)
	if _, err := rs.Resize_(2); err != nil {
		t.Fatal(err)
	}
	if !slices.Equal(rs.Shape(), []int{2}) || !approxF(rs.Data(), []float64{0, 1}, 0) {
		t.Fatalf("resize_ shrink %v %v", rs.Shape(), rs.Data())
	}
	if _, err := rs.Resize_(4); err != nil {
		t.Fatal(err)
	}
	if !slices.Equal(rs.Shape(), []int{4}) || !approxF(rs.Data(), []float64{0, 1, 0, 0}, 0) {
		t.Fatalf("resize_ grow %v %v", rs.Shape(), rs.Data())
	}
	if _, err := rs.Resize_(4); err != nil {
		t.Fatal(err)
	}
	if !approxF(rs.Data(), []float64{0, 1, 0, 0}, 0) {
		t.Fatalf("resize_ same %v", rs.Data())
	}
	// multi-dim reshape (torch arange(6).resize_(2,3))
	rm, _ := f64X(t, []float64{0, 1, 2, 3, 4, 5}, 6).Resize_(2, 3)
	if !slices.Equal(rm.Shape(), []int{2, 3}) {
		t.Fatalf("resize_ (2,3) %v", rm.Shape())
	}
	// negative size errors (torch: integer multiplication overflow)
	if _, err := f64X(t, []float64{1}, 1).Resize_(-1); err == nil {
		t.Fatal("resize_ negative size must error")
	}
}

func TestChunkCatPinned(t *testing.T) {
	// torch._chunk_cat([arange(10.)], num_chunks=2, dim=0) = (2,5) rows [0..4],[5..9]
	x := f64X(t, []float64{0, 1, 2, 3, 4, 5, 6, 7, 8, 9}, 10)
	r, err := ChunkCat([]*Tensor[float64]{x}, 2, 0)
	if err != nil {
		t.Fatal(err)
	}
	if !slices.Equal(r.Shape(), []int{2, 5}) || !approxF(r.Data(), []float64{0, 1, 2, 3, 4, 5, 6, 7, 8, 9}, 0) {
		t.Fatalf("chunkcat 1D %v %v", r.Shape(), r.Data())
	}
	// zero-padding: A(2,2)+C(3,2) nc=2 dim=0 → (2,6), row0 = [0,1,0,1,2,3],
	// row1 = [2,3,4,5,0,0] (torch probe)
	a := f64X(t, []float64{0, 1, 2, 3}, 2, 2)
	c := f64X(t, []float64{0, 1, 2, 3, 4, 5}, 3, 2)
	rc, err := ChunkCat([]*Tensor[float64]{a, c}, 2, 0)
	if err != nil {
		t.Fatal(err)
	}
	if !slices.Equal(rc.Shape(), []int{2, 6}) || !approxF(rc.Data(), []float64{0, 1, 0, 1, 2, 3, 2, 3, 4, 5, 0, 0}, 0) {
		t.Fatalf("chunkcat dim0 pad %v %v", rc.Shape(), rc.Data())
	}
	// dim=1: x(3,4) nc=3 → (3,3,2) with chunk2 zero-padded (torch probe)
	x34 := f64X(t, []float64{0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11}, 3, 4)
	r1, err := ChunkCat([]*Tensor[float64]{x34}, 3, 1)
	if err != nil {
		t.Fatal(err)
	}
	want := []float64{
		0, 1, 2, 3, 0, 0,
		4, 5, 6, 7, 0, 0,
		8, 9, 10, 11, 0, 0,
	}
	if !slices.Equal(r1.Shape(), []int{3, 3, 2}) || !approxF(r1.Data(), want, 0) {
		t.Fatalf("chunkcat dim1 %v %v", r1.Shape(), r1.Data())
	}
	// trailing-mismatch dim=1: A(2,2)+C(2,3) nc=2 → (2,2,3) (torch probe)
	c23 := f64X(t, []float64{0, 1, 2, 3, 4, 5}, 2, 3)
	r2, err := ChunkCat([]*Tensor[float64]{a, c23}, 2, 1)
	if err != nil {
		t.Fatal(err)
	}
	want2 := []float64{
		0, 0, 1, 1, 2, 0,
		2, 3, 4, 3, 5, 0,
	}
	if !slices.Equal(r2.Shape(), []int{2, 2, 3}) || !approxF(r2.Data(), want2, 0) {
		t.Fatalf("chunkcat dim1 mismatched widths %v %v", r2.Shape(), r2.Data())
	}
	// nc beyond size: torch (100, 1) for size-10 nc=100
	rn, err := ChunkCat([]*Tensor[float64]{x}, 100, 0)
	if err != nil {
		t.Fatal(err)
	}
	if !slices.Equal(rn.Shape(), []int{100, 1}) {
		t.Fatalf("chunkcat nc=100 shape %v", rn.Shape())
	}
	// method form
	rm, err := a.ChunkCat([]*Tensor[float64]{c}, 2, 0)
	if err != nil || !slices.Equal(rm.Data(), rc.Data()) {
		t.Fatalf("chunkcat method form %v", err)
	}
	// error paths (torch pinned 文案)
	if _, err := ChunkCat([]*Tensor[float64]{}, 2, 0); err == nil {
		t.Fatal("chunkcat empty list must error")
	}
	if _, err := ChunkCat([]*Tensor[float64]{x}, 0, 0); err == nil {
		t.Fatal("chunkcat num_chunks=0 must error")
	}
	if _, err := ChunkCat([]*Tensor[float64]{x34, f64X(t, []float64{1, 2}, 2)}, 2, 0); err == nil {
		t.Fatal("chunkcat rank mismatch must error")
	}
	if _, err := ChunkCat([]*Tensor[float64]{x34, c23}, 2, 0); err == nil {
		t.Fatal("chunkcat leading-size mismatch must error")
	}
}
