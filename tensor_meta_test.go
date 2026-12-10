package gotorch

import (
	"math"
	"slices"
	"testing"
)

// tensor_meta_test.go：W60 predicate/bookkeeping/creation/index 变体测试。
// 全部钉值与语义探针来自 torch 2.12.1 CPU（探针脚本记录在每条用例注释）。

func TestPredicates(t *testing.T) {
	f, _ := New([]float64{1, 2}, 2)
	i, _ := New([]int64{1, 2}, 2)
	b, _ := New([]bool{true, false}, 2)
	z, _ := New([]complex128{1 + 2i}, 1)
	if f.IsComplex() || !z.IsComplex() {
		t.Fatal("IsComplex pin (torch: float32 false, complex128 true)")
	}
	if f.IsConj() || f.IsNeg() {
		t.Fatal("IsConj/IsNeg default false (torch probe)")
	}
	if !f.IsFloatingPoint() || f.IsFloatingPoint() == i.IsFloatingPoint() {
		t.Fatal("IsFloatingPoint pin")
	}
	if !i.IsSigned() || b.IsSigned() {
		t.Fatal("IsSigned pin (bool false)")
	}
	if !i.IsReal() || z.IsReal() {
		t.Fatal("IsReal pin (aten::is_real)")
	}
	nz, _ := New([]float64{3}, 1)
	if v, err := nz.IsNonzero(); err != nil || !v {
		t.Fatal("IsNonzero 3.0 true")
	}
	zz, _ := New([]float64{0}, 1)
	if v, err := zz.IsNonzero(); err != nil || v {
		t.Fatal("IsNonzero 0.0 false")
	}
	nn, _ := New([]float64{math.NaN()}, 1)
	if v, err := nn.IsNonzero(); err != nil || !v {
		t.Fatal("IsNonzero NaN true (torch probe)")
	}
	multi, _ := New([]float64{1, 2}, 2)
	if _, err := multi.IsNonzero(); err == nil {
		t.Fatal("IsNonzero >1 element must error (torch: ambiguous)")
	}
	if !f.IsSameSize(multi) {
		t.Fatal("IsSameSize same shape true")
	}
	one0, _ := New([]float64{1}, 1)
	if f.IsSameSize(one0) {
		t.Fatal("IsSameSize [2] vs [1] false")
	}
	d0, _ := New([]float64{1}, 1)
	if !d0.IsSameSize(one0) {
		t.Fatal("IsSameSize [1] vs [1] true")
	}
	if !f.IsSetTo(f) {
		t.Fatal("IsSetTo self true")
	}
	if f.IsSetTo(one0) {
		t.Fatal("IsSetTo different storage false")
	}
	base, _ := New([]float64{0, 1, 2, 3, 4, 5}, 6)
	sliceA, _ := base.View(2, 3)
	sliceB, _ := base.View(2, 3)
	if !sliceA.IsSetTo(sliceB) {
		t.Fatal("IsSetTo same storage same offset same shape true")
	}
	// narrow 语义：同一存储不同 offset/shape 的视图（用 as_strided 视图构造）。
	nA, _ := base.AsStrided([]int{3}, []int{1}, 1)
	nB, _ := base.AsStrided([]int{3}, []int{1}, 1)
	if !nA.IsSetTo(nB) {
		t.Fatal("IsSetTo same narrow views true (torch probe)")
	}
	if nA.IsSetTo(base) {
		t.Fatal("IsSetTo narrow vs base false (torch probe)")
	}
	other, _ := New([]float64{0, 1, 2, 3, 4, 5}, 6)
	if base.IsSetTo(other) {
		t.Fatal("IsSetTo identical values different backing array false")
	}
	if f.Ndim() != 1 {
		t.Fatal("Ndim")
	}
	if f.GetDevice() != -1 {
		t.Fatal("GetDevice CPU == -1 (torch probe)")
	}
}

func TestDetachFamily(t *testing.T) {
	SetGradEnabled(true)
	defer SetGradEnabled(true)
	x := fdLeafT([]float64{1, 2, 3}, 3)
	y, err := x.MulS(2)
	if err != nil {
		t.Fatal(err)
	}
	d := y.Detach()
	if d.Impl.Data == nil || &d.Impl.Data[0] != &y.Impl.Data[0] {
		t.Fatal("detach shares storage (torch probe)")
	}
	if d.Impl.GradFn != nil || d.Impl.RequiresGrad {
		t.Fatal("detach cuts the graph")
	}
	// 写穿 detach 句柄影响原张量（torch probe: detach write-through）。
	d.Impl.Data[d.Impl.Offset] = 9
	if y.Impl.Data[y.Impl.Offset] != 9 {
		t.Fatal("detach handle writes through to the source")
	}
	d2 := x.Detach() // leaf detach
	if d2.Impl.RequiresGrad {
		t.Fatal("detach on leaf drops requires_grad")
	}
	// detach_ in place: 非 leaf 合法、返回 self、图切断（torch probe）。
	z := y.DetachInplace()
	if z != y || y.Impl.GradFn != nil || y.Impl.RequiresGrad {
		t.Fatal("detach_ returns self and cuts the graph")
	}
	// DetachCopy 独立存储。
	dc := x.DetachCopy()
	if dc.Impl.Data == nil || &dc.Impl.Data[0] == &x.Impl.Data[0] {
		t.Fatal("DetachCopy is a value copy")
	}
	// Alias 恒等、AliasCopy 独立。
	a := x.Alias()
	if a != x {
		t.Fatal("alias returns self (torch `a is t` probe)")
	}
	ac := x.AliasCopy()
	if ac == x || &ac.Impl.Data[0] == &x.Impl.Data[0] {
		t.Fatal("alias_copy is clone")
	}
}

func TestCopyAndInternalShells(t *testing.T) {
	t.Run("copyBroadcast", func(t *testing.T) {
		dst, _ := Zeros[float64](3)
		src, _ := New([]float64{5}, 1)
		if _, err := dst.CopyInplace(src); err != nil {
			t.Fatal(err)
		}
		if !slices.Equal(dst.Impl.Data, []float64{5, 5, 5}) {
			t.Fatalf("copy_ [1]->[3] broadcast: %v", dst.Impl.Data)
		}
		dst2, _ := Zeros[float64](2, 3)
		row, _ := New([]float64{1, 2, 3}, 3)
		if _, err := dst2.CopyInplace(row); err != nil {
			t.Fatal(err)
		}
		if !slices.Equal(dst2.Impl.Data, []float64{1, 2, 3, 1, 2, 3}) {
			t.Fatalf("copy_ [3]->[2,3]: %v", dst2.Impl.Data)
		}
		shrink, _ := Zeros[float64](2)
		big, _ := New([]float64{1, 2, 3}, 3)
		if _, err := shrink.CopyInplace(big); err == nil {
			t.Fatal("copy_ self-shrink must error (torch probe)")
		}
	})
	t.Run("copySelf", func(t *testing.T) {
		a, _ := New([]float64{1, 2}, 2)
		if _, err := a.CopyInplace(a); err != nil || !slices.Equal(a.Impl.Data, []float64{1, 2}) {
			t.Fatalf("copy_ self safe: %v %v", a.Impl.Data, err)
		}
	})
	t.Run("internalShells", func(t *testing.T) {
		dst, _ := Zeros[float64](3)
		src, _ := New([]float64{7, 8, 9}, 3)
		if _, err := dst.CopyFrom(src); err != nil || !slices.Equal(dst.Impl.Data, []float64{7, 8, 9}) {
			t.Fatalf("_copy_from: %v", dst.Impl.Data)
		}
		rs, _ := New([]float64{1, 2, 3, 4}, 2, 2)
		if _, err := dst.CopyFromAndResize(rs); err != nil {
			t.Fatal(err)
		}
		if !slices.Equal(dst.Impl.Sizes, []int{2, 2}) || !slices.Equal(dst.Impl.Data, []float64{1, 2, 3, 4}) {
			t.Fatalf("_copy_from_and_resize: %v %v", dst.Impl.Sizes, dst.Impl.Data)
		}
	})
	t.Run("asStridedInplace", func(t *testing.T) {
		a, _ := Arange(0., 6., 1.)
		before := &a.Impl.Data[0]
		got, err := a.AsStridedInplace([]int{2, 3}, []int{3, 1}, 0)
		if err != nil {
			t.Fatal(err)
		}
		if got != a || &a.Impl.Data[0] != before {
			t.Fatal("as_strided_ returns self keeping storage (torch probe)")
		}
		if !slices.Equal(a.Impl.Sizes, []int{2, 3}) {
			t.Fatalf("as_strided_ sizes: %v", a.Impl.Sizes)
		}
		if _, err := a.AsStridedInplace([]int{3, 3}, []int{1, 3}, 0); err == nil {
			t.Fatal("as_strided_ out-of-bounds must error (torch setStorage probe)")
		}
	})
	t.Run("expandCopy", func(t *testing.T) {
		c, _ := New([]float64{1, 2, 3, 4}, 2, 2)
		e, err := c.ExpandCopy(3, 2, 2)
		if err != nil {
			t.Fatal(err)
		}
		if !slices.Equal(e.Impl.Sizes, []int{3, 2, 2}) || !e.Impl.Contig {
			t.Fatalf("expand_copy materialized: %v contig %v", e.Impl.Sizes, e.Impl.Contig)
		}
		if !slices.Equal(e.Impl.Data, []float64{1, 2, 3, 4, 1, 2, 3, 4, 1, 2, 3, 4}) {
			t.Fatalf("expand_copy data: %v", e.Impl.Data)
		}
	})
}

func TestDiagonalCopyScatterFillDiagonal(t *testing.T) {
	c, _ := New([]float64{1, 2, 3, 4}, 2, 2)
	dc, err := c.DiagonalCopy(0, 0, 1)
	if err != nil || !slices.Equal(dc.Impl.Data, []float64{1, 4}) {
		t.Fatalf("diagonal_copy: %v %v", dc.Impl.Data, err)
	}
	// diagonal_scatter: torch 探针 zeros(3,3).diagonal_scatter([5,6,7])。
	t3, _ := Zeros[float64](3, 3)
	src3, _ := New([]float64{5, 6, 7}, 3)
	got, err := t3.DiagonalScatter(src3, 0, 0, 1)
	if err != nil {
		t.Fatal(err)
	}
	want := []float64{5, 0, 0, 0, 6, 0, 0, 0, 7}
	if !slices.Equal(got.Impl.Data, want) {
		t.Fatalf("diagonal_scatter: %v", got.Impl.Data)
	}
	if !slices.Equal(t3.Impl.Data, make([]float64, 9)) {
		t.Fatal("diagonal_scatter does not modify self (returns new)")
	}
	// offset=1: [[0,5,0],[0,0,6],[0,0,0]]
	t4, _ := Zeros[float64](3, 3)
	src4, _ := New([]float64{5, 6}, 2)
	got4, err := t4.DiagonalScatter(src4, 1, 0, 1)
	if err != nil {
		t.Fatal(err)
	}
	want4 := []float64{0, 5, 0, 0, 0, 6, 0, 0, 0}
	if !slices.Equal(got4.Impl.Data, want4) {
		t.Fatalf("diagonal_scatter offset=1: %v", got4.Impl.Data)
	}
	// 3D dims: torch zeros(2,2,2).diagonal_scatter(full((2,2),5), 0, 0, 1)
	t5, _ := Zeros[float64](2, 2, 2)
	src5, _ := Full(float64(5), 2, 2)
	got5, err := t5.DiagonalScatter(src5, 0, 0, 1)
	if err != nil {
		t.Fatal(err)
	}
	want5 := []float64{5, 5, 0, 0, 0, 0, 5, 5}
	if !slices.Equal(got5.Impl.Data, want5) {
		t.Fatalf("diagonal_scatter 3d: %v", got5.Impl.Data)
	}
	// src 形状错报错（torch probe: expected src to have a size equal to the slice）。
	bad, _ := Zeros[float64](2, 2)
	if _, err := t3.DiagonalScatter(bad, 0, 0, 1); err == nil {
		t.Fatal("diagonal_scatter wrong src shape must error")
	}
	// fill_diagonal_ 2x2 与 wrap。
	f2, _ := Zeros[float64](2, 2)
	if _, err := f2.FillDiagonal(9, false); err != nil || !slices.Equal(f2.Impl.Data, []float64{9, 0, 0, 9}) {
		t.Fatalf("fill_diagonal_ 2x2: %v %v", f2.Impl.Data, err)
	}
	// torch 探针 (5,2) wrap=true: (0,0),(1,1),(3,0),(4,1)。
	f3, _ := Zeros[float64](5, 2)
	if _, err := f3.FillDiagonal(1, true); err != nil {
		t.Fatal(err)
	}
	for _, p := range [][2]int{{0, 0}, {1, 1}, {3, 0}, {4, 1}} {
		if v, _ := f3.Index(p[0], p[1]); v != 1 {
			t.Fatalf("fill_diagonal_ wrap (5,2) cell %v == %v", p, v)
		}
	}
	// nowrap 4x3: (0,0),(1,1),(2,2)。
	f4, _ := Zeros[float64](4, 3)
	if _, err := f4.FillDiagonal(1, false); err != nil {
		t.Fatal(err)
	}
	if v, _ := f4.Index(2, 2); v != 1 {
		t.Fatal("fill_diagonal_ nowrap (2,2)")
	}
	if v, _ := f4.Index(3, 0); v != 0 {
		t.Fatal("fill_diagonal_ nowrap stops at min(m,n)")
	}
	// 3D 等长：写 t[p,p,p]（torch probe 3,3,3）。
	f5, _ := Zeros[float64](3, 3, 3)
	if _, err := f5.FillDiagonal(2, false); err != nil {
		t.Fatal(err)
	}
	for p := range 3 {
		if v, _ := f5.Index(p, p, p); v != 2 {
			t.Fatalf("fill_diagonal_ 3d cell %v", p)
		}
	}
	// 非等长 3D 报错、1-D 报错。
	f6, _ := Zeros[float64](2, 3, 4)
	if _, err := f6.FillDiagonal(1, false); err == nil {
		t.Fatal("fill_diagonal_ unequal 3D must error (torch probe)")
	}
	f7, _ := Zeros[float64](4)
	if _, err := f7.FillDiagonal(1, false); err == nil {
		t.Fatal("fill_diagonal_ 1-D must error (torch probe)")
	}
	// FillScalar 函数态在 TestFillScalarSimple。
}

func TestFillScalarSimple(t *testing.T) {
	fs, _ := New([]float64{1, 2}, 2)
	v, err := fs.FillScalar(7)
	if err != nil || !slices.Equal(v.Impl.Data, []float64{7, 7}) || !slices.Equal(v.Impl.Sizes, []int{2}) {
		t.Fatalf("fill functional: %v %v", v.Impl.Data, err)
	}
	if !slices.Equal(fs.Impl.Data, []float64{1, 2}) {
		t.Fatal("fill functional leaves self untouched")
	}
}

func TestIndexFamilyVariants(t *testing.T) {
	t.Run("indexCopy", func(t *testing.T) {
		x, _ := New([]float64{1, 2, 3}, 3)
		idx, _ := New([]int64{0, 2}, 2)
		src, _ := New([]float64{10, 20}, 2)
		out, err := IndexCopy(x, 0, idx, src)
		if err != nil || !slices.Equal(out.Impl.Data, []float64{10, 2, 20}) {
			t.Fatalf("index_copy pin [10,2,20]: %v %v", out.Impl.Data, err)
		}
		// dup index last-write-wins: [0,0]->[9,8] => 8 (torch probe)。
		dup, _ := New([]int64{0, 0}, 2)
		srcDup, _ := New([]float64{9, 8}, 2)
		outDup, err := IndexCopy(x, 0, dup, srcDup)
		if err != nil || !slices.Equal(outDup.Impl.Data, []float64{8, 2, 3}) {
			t.Fatalf("index_copy dup last-write: %v %v", outDup.Impl.Data, err)
		}
		// 2D along dim=0（torch 探针 zeros(2,3).index_copy(0,[0,1],src)）。
		m, _ := Zeros[float64](2, 3)
		mSrc, _ := New([]float64{1, 1, 1, 2, 2, 2}, 2, 3)
		mIdx, _ := New([]int64{0, 1}, 2)
		mOut, err := IndexCopy(m, 0, mIdx, mSrc)
		if err != nil || !slices.Equal(mOut.Impl.Data, []float64{1, 1, 1, 2, 2, 2}) {
			t.Fatalf("index_copy 2d: %v %v", mOut.Impl.Data, err)
		}
		// out-of-bounds 报错。
		oob, _ := New([]int64{5}, 1)
		if _, err := IndexCopy(x, 0, oob, src); err == nil {
			t.Fatal("index_copy oob must error (torch probe)")
		}
		// in-place。
		xc := x.Clone()
		if _, err := xc.IndexCopyInplace(0, idx, src); err != nil || !slices.Equal(xc.Impl.Data, []float64{10, 2, 20}) {
			t.Fatalf("index_copy_: %v %v", xc.Impl.Data, err)
		}
		// FD。
		runFDAll(t, "index_copy", []*Tensor[float64]{fdLeafT([]float64{1, 2, 3}, 3), fdLeafT([]float64{9, 8}, 2)},
			func(leaves []*Tensor[float64]) (*Tensor[float64], error) {
				id, _ := New([]int64{0, 2}, 2)
				return IndexCopy(leaves[0], 0, id, leaves[1])
			})
	})
	t.Run("indexFillInplace", func(t *testing.T) {
		x, _ := New([]float64{1, 2, 3}, 3)
		idx, _ := New([]int64{0, 2}, 2)
		xf := x.Clone()
		if _, err := IndexFillInplace(xf, 0, idx, 99); err != nil || !slices.Equal(xf.Impl.Data, []float64{99, 2, 99}) {
			t.Fatalf("index_fill_ pin [99,2,99]: %v %v", xf.Impl.Data, err)
		}
		// dup index（torch probe [0,0] -> 9；函数态返回新张量不改 self）。
		dup, _ := New([]int64{0, 0}, 2)
		xd := x.Clone()
		got, err := xd.IndexFillDim(0, dup, 9)
		if err != nil || !slices.Equal(got.Impl.Data, []float64{9, 2, 3}) || !slices.Equal(xd.Impl.Data, []float64{1, 2, 3}) {
			t.Fatalf("index_fill functional dup: %v self %v err %v", got.Impl.Data, xd.Impl.Data, err)
		}
	})
	t.Run("indexPutInplace", func(t *testing.T) {
		xx, _ := Zeros[float64](3)
		i1, _ := New([]int64{1, 1}, 2)
		v, _ := New([]float64{2, 3}, 2)
		if _, err := xx.IndexPutInplace([]*Tensor[int64]{i1}, v, true); err != nil || !slices.Equal(xx.Impl.Data, []float64{0, 5, 0}) {
			t.Fatalf("index_put_ accumulate pin [0,5,0]: %v %v", xx.Impl.Data, err)
		}
		xx2, _ := Zeros[float64](3)
		if _, err := xx2.IndexPutInplace([]*Tensor[int64]{i1}, v, false); err != nil || !slices.Equal(xx2.Impl.Data, []float64{0, 3, 0}) {
			t.Fatalf("index_put_ no-accumulate pin [0,3,0]: %v %v", xx2.Impl.Data, err)
		}
	})
	t.Run("indexReduce", func(t *testing.T) {
		x, _ := New([]float64{1, 2, 3}, 3)
		idx, _ := New([]int64{0, 2}, 2)
		src, _ := New([]float64{10, 20}, 2)
		// prod inc=true pin: [10, 2, 60]。
		out, err := IndexReduce(x, 0, idx, src, "prod", true)
		if err != nil || !slices.Equal(out.Impl.Data, []float64{10, 2, 60}) {
			t.Fatalf("index_reduce prod pin: %v %v", out.Impl.Data, err)
		}
		// mean noinc pin: [10, 2, 20]。
		out2, err := IndexReduce(x, 0, idx, src, "mean", false)
		if err != nil || !slices.Equal(out2.Impl.Data, []float64{10, 2, 20}) {
			t.Fatalf("index_reduce mean noinc pin: %v %v", out2.Impl.Data, err)
		}
		// dup mean inc=true: (10+1+2+3)/4 = 4。
		dup, _ := New([]int64{0, 0, 0}, 3)
		s3, _ := New([]float64{1, 2, 3}, 3)
		ten, _ := New([]float64{10}, 1)
		out3, err := IndexReduce(ten, 0, dup, s3, "mean", true)
		if err != nil || out3.Impl.Data[0] != 4 {
			t.Fatalf("index_reduce dup mean pin 4: %v %v", out3.Impl.Data, err)
		}
		// amax noinc: 纯 src 值。
		z2, _ := Zeros[float64](2)
		s2, _ := New([]float64{3, 7}, 2)
		i2, _ := New([]int64{0, 1}, 2)
		out4, err := IndexReduce(z2, 0, i2, s2, "amax", false)
		if err != nil || !slices.Equal(out4.Impl.Data, []float64{3, 7}) {
			t.Fatalf("index_reduce amax noinc pin: %v %v", out4.Impl.Data, err)
		}
		// sum 拒绝（torch probe 报错）。
		if _, err := IndexReduce(x, 0, idx, src, "sum", true); err == nil {
			t.Fatal("index_reduce sum must error (torch probe)")
		}
		// in-place。
		xr := x.Clone()
		if _, err := xr.IndexReduceInplace(0, idx, src, "prod", true); err != nil || !slices.Equal(xr.Impl.Data, []float64{10, 2, 60}) {
			t.Fatalf("index_reduce_ inplace: %v %v", xr.Impl.Data, err)
		}
		// FD（mean inc=true，torch 梯度 pin leaf [0.5,1,0.5]、src [0.5,0.5]）。
		runFDAll(t, "index_reduce", []*Tensor[float64]{fdLeafT([]float64{1, 2, 3}, 3), fdLeafT([]float64{10, 20}, 2)},
			func(leaves []*Tensor[float64]) (*Tensor[float64], error) {
				id, _ := New([]int64{0, 2}, 2)
				return IndexReduce(leaves[0], 0, id, leaves[1], "mean", true)
			})
	})
}

func TestDiagonalScatterFD(t *testing.T) {
	runFDAll(t, "diagonal_scatter", []*Tensor[float64]{fdLeafT(make([]float64, 9), 3, 3), fdLeafT([]float64{1, 2, 3}, 3)},
		func(leaves []*Tensor[float64]) (*Tensor[float64], error) {
			return leaves[0].DiagonalScatter(leaves[1], 0, 0, 1)
		})
	runFDAll(t, "diagonal_scatter_off1", []*Tensor[float64]{fdLeafT(make([]float64, 9), 3, 3), fdLeafT([]float64{1, 2}, 2)},
		func(leaves []*Tensor[float64]) (*Tensor[float64], error) {
			return leaves[0].DiagonalScatter(leaves[1], 1, 0, 1)
		})
}

func TestCreationAdditions(t *testing.T) {
	e, err := Empty[float64](2, 3)
	if err != nil || !slices.Equal(e.Impl.Sizes, []int{2, 3}) || e.Impl.Numel != 6 {
		t.Fatalf("Empty: %v %v", e.Impl.Sizes, err)
	}
	el, err := EmptyLike(e)
	if err != nil || !slices.Equal(el.Impl.Sizes, []int{2, 3}) {
		t.Fatalf("EmptyLike: %v %v", el.Impl.Sizes, err)
	}
	fl, err := FullLike(e, 7)
	if err != nil || !slices.Equal(fl.Impl.Data, []float64{7, 7, 7, 7, 7, 7}) {
		t.Fatalf("FullLike pin: %v %v", fl.Impl.Data, err)
	}
	// empty_permuted [2,3,5]/[1,2,0] -> strides (1,10,2)（torch 探针钉）。
	ep, err := EmptyPermuted[float64]([]int{2, 3, 5}, []int{1, 2, 0})
	if err != nil || !slices.Equal(ep.Impl.Sizes, []int{2, 3, 5}) || !slices.Equal(ep.Impl.Strides, []int{1, 10, 2}) {
		t.Fatalf("EmptyPermuted pin strides (1,10,2): %v %v", ep.Impl.Strides, err)
	}
	ep2, err := EmptyPermuted[float64]([]int{2, 3}, []int{1, 0})
	if err != nil || !slices.Equal(ep2.Impl.Strides, []int{1, 2}) {
		t.Fatalf("EmptyPermuted (2,3)/[1,0] strides (1,2): %v %v", ep2.Impl.Strides, err)
	}
	if _, err := EmptyPermuted[float64]([]int{2, 3}, []int{0, 0}); err == nil {
		t.Fatal("EmptyPermuted duplicate dim must error (torch probe)")
	}
	// 逻辑序验证：permuted 布局下 Index 走 strides 正确读取。
	one := make([]float64, 6)
	for i := range one {
		one[i] = float64(i)
	}
	full, _ := New(one, 2, 3)
	perm, err := EmptyPermuted[float64]([]int{2, 3}, []int{1, 0})
	if err != nil {
		t.Fatal(err)
	}
	copy(perm.Impl.Data, full.Impl.Data)
	if v, _ := perm.Index(1, 2); v != 5 {
		t.Fatalf("EmptyPermuted logical read (1,2)==5, got %v", v)
	}
	// empty_strided：contig 与 stride 语义。
	es, err := EmptyStrided[float64]([]int{2, 3}, []int{3, 1})
	if err != nil || !slices.Equal(es.Impl.Strides, []int{3, 1}) || len(es.Impl.Data) != 6 {
		t.Fatalf("EmptyStrided: %v %v", es.Impl.Strides, err)
	}
	copy(es.Impl.Data, []float64{0, 1, 2, 3, 4, 5})
	if v, _ := es.Index(1, 2); v != 5 {
		t.Fatalf("EmptyStrided logical read: %v", v)
	}
	// Item 已有：0-dim 语义断言（creation 任务清单确认存在）。
	s0, _ := New([]float64{3.5}, 1)
	if v, err := s0.Item(); err != nil || v != 3.5 {
		t.Fatalf("Item: %v %v", v, err)
	}
}

func TestGruCellPins(t *testing.T) {
	// torch 2.12.1 _VF.gru_cell 探针钉值（脚本记录）。
	inp, _ := New([]float64{1, 2, 3, 4}, 2, 2)
	h0, _ := New([]float64{0.5, -0.5, 0.1, 0.2}, 2, 2)
	wIh, _ := New([]float64{0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.2, 0.1, 0.4, 0.3, 0.6, 0.5}, 6, 2)
	wHh, _ := New([]float64{1, 0, 0, 1, -1, 1, 0.5, 0.5, 1, -1, -0.5, 1}, 6, 2)
	bIh, _ := New([]float64{0.1, 0.2, 0.3, 0.1, 0.2, 0.3}, 6)
	bHh, _ := Zeros[float64](6)
	got, err := GruCell(inp, h0, wIh, wHh, bIh, bHh)
	if err != nil {
		t.Fatal(err)
	}
	torch0 := 0.6238043904304504
	torch1 := 0.021577775478363037
	if !approxF(got.Impl.Data[:2], []float64{torch0, torch1}, 1e-7) {
		t.Fatalf("gru_cell pin row0: %v vs [%v, %v]", got.Impl.Data[:2], torch0, torch1)
	}
	torch2 := 0.1118764877319336
	torch3 := 0.3780680298805237
	if !approxF(got.Impl.Data[2:], []float64{torch2, torch3}, 1e-7) {
		t.Fatalf("gru_cell pin row1: %v", got.Impl.Data[2:])
	}
	// bias=nil。
	if _, err := GruCell(inp, h0, wIh, wHh, nil, nil); err != nil {
		t.Fatalf("gru_cell bias nil: %v", err)
	}
	// 1-D 拒绝（torch batch-size 报错探针钉语义：非 batched 非法）。
	h1d, _ := New([]float64{0.5, -0.5}, 2)
	x1d, _ := inp.View(4)
	if _, err := GruCell(x1d, h1d, wIh, wHh, bIh, bHh); err == nil {
		t.Fatal("gru_cell 1-D must error")
	}
	// FD。
	runFDAll(t, "gru_cell", []*Tensor[float64]{fdLeafT([]float64{1, 2, 3, 4}, 2, 2), fdLeafT([]float64{0.5, -0.5, 0.1, 0.2}, 2, 2)},
		func(leaves []*Tensor[float64]) (*Tensor[float64], error) {
			wi, _ := New([]float64{0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.2, 0.1, 0.4, 0.3, 0.6, 0.5}, 6, 2)
			wh, _ := New([]float64{1, 0, 0, 1, -1, 1, 0.5, 0.5, 1, -1, -0.5, 1}, 6, 2)
			bi, _ := New([]float64{0.1, 0.2, 0.3, 0.1, 0.2, 0.3}, 6)
			bh, _ := Zeros[float64](6)
			return GruCell(leaves[0], leaves[1], wi, wh, bi, bh)
		})
}

func TestLinearFunctional(t *testing.T) {
	// F.linear 探针钉：x=I(2), W=[[1,2],[3,4]] -> [[1,3],[2,4]]；bias [1,-1] -> [[2,2],[3,3]]。
	x, _ := New([]float64{1, 0, 0, 1}, 2, 2)
	w, _ := New([]float64{1, 2, 3, 4}, 2, 2)
	got, err := Linear(x, w, nil)
	if err != nil || !slices.Equal(got.Impl.Data, []float64{1, 3, 2, 4}) {
		t.Fatalf("linear pin: %v %v", got.Impl.Data, err)
	}
	bias, _ := New([]float64{1, -1}, 2)
	got2, err := Linear(x, w, bias)
	if err != nil || !slices.Equal(got2.Impl.Data, []float64{2, 2, 3, 3}) {
		t.Fatalf("linear bias pin: %v %v", got2.Impl.Data, err)
	}
	// FD。
	runFDAll(t, "linear", []*Tensor[float64]{fdLeafT([]float64{1, 0, 0, 1}, 2, 2), fdLeafT([]float64{1, 2, 3, 4}, 2, 2)},
		func(leaves []*Tensor[float64]) (*Tensor[float64], error) {
			b, _ := New([]float64{1, -1}, 2)
			return Linear(leaves[0], leaves[1], b)
		})
}

func TestCompareInplace(t *testing.T) {
	// torch 2.12.1 探针：eq_/ge_/gt_/le_ 对 int/float/bool self 均合法，
	// 写回 self dtype 的 0/1。
	i, _ := New([]int64{1, 2, 3}, 3)
	o, _ := New([]int64{1, 1, 3}, 3)
	if _, err := i.EqInplace(o); err != nil || !slices.Equal(i.Impl.Data, []int64{1, 0, 1}) {
		t.Fatalf("eq_ int pin [1,0,1]: %v %v", i.Impl.Data, err)
	}
	f, _ := New([]float64{1, 3}, 2)
	o2, _ := New([]float64{2, 2}, 2)
	if _, err := f.GtInplace(o2); err != nil || !slices.Equal(f.Impl.Data, []float64{0, 1}) {
		t.Fatalf("gt_ float pin [0,1]: %v %v", f.Impl.Data, err)
	}
	bb, _ := New([]bool{true, false}, 2)
	bt, _ := New([]bool{true, true}, 2)
	if _, err := bb.GeInplace(bt); err != nil || !slices.Equal(bb.Impl.Data, []bool{true, false}) {
		t.Fatalf("ge_ bool pin [true,false]: %v %v", bb.Impl.Data, err)
	}
	l, _ := New([]float64{1, 2}, 2)
	lt, _ := New([]float64{2, 1}, 2)
	if _, err := l.LeInplace(lt); err != nil || !slices.Equal(l.Impl.Data, []float64{1, 0}) {
		t.Fatalf("le_ pin [1,0]: %v %v", l.Impl.Data, err)
	}
	// 广播 [1]->[3]。
	z3, _ := New([]int64{7, 0, 7}, 3)
	one, _ := New([]int64{7}, 1)
	if _, err := z3.EqInplace(one); err != nil || !slices.Equal(z3.Impl.Data, []int64{1, 0, 1}) {
		t.Fatalf("eq_ broadcast [1]->[3]: %v %v", z3.Impl.Data, err)
	}
	// self-shrink 报错。
	sh, _ := Zeros[float64](3)
	bad, _ := Zeros[float64](2)
	if _, err := sh.EqInplace(bad); err == nil {
		t.Fatal("eq_ self-shrink must error (torch probe)")
	}
	// 图守卫。
	g := fdLeafT([]float64{1, 2}, 2)
	if _, err := g.EqInplace(g); err == nil {
		t.Fatal("eq_ on grad-tracked tensor must error")
	}
}

// TestFillScalarMapping: FillScalar（tensor_meta.go 既有）映射报告——
// aten::fill.Scalar 语义 = 全新全值张量，探针 torch.full 形状/值一致。
func TestFillScalarMapping(t *testing.T) {
	x := mfF(t, []float64{1, 2, 3, 4}, 2, 2)
	f, err := x.FillScalar(7)
	if err != nil {
		t.Fatal(err)
	}
	if !slices.Equal(f.Shape(), []int{2, 2}) || !slices.Equal(f.Data(), []float64{7, 7, 7, 7}) {
		t.Fatalf("FillScalar %v %v", f.Shape(), f.Data())
	}
}
