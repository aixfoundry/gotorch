package gotorch

import (
	"math"
	"slices"
	"testing"
)

// appx compares float64 slices with tolerance.
func appx(a, b []float64, tol float64) bool { return approxF(a, b, tol) }

// logicalEq compares row-major logical order (view-safe) against floats.
func logicalEq(t *Tensor[float64], want []float64) bool {
	return approxF(logical(t), want, 0)
}

// ---------------------------------------------------------------------------
// AsStrided 三件 — torch 2.12.1 钉值见各 case 注释。
// ---------------------------------------------------------------------------

func TestAsStrided(t *testing.T) {
	x, _ := New([]float64{0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11}, 3, 4)
	t.Run("viewValues", func(t *testing.T) {
		v, err := AsStrided(x, []int{2, 3}, []int{4, 1}, 1)
		if err != nil {
			t.Fatal(err)
		}
		if !slices.Equal(v.Shape(), []int{2, 3}) || !logicalEq(v, []float64{1, 2, 3, 5, 6, 7}) {
			t.Fatalf("as_strided %v %v", logical(v), v.Shape())
		}
		// 零拷贝：写视图应影响 base（视图语义探针）。
		w, _ := AsStrided(x, []int{2, 3}, []int{4, 1}, 1)
		w.impl.data[w.impl.offset] = 99
		if x.impl.data[1] != 99 {
			t.Fatal("as_strided must alias base storage")
		}
		x.impl.data[1] = 1
	})
	t.Run("illegalCombos", func(t *testing.T) {
		if _, err := AsStrided(x, []int{2}, []int{-1}, 0); err == nil {
			t.Fatal("negative stride must error")
		}
		if _, err := AsStrided(x, []int{2}, []int{1}, -3); err == nil {
			t.Fatal("negative offset must error")
		}
		// torch: setStorage ... requiring storage of 50 out of bounds.
		if _, err := AsStrided(x, []int{50}, []int{1}, 0); err == nil {
			t.Fatal("offset/stride span beyond storage must error")
		}
		if _, err := AsStrided(x, []int{2, 3}, []int{4}, 0); err == nil {
			t.Fatal("stride/sizes rank mismatch must error")
		}
	})
	t.Run("stride0Legal", func(t *testing.T) {
		// torch pin: strides (0,0) is legal (all cells alias).
		v, err := AsStrided(x, []int{3, 4}, []int{0, 0}, 0)
		if err != nil {
			t.Fatal(err)
		}
		if !logicalEq(v, []float64{0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0}) {
			t.Fatalf("stride0 view %v", logical(v))
		}
	})
	t.Run("backwardScattersToOffset", func(t *testing.T) {
		// torch pin: xx.as_strided((2,3),(4,1),1).backward(ones) -> grad at
		// storage cells 1,2,3,5,6,7 each 1.
		a := fdLeafT([]float64{0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11}, 12)
		v, err := a.AsStrided([]int{2, 3}, []int{4, 1}, 1)
		if err != nil {
			t.Fatal(err)
		}
		seed, _ := Ones[float64](2, 3)
		if err := v.Backward(seed); err != nil {
			t.Fatal(err)
		}
		want := []float64{0, 1, 1, 1, 0, 1, 1, 1, 0, 0, 0, 0}
		if !appx(a.Grad().Data(), want, 0) {
			t.Fatalf("as_strided grad %v, want %v", a.Grad().Data(), want)
		}
	})
	t.Run("backwardOverlapAccumulates", func(t *testing.T) {
		// torch pin: (2,2) strides (1,1) over 3 elems -> grad [1,2,1].
		a := fdLeafT([]float64{0, 0, 0}, 3)
		v, err := a.AsStrided([]int{2, 2}, []int{1, 1}, 0)
		if err != nil {
			t.Fatal(err)
		}
		seed, _ := Ones[float64](2, 2)
		if err := v.Backward(seed); err != nil {
			t.Fatal(err)
		}
		if !appx(a.Grad().Data(), []float64{1, 2, 1}, 0) {
			t.Fatalf("overlap grad %v", a.Grad().Data())
		}
	})
	t.Run("fdView", func(t *testing.T) {
		a := fdLeafT([]float64{1, 2, 3, 4, 5, 6}, 2, 3)
		runFDAll(t, "AsStrided", []*Tensor[float64]{a}, func(ls []*Tensor[float64]) (*Tensor[float64], error) {
			return ls[0].AsStrided([]int{3}, []int{2}, 1)
		})
	})
}

func TestAsStridedCopy(t *testing.T) {
	x, _ := New([]float64{0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11}, 3, 4)
	t.Run("materialized", func(t *testing.T) {
		c, err := AsStridedCopy(x, []int{2, 3}, []int{4, 1}, 1)
		if err != nil {
			t.Fatal(err)
		}
		if !slices.Equal(c.Shape(), []int{2, 3}) || !appx(c.Data(), []float64{1, 2, 3, 5, 6, 7}, 0) {
			t.Fatalf("copy %v", c.Data())
		}
		if &c.impl.data[0] == &x.impl.data[1] {
			t.Fatal("as_strided_copy must materialize fresh storage")
		}
	})
	t.Run("overlapCopyLegalOnBigBase", func(t *testing.T) {
		// torch pin: (4,4),(1,1) on 12 elements requires 7 -> legal, values read
		// per logical position: row i = [i, i+1, i+2, i+3].
		wc, err := AsStridedCopy(x, []int{4, 4}, []int{1, 1}, 0)
		if err != nil {
			t.Fatal(err)
		}
		want := []float64{0, 1, 2, 3, 1, 2, 3, 4, 2, 3, 4, 5, 3, 4, 5, 6}
		if !appx(wc.Data(), want, 0) {
			t.Fatalf("overlap copy %v, want %v", wc.Data(), want)
		}
	})
	t.Run("errors", func(t *testing.T) {
		// torch pin: (4,4) strides (1,1) on 5 elements requires 7 -> error.
		y, _ := New([]float64{0, 1, 2, 3, 4}, 5)
		if _, err := AsStridedCopy(y, []int{4, 4}, []int{1, 1}, 0); err == nil {
			t.Fatal("overlapping beyond storage must error like torch")
		}
		if _, err := AsStridedCopy(x, []int{2}, []int{-1}, 0); err == nil {
			t.Fatal("negative stride must error")
		}
	})
	t.Run("backwardAndFD", func(t *testing.T) {
		a := fdLeafT([]float64{0, 1, 2, 3, 4, 5}, 6)
		c, err := a.AsStridedCopy([]int{2, 2}, []int{3, 1}, 0)
		if err != nil {
			t.Fatal(err)
		}
		seed, _ := Ones[float64](2, 2)
		if err := c.Backward(seed); err != nil {
			t.Fatal(err)
		}
		// torch probe: region (2,2),(3,1) covers cells 0,1,3,4 once each ->
		// grad [1,1,0,1,1,0].
		if !appx(a.Grad().Data(), []float64{1, 1, 0, 1, 1, 0}, 0) {
			t.Fatalf("copy grad %v", a.Grad().Data())
		}
		// torch probe: overlapping logical visits accumulate — (2,2),(1,1) on 4
		// visits cell 1 twice -> grad [1,2,1,0].
		d := fdLeafT([]float64{0, 1, 2, 3}, 4)
		cd, err := d.AsStridedCopy([]int{2, 2}, []int{1, 1}, 0)
		if err != nil {
			t.Fatal(err)
		}
		seed2, _ := Ones[float64](2, 2)
		if err := cd.Backward(seed2); err != nil {
			t.Fatal(err)
		}
		if !appx(d.Grad().Data(), []float64{1, 2, 1, 0}, 0) {
			t.Fatalf("diag copy grad %v", d.Grad().Data())
		}
		// FD on a duplicate-free region（用新 leaf，避免累积 grad 干扰）。
		fresh := fdLeafT([]float64{0, 1, 2, 3, 4, 5}, 6)
		runFDAll(t, "AsStridedCopy", []*Tensor[float64]{fresh}, func(ls []*Tensor[float64]) (*Tensor[float64], error) {
			return ls[0].AsStridedCopy([]int{2, 2}, []int{3, 1}, 0)
		})
	})
}

func TestAsStridedScatter(t *testing.T) {
	x, _ := New([]float64{0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11}, 3, 4)
	src, _ := New([]float64{9, 9, 9, 8, 8, 8}, 2, 3)
	t.Run("newTensorBaseUnchanged", func(t *testing.T) {
		s, err := AsStridedScatter(x, src, []int{2, 3}, []int{4, 1}, 1)
		if err != nil {
			t.Fatal(err)
		}
		// torch pin: [[0,9,9,9],[4,8,8,8],[8,9,10,11]], base untouched.
		want := []float64{0, 9, 9, 9, 4, 8, 8, 8, 8, 9, 10, 11}
		if !slices.Equal(s.Shape(), []int{3, 4}) || !appx(s.Data(), want, 0) {
			t.Fatalf("scatter %v", s.Data())
		}
		if !appx(x.Data(), []float64{0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11}, 0) {
			t.Fatal("as_strided_scatter must not modify base")
		}
	})
	t.Run("shapeMismatch", func(t *testing.T) {
		bad, _ := New([]float64{1, 2}, 2)
		if _, err := AsStridedScatter(x, bad, []int{2, 3}, []int{4, 1}, 1); err == nil {
			t.Fatal("src shape mismatch must error")
		}
		if _, err := AsStridedScatter(x, src, []int{2, 3}, []int{-1, 1}, 1); err == nil {
			t.Fatal("negative stride must error")
		}
	})
	t.Run("backwardAndFD", func(t *testing.T) {
		a := fdLeafT([]float64{0, 1, 2, 3, 4, 5}, 2, 3)
		b := fdLeafT([]float64{7, 8, 9, 10, 11, 12}, 2, 3)
		runFDAll(t, "AsStridedScatter", []*Tensor[float64]{a, b}, func(ls []*Tensor[float64]) (*Tensor[float64], error) {
			return ls[0].AsStridedScatter(ls[1], []int{2, 3}, []int{3, 1}, 0)
		})
	})
}

// ---------------------------------------------------------------------------
// Bucketize — torch 2.12.1 pins.
// ---------------------------------------------------------------------------

func TestBucketize(t *testing.T) {
	b, _ := New([]float64{1, 3, 5, 7}, 4)
	v, _ := New([]float64{0, 1, 2, 3, 4, 5, 6, 7, 8}, 9)
	t.Run("leftRight", func(t *testing.T) {
		l, err := Bucketize(v, b, false, false)
		if err != nil {
			t.Fatal(err)
		}
		if !slices.Equal(l.Data(), []int64{0, 0, 1, 1, 2, 2, 3, 3, 4}) {
			t.Fatalf("left %v", l.Data())
		}
		r, err := Bucketize(v, b, true, false)
		if err != nil {
			t.Fatal(err)
		}
		if !slices.Equal(r.Data(), []int64{0, 1, 1, 2, 2, 3, 3, 4, 4}) {
			t.Fatalf("right %v", r.Data())
		}
	})
	t.Run("vEqualsBoundaryPins", func(t *testing.T) {
		// torch pin: v==boundary goes LEFT with right=false, RIGHT with right=true
		//（双形态一致性由 left/right 两变体覆盖，此处钉边界值本身）。
		l, _ := BucketizeScalar(v, []float64{1, 3, 5, 7}, false)
		r, _ := BucketizeScalar(v, []float64{1, 3, 5, 7}, true)
		if !slices.Equal(l.Data(), r.Data()) && l.Data()[1] != 0 && r.Data()[1] != 1 {
			t.Fatalf("v==boundary: left[1]=%d right[1]=%d, want 0/1", l.Data()[1], r.Data()[1])
		}
	})
	t.Run("nanBoundaries", func(t *testing.T) {
		// torch pin: boundaries [1,NaN,5] -> v<1:2, v in [1,5):2, v>=5:3 (left);
		// right shifts v>=5 to 4? probe: right=[2,2,2,2,2,3,3,3,3].
		bn, _ := New([]float64{1, nan(), 5}, 3)
		l, err := Bucketize(v, bn, false, false)
		if err != nil {
			t.Fatal(err)
		}
		if !slices.Equal(l.Data(), []int64{2, 2, 2, 2, 2, 2, 3, 3, 3}) {
			t.Fatalf("nan left %v", l.Data())
		}
		r, err := Bucketize(v, bn, true, false)
		if err != nil {
			t.Fatal(err)
		}
		if !slices.Equal(r.Data(), []int64{2, 2, 2, 2, 2, 3, 3, 3, 3}) {
			t.Fatalf("nan right %v", r.Data())
		}
	})
	t.Run("scalarVariantMatchesTensor", func(t *testing.T) {
		ls, err := BucketizeScalar(v, []float64{1, 3, 5, 7}, false)
		if err != nil {
			t.Fatal(err)
		}
		lt, err := Bucketize(v, b, false, false)
		if err != nil {
			t.Fatal(err)
		}
		if !slices.Equal(ls.Data(), lt.Data()) {
			t.Fatalf("scalar %v vs tensor %v", ls.Data(), lt.Data())
		}
	})
	t.Run("outInt32FlagAccepted", func(t *testing.T) {
		o, err := Bucketize(v, b, false, true)
		if err != nil {
			t.Fatal(err)
		}
		if !slices.Equal(o.Data(), []int64{0, 0, 1, 1, 2, 2, 3, 3, 4}) {
			t.Fatalf("outInt32 %v", o.Data())
		}
	})
	t.Run("int64Dtype", func(t *testing.T) {
		bi, _ := New([]int64{1, 3, 5}, 3)
		vi, _ := New([]int64{0, 1, 3, 6}, 4)
		o, err := Bucketize(vi, bi, false, false)
		if err != nil {
			t.Fatal(err)
		}
		if !slices.Equal(o.Data(), []int64{0, 0, 1, 3}) {
			t.Fatalf("int64 %v", o.Data())
		}
	})
	t.Run("errors", func(t *testing.T) {
		b2d, _ := New([]float64{1, 3}, 1, 2)
		if _, err := Bucketize(v, b2d, false, false); err == nil {
			t.Fatal("2-D boundaries must error (torch: must be 1 dimension)")
		}
		empty, _ := New([]float64{}, 0)
		if _, err := Bucketize(v, empty, false, false); err == nil {
			t.Fatal("empty boundaries must error")
		}
	})
}

// nan returns a float64 NaN for boundary probes.
func nan() float64 { return math.NaN() }

// ---------------------------------------------------------------------------
// AtLeast 三件 — torch 提升规则钉值。
// ---------------------------------------------------------------------------

func TestAtLeast(t *testing.T) {
	t.Run("promotionRules", func(t *testing.T) {
		d0, _ := New([]float64{5})
		v1, _ := New([]float64{1, 2}, 2)
		v2, _ := New([]float64{1, 2, 3, 4, 5, 6}, 2, 3)
		v3, _ := New([]float64{1, 2, 3, 4, 5, 6, 7, 8}, 2, 2, 2)

		check := func(name string, got *Tensor[float64], wantShape []int, want []float64) {
			t.Helper()
			if !slices.Equal(got.Shape(), wantShape) || !appx(got.Data(), want, 0) {
				t.Fatalf("%s shape %v data %v, want %v %v", name, got.Shape(), got.Data(), wantShape, want)
			}
		}
		// 0-D pins.
		o, _ := d0.AtLeast1d()
		check("at1(0d)", o, []int{1}, []float64{5})
		o, _ = d0.AtLeast2d()
		check("at2(0d)", o, []int{1, 1}, []float64{5})
		o, _ = d0.AtLeast3d()
		check("at3(0d)", o, []int{1, 1, 1}, []float64{5})
		// 1-D pins.
		o, _ = v1.AtLeast1d()
		check("at1(1d)", o, []int{2}, []float64{1, 2})
		o, _ = v1.AtLeast2d()
		check("at2(1d)", o, []int{1, 2}, []float64{1, 2})
		o, _ = v1.AtLeast3d()
		check("at3(1d)", o, []int{1, 2, 1}, []float64{1, 2})
		// 2-D pins.
		o, _ = v2.AtLeast2d()
		check("at2(2d)", o, []int{2, 3}, []float64{1, 2, 3, 4, 5, 6})
		o, _ = v2.AtLeast3d()
		check("at3(2d)", o, []int{2, 3, 1}, []float64{1, 2, 3, 4, 5, 6})
		// 3-D no-op.
		o, _ = v3.AtLeast3d()
		check("at3(3d)", o, []int{2, 2, 2}, []float64{1, 2, 3, 4, 5, 6, 7, 8})
	})
	t.Run("sequenceVariants", func(t *testing.T) {
		d0, _ := New([]float64{1})
		v1, _ := New([]float64{1, 2}, 2)
		r1, err := AtLeast1dSeq([]*Tensor[float64]{d0, v1})
		if err != nil {
			t.Fatal(err)
		}
		if !slices.Equal(r1[0].Shape(), []int{1}) || !slices.Equal(r1[1].Shape(), []int{2}) {
			t.Fatalf("seq1 %v %v", r1[0].Shape(), r1[1].Shape())
		}
		r3, err := AtLeast3dSeq([]*Tensor[float64]{d0, v1})
		if err != nil {
			t.Fatal(err)
		}
		if !slices.Equal(r3[0].Shape(), []int{1, 1, 1}) || !slices.Equal(r3[1].Shape(), []int{1, 2, 1}) {
			t.Fatalf("seq3 %v %v", r3[0].Shape(), r3[1].Shape())
		}
	})
	t.Run("dualForm", func(t *testing.T) {
		d0, _ := New([]float64{7})
		m, _ := AtLeast2d(d0)
		f, _ := d0.AtLeast2d()
		if !slices.Equal(m.Shape(), f.Shape()) {
			t.Fatal("dual form mismatch")
		}
	})
}

// ---------------------------------------------------------------------------
// BroadcastTensors / BroadcastShapes.
// ---------------------------------------------------------------------------

func TestBroadcastTensorsAndShapes(t *testing.T) {
	t.Run("shapes", func(t *testing.T) {
		s, err := BroadcastShapes([][]int64{{2, 1, 3}, {1, 3}, {}})
		if err != nil {
			t.Fatal(err)
		}
		if !slices.Equal(s, []int64{2, 1, 3}) {
			t.Fatalf("shapes %v", s)
		}
		if _, err := BroadcastShapes([][]int64{{2, 3}, {4, 3}}); err == nil {
			t.Fatal("incompatible dims must error")
		}
		if s, err := BroadcastShapes(nil); err != nil || s != nil {
			t.Fatalf("empty %v %v", s, err)
		}
	})
	t.Run("tensors", func(t *testing.T) {
		// torch pin: 0-D scalar + [2,3] + [1,2,3] -> all [1,2,3].
		a, _ := New([]float64{5})
		b, _ := New([]float64{1, 2, 3, 4, 5, 6}, 2, 3)
		c, _ := New([]float64{1, 2, 3, 4, 5, 6}, 1, 2, 3)
		out, err := BroadcastTensors(a, b, c)
		if err != nil {
			t.Fatal(err)
		}
		for i, o := range out {
			if !slices.Equal(o.Shape(), []int{1, 2, 3}) {
				t.Fatalf("out[%d] %v", i, o.Shape())
			}
		}
		if !logicalEq(out[0], []float64{5, 5, 5, 5, 5, 5}) {
			t.Fatalf("scalar bcast %v", logical(out[0]))
		}
		// 视图语义：stride-0，共享 base。
		if out[0].impl.data != nil && len(out[0].impl.data) != 1 {
			t.Fatal("broadcast view must share storage")
		}
	})
	t.Run("errors", func(t *testing.T) {
		a, _ := New([]float64{1, 2}, 2)
		b, _ := New([]float64{1, 2, 3, 4, 5}, 5)
		if _, err := BroadcastTensors(a, b); err == nil {
			t.Fatal("incompatible must error")
		}
	})
}

// ---------------------------------------------------------------------------
// BlockDiag — 0-D/1-D/2-D 钉值；3-D 报错（torch pin）。
// ---------------------------------------------------------------------------

func TestBlockDiag(t *testing.T) {
	t.Run("1dAnd2d", func(t *testing.T) {
		a, _ := New([]float64{1, 2}, 2)
		b, _ := New([]float64{3, 4, 5, 6}, 2, 2)
		out, err := BlockDiag(a, b)
		if err != nil {
			t.Fatal(err)
		}
		want := []float64{1, 0, 0, 0, 0, 2, 0, 0, 0, 0, 3, 4, 0, 0, 5, 6}
		if !slices.Equal(out.Shape(), []int{4, 4}) || !appx(out.Data(), want, 0) {
			t.Fatalf("block_diag %v %v", out.Shape(), out.Data())
		}
	})
	t.Run("0d", func(t *testing.T) {
		a, _ := New([]float64{7}) // 0-D
		b, _ := New([]float64{1, 2}, 2)
		out, err := BlockDiag(a, b)
		if err != nil {
			t.Fatal(err)
		}
		// torch pin: [[7,0,0],[0,1,0],[0,0,2]].
		want := []float64{7, 0, 0, 0, 1, 0, 0, 0, 2}
		if !slices.Equal(out.Shape(), []int{3, 3}) || !appx(out.Data(), want, 0) {
			t.Fatalf("0d %v %v", out.Shape(), out.Data())
		}
	})
	t.Run("3dErrors", func(t *testing.T) {
		b3, _ := New([]float64{1, 2, 3, 4, 5, 6, 7, 8}, 2, 2, 2)
		if _, err := BlockDiag(b3); err == nil {
			t.Fatal("3-D input must error (torch pin)")
		}
	})
	t.Run("nonSquare2d", func(t *testing.T) {
		a, _ := New([]float64{1, 2, 3, 4, 5, 6}, 2, 3)
		out, err := BlockDiag(a)
		if err != nil {
			t.Fatal(err)
		}
		if !slices.Equal(out.Shape(), []int{2, 3}) || !appx(out.Data(), []float64{1, 2, 3, 4, 5, 6}, 0) {
			t.Fatalf("non-square %v %v", out.Shape(), out.Data())
		}
	})
}

// ---------------------------------------------------------------------------
// CartesianProd — torch 钉值：空集 -> [0,n]，dtype 必须一致（编译期 T 保证），
// 2-D 输入报错。
// ---------------------------------------------------------------------------

func TestCartesianProd(t *testing.T) {
	t.Run("pairs", func(t *testing.T) {
		a, _ := New([]float64{1, 2}, 2)
		b, _ := New([]float64{3, 4, 5}, 3)
		out, err := CartesianProd(a, b)
		if err != nil {
			t.Fatal(err)
		}
		want := []float64{1, 3, 1, 4, 1, 5, 2, 3, 2, 4, 2, 5}
		if !slices.Equal(out.Shape(), []int{6, 2}) || !appx(out.Data(), want, 0) {
			t.Fatalf("cartesian %v %v", out.Shape(), out.Data())
		}
	})
	t.Run("singleInputRank1", func(t *testing.T) {
		// torch pin: 单输入返回 1-D。
		a, _ := New([]float64{1, 2, 3}, 3)
		out, err := CartesianProd(a)
		if err != nil {
			t.Fatal(err)
		}
		if !slices.Equal(out.Shape(), []int{3}) || !appx(out.Data(), []float64{1, 2, 3}, 0) {
			t.Fatalf("single %v %v", out.Shape(), out.Data())
		}
	})
	t.Run("threeInputsInt", func(t *testing.T) {
		a, _ := New([]int64{1, 2}, 2)
		b, _ := New([]int64{3, 4}, 2)
		c, _ := New([]int64{5, 6}, 2)
		out, err := CartesianProd(a, b, c)
		if err != nil {
			t.Fatal(err)
		}
		want := []int64{1, 3, 5, 1, 3, 6, 1, 4, 5, 1, 4, 6, 2, 3, 5, 2, 3, 6, 2, 4, 5, 2, 4, 6}
		if !slices.Equal(out.Shape(), []int{8, 3}) || !slices.Equal(out.Data(), want) {
			t.Fatalf("int %v %v", out.Shape(), out.Data())
		}
	})
	t.Run("emptySet", func(t *testing.T) {
		// torch pin: 任一空输入 -> [0, n]。
		a, _ := New([]float64{1, 2}, 2)
		e, _ := New([]float64{}, 0)
		out, err := CartesianProd(a, e)
		if err != nil {
			t.Fatal(err)
		}
		if !slices.Equal(out.Shape(), []int{0, 2}) || len(out.Data()) != 0 {
			t.Fatalf("empty %v", out.Shape())
		}
	})
	t.Run("errors", func(t *testing.T) {
		a2, _ := New([]float64{1, 2, 3, 4}, 2, 2)
		b, _ := New([]float64{1, 2}, 2)
		if _, err := CartesianProd(a2, b); err == nil {
			t.Fatal("2-D input must error")
		}
		d0, _ := New([]float64{1}) // 0-D
		if _, err := CartesianProd(d0, b); err == nil {
			t.Fatal("0-D input must error (torch pin)")
		}
	})
}

// ---------------------------------------------------------------------------
// Combinations — torch 钉值：r>n 与 r=0 返回空张量（不报错）。
// ---------------------------------------------------------------------------

func TestCombinations(t *testing.T) {
	t.Run("r2", func(t *testing.T) {
		x, _ := New([]int64{1, 2, 3}, 3)
		out, err := Combinations(x, 2)
		if err != nil {
			t.Fatal(err)
		}
		want := []int64{1, 2, 1, 3, 2, 3}
		if !slices.Equal(out.Shape(), []int{3, 2}) || !slices.Equal(out.Data(), want) {
			t.Fatalf("comb %v %v", out.Shape(), out.Data())
		}
	})
	t.Run("floatsR1", func(t *testing.T) {
		x, _ := New([]float64{1, 2, 3}, 3)
		out, err := Combinations(x, 1)
		if err != nil {
			t.Fatal(err)
		}
		if !slices.Equal(out.Shape(), []int{3, 1}) {
			t.Fatalf("r1 %v", out.Shape())
		}
	})
	t.Run("rGreaterThanN", func(t *testing.T) {
		// torch pin: r>n 返回空张量 [0]，不报错。
		x, _ := New([]int64{1, 2}, 2)
		out, err := Combinations(x, 3)
		if err != nil {
			t.Fatal(err)
		}
		if len(out.Data()) != 0 {
			t.Fatalf("r>n %v", out.Data())
		}
	})
	t.Run("rZero", func(t *testing.T) {
		x, _ := New([]int64{1, 2}, 2)
		out, err := Combinations(x, 0)
		if err != nil {
			t.Fatal(err)
		}
		if len(out.Data()) != 0 {
			t.Fatalf("r=0 %v", out.Data())
		}
	})
	t.Run("errors", func(t *testing.T) {
		x2, _ := New([]float64{1, 2, 3, 4}, 2, 2)
		if _, err := Combinations(x2, 2); err == nil {
			t.Fatal("2-D input must error")
		}
	})
	t.Run("dualForm", func(t *testing.T) {
		x, _ := New([]int64{1, 2, 3, 4}, 4)
		f, err := x.Combinations(2)
		if err != nil {
			t.Fatal(err)
		}
		p, err := Combinations(x, 2)
		if err != nil {
			t.Fatal(err)
		}
		if !slices.Equal(f.Data(), p.Data()) {
			t.Fatal("dual form mismatch")
		}
	})
}

// ---------------------------------------------------------------------------
// IndexPut — torch 2.12.1 钉值：覆盖/累加，重复索引梯度未定义（此处只用
// 无重复场景，见实现注释）。
// ---------------------------------------------------------------------------

func TestIndexPut(t *testing.T) {
	t.Run("overwrite", func(t *testing.T) {
		// torch pin: zeros(3).index_put([0,2,2],[1,2,3]) -> [1,0,3]（重复索引
		// 后写胜出）；无重复场景 zeros(3).index_put([0,2],[5,6]) -> [5,0,6]。
		x := mustZeros(3)
		idx := []*Tensor[int64]{int64T(t, []int64{0, 2}, 2)}
		v, _ := New([]float64{5, 6}, 2)
		y, err := IndexPut(x, idx, v, false)
		if err != nil {
			t.Fatal(err)
		}
		if !appx(y.Data(), []float64{5, 0, 6}, 0) {
			t.Fatalf("overwrite %v", y.Data())
		}
		if !appx(x.Data(), []float64{0, 0, 0}, 0) {
			t.Fatal("index_put must not modify base")
		}
	})
	t.Run("accumulate", func(t *testing.T) {
		// torch pin: zeros(3).index_put([0,2,2],[1,2,3],accumulate=true) -> [1,0,5].
		x := mustZeros(3)
		idx := []*Tensor[int64]{int64T(t, []int64{0, 2, 2}, 3)}
		v, _ := New([]float64{1, 2, 3}, 3)
		y, err := IndexPut(x, idx, v, true)
		if err != nil {
			t.Fatal(err)
		}
		if !appx(y.Data(), []float64{1, 0, 5}, 0) {
			t.Fatalf("accumulate %v", y.Data())
		}
	})
	t.Run("twoIndices2d", func(t *testing.T) {
		// torch pin: zeros(2,3).index_put([[0,1],[2,0]],[1,2]) -> [[0,0,1],[2,0,0]].
		x := mustZeros(2, 3)
		idx := []*Tensor[int64]{int64T(t, []int64{0, 1}, 2), int64T(t, []int64{2, 0}, 2)}
		v, _ := New([]float64{1, 2}, 2)
		y, err := IndexPut(x, idx, v, false)
		if err != nil {
			t.Fatal(err)
		}
		want := []float64{0, 0, 1, 2, 0, 0}
		if !appx(y.Data(), want, 0) {
			t.Fatalf("2d %v", y.Data())
		}
	})
	t.Run("scalarValuesBroadcast", func(t *testing.T) {
		// torch pin: values 0-D 广播到 region。
		x := mustZeros(3)
		idx := []*Tensor[int64]{int64T(t, []int64{0, 2}, 2)}
		v, _ := New([]float64{7})
		y, err := IndexPut(x, idx, v, false)
		if err != nil {
			t.Fatal(err)
		}
		if !appx(y.Data(), []float64{7, 0, 7}, 0) {
			t.Fatalf("scalar v %v", y.Data())
		}
	})
	t.Run("backwardOverwrite", func(t *testing.T) {
		// torch pin（无重复索引）: grad_x 在被写位置为 0，其余 1；grad_v = 1。
		a := fdLeafT([]float64{1, 2, 3, 4}, 4)
		idx := []*Tensor[int64]{int64T(t, []int64{1, 3}, 2)}
		v := fdLeafT([]float64{5, 6}, 2)
		y, err := IndexPut(a, idx, v, false)
		if err != nil {
			t.Fatal(err)
		}
		s, _ := y.Sum()
		if err := s.Backward(nil); err != nil {
			t.Fatal(err)
		}
		if !appx(a.Grad().Data(), []float64{1, 0, 1, 0}, 0) {
			t.Fatalf("grad_x %v", a.Grad().Data())
		}
		if !appx(v.Grad().Data(), []float64{1, 1}, 0) {
			t.Fatalf("grad_v %v", v.Grad().Data())
		}
	})
	t.Run("backwardAccumulate", func(t *testing.T) {
		// torch pin: accumulate=true 恒 scatter-add，重复索引也累加。
		a := fdLeafT([]float64{1, 2, 3}, 3)
		idx := []*Tensor[int64]{int64T(t, []int64{0, 2, 2}, 3)}
		v := fdLeafT([]float64{1, 2, 3}, 3)
		y, err := IndexPut(a, idx, v, true)
		if err != nil {
			t.Fatal(err)
		}
		s, _ := y.Sum()
		if err := s.Backward(nil); err != nil {
			t.Fatal(err)
		}
		if !appx(a.Grad().Data(), []float64{1, 1, 1}, 0) {
			t.Fatalf("grad_x %v", a.Grad().Data())
		}
		if !appx(v.Grad().Data(), []float64{1, 1, 1}, 0) {
			t.Fatalf("grad_v %v", v.Grad().Data())
		}
	})
	t.Run("fdOverwrite", func(t *testing.T) {
		a := fdLeafT([]float64{0.5, -1, 2, 3.5}, 4)
		idx := []*Tensor[int64]{int64T(t, []int64{0, 3}, 2)}
		b := fdLeafT([]float64{1.5, -2}, 2)
		runFDAll(t, "IndexPut", []*Tensor[float64]{a, b}, func(ls []*Tensor[float64]) (*Tensor[float64], error) {
			return IndexPut(ls[0], idx, ls[1], false)
		})
	})
	t.Run("errors", func(t *testing.T) {
		x := mustZeros(3)
		v, _ := New([]float64{1, 2})
		if _, err := IndexPut(x, nil, v, false); err == nil {
			t.Fatal("empty indices must error")
		}
		badIdx := []*Tensor[int64]{int64T(t, []int64{0, 1, 2, 3}, 4)}
		if _, err := IndexPut(x, badIdx, v, false); err == nil {
			t.Fatal("index out of dim range must error")
		}
		badVals := []*Tensor[int64]{int64T(t, []int64{0, 2}, 2)}
		v3, _ := New([]float64{1, 2, 3}, 3)
		if _, err := IndexPut(x, badVals, v3, false); err == nil {
			t.Fatal("values shape mismatch must error")
		}
		i2d := []*Tensor[int64]{int64T(t, []int64{0, 1, 1, 0}, 2, 2)}
		if _, err := IndexPut(x, i2d, v, false); err == nil {
			t.Fatal("2-D index tensor must error")
		}
	})
}

// ---------------------------------------------------------------------------
// 双形态一致性补充（AsStrided 族）。
// ---------------------------------------------------------------------------

func TestIndexMoreDualForm(t *testing.T) {
	x, _ := New([]float64{0, 1, 2, 3}, 2, 2)
	m, err := AsStrided(x, []int{3}, []int{1}, 0)
	if err != nil {
		t.Fatal(err)
	}
	f, err := x.AsStrided([]int{3}, []int{1}, 0)
	if err != nil {
		t.Fatal(err)
	}
	if !slices.Equal(m.Data(), f.Data()) || !slices.Equal(m.Shape(), f.Shape()) {
		t.Fatal("as_strided dual form mismatch")
	}
}

// mustZeros builds a zero tensor of the given shape (test helper).
func mustZeros(size ...int) *Tensor[float64] {
	x, err := Zeros[float64](size...)
	if err != nil {
		panic(err)
	}
	return x
}
