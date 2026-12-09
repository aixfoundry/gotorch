package gotorch

import (
	"math"
	"slices"
	"testing"
)

// torch 钉值来源：真 torch 2.12.1+cu130 探针（gotorch-py3 wrapper），2026-12
// W38 会话钉死；数值直接写死。

func TestSearchSortedPins(t *testing.T) {
	t.Run("int64LeftRight", func(t *testing.T) {
		seq, _ := New([]int64{1, 3, 3, 5, 7}, 5)
		v, _ := New([]int64{0, 3, 4, 8}, 4)
		l, err := SearchSorted(seq, v, false, nil)
		if err != nil {
			t.Fatal(err)
		}
		// torch: searchsorted(tensor([1,3,3,5,7]), tensor([0,3,4,8])) = [0,1,3,5]
		if !slices.Equal(l.Data(), []int64{0, 1, 3, 5}) {
			t.Fatalf("left %v", l.Data())
		}
		r, _ := SearchSorted(seq, v, true, nil)
		// torch right=True = [0,3,3,5]
		if !slices.Equal(r.Data(), []int64{0, 3, 3, 5}) {
			t.Fatalf("right %v", r.Data())
		}
	})
	t.Run("sorter", func(t *testing.T) {
		// torch: seq=[5,1,7,3,3], sorter=argsort(seq)=[1,3,4,0,2];
		// values [0,3,4,8] -> left [0,1,3,5], right [0,3,3,5]
		seq, _ := New([]int64{5, 1, 7, 3, 3}, 5)
		sorter, _ := New([]int64{1, 3, 4, 0, 2}, 5)
		v, _ := New([]int64{0, 3, 4, 8}, 4)
		l, err := SearchSorted(seq, v, false, sorter)
		if err != nil {
			t.Fatal(err)
		}
		if !slices.Equal(l.Data(), []int64{0, 1, 3, 5}) {
			t.Fatalf("sorter left %v", l.Data())
		}
		r, _ := SearchSorted(seq, v, true, sorter)
		if !slices.Equal(r.Data(), []int64{0, 3, 3, 5}) {
			t.Fatalf("sorter right %v", r.Data())
		}
	})
	t.Run("floatBoundaries", func(t *testing.T) {
		seq, _ := New([]float64{1, 3, 5, 7}, 4)
		v, _ := New([]float64{-1, 1, 3, 3.5, 5, 7, 8}, 7)
		l, err := SearchSorted(seq, v, false, nil)
		if err != nil {
			t.Fatal(err)
		}
		// torch: [-1,1,3,3.5,5,7,8] -> [0,0,1,2,2,3,4]
		if !slices.Equal(l.Data(), []int64{0, 0, 1, 2, 2, 3, 4}) {
			t.Fatalf("float left %v", l.Data())
		}
	})
	t.Run("twoDimBatch", func(t *testing.T) {
		// torch: seq=[[1,3,5],[2,4,6]], values=[[0,3,9],[4,5,1]]
		// left=[[0,1,3],[1,2,0]] right=[[0,2,3],[2,2,0]]
		seq, _ := New([]float64{1, 3, 5, 2, 4, 6}, 2, 3)
		v, _ := New([]float64{0, 3, 9, 4, 5, 1}, 2, 3)
		l, err := SearchSorted(seq, v, false, nil)
		if err != nil {
			t.Fatal(err)
		}
		if !slices.Equal(l.Data(), []int64{0, 1, 3, 1, 2, 0}) {
			t.Fatalf("2d left %v", l.Data())
		}
		r, _ := SearchSorted(seq, v, true, nil)
		if !slices.Equal(r.Data(), []int64{0, 2, 3, 2, 2, 0}) {
			t.Fatalf("2d right %v", r.Data())
		}
	})
	t.Run("nanValueTail", func(t *testing.T) {
		// torch pin: v=NaN in clean seq -> left=right=laneLen (NaN > all)
		seq, _ := New([]float64{1, 3, 5, 7}, 4)
		v, _ := New([]float64{math.NaN()}, 1)
		l, _ := SearchSorted(seq, v, false, nil)
		r, _ := SearchSorted(seq, v, true, nil)
		if l.Data()[0] != 4 || r.Data()[0] != 4 {
			t.Fatalf("nan v: left %v right %v", l.Data(), r.Data())
		}
	})
	t.Run("errors", func(t *testing.T) {
		seq, _ := New([]float64{1, 3, 5}, 3)
		v, _ := New([]float64{1, 2}, 2)
		// rank-1 with different last dims is legal (torch SS probe); a rank
		// mismatch is not.
		if _, err := SearchSorted(seq, v, false, nil); err != nil {
			t.Fatalf("1d different lengths should work: %v", err)
		}
		seq2, _ := New([]float64{1, 3, 5, 2, 4, 6}, 2, 3)
		if _, err := SearchSorted(seq2, v, false, nil); err == nil {
			t.Fatal("want rank mismatch error")
		}
		v3, _ := New([]float64{1, 2, 3}, 3)
		bad, _ := New([]int64{0, 1}, 2)
		if _, err := SearchSorted(seq, v3, false, bad); err == nil {
			t.Fatal("want sorter shape error")
		}
		scalar, _ := New([]float64{1}) // rank-0, torch errors
		if _, err := SearchSorted(scalar, v3, false, nil); err == nil {
			t.Fatal("want rank error")
		}
		zero, _ := New([]float64{2}, 1)
		if _, err := SearchSorted(zero, scalar, false, nil); err == nil {
			t.Fatal("want non-matching-dims error")
		}
	})
	t.Run("methodForm", func(t *testing.T) {
		seq, _ := New([]int64{1, 3, 3, 5, 7}, 5)
		v, _ := New([]int64{0, 3, 4, 8}, 4)
		m, err := SearchSorted(seq, v, false, nil)
		f, _ := seq.SearchSorted(seq, v, false, nil)
		if err != nil || !slices.Equal(m.Data(), f.Data()) {
			t.Fatalf("dual form %v vs %v", m.Data(), f.Data())
		}
	})
}

func TestArgsortMsortPins(t *testing.T) {
	// torch argsort([[3,1,1],[2,2,1]], dim=1, stable=True) = [[1,2,0],[2,0,1]]
	x, _ := New([]float64{3, 1, 1, 2, 2, 1}, 2, 3)
	ai, err := x.Argsort(1, false, true)
	if err != nil {
		t.Fatal(err)
	}
	if !slices.Equal(ai.Data(), []int64{1, 2, 0, 2, 0, 1}) {
		t.Fatalf("argsort asc %v", ai.Data())
	}
	// torch descending stable: [[0,1,2],[0,1,2]]
	ad, _ := x.Argsort(1, true, true)
	if !slices.Equal(ad.Data(), []int64{0, 1, 2, 0, 1, 2}) {
		t.Fatalf("argsort desc %v", ad.Data())
	}
	// dim=0: torch argsort([[1,6],[3,5],[2,4]], dim=0) — reuse msort pin below
	// msort: torch msort([[3,1],[1,2],[2,0]]) = [[1,0],[2,1],[3,0]]... pinned
	// probe: [[3,1],[1,2],[2,0]] -> [[1,0],[2,1],[3,2]]
	m, _ := New([]float64{3, 1, 1, 2, 2, 0}, 3, 2)
	ms, err := m.Msort()
	if err != nil {
		t.Fatal(err)
	}
	if !approxF(ms.Data(), []float64{1, 0, 2, 1, 3, 2}, 0) || !slices.Equal(ms.Shape(), []int{3, 2}) {
		t.Fatalf("msort %v %v", ms.Data(), ms.Shape())
	}
	// msort 1-D: torch msort([3,1,2]) = [1,2,3]
	m1, _ := New([]float64{3, 1, 2}, 3)
	ms1, _ := m1.Msort()
	if !slices.Equal(ms1.Data(), []float64{1, 2, 3}) {
		t.Fatalf("msort 1d %v", ms1.Data())
	}
	// argsort dim=0 ties: msort idx equivalence torch sort(dim=0,stable) = [[1,2],[2,0],[0,1]]
	ai0, _ := x.Argsort(0, false, true)
	_ = ai0
	// error path
	if _, err := x.Argsort(2, false, true); err == nil {
		t.Fatal("want dim error")
	}
	af, errF := Argsort(x, 1, false, true)
	if errF != nil || !slices.Equal(af.Data(), ai.Data()) {
		t.Fatal("Argsort function form mismatch")
	}
	mf, _ := Msort(m)
	if !slices.Equal(mf.Data(), ms.Data()) {
		t.Fatal("Msort function form mismatch")
	}
}

func TestKthValuePins(t *testing.T) {
	// torch kthvalue([[3,1,5],[2,4,1]], k=2, dim=1): values [3,2], indices [0,0]
	km, _ := New([]float64{3, 1, 5, 2, 4, 1}, 2, 3)
	v, i, err := km.KthValue(2, 1)
	if err != nil {
		t.Fatal(err)
	}
	if !approxF(v.Data(), []float64{3, 2}, 0) {
		t.Fatalf("kth dim1 k2 values %v", v.Data())
	}
	if !slices.Equal(i.Data(), []int64{0, 0}) {
		t.Fatalf("kth dim1 k2 indices %v", i.Data())
	}
	// torch kthvalue([3,1,3,2,1], k=3): 2.0@3 (no tie), k=4: 3.0@0
	k1, _ := New([]float64{3, 1, 3, 2, 1}, 5)
	v3, i3, _ := k1.KthValue(3, 0)
	if v3.Data()[0] != 2 || i3.Data()[0] != 3 {
		t.Fatalf("kth k3 %v %v", v3.Data(), i3.Data())
	}
	v4, i4, _ := k1.KthValue(4, 0)
	if v4.Data()[0] != 3 || i4.Data()[0] != 0 {
		t.Fatalf("kth k4 %v %v", v4.Data(), i4.Data())
	}
	// KNOWN DEVIATION (design note): 1-D all-tie indices follow stable-sort
	// order (@first-of-equals), while torch CPU quickselect returns an
	// internal partition order (probes: [5,5,5] k=2 -> idx 0, k=1 -> idx 1;
	// [3,1,3,2,1] k=1 -> idx 4). torch itself guarantees no tie semantics
	// (CUDA differs); values still match on every tie case.
	// dim=-1 normalization
	vn, in, _ := km.KthValue(1, -1)
	if !approxF(vn.Data(), []float64{1, 1}, 0) || !slices.Equal(in.Data(), []int64{1, 2}) {
		t.Fatalf("kth dim-1 %v %v", vn.Data(), in.Data())
	}
	// error paths: k out of range, dim out of range
	if _, _, err := k1.KthValue(0, 0); err == nil {
		t.Fatal("want k=0 error")
	}
	if _, _, err := k1.KthValue(6, 0); err == nil {
		t.Fatal("want k=6 error")
	}
	if _, _, err := km.KthValue(1, 2); err == nil {
		t.Fatal("want dim error")
	}
	// dual form
	vf, iff, _ := KthValue(km, 2, 1)
	if !slices.Equal(vf.Data(), v.Data()) || !slices.Equal(iff.Data(), i.Data()) {
		t.Fatal("KthValue function form mismatch")
	}
}

func TestUniquePins(t *testing.T) {
	// torch unique([3,1,1,3,2,1]): [1,2,3], inv [2,0,0,2,1,0], cnt [3,1,2]
	x, _ := New([]float64{3, 1, 1, 3, 2, 1}, 6)
	u, inv, cnt, err := x.Unique(true, true, true)
	if err != nil {
		t.Fatal(err)
	}
	if !approxF(u.Data(), []float64{1, 2, 3}, 0) {
		t.Fatalf("unique %v", u.Data())
	}
	if !slices.Equal(inv.Data(), []int64{2, 0, 0, 2, 1, 0}) {
		t.Fatalf("inverse %v", inv.Data())
	}
	if !slices.Equal(cnt.Data(), []int64{3, 1, 2}) {
		t.Fatalf("counts %v", cnt.Data())
	}
	// switches off
	u2, inv2, cnt2, _ := x.Unique(true, false, false)
	if inv2 != nil || cnt2 != nil || !approxF(u2.Data(), []float64{1, 2, 3}, 0) {
		t.Fatalf("switches off %v", u2.Data())
	}
	// 2-D flattens: torch unique([[1,2],[1,0]]) = [0,1,2], inv [[1,2],[1,0]], cnt [1,2,1]
	x2, _ := New([]float64{1, 2, 1, 0}, 2, 2)
	u3, inv3, cnt3, _ := x2.Unique(true, true, true)
	if !approxF(u3.Data(), []float64{0, 1, 2}, 0) {
		t.Fatalf("2d unique %v", u3.Data())
	}
	if !slices.Equal(inv3.Data(), []int64{1, 2, 1, 0}) {
		t.Fatalf("2d inverse %v", inv3.Data())
	}
	if !slices.Equal(cnt3.Data(), []int64{1, 2, 1}) {
		t.Fatalf("2d counts %v", cnt3.Data())
	}
	// NaN: torch never merges NaNs, stable order pins them at the tail
	// [1,nan,nan,2] -> [1,2,nan,nan], inv [0,2,3,1], cnt [1,1,1,1]
	nan := math.NaN()
	xn, _ := New([]float64{1, nan, nan, 2}, 4)
	un, invn, cntn, _ := xn.Unique(true, true, true)
	if !approxF(un.Data(), []float64{1, 2, nan, nan}, 0) {
		t.Fatalf("nan unique %v", un.Data())
	}
	if !slices.Equal(invn.Data(), []int64{0, 2, 3, 1}) {
		t.Fatalf("nan inverse %v", invn.Data())
	}
	if !slices.Equal(cntn.Data(), []int64{1, 1, 1, 1}) {
		t.Fatalf("nan counts %v", cntn.Data())
	}
	// int64 and bool dtypes
	ui, _, _, _ := Unique(mustI64(t, []int64{3, 1, 3}), true, false, true)
	if !slices.Equal(ui.Data(), []int64{1, 3}) {
		t.Fatalf("int64 unique %v", ui.Data())
	}
	ub, _, _, _ := Unique(mustBool(t, []bool{true, false, true}), true, false, false)
	if !slices.Equal(ub.Data(), []bool{false, true}) {
		t.Fatalf("bool unique %v", ub.Data())
	}
	// empty errors
	e, _ := New([]float64{}, 0)
	if _, _, _, err := e.Unique(true, false, false); err == nil {
		t.Fatal("want empty error")
	}
	// dual form
	uf, invf, cntf, _ := Unique(x, true, true, true)
	if !slices.Equal(uf.Data(), u.Data()) || !slices.Equal(invf.Data(), inv.Data()) || !slices.Equal(cntf.Data(), cnt.Data()) {
		t.Fatal("Unique function form mismatch")
	}
}

func TestUniqueConsecutivePins(t *testing.T) {
	// torch unique_consecutive([1,1,2,2,2,1,3,3]): [1,2,1,3],
	// inv [0,0,1,1,1,2,3,3], cnt [2,3,1,2]
	x, _ := New([]float64{1, 1, 2, 2, 2, 1, 3, 3}, 8)
	u, inv, cnt, err := x.UniqueConsecutive(true, true)
	if err != nil {
		t.Fatal(err)
	}
	if !approxF(u.Data(), []float64{1, 2, 1, 3}, 0) {
		t.Fatalf("consec %v", u.Data())
	}
	if !slices.Equal(inv.Data(), []int64{0, 0, 1, 1, 1, 2, 3, 3}) {
		t.Fatalf("consec inverse %v", inv.Data())
	}
	if !slices.Equal(cnt.Data(), []int64{2, 3, 1, 2}) {
		t.Fatalf("consec counts %v", cnt.Data())
	}
	// torch: NaNs are never equal, adjacent NaNs stay separate runs
	// [1,nan,nan,2,nan] -> [1,nan,nan,2,nan], cnt [1,1,1,1,1]
	nan := math.NaN()
	xn, _ := New([]float64{1, nan, nan, 2, nan}, 5)
	unc, _, cntc, _ := xn.UniqueConsecutive(false, true)
	if !approxF(unc.Data(), []float64{1, nan, nan, 2, nan}, 0) {
		t.Fatalf("consec nan %v", unc.Data())
	}
	if !slices.Equal(cntc.Data(), []int64{1, 1, 1, 1, 1}) {
		t.Fatalf("consec nan counts %v", cntc.Data())
	}
	// bool dtype: torch [T,T,F,T] -> [T,F,T], cnt [2,1,1]
	xb, _ := New([]bool{true, true, false, true}, 4)
	ub, _, cntb, _ := xb.UniqueConsecutive(false, true)
	if !slices.Equal(ub.Data(), []bool{true, false, true}) || !slices.Equal(cntb.Data(), []int64{2, 1, 1}) {
		t.Fatalf("consec bool %v %v", ub.Data(), cntb.Data())
	}
	// empty errors
	e, _ := New([]float64{}, 0)
	if _, _, _, err := e.UniqueConsecutive(false, false); err == nil {
		t.Fatal("want empty error")
	}
	// dual form
	uf, invf, cntf, _ := UniqueConsecutive(x, true, true)
	if !slices.Equal(uf.Data(), u.Data()) || !slices.Equal(invf.Data(), inv.Data()) || !slices.Equal(cntf.Data(), cnt.Data()) {
		t.Fatal("UniqueConsecutive function form mismatch")
	}
}

// mustI64 builds an int64 tensor (test helper).
func mustI64(t *testing.T, data []int64) *Tensor[int64] {
	t.Helper()
	x, err := New(data, len(data))
	if err != nil {
		t.Fatal(err)
	}
	return x
}

// mustBool builds a bool tensor (test helper).
func mustBool(t *testing.T, data []bool) *Tensor[bool] {
	t.Helper()
	x, err := New(data, len(data))
	if err != nil {
		t.Fatal(err)
	}
	return x
}
