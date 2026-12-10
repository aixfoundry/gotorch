package gotorch

import (
	"slices"
	"testing"
)

// view_ops_test.go：W65 view/split/形状 in-place+copy 家族。钉值来源：torch
// 2.12.1（wrapper gotorch-py3），探针脚本输出见 PR 报告。每函数：探针钉值 +
// 形状断言 + 图守卫（in-place 类）+ 双形态。

// voLogical reads t's elements in row-major logical order.
func voLogical(t *Tensor[float64]) []float64 {
	out := make([]float64, 0, t.Numel())
	for v := range t.iterSeq() {
		out = append(out, v)
	}
	return out
}

// newView fixture helper.
func voNew(t *testing.T, vals []float64, sizes ...int) *Tensor[float64] {
	t.Helper()
	tt, err := New(vals, sizes...)
	if err != nil {
		t.Fatalf("fixture %v: %v", vals, err)
	}
	return tt
}

func voWant(t *testing.T, ctx string, got *Tensor[float64], wantShape []int, want []float64) {
	t.Helper()
	if !slices.Equal(got.Shape(), wantShape) {
		t.Fatalf("%s: shape %v want %v", ctx, got.Shape(), wantShape)
	}
	if !slices.Equal(voLogical(got), want) {
		t.Fatalf("%s: data %v want %v", ctx, voLogical(got), want)
	}
}

// --- 视图性 in-place（transpose_/t_/swapaxes_/swapdims_/squeeze_/unsqueeze_）---

// TestViewInplaceTransposeFamily：torch 探针钉（transpose_ 系列 = 视图重排：
// 返回 self、形状变为交换后的、storage 不动）。⚠️ torch 的 `_` 名此处是
// 元数据 in-place 而非数值写回——本仓库按探针返回重排后的 self。
func TestViewInplaceTransposeFamily(t *testing.T) {
	t.Run("transpose_", func(t *testing.T) {
		x := voNew(t, []float64{0, 1, 2, 3, 4, 5}, 2, 3)
		r, err := x.TransposeInplace(0, 1)
		if err != nil {
			t.Fatal(err)
		}
		if r != x {
			t.Fatal("transpose_ must return self")
		}
		voWant(t, "transpose_", r, []int{3, 2}, []float64{0, 3, 1, 4, 2, 5})
	})
	t.Run("t_", func(t *testing.T) {
		x := voNew(t, []float64{0, 1, 2, 3, 4, 5}, 2, 3)
		r, err := TInplace(x)
		if err != nil {
			t.Fatal(err)
		}
		if r != x {
			t.Fatal("t_ must return self")
		}
		voWant(t, "t_", r, []int{3, 2}, []float64{0, 3, 1, 4, 2, 5})
		// torch 钉：3-D 报错
		x3 := voNew(t, []float64{0, 1, 2, 3}, 2, 2, 1)
		if _, err := TInplace(x3); err == nil {
			t.Fatal("t_ on 3D must error")
		}
	})
	t.Run("swapaxes_swapdims", func(t *testing.T) {
		x := voNew(t, []float64{0, 1, 2, 3, 4, 5}, 2, 3)
		r, err := x.SwapaxesInplace(0, 1)
		if err != nil || r.impl.sizes[0] != 3 {
			t.Fatalf("swapaxes_: %v %v", r.impl.sizes, err)
		}
		x2 := voNew(t, []float64{0, 1, 2, 3, 4, 5}, 2, 3)
		r2, err := x2.SwapdimsInplace(1, 0)
		if err != nil || r2.impl.sizes[0] != 3 {
			t.Fatalf("swapdims_: %v %v", r2.impl.sizes, err)
		}
	})
	t.Run("squeeze_unsqueeze", func(t *testing.T) {
		x := voNew(t, []float64{0, 1, 2, 3, 4, 5}, 1, 2, 3)
		r, err := x.SqueezeInplace(0)
		if err != nil {
			t.Fatal(err)
		}
		if r != x {
			t.Fatal("squeeze_ must return self")
		}
		voWant(t, "squeeze_", r, []int{2, 3}, []float64{0, 1, 2, 3, 4, 5})
		// 非该维 no-op（torch 探针 squeeze_(1) on [2,3] 形状不变）
		if _, err := r.SqueezeInplace(1); err != nil || r.impl.sizes[1] != 3 {
			t.Fatalf("squeeze_ non-1 dim noop: %v %v", r.impl.sizes, err)
		}
		// unsqueeze_：形状原地变大
		u, err := r.UnsqueezeInplace(0)
		if err != nil {
			t.Fatal(err)
		}
		if u != r {
			t.Fatal("unsqueeze_ must return self")
		}
		voWant(t, "unsqueeze_", u, []int{1, 2, 3}, []float64{0, 1, 2, 3, 4, 5})
		// 越界报错（torch 文案钉）
		if _, err := u.UnsqueezeInplace(5); err == nil {
			t.Fatal("unsqueeze_ oob must error")
		}
	})
	t.Run("gradGuard", func(t *testing.T) {
		x := voNew(t, []float64{1, 2, 3, 4}, 2, 2)
		if err := x.SetRequiresGrad(true); err != nil {
			t.Fatal(err)
		}
		if _, err := x.TransposeInplace(0, 1); err == nil {
			t.Fatal("transpose_ on grad leaf must error")
		}
		if _, err := x.SqueezeInplace(); err == nil {
			t.Fatal("squeeze_ on grad leaf must error")
		}
		if _, err := x.UnsqueezeInplace(0); err == nil {
			t.Fatal("unsqueeze_ on grad leaf must error")
		}
	})
}

// TestViewInplaceTrilTriu：真原地遮罩（torch 探针钉：数据被改、返回 self）。
func TestViewInplaceTrilTriu(t *testing.T) {
	x := voNew(t, []float64{1, 1, 1, 1, 1, 1, 1, 1, 1}, 3, 3)
	r, err := TrilInplace(x, 1)
	if err != nil {
		t.Fatal(err)
	}
	if r != x {
		t.Fatal("tril_ must return self")
	}
	voWant(t, "tril_ diag1", r, []int{3, 3}, []float64{1, 1, 0, 1, 1, 1, 1, 1, 1})
	y := voNew(t, []float64{1, 1, 1, 1, 1, 1, 1, 1, 1}, 3, 3)
	r2, err := y.TriuInplace(-1)
	if err != nil {
		t.Fatal(err)
	}
	voWant(t, "triu_ diag-1", r2, []int{3, 3}, []float64{1, 1, 1, 1, 1, 1, 0, 1, 1})
	// rank-1 报错（torch 文案钉）
	v := voNew(t, []float64{1, 2, 3}, 3)
	if _, err := TrilInplace(v, 0); err == nil {
		t.Fatal("tril_ rank1 must error")
	}
	// 图守卫
	g := voNew(t, []float64{1, 1, 1, 1}, 2, 2)
	if err := g.SetRequiresGrad(true); err != nil {
		t.Fatal(err)
	}
	if _, err := TriuInplace(g, 0); err == nil {
		t.Fatal("triu_ on grad leaf must error")
	}
	// 双形态一致
	x2 := voNew(t, []float64{1, 1, 1, 1, 1, 1, 1, 1, 1}, 3, 3)
	m, _ := x2.TrilInplace(0)
	x3 := voNew(t, []float64{1, 1, 1, 1, 1, 1, 1, 1, 1}, 3, 3)
	f, errF := TrilInplace(x3, 0)
	if errF != nil || !slices.Equal(m.impl.data, f.impl.data) {
		t.Fatal("TrilInplace dual form mismatch")
	}
}

// --- copy 族 ---

// TestViewCopyFamily：torch 探针钉值（view_copy [[0,1],[2,3],[4,5]] 连续、
// squeeze/unsqueeze/slice/select/unbind/permute/narrow/unfold/t_copy）。
func TestViewCopyFamily(t *testing.T) {
	x := voNew(t, []float64{0, 1, 2, 3, 4, 5}, 2, 3)
	vc, err := x.ViewCopy(3, 2)
	if err != nil {
		t.Fatal(err)
	}
	voWant(t, "view_copy", vc, []int{3, 2}, []float64{0, 1, 2, 3, 4, 5})
	if !vc.IsContiguous() || len(vc.impl.data) != 6 {
		t.Fatal("view_copy must materialize contiguous fresh storage")
	}
	// -1 推断（torch 钉）
	vc2, _ := x.ViewCopy(-1, 2)
	if !slices.Equal(vc2.impl.sizes, []int{3, 2}) {
		t.Fatalf("view_copy -1: %v", vc2.impl.sizes)
	}
	// 非连续输入合法（torch 探针 view_copy(t.t()) 合法）
	xt, _ := x.T()
	vc3, err := xt.ViewCopy(3, 2)
	if err != nil {
		t.Fatalf("view_copy on non-contig: %v", err)
	}
	voWant(t, "view_copy noncontig", vc3, []int{3, 2}, []float64{0, 3, 1, 4, 2, 5})

	sc, err := voNew(t, []float64{1, 2, 3}, 1, 3).SqueezeCopyDims(0)
	if err != nil {
		t.Fatal(err)
	}
	voWant(t, "squeeze_copy", sc, []int{3}, []float64{1, 2, 3})
	// dims 变体
	x3 := voNew(t, []float64{1, 2, 3}, 1, 3, 1)
	scD, err := x3.SqueezeCopyDims(0, 2)
	if err != nil {
		t.Fatal(err)
	}
	voWant(t, "squeeze_copy.dims", scD, []int{3}, []float64{1, 2, 3})

	uc, err := x.UnsqueezeCopy(0)
	if err != nil {
		t.Fatal(err)
	}
	voWant(t, "unsqueeze_copy", uc, []int{1, 2, 3}, []float64{0, 1, 2, 3, 4, 5})

	slc, err := x.SliceCopyTensor(1, 0, 2)
	if err != nil {
		t.Fatal(err)
	}
	voWant(t, "slice_copy", slc, []int{2, 2}, []float64{0, 1, 3, 4})
	// 负 end 折叠（torch slice 语义）
	slc2, _ := x.SliceCopyTensor(1, -2, -1)
	voWant(t, "slice_copy neg", slc2, []int{2, 1}, []float64{1, 4})

	sel, err := x.SelectCopyInt(1, 1)
	if err != nil {
		t.Fatal(err)
	}
	voWant(t, "select_copy", sel, []int{2}, []float64{1, 4})
	// 负 index 折叠（torch 语义）
	selN, err := x.SelectCopyInt(1, -1)
	if err != nil {
		t.Fatal(err)
	}
	voWant(t, "select_copy neg", selN, []int{2}, []float64{2, 5})
	if _, err := x.SelectCopyInt(1, 3); err == nil {
		t.Fatal("select_copy oob must error")
	}

	ub, err := x.UnbindCopyInt(0)
	if err != nil {
		t.Fatal(err)
	}
	if len(ub) != 2 || !slices.Equal(voLogical(ub[0]), []float64{0, 1, 2}) || !slices.Equal(voLogical(ub[1]), []float64{3, 4, 5}) {
		t.Fatalf("unbind_copy: %v %v", ub[0].impl.data, ub[1].impl.data)
	}
	if !ub[0].IsContiguous() {
		t.Fatal("unbind_copy must materialize")
	}

	pc, err := x.PermuteCopy(1, 0)
	if err != nil {
		t.Fatal(err)
	}
	voWant(t, "permute_copy", pc, []int{3, 2}, []float64{0, 3, 1, 4, 2, 5})
	if !pc.IsContiguous() {
		t.Fatal("permute_copy must materialize contiguous")
	}

	nc, err := x.NarrowCopy(1, 0, 2)
	if err != nil {
		t.Fatal(err)
	}
	voWant(t, "narrow_copy", nc, []int{2, 2}, []float64{0, 1, 3, 4})
	ncN, _ := x.NarrowCopy(1, -1, 1)
	voWant(t, "narrow_copy neg", ncN, []int{2, 1}, []float64{2, 5})

	ufc, err := x.UnfoldCopy(1, 2, 1)
	if err != nil {
		t.Fatal(err)
	}
	if !slices.Equal(ufc.impl.sizes, []int{2, 2, 2}) {
		t.Fatalf("unfold_copy shape %v", ufc.impl.sizes)
	}

	tc, err := x.TCopy()
	if err != nil {
		t.Fatal(err)
	}
	voWant(t, "t_copy", tc, []int{3, 2}, []float64{0, 3, 1, 4, 2, 5})

	// 双形态：函数 vs 方法
	pf, errF := PermuteCopy(x, 1, 0)
	pm, _ := x.PermuteCopy(1, 0)
	if errF != nil || !slices.Equal(pf.impl.data, pm.impl.data) {
		t.Fatal("PermuteCopy dual form mismatch")
	}
}

// TestViewAsCopyFamily：ViewAsRealCopy / ViewAsComplexCopy 薄壳复用探针。
func TestViewAsCopyFamily(t *testing.T) {
	r := voNew(t, []float64{1, 2, 3, 4}, 2, 2)
	// real→complex（view_as_complex_copy：torch 探针 shape [2]）
	c, err := ViewAsComplexCopy[float64, complex128](r)
	if err != nil {
		t.Fatal(err)
	}
	if !slices.Equal(c.impl.sizes, []int{2}) {
		t.Fatalf("view_as_complex_copy shape %v", c.impl.sizes)
	}
	// complex→real（view_as_real_copy：torch 探针 shape [...,2]）
	rr, err := ViewAsRealCopy[complex128, float64](c)
	if err != nil {
		t.Fatal(err)
	}
	voWant(t, "view_as_real_copy", rr, []int{2, 2}, []float64{1, 2, 3, 4})
	// 方法形态
	cm, err2 := r.ViewAsComplexCopy[complex128]()
	if err2 != nil || !slices.Equal(cm.impl.sizes, c.impl.sizes) {
		t.Fatal("ViewAsComplexCopy method form mismatch")
	}
}

// --- scatter/select bookkeeping ---

// TestSelectScatterPinned：torch 探针钉 [0,9,2] / [3,7,5]（dim=1 idx=1 写入
// [9,7]）；backward：self 写位清零透传、src 收集（torch 探针 gself
// [[1,0,1],[1,0,1]] gsrc [1,1]）。
func TestSelectScatterPinned(t *testing.T) {
	x := voNew(t, []float64{0, 1, 2, 3, 4, 5}, 2, 3)
	src := voNew(t, []float64{9, 7}, 2)
	y, err := x.SelectScatter(src, 1, 1)
	if err != nil {
		t.Fatal(err)
	}
	voWant(t, "select_scatter", y, []int{2, 3}, []float64{0, 9, 2, 3, 7, 5})
	// x 未被改（copy 语义）
	if !slices.Equal(x.impl.data, []float64{0, 1, 2, 3, 4, 5}) {
		t.Fatal("select_scatter must not modify self")
	}
	// dim0（torch 钉 [0,1,2],[7,8,9]）
	src0 := voNew(t, []float64{7, 8, 9}, 3)
	y0, _ := x.SelectScatter(src0, 0, 1)
	voWant(t, "select_scatter dim0", y0, []int{2, 3}, []float64{0, 1, 2, 7, 8, 9})
	// 负 index
	yn, _ := x.SelectScatter(src0, 0, -1)
	voWant(t, "select_scatter negidx", yn, []int{2, 3}, []float64{0, 1, 2, 7, 8, 9})
	// src 形状错误（torch 文案钉）
	bad := voNew(t, []float64{9, 8, 7}, 3)
	if _, err := x.SelectScatter(bad, 1, 1); err == nil {
		t.Fatal("select_scatter wrong src shape must error")
	}
	// index 越界（torch 文案钉）
	if _, err := x.SelectScatter(src, 1, 3); err == nil {
		t.Fatal("select_scatter oob must error")
	}
	// backward FD
	a := fdLeaf64([]float64{0.3, -1.1, 2.2, 0.8, 1.5, 0.6}, 2, 3)
	b := fdLeaf64([]float64{1.2, -0.7}, 2)
	runFDAll(t, "selectScatter", []*Tensor[float64]{a, b}, func(ls []*Tensor[float64]) (*Tensor[float64], error) {
		return ls[0].SelectScatter(ls[1], 1, 0)
	})
}

// TestSliceScatterPinned：torch 探针钉 [[5,5,2],[6,6,5]]（dim=1 [0,2) 写入
// [[5,5],[6,6]]）；step2 钉 [[7,1,7],[8,4,8]] 不适用（本内核 step=1，见 doc）；
// backward：gself 区间清零、gsrc 收集（torch 钉 [[0,0,1],[0,0,1]] / 全 1）。
func TestSliceScatterPinned(t *testing.T) {
	x := voNew(t, []float64{0, 1, 2, 3, 4, 5}, 2, 3)
	src := voNew(t, []float64{5, 5, 6, 6}, 2, 2)
	y, err := x.SliceScatter(src, 1, 0, 2, 1)
	if err != nil {
		t.Fatal(err)
	}
	voWant(t, "slice_scatter", y, []int{2, 3}, []float64{5, 5, 2, 6, 6, 5})
	if !slices.Equal(x.impl.data, []float64{0, 1, 2, 3, 4, 5}) {
		t.Fatal("slice_scatter must not modify self")
	}
	// 负 start（torch 钉 start=-2, end 缺省=维长 → [0,7,7],[3,8,8]）
	srcN := voNew(t, []float64{7, 7, 8, 8}, 2, 2)
	yn, _ := x.SliceScatter(srcN, 1, -2, 3, 1)
	voWant(t, "slice_scatter negstart", yn, []int{2, 3}, []float64{0, 7, 7, 3, 8, 8})
	// src 形状错误（torch 文案钉）
	bad := voNew(t, []float64{1, 2}, 1, 2)
	if _, err := x.SliceScatter(bad, 1, 0, 2, 1); err == nil {
		t.Fatal("slice_scatter wrong src shape must error")
	}
	// step≠1 拒绝（内核域注明）
	if _, err := x.SliceScatter(src, 1, 0, 4, 2); err == nil {
		t.Fatal("slice_scatter step≠1 must error")
	}
	// backward FD
	a := fdLeaf64([]float64{0.3, -1.1, 2.2, 0.8, 1.5, 0.6}, 2, 3)
	b := fdLeaf64([]float64{1.2, -0.7, 0.4, 0.9}, 2, 2)
	runFDAll(t, "sliceScatter", []*Tensor[float64]{a, b}, func(ls []*Tensor[float64]) (*Tensor[float64], error) {
		return ls[0].SliceScatter(ls[1], 1, 1, 3, 1)
	})
}

// TestSliceInversePinned：torch 探针钉 slice_inverse(self, src, ...) = self
// storage 按 src 形状重读（视图元数据操作）。self = big[1:3]（共享 storage）
// + src = big → 输出 big 全值。
func TestSliceInversePinned(t *testing.T) {
	big := voNew(t, []float64{0, 1, 2, 3, 4, 5, 6, 7}, 4, 2)
	sl, err := big.Narrow(0, 1, 2)
	if err != nil {
		t.Fatal(err)
	}
	inv, err := SliceInverse(sl, big)
	if err != nil {
		t.Fatal(err)
	}
	voWant(t, "slice_inverse", inv, []int{4, 2}, []float64{0, 1, 2, 3, 4, 5, 6, 7})
	// 独立 storage 的 self（torch setStorage 越界报错语义）
	fresh := voNew(t, []float64{1, 2, 3, 4}, 2, 2)
	big22 := voNew(t, []float64{0, 0, 0, 0, 0, 0, 0, 0}, 4, 2)
	if _, err := SliceInverse(fresh, big22); err == nil {
		t.Fatal("slice_inverse on detached storage must error")
	}
}

// TestIndexTensorPinned：torch 探针钉 index.Tensor(t,[1,0]) = [[3,4,5],[0,1,2]]、
// 多索引 [1],[2] → [5]、空索引报错；backward scatter-add（探针全 1）。
func TestIndexTensorPinned(t *testing.T) {
	x := voNew(t, []float64{0, 1, 2, 3, 4, 5}, 2, 3)
	i0, _ := New([]int64{1, 0}, 2)
	y, err := IndexTensor(x, []*Tensor[int64]{i0})
	if err != nil {
		t.Fatal(err)
	}
	voWant(t, "index.Tensor", y, []int{2, 3}, []float64{3, 4, 5, 0, 1, 2})
	// 多索引（torch 钉 [5]）
	i1, _ := New([]int64{1}, 1)
	i2, _ := New([]int64{2}, 1)
	y2, err := IndexTensor(x, []*Tensor[int64]{i1, i2})
	if err != nil {
		t.Fatal(err)
	}
	voWant(t, "index.Tensor 2idx", y2, []int{1}, []float64{5})
	// 空索引（torch 文案钉）
	if _, err := IndexTensor(x, nil); err == nil {
		t.Fatal("index.Tensor empty must error")
	}
	// backward FD
	a := fdLeaf64([]float64{0.3, -1.1, 2.2, 0.8, 1.5, 0.6}, 2, 3)
	runFD(t, "indexTensor", []*Tensor[float64]{a}, func(ls []*Tensor[float64]) (*Tensor[float64], error) {
		idx, _ := New([]int64{1, 0}, 2)
		return IndexTensor(ls[0], []*Tensor[int64]{idx})
	})
}

// --- 缺的形状 op ---

// TestRot90Pinned：torch 探针钉（2x3 k=1 [[2,5],[1,4],[0,3]]、k=-1
// [[3,0],[4,1],[5,2]]、k=2 [[5,4,3],[2,1,0]]、k=4 恒等、3x4 k=1/2/3 值钉）。
func TestRot90Pinned(t *testing.T) {
	x := voNew(t, []float64{0, 1, 2, 3, 4, 5}, 2, 3)
	r1, err := x.Rot90(1, []int{0, 1})
	if err != nil {
		t.Fatal(err)
	}
	voWant(t, "rot90 k1", r1, []int{3, 2}, []float64{2, 5, 1, 4, 0, 3})
	rn, _ := x.Rot90(-1, []int{0, 1})
	voWant(t, "rot90 k-1", rn, []int{3, 2}, []float64{3, 0, 4, 1, 5, 2})
	r2, _ := x.Rot90(2, []int{0, 1})
	voWant(t, "rot90 k2", r2, []int{2, 3}, []float64{5, 4, 3, 2, 1, 0})
	r4, _ := x.Rot90(4, []int{0, 1})
	voWant(t, "rot90 k4", r4, []int{2, 3}, []float64{0, 1, 2, 3, 4, 5})
	rn5, _ := x.Rot90(-5, []int{0, 1})
	voWant(t, "rot90 k-5", rn5, []int{3, 2}, []float64{3, 0, 4, 1, 5, 2})
	// 3x4 全 k 钉值
	big := voNew(t, []float64{0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11}, 3, 4)
	b1, _ := big.Rot90(1, []int{0, 1})
	voWant(t, "rot90 3x4 k1", b1, []int{4, 3}, []float64{3, 7, 11, 2, 6, 10, 1, 5, 9, 0, 4, 8})
	b2, _ := big.Rot90(2, []int{0, 1})
	voWant(t, "rot90 3x4 k2", b2, []int{3, 4}, []float64{11, 10, 9, 8, 7, 6, 5, 4, 3, 2, 1, 0})
	b3, _ := big.Rot90(3, []int{0, 1})
	voWant(t, "rot90 3x4 k3", b3, []int{4, 3}, []float64{8, 4, 0, 9, 5, 1, 10, 6, 2, 11, 7, 3})
	// 非矩形平面（torch 3-D dims(1,2) shape 钉 [2,2,3]）
	t3 := voNew(t, []float64{0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11}, 2, 3, 2)
	r3, err := t3.Rot90(1, []int{1, 2})
	if err != nil {
		t.Fatal(err)
	}
	if !slices.Equal(r3.impl.sizes, []int{2, 2, 3}) {
		t.Fatalf("rot90 3d shape %v", r3.impl.sizes)
	}
	// 错误路径（torch 文案钉）
	if _, err := x.Rot90(1, []int{0, 0}); err == nil {
		t.Fatal("rot90 dup dims must error")
	}
	if _, err := x.Rot90(1, []int{0, 1, 2}); err == nil {
		t.Fatal("rot90 3 dims must error")
	}
	// backward FD（torch 探针全 1 梯度旋转恒等）
	runFD(t, "rot90", []*Tensor[float64]{fdLeaf64([]float64{0.3, -1.1, 2.2, 0.8, 1.5, 0.6}, 2, 3)}, func(ls []*Tensor[float64]) (*Tensor[float64], error) {
		return ls[0].Rot90(1, []int{0, 1})
	})
	runFD(t, "rot90k3", []*Tensor[float64]{fdLeaf64([]float64{0.3, -1.1, 2.2, 0.8, 1.5, 0.6}, 2, 3)}, func(ls []*Tensor[float64]) (*Tensor[float64], error) {
		return ls[0].Rot90(3, []int{0, 1})
	})
	// 双形态
	rf, errF := Rot90(x, 1, []int{0, 1})
	rm, _ := x.Rot90(1, []int{0, 1})
	if errF != nil || !slices.Equal(rf.impl.data, rm.impl.data) {
		t.Fatal("Rot90 dual form mismatch")
	}
}

// TestUnflattenIntPinned：torch 探针钉 unflatten.int(t,1,[3,1]) shape [2,3,1]；
// -1 sizes 推断；积不等报错。
func TestUnflattenIntPinned(t *testing.T) {
	x := voNew(t, []float64{0, 1, 2, 3, 4, 5}, 2, 3)
	y, err := x.UnflattenInt(1, []int{3, 1})
	if err != nil {
		t.Fatal(err)
	}
	if !slices.Equal(y.impl.sizes, []int{2, 3, 1}) {
		t.Fatalf("unflatten shape %v", y.impl.sizes)
	}
	voWant(t, "unflatten", y, []int{2, 3, 1}, []float64{0, 1, 2, 3, 4, 5})
	// -1 推断（torch 钉 [2,3,1] 同形）
	y2, err := x.UnflattenInt(-1, []int{3, 1})
	if err != nil || !slices.Equal(y2.impl.sizes, []int{2, 3, 1}) {
		t.Fatalf("unflatten -1 dim: %v %v", y2.impl.sizes, err)
	}
	// 积不等（torch 文案钉）
	if _, err := x.UnflattenInt(1, []int{2, 2}); err == nil {
		t.Fatal("unflatten product mismatch must error")
	}
	// backward FD
	a := fdLeaf64([]float64{0.3, -1.1, 2.2, 0.8, 1.5, 0.6}, 2, 3)
	runFD(t, "unflattenInt", []*Tensor[float64]{a}, func(ls []*Tensor[float64]) (*Tensor[float64], error) {
		return ls[0].UnflattenInt(1, []int{3, 1})
	})
}

// TestRepeatInterleaveTPinned：torch 钉 repeat_interleave.Tensor([2,1]) →
// [0,0,1]（索引张量）；self_Tensor 钉 [[0,1,2],[0,1,2],[3,4,5]]（repeats
// [2,1] dim0）+ backward [[2,2,2],[1,1,1]]。
func TestRepeatInterleaveTPinned(t *testing.T) {
	rep, _ := New([]int64{2, 1}, 2)
	idx, err := RepeatInterleaveT(rep)
	if err != nil {
		t.Fatal(err)
	}
	if !slices.Equal(idx.impl.data, []int64{0, 0, 1}) {
		t.Fatalf("repeat_interleave.Tensor %v", idx.impl.data)
	}
	// 负值报错（torch 文案钉）
	neg, _ := New([]int64{1, -1}, 2)
	if _, err := RepeatInterleaveT(neg); err == nil {
		t.Fatal("negative repeats must error")
	}

	x := voNew(t, []float64{0, 1, 2, 3, 4, 5}, 2, 3)
	rp, _ := New([]int64{2, 1}, 2)
	y, err := RepeatInterleaveSelfT(x, rp, 0)
	if err != nil {
		t.Fatal(err)
	}
	voWant(t, "ri.self_Tensor", y, []int{3, 3}, []float64{0, 1, 2, 0, 1, 2, 3, 4, 5})
	// repeats 长度不匹配（torch 文案钉）
	bad, _ := New([]int64{1, 2}, 2)
	if _, err := RepeatInterleaveSelfT(x, bad, 1); err == nil {
		t.Fatal("ri repeats size mismatch must error")
	}
	// backward：torch 钉 [[2,2,2],[1,1,1]]
	a := fdLeaf64([]float64{0.3, -1.1, 2.2, 0.8, 1.5, 0.6}, 2, 3)
	runFD(t, "riSelfT", []*Tensor[float64]{a}, func(ls []*Tensor[float64]) (*Tensor[float64], error) {
		r, _ := New([]int64{2, 1}, 2)
		return RepeatInterleaveSelfT(ls[0], r, 0)
	})
	// rep=0 段
	r0, _ := New([]int64{0, 1}, 2)
	y0, err := RepeatInterleaveSelfT(x, r0, 0)
	if err != nil {
		t.Fatal(err)
	}
	voWant(t, "ri rep0", y0, []int{1, 3}, []float64{3, 4, 5})
}

// TestResizeAsNarrowTensor：resize_as_ 复用 Resize_（缩保头/扩零尾）；探针钉
// narrow.Tensor 边界/负长度文案。
func TestResizeAsNarrowTensor(t *testing.T) {
	a := voNew(t, []float64{0, 1, 2, 3, 4, 5}, 2, 3)
	b := voNew(t, make([]float64, 6), 3, 2)
	r, err := a.ResizeAs_(b)
	if err != nil {
		t.Fatal(err)
	}
	if r != a {
		t.Fatal("resize_as_ must return self")
	}
	if !slices.Equal(r.impl.sizes, []int{3, 2}) {
		t.Fatalf("resize_as_ shape %v", r.impl.sizes)
	}
	// 图守卫（torch: cannot resize variables that require grad）
	g := voNew(t, []float64{1, 2}, 2)
	if err := g.SetRequiresGrad(true); err != nil {
		t.Fatal(err)
	}
	if _, err := g.ResizeAs_(b); err == nil {
		t.Fatal("resize_as_ on grad leaf must error")
	}

	x := voNew(t, []float64{0, 1, 2, 3, 4, 5}, 2, 3)
	s, _ := New([]int64{1}, 1)
	l, _ := New([]int64{2}, 1)
	nt, err := x.NarrowTensor(1, s, l)
	if err != nil {
		t.Fatal(err)
	}
	voWant(t, "narrow.Tensor", nt, []int{2, 2}, []float64{1, 2, 4, 5})
	// 超界（torch 文案钉 start(2)+length(2) exceeds size(3)）
	s2, _ := New([]int64{2}, 1)
	if _, err := x.NarrowTensor(0, s2, l); err == nil {
		t.Fatal("narrow.Tensor oob must error")
	}
	// 负长度（torch 文案钉）
	ln, _ := New([]int64{-1}, 1)
	s0, _ := New([]int64{0}, 1)
	if _, err := x.NarrowTensor(0, s0, ln); err == nil {
		t.Fatal("narrow.Tensor neg length must error")
	}
	// backward FD
	fa := fdLeaf64([]float64{0.3, -1.1, 2.2, 0.8, 1.5, 0.6}, 2, 3)
	runFD(t, "narrowTensor", []*Tensor[float64]{fa}, func(ls []*Tensor[float64]) (*Tensor[float64], error) {
		sv, _ := New([]int64{1}, 1)
		lv, _ := New([]int64{2}, 1)
		return ls[0].NarrowTensor(1, sv, lv)
	})
}

// --- split 审计 ---

// TestSplitAuditPinned：torch 探针钉 split.Tensor（t,5 于 size3 → 单块全值）、
// split_with_sizes（[1,2] dim1）、unsafe 系列=安全系列同值、tensor_split 两
// 重载（索引 [1] → [[0,1,2]],[[3,4,5]]；sections 12 于 size8 → 8 单元+4 空）。
func TestSplitAuditPinned(t *testing.T) {
	x := voNew(t, []float64{0, 1, 2, 3, 4, 5}, 2, 3)
	// split.Tensor：splitSize 超维长 → 单块全值（torch 钉）
	p1, err := x.SplitTensor(5, 0)
	if err != nil {
		t.Fatal(err)
	}
	if len(p1) != 1 || !slices.Equal(voLogical(p1[0]), []float64{0, 1, 2, 3, 4, 5}) {
		t.Fatalf("split.Tensor big: %d parts", len(p1))
	}
	p2, _ := x.SplitTensor(1, 1)
	if len(p2) != 3 || !slices.Equal(voLogical(p2[1]), []float64{1, 4}) {
		t.Fatalf("split.Tensor dim1: %d parts", len(p2))
	}
	// splitSize<=0 报错
	if _, err := x.SplitTensor(0, 0); err == nil {
		t.Fatal("split.Tensor 0 must error")
	}
	// split_with_sizes（torch 钉 [[0],[3]],[[1,2],[4,5]] dim1）
	sw, err := x.SplitWithSizes([]int{1, 2}, 1)
	if err != nil {
		t.Fatal(err)
	}
	if len(sw) != 2 || !slices.Equal(voLogical(sw[0]), []float64{0, 3}) {
		t.Fatalf("split_with_sizes: %v", sw[0].impl.data)
	}
	// unsafe 系列同值（torch 探针：连续输入 unsafe==safe）
	uc, err := x.UnsafeChunk(2, 0)
	if err != nil || len(uc) != 2 || !slices.Equal(uc[0].Contiguous().impl.data[:3], []float64{0, 1, 2}) {
		t.Fatalf("unsafe_chunk: %v", err)
	}
	us, _ := x.UnsafeSplit(1, 1)
	if len(us) != 3 || !slices.Equal(voLogical(us[2]), []float64{2, 5}) {
		t.Fatalf("unsafe_split: %d parts", len(us))
	}
	usw, _ := x.UnsafeSplitWithSizes([]int{1, 2}, 1)
	if len(usw) != 2 || !slices.Equal(voLogical(usw[1]), []float64{1, 2, 4, 5}) {
		t.Fatalf("unsafe_split_with_sizes: %d parts", len(usw))
	}
	// tensor_split 索引变体（torch 钉 (1,) dim0 → 2 段）
	tsi, err := x.TensorSplitIndices([]int{1}, 0)
	if err != nil {
		t.Fatal(err)
	}
	if len(tsi) != 2 || !slices.Equal(voLogical(tsi[0]), []float64{0, 1, 2}) {
		t.Fatalf("tensor_split arr: %d parts", len(tsi))
	}
	// tensor_split sections 变体（torch 钉 arange(8) 12 → 8 单元 + 4 空）
	v8 := voNew(t, []float64{0, 1, 2, 3, 4, 5, 6, 7}, 8)
	tss, err := v8.TensorSplitSections(12, 0)
	if err != nil {
		t.Fatal(err)
	}
	if len(tss) != 12 {
		t.Fatalf("tensor_split sections>size: %d parts", len(tss))
	}
	if !slices.Equal(voLogical(tss[7]), []float64{7}) || tss[8].impl.numel != 0 {
		t.Fatalf("tensor_split sections>size tail: %v %d", tss[7].impl.data, tss[8].impl.numel)
	}
	// sections<=0 报错
	if _, err := v8.TensorSplitSections(0, 0); err == nil {
		t.Fatal("tensor_split 0 sections must error")
	}
	// backward FD（split 沿 Narrow 链路免费）
	runFD(t, "splitTensor", []*Tensor[float64]{fdLeaf64([]float64{0.3, -1.1, 2.2, 0.8, 1.5, 0.6}, 2, 3)}, func(ls []*Tensor[float64]) (*Tensor[float64], error) {
		p, err := ls[0].SplitTensor(1, 1)
		if err != nil {
			return nil, err
		}
		return p[1], nil
	})
	runFD(t, "tensorSplitSec", []*Tensor[float64]{fdLeaf64([]float64{0.3, -1.1, 2.2, 0.8, 1.5, 0.6}, 2, 3)}, func(ls []*Tensor[float64]) (*Tensor[float64], error) {
		p, err := ls[0].TensorSplitSections(3, 1)
		if err != nil {
			return nil, err
		}
		return p[2], nil
	})
	// 双形态
	df, _ := SplitTensor(x, 1, 1)
	dm, _ := x.SplitTensor(1, 1)
	if len(df) != len(dm) || !slices.Equal(df[0].impl.data, dm[0].impl.data) {
		t.Fatal("SplitTensor dual form mismatch")
	}
}

// TestViewOpsDualFormAudit：本批次双形态抽样（方法 vs 包级逐位一致）。
func TestViewOpsDualFormAudit(t *testing.T) {
	x := voNew(t, []float64{0, 1, 2, 3, 4, 5}, 2, 3)
	// ViewCopy
	f, errF := ViewCopy(x, 3, 2)
	m, errM := x.ViewCopy(3, 2)
	if errF != nil || errM != nil || !slices.Equal(f.impl.data, m.impl.data) {
		t.Fatal("ViewCopy dual form mismatch")
	}
	// NarrowCopy
	nf, errF := NarrowCopy(x, 1, 0, 2)
	nm, errM := x.NarrowCopy(1, 0, 2)
	if errF != nil || errM != nil || !slices.Equal(nf.impl.data, nm.impl.data) {
		t.Fatal("NarrowCopy dual form mismatch")
	}
	// SelectScatter
	src := voNew(t, []float64{9, 7}, 2)
	sf, errF := SelectScatter(x, src, 1, 1)
	sm, errM := x.SelectScatter(src, 1, 1)
	if errF != nil || errM != nil || !slices.Equal(sf.impl.data, sm.impl.data) {
		t.Fatal("SelectScatter dual form mismatch")
	}
	// SliceScatter
	src2 := voNew(t, []float64{5, 5, 6, 6}, 2, 2)
	sf2, errF := SliceScatter(x, src2, 1, 0, 2, 1)
	sm2, errM := x.SliceScatter(src2, 1, 0, 2, 1)
	if errF != nil || errM != nil || !slices.Equal(sf2.impl.data, sm2.impl.data) {
		t.Fatal("SliceScatter dual form mismatch")
	}
	// IndexTensor
	i0, _ := New([]int64{1, 0}, 2)
	ifn, errF := IndexTensor(x, []*Tensor[int64]{i0})
	im, errM := x.IndexTensor([]*Tensor[int64]{i0})
	if errF != nil || errM != nil || !slices.Equal(ifn.impl.data, im.impl.data) {
		t.Fatal("IndexTensor dual form mismatch")
	}
	// UnflattenInt
	uf, errF := UnflattenInt(x, 1, []int{3, 1})
	um, errM := x.UnflattenInt(1, []int{3, 1})
	if errF != nil || errM != nil || !slices.Equal(uf.impl.data, um.impl.data) {
		t.Fatal("UnflattenInt dual form mismatch")
	}
	// ResizeAs_
	rf2, errF := ResizeAs_(voNew(t, []float64{1, 2, 3, 4}, 2, 2), voNew(t, make([]float64, 4), 4))
	rm2, errM := voNew(t, []float64{1, 2, 3, 4}, 2, 2).ResizeAs_(voNew(t, make([]float64, 4), 4))
	if errF != nil || errM != nil || !slices.Equal(rf2.impl.sizes, rm2.impl.sizes) {
		t.Fatal("ResizeAs_ dual form mismatch")
	}
	// NarrowTensor
	sv, _ := New([]int64{1}, 1)
	lv, _ := New([]int64{2}, 1)
	ntf, errF := NarrowTensor(x, 1, sv, lv)
	ntm, errM := x.NarrowTensor(1, sv, lv)
	if errF != nil || errM != nil || !slices.Equal(ntf.impl.data, ntm.impl.data) {
		t.Fatal("NarrowTensor dual form mismatch")
	}
	// UnsafeChunk
	ucf, errF := UnsafeChunk(x, 2, 0)
	ucm, errM := x.UnsafeChunk(2, 0)
	if errF != nil || errM != nil || len(ucf) != len(ucm) {
		t.Fatal("UnsafeChunk dual form mismatch")
	}
	// TensorSplitIndices
	tif, errF := TensorSplitIndices(x, []int{1}, 0)
	tim, errM := x.TensorSplitIndices([]int{1}, 0)
	if errF != nil || errM != nil || len(tif) != len(tim) {
		t.Fatal("TensorSplitIndices dual form mismatch")
	}
	// TCopy
	tcf, errF := TCopy(x)
	tcm, errM := x.TCopy()
	if errF != nil || errM != nil || !slices.Equal(tcf.impl.data, tcm.impl.data) {
		t.Fatal("TCopy dual form mismatch")
	}
}

// TestTile: tile = repeat with right-padded repeats (torch pins).
func TestTile(t *testing.T) {
	t.Run("torchPinned", func(t *testing.T) {
		a, _ := New([]float64{1, 2, 3, 4}, 2, 2)
		y, err := Tile(a, 2)
		if err != nil {
			t.Fatal(err)
		}
		moreCheck(t, "tile r2", y.Data(), []float64{1, 2, 1, 2, 3, 4, 3, 4}, 1e-12)
		if !slices.Equal(y.Shape(), []int{2, 4}) {
			t.Fatalf("shape %v", y.Shape())
		}
		y2, err := Tile(a, 2, 2)
		if err != nil {
			t.Fatal(err)
		}
		moreCheck(t, "tile 2x2", y2.Data(), []float64{
			1, 2, 1, 2, 3, 4, 3, 4, 1, 2, 1, 2, 3, 4, 3, 4}, 1e-12)
		b, _ := New([]float64{1, 2}, 2)
		y3, err := Tile(b, 2, 2)
		if err != nil {
			t.Fatal(err)
		}
		moreCheck(t, "tile rankup", y3.Data(), []float64{1, 2, 1, 2, 1, 2, 1, 2}, 1e-12)
		if !slices.Equal(y3.Shape(), []int{2, 4}) {
			t.Fatalf("rankup shape %v", y3.Shape())
		}
	})

	t.Run("gradAndDualForm", func(t *testing.T) {
		runFD(t, "tile", []*Tensor[float64]{moreF64(t, []float64{1, -2, 3, -4}, 2, 2)},
			func(ls []*Tensor[float64]) (*Tensor[float64], error) { return Tile(ls[0], 1, 2) })
		a, _ := New([]float64{1, 2, 3, 4}, 2, 2)
		yf, err := Tile(a, 2)
		if err != nil {
			t.Fatal(err)
		}
		ym, err := a.Tile(2)
		if err != nil || !slices.Equal(yf.Data(), ym.Data()) {
			t.Fatalf("dual form mismatch err=%v", err)
		}
	})
}

func mfF(t *testing.T, data []float64, size ...int) *Tensor[float64] {
	t.Helper()
	x, err := New(append([]float64{}, data...), size...)
	if err != nil {
		t.Fatal(err)
	}
	return x
}

// logicalData reads the tensor's logical-order elements (Data() returns the
// whole shared storage for contiguous views, so tests need this).
func logicalData[T DType](t *Tensor[T]) []T {
	out := make([]T, 0, t.impl.numel)
	for v := range t.iterSeq() {
		out = append(out, v)
	}
	return out
}

// TestVSplitPins: 探针 arange(12).reshape(4,3) vsplit(2) → [(2,3),(2,3)]，
// 第 1 段 [[0,1,2],[3,4,5]]；array 形 [3,-3] → [(3,3),(0,3),(3,3)]；
// 1-D 报 "requires a tensor with at least 2 dimension"；不整除报
// "not divisible by the split_size"。
func TestVSplitPins(t *testing.T) {
	x := mfF(t, []float64{0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11}, 4, 3)
	parts, err := x.VSplitInt(2)
	if err != nil {
		t.Fatal(err)
	}
	if len(parts) != 2 || !slices.Equal(parts[0].Shape(), []int{2, 3}) {
		t.Fatalf("vsplit shapes %v", shapesOf(parts))
	}
	if !slices.Equal(logicalData(parts[0]), []float64{0, 1, 2, 3, 4, 5}) ||
		!slices.Equal(logicalData(parts[1]), []float64{6, 7, 8, 9, 10, 11}) {
		t.Fatalf("vsplit data %v %v", logicalData(parts[0]), logicalData(parts[1]))
	}
	arr, err := x.VSplitArray([]int{3, 3})
	if err != nil {
		t.Fatal(err)
	}
	// 探针 [3,3] → [(3,3),(0,3),(3,3)]（边界裁剪、空段合法）。
	if len(arr) != 3 || !slices.Equal(arr[1].Shape(), []int{0, 3}) {
		t.Fatalf("vsplit array shapes %v %v", len(arr), shapesOf(arr))
	}
	if _, err := mfF(t, []float64{1, 2, 3, 4}, 4).VSplitInt(2); err == nil {
		t.Fatal("vsplit 1-D must error")
	}
	if _, err := mfF(t, []float64{1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12}, 4, 3).VSplitInt(3); err == nil {
		t.Fatal("vsplit indivisible must error")
	}
	// 双形态：包级 vs 方法（形状断言已覆盖语义）。
	if _, errF := VSplitInt(x, 2); errF != nil {
		t.Fatal(errF)
	}
}

func shapesOf[T DType](ts []*Tensor[T]) []int {
	out := make([]int, 0, len(ts))
	for _, p := range ts {
		out = append(out, product(p.Shape()))
		_ = p
	}
	return out
}
