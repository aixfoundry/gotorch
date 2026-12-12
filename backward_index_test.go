package gotorch

import "testing"

// ---------------------------------------------------------------------------
// 三、index / scatter / select 族
// ---------------------------------------------------------------------------

// TestGatherBackwardPins：散射 + 越界报错（torch 钉 [1,2,3]x[4,5,6] 例）。
func TestGatherBackwardPins(t *testing.T) {
	self := f64leaf(t, []float64{1, 2, 3, 4, 5, 6}, 2, 3)
	grad := f64leaf(t, []float64{1.0, -2.0, 3.0, 0.25, -1.0, 2.0}, 2, 3)
	idxT, err := New([]int64{0, 0, 2, 1, 1, 1}, 2, 3)
	if err != nil {
		t.Fatal(err)
	}
	o, err := GatherBackward(grad, self, 1, idxT, false)
	if err != nil {
		t.Fatal(err)
	}
	// torch: aten::gather_backward
	bfCheck(t, "gather", o.Data(), []float64{-1.0, 0.0, 3.0, 0.0, 1.25, 0.0})
	bad, _ := New([]int64{0, 3, 2, 1, 1, 1}, 2, 3)
	if _, err := GatherBackward(grad, self, 1, bad, false); err == nil {
		t.Fatal("out-of-range index should error")
	}
}

// TestGatherBackwardSparsePins：sparse_grad=true → 行散射（torch COO→dense
// 探针同 dense 值）。
func TestGatherBackwardSparsePins(t *testing.T) {
	self := f64leaf(t, []float64{1, 2, 3, 4, 5, 6}, 2, 3)
	grad := f64leaf(t, []float64{1.0, -2.0, 3.0, 0.25, -1.0, 2.0}, 2, 3)
	idxT, _ := New([]int64{0, 0, 2, 1, 1, 1}, 2, 3)
	o, err := GatherBackward(grad, self, 1, idxT, true)
	if err != nil {
		t.Fatal(err)
	}
	// torch: gather_backward(sparse_grad=True).to_dense()
	bfCheck(t, "gather sparse", o.Data(), []float64{-1.0, 0.0, 3.0, 0.0, 1.25, 0.0})
}

// TestIndexSelectBackwardPins：重复 index 累加（torch 钉）。
func TestIndexSelectBackwardPins(t *testing.T) {
	grad := f64leaf(t, []float64{1.0, -2.0, 3.0, 0.25, -1.0, 2.0}, 2, 3)
	idxT, _ := New([]int64{1, 1, 0}, 3)
	o, err := IndexSelectBackward(grad, []int{2, 3}, 1, idxT)
	if err != nil {
		t.Fatal(err)
	}
	// torch: aten::index_select_backward
	bfCheck(t, "idxsel", o.Data(), []float64{3.0, -1.0, 0.0, 2.0, -0.75, 0.0})
	badIdx, _ := New([]int64{5}, 1)
	if _, err := IndexSelectBackward(grad, []int{2, 3}, 1, badIdx); err == nil {
		t.Fatal("out-of-range index should error")
	}
}

// TestSelectSliceUnfoldDiagBackwardPins：select/slice/unfold/diagonal 四件套
// torch 钉值。
func TestSelectSliceUnfoldDiagBackwardPins(t *testing.T) {
	t.Run("select", func(t *testing.T) {
		g := f64leaf(t, []float64{1.0, -4.0}, 2)
		o, err := SelectBackward(g, []int{2, 3}, 1, 2)
		if err != nil {
			t.Fatal(err)
		}
		// torch: aten::select_backward
		bfCheck(t, "select", o.Data(), []float64{0.0, 0.0, 1.0, 0.0, 0.0, -4.0})
		o, _ = SelectBackward(g, []int{2, 3}, 1, -1)
		bfCheck(t, "select neg", o.Data(), []float64{0.0, 0.0, 1.0, 0.0, 0.0, -4.0})
	})
	t.Run("slice", func(t *testing.T) {
		g := f64leaf(t, []float64{1.0, -2.0, 3.0}, 3)
		o, err := SliceBackward(g, []int{8}, 0, 1, 7, 2)
		if err != nil {
			t.Fatal(err)
		}
		// torch: aten::slice_backward step=2
		bfCheck(t, "slice", o.Data(), []float64{0.0, 1.0, 0.0, -2.0, 0.0, 3.0, 0.0, 0.0})
		o, _ = SliceBackward(f64leaf(t, []float64{1.0, -2.0, 3.0, 0.5}, 4), []int{8}, 0, -5, -1, 1)
		// torch: 负 start/end 折叠
		bfCheck(t, "slice neg", o.Data(), []float64{0.0, 0.0, 0.0, 1.0, -2.0, 3.0, 0.5, 0.0})
		empty, _ := SliceBackward(f64leaf(t, nil, 0), []int{4}, 0, 3, 1, 1)
		bfCheck(t, "slice empty", empty.Data(), []float64{0.0, 0.0, 0.0, 0.0})
	})
	t.Run("unfold", func(t *testing.T) {
		g := f64leaf(t, []float64{1.0, -2.0, 3.0, 0.25, -1.0, 2.0, -1.0, 0.5, -0.25}, 3, 3)
		o, err := UnfoldBackward(g, []int{5}, 0, 3, 1)
		if err != nil {
			t.Fatal(err)
		}
		// torch: aten::unfold_backward 重叠窗口累加
		bfCheck(t, "unfold", o.Data(), []float64{1.0, -1.75, 1.0, 2.5, -0.25})
	})
	t.Run("diagonal", func(t *testing.T) {
		g := f64leaf(t, []float64{1.0, -2.0, 3.0}, 3)
		o, err := DiagonalBackward(g, []int{3, 4}, 1, 0, 1)
		if err != nil {
			t.Fatal(err)
		}
		// torch: aten::diagonal_backward offset=1
		bfCheck(t, "diag off1", o.Data(), []float64{0.0, 1.0, 0.0, 0.0, 0.0, 0.0, -2.0, 0.0, 0.0, 0.0, 0.0, 3.0})
		g2 := f64leaf(t, []float64{5.0}, 1)
		o, _ = DiagonalBackward(g2, []int{3, 4}, -2, 0, 1)
		// torch: offset=-2 只落 (2,0)
		bfCheck(t, "diag off-2", o.Data(), []float64{0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 5.0, 0.0, 0.0, 0.0})
	})
}

// TestMaskedSelectBackwardPins：散射到选中位（torch 钉）。
func TestMaskedSelectBackwardPins(t *testing.T) {
	input := f64leaf(t, []float64{0, 1, 2, 3, 4, 5}, 6)
	maskT, _ := New([]bool{true, false, true, false, true, false}, 6)
	grad := f64leaf(t, []float64{1.0, -2.0, 3.0}, 3)
	o, err := MaskedSelectBackward(grad, input, maskT)
	if err != nil {
		t.Fatal(err)
	}
	// torch: aten::masked_select_backward
	bfCheck(t, "masksel", o.Data(), []float64{1.0, 0.0, -2.0, 0.0, 3.0, 0.0})
	short := f64leaf(t, []float64{1.0, -2.0}, 2)
	if _, err := MaskedSelectBackward(short, input, maskT); err == nil {
		t.Fatal("grad length mismatch should error")
	}
}

// TestMaskedScatterBackwardPins：直传置零双钉（torch B/D 例）。
func TestMaskedScatterBackwardPins(t *testing.T) {
	maskT, _ := New([]bool{false, true, false, true, false, true}, 6)
	g6 := f64leaf(t, []float64{1, 2, 3, 4, 5, 6}, 6)
	o6, err := MaskedScatterBackward(g6, maskT, []int{6})
	if err != nil {
		t.Fatal(err)
	}
	// torch: masked_scatter_backward(g=[1..6], m=[F,T,F,T,F,T], sizes=[6]) →
	// masked 位直传，其余零（探针 D 钉 [2,4,6,0,0,0]）。
	bfCheck(t, "masksca", o6.Data(), []float64{2.0, 4.0, 6.0, 0.0, 0.0, 0.0})
	m3, _ := New([]bool{false, true, false}, 3)
	g3 := f64leaf(t, []float64{7.0, 8.0, 9.0}, 3)
	o3, err := MaskedScatterBackward(g3, m3, []int{3})
	if err != nil {
		t.Fatal(err)
	}
	// torch: 探针 B 钉 [8,0,0]
	bfCheck(t, "masksca B", o3.Data(), []float64{8.0, 0.0, 0.0})
	if _, err := MaskedScatterBackward(f64leaf(t, []float64{1, 2}, 2), m3, []int{3}); err == nil {
		t.Fatal("numel mismatch should error")
	}
}

// ---------------------------------------------------------------------------
// 四、cum 族
// ---------------------------------------------------------------------------

// TestCumprodBackwardPins：无零 O(n) 恒等式与含零 O(n²) 余因子双路（torch 钉）。
func TestCumprodBackwardPins(t *testing.T) {
	t.Run("noZero", func(t *testing.T) {
		input := f64leaf(t, []float64{1, 2, 3, 4}, 4)
		grad := f64leaf(t, []float64{1.0, -2.0, 3.0, 0.5}, 4)
		out, err := CumProd(input, 0)
		if err != nil {
			t.Fatal(err)
		}
		o, err := CumprodBackward(grad, input, 0, out)
		if err != nil {
			t.Fatal(err)
		}
		// torch: aten::cumprod_backward
		bfCheck(t, "cumprod", o.Data(), []float64{27.0, 13.0, 10.0, 3.0})
	})
	t.Run("withZero", func(t *testing.T) {
		input := f64leaf(t, []float64{1, 2, 0, 4, -1}, 5)
		grad := f64leaf(t, []float64{1.0, -2.0, 3.0, 0.5, -1.0}, 5)
		out, err := CumProd(input, 0)
		if err != nil {
			t.Fatal(err)
		}
		o, err := CumprodBackward(grad, input, 0, out)
		if err != nil {
			t.Fatal(err)
		}
		// torch: 含零余因子路径
		bfCheck(t, "cumprod zero", o.Data(), []float64{-3.0, -2.0, 18.0, 0.0, 0.0})
	})
	t.Run("zeroAtZero", func(t *testing.T) {
		input := f64leaf(t, []float64{0, 2, 3}, 3)
		grad := f64leaf(t, []float64{1, 1, 1}, 3)
		out, err := CumProd(input, 0)
		if err != nil {
			t.Fatal(err)
		}
		o, err := CumprodBackward(grad, input, 0, out)
		if err != nil {
			t.Fatal(err)
		}
		// torch: x0=0 时 dx0 = prod(后缀)
		bfCheck(t, "cumprod zero@0", o.Data(), []float64{9.0, 0.0, 0.0})
	})
}

// TestCummaxminBackwardPins：cummax/cummin 双向同核（无并列输入隔离散射）。
func TestCummaxminBackwardPins(t *testing.T) {
	input := f64leaf(t, []float64{1, 3, 2, 4, 0.5}, 5)
	grad := f64leaf(t, []float64{1.0, -2.0, 3.0, 0.5, -1.0}, 5)
	_, idxMax, err := CumMax(input, 0)
	if err != nil {
		t.Fatal(err)
	}
	o, err := CummaxminBackward(grad, input, idxMax, 0)
	if err != nil {
		t.Fatal(err)
	}
	// torch: cummax autograd（indices=[0,1,1,3,3]，无并列；pos3 收 g3+g4）
	bfCheck(t, "cummax", o.Data(), []float64{1.0, 1.0, 0.0, -0.5, 0.0})
	_, idxMin, err := CumMin(input, 0)
	if err != nil {
		t.Fatal(err)
	}
	o, err = CummaxminBackward(grad, input, idxMin, 0)
	if err != nil {
		t.Fatal(err)
	}
	// torch: cummin autograd（indices=[0,0,0,0,4]；pos0 收 g0..g3=2.5）
	bfCheck(t, "cummin", o.Data(), []float64{2.5, 0.0, 0.0, 0.0, -1.0})
	if _, err := CummaxminBackward(grad, input, idxMax, 5); err == nil {
		t.Fatal("bad dim should error")
	}
}
