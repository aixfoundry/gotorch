package gotorch

import (
	"slices"
	"testing"
)

// dual_form_audit_test.go：W30 双形态覆盖审计——对上一批「只有函数」的算子补
// 方法包装后，抽样新增侧函数 vs 方法一致性（每领域 1-2 例；复用
// dual_form_test.go 的 assertSameF64）。

func TestAuditDualFormCombineEinsum(t *testing.T) {
	a, _ := New([]float64{1, 2}, 2)
	b, _ := New([]float64{3, 4}, 2)
	dst, _ := Zeros[float64](2)
	dm, errM := dst.AddTo(a, b)
	df, errF := AddTo(dst, a, b)
	if errM != nil || errF != nil || !slices.Equal(dm.Impl.Data, df.Impl.Data) {
		t.Fatal("AddTo dual form mismatch")
	}
	catM, errM := a.Cat([]*Tensor[float64]{b}, 0)
	catF, errF := Cat([]*Tensor[float64]{a, b}, 0)
	if errM != nil || errF != nil || !slices.Equal(catM.Impl.Data, catF.Impl.Data) {
		t.Fatal("Cat dual form mismatch")
	}
	stM, errM := a.Stack([]*Tensor[float64]{b}, 0)
	stF, errF := Stack([]*Tensor[float64]{a, b}, 0)
	if errM != nil || errF != nil || !slices.Equal(stM.Impl.Data, stF.Impl.Data) {
		t.Fatal("Stack dual form mismatch")
	}
	esM, errM := a.Einsum("i,i->", b)
	esF, errF := Einsum("i,i->", []*Tensor[float64]{a, b})
	if errM != nil || errF != nil || esM.Impl.Data[0] != esF.Impl.Data[0] {
		t.Fatal("Einsum dual form mismatch")
	}
	mgM, errM := a.Meshgrid([]*Tensor[float64]{b})
	mgF, errF := Meshgrid([]*Tensor[float64]{a, b})
	if errM != nil || errF != nil || !slices.Equal(mgM[0].Impl.Data, mgF[0].Impl.Data) {
		t.Fatal("Meshgrid dual form mismatch")
	}
}

// TestAuditDualFormW62：W62 批次双形态抽样（方法 vs 包级函数逐位一致）。
func TestAuditDualFormW62(t *testing.T) {
	x, _ := New([]float64{1, 2, 3, 4, 5, 6}, 2, 3)

	// VarMean / StdMean（双返回）。
	vmM, vmMM, errM := x.VarMean([]int{1}, true, false)
	vmF, vmMF, errF := VarMean(x, []int{1}, true, false)
	if errM != nil || errF != nil ||
		!slices.Equal(vmM.Impl.Data, vmF.Impl.Data) ||
		!slices.Equal(vmMM.Impl.Data, vmMF.Impl.Data) {
		t.Fatal("VarMean dual form mismatch")
	}
	smM, smMM, errM := x.StdMean(nil, false, true)
	smF, smMF, errF := StdMean(x, nil, false, true)
	if errM != nil || errF != nil ||
		!slices.Equal(smM.Impl.Data, smF.Impl.Data) ||
		!slices.Equal(smMM.Impl.Data, smMF.Impl.Data) {
		t.Fatal("StdMean dual form mismatch")
	}

	// NanMedianDim（双返回 values/indices）。
	nvM, niM, errM := x.NanMedianDim(1, false)
	nvF, niF, errF := NanMedianDim(x, 1, false)
	if errM != nil || errF != nil ||
		!slices.Equal(nvM.Impl.Data, nvF.Impl.Data) ||
		!slices.Equal(niM.Impl.Data, niF.Impl.Data) {
		t.Fatal("NanMedianDim dual form mismatch")
	}

	// LogDet（方阵 fixture）。
	sq, _ := New([]float64{4, 1, 2, 3}, 2, 2)
	ldM, errM := sq.LogDet()
	ldF, errF := LogDet(sq)
	if errM != nil || errF != nil || !slices.Equal(ldM.Impl.Data, ldF.Impl.Data) {
		t.Fatal("LogDet dual form mismatch")
	}

	// special 尾巴。
	sp, _ := New([]float64{-0.8, 0.3, 1.7}, 3)
	lsM, errM := sp.LogSigmoid()
	lsF, errF := LogSigmoid(sp)
	if errM != nil || errF != nil || !slices.Equal(lsM.Impl.Data, lsF.Impl.Data) {
		t.Fatal("LogSigmoid dual form mismatch")
	}
	li, _ := New([]float64{0.25, 0.5}, 2)
	liM, errM := LogitInplace(li)
	li2, _ := New([]float64{0.25, 0.5}, 2)
	liF, errF := LogitInplace(li2)
	if errM != nil || errF != nil || !slices.Equal(liM.Impl.Data, liF.Impl.Data) {
		t.Fatal("LogitInplace dual form mismatch")
	}
	lpM, errM := li.LogitS(0.1)
	lpF, errF := LogitS(li, 0.1)
	if errM != nil || errF != nil || !slices.Equal(lpM.Impl.Data, lpF.Impl.Data) {
		t.Fatal("LogitS dual form mismatch")
	}
	mvM, errM := li.MvLgamma(2)
	mvF, errF := MvLgamma(li, 2)
	if errM != nil || errF != nil || !slices.Equal(mvM.Impl.Data, mvF.Impl.Data) {
		t.Fatal("MvLgamma dual form mismatch")
	}
}
