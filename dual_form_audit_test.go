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
	if errM != nil || errF != nil || !slices.Equal(dm.impl.data, df.impl.data) {
		t.Fatal("AddTo dual form mismatch")
	}
	catM, errM := a.Cat([]*Tensor[float64]{b}, 0)
	catF, errF := Cat([]*Tensor[float64]{a, b}, 0)
	if errM != nil || errF != nil || !slices.Equal(catM.impl.data, catF.impl.data) {
		t.Fatal("Cat dual form mismatch")
	}
	stM, errM := a.Stack([]*Tensor[float64]{b}, 0)
	stF, errF := Stack([]*Tensor[float64]{a, b}, 0)
	if errM != nil || errF != nil || !slices.Equal(stM.impl.data, stF.impl.data) {
		t.Fatal("Stack dual form mismatch")
	}
	esM, errM := a.Einsum("i,i->", b)
	esF, errF := Einsum("i,i->", []*Tensor[float64]{a, b})
	if errM != nil || errF != nil || esM.impl.data[0] != esF.impl.data[0] {
		t.Fatal("Einsum dual form mismatch")
	}
	mgM, errM := a.Meshgrid([]*Tensor[float64]{b})
	mgF, errF := Meshgrid([]*Tensor[float64]{a, b})
	if errM != nil || errF != nil || !slices.Equal(mgM[0].impl.data, mgF[0].impl.data) {
		t.Fatal("Meshgrid dual form mismatch")
	}
}
