package gotorch

import (
	"slices"
	"testing"
)

// MaskedSelect/NonZero：手算值（含空结果）；无梯度（无 requiresGrad 路径
// 可测——变长输出本就不建图）。

// TestMaskedSelectHand: 2×2 掩码取上三角；全 false → 形状 [0]；
// 广播掩码 [2,1] 逐行筛选。
func TestMaskedSelectHand(t *testing.T) {
	x, _ := New([]float64{1, 2, 3, 4}, 2, 2)
	m, _ := New([]bool{true, false, true, true}, 2, 2)
	out, err := x.MaskedSelect(m)
	if err != nil {
		t.Fatal(err)
	}
	if !slices.Equal(out.Shape(), []int{3}) || !slices.Equal(out.Data(), []float64{1, 3, 4}) {
		t.Fatalf("masked_select = %v %v, want [1 3 4] shape [3]", out.Data(), out.Shape())
	}
	// 全 false → 形状 [0] 的空张量
	fm, _ := New([]bool{false, false, false, false}, 2, 2)
	empty, err := x.MaskedSelect(fm)
	if err != nil {
		t.Fatal(err)
	}
	if len(empty.Data()) != 0 || !slices.Equal(empty.Shape(), []int{0}) {
		t.Fatalf("empty select = %v %v, want [] [0]", empty.Data(), empty.Shape())
	}
	// 广播：行掩码 [2,1]
	rm, _ := New([]bool{true, false}, 2, 1)
	rb, err := x.MaskedSelect(rm)
	if err != nil {
		t.Fatal(err)
	}
	if !slices.Equal(rb.Data(), []float64{1, 2}) {
		t.Fatalf("row broadcast select = %v, want [1 2]", rb.Data())
	}
}

// TestMaskedSelectNoGrad: 输出不带 grad_fn（变长输出不支持反向，torch
// masked_select 同为 no-grad 语义；要梯度用 Where+Sum）。
func TestMaskedSelectNoGrad(t *testing.T) {
	x, _ := New([]float64{1, 2}, 2)
	x.SetRequiresGrad(true)
	m, _ := New([]bool{true, true}, 2)
	out, err := x.MaskedSelect(m)
	if err != nil {
		t.Fatal(err)
	}
	if out.impl.gradFn != nil {
		t.Fatalf("masked_select built a graph node %v", out.impl.gradFn.Name)
	}
}

// TestNonZeroHand: torch 形态 [N,2] 坐标对；1-D → 行 0；全零 → [0,2]；
// int64 输入同样可用（DType 泛型）。
func TestNonZeroHand(t *testing.T) {
	x, _ := New([]float64{0, 7, 0, 9}, 2, 2)
	nz, err := NonZero(x)
	if err != nil {
		t.Fatal(err)
	}
	if !slices.Equal(nz.Shape(), []int{2, 2}) || !slices.Equal(nz.Data(), []int64{0, 1, 1, 1}) {
		t.Fatalf("nonzero = %v %v, want [[0,1],[1,1]]", nz.Data(), nz.Shape())
	}
	v, _ := New([]float64{0, 3, 0, 5, 0}, 5)
	nz1, _ := NonZero(v)
	if !slices.Equal(nz1.Shape(), []int{2, 2}) || !slices.Equal(nz1.Data(), []int64{1, 0, 3, 0}) {
		t.Fatalf("nonzero 1-D = %v %v, want [[1,0],[3,0]]", nz1.Data(), nz1.Shape())
	}
	z, _ := New([]float64{0, 0}, 2)
	empty, err := NonZero(z)
	if err != nil {
		t.Fatal(err)
	}
	if !slices.Equal(empty.Shape(), []int{0, 2}) || len(empty.Data()) != 0 {
		t.Fatalf("empty nonzero = %v %v, want [] [0,2]", empty.Data(), empty.Shape())
	}
	i, _ := New([]int64{0, 0, 4}, 3)
	nzi, err := NonZero(i)
	if err != nil {
		t.Fatal(err)
	}
	if !slices.Equal(nzi.Data(), []int64{2, 0}) {
		t.Fatalf("nonzero int64 = %v, want [2 0]", nzi.Data())
	}
}
