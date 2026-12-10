package gotorch

import (
	"strings"
	"testing"
)

// TestOutDtypeMatmulW61 W61：matmul out_dtype 变体（torch 2.12.1 探针钉语义） ---
// 探针结论：aten::mm.dtype/addmm.dtype/bmm.dtype/baddbmm.dtype 只在 CUDA 有
// kernel；meta 校验 out_dtype 必须与输入 dtype 相同、或 f16/bf16 输入配
// f32 输出（"out_dtype only supported for torch.float32 output with
// float16/bfloat16 inputs or same as input dtypes"）。f32→f64 直接报不支持
// ——无「算完 cast」路径。本仓库无 f16/bf16，故 C==T 为唯一合法组合（native
// 计算），跨 dtype 报 torch 同文案。
func TestOutDtypeMatmulW61(t *testing.T) {
	a, _ := New([]float64{1, 2, 3, 4}, 2, 2)
	b, _ := New([]float64{5, 6, 7, 8}, 2, 2)
	inp, _ := New([]float64{1, 1, 1, 1}, 2, 2)
	// C==T（探针 same-dtype out_dtype 与 default 逐位一致）。
	md, err := MmDtype[float64, float64](a, b)
	if err != nil {
		t.Fatalf("MmDtype: %v", err)
	}
	mref, _ := MM(a, b)
	assertSameF64(t, "MmDtype == MM", md, mref, nil, nil)
	bd, err := BmmDtype[float64, float64](b1x3(t), b3x2(t))
	if err != nil {
		t.Fatalf("BmmDtype: %v", err)
	}
	bref, _ := Bmm(b1x3(t), b3x2(t))
	assertSameF64(t, "BmmDtype == Bmm", bd, bref, nil, nil)
	ad, err := AddmmDtype[float64, float64](inp, a, b, 1, 1)
	if err != nil {
		t.Fatalf("AddmmDtype: %v", err)
	}
	aref, _ := Addmm(inp, a, b, 1, 1)
	assertSameF64(t, "AddmmDtype == Addmm", ad, aref, nil, nil)
	bad, err := BaddbmmDtype[float64, float64](inp3x2x2(t), b1x3(t), b3x2(t), 1, 1)
	if err != nil {
		t.Fatalf("BaddbmmDtype: %v", err)
	}
	baref, _ := Baddbmm(inp3x2x2(t), b1x3(t), b3x2(t), 1, 1)
	assertSameF64(t, "BaddbmmDtype == Baddbmm", bad, baref, nil, nil)
	// 跨 dtype（f32 输入 f64 目标）报不支持（钉 torch meta 校验文案）。
	a32, _ := New([]float32{1, 2, 3, 4}, 2, 2)
	b32, _ := New([]float32{5, 6, 7, 8}, 2, 2)
	if _, err := MmDtype[float32, float64](a32, b32); err == nil || !strings.Contains(err.Error(), "float16/bfloat16") {
		t.Errorf("MmDtype f32→f64 err = %v", err)
	}
	if _, err := BmmDtype[float32, float64](b1x3f32(t), b3x2f32(t)); err == nil {
		t.Error("BmmDtype f32→f64: want error")
	}
	i32, _ := New([]float32{1, 1, 1, 1}, 2, 2)
	if _, err := AddmmDtype[float32, float64](i32, a32, b32, 1, 1); err == nil {
		t.Error("AddmmDtype f32→f64: want error")
	}
	if _, err := BaddbmmDtype[float32, float64](inp3f32(t), b1x3f32(t), b3x2f32(t), 1, 1); err == nil {
		t.Error("BaddbmmDtype f32→f64: want error")
	}
	// 方法形态抽查。
	mdM, _ := a.MmDtype[float64](b)
	assertSameF64(t, "MmDtype method", mdM, mref, nil, nil)
}

// 方法形态补齐 + FD（out_dtype 可微者沿同核算子梯度）。

// TestOutDtypeFDW61 + FD（out_dtype 可微者沿同核算子梯度）。
func TestOutDtypeFDW61(t *testing.T) {
	a := fdLeafT([]float64{0.3, -1.1, 2.2, 0.5}, 2, 2)
	b := fdLeafT([]float64{0.7, 0.4, -0.9, 1.2}, 2, 2)
	runFDAll(t, "MmDtype", []*Tensor[float64]{a, b}, func(ls []*Tensor[float64]) (*Tensor[float64], error) {
		return MmDtype[float64, float64](ls[0], ls[1])
	})
	i := fdLeafT([]float64{0.1, 0.2, 0.3, 0.4}, 2, 2)
	ia := fdLeafT([]float64{0.3, -1.1, 2.2, 0.5}, 2, 2)
	ib := fdLeafT([]float64{0.7, 0.4, -0.9, 1.2}, 2, 2)
	runFDAll(t, "AddmmDtype", []*Tensor[float64]{i, ia, ib}, func(ls []*Tensor[float64]) (*Tensor[float64], error) {
		return AddmmDtype[float64, float64](ls[0], ls[1], ls[2], 1, 1)
	})
}

// 小 fixture（out_dtype 测试专用；独立于上方 pin fixtures）。

// b1x3 fixture（W61 测试专用；避免与 W53 pin 交叉）。
func b1x3(t *testing.T) *Tensor[float64] {
	t.Helper()
	m, err := New([]float64{1, 2, 3, 4, 5, 6}, 1, 2, 3)
	if err != nil {
		t.Fatal(err)
	}
	return m
}

func b3x2(t *testing.T) *Tensor[float64] {
	t.Helper()
	m, err := New([]float64{7, 8, 9, 10, 11, 12}, 1, 3, 2)
	if err != nil {
		t.Fatal(err)
	}
	return m
}

func inp3x2x2(t *testing.T) *Tensor[float64] {
	t.Helper()
	m, err := New([]float64{1, 2, 3, 4}, 1, 2, 2)
	if err != nil {
		t.Fatal(err)
	}
	return m
}

func b1x3f32(t *testing.T) *Tensor[float32] {
	t.Helper()
	m, err := New([]float32{1, 2, 3, 4, 5, 6}, 1, 2, 3)
	if err != nil {
		t.Fatal(err)
	}
	return m
}

func b3x2f32(t *testing.T) *Tensor[float32] {
	t.Helper()
	m, err := New([]float32{7, 8, 9, 10, 11, 12}, 1, 3, 2)
	if err != nil {
		t.Fatal(err)
	}
	return m
}

func inp3f32(t *testing.T) *Tensor[float32] {
	t.Helper()
	m, err := New([]float32{1, 2, 3, 4}, 1, 2, 2)
	if err != nil {
		t.Fatal(err)
	}
	return m
}
