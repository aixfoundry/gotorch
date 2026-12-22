package gpu

import (
	"testing"

	igpu "github.com/aixfoundry/gotorch/internal/gpu"
)

// TestIm2Col1x1 1×1 kernel：im2col 应为 x(B,C,H,W) → col(B,C,H·W) 恒等。
func TestIm2Col1x1(t *testing.T) {
	requireGPU(t)
	const b, c, h, w = 2, 3, 2, 2
	x := make([]float32, b*c*h*w)
	for i := range x {
		x[i] = float32(i)
	}
	ib, _ := igpu.NewBuffer(uint64(len(x)) * 4)
	ib.Write(igpu.F32Bytes(x))
	col := make([]float32, b*c*h*w)
	cb, _ := igpu.NewBuffer(uint64(len(col)) * 4)
	if err := igpu.Im2Col2DNCHWF32(ib.Ptr(), cb.Ptr(), b, c, h, w, h, w, 1, 1, 1, 1, 0, 0); err != nil {
		t.Fatal(err)
	}
	if err := cb.Read(igpu.F32Bytes(col)); err != nil {
		t.Fatal(err)
	}
	for i := range col {
		if col[i] != x[i] {
			t.Fatalf("col[%d]=%v want %v", i, col[i], x[i])
		}
	}
	t.Log("1x1 im2col identity ok")
}

// TestCol2Im1x1 1×1：col2im 应为 col → x 形状的恒等。
func TestCol2Im1x1(t *testing.T) {
	requireGPU(t)
	const b, c, h, w = 2, 3, 2, 2
	x := make([]float32, b*c*h*w)
	for i := range x {
		x[i] = float32(i) * 2
	}
	ib, _ := igpu.NewBuffer(uint64(len(x)) * 4)
	ib.Write(igpu.F32Bytes(x))
	ob, _ := igpu.NewBuffer(uint64(len(x)) * 4)
	if err := igpu.Col2Im2DNCHWF32(ib.Ptr(), ob.Ptr(), b, c, h, w, h, w, 1, 1, 1, 1, 0, 0); err != nil {
		t.Fatal(err)
	}
	out := make([]float32, len(x))
	if err := ob.Read(igpu.F32Bytes(out)); err != nil {
		t.Fatal(err)
	}
	for i := range out {
		if out[i] != x[i] {
			t.Fatalf("out[%d]=%v want %v", i, out[i], x[i])
		}
	}
	t.Log("1x1 col2im identity ok")
}
