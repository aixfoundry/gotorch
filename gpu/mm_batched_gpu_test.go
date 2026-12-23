package gpu

import (
	"math"
	"math/rand"
	"testing"

	"github.com/aixfoundry/gotorch"
)

func TestMMBatchedGPUVsCPU(t *testing.T) {
	requireGPU(t)
	rng := rand.New(rand.NewSource(71))
	// 1) 3D 连续 · 2D：(4,3,5)·(5,6)
	a1 := randnF32(rng, 60)
	b1 := randnF32(rng, 30)
	run1 := func(device bool) []float32 {
		a, _ := gotorch.New(a1, 4, 3, 5)
		b, _ := gotorch.New(b1, 5, 6)
		if device {
			ar, _ := Resident(a)
			a = ar
		}
		o, err := gotorch.MatMul(a, b)
		if err != nil {
			t.Fatal(err)
		}
		f, _ := Fetch(o)
		return f.Impl.Data[f.Impl.Offset : f.Impl.Offset+f.Impl.Numel]
	}
	c1, g1 := run1(false), run1(true)
	for i := range c1 {
		if math.Abs(float64(c1[i]-g1[i])) > 1e-3 {
			t.Fatalf("case1 out[%d]: gpu %v vs cpu %v", i, g1[i], c1[i])
		}
	}
	// 1b) 3D 连续 · 2D 转置视图（tB=true）：MHA outProj 形态
	wPhys := randnF32(rng, 30)
	b1t, _ := gotorch.New(wPhys, 6, 5)
	run1b := func(device bool) []float32 {
		a, _ := gotorch.New(a1, 4, 3, 5)
		b := b1t
		if device {
			ar, _ := Resident(a)
			a = ar
			br, _ := Resident(b)
			b = br
		}
		bt, _ := b.T() // (5,6)→(6,5) 转置视图
		o, err := gotorch.MatMul(a, bt)
		if err != nil {
			t.Fatal(err)
		}
		f, _ := Fetch(o.Contiguous())
		return f.Impl.Data[f.Impl.Offset : f.Impl.Offset+f.Impl.Numel]
	}
	c1b, g1b := run1b(false), run1b(true)
	for i := range c1b {
		if math.Abs(float64(c1b[i]-g1b[i])) > 1e-3 {
			t.Fatalf("case1b out[%d]: gpu %v vs cpu %v", i, g1b[i], c1b[i])
		}
	}
	// 1c) m=2 + 方阵 b T 视图：(5,2,8)·(8,8)ᵀ——outProj 精确形态
	a3 := randnF32(rng, 80)
	w3 := randnF32(rng, 64)
	run1c := func(device bool) []float32 {
		a, _ := gotorch.New(a3, 5, 2, 8)
		w, _ := gotorch.New(w3, 8, 8)
		if device {
			ar, _ := Resident(a)
			a = ar
			wr, _ := Resident(w)
			w = wr
		}
		wt, _ := w.T()
		o, err := gotorch.MatMul(a, wt)
		if err != nil {
			t.Fatal(err)
		}
		f, _ := Fetch(o.Contiguous())
		return f.Impl.Data[f.Impl.Offset : f.Impl.Offset+f.Impl.Numel]
	}
	c1c, g1c := run1c(false), run1c(true)
	for i := range c1c {
		if math.Abs(float64(c1c[i]-g1c[i])) > 1e-3 {
			t.Fatalf("case1c out[%d]: gpu %v vs cpu %v", i, g1c[i], c1c[i])
		}
	}
	// 2) 3D 转置视图 a：(2,5,8) permute of (2,5,8)... 用 (5,2,8)·(8,8) 的
	//    (2,5,8) 转置输入（MHA batch_first 形态）
	x2 := randnF32(rng, 80)
	w2 := randnF32(rng, 40)
	run2 := func(device bool) []float32 {
		x, _ := gotorch.New(x2, 2, 5, 8)
		w, _ := gotorch.New(w2, 8, 5)
		if device {
			xr, _ := Resident(x)
			x = xr
		}
		xt, _ := x.Transpose(0, 1) // (5,2,8) strided
		o, err := gotorch.MatMul(xt, w)
		if err != nil {
			t.Fatal(err)
		}
		f, _ := Fetch(o.Contiguous())
		return f.Impl.Data[f.Impl.Offset : f.Impl.Offset+f.Impl.Numel]
	}
	c2, g2 := run2(false), run2(true)
	for i := range c2 {
		if math.Abs(float64(c2[i]-g2[i])) > 1e-3 {
			t.Fatalf("case2 out[%d]: gpu %v vs cpu %v", i, g2[i], c2[i])
		}
	}
}
