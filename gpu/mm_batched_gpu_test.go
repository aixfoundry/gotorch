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

// TestMMBatchedABcastGPUVsCPU a 批维 1 × b 批量（torch matmul 广播，
// v1 local 层 [loc,B,k]·[loc,k,n] 形态）：fwd+bwd 与宿主一致。
func TestMMBatchedABcastGPUVsCPU(t *testing.T) {
	requireGPU(t)
	rng := rand.New(rand.NewSource(83))
	const loc, B, kk, nn2 = 4, 3, 5, 6
	as := randnF32(rng, kk)
	bs := randnF32(rng, loc*kk*nn2)
	seed := randnF32(rng, loc*1*nn2)
	run := func(device bool) (out, da, db []float32) {
		a, err := gotorch.New(append([]float32(nil), as...), 1, 1, kk)
		if err != nil {
			t.Fatal(err)
		}
		b, err := gotorch.New(append([]float32(nil), bs...), loc, kk, nn2)
		if err != nil {
			t.Fatal(err)
		}
		if device {
			ar, rerr := Resident(a)
			if rerr != nil {
				t.Fatal(rerr)
			}
			a = ar
			br, berr := Resident(b)
			if berr != nil {
				t.Fatal(berr)
			}
			b = br
		}
		if err := a.SetRequiresGrad(true); err != nil {
			t.Fatal(err)
		}
		if err := b.SetRequiresGrad(true); err != nil {
			t.Fatal(err)
		}
		a3, _ := a.Permute(1, 0, 2) // [1,1,kk] strided 批维 1 视图
		o, err := gotorch.MatMul(a3, b)
		if err != nil {
			t.Fatal(err)
		}
		if device {
			f, _ := Fetch(o)
			out = f.Impl.Data
		} else {
			out = o.Data()
		}
		sd, _ := gotorch.New(seed, o.Impl.Sizes...)
		if err := o.Backward(sd); err != nil {
			t.Fatal(err)
		}
		ga, gb := a.Grad(), b.Grad()
		if device {
			f1, _ := Fetch(ga)
			f2, _ := Fetch(gb)
			da, db = f1.Impl.Data, f2.Impl.Data
		} else {
			da, db = ga.Data(), gb.Data()
		}
		return out, da, db
	}
	gout, gda, gdb := run(true)
	cout, cda, cdb := run(false)
	for i := range cout {
		if math.Abs(float64(gout[i]-cout[i])) > 1e-4*math.Max(1, math.Abs(float64(cout[i]))) {
			t.Fatalf("out[%d]: gpu %v vs cpu %v", i, gout[i], cout[i])
		}
	}
	for i := range cda {
		if math.Abs(float64(gda[i]-cda[i])) > 1e-4*math.Max(1, math.Abs(float64(cda[i]))) {
			t.Fatalf("da[%d]: gpu %v vs cpu %v", i, gda[i], cda[i])
		}
	}
	for i := range cdb {
		if math.Abs(float64(gdb[i]-cdb[i])) > 1e-4*math.Max(1, math.Abs(float64(cdb[i]))) {
			t.Fatalf("db[%d]: gpu %v vs cpu %v", i, gdb[i], cdb[i])
		}
	}
}

// TestMMBatchedLeadingOneBatchGradGPUVsCPU 前导 1 批维 batched MM 反向：
// 梯度形状须跟随操作数形状（宿主 matmulGrad→sumShapeG 语义，含 leading-1）。
// GPU 侧曾把 [1,2,m,k] 的 ga 物化成 [batch,m,k]（扁平 batch），下游
// Transpose 节点形状校验失败（v10n/v26n 训练链断点）。驻留 loss→MM→
// Backward 链路（真实训练梯度形态）+ 宿主对拍。
func TestMMBatchedLeadingOneBatchGradGPUVsCPU(t *testing.T) {
	requireGPU(t)
	rng := rand.New(rand.NewSource(97))
	const b0, b1, m, kk, nn2 = 1, 2, 3, 5, 6
	qa := randnF32(rng, b0*b1*m*kk)
	kBmm := randnF32(rng, b0*b1*kk*nn2) // bmm 连续 [b0,b1,kk,nn2]
	kKT := randnF32(rng, b0*b1*m*kk)    // kt 物理 [b0,b1,m,kk]
	w2d := randnF32(rng, kk*nn2)
	tgtMM := randnF32(rng, b0*b1*m*nn2) // bmm/b2d 目标
	tgtKT := randnF32(rng, b0*b1*m*m)   // kt 目标
	type gradShape struct{ out, a, b []float32 }
	cases := []struct {
		name  string
		kind  string // "bmm" b 同秩连续；"kt" b 转置视图；"b2d" b 2D
		tgt   []float32
		wanta []int
		wantb []int
	}{
		{"bmm_lead1", "bmm", tgtMM, []int{b0, b1, m, kk}, []int{b0, b1, kk, nn2}},
		{"kt_lead1", "kt", tgtKT, []int{b0, b1, m, kk}, []int{b0, b1, m, kk}},
		{"b2d_lead1", "b2d", tgtMM, []int{b0, b1, m, kk}, []int{kk, nn2}},
	}
	run := func(device bool) map[string]gradShape {
		res := map[string]gradShape{}
		for _, tc := range cases {
			a, err := gotorch.New(append([]float32(nil), qa...), b0, b1, m, kk)
			if err != nil {
				t.Fatal(err)
			}
			var b *gotorch.Tensor[float32]
			switch tc.kind {
			case "bmm":
				b, err = gotorch.New(append([]float32(nil), kBmm...), b0, b1, kk, nn2)
			case "kt":
				b, err = gotorch.New(append([]float32(nil), kKT...), b0, b1, m, kk)
			case "b2d":
				b, err = gotorch.New(append([]float32(nil), w2d...), kk, nn2)
			}
			if err != nil {
				t.Fatal(err)
			}
			if device {
				if a, err = Resident(a); err != nil {
					t.Fatal(err)
				}
				if b, err = Resident(b); err != nil {
					t.Fatal(err)
				}
			}
			if err := a.SetRequiresGrad(true); err != nil {
				t.Fatal(err)
			}
			if err := b.SetRequiresGrad(true); err != nil {
				t.Fatal(err)
			}
			bt := b
			if tc.kind == "kt" {
				if bt, err = b.Transpose(2, 3); err != nil {
					t.Fatal(err)
				}
			}
			o, err := gotorch.MatMul(a, bt)
			if err != nil {
				t.Fatal(err)
			}
			tg, _ := gotorch.New(append([]float32(nil), tc.tgt...), o.Impl.Sizes...)
			if device {
				if tg, err = Resident(tg); err != nil {
					t.Fatal(err)
				}
			}
			loss, err := gotorch.MseLoss(o, tg, gotorch.ReduceMean)
			if err != nil {
				t.Fatal(err)
			}
			if err := loss.Backward(nil); err != nil {
				t.Fatal(err)
			}
			ga, gb := a.Grad(), b.Grad()
			if !sameShape(ga.Impl.Sizes, tc.wanta) || !sameShape(gb.Impl.Sizes, tc.wantb) {
				t.Fatalf("%s: grad shapes a=%v b=%v, want a=%v b=%v",
					tc.name, ga.Impl.Sizes, gb.Impl.Sizes, tc.wanta, tc.wantb)
			}
			var da, db, dout []float32
			if device {
				f1, _ := Fetch(ga)
				f2, _ := Fetch(gb)
				f3, _ := Fetch(o)
				da, db, dout = f1.Impl.Data, f2.Impl.Data, f3.Impl.Data
			} else {
				da, db, dout = ga.Data(), gb.Data(), o.Data()
			}
			res[tc.name] = gradShape{out: dout, a: da, b: db}
		}
		return res
	}
	cres := run(false) // 宿主形状语义（权威）
	gres := run(true)
	for _, tc := range cases {
		c, g := cres[tc.name], gres[tc.name]
		for i := range c.out {
			if math.Abs(float64(g.out[i]-c.out[i])) > 1e-4*math.Max(1, math.Abs(float64(c.out[i]))) {
				t.Fatalf("%s: out[%d]: gpu %v vs cpu %v", tc.name, i, g.out[i], c.out[i])
			}
		}
		for i := range c.a {
			if math.Abs(float64(g.a[i]-c.a[i])) > 1e-4*math.Max(1, math.Abs(float64(c.a[i]))) {
				t.Fatalf("%s: da[%d]: gpu %v vs cpu %v", tc.name, i, g.a[i], c.a[i])
			}
		}
		for i := range c.b {
			if math.Abs(float64(g.b[i]-c.b[i])) > 1e-4*math.Max(1, math.Abs(float64(c.b[i]))) {
				t.Fatalf("%s: db[%d]: gpu %v vs cpu %v", tc.name, i, g.b[i], c.b[i])
			}
		}
	}
}

// TestMMBatchedMultiBatchDimGPUVsCPU 批维跨多个非 1 前导维（v12/v13
// area-attention [4,2,400,32]·[4,2,32,400] 形态）：batch=8 由 sizes[:r-2]
// 乘积构成，batchStride 必须是全批维 stride 的均匀分解；单批维假设按
// st[0] 推进指针会在第二维翻转时读穿缓冲（ILLEGAL_ADDRESS 污染
// context）。fwd 与宿主对拍；不再支持的布局显式 ErrUnsupported。
func TestMMBatchedMultiBatchDimGPUVsCPU(t *testing.T) {
	requireGPU(t)
	rng := rand.New(rand.NewSource(91))
	const b0, b1, m, kk = 4, 2, 6, 8 // 缩小版 [4,2,m,k]·[4,2,k,m]
	q := randnF32(rng, b0*b1*m*kk)
	// k 物理连续 [4,2,m,k]，逻辑 kT = Transpose(2,3) → [4,2,k,m]
	kPhys := randnF32(rng, b0*b1*m*kk)
	run := func(device bool) []float32 {
		qt, _ := gotorch.New(append([]float32(nil), q...), b0, b1, m, kk)
		kt, _ := gotorch.New(append([]float32(nil), kPhys...), b0, b1, m, kk)
		if device {
			qr, err := Resident(qt)
			if err != nil {
				t.Fatal(err)
			}
			qt = qr
			kr, err := Resident(kt)
			if err != nil {
				t.Fatal(err)
			}
			kt = kr
		}
		kT, err := kt.Transpose(2, 3) // [4,2,kk,m] 视图
		if err != nil {
			t.Fatal(err)
		}
		o, err := gotorch.MatMul(qt, kT) // [4,2,m,m]
		if err != nil {
			if device {
				t.Fatalf("device-side rejection: %v", err)
			}
			t.Fatal(err)
		}
		if device {
			f, err := Fetch(o)
			if err != nil {
				t.Fatalf("ASYNC after batched MM: %v", err)
			}
			return f.Impl.Data
		}
		return o.Data()
	}
	gout := run(true)
	cout := run(false)
	for i := range cout {
		if math.Abs(float64(gout[i]-cout[i])) > 1e-4*math.Max(1, math.Abs(float64(cout[i]))) {
			t.Fatalf("out[%d]: gpu %v vs cpu %v", i, gout[i], cout[i])
		}
	}
}
