package gpu

import (
	"fmt"
	"math"
	"math/rand"
	"strings"
	"testing"

	"github.com/aixfoundry/gotorch"
	"github.com/aixfoundry/gotorch/nn"
)

// TestBinaryMinMaxShapes 二元 min/max 在小形状（[1,1]、[P,1]）上的正确性：
// CIoU 链 P=1 时 GPU min/max 返回了第一操作数（iou=3.9>1 回归）。
func TestBinaryMinMaxShapes(t *testing.T) {
	requireGPU(t)
	for _, n := range []int{1, 2, 3, 4, 10} {
		a := make([]float32, n)
		b := make([]float32, n)
		for i := range a {
			a[i] = float32(2*i + 1) // 1,3,5...
			b[i] = float32(2*i + 2) // 2,4,6...
		}
		ah, _ := gotorch.New(a, n, 1)
		bh, _ := gotorch.New(b, n, 1)
		ad, err := Resident(ah)
		if err != nil {
			t.Fatal(err)
		}
		bd, err := Resident(bh)
		if err != nil {
			t.Fatal(err)
		}
		for _, op := range []string{"min", "max"} {
			hv := make([]float32, n)
			for i := range hv {
				if op == "min" {
					hv[i] = a[i]
					if b[i] < hv[i] {
						hv[i] = b[i]
					}
				} else {
					hv[i] = a[i]
					if b[i] > hv[i] {
						hv[i] = b[i]
					}
				}
			}
			var g *gotorch.Tensor[float32]
			var err error
			if op == "min" {
				g, err = ad.Minimum(bd)
			} else {
				g, err = ad.Maximum(bd)
			}
			if err != nil {
				t.Fatal(err)
			}
			f, err := Fetch(g)
			if err != nil {
				t.Fatal(err)
			}
			for i := range n {
				if f.Data()[i] != hv[i] {
					t.Fatalf("%s [%d,1] elem %d: gpu %v want %v (a=%v b=%v)",
						op, n, i, f.Data()[i], hv[i], a[i], b[i])
				}
			}
			fmt.Printf("%s [%d,1] ok\n", op, n)
		}
	}
}

// TestMulBackwardAliasedInputs mul 同节点双输入（x·x）的反向：dx=g·y、
// dy=g·x 由 launchBinary2Out 单次产出，输入槽 1/2 指向同一 buffer。
// 回归：v8 CIoU 的 pow2（x·x）反向 GPU 逐元素错（dx[0] 读到 x[n-1]）。
func TestMulBackwardAliasedInputs(t *testing.T) {
	requireGPU(t)
	v := []float32{0.5, 1.0, -2.0, 3.0}
	x, err := gotorch.New(v, 4, 1)
	if err != nil {
		t.Fatal(err)
	}
	xd, err := Resident(x)
	if err != nil {
		t.Fatal(err)
	}
	ones, err := gotorch.New([]float32{1, 1, 1, 1}, 4, 1)
	if err != nil {
		t.Fatal(err)
	}
	gd, err := Resident(ones)
	if err != nil {
		t.Fatal(err)
	}
	bwd, err := binaryBwdProg("mul")
	if err != nil {
		t.Fatal(err)
	}
	dx, err := newResident(4, 4, 1)
	if err != nil {
		t.Fatal(err)
	}
	dy, err := newResident(4, 4, 1)
	if err != nil {
		t.Fatal(err)
	}
	if err := launchBinary2Out(bwd, gd.Impl.Dev, xd.Impl.Dev, xd.Impl.Dev, dx.Impl.Dev, dy.Impl.Dev, 4); err != nil {
		t.Fatal(err)
	}
	for _, p := range []struct {
		name string
		t    *gotorch.Tensor[float32]
		want []float32
	}{{"dx", dx, []float32{0.5, 1, -2, 3}}, {"dy", dy, []float32{0.5, 1, -2, 3}}} {
		f, err := Fetch(p.t)
		if err != nil {
			t.Fatal(err)
		}
		for i, want := range p.want {
			if f.Data()[i] != want {
				t.Fatalf("%s elem %d: gpu %v want %v (x=%v)", p.name, i, f.Data(), p.want, v)
			}
		}
		fmt.Printf("%s ok %v\n", p.name, f.Data())
	}
}

// TestGradBufferAddGPU 驻留 [4,1] 缓冲的 Add（AccumulateGrad 合并路径的
// 形状）：dx+dy 元素级求和。
func TestGradBufferAddGPU(t *testing.T) {
	requireGPU(t)
	a, err := gotorch.New([]float32{0.5, 1, -2, 3}, 4, 1)
	if err != nil {
		t.Fatal(err)
	}
	b, err := gotorch.New([]float32{0.5, 1, -2, 3}, 4, 1)
	if err != nil {
		t.Fatal(err)
	}
	ar, err := Resident(a)
	if err != nil {
		t.Fatal(err)
	}
	br, err := Resident(b)
	if err != nil {
		t.Fatal(err)
	}
	sum, err := ar.Add(br)
	if err != nil {
		t.Fatal(err)
	}
	f, err := Fetch(sum)
	if err != nil {
		t.Fatal(err)
	}
	want := []float32{1, 2, -4, 6}
	for i, w := range want {
		if f.Data()[i] != w {
			t.Fatalf("add elem %d: gpu %v want %v", i, f.Data(), want)
		}
	}
	fmt.Println("grad-buffer add ok", f.Data())
}

// TestConvDWBackwardTiny dW 反向在小空间（2×2/4×4，v10 head P5/P4 形态）
// 的 GPU 对拍：dW = colᵀ·g 的 GEMM 尾部与零填充交互。
func TestConvDWBackwardTiny(t *testing.T) {
	requireGPU(t)
	rng := rand.New(rand.NewSource(9))
	for _, tc := range []struct {
		name       string
		ic, oc, hw int
		k, p       int
		groups     int
	}{
		{"k3p1@2x2", 128, 128, 2, 3, 1, 1},
		{"k1@2x2", 128, 128, 2, 1, 0, 1},
		{"k3p1@4x4", 64, 128, 4, 3, 1, 1},
		{"dw k3p1@2x2", 64, 64, 2, 3, 1, 64},
		{"v8n L0 k3s2 3to16@64", 3, 16, 64, 3, 2, 1},
		{"v8n L1 k3s2 16to32@32", 16, 32, 32, 3, 2, 1},
		{"v10 head k3 128to128@2", 128, 128, 2, 3, 1, 1},
		{"v8n cv3 k1 64to80@8", 64, 80, 8, 1, 0, 1},
		{"v8n cv3 k3 64to64@8", 64, 64, 8, 3, 1, 1},
	} {
		t.Run(tc.name, func(t *testing.T) {
			n := 1 * tc.ic * tc.hw * tc.hw
			xv := make([]float32, n)
			for i := range xv {
				xv[i] = float32(rng.NormFloat64())
			}
			st := 1
			if strings.Contains(tc.name, "s2") {
				st = 2
			}
			c, err := nn.NewConv2d[float32](tc.ic, tc.oc, [2]int{tc.k, tc.k}, [2]int{st, st}, [2]int{tc.p, tc.p}, [2]int{1, 1}, true, tc.groups)
			if err != nil {
				t.Fatal(err)
			}
			for i := range c.Weight().Data() {
				c.Weight().Data()[i] = float32(rng.NormFloat64()) * 0.05
			}
			for i := range c.Bias().Data() {
				c.Bias().Data()[i] = float32(rng.NormFloat64()) * 0.05
			}
			// host — mixed-sign seed (BCE-like grads)
			st = 1
			if strings.Contains(tc.name, "s2") {
				st = 2
			}
			oc := tc.oc
			oo := (tc.hw+2*tc.p-tc.k)/st + 1
			if oo < 1 {
				oo = 1
			}
			gv := make([]float32, oc*oo*oo)
			for i := range gv {
				gv[i] = float32(rng.NormFloat64())
			}
			xh, _ := gotorch.New(xv, 1, tc.ic, tc.hw, tc.hw)
			if err := xh.SetRequiresGrad(true); err != nil {
				t.Fatal(err)
			}
			yh, err := nn.Call(c, xh)
			if err != nil {
				t.Fatal(err)
			}
			gseedh, err := gotorch.New(gv, yh.Shape()...)
			if err != nil {
				t.Fatal(err)
			}
			sh, err := yh.Mul(gseedh)
			if err != nil {
				t.Fatal(err)
			}
			s1, err := sh.Sum()
			if err != nil {
				t.Fatal(err)
			}
			if err := s1.Backward(nil); err != nil {
				t.Fatal(err)
			}
			hw := c.Weight().Grad().Data()
			hx := xh.Grad().Data()
			// gpu
			if err := SwapParamsResident(&c.Module); err != nil {
				t.Fatal(err)
			}
			if err := c.Weight().SetRequiresGrad(true); err != nil {
				t.Fatal(err)
			}
			if err := c.Bias().SetRequiresGrad(true); err != nil {
				t.Fatal(err)
			}
			xl, err := NewLeafParam(xv, 1, tc.ic, tc.hw, tc.hw)
			if err != nil {
				t.Fatal(err)
			}
			yg, err := nn.Call(c, xl)
			if err != nil {
				t.Fatal(err)
			}
			gseed, err := gotorch.New(gv, yg.Shape()...)
			if err != nil {
				t.Fatal(err)
			}
			sg2, err := yg.Mul(gseed)
			if err != nil {
				t.Fatal(err)
			}
			sg3, err := sg2.Sum()
			if err != nil {
				t.Fatal(err)
			}
			if err := sg3.Backward(nil); err != nil {
				t.Fatal(err)
			}
			gw, err := Fetch(c.Weight().Grad())
			if err != nil {
				t.Fatal(err)
			}
			gx, err := Fetch(xl.Grad())
			if err != nil {
				t.Fatal(err)
			}
			maxAbsW, scaleW := 0.0, 0.0
			for i := range hw {
				d := math.Abs(float64(hw[i] - gw.Data()[i]))
				if d > maxAbsW {
					maxAbsW = d
				}
				if a := math.Abs(float64(hw[i])); a > scaleW {
					scaleW = a
				}
			}
			maxAbsX, scaleX := 0.0, 0.0
			for i := range hx {
				d := math.Abs(float64(hx[i] - gx.Data()[i]))
				if d > maxAbsX {
					maxAbsX = d
				}
				if a := math.Abs(float64(hx[i])); a > scaleX {
					scaleX = a
				}
			}
			fmt.Printf("  %s: |dW|max %.3g (scale %.3g) |dx|max %.3g (scale %.3g)\n", tc.name, maxAbsW, scaleW, maxAbsX, scaleX)
			if maxAbsW > 1e-3*scaleW || maxAbsX > 1e-3*scaleX {
				t.Fatalf("%s: dW/dx mismatch (dW %.3g/%.3g dx %.3g/%.3g)", tc.name, maxAbsW, scaleW, maxAbsX, scaleX)
			}
		})
	}
}

// TestBNBackwardTiny BN 训练态反向（小空间 [1,C,2,2]，v10 head P5 形态）
// GPU vs 宿主：dγ/db/dx 对拍。
func TestBNBackwardTiny(t *testing.T) {
	requireGPU(t)
	rng := rand.New(rand.NewSource(5))
	for _, shape := range [][2]int{{128, 2}, {16, 32}, {32, 16}, {64, 8}, {256, 1}, {16, 64}} {
		t.Run(fmt.Sprintf("c%dh%d", shape[0], shape[1]), func(t *testing.T) {
			bnBackwardShape(t, rng, shape[0], shape[1])
		})
	}
	for _, shape := range [][2]int{{64, 8}, {128, 2}, {16, 32}} {
		t.Run(fmt.Sprintf("mixed-c%dh%d", shape[0], shape[1]), func(t *testing.T) {
			bnBackwardShapeMixed(t, rng, shape[0], shape[1])
		})
	}
}

func bnBackwardShape(t *testing.T, rng *rand.Rand, c, hw int) {
	bnBackwardShapeSeed(t, rng, c, hw, true)
}

func bnBackwardShapeMixed(t *testing.T, rng *rand.Rand, c, hw int) {
	bnBackwardShapeSeed(t, rng, c, hw, false)
}

func bnBackwardShapeSeed(t *testing.T, rng *rand.Rand, c, hw int, uniform bool) {
	xv := make([]float32, c*hw*hw)
	for i := range xv {
		xv[i] = float32(rng.NormFloat64())
	}
	bn, err := nn.NewBatchNorm2d[float32](c, 0.03, 1e-3)
	if err != nil {
		t.Fatal(err)
	}
	for i := range bn.Weight().Data() {
		bn.Weight().Data()[i] = float32(0.5 + rng.Float64())
	}
	for i := range bn.Bias().Data() {
		bn.Bias().Data()[i] = float32(rng.NormFloat64()) * 0.1
	}
	run := func(resident bool) ([]float32, []float32, []float32) {
		xv2 := append([]float32(nil), xv...)
		var x *gotorch.Tensor[float32]
		var err error
		if resident {
			x, err = NewLeafParam(xv2, 1, c, hw, hw)
			if err != nil {
				t.Fatal(err)
			}
		} else {
			x, err = gotorch.New(xv2, 1, c, hw, hw)
			if err != nil {
				t.Fatal(err)
			}
			if err := x.SetRequiresGrad(true); err != nil {
				t.Fatal(err)
			}
		}
		bn.Train(true)
		if !resident {
			if err := bn.Weight().SetRequiresGrad(true); err != nil {
				t.Fatal(err)
			}
			if err := bn.Bias().SetRequiresGrad(true); err != nil {
				t.Fatal(err)
			}
		}
		if resident {
			if err := SwapParamsResident(&bn.Module); err != nil {
				t.Fatal(err)
			}
			if err := bn.Weight().SetRequiresGrad(true); err != nil {
				t.Fatal(err)
			}
			if err := bn.Bias().SetRequiresGrad(true); err != nil {
				t.Fatal(err)
			}
		}
		y, err := nn.Call(bn, x)
		if err != nil {
			t.Fatal(err)
		}
		var s *gotorch.Tensor[float32]
		if uniform {
			s, err = y.Sum()
			if err != nil {
				t.Fatal(err)
			}
		} else {
			gv := make([]float32, c*hw*hw)
			for i := range gv {
				gv[i] = float32(rng.NormFloat64())
			}
			gs, err := gotorch.New(gv, 1, c, hw, hw)
			if err != nil {
				t.Fatal(err)
			}
			s, err = y.Mul(gs)
			if err != nil {
				t.Fatal(err)
			}
		}
		s1, err := s.Sum()
		if err != nil {
			t.Fatal(err)
		}
		if err := s1.Backward(nil); err != nil {
			t.Fatal(err)
		}
		var dg, dbv, dx []float32
		if resident {
			gx, err := Fetch(x.Grad())
			if err != nil {
				t.Fatal(err)
			}
			dx = gx.Data()
			gg, err := Fetch(bn.Weight().Grad())
			if err != nil {
				t.Fatal(err)
			}
			dg = gg.Data()
			gb, err := Fetch(bn.Bias().Grad())
			if err != nil {
				t.Fatal(err)
			}
			dbv = gb.Data()
		}
		return dg, dbv, dx
	}
	hg, hb, hx := run(false)
	rg, rb, rx := run(true)
	for i := range hg {
		if math.Abs(float64(hg[i]-rg[i])) > 1e-3*math.Max(1, math.Abs(float64(hg[i]))) {
			t.Fatalf("dγ[%d] host %v gpu %v", i, hg[i], rg[i])
		}
		if math.Abs(float64(hb[i]-rb[i])) > 1e-3*math.Max(1, math.Abs(float64(hb[i]))) {
			t.Fatalf("dβ[%d] host %v gpu %v", i, hb[i], rb[i])
		}
	}
	for i := range hx {
		if math.Abs(float64(hx[i]-rx[i])) > 1e-3*math.Max(1e-4, math.Abs(float64(hx[i]))) {
			t.Fatalf("dx[%d] host %v gpu %v (n=%d)", i, hx[i], rx[i], len(hx))
		}
	}
	fmt.Println("BN backward tiny parity ok")
}

// TestBCEBackwardTiny BCE-with-logits 反向（软目标混合）GPU vs 宿主。
func TestBCEBackwardTiny(t *testing.T) {
	requireGPU(t)
	rng := rand.New(rand.NewSource(17))
	n := 1 * 84 * 80
	xv := make([]float32, n)
	tv := make([]float32, n)
	for i := range xv {
		xv[i] = float32(rng.NormFloat64())
		tv[i] = float32(rng.Intn(5)) / 20 // soft targets 0..0.2
	}
	run := func(resident bool) []float32 {
		var x *gotorch.Tensor[float32]
		var err error
		if resident {
			x, err = NewLeafParam(xv, 1, 84, 80)
			if err != nil {
				t.Fatal(err)
			}
		} else {
			x, err = gotorch.New(xv, 1, 84, 80)
			if err != nil {
				t.Fatal(err)
			}
			if err := x.SetRequiresGrad(true); err != nil {
				t.Fatal(err)
			}
		}
		tg, err := gotorch.New(tv, 1, 84, 80)
		if err != nil {
			t.Fatal(err)
		}
		l, err := gotorch.BceWithLogitsLoss(x, tg, gotorch.ReduceNone)
		if err != nil {
			t.Fatal(err)
		}
		s, err := l.Sum()
		if err != nil {
			t.Fatal(err)
		}
		if err := s.Backward(nil); err != nil {
			t.Fatal(err)
		}
		g := x.Grad()
		if resident {
			f, ferr := Fetch(g)
			if ferr != nil {
				t.Fatal(ferr)
			}
			return f.Data()
		}
		return g.Data()
	}
	h := run(false)
	d := run(true)
	maxA, scale := 0.0, 0.0
	for i := range h {
		da := math.Abs(float64(h[i] - d[i]))
		if da > maxA {
			maxA = da
		}
		if a := math.Abs(float64(h[i])); a > scale {
			scale = a
		}
	}
	fmt.Printf("  BCE dx |max| %.3g (scale %.3g)\n", maxA, scale)
	if maxA > 1e-4 {
		t.Fatalf("BCE backward mismatch: %.3g", maxA)
	}
}

// TestCatBackwardSlices Cat 反向的 dim-2 narrow CloneImpl（[1,80,84] →
// [64:80] 级切片）：v8 head cls 分支的级梯度分割。
func TestCatBackwardSlices(t *testing.T) {
	requireGPU(t)
	rng := rand.New(rand.NewSource(23))
	n := 1 * 80 * 84
	v := make([]float32, n)
	for i := range v {
		v[i] = float32(rng.NormFloat64())
	}
	gh, _ := gotorch.New(v, 1, 80, 84)
	for _, tc := range []struct {
		start, length int
	}{{0, 64}, {64, 16}, {80, 4}} {
		slice, err := gh.Narrow(2, tc.start, tc.length)
		if err != nil {
			t.Fatal(err)
		}
		// host clone reference
		refImpl := slice.CloneImpl()
		ref := refImpl.Data[refImpl.Offset : refImpl.Offset+refImpl.Numel]
		// device path: resident whole + narrow + CloneImpl
		gr, err := Resident(gh)
		if err != nil {
			t.Fatal(err)
		}
		sliceD, err := gr.Narrow(2, tc.start, tc.length)
		if err != nil {
			t.Fatal(err)
		}
		cloneD := sliceD.CloneImpl()
		f, err := Fetch(&gotorch.Tensor[float32]{Impl: cloneD})
		if err != nil {
			t.Fatal(err)
		}
		rd := ref
		fd := f.Data()
		if len(rd) != len(fd) {
			t.Fatalf("slice %d: len %d vs %d", tc.start, len(rd), len(fd))
		}
		maxA := 0.0
		at := -1
		for i := range rd {
			d := math.Abs(float64(rd[i] - fd[i]))
			if d > maxA {
				maxA, at = d, i
			}
		}
		fmt.Printf("  slice[%d:%d]: maxabs %.3g at %d\n", tc.start, tc.start+tc.length, maxA, at)
		if maxA != 0 {
			t.Fatalf("slice [%d:%d] gather mismatch %.3g at %d", tc.start, tc.start+tc.length, maxA, at)
		}
	}
}
