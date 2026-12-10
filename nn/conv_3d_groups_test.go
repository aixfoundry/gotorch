package nn

import (
	"testing"

	"github.com/aixfoundry/gotorch"
	"github.com/aixfoundry/gotorch/nn/initx"
)

// TestConv3dGroupsPinned: torch 2.12.1 pins for Conv3d groups=2 and groups=3
// (Conv3d 6→12 k3 s1 p1 bias on x [2,6,4,5,5]; forward + sum-loss autograd
// gx/gw/gb). Source: /home/pana/.local/share/gotorch-pylibs/gotorch-py3,
// torch.float64, seed 42 (see conv3d_groups_pins_test.go header).
func TestConv3dGroupsPinned(t *testing.T) {
	for _, tc := range []struct {
		groups                int
		w, b, out, gx, gw, gb []float32
	}{
		{2, PG2W, PG2B, PG2Out, PG2GX, PG2GW, PG2GB},
		{3, PG3W, PG3B, PG3Out, PG3GX, PG3GW, PG3GB},
	} {
		c, err := NewConv3d[float32](6, 12, [3]int{3, 3, 3}, [3]int{1, 1, 1}, [3]int{1, 1, 1}, [3]int{1, 1, 1}, true, tc.groups)
		if err != nil {
			t.Fatal(err)
		}
		copyPins(t, c.weight, tc.w) // torch pin already in [oc,icg,kD,kH,kW] order
		copyPins(t, c.bias, tc.b)
		x := pinTensor(t, PGX, 2, 6, 4, 5, 5)
		out, err := c.Forward(x)
		if err != nil {
			t.Fatal(err)
		}
		if !equalShape(out.Shape(), []int{2, 12, 4, 5, 5}) {
			t.Fatalf("g%d shape %v", tc.groups, out.Shape())
		}
		checkPinned(t, nameG(tc.groups, "out"), out.Data(), tc.out)
		s, _ := out.Sum()
		if err := s.Backward(nil); err != nil {
			t.Fatal(err)
		}
		checkPinned(t, nameG(tc.groups, "gx"), x.Grad().Data(), tc.gx)
		checkPinned(t, nameG(tc.groups, "gw"), c.weight.Grad().Data(), tc.gw)
		checkPinned(t, nameG(tc.groups, "gb"), c.bias.Grad().Data(), tc.gb)
	}
}

func nameG(groups int, suffix string) string {
	return "g" + string(rune('0'+groups)) + "." + suffix
}

// TestConv3dGroupsIndependent: group outputs depend only on their own input
// channels (torch grouped-conv semantics; hand assertion, no pin needed).
func TestConv3dGroupsIndependent(t *testing.T) {
	c, _ := NewConv3d[float32](4, 6, [3]int{1, 1, 1}, [3]int{1, 1, 1}, [3]int{0, 0, 0}, [3]int{1, 1, 1}, false, 2)
	for oc := range 6 {
		for ic := range 2 {
			c.weight.Data()[oc*2+ic] = 1 // every tap weight 1
		}
	}
	x0, _ := gotorch.New(make([]float32, 4), 1, 4, 1, 1, 1)
	out0, err := c.Forward(x0)
	if err != nil {
		t.Fatal(err)
	}
	// perturb input channel 0 (group 0 only)
	x1, _ := gotorch.New([]float32{5, 0, 0, 0}, 1, 4, 1, 1, 1)
	out1, err := c.Forward(x1)
	if err != nil {
		t.Fatal(err)
	}
	// group 0 outputs (oc 0..2) shift by 5; group 1 (oc 3..5) unchanged
	for oc := range 6 {
		want := out0.Data()[oc]
		if oc < 3 {
			want += 5
		}
		if v := absF32(out1.Data()[oc], want); v > 1e-5 {
			t.Fatalf("out[oc=%d]=%v want %v (group independence broken)", oc, out1.Data()[oc], want)
		}
	}
}

// TestConv3dGroupsEqualsSplitConvs: a groups=2 conv3d on a 1³ input equals
// the naive per-group float32 loops (defining semantic; the GEMM fast path
// on larger volumes is covered by the torch pins).
func TestConv3dGroupsEqualsSplitConvs(t *testing.T) {
	initx.SetSeed(5)
	gc, _ := NewConv3d[float32](4, 6, [3]int{2, 2, 2}, [3]int{1, 1, 1}, [3]int{0, 0, 0}, [3]int{1, 1, 1}, true, 2)
	x, _ := gotorch.New([]float32{
		0.5, -1, 2, 1.5, 0.25, -0.75, -2, 1, 0.5, 0.3, -0.6, 1.7, -1.2, 0.8, 2.1, -0.4,
		1.1, -1.6, 0.9, 0.2, -0.3, 1.4, -2.2, 0.6, 0.7, 1.3, -0.5, 0.9, -1.8, 0.4, 1.6, -0.2,
	}, 1, 4, 2, 2, 2)
	out, err := gc.Forward(x)
	if err != nil {
		t.Fatal(err)
	}
	if !equalShape(out.Shape(), []int{1, 6, 1, 1, 1}) {
		t.Fatalf("shape %v", out.Shape())
	}
	icg, ocg := 2, 3
	xd, wd, bd := x.Data(), gc.weight.Data(), gc.bias.Data()
	for oc := range 6 {
		gi := oc / ocg
		var acc float32
		for icL := range icg {
			ic := gi*icg + icL
			for tap := range 8 {
				acc += xd[ic*8+tap] * wd[(oc*icg+icL)*8+tap]
			}
		}
		acc += bd[oc]
		if v := absF32(out.Data()[oc], acc); v > 1e-4 {
			t.Fatalf("out[oc=%d]=%v want %v", oc, out.Data()[oc], acc)
		}
	}
}

// TestConv3dGroupsErrors: groups must divide inC and outC (torch constraint).
func TestConv3dGroupsErrors(t *testing.T) {
	if _, err := NewConv3d[float32](6, 8, [3]int{2, 2, 2}, [3]int{1, 1, 1}, [3]int{0, 0, 0}, [3]int{1, 1, 1}, false, 4); err == nil {
		t.Fatal("conv3d: groups=4 must not divide in=6")
	}
	if _, err := NewConv3d[float32](6, 9, [3]int{2, 2, 2}, [3]int{1, 1, 1}, [3]int{0, 0, 0}, [3]int{1, 1, 1}, false, 4); err == nil {
		t.Fatal("conv3d: groups=4 must not divide out=9")
	}
	if _, err := NewConv3d[float32](6, 8, [3]int{2, 2, 2}, [3]int{1, 1, 1}, [3]int{0, 0, 0}, [3]int{1, 1, 1}, false, 0); err == nil {
		t.Fatal("conv3d: groups=0 rejected")
	}
	if _, err := NewConvTranspose3d[float32](6, 8, [3]int{2, 2, 2}, [3]int{1, 1, 1}, [3]int{0, 0, 0}, [3]int{1, 1, 1}, [3]int{0, 0, 0}, false, 4); err == nil {
		t.Fatal("convT3d: groups=4 must not divide in=6")
	}
	if _, err := NewConvTranspose3d[float32](6, 9, [3]int{2, 2, 2}, [3]int{1, 1, 1}, [3]int{0, 0, 0}, [3]int{1, 1, 1}, [3]int{0, 0, 0}, false, 4); err == nil {
		t.Fatal("convT3d: groups=4 must not divide out=9")
	}
}

// runConvT3dPin runs one ConvTranspose3d pin case (forward + gx/gw/gb).
func runConvT3dPin(t *testing.T, name string, n, inC, outC, groups int, k, s, p, d, op [3]int, bias bool,
	wPin, bPin, xPin, outPin []float32, xShape, outShape []int, gxPin, gwPin, gbPin []float32) {
	t.Helper()
	c, err := NewConvTranspose3d[float32](inC, outC, k, s, p, d, op, bias, groups)
	if err != nil {
		t.Fatal(err)
	}
	copyPins(t, c.weight, wPin) // torch pin already in [ic,ocg,kD,kH,kW] order
	if bias {
		copyPins(t, c.bias, bPin)
	}
	x := pinTensor(t, xPin, xShape...)
	out, err := c.Forward(x)
	if err != nil {
		t.Fatal(err)
	}
	if !equalShape(out.Shape(), outShape) {
		t.Fatalf("%s shape %v want %v", name, out.Shape(), outShape)
	}
	checkPinned(t, name+".out", out.Data(), outPin)
	sv, _ := out.Sum()
	if err := sv.Backward(nil); err != nil {
		t.Fatal(err)
	}
	checkPinned(t, name+".gx", x.Grad().Data(), gxPin)
	checkPinned(t, name+".gw", c.weight.Grad().Data(), gwPin)
	if bias {
		checkPinned(t, name+".gb", c.bias.Grad().Data(), gbPin)
	}
}

// TestConvTranspose3dPinnedGEMM: torch 2.12.1 pins for the GEMM forward
// (groups 1 and 2, stride/padding/output_padding mixes, dilation (2,2,2)
// opened by the GEMM path, and a no-bias case).
func TestConvTranspose3dPinnedGEMM(t *testing.T) {
	t.Run("t1_g1_spad_mix", func(t *testing.T) {
		runConvT3dPin(t, "t1", 2, 4, 6, 1, [3]int{3, 3, 3}, [3]int{2, 1, 2}, [3]int{1, 0, 1}, [3]int{1, 1, 1}, [3]int{0, 0, 1}, true,
			PT1W, PT1B, PT1X, PT1Out, []int{2, 4, 3, 4, 4}, PT1Shape, PT1GX, PT1GW, PT1GB)
	})
	t.Run("t2_g2", func(t *testing.T) {
		runConvT3dPin(t, "t2", 2, 4, 6, 2, [3]int{3, 3, 3}, [3]int{1, 2, 1}, [3]int{1, 1, 0}, [3]int{1, 1, 1}, [3]int{0, 1, 0}, true,
			PT2W, PT2B, PT2X, PT2Out, []int{2, 4, 3, 3, 3}, PT2Shape, PT2GX, PT2GW, PT2GB)
	})
	t.Run("t3_dilation2", func(t *testing.T) {
		runConvT3dPin(t, "t3", 1, 3, 4, 1, [3]int{3, 3, 3}, [3]int{1, 1, 1}, [3]int{1, 1, 1}, [3]int{2, 2, 2}, [3]int{0, 0, 0}, true,
			PT3W, PT3B, PT3X, PT3Out, []int{1, 3, 4, 3, 3}, PT3Shape, PT3GX, PT3GW, PT3GB)
	})
	t.Run("t4_nobias", func(t *testing.T) {
		runConvT3dPin(t, "t4", 1, 2, 4, 1, [3]int{2, 2, 2}, [3]int{2, 2, 2}, [3]int{0, 0, 0}, [3]int{1, 1, 1}, [3]int{0, 0, 0}, false,
			PT4W, nil, PT4X, PT4Out, []int{1, 2, 2, 2, 2}, PT4Shape, PT4GX, PT4GW, nil)
	})
}

// TestConvTranspose3dGroupsEqualsSplit: groups=2 forward equals the naive
// group-local float32 loops (defining semantic).
func TestConvTranspose3dGroupsEqualsSplit(t *testing.T) {
	initx.SetSeed(6)
	gc, _ := NewConvTranspose3d[float32](4, 6, [3]int{2, 2, 2}, [3]int{1, 1, 1}, [3]int{0, 0, 0}, [3]int{1, 1, 1}, [3]int{0, 0, 0}, true, 2)
	x, _ := gotorch.New([]float32{
		0.5, -1, 2, 1.5, 0.25, -0.75, -2, 1, 0.5, 0.3, -0.6, 1.7,
		-1.2, 0.8, 2.1, -0.4, 1.1, -1.6, 0.9, 0.2, -0.3, 1.4, -2.2, 0.6,
		0.7, 1.3, -0.5, 0.9, -1.8, 0.4, 1.6, -0.2,
	}, 1, 4, 2, 2, 2)
	out, err := gc.Forward(x)
	if err != nil {
		t.Fatal(err)
	}
	if !equalShape(out.Shape(), []int{1, 6, 3, 3, 3}) {
		t.Fatalf("shape %v", out.Shape())
	}
	// naive group-local reference: out[oc] = Σ_{ic∈g(oc)} Σ_tap x[ic,pos]·W[ic,ocL,tap]
	xd, wd := x.Data(), gc.weight.Data()
	for oc := range 6 {
		gi, ocL := oc/3, oc%3
		for z := range 3 {
			for y := range 3 {
				for xx := range 3 {
					var acc float32
					for icL := range 2 {
						ic := gi*2 + icL
						for tap := range 8 {
							kd, kh, kw := tap/4, (tap/2)%2, tap%2
							iz, iy, ix := z-kd, y-kh, xx-kw
							if iz < 0 || iz >= 2 || iy < 0 || iy >= 2 || ix < 0 || ix >= 2 {
								continue
							}
							acc += xd[ic*8+iz*4+iy*2+ix] * wd[(ic*3+ocL)*8+tap]
						}
					}
					acc += gc.bias.Data()[oc]
					flat := oc*27 + z*9 + y*3 + xx
					if v := absF32(out.Data()[flat], acc); v > 1e-4 {
						t.Fatalf("out[oc=%d,%d,%d,%d]=%v want %v", oc, z, y, xx, out.Data()[flat], acc)
					}
				}
			}
		}
	}
}

// TestConvTranspose3dDilatedHand: dilation=2 stride=1 pad=0 k=2 on x
// [1,1,2,2,2]: out dim (2−1)·1 + 2·(2−1) + 1 = 4 per dim. Input cell i
// stamps W[tap] at output i+2·tap (verified against real torch): taps from
// input 0 land at out {0..1}+2·kd, from input 1 at {1..}+…, so per dim
// out[p] = W[min(p,1)] — input 1's kd=0 tap and input 0's kd=1 tap overlap
// on out[1] and sum.
func TestConvTranspose3dDilatedHand(t *testing.T) {
	c, _ := NewConvTranspose3d[float32](1, 1, [3]int{2, 2, 2}, [3]int{1, 1, 1}, [3]int{0, 0, 0}, [3]int{2, 2, 2}, [3]int{0, 0, 0}, false, 1)
	for i := range c.weight.Data() {
		c.weight.Data()[i] = float32(i + 1) // W[kd,kh,kw] = kd·4+kh·2+kw+1
	}
	x, _ := gotorch.New([]float32{1, 1, 1, 1, 1, 1, 1, 1}, 1, 1, 2, 2, 2)
	out, err := c.Forward(x)
	if err != nil {
		t.Fatal(err)
	}
	if !equalShape(out.Shape(), []int{1, 1, 4, 4, 4}) {
		t.Fatalf("shape %v", out.Shape())
	}
	for p := range 4 {
		for q := range 4 {
			for r := range 4 {
				flat := p*16 + q*4 + r
				// out[p] = W[p/2] per dim: tap kd=r/2, input i=r%2
				// (x≡1, so the input cell doesn't affect the value).
				want := float32((p/2)*4 + (q/2)*2 + r/2 + 1)
				if v := absF32(out.Data()[flat], want); v > 1e-5 {
					t.Fatalf("flat%d=%v want %v", flat, out.Data()[flat], want)
				}
			}
		}
	}
}

// BenchmarkConvTranspose3d guards the GEMM+col2im forward (2×8×8³ input,
// 16 out channels, k=3 s1 p1).
func BenchmarkConvTranspose3d(b *testing.B) {
	c, _ := NewConvTranspose3d[float32](8, 16, [3]int{3, 3, 3}, [3]int{1, 1, 1}, [3]int{1, 1, 1}, [3]int{1, 1, 1}, [3]int{0, 0, 0}, true, 1)
	x, _ := gotorch.New(make([]float32, 2*8*8*8*8), 2, 8, 8, 8, 8)
	for b.Loop() {
		if _, err := c.Forward(x); err != nil {
			b.Fatal(err)
		}
	}
}

// BenchmarkConv3dGroups guards the grouped conv3d path: groups=4, per-group
// 4→8 channels on a 4×16×8³ input.
func BenchmarkConv3dGroups(b *testing.B) {
	c, _ := NewConv3d[float32](16, 32, [3]int{3, 3, 3}, [3]int{1, 1, 1}, [3]int{1, 1, 1}, [3]int{1, 1, 1}, true, 4)
	x, _ := gotorch.New(make([]float32, 4*16*8*8*8), 4, 16, 8, 8, 8)
	for b.Loop() {
		if _, err := c.Forward(x); err != nil {
			b.Fatal(err)
		}
	}
}
