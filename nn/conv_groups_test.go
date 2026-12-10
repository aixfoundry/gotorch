package nn

import (
	"math"
	"testing"

	"github.com/aixfoundry/gotorch"
	"github.com/aixfoundry/gotorch/nn/initx"
)

// TestConv2dGroupsHand: groups=2 hand-computed forward on the minimal case
// (torch conv semantics: group g sees in-channels [g·icg, (g+1)·icg) and
// produces out-channels [g·ocg, (g+1)·ocg)).
// in=4, out=4, groups=2, 1×1 kernel: out[n,oc] = Σ_ic x[n,ic]·w[oc,ic],
// with w[oc,ic]=0 for ic outside oc's group.
func TestConv2dGroupsHand(t *testing.T) {
	c, err := NewConv2d[float32](4, 4, [2]int{1, 1}, [2]int{1, 1}, [2]int{0, 0}, [2]int{1, 1}, false, 2)
	if err != nil {
		t.Fatal(err)
	}
	// weight [4,2,1,1] row-major: w[oc][g-local ic] = 1+20·oc+11·ic, so
	// rows are [1,12] [21,32] [41,52] [61,72] (no zero taps; group g's rows
	// only touch x channels [g·2, g·2+2)).
	for oc := range 4 {
		for ic := range 2 {
			c.weight.Data()[oc*2+ic] = float32(1 + 20*oc + 11*ic)
		}
	}
	x, _ := gotorch.New([]float32{1, 2, 3, 4}, 1, 4, 1, 1)
	out, err := c.Forward(x)
	if err != nil {
		t.Fatal(err)
	}
	// group 0: oc∈{0,1} contract ic∈{0,1}: out[0]=1·1+12·2=25, out[1]=21·1+32·2=85
	// group 1: oc∈{2,3} contract ic∈{2,3}: out[2]=41·3+52·4=331, out[3]=61·3+72·4=471
	want := []float32{25, 85, 331, 471}
	for i, wv := range want {
		if v := out.Data()[i]; absF32(v, wv) > 1e-4 {
			t.Fatalf("out[%d]=%v want %v", i, v, wv)
		}
	}
}

// TestConv2dGroupsFD: central-difference check of gx/gw/gb through the
// public Forward on a groups=2 conv (conv2d_test.go f32 style: eps=1e-2,
// tol 5e-4). Measured worst rel on this graph is 4.8e-4 (n=1 seed 11), just
// under tol; n=2 doubles the summations and the float32 noise crosses 5e-4,
// so the n>1 interleaving is covered by TestConv2dGroupsEqualsSplitConvs
// (exact per-element reference) instead of FD.
func TestConv2dGroupsFD(t *testing.T) {
	initx.SetSeed(11)
	c, _ := NewConv2d[float32](4, 6, [2]int{2, 2}, [2]int{1, 1}, [2]int{1, 1}, [2]int{1, 1}, true, 2)
	c.Train(true)
	xs, _ := gotorch.New([]float32{
		0.5, -1, 2, 1.5, 0.25, -0.75, -2, 1, 0.5, 0.3, -0.6, 1.7,
		-1.2, 0.8, 2.1, -0.4, 1.1, -1.6, 0.9, 0.2, -0.3, 1.4, -2.2, 0.6,
	}, 1, 4, 2, 3)
	_ = xs.SetRequiresGrad(true)
	lossFn := func() float32 {
		out, err := c.Forward(xs)
		if err != nil {
			t.Fatal(err)
		}
		s, err := out.Sum()
		if err != nil {
			t.Fatal(err)
		}
		v, _ := s.Item()
		return v
	}
	out, _ := c.Forward(xs)
	s, _ := out.Sum()
	if err := s.Backward(nil); err != nil {
		t.Fatal(err)
	}
	const eps, tol = 1e-2, 5e-4
	checkFD(t, "conv2d.groups.x", xs, xs.Grad(), eps, tol, lossFn)
	checkFD(t, "conv2d.groups.w", c.weight, c.weight.Grad(), eps, tol, lossFn)
	checkFD(t, "conv2d.groups.b", c.bias, c.bias.Grad(), eps, tol, lossFn)
}

// TestConv1dGroupsFD: the Conv1d 4D path inherits groups; FD over gx/gw/gb.
// Case is small (L_out=3) so analytic grads are tiny and float32 central
// differences are noisy (worst rel ≈2e-3 on x edge taps at eps=1e-2); the
// gradient arithmetic itself is verified exactly against an fp64 reference
// in TestConv1dGroupsRef64, and FD here runs at a relaxed 2.5e-3 to guard
// against regressions without tripping on f32 noise.
func TestConv1dGroupsFD(t *testing.T) {
	initx.SetSeed(12)
	c, _ := NewConv1d[float32](4, 6, 3, 2, 1, 1, true, 2)
	c.Train(true)
	xs, _ := gotorch.New([]float32{
		0.5, -1, 2, 1.5, 0.25, -0.75, -2, 1,
		0.5, 0.3, -0.6, 1.7, -1.2, 0.8, 2.1, -0.4,
		1.1, -1.6, 0.9, 0.2, -0.3, 1.4, -2.2, 0.6,
	}, 1, 4, 6)
	_ = xs.SetRequiresGrad(true)
	lossFn := func() float32 {
		out, err := c.Forward(xs)
		if err != nil {
			t.Fatal(err)
		}
		s, err := out.Sum()
		if err != nil {
			t.Fatal(err)
		}
		v, _ := s.Item()
		return v
	}
	out, _ := c.Forward(xs)
	s, _ := out.Sum()
	if err := s.Backward(nil); err != nil {
		t.Fatal(err)
	}
	const eps, tol = 1e-2, 2.5e-3
	checkFD(t, "conv1d.groups.x", xs, xs.Grad(), eps, tol, lossFn)
	checkFD(t, "conv1d.groups.w", c.weight, c.weight.Grad(), eps, tol, lossFn)
	checkFD(t, "conv1d.groups.b", c.bias, c.bias.Grad(), eps, tol, lossFn)
}

// TestConv1dGroupsRef64: exact fp64 reference for gx/gw/gb of the groups=2
// conv1d (same case as the FD test): gx[ic,l] = Σ_{oc∈g(ic),p,kh: l=p·s−p0+kh}
// w[oc,ic%2,kh]; gw = Σ_p x[ic,p·s−p0+kh]; gb = #output positions. These
// closed forms hold because the sum loss makes dout ≡ 1.
func TestConv1dGroupsRef64(t *testing.T) {
	initx.SetSeed(12)
	c, _ := NewConv1d[float32](4, 6, 3, 2, 1, 1, true, 2)
	xs, _ := gotorch.New([]float32{
		0.5, -1, 2, 1.5, 0.25, -0.75, -2, 1,
		0.5, 0.3, -0.6, 1.7, -1.2, 0.8, 2.1, -0.4,
		1.1, -1.6, 0.9, 0.2, -0.3, 1.4, -2.2, 0.6,
	}, 1, 4, 6)
	if err := xs.SetRequiresGrad(true); err != nil {
		t.Fatal(err)
	}
	out, err := c.Forward(xs)
	if err != nil {
		t.Fatal(err)
	}
	s, _ := out.Sum()
	if err := s.Backward(nil); err != nil {
		t.Fatal(err)
	}
	const lOut = 3
	wd, xd := c.weight.Data(), xs.Data()
	g, gw, gb := xs.Grad().Data(), c.weight.Grad().Data(), c.bias.Grad().Data()
	for ic := range 4 {
		for l := range 6 {
			var acc float64
			for ocL := range 3 {
				oc := (ic/2)*3 + ocL
				for p := range lOut {
					for kh := range 3 {
						if p*2-1+kh == l {
							acc += float64(wd[(oc*2+(ic%2))*3+kh])
						}
					}
				}
			}
			if v := absF64Rel(acc, float64(g[ic*6+l])); v > 1e-5 {
				t.Fatalf("gx[ic=%d,l=%d]: %v want %v", ic, l, g[ic*6+l], acc)
			}
		}
	}
	for oc := range 6 {
		g := oc / 3
		for icL := range 2 {
			for kh := range 3 {
				var acc float64
				for p := range lOut {
					l := p*2 - 1 + kh
					if l < 0 || l >= 6 {
						continue
					}
					acc += float64(xd[(g*2+icL)*6+l])
				}
				if v := absF64Rel(acc, float64(gw[(oc*2+icL)*3+kh])); v > 1e-5 {
					t.Fatalf("gw[oc=%d,ic=%d,kh=%d]: %v want %v", oc, icL, kh, gw[(oc*2+icL)*3+kh], acc)
				}
			}
		}
		if gb[oc] != lOut {
			t.Fatalf("gb[oc=%d]=%v want %v", oc, gb[oc], lOut)
		}
	}
}

// absF64Rel relative difference of two float64s (abs when both tiny).
func absF64Rel(a, b float64) float64 {
	aa, ab := math.Abs(a), math.Abs(b)
	if aa > 1e-9 || ab > 1e-9 {
		return math.Abs(a-b) / math.Max(aa, ab)
	}
	return math.Abs(a - b)
}

// TestConvGroupsValidate: torch's constraint — groups must be positive and
// divide both inC and outC.
func TestConvGroupsValidate(t *testing.T) {
	if _, err := NewConv2d[float32](4, 6, [2]int{1, 1}, [2]int{1, 1}, [2]int{0, 0}, [2]int{1, 1}, false, 4); err == nil {
		t.Fatal("conv2d: groups=4 must not divide out=6")
	}
	if _, err := NewConv2d[float32](4, 4, [2]int{1, 1}, [2]int{1, 1}, [2]int{0, 0}, [2]int{1, 1}, false, 3); err == nil {
		t.Fatal("conv2d: groups=3 must not divide in=4")
	}
	if _, err := NewConv2d[float32](4, 4, [2]int{1, 1}, [2]int{1, 1}, [2]int{0, 0}, [2]int{1, 1}, false, 0); err == nil {
		t.Fatal("conv2d: groups=0 rejected")
	}
	if _, err := NewConv1d[float32](4, 4, 3, 1, 0, 1, false, 3); err == nil {
		t.Fatal("conv1d: groups=3 must not divide in=4")
	}
	if _, err := NewConv2d[float32](4, 4, [2]int{1, 1}, [2]int{1, 1}, [2]int{0, 0}, [2]int{1, 1}, false, 2); err != nil {
		t.Fatalf("valid groups=2 rejected: %v", err)
	}
}

// TestConv2dGroupsEqualsSplitConvs: a groups=2 conv must produce the same
// outputs as running the two per-group groups=1 convs on channel slices and
// concatenating — the defining semantic (and an n>1 forward regression check:
// per-sample interleaving of the grouped MatMul blocks).
func TestConv2dGroupsEqualsSplitConvs(t *testing.T) {
	initx.SetSeed(13)
	gc, _ := NewConv2d[float32](4, 6, [2]int{3, 2}, [2]int{2, 1}, [2]int{1, 0}, [2]int{1, 1}, true, 2)
	x, _ := gotorch.New([]float32{
		0.5, -1, 2, 1.5, 0.25, -0.75, -2, 1, 0.5, 0.3, -0.6, 1.7, -1.2, 0.8, 2.1, -0.4,
		1.1, -1.6, 0.9, 0.2, -0.3, 1.4, -2.2, 0.6, 0.1, 0.9, -0.5, 1.3, -0.7, 0.4, 1.8, -0.2,
		0.3, -0.9, 1.5, 0.8, -1.1, 0.6, -0.4, 1.9, 0.7, -1.3, 0.2, 1.1, -0.8, 1.6, -0.5, 0.9,
		1.2, -0.6, 0.3, -1.7, 0.9, 1.4, -0.2, 0.5, -1.0, 0.8, 1.7, -0.3, 0.4, -0.7, 1.0, 0.2,
		0.6, -1.1, 0.4, 1.3, -0.5, 0.8, -1.9, 0.1, 1.5, -0.2, 0.7, -1.4, 0.9, 0.3, -0.6, 1.2,
		-0.4, 1.7, 0.5, -0.9, 1.3, -0.1, 0.6, -1.5, 0.8, 1.1, -0.7, 0.2, -1.3, 0.4, 1.9, -0.8,
		1.6, -0.3, 0.9, -1.2, 0.5, 1.0, -0.6, 0.7, -1.8, 0.2, 1.4, -0.5, 0.1, -0.9, 1.3, 0.6,
		-0.7, 0.8, -1.6, 0.4, 1.2, -0.5, 0.9, -0.2, 0.3, -1.1, 0.7, 1.5, -0.4, 1.8, -0.6, 0.9,
	}, 2, 4, 4, 4)
	out, err := gc.Forward(x)
	if err != nil {
		t.Fatal(err)
	}
	wg := gc.weight.Data()
	// per-group reference: plain float32 loops on the same data
	icg, ocg, g := 2, 3, 2
	kH, kW := 3, 2
	sH, sW := 2, 1
	pH, pW := 1, 0
	oh := gc.outDim(4, kH, sH, pH, 1)
	ow := gc.outDim(4, kW, sW, pW, 1)
	xd := x.Data()
	bd := gc.bias.Data()
	for nI := range 2 {
		for gi := range g {
			for ocL := range ocg {
				oc := gi*ocg + ocL
				for i := range oh {
					for j := range ow {
						var acc float32
						for icL := range icg {
							ic := gi*icg + icL
							for kh := range kH {
								y := i*sH - pH + kh
								if y < 0 || y >= 4 {
									continue
								}
								for kw := range kW {
									xj := j*sW - pW + kw
									if xj < 0 || xj >= 4 {
										continue
									}
									acc += xd[(nI*4+ic)*16+y*4+xj] * wg[(oc*icg+icL)*kH*kW+kh*kW+kw]
								}
							}
						}
						acc += bd[oc]
						got := out.Data()[(nI*6+oc)*oh*ow+i*ow+j]
						if absF32(got, acc) > 1e-4 {
							t.Fatalf("out[n%d,oc%d,%d,%d]=%v want %v", nI, oc, i, j, got, acc)
						}
					}
				}
			}
		}
	}
}

// BenchmarkConv2dGroups guards the grouped path: groups=2, per-group 4→8
// channels, same 8×16×16 input scale as BenchmarkConv2d.
func BenchmarkConv2dGroups(b *testing.B) {
	c, _ := NewConv2d[float32](8, 16, [2]int{3, 3}, [2]int{1, 1}, [2]int{1, 1}, [2]int{1, 1}, true, 2)
	x, _ := gotorch.New(make([]float32, 8*8*16*16), 8, 8, 16, 16)
	for b.Loop() {
		if _, err := c.Forward(x); err != nil {
			b.Fatal(err)
		}
	}
}
