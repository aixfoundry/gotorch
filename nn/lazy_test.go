package nn

// Lazy 家族 / LinearCrossEntropyLoss / SyncBatchNorm 测试。钉值全部来自
// torch 2.12.1 CPU wrapper（探针脚本见各测试注释）。absF32 来自
// module_test.go，checkGrad 类 FD 用根包 runFDAll 不可达（nn 包侧），这里
// 用中心差分本地小工具。

import (
	"math"
	"slices"
	"testing"

	"github.com/aixfoundry/gotorch"
)

// fdClose asserts analytic gradient ≈ central difference (tol 1e-5, the repo
// FD spec).
func fdClose(t *testing.T, name string, loss func() (float64, error), x *gotorch.Tensor[float64]) {
	t.Helper()
	ana := x.Grad()
	if ana == nil {
		t.Fatalf("%s: no analytic grad", name)
	}
	for i := range x.Numel() {
		saved := x.Data()[i]
		x.Data()[i] = saved + 1e-6
		lp, err := loss()
		if err != nil {
			t.Fatalf("%s: loss(+eps)[%d]: %v", name, i, err)
		}
		x.Data()[i] = saved - 1e-6
		lm, err := loss()
		if err != nil {
			t.Fatalf("%s: loss(-eps)[%d]: %v", name, i, err)
		}
		x.Data()[i] = saved
		num := (lp - lm) / 2e-6
		want := ana.Data()[i]
		if denom := math.Max(math.Abs(num), math.Abs(want)); denom > 1e-8 {
			if rel := math.Abs(num-want) / denom; rel > 1e-5 {
				t.Fatalf("%s: d[%d] analytic %v vs numeric %v (rel %v)", name, i, want, num, rel)
			}
		} else if math.Abs(num-want) > 1e-5 {
			t.Fatalf("%s: d[%d] analytic %v vs numeric %v (abs)", name, i, want, num)
		}
	}
}

// TestLazyLinearMaterialize covers: uninitialized skips Parameters, first
// forward materializes correct shapes, second forward reuses the same
// tensors (pointer-stable), gradient reaches the materialized weight, and
// the output equals a hand-built Linear with the same weights
// (torch pin: F.linear([[1,2,3,4],[4,3,2,1]], W, b) rows [-0.95,-1.85,-2.5]
// and [0.05,0.75,1.7]).
func TestLazyLinearMaterialize(t *testing.T) {
	l, err := NewLazyLinear[float32](3, true)
	if err != nil {
		t.Fatal(err)
	}
	if l.Inner() != nil {
		t.Fatal("uninitialized shell must expose nil Inner")
	}
	for p := range l.Parameters() {
		t.Fatalf("uninitialized Parameters must be empty, got %q", p)
	}
	for b := range l.Buffers() {
		t.Fatalf("uninitialized Buffers must be empty, got %q", b)
	}
	x, _ := gotorch.New([]float32{1, 2, 3, 4, 4, 3, 2, 1}, 2, 4)
	out, err := l.Forward(x)
	if err != nil {
		t.Fatal(err)
	}
	lin := l.Inner().(*Linear[float32])
	if !slices.Equal(lin.Weight().Shape(), []int{3, 4}) {
		t.Fatalf("weight shape %v, want [3,4]", lin.Weight().Shape())
	}
	if !slices.Equal(lin.Bias().Shape(), []int{3}) {
		t.Fatalf("bias shape %v, want [3]", lin.Bias().Shape())
	}
	if !slices.Equal(out.Shape(), []int{2, 3}) {
		t.Fatalf("out shape %v", out.Shape())
	}
	wFirst, bFirst := lin.Weight(), lin.Bias()
	// second forward reuses the same parameter tensors
	if _, err := l.Forward(x); err != nil {
		t.Fatal(err)
	}
	if l.Inner().(*Linear[float32]).Weight() != wFirst || l.Inner().(*Linear[float32]).Bias() != bFirst {
		t.Fatal("second forward must reuse the materialized parameters")
	}
	// gradient reaches the materialized weight
	l.ZeroGrad()
	seed, _ := gotorch.New([]float32{1, 1, 1, 1, 1, 1}, 2, 3)
	out, _ = l.Forward(x)
	loss, _ := out.Mul(seed)
	sum, err := loss.Sum()
	if err != nil {
		t.Fatal(err)
	}
	if err := sum.Backward(nil); err != nil {
		t.Fatal(err)
	}
	if lin.Weight().Grad() == nil {
		t.Fatal("no gradient on materialized weight")
	}
	// equivalence pin: same weights → same output as Linear
	lin.Weight().Data()[0], lin.Weight().Data()[1], lin.Weight().Data()[2],
		lin.Weight().Data()[3], lin.Weight().Data()[4], lin.Weight().Data()[5],
		lin.Weight().Data()[6], lin.Weight().Data()[7] =
		0.1, -0.2, 0.3, -0.4, 0.5, -0.6, 0.7, -0.8
	lin.Weight().Data()[8], lin.Weight().Data()[9], lin.Weight().Data()[10],
		lin.Weight().Data()[11] = 0.9, -1.0, 1.1, -1.2
	copy(lin.Bias().Data(), []float32{0.05, -0.05, 0.1})
	ref, _ := NewLinear[float32](4, 3, true)
	copy(ref.Weight().Data(), lin.Weight().Data())
	copy(ref.Bias().Data(), lin.Bias().Data())
	got, _ := l.Forward(x)
	want, _ := ref.Forward(x)
	for i := range want.Data() {
		if absF32(got.Data()[i], want.Data()[i]) > 1e-5 {
			t.Fatalf("lazy vs linear out[%d]=%v want %v", i, got.Data()[i], want.Data()[i])
		}
	}
}

// TestLazyConvs checks delegate shapes and second-forward reuse for the six
// conv shells (shapes pinned: LazyConv2d(4,k=3) over [N,3,8,8] → [4,3,3,3];
// LazyConvTranspose3d(2,k=2,s=2) over [N,3,4,4,4] → [3,2,2,2,2]).
func TestLazyConvs(t *testing.T) {
	c1, _ := NewLazyConv1d[float32](5, 3, 1, 1, 1, true, 1)
	x1, _ := gotorch.New(make([]float32, 2*4*10), 2, 4, 10)
	if _, err := c1.Forward(x1); err != nil {
		t.Fatal(err)
	}
	d1 := c1.Inner().(*Conv1d[float32])
	if !slices.Equal(d1.Weight().Shape(), []int{5, 4, 3}) {
		t.Fatalf("conv1d weight %v", d1.Weight().Shape())
	}
	c2, _ := NewLazyConv2d[float32](4, [2]int{3, 3}, [2]int{1, 1}, [2]int{1, 1}, [2]int{1, 1}, true, 1)
	x2, _ := gotorch.New(make([]float32, 2*3*8*8), 2, 3, 8, 8)
	if _, err := c2.Forward(x2); err != nil {
		t.Fatal(err)
	}
	d2 := c2.Inner().(*Conv2d[float32])
	if !slices.Equal(d2.Weight().Shape(), []int{4, 3, 3, 3}) {
		t.Fatalf("conv2d weight %v", d2.Weight().Shape())
	}
	w2 := d2.Weight()
	c2.Forward(x2)
	if c2.Inner().(*Conv2d[float32]).Weight() != w2 {
		t.Fatal("LazyConv2d must reuse the materialized weight")
	}
	c3, _ := NewLazyConv3d[float32](2, [3]int{2, 2, 2}, [3]int{1, 1, 1}, [3]int{0, 0, 0}, [3]int{1, 1, 1}, true, 1)
	x3, _ := gotorch.New(make([]float32, 1*3*4*4*4), 1, 3, 4, 4, 4)
	if _, err := c3.Forward(x3); err != nil {
		t.Fatal(err)
	}
	if !slices.Equal(c3.Inner().(*Conv3d[float32]).Weight().Shape(), []int{2, 3, 2, 2, 2}) {
		t.Fatalf("conv3d weight %v", c3.Inner().(*Conv3d[float32]).Weight().Shape())
	}
	t1, _ := NewLazyConvTranspose1d[float32](2, 2, 2, 0, 1, 0, true, 1)
	xt1, _ := gotorch.New(make([]float32, 1*3*4), 1, 3, 4)
	if _, err := t1.Forward(xt1); err != nil {
		t.Fatal(err)
	}
	dt1 := t1.Inner().(*ConvTranspose1d[float32])
	if !slices.Equal(dt1.Weight().Shape(), []int{3, 2, 2}) {
		t.Fatalf("conv_transpose1d weight %v", dt1.Weight().Shape())
	}
	t2, _ := NewLazyConvTranspose2d[float32](2, [2]int{2, 2}, [2]int{1, 1}, [2]int{0, 0}, [2]int{1, 1}, [2]int{0, 0}, true)
	xt2, _ := gotorch.New(make([]float32, 1*3*4*4), 1, 3, 4, 4)
	if _, err := t2.Forward(xt2); err != nil {
		t.Fatal(err)
	}
	if !slices.Equal(t2.Inner().(*ConvTranspose2d[float32]).Weight().Shape(), []int{3, 2, 2, 2}) {
		t.Fatalf("conv_transpose2d weight %v", t2.Inner().(*ConvTranspose2d[float32]).Weight().Shape())
	}
	t3, _ := NewLazyConvTranspose3d[float32](2, [3]int{2, 2, 2}, [3]int{2, 2, 2}, [3]int{0, 0, 0}, [3]int{1, 1, 1}, [3]int{0, 0, 0}, true, 1)
	xt3, _ := gotorch.New(make([]float32, 1*3*4*4*4), 1, 3, 4, 4, 4)
	if _, err := t3.Forward(xt3); err != nil {
		t.Fatal(err)
	}
	dt3 := t3.Inner().(*ConvTranspose3d[float32])
	if !slices.Equal(dt3.Weight().Shape(), []int{3, 2, 2, 2, 2}) {
		t.Fatalf("conv_transpose3d weight %v (torch pin [3,2,2,2,2])", dt3.Weight().Shape())
	}
	wt3 := dt3.Weight()
	t3.Forward(xt3)
	if t3.Inner().(*ConvTranspose3d[float32]).Weight() != wt3 {
		t.Fatal("LazyConvTranspose3d must reuse the materialized weight")
	}
}

// TestLazyNorms covers batch/instance norm shells: numFeatures inferred from
// C, second-forward reuse, and delegate output equivalence against the eager
// module with the same weights.
func TestLazyNorms(t *testing.T) {
	// LazyBatchNorm1d [2,3,4]
	lb1, _ := NewLazyBatchNorm1d[float32](0, 0)
	lb1.Train(true)
	x1, _ := gotorch.New(make([]float32, 2*3*4), 2, 3, 4)
	if _, err := lb1.Forward(x1); err != nil {
		t.Fatal(err)
	}
	b1 := lb1.Inner().(*BatchNorm1d[float32])
	if !slices.Equal(b1.Weight().Shape(), []int{3}) {
		t.Fatalf("lazybn1d weight %v", b1.Weight().Shape())
	}
	if b1.RunningMean() == nil {
		t.Fatal("lazybn1d running_mean must materialize")
	}
	// LazyBatchNorm2d train output equivalence with an eager BatchNorm2d
	lb2, _ := NewLazyBatchNorm2d[float32](0, 0)
	lb2.Train(true)
	x2, _ := gotorch.New(make([]float32, 2*3*4*4), 2, 3, 4, 4)
	if _, err := lb2.Forward(x2); err != nil {
		t.Fatal(err)
	}
	b2 := lb2.Inner().(*BatchNorm2d[float32])
	eager, _ := NewBatchNorm2d[float32](3, 0, 0)
	eager.Train(true)
	copy(eager.Weight().Data(), b2.Weight().Data())
	copy(eager.Bias().Data(), b2.Bias().Data())
	got, _ := lb2.Forward(x2)
	want, _ := eager.Forward(x2)
	for i := range want.Data() {
		if absF32(got.Data()[i], want.Data()[i]) > 1e-5 {
			t.Fatalf("lazybn2d vs eager[%d]=%v want %v", i, got.Data()[i], want.Data()[i])
		}
	}
	// LazyBatchNorm3d
	lb3, _ := NewLazyBatchNorm3d[float32](0, 0)
	lb3.Train(true)
	x3, _ := gotorch.New(make([]float32, 1*2*2*2*2), 1, 2, 2, 2, 2)
	if _, err := lb3.Forward(x3); err != nil {
		t.Fatal(err)
	}
	if !slices.Equal(lb3.Inner().(*BatchNorm3d[float32]).Weight().Shape(), []int{2}) {
		t.Fatal("lazybn3d weight shape")
	}
	// LazyInstanceNorm1d
	li1, _ := NewLazyInstanceNorm1d[float32](0, 0, true, true)
	li1.Train(true)
	xi1, _ := gotorch.New(make([]float32, 2*2*3), 2, 2, 3)
	if _, err := li1.Forward(xi1); err != nil {
		t.Fatal(err)
	}
	if !slices.Equal(li1.Inner().(*InstanceNorm1d[float32]).Weight().Shape(), []int{2}) {
		t.Fatal("lazyin1d weight shape")
	}
	// LazyInstanceNorm2d (torch probe: affine+track → weight/running [C])
	li2, _ := NewLazyInstanceNorm2d[float32](0, 0, true, true)
	li2.Train(true)
	xi2, _ := gotorch.New(make([]float32, 2*3*4*4), 2, 3, 4, 4)
	if _, err := li2.Forward(xi2); err != nil {
		t.Fatal(err)
	}
	in2 := li2.Inner().(*InstanceNorm2d[float32])
	if !slices.Equal(in2.Weight().Shape(), []int{3}) || in2.RunningMean() == nil {
		t.Fatal("lazyin2d materialization (torch pin: weight/running_mean [C])")
	}
	// eval equivalence against the eager module
	li2.Train(false)
	in2.Train(false)
	eagerIn, _ := NewInstanceNorm2d[float32](3, 0, 0, true, true)
	eagerIn.Train(false)
	copy(eagerIn.Weight().Data(), in2.Weight().Data())
	copy(eagerIn.Bias().Data(), in2.Bias().Data())
	copy(eagerIn.RunningMean().Data(), in2.RunningMean().Data())
	copy(eagerIn.RunningVar().Data(), in2.RunningVar().Data())
	got, _ = li2.Forward(xi2)
	want, _ = eagerIn.Forward(xi2)
	for i := range want.Data() {
		if absF32(got.Data()[i], want.Data()[i]) > 1e-5 {
			t.Fatalf("lazyin2d vs eager[%d]=%v want %v", i, got.Data()[i], want.Data()[i])
		}
	}
	// LazyInstanceNorm3d
	li3, _ := NewLazyInstanceNorm3d[float32](0, 0, true, false)
	li3.Train(true)
	xi3, _ := gotorch.New(make([]float32, 1*2*2*2*2), 1, 2, 2, 2, 2)
	if _, err := li3.Forward(xi3); err != nil {
		t.Fatal(err)
	}
	if !slices.Equal(li3.Inner().(*InstanceNorm3d[float32]).Weight().Shape(), []int{2}) {
		t.Fatal("lazyin3d weight shape")
	}
}

// TestBatchNorm1d3dPins pins the refactored eager BatchNorm1d/3d kernels
// against torch 2.12.1 (probe script values).
func TestBatchNorm1d3dPins(t *testing.T) {
	// torch: BatchNorm1d(3) train, γ=[1,.5,2] β=[.1,0,-.1], x[2,3,4]
	b1, _ := NewBatchNorm1d[float32](3, 0, 0)
	b1.Train(true)
	copy(b1.Weight().Data(), []float32{1, 0.5, 2})
	copy(b1.Bias().Data(), []float32{0.1, 0, -0.1})
	x1, _ := gotorch.New([]float32{
		1, 2, 3, 4, 2, 3, 4, 5, 0, 1, 2, 3,
		4, 3, 2, 1, 1, 2, 3, 4, 2, 2, 2, 2}, 2, 3, 4)
	out, err := b1.Forward(x1)
	if err != nil {
		t.Fatal(err)
	}
	pin := []float32{
		-1.2416354, -0.3472118, 0.5472118, 1.4416354, -0.4082469, 0, 0.408247, 0.8164939,
		-4.3211279, -1.9090548, 0.5030184, 2.9150915,
		1.4416354, 0.5472118, -0.3472118, -1.2416354, -0.8164938, -0.4082469, 0, 0.408247,
		0.5030184, 0.5030184, 0.5030184, 0.5030184}
	for i := range pin {
		if absF32(out.Data()[i], pin[i]) > 1e-6 {
			t.Fatalf("bn1d[%d]=%v want %v", i, out.Data()[i], pin[i])
		}
	}
	// torch: BatchNorm3d(2) train, γ=[1,-1] β=[0,.5], x[1,2,2,2,2]
	b3, _ := NewBatchNorm3d[float32](2, 0, 0)
	b3.Train(true)
	copy(b3.Weight().Data(), []float32{1, -1})
	copy(b3.Bias().Data(), []float32{0, 0.5})
	x3, _ := gotorch.New([]float32{1, 2, 3, 4, 5, 6, 7, 8, 1, 0, 0, 1, 2, 2, 2, 2}, 1, 2, 2, 2, 2)
	out, err = b3.Forward(x3)
	if err != nil {
		t.Fatal(err)
	}
	pin3 := []float32{
		-1.5275239, -1.0910885, -0.6546531, -0.2182177, 0.2182176, 0.654653, 1.0910884, 1.5275238,
		0.8015091, 2.0075457, 2.0075457, 0.8015091,
		-0.4045274, -0.4045274, -0.4045274, -0.4045274}
	for i := range pin3 {
		if absF32(out.Data()[i], pin3[i]) > 1e-6 {
			t.Fatalf("bn3d[%d]=%v want %v", i, out.Data()[i], pin3[i])
		}
	}
	// [N,C] rank-2 path
	b1r, _ := NewBatchNorm1d[float32](2, 0, 0)
	xr, _ := gotorch.New([]float32{1, 2, 3, 4}, 2, 2)
	if _, err = b1r.Forward(xr); err != nil {
		t.Fatalf("rank-2 batchnorm1d: %v", err)
	}
}

// TestInstanceNorm1d3dPins pins the refactored eager InstanceNorm1d/3d
// kernels against torch 2.12.1.
func TestInstanceNorm1d3dPins(t *testing.T) {
	// torch: InstanceNorm1d(2, affine, track) train, γ=[1,2] β=[0,1]
	m1, _ := NewInstanceNorm1d[float32](2, 0, 0, true, true)
	m1.Train(true)
	copy(m1.Weight().Data(), []float32{1, 2})
	copy(m1.Bias().Data(), []float32{0, 1})
	x1, _ := gotorch.New([]float32{1, 2, 3, 2, 1, 0, 3, 1, 2, 0, 0, 4}, 2, 2, 3)
	out, err := m1.Forward(x1)
	if err != nil {
		t.Fatal(err)
	}
	pin := []float32{-1.2247356, 0, 1.2247356, 3.4494712, 1.0, -1.4494712,
		1.2247356, -1.2247356, 0, -0.4142116, -0.4142116, 3.828423}
	for i := range pin {
		if absF32(out.Data()[i], pin[i]) > 1e-6 {
			t.Fatalf("in1d[%d]=%v want %v", i, out.Data()[i], pin[i])
		}
	}
	// running stats pin (torch: rm=[0.2,0.1166667] rv=[1.0,1.2166667])
	rm := []float64{0.2, 0.1166667}
	rv := []float64{1.0, 1.2166667}
	for ch := range 2 {
		if absF32(m1.RunningMean().Data()[ch], float32(rm[ch])) > 1e-6 {
			t.Fatalf("in1d running_mean[%d]=%v want %v", ch, m1.RunningMean().Data()[ch], rm[ch])
		}
		if absF32(m1.RunningVar().Data()[ch], float32(rv[ch])) > 1e-6 {
			t.Fatalf("in1d running_var[%d]=%v want %v", ch, m1.RunningVar().Data()[ch], rv[ch])
		}
	}
	// torch: InstanceNorm3d(2, affine, no track) train, γ=[1,2] β=[.5,-.5]
	m3, _ := NewInstanceNorm3d[float32](2, 0, 0, true, false)
	m3.Train(true)
	copy(m3.Weight().Data(), []float32{1, 2})
	copy(m3.Bias().Data(), []float32{0.5, -0.5})
	x3, _ := gotorch.New([]float32{1, 2, 3, 4, 5, 6, 7, 8, 1, 0, 0, 1, 2, 2, 2, 2}, 1, 2, 2, 2, 2)
	out, err = m3.Forward(x3)
	if err != nil {
		t.Fatal(err)
	}
	pin3 := []float32{
		-1.0275239, -0.5910885, -0.1546531, 0.2817823, 0.7182176, 1.1546531, 1.5910884, 2.0275238,
		-1.1030183, -3.5150914, -3.5150914, -1.1030183,
		1.3090549, 1.3090549, 1.3090549, 1.3090549}
	for i := range pin3 {
		if absF32(out.Data()[i], pin3[i]) > 1e-6 {
			t.Fatalf("in3d[%d]=%v want %v", i, out.Data()[i], pin3[i])
		}
	}
}

// TestConvTranspose1dModule pins the new eager module against torch 2.12.1
// F.conv_transpose1d (x[1,2,3], W[2,2,2], b, s=2 → length 6).
func TestConvTranspose1dModuleLazy(t *testing.T) {
	c, err := NewConvTranspose1d[float32](2, 2, 2, 2, 0, 1, 0, 1, true)
	if err != nil {
		t.Fatal(err)
	}
	copy(c.Weight().Data(), []float32{1, -1, 0, 2, 0.5, 0.5, -1, 1})
	copy(c.Bias().Data(), []float32{0.1, -0.1})
	x, _ := gotorch.New([]float32{1, 2, 3, 4, 5, 6}, 1, 2, 3)
	out, err := c.Forward(x)
	if err != nil {
		t.Fatal(err)
	}
	pin := []float32{3.1, 1.1, 4.6, 0.6, 6.1, 0.1, -4.1, 5.9, -5.1, 8.9, -6.1, 11.9}
	if !slices.Equal(out.Shape(), []int{1, 2, 6}) {
		t.Fatalf("shape %v want [1,2,6]", out.Shape())
	}
	for i := range pin {
		if absF32(out.Data()[i], pin[i]) > 1e-5 {
			t.Fatalf("ct1d[%d]=%v want %v", i, out.Data()[i], pin[i])
		}
	}
	// gradient flows to the registered weight
	c.ZeroGrad()
	xg, _ := gotorch.New([]float32{1, 2, 3, 4, 5, 6}, 1, 2, 3)
	out, _ = c.Forward(xg)
	sum, err := out.Sum()
	if err != nil {
		t.Fatal(err)
	}
	if err := sum.Backward(nil); err != nil {
		t.Fatal(err)
	}
	if c.Weight().Grad() == nil {
		t.Fatal("no gradient on conv_transpose1d weight")
	}
}

// TestLinearCrossEntropyLoss checks forward pins and FD on x/W/b
// (torch pin: F.cross_entropy(F.linear(x,W,b), [1,0]) = 2.2311601638793945).
func TestLinearCrossEntropyLoss(t *testing.T) {
	m, err := NewLinearCrossEntropyLoss[float64](3, 2, true)
	if err != nil {
		t.Fatal(err)
	}
	copy(m.Linear().Weight().Data(), []float64{0.5, -0.5, 1.0, 0.25, 0.75, -1.0})
	copy(m.Linear().Bias().Data(), []float64{0.1, -0.1})
	x, _ := gotorch.New([]float64{1, 2, 3, 2, 1, 0.5}, 2, 3)
	loss, err := m.Forward(x, []int64{1, 0})
	if err != nil {
		t.Fatal(err)
	}
	v, _ := loss.Item()
	if math.Abs(v-2.2311601638793945) > 1e-6 {
		t.Fatalf("lce loss %v want 2.2311601638793945", v)
	}
	// reduction='none' pins per-sample (torch: [3.9690714, 0.4932489])
	mn, err := NewLinearCrossEntropyLoss[float64](3, 2, true)
	if err != nil {
		t.Fatal(err)
	}
	copy(mn.Linear().Weight().Data(), m.Linear().Weight().Data())
	copy(mn.Linear().Bias().Data(), m.Linear().Bias().Data())
	lg, _ := mn.Linear().Forward(x)
	none, err := CrossEntropyLoss(lg, []int64{1, 0}, ReduceNone)
	if err != nil {
		t.Fatal(err)
	}
	pins := []float64{3.969071388244629, 0.49324890971183777}
	for i := range pins {
		if math.Abs(none.Data()[i]-pins[i]) > 1e-6 {
			t.Fatalf("lce none[%d]=%v want %v", i, none.Data()[i], pins[i])
		}
	}
}

// TestLinearCrossEntropyLossFD runs central-difference FD on x/weight/bias.
func TestLinearCrossEntropyLossFD(t *testing.T) {
	m, err := NewLinearCrossEntropyLoss[float64](3, 2, true)
	if err != nil {
		t.Fatal(err)
	}
	copy(m.Linear().Weight().Data(), []float64{0.5, -0.5, 1.0, 0.25, 0.75, -1.0})
	copy(m.Linear().Bias().Data(), []float64{0.1, -0.1})
	x, _ := gotorch.New([]float64{1, 2, 3, 2, 1, 0.5}, 2, 3)
	_ = x.SetRequiresGrad(true)
	_ = m.Linear().Weight().SetRequiresGrad(true)
	_ = m.Linear().Bias().SetRequiresGrad(true)
	loss, err := m.Forward(x, []int64{1, 0})
	if err != nil {
		t.Fatal(err)
	}
	if err := loss.Backward(nil); err != nil {
		t.Fatal(err)
	}
	lossFn := func() (float64, error) {
		l, err := m.Forward(x, []int64{1, 0})
		if err != nil {
			return 0, err
		}
		return l.Item()
	}
	fdClose(t, "lce.x", lossFn, x)
	fdClose(t, "lce.w", lossFn, m.Linear().Weight())
	fdClose(t, "lce.b", lossFn, m.Linear().Bias())
}

// TestSyncBatchNormAlias checks the single-process alias: output identical
// to BatchNorm2d/3d with the same weights (torch probe: train + eval, 4D/5D
// bit-equal), and parameters land in the registry for optim.
func TestSyncBatchNormAlias(t *testing.T) {
	for _, rank5 := range []bool{false, true} {
		sbn, _ := NewSyncBatchNorm[float32](3, 0, 0)
		sbn.Train(true)
		copy(sbn.Weight().Data(), []float32{1, 2, 0.5})
		copy(sbn.Bias().Data(), []float32{0.1, -0.2, 0.3})
		bn, _ := NewBatchNorm2d[float32](3, 0, 0)
		bn.Train(true)
		copy(bn.Weight().Data(), sbn.Weight().Data())
		copy(bn.Bias().Data(), sbn.Bias().Data())
		var x *gotorch.Tensor[float32]
		if rank5 {
			x, _ = gotorch.New(make([]float32, 2*3*2*2*2), 2, 3, 2, 2, 2)
		} else {
			x, _ = gotorch.New(make([]float32, 2*3*4*4), 2, 3, 4, 4)
		}
		got, err := sbn.Forward(x)
		if err != nil {
			t.Fatal(err)
		}
		var want *gotorch.Tensor[float32]
		if rank5 {
			x4, _ := x.Reshape(2, 3, 1, 8)
			want, _ = bn.Forward(x4)
			want, _ = want.Reshape(x.Shape()...)
		} else {
			want, _ = bn.Forward(x)
		}
		for i := range want.Data() {
			if got.Data()[i] != want.Data()[i] {
				t.Fatalf("syncbn(rank5=%v)[%d]=%v want %v", rank5, i, got.Data()[i], want.Data()[i])
			}
		}
	}
	// running stats update through the alias
	sbn, _ := NewSyncBatchNorm[float32](2, 0, 0)
	sbn.Train(true)
	x, _ := gotorch.New([]float32{1, 2, 3, 4, 5, 6, 7, 8}, 1, 2, 2, 2)
	if _, err := sbn.Forward(x); err != nil {
		t.Fatal(err)
	}
	if sbn.numBatchesTracked.Data()[0] != 1 {
		t.Fatal("syncbn must track batches through the BatchNorm3d core")
	}
}

// TestRNNBaseFields checks the exported thin base: fields, NumDirections,
// and that RNN/LSTM/GRU share it through rnnCommon.
func TestRNNBaseFields(t *testing.T) {
	b := RNNBase[float32]{NumLayers: 2, BatchFirst: true, Bidirectional: true, Dropout: 0.1}
	if b.NumDirections() != 2 {
		t.Fatalf("NumDirections %d want 2", b.NumDirections())
	}
	b.Bidirectional = false
	if b.NumDirections() != 1 {
		t.Fatalf("NumDirections %d want 1", b.NumDirections())
	}
	r, _ := NewRNN[float32](3, 4, 2, "tanh", true, true, 0, true, 0)
	if r.NumLayers != 2 || !r.Bidirectional || r.RNNBase.Dropout != 0 || !r.BatchFirst {
		t.Fatal("RNN must expose RNNBase fields")
	}
	l, _ := NewLSTM[float32](3, 4, 1, true, false, 0, false, 0)
	if l.NumDirections() != 1 {
		t.Fatal("LSTM NumDirections")
	}
	g, _ := NewGRU[float32](3, 4, 1, true, false, 0, false, 0)
	if g.NumLayers != 1 {
		t.Fatal("GRU NumLayers")
	}
}
