package nn

import (
	"testing"

	"github.com/aixfoundry/gotorch"
)

// TestConv2dViewInput: a non-contiguous input view (reshape→reshape→permute,
// the pattern attention blocks feed convs with) must give the same forward
// output and input gradient as its contiguous twin. The grouped-conv body
// used to read the view's storage with flat NCHW indexing and silently
// corrupt both directions.
func TestConv2dViewInput(t *testing.T) {
	c, err := NewConv2d[float32](8, 8, [2]int{3, 3}, [2]int{1, 1}, [2]int{1, 1}, [2]int{1, 1}, true, 8)
	if err != nil {
		t.Fatal(err)
	}
	for i := range c.weight.Data() {
		c.weight.Data()[i] = float32((i*7)%13-6) / 8
	}
	for i := range c.bias.Data() {
		c.bias.Data()[i] = float32((i*5)%7-3) / 4
	}
	xd := make([]float32, 1*3*4*8)
	for i := range xd {
		xd[i] = float32((i*11)%17-8) / 6
	}
	base, _ := gotorch.New(xd, 1, 3, 4, 8)
	// same logical [1,8,3,4] tensor, non-contiguous storage order
	v, _ := base.Permute(0, 3, 1, 2)
	if v.Impl.Contig {
		t.Fatal("view unexpectedly contiguous")
	}
	vc := v.Contiguous()
	o1, err := c.Forward(vc)
	if err != nil {
		t.Fatal(err)
	}
	o2, err := c.Forward(v)
	if err != nil {
		t.Fatal(err)
	}
	d1, d2 := o1.Data(), o2.Data()
	for i := range d1 {
		if absF32(d1[i], d2[i]) > 1e-4 {
			t.Fatalf("forward out[%d]=%v, view gives %v", i, d1[i], d2[i])
		}
	}
	// gradients: same weighted loss on both inputs
	rd := make([]float32, 96)
	for i := range rd {
		rd[i] = float32((i*5)%9-4) / 5
	}
	r, _ := gotorch.New(rd, 1, 8, 3, 4)
	_ = vc.SetRequiresGrad(true)
	lx, _ := c.Forward(vc)
	lm, err := lx.Mul(r)
	if err != nil {
		t.Fatal(err)
	}
	ls, err := lm.Sum()
	if err != nil {
		t.Fatal(err)
	}
	if err := ls.Backward(nil); err != nil {
		t.Fatal(err)
	}
	_ = v.SetRequiresGrad(true)
	lv, err := c.Forward(v)
	if err != nil {
		t.Fatal(err)
	}
	vm, err := lv.Mul(r)
	if err != nil {
		t.Fatal(err)
	}
	lvs, err := vm.Sum()
	if err != nil {
		t.Fatal(err)
	}
	if err := lvs.Backward(nil); err != nil {
		t.Fatal(err)
	}
	xg, vg := vc.Grad(), v.Grad()
	if xg == nil || vg == nil {
		t.Fatal("missing input grad")
	}
	g1, g2 := xg.Contiguous().Data(), vg.Contiguous().Data()
	for i := range g1 {
		if absF32(g1[i], g2[i]) > 1e-4 {
			t.Fatalf("grad[%d]=%v, view gives %v", i, g1[i], g2[i])
		}
	}
}

// TestConv3dViewInput: the conv3d grouped body shares the flat-storage read;
// forward must match the contiguous twin.
func TestConv3dViewInput(t *testing.T) {
	c, err := NewConv3d[float32](4, 4, [3]int{2, 2, 2}, [3]int{1, 1, 1}, [3]int{1, 1, 1}, [3]int{1, 1, 1}, false, 4)
	if err != nil {
		t.Fatal(err)
	}
	for i := range c.weight.Data() {
		c.weight.Data()[i] = float32((i*7)%11-5) / 6
	}
	xd := make([]float32, 1*3*3*12)
	for i := range xd {
		xd[i] = float32((i*11)%13-6) / 7
	}
	base, _ := gotorch.New(xd, 1, 3, 3, 3, 4)
	v, _ := base.Permute(0, 4, 1, 2, 3)
	if v.Impl.Contig {
		t.Fatal("view unexpectedly contiguous")
	}
	vc := v.Contiguous()
	o1, err := c.Forward(vc)
	if err != nil {
		t.Fatal(err)
	}
	o2, err := c.Forward(v)
	if err != nil {
		t.Fatal(err)
	}
	d1, d2 := o1.Data(), o2.Data()
	for i := range d1 {
		if absF32(d1[i], d2[i]) > 1e-4 {
			t.Fatalf("forward out[%d]=%v, view gives %v", i, d1[i], d2[i])
		}
	}
}
