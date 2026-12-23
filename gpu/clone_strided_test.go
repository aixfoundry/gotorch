package gpu

import (
	"testing"

	"github.com/aixfoundry/gotorch"
)

// TestCloneStridedResident 驻留 strided 转置视图 CloneImpl/Contiguous/
// Fetch 链的逐元素回归（(5,2,8)→transpose→(2,5,8) 逻辑序）。
func TestCloneStridedResident(t *testing.T) {
	requireGPU(t)
	src := make([]float32, 80)
	for i := range src {
		src[i] = float32(i)
	}
	x, _ := gotorch.New(src, 5, 2, 8)
	xr, err := Resident(x)
	if err != nil {
		t.Fatal(err)
	}
	o, _ := xr.Transpose(0, 1) // (2,5,8) strided
	c := o.CloneImpl()
	if c.Dev != nil {
		f, _ := Fetch(&gotorch.Tensor[float32]{Impl: c})
		t.Logf("resident clone: %v", f.Impl.Data[:12])
	} else {
		t.Logf("host clone: %v", c.Data[:12])
	}
	want := []float32{}
	for n := 0; n < 2; n++ {
		for s := 0; s < 5; s++ {
			for e := 0; e < 8; e++ {
				want = append(want, src[s*16+n*8+e])
			}
		}
	}
	got := make([]float32, 0, 80)
	if c.Dev != nil {
		f, err := Fetch(&gotorch.Tensor[float32]{Impl: c})
		if err != nil {
			t.Fatal(err)
		}
		got = f.Impl.Data[f.Impl.Offset : f.Impl.Offset+f.Impl.Numel]
	} else {
		got = c.Data
	}
	for i := range want {
		if got[i] != want[i] {
			t.Fatalf("[%d]: got %v want %v (full %v)", i, got[i], want[i], got[:12])
		}
	}
}
