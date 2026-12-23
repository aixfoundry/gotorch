package gpu

import (
	"testing"

	"github.com/aixfoundry/gotorch"
)

func TestCloneStridedDebug(t *testing.T) {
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
	var got []float32
	if c.Dev != nil {
		f, _ := Fetch(&gotorch.Tensor[float32]{Impl: c})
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
