package gpu

import (
	"math/rand"
	"testing"

	"github.com/aixfoundry/gotorch"
	igpu "github.com/aixfoundry/gotorch/internal/gpu"
)

// 诊断④：ConvTransposeFwdF32 直调（几何与 diag3 一致 5×7），宿主参照。
func TestConvTKernelDiag(t *testing.T) {
	requireGPU(t)
	const b, ic, ih, iw, oc, kh, kw, sh, sw, ph, pw = 2, 4, 5, 7, 6, 3, 3, 1, 1, 1, 1
	oh, ow := ih-1+kh-2*ph, iw-1+kw-2*pw // 5, 7
	rng := rand.New(rand.NewSource(21))
	xh := randnF32(rng, b*ic*ih*iw)
	wh := randnF32(rng, ic*oc*kh*kw)
	host := make([]float32, b*oc*oh*ow)
	for bi := range b {
		for c := range ic {
			for y := range ih {
				for x := range iw {
					xv := xh[bi*ic*ih*iw+c*ih*iw+y*iw+x]
					for ky := range kh {
						for kx := range kw {
							oy := y - ph + ky
							ox := x - pw + kx
							if oy < 0 || oy >= oh || ox < 0 || ox >= ow {
								continue
							}
							for co := range oc {
								host[bi*oc*oh*ow+co*oh*ow+oy*ow+ox] += xv * wh[c*oc*kh*kw+co*kh*kw+ky*kw+kx]
							}
						}
					}
				}
			}
		}
	}
	xr, err := Resident(must1(gotorch.New(xh, b, ic, ih, iw)))
	if err != nil {
		t.Fatal(err)
	}
	wr, err := Resident(must1(gotorch.New(wh, ic, oc, kh, kw)))
	if err != nil {
		t.Fatal(err)
	}
	var zero igpu.DevicePtr
	out, err := igpu.NewBuffer(uint64(b*oc*oh*ow) * 4)
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { _ = out.Free() })
	if err := igpu.ConvTransposeFwdF32(xr.Impl.Dev.Ptr(), wr.Impl.Dev.Ptr(),
		zero, out.Ptr(), b, ic, oc, ih, iw, oh, ow, kh, kw, sh, sw, ph, pw, 1, 1, false); err != nil {
		t.Fatal(err)
	}
	if err := igpu.Sync(); err != nil {
		t.Fatal(err)
	}
	got := make([]float32, b*oc*oh*ow)
	if err := out.Read(igpu.F32Bytes(got)); err != nil {
		t.Fatal(err)
	}
	bad := 0
	for i := range got {
		d := float64(got[i]) - float64(host[i])
		if d < 0 {
			d = -d
		}
		if d > 2e-4 {
			if bad < 3 {
				t.Logf("bad [%d]: gpu %v cpu %v", i, got[i], host[i])
			}
			bad++
		}
	}
	t.Logf("kernel direct bad=%d/%d", bad, len(got))
	if bad > 0 {
		t.Fail()
	}
}
