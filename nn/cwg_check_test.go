package nn

import (
	"math/rand"
	"testing"

	"github.com/aixfoundry/gotorch"
)

// TestConvWeightGradBitwise pins the packed cross-lane gw accumulation to
// the serial per-sample fold (ascending (nI, p) left fold per element),
// including padding/dilation strides, bitwise.
func TestConvWeightGradBitwise(t *testing.T) {
	rng := rand.New(rand.NewSource(7))
	cases := []struct{ n, ic, oc, oh, ow, k, s, p int }{
		{2, 8, 16, 6, 6, 3, 1, 1},
		{2, 64, 128, 8, 8, 3, 2, 1},
		{3, 32, 96, 5, 7, 5, 1, 2},
	}
	for _, tc := range cases {
		c, _ := NewConv2d[float32](tc.ic, tc.oc, [2]int{tc.k, tc.k}, [2]int{tc.s, tc.s}, [2]int{tc.p, tc.p}, [2]int{1, 1}, true, 1)
		inH := (tc.oh-1)*tc.s + tc.k - 1 - 2*tc.p + 1
		inW := (tc.ow-1)*tc.s + tc.k - 1 - 2*tc.p + 1
		x, _ := gotorch.New(make([]float32, tc.n*tc.ic*inH*inW), tc.n, tc.ic, inH, inW)
		xd := x.Data()
		for i := range xd {
			xd[i] = rng.Float32()*2 - 1
		}
		kk := tc.k * tc.k
		cols := tc.oh * tc.ow
		gd := make([]float32, tc.n*tc.oc*cols)
		for i := range gd {
			gd[i] = rng.Float32()*2 - 1
		}
		got := convWeightGrad(gd, x, c)
		want := make([]float32, tc.oc*tc.ic*kk)
		xcol := make([]float32, tc.ic*kk*cols)
		for nI := range tc.n {
			for i := range tc.oh {
				for j := range tc.ow {
					oc := i*tc.ow + j
					for icI := range tc.ic {
						for kh := range tc.k {
							yIn := i*tc.s - tc.p + kh
							if yIn < 0 || yIn >= inH {
								continue
							}
							for kw := range tc.k {
								xIn := j*tc.s - tc.p + kw
								if xIn < 0 || xIn >= inW {
									continue
								}
								xcol[((icI*tc.k+kh)*tc.k+kw)*cols+oc] = xd[(nI*tc.ic+icI)*inH*inW+yIn*inW+xIn]
							}
						}
					}
				}
			}
			for ocI := range tc.oc {
				for icI := range tc.ic {
					for tap := range kk {
						xr := xcol[(icI*kk+tap)*cols : (icI*kk+tap+1)*cols]
						var acc float32
						for p := range cols {
							acc += gd[(nI*tc.oc+ocI)*cols+p] * xr[p]
						}
						want[(ocI*tc.ic+icI)*kk+tap] += acc
					}
				}
			}
		}
		for i := range want {
			if got[i] != want[i] {
				t.Fatalf("case %v: gw[%d] = %v, want %v", tc, i, got[i], want[i])
			}
		}
	}
}
