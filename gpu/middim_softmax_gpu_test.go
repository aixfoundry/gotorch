package gpu

import (
	"math"
	"math/rand"
	"testing"

	"github.com/aixfoundry/gotorch"
)

// TestMidDimSoftmaxGPUVsCPU 中间维 softmax/log_softmax 驻留设备路径
// （gpuMidDimSoftmax）：连续与 strided（transpose 视图）两形态 GPU vs CPU。
func TestMidDimSoftmaxGPUVsCPU(t *testing.T) {
	requireGPU(t)
	rng := rand.New(rand.NewSource(31))
	const B, D, N = 2, 3, 4
	xs := randnF32(rng, B*N*D)
	for _, logMode := range []bool{false, true} {
		for _, strided := range []bool{false, true} {
			name := "softmax"
			if logMode {
				name = "log_softmax"
			}
			t.Run(name+"/strided="+map[bool]string{false: "0", true: "1"}[strided], func(t *testing.T) {
				run := func(device bool) []float32 {
					// 底层布局 [B,N,D]；strided 时先驻留再 Transpose(1,2)，
					// 得逻辑 [B,D,N] 且 dim=1 为非连续驻留视图（直命 gather 分支）
					base, _ := gotorch.New(xs, B, N, D)
					if device {
						r, err := Resident(base)
						if err != nil {
							t.Fatal(err)
						}
						base = r
					}
					x := base
					if strided {
						st, err := base.Transpose(1, 2)
						if err != nil {
							t.Fatal(err)
						}
						x = st
					}
					var o *gotorch.Tensor[float32]
					var err error
					if logMode {
						o, err = x.LogSoftmax(1)
					} else {
						o, err = x.Softmax(1)
					}
					if err != nil {
						t.Fatal(err)
					}
					if device {
						of, err := Fetch(o)
						if err != nil {
							t.Fatal(err)
						}
						return of.Impl.Data[of.Impl.Offset : of.Impl.Offset+of.Impl.Numel]
					}
					return o.Impl.Data[o.Impl.Offset : o.Impl.Offset+o.Impl.Numel]
				}
				co := run(false)
				gof := run(true)
				for i := range co {
					if math.Abs(float64(co[i]-gof[i])) > 2e-5 {
						t.Fatalf("out[%d]: gpu %v vs cpu %v", i, gof[i], co[i])
					}
				}
			})
		}
	}
}
