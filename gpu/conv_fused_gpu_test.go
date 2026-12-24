package gpu

import (
	"fmt"
	"math"
	"math/rand"
	"testing"

	"github.com/aixfoundry/gotorch"
	"github.com/aixfoundry/gotorch/nn"
)

// TestConvBNSiluFusedGPUVsCPU 融合内核 vs CPU conv→BN(eval)→SiLU 链
// 对拍（容差 2e-5——BN 折叠是逐通道标量乘加，不保证与三连发位级一致；
// conv 直接累加序亦与 im2col+GEMM 不同）。形状族：k1/k3/k5/k7 ×
// stride1/2 × pad same/valid × groups {1, cIn(depthwise)} × {带,无} bias。
func TestConvBNSiluFusedGPUVsCPU(t *testing.T) {
	if gotorch.GPUHook == nil || gotorch.GPUHook.Conv2DBNSiluForward == nil {
		t.Skip("gpu package not wired")
	}
	rng := rand.New(rand.NewSource(41))
	cases := []struct {
		name               string
		n, cIn, cOut, h, w int
		k, s, p, groups    int
		bias               bool
	}{
		{"k1s1_same", 2, 8, 12, 9, 9, 1, 1, 0, 1, true},
		{"k3s1_same", 2, 8, 12, 9, 9, 3, 1, 1, 1, true},
		{"k3s2_same", 2, 8, 12, 10, 10, 3, 2, 1, 1, true},
		{"k5s2_valid", 1, 6, 9, 11, 8, 5, 2, 0, 1, false},
		{"k3s1_pad2", 2, 4, 7, 7, 7, 3, 1, 2, 1, true},
		{"dw_k3s1", 2, 8, 8, 9, 9, 3, 1, 1, 8, true},
		{"dw_k5s2", 1, 6, 6, 10, 10, 5, 2, 2, 6, true},
		{"dw_k7s1_nobias", 2, 8, 8, 7, 7, 7, 1, 3, 8, false},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			xh := randnF32(rng, tc.n*tc.cIn*tc.h*tc.w)
			wh := randnF32(rng, tc.cOut*(tc.cIn/tc.groups)*tc.k*tc.k)
			var bh []float32
			if tc.bias {
				bh = randnF32(rng, tc.cOut)
			}
			gh := randnF32(rng, tc.cOut)
			bth := randnF32(rng, tc.cOut)
			muh := randnF32(rng, tc.cOut)
			vah := make([]float32, tc.cOut)
			for i := range vah {
				vah[i] = float32(0.2 + rng.Float64())
			}
			eps := 1e-3

			build := func() (*nn.Conv2d[float32], *nn.BatchNorm2d[float32]) {
				conv, err := nn.NewConv2d[float32](tc.cIn, tc.cOut,
					[2]int{tc.k, tc.k}, [2]int{tc.s, tc.s}, [2]int{tc.p, tc.p},
					[2]int{1, 1}, tc.bias, tc.groups)
				if err != nil {
					t.Fatal(err)
				}
				bn, err := nn.NewBatchNorm2d[float32](tc.cOut, 0.03, eps)
				if err != nil {
					t.Fatal(err)
				}
				if err := setParam(conv.Weight(), wh); err != nil {
					t.Fatal(err)
				}
				if conv.Bias() != nil && bh != nil {
					if err := setParam(conv.Bias(), bh); err != nil {
						t.Fatal(err)
					}
				}
				if err := setParam(bn.Weight(), gh); err != nil {
					t.Fatal(err)
				}
				if err := setParam(bn.Bias(), bth); err != nil {
					t.Fatal(err)
				}
				if err := setParam(bn.RunningMean(), muh); err != nil {
					t.Fatal(err)
				}
				if err := setParam(bn.RunningVar(), vah); err != nil {
					t.Fatal(err)
				}
				conv.Train(false)
				bn.Train(false)
				return conv, bn
			}
			run := func(device bool) []float32 {
				if device && !Available() {
					t.Skip("GPU unavailable (local CC < 7.5); runs on remote 3090")
				}
				conv, bn := build()
				x, err := gotorch.New(append([]float32(nil), xh...), tc.n, tc.cIn, tc.h, tc.w)
				if err != nil {
					t.Fatal(err)
				}
				if device {
					if err := SwapParamsResident(&conv.Module); err != nil {
						t.Fatal(err)
					}
					if err := SwapParamsResident(&bn.Module); err != nil {
						t.Fatal(err)
					}
					x, err = Resident(x)
					if err != nil {
						t.Fatal(err)
					}
					out, handled, ferr := nn.ConvBNSiluForward(conv, bn, x)
					if ferr != nil {
						t.Fatal(ferr)
					}
					if !handled {
						t.Fatal("fused hook not handled (GPU dispatch missing)")
					}
					f, ferr := Fetch(out)
					if ferr != nil {
						t.Fatal(ferr)
					}
					return f.Data()
				}
				// CPU 参考链：conv→BN(eval)→SiLU
				y, err := nn.Call(conv, x)
				if err != nil {
					t.Fatal(err)
				}
				y, err = nn.Call(bn, y)
				if err != nil {
					t.Fatal(err)
				}
				y, err = y.SiLU()
				if err != nil {
					t.Fatal(err)
				}
				return y.Data()
			}
			want := run(false)
			got := run(true)
			if len(want) != len(got) {
				t.Fatalf("len mismatch %d vs %d", len(want), len(got))
			}
			const tol = 2e-5
			for i := range want {
				d := math.Abs(float64(want[i] - got[i]))
				if d > tol {
					t.Fatalf("elem %d: want %v got %v (|d|=%v > %v)", i, want[i], got[i], d, tol)
				}
			}
		})
	}
}

// setParam 覆写已注册参数数据（保参数身份，两侧同值）。
func setParam(dst *gotorch.Tensor[float32], src []float32) error {
	if dst == nil {
		return fmt.Errorf("setParam: nil dst")
	}
	st, err := gotorch.New(append([]float32(nil), src...), dst.Shape()...)
	if err != nil {
		return err
	}
	_, err = gotorch.CopyFrom(dst, st)
	return err
}
