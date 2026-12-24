package nn

// 回归测试：nn.Conv2d GPU 分发的 groups 参数必须透传 c.Groups（曾硬编码
// 1——DW conv 走 groups=1 GEMM 读穿权重缓冲，ILLEGAL_ADDRESS 污染
// context：goyolo v10n RepVGGDW 7×7 k512 即触发形状）。
// fwd 对拍 nn 路径 GPU vs CPU；bwd 经 grad 对拍。
import (
	"fmt"
	"math"
	"math/rand"
	"testing"

	"github.com/aixfoundry/gotorch"
)

func TestConv2dGroupsGPUVsCPU(t *testing.T) {
	if gotorch.GPUHook == nil || gotorch.GPUHook.Conv2DForward == nil {
		t.Skip("gpu package not wired")
	}
	for _, tc := range []struct {
		name                       string
		cIn, cOut, k, s, p, groups int
	}{
		{"dw7-512", 512, 512, 7, 1, 3, 512}, // v10n RepVGGDW 触发形状
		{"dw3-128", 128, 128, 3, 1, 1, 128},
		{"g4", 8, 12, 3, 1, 1, 4},
	} {
		t.Run(tc.name, func(t *testing.T) {
			rng := rand.New(rand.NewSource(23))
			xs := make([]float32, 1*tc.cIn*20*20)
			for i := range xs {
				xs[i] = rng.Float32()*2 - 1
			}
			ws := make([]float32, tc.cOut*(tc.cIn/tc.groups)*tc.k*tc.k)
			for i := range ws {
				ws[i] = rng.Float32()*2 - 1
			}
			bs := make([]float32, tc.cOut)
			for i := range bs {
				bs[i] = rng.Float32()*2 - 1
			}
			run := func(device bool) []float32 {
				x, err := gotorch.New(append([]float32(nil), xs...), 1, tc.cIn, 20, 20)
				if err != nil {
					t.Fatal(err)
				}
				w, err := gotorch.New(append([]float32(nil), ws...), tc.cOut, tc.cIn/tc.groups, tc.k, tc.k)
				if err != nil {
					t.Fatal(err)
				}
				b, err := gotorch.New(append([]float32(nil), bs...), tc.cOut)
				if err != nil {
					t.Fatal(err)
				}
				_ = w
				_ = b
				cv, err := NewConv2d[float32](tc.cIn, tc.cOut, [2]int{tc.k, tc.k}, [2]int{tc.s, tc.s}, [2]int{tc.p, tc.p}, [2]int{1, 1}, true, tc.groups)
				if err != nil {
					t.Fatal(err)
				}
				cv.Train(false)
				if device {
					xr, err := gpuSwapResident(x, &cv.Module)
					if err != nil {
						t.Fatal(err)
					}
					x = xr
				}
				o, err := cv.Forward(x)
				if err != nil {
					t.Fatal(err)
				}
				if device {
					f, err := gpuFetch(o)
					if err != nil {
						t.Fatalf("ASYNC: %v", err)
					}
					return f.Impl.Data
				}
				return o.Data()
			}
			g := run(true)
			c := run(false)
			for i := range c {
				d := g[i] - c[i]
				if d < 0 {
					d = -d
				}
				tol := float32(1e-3) * float32(math.Max(1, math.Abs(float64(c[i]))))
				if d > tol {
					t.Fatalf("out[%d]: gpu %v vs cpu %v", i, g[i], c[i])
				}
			}
		})
	}
}

// gpuSwapResident 参数驻留 + 输入 H2D（GPU hook 面）；gpuFetch D2H。
func gpuSwapResident(x *gotorch.Tensor[float32], m *Module[float32]) (*gotorch.Tensor[float32], error) {
	if gotorch.GPUHook == nil || gotorch.GPUHook.ResidentFromHost == nil || gotorch.GPUHook.FetchToHost == nil {
		return nil, fmt.Errorf("gpu hooks not wired")
	}
	xr, err := gotorch.GPUHook.ResidentFromHost(x)
	if err != nil {
		return nil, err
	}
	if err := m.SwapParams(func(name string, tt *gotorch.Tensor[float32]) (*gotorch.Tensor[float32], error) {
		if tt == nil || tt.Impl.Dev != nil {
			return tt, nil
		}
		return gotorch.GPUHook.ResidentFromHost(tt)
	}); err != nil {
		return nil, err
	}
	return xr, nil
}

func gpuFetch(x *gotorch.Tensor[float32]) (*gotorch.Tensor[float32], error) {
	return gotorch.GPUHook.FetchToHost(x)
}
