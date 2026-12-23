// Command perf 五方性能对比基准（gotorch cpu/simd/gpu vs PyTorch cpu/gpu，
// PyTorch 侧见 bench/perf_torch.py）。形状与迭代数两侧严格一致。
//
// 用法：perf <cpu|gpu>
// cpu 模式跑纯 Go 路径（SIMD 由构建标志 GOEXPERIMENT=simd 决定，同一份源码
// 编两个二进制分别计时）；gpu 模式全链驻留。计时 = 整段循环墙钟/迭代数，
// GPU 以一次小量 Fetch 兜底同步（kernel 队列排空）。
package main

import (
	"fmt"
	"math/rand"
	"os"
	"time"

	"github.com/aixfoundry/gotorch"
	"github.com/aixfoundry/gotorch/gpu"
	"github.com/aixfoundry/gotorch/nn"
)

var onGPU bool

func resident(t *gotorch.Tensor[float32]) *gotorch.Tensor[float32] {
	if !onGPU {
		return t
	}
	r, err := gpu.Resident(t)
	if err != nil {
		panic(err)
	}
	return r
}

// syncGPU 驻留模式用小量 D2H 兜底同步；宿主模式空操作。
func syncGPU(t *gotorch.Tensor[float32]) {
	if !onGPU {
		return
	}
	if _, err := gpu.Fetch(t); err != nil {
		panic(err)
	}
}

func bench(name string, iters int, step func() *gotorch.Tensor[float32]) {
	step() // 预热：cuBLAS 初始化/JIT/内存池，与 torch 侧 warmup 对齐
	syncGPU(step())
	var last *gotorch.Tensor[float32]
	start := time.Now()
	for range iters {
		last = step()
	}
	syncGPU(last)
	per := time.Since(start) / time.Duration(iters)
	fmt.Printf("%-14s %9.3f ms/iter (%d iters)\n", name, float64(per.Microseconds())/1000, iters)
}

func ones(n int) []float32 {
	v := make([]float32, n)
	for i := range v {
		v[i] = 1
	}
	return v
}

func main() {
	mode := "cpu"
	if len(os.Args) > 1 {
		mode = os.Args[1]
	}
	onGPU = mode == "gpu"
	if onGPU && !gpu.Available() {
		panic("gpu: not available")
	}
	rng := rand.New(rand.NewSource(7))

	// matmul：C(2048,2048)=A@B，2048³≈17.2 GFLOP/iter
	{
		a, _ := gotorch.New(randnF32(rng, 2048*2048), 2048, 2048)
		b, _ := gotorch.New(randnF32(rng, 2048*2048), 2048, 2048)
		ar, br := resident(a), resident(b)
		bench("matmul", 20, func() *gotorch.Tensor[float32] {
			c, err := gotorch.MatMul(ar, br)
			if err != nil {
				panic(err)
			}
			return c
		})
	}

	// elementwise：A+B (4096,4096)
	{
		a, _ := gotorch.New(randnF32(rng, 4096*4096), 4096, 4096)
		b, _ := gotorch.New(randnF32(rng, 4096*4096), 4096, 4096)
		ar, br := resident(a), resident(b)
		bench("elemwise-add", 100, func() *gotorch.Tensor[float32] {
			c, err := ar.Add(br)
			if err != nil {
				panic(err)
			}
			return c
		})
	}

	// softmax 行 (4096,1024)
	{
		a, _ := gotorch.New(randnF32(rng, 4096*1024), 4096, 1024)
		ar := resident(a)
		bench("softmax", 50, func() *gotorch.Tensor[float32] {
			s, err := gotorch.Softmax(ar, -1)
			if err != nil {
				panic(err)
			}
			return s
		})
	}

	// conv2d fwd：B16 64→64 通道 56×56 k3 s1 p1
	{
		l, err := nn.NewConv2d[float32](64, 64, [2]int{3, 3}, [2]int{1, 1}, [2]int{1, 1}, [2]int{1, 1}, true, 1)
		if err != nil {
			panic(err)
		}
		model, err := nn.NewSequential(l)
		if err != nil {
			panic(err)
		}
		x, _ := gotorch.New(randnF32(rng, 16*64*56*56), 16, 64, 56, 56)
		xr := resident(x)
		if onGPU {
			if err := gpu.ToDevice(&model.Module); err != nil {
				panic(err)
			}
		}
		bench("conv2d-fwd", 10, func() *gotorch.Tensor[float32] {
			o, err := model.Forward(xr)
			if err != nil {
				panic(err)
			}
			return o
		})
	}

	// mlp fwd+bwd：Linear(4096,2048)→ReLU→Linear(2048,1024)，seed 全 1
	{
		m, err := nn.NewSequential(
			mustLinear(4096, 2048),
			nn.NewReLU[float32](),
			mustLinear(2048, 1024),
		)
		if err != nil {
			panic(err)
		}
		x, _ := gotorch.New(randnF32(rng, 32*4096), 32, 4096)
		xr := resident(x)
		if onGPU {
			if err := gpu.ToDevice(&m.Module); err != nil {
				panic(err)
			}
		}
		seed, _ := gotorch.New(ones(32*1024), 32, 1024)
		sr := resident(seed)
		if err := xr.SetRequiresGrad(true); err != nil {
			panic(err)
		}
		bench("mlp-fwd-bwd", 20, func() *gotorch.Tensor[float32] {
			o, err := m.Forward(xr)
			if err != nil {
				panic(err)
			}
			if err := o.Backward(sr); err != nil {
				panic(err)
			}
			return o
		})
	}
}

func randnF32(rng *rand.Rand, n int) []float32 {
	v := make([]float32, n)
	for i := range v {
		v[i] = float32(rng.NormFloat64())
	}
	return v
}

func mustLinear(in, out int) *nn.Linear[float32] {
	l, err := nn.NewLinear[float32](in, out, true)
	if err != nil {
		panic(err)
	}
	return l
}
