// conv+BN+SiLU 融合微基准：逐层链（conv GPU→BN eval→SiLU）vs
// nn.ConvBNSiluForward 融合单内核。v8 主干典型形状。
package main

import (
	"fmt"
	"time"

	"github.com/aixfoundry/gotorch"
	"github.com/aixfoundry/gotorch/gpu"
	"github.com/aixfoundry/gotorch/nn"
	"github.com/aixfoundry/gotorch/nn/initx"
)

func buildConv(cIn, cOut, k, s, p int) *nn.Conv2d[float32] {
	initx.SetSeed(7)
	c, err := nn.NewConv2d[float32](cIn, cOut, [2]int{k, k}, [2]int{s, s}, [2]int{p, p}, [2]int{1, 1}, false, 1)
	if err != nil {
		panic(err)
	}
	c.Train(false)
	return c
}

func buildBN(c int) *nn.BatchNorm2d[float32] {
	b, err := nn.NewBatchNorm2d[float32](c, 0.03, 1e-3)
	if err != nil {
		panic(err)
	}
	b.Train(false)
	return b
}

func timeChain(x *gotorch.Tensor[float32], conv *nn.Conv2d[float32], bn *nn.BatchNorm2d[float32], iters int) time.Duration {
	run := func() {
		y, err := nn.Call(conv, x)
		if err != nil {
			panic(err)
		}
		y, err = nn.Call(bn, y)
		if err != nil {
			panic(err)
		}
		if _, err := y.SiLU(); err != nil {
			panic(err)
		}
	}
	run()
	start := time.Now()
	for range iters {
		run()
	}
	// chain 尾同步：跑一次完整链取回（SiLU 输出驻留）
	y, err := nn.Call(conv, x)
	if err != nil {
		panic(err)
	}
	y, err = nn.Call(bn, y)
	if err != nil {
		panic(err)
	}
	y, _ = y.SiLU()
	f, _ := gpu.Fetch(y)
	_ = f
	return time.Since(start) / time.Duration(iters)
}

// mustOut 融合出口（计时后 D2H 同步用）。
func mustOut(x *gotorch.Tensor[float32], conv *nn.Conv2d[float32], bn *nn.BatchNorm2d[float32]) *gotorch.Tensor[float32] {
	out, _, err := nn.ConvBNSiluForward(conv, bn, x)
	if err != nil {
		panic(err)
	}
	return out
}

func timeFused(x *gotorch.Tensor[float32], conv *nn.Conv2d[float32], bn *nn.BatchNorm2d[float32], iters int) time.Duration {
	run := func() {
		if _, _, err := nn.ConvBNSiluForward(conv, bn, x); err != nil {
			panic(err)
		}
	}
	out, handled, err := nn.ConvBNSiluForward(conv, bn, x)
	if err != nil || !handled {
		panic(fmt.Sprintf("fused not handled: %v %v", handled, err))
	}
	_ = out
	run()
	start := time.Now()
	for range iters {
		run()
	}
	f, _ := gpu.Fetch(mustOut(x, conv, bn))
	_ = f
	return time.Since(start) / time.Duration(iters)
}

func main() {
	type shape struct {
		name               string
		n, cIn, cOut, h, w int
		k, s, p            int
	}
	for _, sh := range []shape{
		{"stem_s2", 2, 3, 16, 320, 320, 3, 2, 1},
		{"backbone_20", 2, 64, 64, 20, 20, 3, 1, 1},
		{"backbone_40", 2, 128, 64, 40, 40, 3, 2, 1},
		{"head_80", 2, 64, 64, 80, 80, 3, 1, 1},
	} {
		conv := buildConv(sh.cIn, sh.cOut, sh.k, sh.s, sh.p)
		bn := buildBN(sh.cOut)
		if err := gpu.SwapParamsResident(&conv.Module); err != nil {
			panic(err)
		}
		if err := gpu.SwapParamsResident(&bn.Module); err != nil {
			panic(err)
		}
		xh, err := gotorch.New(make([]float32, sh.n*sh.cIn*sh.h*sh.w), sh.n, sh.cIn, sh.h, sh.w)
		if err != nil {
			panic(err)
		}
		x, err := gpu.Resident(xh)
		if err != nil {
			panic(err)
		}
		tc := timeChain(x, conv, bn, 30)
		tf := timeFused(x, conv, bn, 30)
		fmt.Printf("%s conv(%d→%d,%d×%d k%d s%d): chain=%v fused=%v speedup=%.2fx launches/step 3→1\n",
			sh.name, sh.cIn, sh.cOut, sh.h, sh.w, sh.k, sh.s, tc.Round(10*time.Microsecond), tf.Round(10*time.Microsecond),
			float64(tc)/float64(tf))
	}
}
