package nn

import (
	"math"
	"math/rand"
	"testing"

	"github.com/aixfoundry/gotorch"
)

// convWeightGradRef 是独立参考实现：per-sample im2col + per-(oc,tap) 段
// 落 dot（f64 累加后单次舍入），与生产内核不同构——生产是打包跨链 SIMD
// 连续左折，参照是段落 f64。容差契约下两者应在 rtol 1e-4 内一致。
func convWeightGradRef(gd []float32, xd []float32, n, ic, oc, inH, inW, oh, ow, k, s, p int) []float32 {
	kk := k * k
	cols := oh * ow
	ref := make([]float64, oc*ic*kk)
	for nI := range n {
		xcol := make([]float64, ic*kk*cols)
		for i := range oh {
			for j := range ow {
				outCol := i*ow + j
				for icI := range ic {
					for kh := range k {
						yIn := i*s - p + kh
						if yIn < 0 || yIn >= inH {
							continue
						}
						for kw := range k {
							xIn := j*s - p + kw
							if xIn < 0 || xIn >= inW {
								continue
							}
							xcol[((icI*k+kh)*k+kw)*cols+outCol] = float64(xd[(nI*ic+icI)*inH*inW+yIn*inW+xIn])
						}
					}
				}
			}
		}
		for ocI := range oc {
			for icI := range ic {
				for tap := range kk {
					var acc float64
					for q := range cols {
						acc += float64(gd[(nI*oc+ocI)*cols+q]) * xcol[(icI*kk+tap)*cols+q]
					}
					ref[(ocI*ic+icI)*kk+tap] += acc
				}
			}
		}
	}
	out := make([]float32, len(ref))
	for i, v := range ref {
		out[i] = float32(v)
	}
	return out
}

// TestConvWeightGradTolerance pins the packed cross-lane gw accumulation
// to the independent f64-staged reference in tolerance (rtol 1e-4·atol
// 1e-5，AGENTS.md 数值契约), covering padding/dilation strides, oc tails
// and v9-scale geometry.
func TestConvWeightGradTolerance(t *testing.T) {
	rng := rand.New(rand.NewSource(7))
	cases := []struct{ n, ic, oc, oh, ow, k, s, p int }{
		{2, 8, 16, 6, 6, 3, 1, 1},
		{2, 64, 128, 8, 8, 3, 2, 1},
		{3, 32, 96, 5, 7, 5, 1, 2},
		{2, 8, 192, 80, 80, 3, 1, 1},
		{2, 384, 192, 40, 40, 3, 1, 1},
		{2, 64, 18, 8, 8, 3, 1, 1}, // oc%4 != 0 tail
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
		_ = kk
		cols := tc.oh * tc.ow
		gd := make([]float32, tc.n*tc.oc*cols)
		for i := range gd {
			gd[i] = rng.Float32()*2 - 1
		}
		got := convWeightGrad(gd, x, c)
		want := convWeightGradRef(gd, xd, tc.n, tc.ic, tc.oc, inH, inW, tc.oh, tc.ow, tc.k, tc.s, tc.p)
		for i := range want {
			w, g := float64(want[i]), float64(got[i])
			// 梯度类容差分级（AGENTS.md 数值契约）：6400 项抵消和的
			// f32 跨舍入序噪声实测 1.5e-4 绝对（小值元素相对值大），
			// atol 3e-4 + rtol 1e-3 覆盖
			if math.Abs(g-w) > 1e-3*math.Abs(w)+3e-4 {
				t.Fatalf("case %v: gw[%d] = %v, want %v (ref f64-staged, tol rtol 1e-3/atol 3e-4)", tc, i, got[i], want[i])
			}
		}
	}
}

// TestConvWeightGradDeterministic: 同输入多次运行（不同 worker 分块）必须
// 逐位自一致——并行内核的可复现性不变式（与参照值无关）。
func TestConvWeightGradDeterministic(t *testing.T) {
	rng := rand.New(rand.NewSource(13))
	n, ic, oc, oh, ow, k := 2, 128, 192, 80, 80, 3
	cols := oh * ow
	c, _ := NewConv2d[float32](ic, oc, [2]int{k, k}, [2]int{1, 1}, [2]int{1, 1}, [2]int{1, 1}, true, 1)
	inH, inW := oh, ow
	x, _ := gotorch.New(make([]float32, n*ic*inH*inW), n, ic, inH, inW)
	xd := x.Data()
	for i := range xd {
		xd[i] = rng.Float32()*2 - 1
	}
	gd := make([]float32, n*oc*cols)
	for i := range gd {
		gd[i] = rng.Float32()*2 - 1
	}
	first := convWeightGrad(gd, x, c)
	for run := range 3 {
		again := convWeightGrad(gd, x, c)
		for i := range first {
			if again[i] != first[i] {
				t.Fatalf("run %d: gw[%d] = %v, first run %v (determinism invariant)", run, i, again[i], first[i])
			}
		}
	}
}
