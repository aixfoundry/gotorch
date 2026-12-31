package nn

import (
	"testing"

	"github.com/aixfoundry/gotorch"
)

// packLane4 是 A 原型的打包循环体：g[nI, oc0..+4, cols] 转置为 gpt
// [cols][4]，然后全 j 行 dotCross4 就地累加 gw4[j][k]（每 j 一条 4-lane
// 独立链，nI 外升序 × p 内升序 = 标量参照的位级序）。
func packLane4(gw []float32, gd, xc []float32, oc, rows, cols, ic, nI, oc0 int) {
	var gpt []float32
	gpt = make([]float32, cols*4)
	gbase := (nI*oc + oc0) * cols
	for p := range cols {
		g0 := gd[gbase+p]
		g1 := gd[gbase+cols+p]
		g2 := gd[gbase+2*cols+p]
		g3 := gd[gbase+3*cols+p]
		gpt[p*4] = g0
		gpt[p*4+1] = g1
		gpt[p*4+2] = g2
		gpt[p*4+3] = g3
	}
	var acc [4]float32
	for j := range rows {
		acc[0] = gw[oc0*rows+j]
		acc[1] = gw[(oc0+1)*rows+j]
		acc[2] = gw[(oc0+2)*rows+j]
		acc[3] = gw[(oc0+3)*rows+j]
		dotCross4(acc[:], gpt, xc[j*cols:(j+1)*cols], 4, 0)
		gw[oc0*rows+j] = acc[0]
		gw[(oc0+1)*rows+j] = acc[1]
		gw[(oc0+2)*rows+j] = acc[2]
		gw[(oc0+3)*rows+j] = acc[3]
	}
	_ = ic
}

// BenchmarkConvWeightGradPacking: A 原型 vs 现标量 dotT 路径，v4 608² 真
// 实形状（cols=5776, rows=4608, oc=1024, n=2），go/no-go 门槛：pack 总耗
// ≤ 标量 dotT 的 40%。
func BenchmarkConvWeightGradPacking(b *testing.B) {
	const (
		n    = 2
		oc   = 1024
		rows = 4608 // ic·kk
		cols = 5776 // 76·76
	)
	gd := make([]float32, n*oc*cols)
	xc := make([]float32, n*rows*cols)
	gw := make([]float32, oc*rows)
	for i := range gd {
		gd[i] = float32(i%17) * 0.01
	}
	for i := range xc {
		xc[i] = float32(i%23) * 0.01
	}
	b.Run("scalar-dotT", func(b *testing.B) {
		for b.Loop() {
			clear(gw)
			for nI := range n {
				for ocI := range oc {
					grow := gd[(nI*oc+ocI)*cols : (nI*oc+ocI+1)*cols]
					for j := range rows {
						xr := xc[(nI*rows+j)*cols : (nI*rows+j+1)*cols]
						gw[ocI*rows+j] += dotT32(grow, xr)
					}
				}
			}
		}
	})
	b.Run("pack-cross4", func(b *testing.B) {
		for b.Loop() {
			clear(gw)
			for nI := range n {
				for oc0 := 0; oc0 < oc; oc0 += 4 {
					packLane4(gw, gd, xc[nI*rows*cols:(nI+1)*rows*cols], oc, rows, cols, 1, nI, oc0)
				}
			}
		}
	})
}

// dotT32 是 dotT 的 f32 直呼形态（基准对照用）。
func dotT32(a, b []float32) float32 {
	var d float32
	for p := range a {
		d += a[p] * b[p]
	}
	return d
}

var _ = gotorch.ParallelFor
