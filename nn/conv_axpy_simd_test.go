//go:build goexperiment.simd

package nn

import (
	"math"
	"testing"
)

// colAxpyF32 lane-semantics pins (fastpath.go 条文 4, M1 全量 MulAdd 清退):
// the simd axpy must produce the same bits as the scalar two-rounded
// crow[p] += wv*srow[p] (compiled to MULSS/ADDSS, no auto-FMA on default
// builds). The kernel is Mul+Add (VMULPS/VADDPS, RNE per-lane, two-rounded
// == scalar); MulAdd/VFMADD213 fused rounding is bitwise-illegal (root
// probe: 64/64 lanes differ).

// TestColAxpyBitwise pins simd colAxpyF32 == scalar loop bitwise over
// adversarial lanes: sign alternation, interleaved magnitudes, subnormal,
// ±0, ±inf, NaN and both full/tail (non-vl-multiple) lengths.
func TestColAxpyBitwise(t *testing.T) {
	rnd := uint64(0x9E3779B97F4A7C15)
	next := func() uint64 { rnd ^= rnd << 13; rnd ^= rnd >> 7; rnd ^= rnd << 17; return rnd }
	lengths := []int{1, 7, 8, 15, 16, 17, 63, 64, 65, 128, 129, 255}
	for _, n := range lengths {
		crow := make([]float32, n)
		srow := make([]float32, n)
		for i := range n {
			switch i % 5 {
			case 0: // 符号交替相近量级
				s := 1.0 - float64(i&1)*2
				crow[i] = float32(s * (1 + math.Abs(math.Sin(float64(i)))))
				srow[i] = float32(math.Sin(float64(i*3 + 1)))
			case 1: // 量级交错
				crow[i] = float32(math.Float64frombits((next() & ((1 << 23) - 1)) | uint64(127+int(next()%17)-8)<<23 | (next()&1)<<63))
				srow[i] = float32(math.Float64frombits((next() & ((1 << 23) - 1)) | uint64(127+int(next()%17)-8)<<23 | (next()&1)<<63))
			case 2: // 次正规 + ±0
				crow[i] = float32(math.Float64frombits(next() & ((1 << 52) - 1)))
				if i%2 == 0 {
					srow[i] = float32(math.Copysign(0, -1))
				}
			case 3: // ±inf / 大量级
				if i%7 == 0 {
					srow[i] = float32(math.Inf(1))
				} else {
					crow[i] = float32(math.Float64frombits((next() & ((1 << 52) - 1)) | 1080<<52 | (next()&1)<<63))
					srow[i] = 1e-8
				}
			default: // NaN 穿插
				if i%11 == 0 {
					crow[i] = float32(math.NaN())
				} else {
					crow[i] = float32(1 + float64(i%9)/16)
					srow[i] = float32(-1 + float64(i%7)/8)
				}
			}
		}
		wv := float32(0.9375) // 精确 f32 值，放大乘积舍入差异面
		want := make([]float32, n)
		copy(want, crow)
		for i := range want {
			want[i] += wv * srow[i]
		}
		got := make([]float32, n)
		copy(got, crow)
		colAxpyF32(got, srow, wv)
		for i := range got {
			if math.Float32bits(got[i]) != math.Float32bits(want[i]) {
				t.Fatalf("n=%d [%d]: bits %08x want %08x (%v vs %v)", n, i,
					math.Float32bits(got[i]), math.Float32bits(want[i]), got[i], want[i])
			}
		}
	}
}
