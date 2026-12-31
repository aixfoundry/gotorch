package gpu

import (
	"math/rand"
	"testing"
)

// t64 隔离诊断：多形状 vs 宿主 f32 参照，定位确定性错值模式。
func TestGemmOwnT64Debug(t *testing.T) {
	requireGPU(t)
	cases := []struct{ m, n, k int32 }{
		{128, 128, 128},
		{64, 64, 64},
		{128, 64, 64},
		{64, 128, 64},
		{128, 128, 64},
		{128, 128, 256},
	}
	for _, c := range cases {
		t.Run("", func(t *testing.T) {
			rng := rand.New(rand.NewSource(5))
			ah := make([]float32, c.m*c.k)
			bh := make([]float32, c.k*c.n)
			for i := range ah {
				ah[i] = float32(rng.NormFloat64())
			}
			for i := range bh {
				bh[i] = float32(rng.NormFloat64())
			}
			ab, bb, cb := f32Buffer(t, ah), f32Buffer(t, bh), f32Buffer(t, make([]float32, c.m*c.n))
			t.Cleanup(func() { _, _, _ = ab.Free(), bb.Free(), cb.Free() })
			if err := GemmOwnF32(ab.Ptr(), bb.Ptr(), cb.Ptr(), c.m, c.n, c.k, false, false, c.k, c.n, 1, 0); err != nil {
				t.Fatal(err)
			}
			if err := Sync(); err != nil {
				t.Fatal(err)
			}
			got := readF32Buf(t, cb, int(c.m*c.n))
			bad := 0
			first := -1
			for r := range c.m {
				for col := range c.n {
					var acc float32
					for t2 := range c.k {
						acc += ah[r*c.k+t2] * bh[t2*c.n+col]
					}
					d := float64(got[r*c.n+col]) - float64(acc)
					if d < 0 {
						d = -d
					}
					if d > 1e-2 {
						if first < 0 {
							first = int(r*c.n + col)
							t.Logf("first bad [%d,%d]: got %v want %v", r, col, got[int(r*c.n+col)], acc)
						}
						bad++
					}
				}
			}
			t.Logf("m%d n%d k%d: bad=%d/%d", c.m, c.n, c.k, bad, c.m*c.n)
			if bad > 0 {
				t.Fail()
			}
		})
	}
}
