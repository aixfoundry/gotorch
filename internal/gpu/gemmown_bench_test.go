package gpu

import (
	"testing"
)

// BenchmarkOwnGemmVsLt 自有内核（朴素/t64）vs cublasLt 多形状族计时。
// 形状族：方阵 / 瘦高（小 m 大 n）/ 宽扁（大 m 小 n）/ GEMM 小 m 大 n
// （检测头 dfl 段）/ conv dW 链。GOTORCH_NO_LT=1 对照 legacy 路径。
func BenchmarkOwnGemmVsLt(b *testing.B) {
	requireGPUB(b)
	cases := []struct {
		name           string
		m, n, k        int32
		transA, transB bool
	}{
		{"square-1024", 1024, 1024, 1024, false, false},
		{"square-256", 256, 256, 256, false, false},
		{"tall-16x25600x144", 16, 25600, 144, false, true},
		{"tall-32x25600x48", 32, 25600, 48, false, true},
		{"wide-25600x16", 25600, 16, 144, false, false},
		{"dfl-64x144x25600", 64, 144, 25600, false, false},
		{"convdw-256x256x4096", 256, 256, 4096, false, true},
		{"gemm-16x640x64", 16, 640, 64, false, false},
	}
	for _, c := range cases {
		lda, ldb := ldaFor(c.transA, c.m, c.k), ldbFor(c.transB, c.n, c.k)
		ah := make([]float32, c.m*c.k)
		bh := make([]float32, c.n*c.k)
		ab := benchBuffer(b, ah)
		bb := benchBuffer(b, bh)
		cb := benchBuffer(b, make([]float32, c.m*c.n))
		b.Run("own/"+c.name, func(b *testing.B) {
			b.ResetTimer()
			for b.Loop() {
				if err := GemmOwnF32(ab.Ptr(), bb.Ptr(), cb.Ptr(), c.m, c.n, c.k, c.transA, c.transB, lda, ldb, 1, 0); err != nil {
					b.Fatal(err)
				}
				if err := Sync(); err != nil {
					b.Fatal(err)
				}
			}
		})
		b.Run("cublas/"+c.name, func(b *testing.B) {
			if err := ensureCublas(); err != nil {
				b.Fatal(err)
			}
			b.ResetTimer()
			for b.Loop() {
				if err := gemm(cbSgemm, 4, ab.Ptr(), bb.Ptr(), cb.Ptr(), c.m, c.n, c.k, c.transA, c.transB, 1, 0); err != nil {
					b.Fatal(err)
				}
				if err := Sync(); err != nil {
					b.Fatal(err)
				}
			}
		})
	}
}

func requireGPUB(b *testing.B) {
	b.Helper()
	if err := Init(); err != nil {
		b.Skipf("GPU unavailable: %v", err)
	}
}

func benchBuffer(b *testing.B, v []float32) *Buffer {
	b.Helper()
	buf, err := NewBuffer(uint64(len(v)) * 4)
	if err != nil {
		b.Fatal(err)
	}
	b.Cleanup(func() { _ = buf.Free() })
	if err := buf.Write(F32Bytes(v)); err != nil {
		b.Fatal(err)
	}
	return buf
}
