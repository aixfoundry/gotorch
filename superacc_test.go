package gotorch

import (
	"math"
	"math/rand"
	"sync"
	"testing"
)

// advF32 复用 f64 对抗模式（mmAdversarial 思路）生成 f32 归约数据。
func advF32(n int, seed uint64) []float32 {
	rnd := seed
	next := func() uint64 {
		rnd ^= rnd << 13
		rnd ^= rnd >> 7
		rnd ^= rnd << 17
		return rnd
	}
	v := make([]float32, n)
	for i := range v {
		switch int(next()) % 5 {
		case 0: // 符号交替相近量级（灾难性抵消敏感）
			s := float32(1 - float64(i&1)*2)
			v[i] = s * float32(1+math.Abs(math.Sin(float64(i+int(seed)))))
		case 1: // 强消减：v[i] ≈ -v[i+1]·(1+1e-7)
			if i%2 == 0 && i+1 < n {
				a := float32(1 + float64(i%7)*0.1)
				v[i] = a
				v[i+1] = -a * (1 + 1e-7)
			} else if i > 0 && v[i-1] != 0 {
				// 已由偶位填过
			}
		case 2: // 量级交错 1e-18..1e18（f32 域内 ±1e-30..±1e30）
			v[i] = float32(math.Pow(10, float64(int(next())%61)-30)) * float32(int(next())%2*2-1)
		case 3:
			v[i] = 0
		default: // 正常随机
			v[i] = float32(rand.New(rand.NewSource(int64(next()))).NormFloat64())
		}
	}
	return v
}

// TestSuperAccOrderIndependence: 任意分解顺序（串行/分块/多线程）必须
// 逐位一致；并与标量左折对照（合同变更点：允许不同）。
func TestSuperAccOrderIndependence(t *testing.T) {
	for _, n := range []int{1, 2, 1000, 100007} {
		v := advF32(n, uint64(n))
		// 串行基准
		var s0 SuperAcc
		for _, x := range v {
			s0.Add(x)
		}
		want := s0.Sum()
		// 分块（各块独立累加后合并，块序反转）
		for _, chunks := range []int{2, 7, 64} {
			accs := make([]SuperAcc, chunks)
			for i, x := range v {
				accs[i%chunks].Add(x)
			}
			var m SuperAcc
			for k := chunks - 1; k >= 0; k-- { // 反序合并
				m.Merge(&accs[k])
			}
			if got := m.Sum(); got != want {
				t.Fatalf("n=%d chunks=%d: %v != %v", n, chunks, got, want)
			}
		}
		// 多线程乱序
		var m2 SuperAcc
		var mu sync.Mutex
		var wg sync.WaitGroup
		for w := range 16 {
			wg.Add(1)
			go func(w int) {
				defer wg.Done()
				local := SuperAcc{}
				for i := w; i < n; i += 16 {
					local.Add(v[i])
				}
				mu.Lock()
				m2.Merge(&local)
				mu.Unlock()
			}(w)
		}
		wg.Wait()
		if got := m2.Sum(); got != want {
			t.Fatalf("n=%d multithread: %v != %v", n, got, want)
		}
	}
}

// TestSuperAccInfNaN pins inf/NaN propagation: input ±inf propagates;
// +inf + -inf → NaN (order-free). Finite overflow (1e30 f32 sums) is
// carried exactly in f64 bins — a documented contract improvement over
// the f32 left fold (which would spill to inf).
func TestSuperAccInfNaN(t *testing.T) {
	mk := func(vals ...float32) *SuperAcc {
		var s SuperAcc
		for _, v := range vals {
			s.Add(v)
		}
		return &s
	}
	x30 := float64(float32(1e30)) // f32 1e30 的精确存储值
	if v := mk(1e30, 1e30, 1).Sum(); v != x30*2+1 {
		t.Fatalf("exact finite overflow: %v", v)
	}
	if v := mk(float32(math.Inf(1)), 1).Sum(); !math.IsInf(v, 1) {
		t.Fatalf("+inf case: %v", v)
	}
	if v := mk(float32(math.Inf(1)), float32(math.Inf(-1))).Sum(); !math.IsNaN(v) {
		t.Fatalf("inf-inf case: %v", v)
	}
	var a, b SuperAcc
	a.Add(float32(math.Inf(1)))
	b.Add(float32(math.Inf(-1)))
	a.Merge(&b)
	if v := a.Sum(); !math.IsNaN(v) {
		t.Fatalf("merged inf-inf: %v", v)
	}
}

// BenchmarkSuperAcc: 顺序无关累加 vs 标量左折（vs 各档 SIMD 已否决）。
func BenchmarkSuperAcc(b *testing.B) {
	for _, n := range []int{1 << 16, 1 << 20} {
		r := rand.New(rand.NewSource(3))
		v := make([]float32, n)
		for i := range v {
			v[i] = float32(r.NormFloat64())
		}
		b.Run("scalar-fold", func(b *testing.B) {
			for b.Loop() {
				var d float32
				for _, x := range v {
					d += x
				}
				_ = d
			}
		})
		b.Run("superacc", func(b *testing.B) {
			for b.Loop() {
				var s SuperAcc
				for _, x := range v {
					s.Add(x)
				}
				_ = s.Sum()
			}
		})
		b.Run("superacc-par", func(b *testing.B) {
			for b.Loop() {
				var total SuperAcc
				ParallelFor(n, func(lo, hi int) {
					local := SuperAcc{}
					for i := lo; i < hi; i++ {
						local.Add(v[i])
					}
					local.mergeUnsafe(&total)
				})
				_ = total.Sum()
			}
		})
	}
}

// mergeUnsafe 无锁合并（调用方保证并行区间不相交后串行化合并——这里仅
// 基准用；生产版需按 bin 原子加或分桶）。
func (s *SuperAcc) mergeUnsafe(o *SuperAcc) { s.Merge(o) }
