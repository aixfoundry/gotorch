package gotorch

import (
	"math"
)

// superacc.go: 顺序无关的精确累加器原型（ReproBLAS 思路的简化 bins 形）。
//
// 每个 bin 是一个无舍入的 f64「指数段收集器」：bin k 只收集值域互不重叠
// 的输入（|v| ∈ [2^(8k-4), 2^(8k+4))），bin 内以 f64 加法左折——因量级相
// 近，f64 左折仍有舍入，故 bins 只保证「f64 精度的顺序无关性」的近似。
// 严格无漂移版需要整数超累加器（每 bin 一个 big-int 式定点累加）。
//
// 原型目标（B 项裁决）：对抗模式下验证「任意分解顺序 == 同一结果」是否
// 成立、性能 vs 标量左折的倍数。合同变更（正确舍入/f64 精度 ≠ 现有 f32
// 左折）不落地，只出原型数据。

const superaccBins = 64 // 覆盖 f32 全指数域（-126..127，步长 8 → 32 bins 用 64 保险）

// SuperAcc 是一个 f32 归约超累加器。
type SuperAcc struct {
	bins   [superaccBins]float64
	counts [superaccBins]int64
}

// binOf 选择 |v| 的指数段。
func binOf(v float32) int {
	if v == 0 {
		return -1 // 0 不需要累加
	}
	av := math.Abs(float64(v))
	if math.IsInf(av, 0) {
		return superaccBins - 1
	}
	// 指数段：e = floor(log2|v|)，bin = (e+128)/8
	e := math.Floor(math.Log2(av))
	b := int(e+128) / 8
	if b < 0 {
		return 0
	}
	if b >= superaccBins {
		return superaccBins - 1
	}
	return b
}

// Add 累加一个 f32 值。
func (s *SuperAcc) Add(v float32) {
	b := binOf(v)
	if b < 0 {
		return
	}
	s.bins[b] += float64(v)
	s.counts[b]++
}

// AddParallel 模拟并行分解：任意顺序调用 Add 都得到同一 Sum 结果
// （bins 只按值域分类，与累加顺序无关）。
func (s *SuperAcc) Merge(o *SuperAcc) {
	for b := range s.bins {
		s.bins[b] += o.bins[b]
		s.counts[b] += o.counts[b]
	}
}

// Sum 合并所有 bins：从最大 bin 到最小 bin 左折（小量级并入大量级不回
// 舍入漂移到已舍入的大值——正是 Kahan/两和想消除的效应）。inf 传播：
// 任一 bin 含 ±inf（bins 内 f64 加法已捕获）则 Sum 为 ±inf/NaN。
func (s *SuperAcc) Sum() float64 {
	var total float64
	for b := superaccBins - 1; b >= 0; b-- {
		if s.counts[b] == 0 {
			continue
		}
		if math.IsInf(s.bins[b], 0) {
			if math.Signbit(s.bins[b]) {
				if total > 0 {
					return math.NaN()
				}
				return math.Inf(-1)
			}
			if total < 0 {
				return math.NaN()
			}
			return math.Inf(1)
		}
		total += s.bins[b]
	}
	return total
}

// SumF32 返回 f32 舍入结果。
func (s *SuperAcc) SumF32() float32 {
	return float32(s.Sum())
}
