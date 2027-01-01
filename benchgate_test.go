package gotorch

import (
	"testing"
)

// benchgate_test.go 存放 E1 CI 性能门禁专用的稳定基准集：只覆盖既有 benchmark
// 中"小而稳"的代表项，总 runtime 目标 ≤2 分钟，避免全量 bench 进 CI。
//
// 基准集选择理由：
//   - MatMul/ParallelMatMul：D6 并行内核主战场（1024³ 达 20-24×），门禁重点。
//   - ParallelSum：输出槽分块 reduce 的并行收益与回归哨兵。
//   - Add：纯元素级路径，对调度/分配开销最敏感（放大全局回归）。
//   - Backward：autograd 引擎端到端，覆盖反向图执行器。
//   - nn.Conv2d：nn 包 im2col+matmul 快路径，跨包代表。
//
// 噪声控制（见 tools/benchgate.sh）：固定 -benchtime 与 -count，job 环境固定
// GOGC/GOMAXPROCS。基线绑定单机型，不可跨机比较（见 testdata/bench/README）。
//
// runner 规格要求：门禁基线在本机（Ryzen 9 7950X, 32 线程）生成；shared
// runner 规格不可控，首期 CI 只用告警模式（BENCHGATE_WARN=1），待固定 runner
// 后再切阻塞模式并在同规格机型上重建基线。

// BenchmarkGateMatMul 对齐 BenchmarkParallelMatmulScaling 的 f64/1024/w0（自动
// worker 数）项：并行 matmul 的头部规模。
func BenchmarkGateMatMul(b *testing.B) {
	old := parallelWorkers
	parallelWorkers = 0
	defer func() { parallelWorkers = old }()
	a := benchTensor[float64](b, 1024, 1024)
	x := benchTensor[float64](b, 1024, 1024)
	for b.Loop() {
		_, _ = MatMul(a, x)
	}
}

// BenchmarkGateParallelSum 对齐 BenchmarkParallelSumScaling 的 f64/d-1/w0 项
// （尾维分块 reduce，缓存最友好的并行分支）。
func BenchmarkGateParallelSum(b *testing.B) {
	old := parallelWorkers
	parallelWorkers = 0
	defer func() { parallelWorkers = old }()
	x := benchTensor[float64](b, 4096, 1024)
	for b.Loop() {
		_, _ = Sum(x, -1)
	}
}

// BenchmarkGateAdd 对齐 BenchmarkAdd（256² f32 元素级）。
func BenchmarkGateAdd(b *testing.B) {
	a := benchTensor[float32](b, 256, 256)
	x := benchTensor[float32](b, 256, 256)
	for b.Loop() {
		_, _ = a.Add(x)
	}
}

// BenchmarkGateBackward 对齐 BenchmarkBackward（64² mm→mul→sum 反向链）。
func BenchmarkGateBackward(b *testing.B) {
	a := benchTensor[float64](b, 64, 64)
	w, err := Ones[float64](64, 64)
	if err != nil {
		b.Fatal(err)
	}
	_ = a.SetRequiresGrad(true)
	_ = w.SetRequiresGrad(true)
	for b.Loop() {
		y, _ := MatMul(a, w)
		m, _ := y.Mul(y)
		loss, _ := m.Sum()
		_ = loss.Backward(nil)
	}
}
