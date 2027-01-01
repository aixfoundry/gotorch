package gpu

import (
	"fmt"
	"io"

	igpu "github.com/aixfoundry/gotorch/internal/gpu"
)

// leak.go：census 水位增长率报警。DebugOn bundle 默认开（保守 8MiB/
// step）——每 step 边界（AllocStepBoundary 同点）采样 CensusResident，
// 滚动窗口线性拟合斜率超阈值即 Warn（`LEAK-ALARM step=… rate=+…MiB/
// step top=…`）。DebugOff 全关归零。单 goroutine 沿 profiler 先例。

// leakWindow 滚动采样窗口长度（步数）。
const leakWindow = 32

var (
	leakThreshold float64 // MiB/step；0 = 关
	leakSamples   []float64
	leakStep      int
	leakReported  bool // 一次报警后不再重复（斜率报警是水位定性，重复打点无增量）
)

// SetLeakAlarm 水位增长率阈值内部接线（bundle 开/关调用；阈值单位
// MiB/step，<=0 关）。
func SetLeakAlarm(mibPerStep float64) {
	leakThreshold = mibPerStep
	leakSamples = leakSamples[:0]
	leakStep, leakReported = 0, false
}

// leakNote step 边界采样（AllocStepBoundary 同点调用；关闭态一次比较）。
func leakNote(step int) {
	if leakThreshold <= 0 || leakReported {
		return
	}
	live, _ := igpu.CensusLiveBytes()
	leakSamples = append(leakSamples, float64(live)/(1<<20))
	if len(leakSamples) > leakWindow {
		leakSamples = leakSamples[1:]
	}
	leakStep = step
	if len(leakSamples) < leakWindow {
		return
	}
	rate := leakSlope(leakSamples)
	if rate > leakThreshold {
		leakReported = true
		fmt.Fprintf(gotorchSink(), "WARN leak-alarm area=alloc step=%d rate=%+.1fMiB/step threshold=%.1f window=%d\n",
			step, rate, leakThreshold, leakWindow)
	}
}

// leakSlope 最小二乘斜率（x = 0..n-1 步序）。
func leakSlope(xs []float64) float64 {
	n := float64(len(xs))
	if n < 2 {
		return 0
	}
	var sx, sy, sxx, sxy float64
	for i, y := range xs {
		x := float64(i)
		sx += x
		sy += y
		sxx += x * x
		sxy += x * y
	}
	d := n*sxx - sx*sx
	if d == 0 {
		return 0
	}
	return (n*sxy - sx*sy) / d
}

// gotorchSink 取统一诊断 sink（internal/gpu 的 sinkGetter 同源——gpu
// init 已把 DebugSink 接进去）。
func gotorchSink() io.Writer { return igpu.SinkGetter() }
