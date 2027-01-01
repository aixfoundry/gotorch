package gpu

import (
	"fmt"
	"io"
	"os"
	"runtime"
)

// trace.go：诊断区域开关（替代原 *_TRACE 单独 env）。gotorch 包级
// SetTrace 写入，internal/gpu 只读；单 goroutine 设计（引擎跑调用方
// goroutine）。关闭态各调用点一次函数调用内 bool 比较（原 env 版本同为
// 包级 bool，开销形态不变）。

// TraceArea is one diagnostic region bitmask (internal view; values match
// the gotorch package's exported constants — pinned by test).
type TraceArea uint32

// 区域位。
const (
	AreaCapture    TraceArea = 1 << iota // 捕获拒绝栈 + 捕获阶段
	AreaTrainGraph                       // CaptureTrainGraph 阶段行
	AreaLT                               // cublasLt plan 命中/未命中
	AreaHook                             // GPU 分发入口（逐 op 形状/驻留）
	AreaAlloc                            // 设备分配/释放生命周期
	AreaFetch                            // D2H run 明细
)

var traceAreas TraceArea
var launchSync bool
var scribble, allocDiag bool
var allocSummary bool

// allocAgg 聚合模式当前步累计（SetAllocSummary(true) 时 allocTrace 改
// 步边界聚合一行；单 goroutine 设计——引擎跑调用方 goroutine）。
var (
	aggAllocs, aggFrees int
	aggBytes, aggLive   uint64
	aggTop              string
	aggTopN             int
)

// SetAllocSummary 开关 alloc 事件聚合模式：开启时 Alloc/Free 不逐事件打
// 行，由 AllocStepBoundary 汇成一行
// `alloc_summary step=N allocs=… bytes=… frees=… live_delta=… top=…`。
func SetAllocSummary(on bool) { allocSummary = on }

// AllocStepBoundary 输出当前步的聚合行并清零（trainer step 边界接线；
// 聚合模式关闭时 no-op）。行落诊断 sink（SetSinkGetter 注册；internal/gpu
// 不得 import gotorch——init 由 gotorch/gpu 反向接线）。
func AllocStepBoundary(step int) {
	if !allocSummary {
		return
	}
	top := aggTop
	if top == "" {
		top = "-"
	}
	fmt.Fprintf(sinkOf(), "INFO alloc_summary area=alloc step=%d allocs=%d bytes=%d frees=%d live_delta=%+d top=%s\n",
		step, aggAllocs, aggBytes, aggFrees, int64(aggLive), top)
	aggAllocs, aggFrees, aggBytes, aggLive, aggTop, aggTopN = 0, 0, 0, 0, "", 0
}

// sinkGetter 诊断 sink getter（默认 stderr；gotorch/gpu init 注册）。
var sinkGetter func() io.Writer = func() io.Writer { return os.Stderr }

// SetSinkGetter 注册 sink getter（internal 包的 sink 反向接线点）。
func SetSinkGetter(fn func() io.Writer) { sinkGetter = fn }

func sinkOf() io.Writer { return sinkGetter() }

// SinkGetter 当前诊断 sink（gpu 包 leak-alarm 行同源落点）。
func SinkGetter() io.Writer { return sinkGetter() }

// SetTraceAreas 写入区域掩码（gotorch.SetTrace 调用）。
func SetTraceAreas(a TraceArea) { traceAreas = a }

// SetLaunchSync 开关逐内核 launch 后同步（诊断时序竞态用，性能红线）。
func SetLaunchSync(on bool) { launchSync = on }

// SetAllocDiagnostics 开关分配/释放追踪与 scribble（涂 0xAA）。
func SetAllocDiagnostics(trace, scribbleNew bool) {
	allocDiag = trace
	scribble = scribbleNew
	if scribble {
		allocDiag = true
	}
}

func traceOn(a TraceArea) bool { return traceAreas&a != 0 }

// allocDiagOn 分配/释放追踪开关（Alloc/Free 打点守卫）。
func allocDiagOn() bool { return allocDiag }

// scribbleOn2 新缓冲涂 0xAA 开关（buffer.go 守卫）。
func scribbleOn2() bool { return scribble }

// launchSyncOn 逐内核 launch 后同步开关（gemm/launch 守卫）。
func launchSyncOn() bool { return launchSync }

// captureTraceOn 捕获拒绝栈开关（captureReject 守卫）。
func captureTraceOn() bool { return traceOn(AreaCapture) }

// ltTraceOn cublasLt plan 行开关（ltMatmul 守卫）。
func ltTraceOn() bool { return traceOn(AreaLT) }

// captureRejectTrace 捕获拒绝时打印调用栈（AreaCapture）。
func captureRejectTrace(what string) {
	if !traceOn(AreaCapture) {
		return
	}
	buf := make([]byte, 4096)
	n := runtime.Stack(buf, false)
	fmt.Fprintf(os.Stderr, "TRACE capture reject what=%s\n%s", what, buf[:n])
}
