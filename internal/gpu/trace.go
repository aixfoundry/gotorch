package gpu

import (
	"fmt"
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
	AreaGather                           // strided D2H run-walk
	AreaHook                             // GPU 分发入口（逐 op 形状/驻留）
	AreaAlloc                            // 设备分配/释放生命周期
	AreaFetch                            // D2H run 明细
)

var traceAreas TraceArea
var launchSync bool
var scribble, allocDiag bool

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
	fmt.Fprintf(os.Stderr, "CAPTURE-REJECT %s\n%s", what, buf[:n])
}
