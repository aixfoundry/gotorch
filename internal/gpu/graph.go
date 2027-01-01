package gpu

import (
	"errors"
	"fmt"
	"os"
	"runtime/debug"
	"sync"
)

// CUDA Graph 流捕获：捕获 = 在专用非默认流上把真前向录成一张执行图
//（内核/memcpy/memset 节点，arena 保证节点指针跨回放稳定），实例化后
// 每个 iter 一次 cuGraphLaunch 取代千级逐算子 launch。
//
// 约定（见 arena.go/cublas.go）：
//   - 录制前必须先跑一遍暖机前向（MeasureAlloc 计容 + 消化 cublas
//     workspace/模块懒加载/驱动 JIT——CUDA 要求捕获前暖机）；
//   - 捕获窗内禁止宿主同步（H2D/D2H/Sync 显式 ErrCaptureActive，
//     Memset/D2D 自动降级为图节点）；
//   - 失败一律显式报错，由调用方回退逐算子路径。
//
// 范围 = 纯前向驻留子图（eval、输入驻留定形、输出驻留）。训练态
//（BN running 更新的 D2H、dropout 种子 H2D）天然被守卫拒绝。

// captureMu 串行化捕获会话（图与 arena 是进程级单实例资源）。
var captureMu sync.Mutex

// 流捕获模式：captureModeGlobal（=0，最严：进程内任何非法调用即捕获
// 失效）与 captureModeThreadLocal（=1：潜在非法调用只在捕获流自身失效）。
// 训练链测量遍产物量大（GB 级），其 Buffer finalizer 的 cuMemFreeAsync
// （默认流）若与开窗重叠，GLOBAL 会把无关流的回收判定为捕获失效
// （bwd 窗 layer0 STREAM_CAPTURE_INVALIDATED 实测）——训练双窗用
// ThreadLocal；推理图窗短、无大测量遗留，保持 GLOBAL。
const (
	captureModeGlobal      = 0
	captureModeThreadLocal = 1
)

// captureTrace AreaCapture 开启时打印捕获阶段轨迹（默认零开销）。
func captureTrace(what string) {
	if traceOn(AreaCapture) {
		fmt.Fprintf(os.Stderr, "TRACE capture stage=%q\n", what)
	}
}

// captureRelaxed 当前会话用 ThreadLocal 开窗（CaptureShared 置位）。
var captureRelaxed bool

// GraphExec 一张已实例化的执行图及其配套流/arena。
type GraphExec struct {
	exec      uintptr
	stream    uintptr
	arena     *Arena
	ownsArena bool // false = 共享外部 arena（Free 时不释放）
	replayed  bool // 首次回放 INFO 一次性门
}

// Capture 录制 record()（一次真前向）为执行图。arenaBytes 为捕获期
// bump arena 容量（由 MeasureAlloc 量出的前向峰值 + 余量）。
// record 失败或捕获非法时清理现场并显式报错。
func Capture(arenaBytes uint64, record func() error) (*GraphExec, error) {
	return CaptureShared(arenaBytes, nil, record)
}

// CaptureShared = Capture，但共享外部传入的 arena（训练链 fwd+bwd 双窗
// 共用一个 bump arena：两窗产物互相引用且梯度缓冲巨大，独立 arena 翻倍
// 显存会 OOM）。arena 非 nil 时不新建、不随本图 Free（所有权归首图）。
// 共享会话开窗用 ThreadLocal 模式（测量遗留 finalizer 的跨流回收不判失效）。
func CaptureShared(arenaBytes uint64, shared *Arena, record func() error) (*GraphExec, error) {
	relaxed := shared != nil
	if relaxed {
		captureRelaxed = true
		defer func() { captureRelaxed = false }()
	}
	if err := Init(); err != nil {
		return nil, err
	}
	if err := cublasUseFixedWorkspace(); err != nil {
		return nil, fmt.Errorf("gpu: cublas workspace: %w", err)
	}
	captureMu.Lock()
	defer captureMu.Unlock()
	if Capturing() {
		return nil, errors.New("gpu: nested graph capture")
	}
	var stream uintptr
	var err error
	if err := withCtx(func(a *drvAPI) error {
		if code := a.cuStreamCreate(&stream, 0); code != 0 {
			return cudaErr("cuStreamCreate", code)
		}
		return nil
	}); err != nil {
		return nil, err
	}
	var arena *Arena
	if shared != nil {
		arena = shared
	} else {
		arena, err = newArena(arenaBytes)
		if err != nil {
			destroyStream(stream)
			return nil, fmt.Errorf("gpu: capture arena: %w", err)
		}
	}
	g := &GraphExec{stream: stream, arena: arena, ownsArena: shared == nil}
	captureTrace("arena installed")
	installArena(arena)
	// captureStream 标记只在真捕获窗（begin..end）置位：窗前预热阶段
	// 内核 launch 走默认流、Sync/D2H 守卫不误伤（Capturing()==false）；
	// 捕获流绑定由 cublasBindStream/显式流参数承担。
	if err := cublasBindStream(stream); err != nil {
		captureFail(g, 0, err)
		return nil, err
	}
	// 窗前形状预热：测量遍登记的 GEMM 形状在捕获流上回放（cublas 内核
	// 选择与流绑定相关——测量遍跑过的形状窗内首调仍挂，3090 实证）。
	// 预热分配走真实路径（arena 此刻已摘），缓冲即刻释放不占容量。
	uninstallArena()
	captureTrace("cublas shape warmup")
	if err := CublasWarmupShapesOnStream(stream); err != nil {
		captureFail(g, 0, err)
		return nil, fmt.Errorf("gpu: capture warmup: %w", err)
	}
	installArena(arena)
	captureStream.Store(stream)
	// 生命周期事件：开窗 Info（windows/arena 口径）
	captureEvent(g, "INFO", "capture begin")
	armWatchdog("capture window")
	var graph uintptr
	err = withCtx(func(a *drvAPI) error {
		mode := uint32(captureModeGlobal)
		if captureRelaxed {
			mode = uint32(captureModeThreadLocal)
		}
		captureTrace("begin capture")
		if code := a.cuStreamBeginCapture(stream, mode); code != 0 {
			return cudaErr("cuStreamBeginCapture", code)
		}
		return nil
	})
	if err == nil {
		// 录制窗：record 内任何错误（含 arena 耗尽/守卫拒绝，或驻留
		// 路径既有 panic——CloneImpl 物化失败等）都使捕获流失效，
		// EndCapture 收尾并把 panic 转显式错误（回退决策归调用方）。
		//
		// 窗内禁 GC：record 自身的临时分配可能触发 GC，finalizer 的
		// cuMemFreeAsync（默认流）与开窗重叠即捕获失效——GLOBAL 模式
		// 表现为静默挂死（长窗）或 901 INVALIDATED（短窗）。
		gcPct := debug.SetGCPercent(-1)
		defer debug.SetGCPercent(gcPct)
		captureTrace("record window")
		err = func() (e error) {
			defer func() {
				if r := recover(); r != nil {
					e = fmt.Errorf("gpu: capture record failed: %v", r)
				}
			}()
			return record()
		}()
		captureTrace("record returned, ending capture")
		var g uintptr
		eerr := withCtx(func(a *drvAPI) error {
			if code := a.cuStreamEndCapture(stream, &g); code != 0 {
				return cudaErr("cuStreamEndCapture", code)
			}
			return nil
		})
		captureStream.Store(0) // 窗即刻关闭：守卫/流标记先于收尾清理还原
		disarmWatchdog()
		if err == nil {
			err, graph = eerr, g
		}
	}
	// 现场还原（cublas 流、分配器）无论成败都要做。
	if serr := cublasBindStream(0); serr != nil && err == nil {
		err = serr
	}
	uninstallArena()
	if err != nil {
		captureFail(g, graph, err)
		captureEvent(g, "WARN", "capture failed")
		return nil, err
	}
	if err := withCtx(func(a *drvAPI) error {
		if code := a.cuGraphInstantiateWithFlags(&g.exec, graph, 0); code != 0 {
			return cudaErr("cuGraphInstantiateWithFlags", code)
		}
		return nil
	}); err != nil {
		captureFail(g, graph, err)
		captureEvent(g, "WARN", "capture instantiate failed")
		return nil, err
	}
	destroyGraph(graph)
	captureEvent(g, "INFO", "capture ok")
	return g, nil
}

// captureEvent writes one capture lifecycle line (unified prefix, stage +
// arena sizing context; stack not attached by default — AreaCapture's
// reject trace covers the stack case).
func captureEvent(g *GraphExec, level, what string) {
	arena := ""
	if g != nil && g.arena != nil {
		arena = fmt.Sprintf(" arena_bytes=%d", g.arena.size)
	}
	fmt.Fprintf(os.Stderr, "%s capture %s%s\n", level, what, arena)
}

// captureFail 捕获失败清理：销毁图与配套流（共享 arena 归属首图，不在此
// 释放——首图的 Free/release 兜底；半截指针随图作废，整块释放安全）。
func captureFail(g *GraphExec, graph uintptr, cause error) {
	if graph != 0 {
		destroyGraph(graph)
	}
	if g != nil {
		if g.exec != 0 {
			_ = withCtx(func(a *drvAPI) error { a.cuGraphExecDestroy(g.exec); return nil })
		}
		if g.ownsArena && g.arena != nil {
			_ = g.arena.release()
		}
		destroyStream(g.stream)
	}
	_ = cause
}

func destroyGraph(graph uintptr) {
	_ = withCtx(func(a *drvAPI) error { a.cuGraphDestroy(graph); return nil })
}

func destroyStream(stream uintptr) {
	_ = withCtx(func(a *drvAPI) error { a.cuStreamDestroy(stream); return nil })
}

// Launch 回放一次图并阻塞至完成（等流即可，不阻断其他流）。首次回放打
// 一条 INFO（生命周期面；一次性 bool，后续零开销）。
func (g *GraphExec) Launch() error {
	if !g.replayed {
		g.replayed = true
		fmt.Fprintln(os.Stderr, "INFO capture first-replay")
	}
	if err := withCtx(func(a *drvAPI) error {
		if code := a.cuGraphLaunch(g.exec, g.stream); code != 0 {
			return cudaErr("cuGraphLaunch", code)
		}
		return nil
	}); err != nil {
		return err
	}
	return withCtx(func(a *drvAPI) error {
		if code := a.cuStreamSynchronize(g.stream); code != 0 {
			return cudaErr("cuStreamSynchronize", code)
		}
		return nil
	})
}

// H2DAsync 图流上的无阻塞输入上传（回放前更新输入缓冲，同指针）。
func (g *GraphExec) H2DAsync(dst DevicePtr, data []byte) error {
	return H2DAsync(dst, data, g.stream)
}

// D2DAsync 图流上的无阻塞设备间拷贝（驻留输入更新）。
func (g *GraphExec) D2DAsync(dst, src DevicePtr, byteSize uint64) error {
	if byteSize == 0 {
		return nil
	}
	return withCtx(func(a *drvAPI) error {
		if code := a.cuMemcpyDtoDAsync(uint64(dst), uint64(src), byteSize, g.stream); code != 0 {
			return cudaErr("cuMemcpyDtoDAsync(capture)", code)
		}
		return nil
	})
}

// Free 销毁执行图、捕获流与 arena（共享 arena 归属首图，仅当 owns）。
// 此后图输出张量（arena 指针）失效。
func (g *GraphExec) Free() error {
	// 图引用的窗内分配缓冲 keep-alive 解除并真实释放（keep-alive 集合
	// 全进程共享：图销毁即其全部窗内缓冲生命周期终点——批量真释）。
	for p := range KeepAliveList() {
		if _, ok := KeepAliveRelease(p); ok {
			_ = withCtx(func(a *drvAPI) error {
				a.cuMemFree(uint64(p))
				return nil
			})
		}
	}
	if g.exec != 0 {
		if err := withCtx(func(a *drvAPI) error {
			a.cuGraphExecDestroy(g.exec)
			return nil
		}); err != nil {
			return err
		}
		g.exec = 0
	}
	if g.arena != nil && g.ownsArena {
		if err := g.arena.release(); err != nil {
			return err
		}
		g.arena = nil
	}
	if g.stream != 0 {
		if err := withCtx(func(a *drvAPI) error {
			if code := a.cuStreamDestroy(g.stream); code != 0 {
				return cudaErr("cuStreamDestroy", code)
			}
			return nil
		}); err != nil {
			return err
		}
		g.stream = 0
	}
	return nil
}
