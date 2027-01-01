// Package gpu 提供纯 Go（purego 动态加载）的 CUDA Driver API 绑定与
// ElemVM PTX 字节码执行层。零 CGO；无 GPU 环境下 Init 返回
// ErrGPUNotAvailable，调用方回落 CPU 内核。
//
// 运行时要求：驱动提供 libcuda.so.1；GPU 为 compute_75+（Turing 起，
// PTX 经驱动 JIT 前向兼容新架构）。
package gpu

import (
	"errors"
	"fmt"
	"os"
	"runtime"
	"runtime/debug"
	"strings"
	"sync"
	"unsafe"

	"github.com/ebitengine/purego"
)

// ErrGPUNotAvailable 表示本机无法使用 CUDA（驱动缺失或 GPU 能力不足）。
var ErrGPUNotAvailable = errors.New("gpu: CUDA not available")

// Info 描述初始化后的 GPU 设备。
type Info struct {
	Count    int
	Name     string
	TotalMem uint64
}

// DevicePtr 是显存设备指针。
type DevicePtr uint64

// drvAPI 保存动态绑定的 CUDA Driver API 函数指针。
// 绑定清单参照 compute-cuda internal/driver（Apache-2.0），仅取首批所需。
type drvAPI struct {
	cuInit                   func(flags uint32) int32
	cuDeviceGetCount         func(count *int32) int32
	cuDeviceGet              func(dev *int32, ordinal int32) int32
	cuDeviceGetAttribute     func(pi *int32, attrib int32, dev int32) int32
	cuDeviceGetName          func(name *byte, length int32, dev int32) int32
	cuDeviceTotalMemV2       func(bytes *uint64, dev int32) int32
	cuDevicePrimaryCtxRetain func(pctx *uintptr, dev int32) int32
	cuCtxSetCurrent          func(ctx uintptr) int32
	cuCtxSynchronize         func() int32
	cuMemAlloc               func(dptr *uint64, byteSize uint64) int32
	cuMemFree                func(dptr uint64) int32
	cuMemFreeAsync           func(dptr uint64, stream uintptr) int32
	cuMemsetD8Async          func(dst uint64, uc byte, count uint64, stream uintptr) int32
	cuMemcpyHtoDAsync        func(dst uint64, src unsafe.Pointer, byteSize uint64, stream uintptr) int32
	cuMemcpyDtoDAsync        func(dst, src uint64, byteSize uint64, stream uintptr) int32
	cuMemcpyDtoHAsync        func(dst unsafe.Pointer, src uint64, byteSize uint64, stream uintptr) int32
	cuModuleLoadData         func(mod *uintptr, image unsafe.Pointer) int32
	cuModuleGetFunction      func(fn *uintptr, mod uintptr, name *byte) int32
	cuLaunchKernel           func(
		fn uintptr,
		gridX, gridY, gridZ uint32,
		blockX, blockY, blockZ uint32,
		sharedMemBytes uint32,
		stream uintptr,
		kernelParams unsafe.Pointer,
		extra unsafe.Pointer,
	) int32
	cuGetErrorName func(code int32, name **byte) int32
	// CUDA Graph（流捕获）绑定：捕获 = 在专用 stream 上录一遍真前向，
	// 实例化后单次 launch 回放（消逐算子 launch 开销）。
	cuStreamCreate              func(pStream *uintptr, flags uint32) int32
	cuStreamDestroy             func(stream uintptr) int32
	cuStreamSynchronize         func(stream uintptr) int32
	cuStreamBeginCapture        func(stream uintptr, mode uint32) int32
	cuStreamEndCapture          func(stream uintptr, pGraph *uintptr) int32
	cuStreamIsCapturing         func(stream uintptr, status *int32) int32
	cuGraphInstantiateWithFlags func(pExec *uintptr, graph uintptr, flags uint64) int32
	cuGraphLaunch               func(exec, stream uintptr) int32
	cuGraphExecDestroy          func(exec uintptr) int32
	cuGraphDestroy              func(graph uintptr) int32
}

var (
	drvOnce sync.Once
	drv     *drvAPI
	drvErr  error
	devInfo Info
	ctx     uintptr
)

// cudaErrCodeOOM cuMemAlloc 的 OOM 错误码（CUDA_ERROR_OUT_OF_MEMORY）。
const cudaErrCodeOOM = 2

func loadDriver() (*drvAPI, error) {
	lib, err := purego.Dlopen("libcuda.so.1", purego.RTLD_NOW)
	if err != nil {
		return nil, ErrGPUNotAvailable
	}
	a := &drvAPI{}
	for _, b := range []struct {
		dst  any
		name string
	}{
		{&a.cuInit, "cuInit"},
		{&a.cuDeviceGetCount, "cuDeviceGetCount"},
		{&a.cuDeviceGet, "cuDeviceGet"},
		{&a.cuDeviceGetAttribute, "cuDeviceGetAttribute"},
		{&a.cuDeviceGetName, "cuDeviceGetName"},
		{&a.cuDeviceTotalMemV2, "cuDeviceTotalMem_v2"},
		{&a.cuDevicePrimaryCtxRetain, "cuDevicePrimaryCtxRetain"},
		{&a.cuCtxSetCurrent, "cuCtxSetCurrent"},
		{&a.cuCtxSynchronize, "cuCtxSynchronize"},
		// 内存 API 必须绑 _v2 符号：未带后缀的 legacy 导出是 32 位 size 签名，
		// Go 传 uint64 会损坏参数（表现为 CUDA_ERROR_INVALID_CONTEXT）。
		{&a.cuMemAlloc, "cuMemAlloc_v2"},
		{&a.cuMemFree, "cuMemFree_v2"},
		{&a.cuMemFreeAsync, "cuMemFreeAsync"},   // CUDA 11.2+，流序释放
		{&a.cuMemsetD8Async, "cuMemsetD8Async"}, // 现代符号，无 legacy 分叉
		{&a.cuMemcpyHtoDAsync, "cuMemcpyHtoDAsync_v2"},
		{&a.cuMemcpyDtoDAsync, "cuMemcpyDtoDAsync_v2"},
		{&a.cuMemcpyDtoHAsync, "cuMemcpyDtoHAsync_v2"},
		{&a.cuModuleLoadData, "cuModuleLoadData"},
		{&a.cuModuleGetFunction, "cuModuleGetFunction"},
		{&a.cuLaunchKernel, "cuLaunchKernel"},
		{&a.cuGetErrorName, "cuGetErrorName"},
		// CUDA Graph：cuGraphInstantiate 有 legacy/_v2/WithFlags 三符号，
		// 绑 WithFlags（CUDA 11.4+ 稳定 3 参签名，规避 11/12 参数分叉）。
		{&a.cuStreamCreate, "cuStreamCreate"},
		{&a.cuStreamDestroy, "cuStreamDestroy"},
		{&a.cuStreamSynchronize, "cuStreamSynchronize"},
		{&a.cuStreamBeginCapture, "cuStreamBeginCapture"},
		{&a.cuStreamEndCapture, "cuStreamEndCapture"},
		{&a.cuStreamIsCapturing, "cuStreamIsCapturing"},
		{&a.cuGraphInstantiateWithFlags, "cuGraphInstantiateWithFlags"},
		{&a.cuGraphLaunch, "cuGraphLaunch"},
		{&a.cuGraphExecDestroy, "cuGraphExecDestroy"},
		{&a.cuGraphDestroy, "cuGraphDestroy"},
	} {
		purego.RegisterLibFunc(b.dst, lib, b.name)
	}
	return a, nil
}

// cudaErr 把 CUDA 错误码转成带错误名的 error。
func cudaErr(what string, code int32) error {
	msg := fmt.Sprintf("code %d", code)
	var name *byte
	if drv != nil && drv.cuGetErrorName(code, &name) == 0 && name != nil {
		msg = fmt.Sprintf("code %d (%s)", code, bytePtrString(name))
	}
	return fmt.Errorf("gpu: %s failed: %s", what, msg)
}

// bytePtrString 读 C 侧 NUL 结尾字符串（仅错误名/设备名，长度受限）。
func bytePtrString(p *byte) string {
	b := make([]byte, 0, 64)
	for i := 0; i < 256; i++ {
		c := *(*byte)(unsafe.Add(unsafe.Pointer(p), i))
		if c == 0 {
			break
		}
		b = append(b, c)
	}
	return string(b)
}

// Init 初始化 CUDA（幂等）：加载驱动、探测 0 号设备、保留主上下文。
// 不绑定线程：CUDA context 是 OS 线程局部的，绑定随每次 withCtx 完成。
// 无 GPU 或算力 <7.5 时返回 ErrGPUNotAvailable，调用方应回落 CPU。
func Init() error {
	drvOnce.Do(func() {
		a, err := loadDriver()
		if err != nil {
			drvErr = err
			return
		}
		if code := a.cuInit(0); code != 0 {
			drvErr = cudaErr("cuInit", code)
			return
		}
		var n int32
		if code := a.cuDeviceGetCount(&n); code != 0 || n < 1 {
			drvErr = ErrGPUNotAvailable
			return
		}
		var dev int32
		if code := a.cuDeviceGet(&dev, 0); code != 0 {
			drvErr = cudaErr("cuDeviceGet", code)
			return
		}
		// PTX 冻结在 compute_75，低于 Turing 的设备驱动无法 JIT。
		var major, minor int32
		const (
			attrCCMajor = 75 // CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR
			attrCCMinor = 76 // CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR
		)
		if code := a.cuDeviceGetAttribute(&major, attrCCMajor, dev); code != 0 {
			drvErr = cudaErr("cuDeviceGetAttribute(MAJOR)", code)
			return
		}
		if code := a.cuDeviceGetAttribute(&minor, attrCCMinor, dev); code != 0 {
			drvErr = cudaErr("cuDeviceGetAttribute(MINOR)", code)
			return
		}
		if major < 7 || (major == 7 && minor < 5) {
			drvErr = fmt.Errorf("%w: compute capability %d.%d < 7.5", ErrGPUNotAvailable, major, minor)
			return
		}
		name := make([]byte, 256)
		a.cuDeviceGetName(&name[0], int32(len(name)), dev)
		var total uint64
		a.cuDeviceTotalMemV2(&total, dev)
		var c uintptr
		if code := a.cuDevicePrimaryCtxRetain(&c, dev); code != 0 {
			drvErr = cudaErr("cuDevicePrimaryCtxRetain", code)
			return
		}
		drv, ctx = a, c
		devInfo = Info{Count: int(n), Name: bytePtrString(&name[0]), TotalMem: total}
	})
	return drvErr
}

// withCtx 在锁定 OS 线程并绑定主上下文后执行 fn。
// CUDA context 是 OS 线程局部的，而 Go goroutine 会自由迁移线程，
// 因此每次上下文相关操作都必须经由此包装（模式同 compute-cuda WithContext）。
func withCtx(fn func(a *drvAPI) error) error {
	if err := Init(); err != nil {
		return err
	}
	runtime.LockOSThread()
	defer runtime.UnlockOSThread()
	if code := drv.cuCtxSetCurrent(ctx); code != 0 {
		return cudaErr("cuCtxSetCurrent", code)
	}
	return fn(drv)
}

// GetInfo 返回已初始化设备的信息。
func GetInfo() Info { return devInfo }

// Available 报告 GPU 是否可用。首次调用触发幂等 Init（失败后缓存结果，
// 不重试硬件探测）。
func Available() bool { return Init() == nil }

// Sync 阻塞等待上下文所有工作完成。
// 首版每操作后同步以保证正确性；异步流水线后优化。
// 捕获窗内禁止（cuCtxSynchronize 非图捕获合法操作）。
func Sync() error {
	if Capturing() {
		return fmt.Errorf("%w: Sync", ErrCaptureActive)
	}
	return withCtx(func(a *drvAPI) error {
		if code := a.cuCtxSynchronize(); code != 0 {
			return cudaErr("cuCtxSynchronize", code)
		}
		return nil
	})
}

// livenessNoteAlloc 测量会话逐分配回调（ptr=真实指针、bytes=对齐后
// size）；gpu 包的 arena liveness 布局器注入（事件序号 = 调用序）。
// nil = 零开销。
var livenessNoteAlloc func(ptr DevicePtr, bytes uint64)

// livenessNoteUse 生命周期终点回调（Free 打点；键 = 测量遍真实指针）。
var livenessNoteUse func(ptr DevicePtr)

// SetLivenessNoteAlloc 注入分配事件回调（CaptureTrainGraph 测量遍）。
func SetLivenessNoteAlloc(fn func(ptr DevicePtr, bytes uint64)) { livenessNoteAlloc = fn }

// SetLivenessNoteUse 注入生命周期终点回调。
func SetLivenessNoteUse(fn func(ptr DevicePtr)) { livenessNoteUse = fn }

// census 存活驻留字节数口径（Alloc/Free 双打点；诊断常开）。
var (
	censusMu     sync.Mutex
	censusLive   = map[DevicePtr]uint64{}
	censusPeak   uint64
	censusResets int
)

// CensusLiveBytes 当前存活驻留字节与缓冲数（差分 = 步间累积诊断）。
func CensusLiveBytes() (uint64, int) {
	censusMu.Lock()
	defer censusMu.Unlock()
	var total uint64
	for _, b := range censusLive {
		total += b
	}
	if total > censusPeak {
		censusPeak = total
	}
	return total, len(censusLive)
}

// CensusPeakBytes 存活驻留峰值（单调；resets = ResetCensusPeak 次数）。
func CensusPeakBytes() (peak uint64, resets int) {
	censusMu.Lock()
	defer censusMu.Unlock()
	return censusPeak, censusResets
}

// ResetCensusPeak 峰值归零（分段测量口径：每段基准前调用）。
func ResetCensusPeak() {
	censusMu.Lock()
	censusPeak = 0
	censusResets++
	censusMu.Unlock()
}

// Alloc 分配显存并返回设备指针。捕获会话期间走 bump arena（回放间
// 指针必须稳定）；测量会话只计数不接管。常规路径先查缓冲池（Free 归
// 池的块按 size-class 同流复用——步间死亡的图缓冲在下一次同粒度分配
// 处复用，显存水位不随步数累积）。
func Alloc(bytes uint64) (DevicePtr, error) {
	var measAlign uint64
	if h := allocHookLoad(); h != nil {
		// bump 在锁外：续块路径 appendChunk 要重入 hook 锁恢复 arena
		// 快照（Go mutex 不可重入，持锁 bump 在 chunk 满时自死锁——
		// 窗内静默挂死实证）。捕获会话由 captureMu 串行、record 单
		// goroutine，bump 无并发者。
		h.mu.Lock()
		arena := h.arena
		if arena == nil {
			// 测量口径与 arena bump 同一 256B 对齐——按原始字节计容
			// 会在千级分配下少算对齐膨胀，捕获期必然 ErrArenaExhausted。
			measAlign = (bytes + arenaAlign - 1) &^ (arenaAlign - 1)
			h.measure += measAlign
		}
		h.mu.Unlock()
		if arena != nil {
			return arena.bump(bytes)
		}
	}
	var p uint64
	err := withCtx(func(a *drvAPI) error {
		if code := a.cuMemAlloc(&p, bytes); code != 0 {
			if code == cudaErrCodeOOM {
				return cudaErrOOM{}
			}
			return cudaErr("cuMemAlloc", code)
		}
		return nil
	})
	// census：存活驻留字节数（诊断口径，常开；差分 = 步间累积）
	if err == nil {
		censusMu.Lock()
		censusLive[DevicePtr(p)] = bytes
		censusMu.Unlock()
	}
	var oom cudaErrOOM
	if errors.As(err, &oom) {
		fmt.Fprintf(os.Stderr, "WARN alloc oom-retry bytes=%d\n", bytes)
		// OOM 重试：训练链大量小 Buffer 经 finalizer 回收，高速执行
		// 下 GC 滞后会显著抬高在途显存峰值（16s/step 时代 GC 有充分
		// 时间消化；~1s/step 后 v10n b16 首次触顶）。强制回收后重试
		// 一次；真容量不足仍如实报错。
		runtime.GC()
		debug.FreeOSMemory()
		err = withCtx(func(a *drvAPI) error {
			if code := a.cuMemAlloc(&p, bytes); code != 0 {
				return cudaErr("cuMemAlloc", code)
			}
			return nil
		})
		if err != nil {
			fmt.Fprintf(os.Stderr, "ERROR alloc oom-final bytes=%d err=%v\n", bytes, err)
		}
	}
	allocTrace("alloc", DevicePtr(p), bytes)
	if measAlign != 0 && err == nil && livenessNoteAlloc != nil {
		livenessNoteAlloc(DevicePtr(p), measAlign)
	}
	return DevicePtr(p), err
}

// cudaErrOOM Alloc 的 OOM 标记错误（内部触发 GC+FreeOSMemory 重试）。
type cudaErrOOM struct{}

func (cudaErrOOM) Error() string { return "gpu: cuMemAlloc failed: out of memory" }

// allocTrace 分配/释放追踪行（SetAllocDiagnostics 开关，AreaAlloc 域）：
// 定位显存块生命周期竞态用，默认零开销。SetAllocSummary(true) 时改累计
// （AllocStepBoundary 步边界汇一行）。
func allocTrace(kind string, p DevicePtr, bytes uint64) {
	if allocSummary {
		pc, _, _, _ := runtime.Caller(2)
		fn := runtime.FuncForPC(pc)
		name := "?"
		if fn != nil {
			if i := strings.LastIndexByte(fn.Name(), '/'); i >= 0 {
				name = fn.Name()[i+1:]
			} else {
				name = fn.Name()
			}
		}
		switch kind {
		case "alloc":
			aggAllocs++
			aggBytes += bytes
			aggLive += bytes
		case "free":
			aggFrees++
			aggLive -= bytes
		}
		if name != aggTop {
			if aggTop == "" {
				aggTop, aggTopN = name, 1
			} else if kind == "alloc" {
				aggTopN++
				if aggTopN > 4096 { // 简易主频守卫：不无限漂移
					aggTop, aggTopN = name, 1
				}
			}
		}
		return
	}
	if !allocDiagOn() {
		return
	}
	pc, _, _, _ := runtime.Caller(2)
	fn := runtime.FuncForPC(pc)
	name := "?"
	if fn != nil {
		name = fn.Name()
	}
	fmt.Fprintf(os.Stderr, "TRACE alloc op=%s ptr=%d bytes=%d from=%s\n", kind, uint64(p), bytes, name)
}

// Free 释放显存。arena 拥有的指针（捕获图驻留内存）不真正释放——
// 图回放引用这些地址，生命周期归 GraphExec.Free。
//
// 普通指针走流序释放（cuMemFreeAsync on 默认流）：逐算子路径的内核
// launch 不同步，仍可能引用待释放块；立即 cuMemFree 是 use-after-free
// （复现为间歇 cuMemcpyDtoDAsync INVALID_VALUE / 段错误）。驱动不支持
// FreeAsync 时退回立即释放（旧行为）。
// captureFreeQueue 捕获会话期的显存释放延迟队列：窗内一切 Free
// （显式与 finalizer 路径同源）只入队不真释放——cuMemFreeAsync 在
// 捕获流/默认流上都会使开着的窗失效（901 INVALIDATED）或与其竞态
// （窗内静默挂死族）。窗关闭后的排空点（TrainGraph 窗间排空、
// capture 尾部）统一 cuMemFree。
var (
	captureFreeMu    sync.Mutex
	captureFreeQueue []DevicePtr
	// captureKeepAlive 实例化图引用的设备缓冲 keep-alive 集合（窗内
	// NewBuffer 分配的图中间缓冲——回放重写它们；排空时跳过集合内块，
	// 延迟到图 Free 时随 GraphExec 释放）。
	captureKeepAlive = map[DevicePtr]uint64{}
)

// CaptureKeepAlive 登记窗内分配的设备块为图引用（排空豁免）。
func CaptureKeepAlive(p DevicePtr, bytes uint64) {
	captureFreeMu.Lock()
	captureKeepAlive[p] = bytes
	captureFreeMu.Unlock()
}

// KeepAliveRelease 解除登记并返回字节数——图 Free 时真实释放用。
func KeepAliveRelease(p DevicePtr) (uint64, bool) {
	captureFreeMu.Lock()
	defer captureFreeMu.Unlock()
	b, ok := captureKeepAlive[p]
	delete(captureKeepAlive, p)
	return b, ok
}

// KeepAliveList 全量快照（图 Free 批量真实释放用）。
func KeepAliveList() map[DevicePtr]uint64 {
	captureFreeMu.Lock()
	defer captureFreeMu.Unlock()
	out := make(map[DevicePtr]uint64, len(captureKeepAlive))
	for p, b := range captureKeepAlive {
		out[p] = b
	}
	return out
}

// DrainCaptureFrees 真实释放捕获会话期入队的显存块（窗关闭后排空；
// 必须在 capture 流/默认流无在途引用时调用——调用方负责 Sync）。
// 非 capture 会话调用为 no-op 语义兜底（队列空即无事）。
func DrainCaptureFrees() {
	captureFreeMu.Lock()
	q := captureFreeQueue
	captureFreeQueue = nil
	captureFreeMu.Unlock()
	if len(q) == 0 {
		return
	}
	withCtx(func(a *drvAPI) error {
		for _, p := range q {
			// keep-alive 块跳过（实例化图引用它们——回放重写；
			// 图 Free 时随 GraphExec 真实释放）
			if _, ka := captureKeepAlive[p]; ka {
				continue
			}
			if a.cuMemFree(uint64(p)) != 0 {
				break
			}
		}
		return nil
	})
}

func Free(p DevicePtr) error {
	allocTrace("free", p, 0)
	if livenessNoteUse != nil && p != 0 {
		livenessNoteUse(p)
	}
	censusMu.Lock()
	delete(censusLive, p)
	censusMu.Unlock()
	if arenaOwned(p) {
		return nil
	}
	// 捕获会话期释放入队：窗内 cuMemFreeAsync 使窗失效（901）或与其
	// 竞态挂死——队列延迟到窗关闭后排空（captureFreeQueue 语义）。
	if Capturing() {
		captureFreeMu.Lock()
		captureFreeQueue = append(captureFreeQueue, p)
		captureFreeMu.Unlock()
		return nil
	}
	return withCtx(func(a *drvAPI) error {
		if a.cuMemFreeAsync != nil {
			if code := a.cuMemFreeAsync(uint64(p), 0); code == 0 {
				return nil
			}
		}
		if code := a.cuMemFree(uint64(p)); code != 0 {
			return cudaErr("cuMemFree", code)
		}
		return nil
	})
}

// Memset8 将 dst 起始 count 字节置为 v 并阻塞至完成。
// 捕获窗内改为 capture stream 上的异步 memset（成为图 memset 节点，
// 回放每 iter 重放清零——zerosResident/Cat 依赖此语义）；窗内异步
// memset 不阻塞，宿主随后读取需经 Sync/D2H 的同步点保证可见。
func Memset8(dst DevicePtr, v byte, count uint64) error {
	if s := curStream(); s != 0 {
		return withCtx(func(a *drvAPI) error {
			if code := a.cuMemsetD8Async(uint64(dst), v, count, s); code != 0 {
				return cudaErr("cuMemsetD8Async(capture)", code)
			}
			return nil
		})
	}
	return withCtx(func(a *drvAPI) error {
		if code := a.cuMemsetD8Async(uint64(dst), v, count, 0); code != 0 {
			return cudaErr("cuMemsetD8Async", code)
		}
		if code := a.cuCtxSynchronize(); code != 0 {
			return cudaErr("cuCtxSynchronize", code)
		}
		return nil
	})
}

// H2D 阻塞拷贝主机数据到显存。data 长度不得超过分配大小。
// D2D 设备间拷贝（stream 0，阻塞至完成）。捕获窗内改为 capture stream
// 异步拷贝（图 memcpy 节点），同步点收敛到捕获后的 D2H/Sync。
func D2D(dst, src DevicePtr, byteSize uint64) error {
	if byteSize == 0 {
		return nil
	}
	stream := curStream()
	return withCtx(func(a *drvAPI) error {
		if code := a.cuMemcpyDtoDAsync(uint64(dst), uint64(src), byteSize, stream); code != 0 {
			return cudaErr("cuMemcpyDtoDAsync", code)
		}
		if stream != 0 { // 捕获窗：异步，不做 ctx 同步
			return nil
		}
		if code := a.cuCtxSynchronize(); code != 0 {
			return cudaErr("cuCtxSynchronize", code)
		}
		return nil
	})
}

// captureReject 捕获拒绝：AreaCapture 开启时附调用栈（定位不可图段）。
func captureReject(what string) error {
	captureRejectTrace(what)
	return fmt.Errorf("%w: %s", ErrCaptureActive, what)
}

func H2D(dst DevicePtr, data []byte) error {
	if len(data) == 0 {
		return nil
	}
	if Capturing() {
		return captureReject("H2D（宿主数据不可入图，输入更新走回放前的 H2DAsync）")
	}
	return withCtx(func(a *drvAPI) error {
		if code := a.cuMemcpyHtoDAsync(uint64(dst), unsafe.Pointer(unsafe.SliceData(data)), uint64(len(data)), 0); code != 0 {
			return cudaErr("cuMemcpyHtoDAsync", code)
		}
		if code := a.cuCtxSynchronize(); code != 0 {
			return cudaErr("cuCtxSynchronize", code)
		}
		return nil
	})
}

// H2DAsync 无阻塞上传（显式指定流）——图回放前更新输入缓冲用。
func H2DAsync(dst DevicePtr, data []byte, stream uintptr) error {
	if len(data) == 0 {
		return nil
	}
	return withCtx(func(a *drvAPI) error {
		if code := a.cuMemcpyHtoDAsync(uint64(dst), unsafe.Pointer(unsafe.SliceData(data)), uint64(len(data)), stream); code != 0 {
			return cudaErr("cuMemcpyHtoDAsync(capture)", code)
		}
		return nil
	})
}

// D2H 阻塞拷贝显存数据到主机。捕获窗内禁止（宿主回读非法）。
func D2H(dst []byte, src DevicePtr) error {
	if len(dst) == 0 {
		return nil
	}
	if Capturing() {
		return captureReject("D2H（宿主回读不可入图）")
	}
	return withCtx(func(a *drvAPI) error {
		if code := a.cuMemcpyDtoHAsync(unsafe.Pointer(unsafe.SliceData(dst)), uint64(src), uint64(len(dst)), 0); code != 0 {
			return cudaErr("cuMemcpyDtoHAsync", code)
		}
		if code := a.cuCtxSynchronize(); code != 0 {
			return cudaErr("cuCtxSynchronize", code)
		}
		return nil
	})
}

// LoadModule 从 PTX 镜像加载 module（cuModuleLoadData 经驱动 JIT）。
// module 常驻进程生命周期，不做 unload（规避 INVALID_CONTEXT 回收问题）。
func LoadModule(image []byte) (uintptr, error) {
	var mod uintptr
	err := withCtx(func(a *drvAPI) error {
		if code := a.cuModuleLoadData(&mod, unsafe.Pointer(unsafe.SliceData(image))); code != 0 {
			return cudaErr("cuModuleLoadData", code)
		}
		return nil
	})
	return mod, err
}

// GetFunction 从 module 取内核入口。
func GetFunction(mod uintptr, name string) (uintptr, error) {
	var fn uintptr
	err := withCtx(func(a *drvAPI) error {
		if code := a.cuModuleGetFunction(&fn, mod, cStringPtr(name)); code != 0 {
			return cudaErr("cuModuleGetFunction("+name+")", code)
		}
		return nil
	})
	return fn, err
}

// Launch 以 kernelParams（void* 数组，每项指向实参存储）异步启动内核。
// 大结构体（如 ElemVMProgram）经参数数组按值传递，绕开 Go 侧 ABI 编组。
//
// 不做每 op 同步：内核排 stream 0 队列按序执行，同步点收敛到数据搬运
// （H2D/D2H 阻塞拷贝）。基准（RTX 3090）显示每 op sync 的 launch 开销
// ~15µs，SGD 24×1M 逐参数路径 924µs 里大半是它。释放侧的流序化见 Free。
func Launch(fn uintptr, gridDim, blockDim [3]uint32, sharedMem uint32, args []unsafe.Pointer) error {
	// 空任务（grid x 维 0 → 0 个输出元素）是合法 no-op：cuLaunchKernel
	// 对 grid 维 0 返回 INVALID_VALUE，各内核包装按 total=(n+255)/256 计
	// grid 无法自行避免。本仓全部调用为 {grid,1,1} 一维布局；blockDim 0
	// 仍由驱动报错（真配置错误）。
	if gridDim[0] == 0 {
		return nil
	}
	stream := curStream()
	journalNote(fn, gridDim, blockDim, sharedMem, stream)
	err := withCtx(func(a *drvAPI) error {
		var params unsafe.Pointer
		if len(args) > 0 {
			params = unsafe.Pointer(unsafe.SliceData(args))
		}
		if code := a.cuLaunchKernel(fn, gridDim[0], gridDim[1], gridDim[2],
			blockDim[0], blockDim[1], blockDim[2], sharedMem, stream, params, nil); code != 0 {
			return cudaErr("cuLaunchKernel", code)
		}
		return nil
	})
	if err != nil {
		journalDump() // CUDA error 返回路径自动附最近 launch 记录
	}
	if err == nil && launchSyncOn() {
		// 调试：逐启动同步——异步窗口会把 ILLEGAL_ADDRESS 挪到后面的
		// 首个同步点，定位坏内核时打开
		if serr := Sync(); serr != nil {
			return serr
		}
	}
	return err
}

func cStringPtr(s string) *byte {
	b := append([]byte(s), 0)
	return unsafe.SliceData(b)
}
