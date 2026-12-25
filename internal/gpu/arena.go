package gpu

import (
	"errors"
	"fmt"
	"sync"
	"sync/atomic"
)

// 捕获期内存契约：CUDA Graph 回放要求节点引用的显存地址跨回放稳定，
// 而逐算子路径每次前向都 Alloc/Free 新缓冲。捕获会话期间把全局分配器
// 切到 bump arena（顺序分配、Free 不回收），回放复用同一批指针；
// 耗尽显式报错，绝不静默回退（错值红线）。

var (
	// ErrCaptureActive 捕获窗内不支持的同步/宿主交互操作。
	ErrCaptureActive = errors.New("gpu: op illegal during CUDA graph capture")
	// ErrArenaExhausted 捕获 arena 容量不足（测量值失真，如数据相关分支）。
	ErrArenaExhausted = errors.New("gpu: capture arena exhausted")
)

// captureStream 当前捕获/回放流（0 = 未捕获，内核走 legacy 默认流）。
// atomic：每内核 launch 读取一次，不用锁。
var captureStream atomic.Uintptr

// Capturing 报告当前是否处于流捕获窗口。
func Capturing() bool { return captureStream.Load() != 0 }

// curStream 当前内核应排队的流（0 = 默认流）。
func curStream() uintptr { return captureStream.Load() }

// Arena 顺序分配的显存块（bump allocator）。
type Arena struct {
	base DevicePtr
	size uint64
	used uint64
}

const arenaAlign = 256 // 内核参数/向量加载的自然对齐

func newArena(bytes uint64) (*Arena, error) {
	p, err := Alloc(bytes) // 经 allocHook 非捕获态 → 真实 cuMemAlloc
	if err != nil {
		return nil, err
	}
	a := &Arena{base: p, size: bytes}
	arenaMu.Lock()
	arenas = append(arenas, a)
	arenaMu.Unlock()
	return a, nil
}

// bump 顺序分配 bytes 字节；耗尽显式报错。
func (a *Arena) bump(bytes uint64) (DevicePtr, error) {
	off := (a.used + arenaAlign - 1) &^ (arenaAlign - 1)
	if off+bytes > a.size {
		return 0, fmt.Errorf("%w: need %d bytes at offset %d of %d", ErrArenaExhausted, bytes, off, a.size)
	}
	a.used = off + bytes
	return a.base + DevicePtr(off), nil
}

// owns 报告 p 是否落在 arena 范围内（Free 时跳过 cuMemFree）。
func (a *Arena) owns(p DevicePtr) bool {
	return p >= a.base && p < a.base+DevicePtr(a.size)
}

// release 释放整块 arena 显存并注销所有权。
func (a *Arena) release() error {
	arenaMu.Lock()
	for i, x := range arenas {
		if x == a {
			arenas = append(arenas[:i], arenas[i+1:]...)
			break
		}
	}
	arenaMu.Unlock()
	return Free(a.base)
}

// arenaMu 保护 arenas 注册表与 allocHook 指针本身。
var (
	arenaMu   sync.Mutex
	arenas    []*Arena
	allocHook *allocMode
)

// allocMode 捕获会话的分配器状态：arena 非 nil = 捕获期接管分配；
// nil = 测量期只累计字节数（分配仍走真实路径，前向可正常执行）。
type allocMode struct {
	mu      sync.Mutex
	arena   *Arena
	measure uint64
}

// allocHookLoad 返回当前分配会话（nil = 常规路径）。
// AllocSessionState 报告会话态：active = 测量暖机或捕获窗进行中；
// measuring = 测量遍（H2D 合法，可上传宿主常量入暂存缓存）。
func AllocSessionState() (active, measuring bool) {
	h := allocHookLoad()
	if h == nil {
		return false, false
	}
	h.mu.Lock()
	defer h.mu.Unlock()
	return true, h.arena == nil
}

func allocHookLoad() *allocMode {
	arenaMu.Lock()
	defer arenaMu.Unlock()
	return allocHook
}

// AllocSession 报告捕获准备会话进行中（测量暖机或捕获窗）。组合路径
// （如 conv+BN+SiLU 融合的宿主 fold）须在测量与捕获两遍走同一算子
// 序列，否则测量容量失真。
func AllocSession() bool { return allocHookLoad() != nil }

// arenaOwned 报告指针归属存活 arena（Free 时短路）。
func arenaOwned(p DevicePtr) bool {
	arenaMu.Lock()
	defer arenaMu.Unlock()
	for _, a := range arenas {
		if a.owns(p) {
			return true
		}
	}
	return false
}

// MeasureAlloc 在 fn 执行期间累计全部显存分配字节数（分配仍走真实
// 路径，fn 内前向完整可执行）。用于捕获前一轮暖机定容 arena。
func MeasureAlloc(fn func() error) (uint64, error) {
	h := &allocMode{}
	arenaMu.Lock()
	allocHook = h
	arenaMu.Unlock()
	err := fn()
	arenaMu.Lock()
	allocHook = nil
	arenaMu.Unlock()
	h.mu.Lock()
	n := h.measure
	h.mu.Unlock()
	return n, err
}

// installArena 切换分配器到 bump arena（捕获窗内所有 Alloc 进 arena）。
func installArena(a *Arena) {
	arenaMu.Lock()
	allocHook = &allocMode{arena: a}
	arenaMu.Unlock()
}

// uninstallArena 恢复常规分配路径（arena 本体由 GraphExec 释放）。
func uninstallArena() {
	arenaMu.Lock()
	allocHook = nil
	arenaMu.Unlock()
}
