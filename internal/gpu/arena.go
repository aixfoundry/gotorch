package gpu

import (
	"errors"
	"fmt"
	"os"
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

// Arena 顺序分配的显存块（bump allocator）。capture 训练链 fwd+bwd 的
// 单窗容量可达 10-20GB：单块 cuMemAlloc 受驱动碎片化约束（连续大块分配
// 失败），Arena 按 chunk 链式补块——bump 满当前块时申请新块续接，逻辑
// 上仍是单一顺序地址序列（每 chunk 内偏移；跨 chunk 语义由 owns/遍历保）。
// liveness 复用模式（offsets 非 nil）：bump 改为查表——第 n 次分配落到
// 布局器的压缩 offset（容量 = peak 而非 sum）；序列由测量遍保证一致。
type Arena struct {
	base    DevicePtr // 首 chunk 基址（owns 快路径与日志用）
	chunks  []DevicePtr
	chunkSz uint64
	size    uint64   // chunks[0] 容量（日志/兼容）
	used    uint64   // 逻辑总用量（跨 chunk 累计）
	cur     int      // 当前 chunk 下标
	curOff  uint64   // 当前 chunk 内偏移
	offsets []uint64 // liveness 布局查表（nil = 纯 bump）；元素 ^0 = 独占段 bump 位
	seq     int      // 查表模式下已服务的分配序号
	// capture 窗内专属分配区（WinAlloc）：窗内 Backward 的分配不经
	// 测量遍 death 压缩（death 观测来自 finalizer 时机不可靠），独立
	// 顺序 bump；窗关闭随 captureFreeQueue 排空语义整块释放。
	winChunks []DevicePtr
	winCur    int
	winOff    uint64
	winCap    uint64 // win 区总预算（测量遍 bwd 实测×1.1）
}

const arenaAlign = 256 // 内核参数/向量加载的自然对齐

// arenaChunkSize 单 chunk 容量：足够少分配调用（GB 级链 72 个 chunk），
// 又避开驱动对超大连续块的分配失败。
const arenaChunkSize = 1 << 30 // 1 GiB

func newArena(bytes uint64) (*Arena, error) {
	a := &Arena{chunkSz: arenaChunkSize}
	if bytes <= arenaChunkSize {
		// 小 arena 保持单块（推理图语义与容量如实）
		p, err := Alloc(bytes)
		if err != nil {
			return nil, err
		}
		a.chunks = []DevicePtr{p}
		a.base, a.size, a.curOff = p, bytes, 0
		arenaMu.Lock()
		arenas = append(arenas, a)
		arenaMu.Unlock()
		return a, nil
	}
	// 大 arena：按 chunk 链式分配（总容量按调用方测量值一次性到位——
	// 捕获窗内 bump 续块会走 arena 接管的 Alloc 递归，非法）。
	n := (bytes + arenaChunkSize - 1) / arenaChunkSize
	for range n {
		if err := a.appendChunk(); err != nil {
			_ = a.release()
			return nil, err
		}
	}
	a.cur = 0 // 预分配从头填：cur 停在末块会让 bump 立即续块（窗内
	// cuMemAlloc 非法 → 驱动挂死；且 0..n-2 块闲置）
	a.base = a.chunks[0]
	arenaMu.Lock()
	arenas = append(arenas, a)
	arenaMu.Unlock()
	return a, nil
}

// appendChunkFor 独立新块分配（窗外非捕获分配专用：不占查表布局
// 空间，不切当前块）。
func (a *Arena) appendChunkFor(bytes uint64) (DevicePtr, error) {
	p, err := Alloc(bytes)
	if err != nil {
		return 0, err
	}
	a.chunks = append(a.chunks, p)
	return p, nil
}

// appendChunk 申请新 chunk 并切换当前块。绕过分配 hook 直呼真实路径：
// 捕获窗内 bump 续块若走 Alloc 会被 hook 再路由回 bump——无限递归
// （fwd 捕获窗首次续块即挂死，GOTORCH_TRAINGRAPH_TRACE 实证）。
// 续块是真实 cuMemAlloc：捕获窗内它不经流、图节点不引用分配调用本身，
// 合法（被捕获的只有内核/memcpy 节点）。
func (a *Arena) appendChunk() error {
	h := allocHookLoad()
	if h != nil {
		h.mu.Lock()
		savedArena := h.arena
		h.arena = nil
		h.mu.Unlock()
		p, err := Alloc(a.chunkSz)
		h.mu.Lock()
		h.arena = savedArena
		h.mu.Unlock()
		if err != nil {
			return err
		}
		a.chunks = append(a.chunks, p)
		a.cur = len(a.chunks) - 1
		a.curOff = 0
		return nil
	}
	p, err := Alloc(a.chunkSz)
	if err != nil {
		return err
	}
	a.chunks = append(a.chunks, p)
	a.cur = len(a.chunks) - 1
	a.curOff = 0
	return nil
}

// NewArenaForCapture 预建捕获 arena（训练链 fwd+bwd 双窗共享；CaptureShared
// attach）。须显式 Release 释放。
func NewArenaForCapture(bytes uint64) (*Arena, error) {
	a, err := newArena(bytes)
	if err != nil {
		return nil, err
	}
	// 窗内专属区首 chunk 预建（capture 窗内分配走 WinAlloc——窗内
	// Backward 的分配不经测量遍 death 压缩）。
	p, err := Alloc(a.chunkSz)
	if err != nil {
		_ = a.release()
		return nil, err
	}
	a.winChunks = append(a.winChunks, p)
	return a, nil
}

// SetLivenessOffsets 挂 liveness 压缩布局表（查表 bump；表序 = 测量遍
// 分配序，两遍序列一致由捕获契约保证）。
func (a *Arena) SetLivenessOffsets(offsets []uint64) {
	a.offsets = offsets
	a.seq = 0
}

// SetWinCapacity 设置 capture 窗内专属区总预算（测量遍 bwd 实测×1.1；
// bump 续块按剩余预算精确切分）。须在窗开前调用。
func (a *Arena) SetWinCapacity(bytes uint64) { a.winCap = bytes }

// DetachLiveness 解除布局表挂载（图实例化后调用——此后该 arena 的
// 分配（若有）走顺序 bump；残留查表 seq 会让非 capture 分配落错位）。
func (a *Arena) DetachLiveness() {
	a.offsets = nil
	a.seq = 0
}

// Release 释放 NewArenaForCapture 预建的 arena。
func (a *Arena) Release() error { return a.release() }

// Seq 报告 liveness 查表已消费的分配数（诊断：与布局表长度对照，
// 捕获遍分配序与测量遍一一对应的对账口径）。
func (a *Arena) Seq() int { return a.seq }

// bump 顺序分配 bytes 字节；耗尽显式报错（大 arena 自动续块）。
// liveness 查表模式：第 seq 次分配落布局 offset（跨 chunk 布局要求
// 单 chunk 覆盖——peak ≤ chunkSz 时单块成立；表内 ^0 = 独占段用 bump 位）。
func (a *Arena) bump(bytes uint64) (DevicePtr, error) {
	// capture 窗内分配走窗内专属区（WinAlloc）：窗内 Backward 的分配
	// 不经测量遍 death 压缩（death 观测来自 finalizer 时机不可靠），
	// 也不占布局表位（表位 = 测量遍分配序，窗内分配序与测量遍在
	// Backward 展开处发散）。
	if Capturing() && a.winChunks != nil {
		if bytes > a.chunkSz {
			// 大块直呼独立新块（不占 bump 水位；Backward 的 2GB 级
			// 单分配）。分配必须绕 hook（hook 路由回 bump→本分支→
			// appendChunkFor→无限递归）。
			h := allocHookLoad()
			if h != nil {
				h.mu.Lock()
				savedArena := h.arena
				h.arena = nil
				h.mu.Unlock()
				np, nerr := Alloc(bytes)
				h.mu.Lock()
				h.arena = savedArena
				h.mu.Unlock()
				if nerr != nil {
					return 0, fmt.Errorf("%w: win large alloc: %v", ErrArenaExhausted, nerr)
				}
				a.winChunks = append(a.winChunks, np)
				return np, nil
			}
		}
		off := (a.winOff + arenaAlign - 1) &^ (arenaAlign - 1)
		if off+bytes > a.chunkSz {
			// 续块容量 = winCap 剩余预算精确切分（测量遍 bwd 实测×1.1，
			// NewArenaForCapture 已按 winCap 预建首块）——精确预算消除
			// 递增扩容在高水位的峰值交错（b16 OOM 根因）。续块绕过分配
			// hook（hook 会路由回 bump——无限递归）。
			remain := uint64(0)
			if a.winCap > a.winOff {
				remain = a.winCap - a.winOff
			}
			winChunkSz := uint64(2) << 30 // 固定 2GB 大块（减续块次数）
			if winChunkSz > remain {
				winChunkSz = remain
			}
			if winChunkSz < bytes {
				// 预算耗尽：硬失败（静默超预算会让显存峰值不可控——
				// 22GB OOM 实证）
				return 0, fmt.Errorf("%w: win budget exhausted (need %d, remain %d)", ErrArenaExhausted, bytes, remain)
			}
			h := allocHookLoad()
			var p DevicePtr
			allocWinChunk := func() (DevicePtr, error) {
				if h == nil {
					return Alloc(winChunkSz)
				}
				h.mu.Lock()
				savedArena := h.arena
				h.arena = nil
				h.mu.Unlock()
				ptr, aerr := Alloc(winChunkSz)
				h.mu.Lock()
				h.arena = savedArena
				h.mu.Unlock()
				return ptr, aerr
			}
			p, aerr := allocWinChunk()
			if aerr != nil {
				// OOM 兜底：排空捕获期延迟释放队列（队列块语义=「本窗
				// 不再使用」——无在途引用，排空安全），然后以独立新块
				// 追加 win 区（appendChunkFor 不经 bump/hook）。
				DrainCaptureFrees()
				np, nerr := a.appendChunkFor(winChunkSz)
				if nerr != nil {
					return 0, fmt.Errorf("%w: win chunk alloc: %v", ErrArenaExhausted, nerr)
				}
				a.winChunks = append(a.winChunks, np)
				a.winCur = len(a.winChunks) - 1
				off = 0
				a.winOff += (bytes + arenaAlign - 1) &^ (arenaAlign - 1)
				return a.winChunks[a.winCur] + DevicePtr(off), nil
			} else {
				pp, aerr := Alloc(winChunkSz)
				if aerr != nil {
					return 0, fmt.Errorf("%w: win chunk alloc: %v", ErrArenaExhausted, aerr)
				}
				p = pp
			}
			a.winChunks = append(a.winChunks, p)
		}
		a.winCur = len(a.winChunks) - 1
		a.winOff += (bytes + arenaAlign - 1) &^ (arenaAlign - 1)
		fmt.Fprintf(os.Stderr, "TRACE win-alloc bytes=%d winTotal=%d\n", bytes, a.winOff)
		return a.winChunks[a.winCur] + DevicePtr(off), nil
	}
	if a.offsets != nil {
		if a.seq >= len(a.offsets) {
			return 0, fmt.Errorf("%w: liveness table exhausted (alloc %d > %d)", ErrArenaExhausted, a.seq, len(a.offsets))
		}
		off := a.offsets[a.seq]
		a.seq++
		a.used += bytes
		if off == ^uint64(0) { // 独占段：顺序 bump 水位（布局器已含其位）
			return 0, fmt.Errorf("%w: liveness pinned segment %d (layout must inline it)", ErrArenaExhausted, a.seq-1)
		}
		// 全局 offset 跨 chunk 定位：chunks 等分 chunkSz，物理块 =
		// chunks[off/chunkSz] 内 within 偏移（表 offset 是布局器全局
		// 视角；base 只指首块——多 chunk 下 base+off 越界）。
		chunkIdx := int(off / a.chunkSz)
		if chunkIdx >= len(a.chunks) {
			return 0, fmt.Errorf("%w: liveness offset %d beyond chunks (%d)", ErrArenaExhausted, off, len(a.chunks))
		}
		return a.chunks[chunkIdx] + DevicePtr(off%a.chunkSz), nil
	}
	if len(a.chunks) == 1 && a.size > 0 {
		// 单块路径（推理图）：原语义不变。
		off := (a.used + arenaAlign - 1) &^ (arenaAlign - 1)
		if off+bytes > a.size {
			return 0, fmt.Errorf("%w: need %d bytes at offset %d of %d", ErrArenaExhausted, bytes, off, a.size)
		}
		a.used = off + bytes
		return a.base + DevicePtr(off), nil
	}
	// 多块路径：当前块放不下则续块（对齐后整块跳过——分配不超过 chunk）。
	if bytes > a.chunkSz {
		return 0, fmt.Errorf("%w: %d bytes > chunk %d", ErrArenaExhausted, bytes, a.chunkSz)
	}
	off := (a.curOff + arenaAlign - 1) &^ (arenaAlign - 1)
	if off+bytes > a.chunkSz {
		if err := a.appendChunk(); err != nil {
			return 0, fmt.Errorf("%w: chunk %d alloc: %v", ErrArenaExhausted, len(a.chunks), err)
		}
		off = 0
	}
	a.curOff = off + bytes
	a.used += bytes
	return a.chunks[a.cur] + DevicePtr(off), nil
}

// owns 报告 p 是否落在 arena 范围内（Free 时跳过 cuMemFree）。
func (a *Arena) owns(p DevicePtr) bool {
	for _, c := range a.chunks {
		if p >= c && p < c+DevicePtr(a.chunkSz) {
			return true
		}
	}
	for _, c := range a.winChunks {
		if p >= c && p < c+DevicePtr(a.chunkSz) {
			return true
		}
	}
	return false
}

// release 释放整块 arena 显存并注销所有权（多块逐一）。
func (a *Arena) release() error {
	arenaMu.Lock()
	for i, x := range arenas {
		if x == a {
			arenas = append(arenas[:i], arenas[i+1:]...)
			break
		}
	}
	arenaMu.Unlock()
	var first error
	for _, c := range a.chunks {
		if err := Free(c); err != nil && first == nil {
			first = err
		}
	}
	for _, c := range a.winChunks {
		if err := Free(c); err != nil && first == nil {
			first = err
		}
	}
	return first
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
