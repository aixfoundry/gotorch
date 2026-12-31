package gpu

import (
	"os"
	"sync"
)

// 驻留缓冲池（显式释放语义的载体，torch caching allocator 的机制本体）：
// Free 的缓冲按 size-class（2^k 粒度）归池，Alloc 先取同类池块——步间死
// 亡的图缓冲在下一次同粒度分配处复用，消灭「finalizer/GC 时序决定显存
// 水位」的累积。GOTORCH_NO_POOL=1 直通原路径（性能对照与紧急回退）。
//
// 流序安全：池块记录所属流，Alloc 只复用同流释放的块（默认流 FIFO 语义
// 下归池缓冲的新写入恒在旧读取之后）；异流释放块走原 cuMemFreeAsync。
// 跨流复用（event 同步式）不做——现有代码全部单默认流。
//
// 捕获/测量会话互斥：allocHook 非 nil（arena 接管或测量计数）时池旁路，
// arena 自管分配的语义不变（TestArenaLivenessTableCapture 回归守卫）。
//
// 高水位治理：池总水位超过池高水位峰值的池膨胀系数倍时，批量真实释放
// 最低桶（碎片与泄漏兜底）；池高水位随进程运行单调记录。

// 池默认关闭（复用安全性复查中——当前开启会在 v2 训练链前向触发
// CUDA_ERROR_ILLEGAL_ADDRESS，get/put 双侧 Sync 亦不解除——排除简单
// 流序竞态；嫌疑「双重入池」（freeGradBuffer 置 Dev=nil 后，同块经
// 另一引用路径的 finalizer 再 Free → 同块两主）或 VA 映射类问题。
// 下轮定位起点：put 时打池块指纹/代数，get 时发现同块已有主即报警；
// 或 Alloc/Free 配对审计断言。GOTORCH_POOL=1 显式启用供复现。
var noPool = os.Getenv("GOTORCH_POOL") == ""

// poolMaxTotalFactor 池总水位相对池高水位的膨胀上限；超限批量释放。
const poolMaxTotalFactor = 2

// poolHighWater 池高水位（历史峰值，单调）。
var (
	poolMu        sync.Mutex
	poolBuckets   = map[uint64][]poolBlock{} // size-class → LIFO 块
	poolHighWater uint64                     // 池水位历史峰值
	poolHits      int
	poolMiss      int
)

type poolBlock struct {
	ptr    DevicePtr
	size   uint64
	stream uintptr // 释放时所在流（同流才可复用）
}

// poolSizeClass 2^k 粒度桶键（向上取整到 2 的幂，256B 下限）。
func poolSizeClass(bytes uint64) uint64 {
	b := (bytes + arenaAlign - 1) &^ (arenaAlign - 1)
	if b < arenaAlign {
		b = arenaAlign
	}
	class := uint64(arenaAlign)
	for class < b {
		class *= 2
	}
	return class
}

// poolEnabled 报告池是否启用（allocHook 非 nil = 捕获/测量会话旁路）。
func poolEnabled() bool {
	if noPool {
		return false
	}
	return allocHookLoad() == nil
}

// poolGet 取同类池块（同流；未命中返回 0）。
func poolGet(bytes uint64, stream uintptr) (DevicePtr, bool) {
	if !poolEnabled() {
		poolMu.Lock()
		poolMiss++
		poolMu.Unlock()
		return 0, false
	}
	class := poolSizeClass(bytes)
	poolMu.Lock()
	defer poolMu.Unlock()
	bucket := poolBuckets[class]
	for i := len(bucket) - 1; i >= 0; i-- {
		if bucket[i].stream == stream {
			b := bucket[i]
			poolBuckets[class] = append(bucket[:i], bucket[i+1:]...)
			poolHits++
			return b.ptr, true
		}
	}
	poolMiss++
	return 0, false
}

// poolPut 归还一块：归池前同步上下文——旧内核完成后再入池（GC
// finalizer 线程调用；同步代价 = 一次上下文等待，正确性优先）。
// 归入 size-class 桶；总水位超「高水位×膨胀系数」时批量真实释放最小桶
// （碎片与泄漏兜底）。
func poolPut(ptr DevicePtr, bytes uint64, stream uintptr) {
	class := poolSizeClass(bytes)
	poolMu.Lock()
	poolBuckets[class] = append(poolBuckets[class], poolBlock{ptr: ptr, size: class, stream: stream})
	var total uint64
	for c, b := range poolBuckets {
		total += uint64(len(b)) * c
	}
	if total > poolHighWater {
		poolHighWater = total
	}
	var victims []poolBlock
	if poolHighWater > 0 && total > poolHighWater*poolMaxTotalFactor {
		// 批量释放最小桶（碎片兜底）
		minClass := uint64(0)
		for c, b := range poolBuckets {
			if len(b) > 0 && (minClass == 0 || c < minClass) {
				minClass = c
			}
		}
		if minClass > 0 {
			victims = poolBuckets[minClass]
			delete(poolBuckets, minClass)
		}
	}
	poolMu.Unlock()
	for _, v := range victims {
		_ = cuFreeRaw(v.ptr)
	}
}

// PoolStats 池诊断：命中/未命中、水位与高水位。
func PoolStats() (hits, miss int, reservedBytes, highWater uint64) {
	poolMu.Lock()
	defer poolMu.Unlock()
	var total uint64
	for c, b := range poolBuckets {
		total += uint64(len(b)) * c
	}
	return poolHits, poolMiss, total, poolHighWater
}

// PoolFlush 清空池（真实释放池内全部缓冲；显存预算紧时手工调用）。
func PoolFlush() error {
	poolMu.Lock()
	all := make([]poolBlock, 0, 64)
	for _, b := range poolBuckets {
		all = append(all, b...)
	}
	poolBuckets = map[uint64][]poolBlock{}
	poolMu.Unlock()
	var first error
	for _, v := range all {
		if err := cuFreeRaw(v.ptr); err != nil && first == nil {
			first = err
		}
	}
	return first
}

// cuFreeRaw 绕过池的直释（池自身的批量回收用；普通路径走 Free）。
func cuFreeRaw(p DevicePtr) error {
	return withCtx(func(a *drvAPI) error {
		if code := a.cuMemFree(uint64(p)); code != 0 {
			return cudaErr("cuMemFree", code)
		}
		return nil
	})
}
