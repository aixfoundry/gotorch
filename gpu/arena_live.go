package gpu

import (
	"fmt"
	"sync"

	igpu "github.com/aixfoundry/gotorch/internal/gpu"
)

// 捕获 arena liveness 复用：bump 顺序分配的容量 = 全部中间张量之和，而
// caching allocator 的峰值 = 同时存活集合的最大和。测量遍记录每个分配的
// (size, birth, death)（death = Free 打点的事件序号——测量遍产物由
// finalizer 真实释放，区间终点精确），布局器按区间首适配压缩复用。压缩
// 后的 offset 表挂到 arena，捕获遍查表落位——重放间地址恒定的契约不变
// （复用发生在「首次分配布局」阶段，不在回放期）。

// liveEvent liveness 分析的分配事件（序号 = 窗内全局事件递增计数）。
type liveEvent struct {
	size  uint64
	birth int // 分配事件序号
	death int // 最后使用事件序号（Free 打点；>= birth）
}

// liveTracker 测量遍的分配/释放事件收集器。
type liveTracker struct {
	mu     sync.Mutex
	active bool
	seq    int
	// ptr → events 下标
	ptrs map[igpu.DevicePtr]int
	// 事件表（alloc 建 death 记；free 推进 death）
	events []liveEvent
}

var liveTr liveTracker

func liveReset() {
	liveTr.mu.Lock()
	defer liveTr.mu.Unlock()
	liveTr.active = true
	liveTr.seq = 0
	liveTr.ptrs = map[igpu.DevicePtr]int{}
	liveTr.events = nil
}

// liveNoteAlloc igpu.SetLivenessNoteAlloc 桥：分配事件（birth=当前序）。
func liveNoteAlloc(p igpu.DevicePtr, bytes uint64) {
	liveTr.mu.Lock()
	defer liveTr.mu.Unlock()
	liveTr.events = append(liveTr.events, liveEvent{size: bytes, birth: liveTr.seq, death: liveTr.seq})
	liveTr.ptrs[p] = len(liveTr.events) - 1
	liveTr.seq++
}

// liveNoteUse igpu.SetLivenessNoteUse 桥：Free 打点（death 推进到当前序
// 之后的下一序号——释放即此后不可再用）。
func liveNoteUse(p igpu.DevicePtr) {
	liveTr.mu.Lock()
	defer liveTr.mu.Unlock()
	i, ok := liveTr.ptrs[p]
	if !ok {
		return // 非 liveness 会话的分配，忽略
	}
	liveTr.seq++
	if liveTr.events[i].death < liveTr.seq {
		liveTr.events[i].death = liveTr.seq
	}
}

// liveResult 布局结果。
type liveResult struct {
	sum     uint64   // 无压缩总量（bump 口径）
	peak    uint64   // 压缩后峰值（最高占用）
	offsets []uint64 // 分配序的压缩 offset（256B 对齐；bump 水位段尾）
	pinned  int      // 未观测到 death 的分配数（独占段，不压缩）
}

// liveLayout 区间首适配：分配序扫描，death 已死区间归还空洞表（首适配）
// death==birth（无 Free 观测，长生命周期/常驻）独占段不参与复用。
// 返回 nil 表示事件不可用（liveness 未启用/空）。
func liveLayout() *liveResult {
	liveTr.mu.Lock()
	defer liveTr.mu.Unlock()
	n := len(liveTr.events)
	if n == 0 {
		return nil
	}
	res := &liveResult{offsets: make([]uint64, n)}
	var holes []liveHole
	cur := uint64(0) // bump 水位
	// 两遍布局：可复用段按原序首适配（空洞 + bump 水位）；pinned 段
	// （无 death 观测，生命周期跨回放/图外引用）统一追加到尾部独占
	// 段——穿插布局会把 pinned 的 cur 快照与后续空洞适配错位（bump
	// 查表按分配序取 offset，pinned 段必须保序且独占）。
	for pass := 0; pass < 2; pass++ {
		for i := 0; i < n; i++ {
			e := liveTr.events[i]
			if pass == 0 {
				res.sum += e.size
				// 归还 death 已死区间（death < e.birth = 在本分配前已释放；
				// pinned 段 death==birth 不参与——独占生命周期跨回放）
				for j := 0; j < i; j++ {
					if liveTr.events[j].death == liveTr.events[j].birth {
						continue
					}
					if liveTr.events[j].death <= e.birth && !liveFreed(res, j) {
						liveRetire(res, j, &holes)
					}
				}
				if e.death == e.birth {
					// 无释放观测：独占段（可能被图外引用——绝不复用）
					res.pinned++
					continue
				}
			}
			if pass == 1 && e.death != e.birth {
				continue
			}
			// 首适配空洞（pass1 的 pinned 段跳过空洞，直接尾部水位）
			if pass == 1 {
				res.offsets[i] = cur
				cur += e.size
				continue
			}
			best := -1
			for h, hn := range holes {
				if hn.size >= e.size {
					best = h
					break
				}
			}
			if best >= 0 {
				res.offsets[i] = holes[best].off
				if holes[best].size > e.size {
					holes[best].off += e.size
					holes[best].size -= e.size
				} else {
					holes = append(holes[:best], holes[best+1:]...)
				}
			} else {
				res.offsets[i] = cur
				cur += e.size
			}
		}
	}
	res.peak = cur
	return res
}

// liveFreed offset 高水位标记「已空洞化」。
func liveFreed(res *liveResult, j int) bool { return res.offsets[j] == ^uint64(0) }

// liveCensus 当前存活驻留字节数（alloc 总和 − 已 free 者的总和；Census
// 前后的差即步间累积）。任何会话期可调（测量/捕获外也可用）。
func liveCensus() (liveBytes uint64, liveCount int) {
	liveTr.mu.Lock()
	defer liveTr.mu.Unlock()
	for p, i := range liveTr.ptrs {
		_ = p
		liveBytes += liveTr.events[i].size
		liveCount++
	}
	return liveBytes, liveCount
}

// liveHole 空洞表条目。
type liveHole struct{ off, size uint64 }

func liveRetire(res *liveResult, j int, holes *[]liveHole) {
	off := res.offsets[j]
	res.offsets[j] = ^uint64(0)
	*holes = append(*holes, liveHole{off: off, size: liveTr.events[j].size})
}

// CensusResident 当前存活驻留字节数与缓冲计数（igpu.CensusLiveBytes 口径
// 同源；差分即步间累积）。诊断用，常开无 env 门。
func CensusResident() (liveBytes uint64, liveCount int) {
	return igpu.CensusLiveBytes()
}

// SetAllocSummary 开关 alloc 事件聚合（bundle arm/disarm 内部接线——
// 高流量流自动聚合，非用户面）。
func SetAllocSummary(on bool) { igpu.SetAllocSummary(on) }

// AllocStepBoundary 输出当前步聚合行并清零（聚合模式关闭时 no-op）。
func AllocStepBoundary(step int) {
	igpu.AllocStepBoundary(step)
	leakNote(step) // 同点采样：水位增长率报警
}

// journalUserCap 用户显式 journal 容量（窗口联动恢复用；0=关）。
var journalUserCap int

// journalCapForWindow 进窗容量：用户显式设定优先，否则默认 64。
func journalCapForWindow() int {
	if journalUserCap > 0 {
		return journalUserCap
	}
	return 64
}

// CensusPeak 当前段存活驻留峰值（ResetCensusPeak 后单调；显存对比
// 矩阵口径 = 段峰值）。
func CensusPeak() (peak uint64, resets int) {
	return igpu.CensusPeakBytes()
}

// ResetCensusPeak 峰值归零（分段测量基准前调用）。
func ResetCensusPeak() { igpu.ResetCensusPeak() }

// liveReport 量化摘要。
func liveReport(res *liveResult) string {
	peak := res.peak
	if peak == 0 {
		peak = 1
	}
	return fmt.Sprintf("sum=%.1f MiB peak=%.1f MiB ratio=%.2f pinned=%d/%d",
		float64(res.sum)/(1<<20), float64(res.peak)/(1<<20),
		float64(res.sum)/float64(peak), res.pinned, len(res.offsets))
}
