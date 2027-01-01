package gpu

import (
	"fmt"
	"sync"
)

// journal.go：内核 launch 环形日志。SetLaunchJournal(n) 留最近 n 条
// Launch 记录（fn 指针/grid/block/shared/stream——launch 处现成信息），
// 任何 CUDA error 返回路径自动附 LAUNCH-JOURNAL 块到 sink：错误后自动
// 归因，与 launchSync 二分法互补（不再逐内核同步）。
//
// 环数组固定容量预分配，写入路径无分配（零开销红线）。关闭态 = 一次
// int 比较。mutex 只护 dump 读取与写入的并发（launch 走调用方
// goroutine，finalizer 线程可能并发 Free 路径报错）——开销在 journal
// 开启时才存在。

// launchRec 一条内核 launch 记录。
type launchRec struct {
	fn        uintptr
	grid      [3]uint32
	block     [3]uint32
	sharedMem uint32
	stream    uintptr
}

var (
	journalMu   sync.Mutex
	journalCap  int // 0 = 关
	journalBuf  []launchRec
	journalHead int // 下一次写位置（满后覆盖最旧）
	journalLen  int
)

// SetLaunchJournal 设置环形日志容量（0 关闭，默认 0；重设即清空）。
func SetLaunchJournal(n int) {
	journalMu.Lock()
	defer journalMu.Unlock()
	journalCap, journalHead, journalLen = max(n, 0), 0, 0
	journalBuf = nil
	if journalCap > 0 {
		journalBuf = make([]launchRec, journalCap)
	}
}

// journalNote Launch 入口记录（journal 关闭态一次 int 比较）。
func journalNote(fn uintptr, grid, block [3]uint32, sharedMem uint32, stream uintptr) {
	if journalCap == 0 {
		return
	}
	journalMu.Lock()
	defer journalMu.Unlock()
	journalBuf[journalHead] = launchRec{fn, grid, block, sharedMem, stream}
	journalHead = (journalHead + 1) % journalCap
	journalLen = min(journalLen+1, journalCap)
}

// journalDump 把最近记录以 LAUNCH-JOURNAL 块写入 sink（CUDA error 返回
// 路径自动调用；最近一条 = 疑似肇事内核）。
func journalDump() {
	if journalCap == 0 {
		return
	}
	journalMu.Lock()
	defer journalMu.Unlock()
	if journalLen == 0 {
		return
	}
	fmt.Fprint(sinkOf(), "ERROR launch-journal area=launch recent kernel launches (last = suspect):\n")
	for i := journalLen; i > 0; i-- {
		idx := (journalHead - i + journalCap) % journalCap
		r := journalBuf[idx]
		mark := "    "
		if i == 1 {
			mark = "==> "
		}
		fmt.Fprintf(sinkOf(), "%sLAUNCH-JOURNAL area=launch fn=0x%x grid=%v block=%v shared=%d stream=0x%x\n",
			mark, r.fn, r.grid, r.block, r.sharedMem, r.stream)
	}
}
