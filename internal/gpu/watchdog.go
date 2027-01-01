package gpu

import (
	"fmt"
	"runtime"
	"time"
)

// watchdog.go：捕获窗/长步看门狗。SetWatchdog(d) 挂全局时限；捕获窗
// begin 时启动 timer，窗正常结束即停——d 内未结束（driver 锁不可重入
// 死锁、驱动挂死类问题）触发全栈 dump（前缀 WATCHDOG，ERROR 级）后静默
// （不重复触发；进程去留归用户）。dump 用 runtime.Stack 天然安全，是本
// 文件唯一跨 goroutine 件；其余状态单 goroutine（引擎跑调用方
// goroutine，沿 profiler 先例）。
//
// 关闭态零开销：watchdogOn() 一次 bool 比较，timer 仅窗内存在。

var (
	watchdogD     time.Duration
	watchdogFired bool
	watchdogStop  chan struct{}
)

// SetWatchdog 设置捕获窗看门狗时限（d<=0 关闭；默认关）。触发后不重复
// ——重启进程或重新 SetWatchdog 才会再武装。
func SetWatchdog(d time.Duration) {
	watchdogD = d
	if d <= 0 {
		watchdogStopWatchdog()
	}
}

// watchdogOn 看门狗开关（捕获窗守卫热路径）。
func watchdogOn() bool { return watchdogD > 0 && !watchdogFired }

// armWatchdog 捕获窗 begin 接线：时限内窗未结束则全栈 dump。
func armWatchdog(what string) {
	if !watchdogOn() {
		return
	}
	stop := make(chan struct{})
	watchdogStop = stop
	d := watchdogD
	go func() {
		select {
		case <-stop:
			return
		case <-time.After(d):
			watchdogFired = true
			buf := make([]byte, 1<<20)
			n := runtime.Stack(buf, true)
			fmt.Fprintf(sinkOf(), "ERROR watchdog area=watchdog expired what=%s timeout=%s\nWATCHDOG all goroutine stacks:\n%s",
				what, d, buf[:n])
		}
	}()
}

// disarmWatchdog 捕获窗正常结束接线。
func disarmWatchdog() {
	if watchdogStop != nil {
		close(watchdogStop)
		watchdogStop = nil
	}
}

// watchdogStopWatchdog 关闭态接线（SetWatchdog(0)）。
func watchdogStopWatchdog() {
	disarmWatchdog()
	watchdogFired = false
}
