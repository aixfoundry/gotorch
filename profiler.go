package gotorch

import (
	"fmt"
	"io"
	"sort"
	"strings"
	"time"
)

// profiler.go：torch.profiler 的简表形态（flat 表，无层级）。挂点在 Record：
// 每 record 调用累计 (调用数, 总耗时 ns)，嵌套 record 各自成行（flat 语义，
// 外层含子调用耗时，与 torch 简表的 flat 视图一致）。包级状态沿
// gradMode/autocast 先例（单 goroutine 设计，无锁）。
//
// 零开销红线：关闭时 record 热路径仅多一次 bool 比较（Record 分派器首行
// 判断后直呼实现）；time.Now 用单调时钟（time.Since），且只在开启区间内
// 配对调用。只统计 Start-Stop 区间内开始的 record（Stop 后不再进入计时段）。

type profEntry struct {
	calls int64
	nanos int64
}

var (
	profilerOn   bool
	profilerRuns map[string]*profEntry
)

// ProfilerStart begins profiling record calls and clears the previous run
// (torch.profiler ... .start()).
func ProfilerStart() {
	profilerRuns = map[string]*profEntry{}
	profilerOn = true
}

// ProfilerStop ends the profiling interval; record calls afterwards are not
// measured (torch .stop()). The accumulated table stays readable.
func ProfilerStop() { profilerOn = false }

// ProfilerReset discards the profiled table and stops the profiler
// (torch .reset() semantics of a fresh state).
func ProfilerReset() {
	profilerOn = false
	profilerRuns = nil
}

// ProfilerActive reports whether a profiling interval is open
// (torch.profiler.is_ready analogue, kept minimal).
func ProfilerActive() bool { return profilerOn }

// profAdd accumulates one measured record call. Only reached from the
// profiled wrapper, i.e. only for calls started inside the Start-Stop
// interval (the map is guaranteed non-nil by ProfilerStart).
func profAdd(opName string, d time.Duration) {
	e := profilerRuns[opName]
	if e == nil {
		e = &profEntry{}
		profilerRuns[opName] = e
	}
	e.calls++
	e.nanos += int64(d)
}

// ProfilerReport writes the flat table sorted by total time descending:
// one row per op with name, call count, total and average time
// (torch.profiler key_averages().table 的简表形态，格式为本仓裁量).
func ProfilerReport(w io.Writer) error {
	names, rows := profilerRows()
	var total time.Duration
	for _, r := range rows {
		total += time.Duration(r.nanos)
	}
	if _, err := fmt.Fprintf(w, "gotorch profiler: %d ops, total %s\n",
		len(rows), total.String()); err != nil {
		return err
	}
	if len(rows) == 0 {
		return nil
	}
	if _, err := fmt.Fprintf(w, "%-24s %10s %16s %16s\n", "op", "calls", "total", "avg"); err != nil {
		return err
	}
	for i, name := range names {
		r := rows[i]
		if _, err := fmt.Fprintf(w, "%-24s %10d %16s %16s\n",
			name, r.calls, time.Duration(r.nanos).String(),
			time.Duration(r.nanos/r.calls).String()); err != nil {
			return err
		}
	}
	return nil
}

// ProfilerReportString is ProfilerReport into a string.
func ProfilerReportString() string {
	var sb strings.Builder
	if err := ProfilerReport(&sb); err != nil {
		return ""
	}
	return sb.String()
}

// profilerRows returns op names and entries sorted by total time descending
// (ties broken by name for determinism).
func profilerRows() ([]string, []*profEntry) {
	names := make([]string, 0, len(profilerRuns))
	for name := range profilerRuns {
		names = append(names, name)
	}
	sort.Slice(names, func(i, j int) bool {
		a, b := profilerRuns[names[i]], profilerRuns[names[j]]
		if a.nanos != b.nanos {
			return a.nanos > b.nanos
		}
		return names[i] < names[j]
	})
	rows := make([]*profEntry, len(names))
	for i, name := range names {
		rows[i] = profilerRuns[name]
	}
	return names, rows
}
