package gotorch

import (
	"fmt"
	"math"
	"strings"
	"testing"
	"time"
)

// profiler_test.go：profiler 冒烟与格式验收。torch.profiler 表形态仅作语义
// 参照（报告格式本仓裁量），不逐位。关闭区间 report 为空表（零开销红线的
// 可测侧面：关闭时无任何累计）。

// TestProfilerTrainingLoopSmoke：小训练循环——forward 每步 MatMul/Add/Square/
// Mean 各 1 次 record，backward 走 raw 内核不进表；3 步 → 每算子 calls=3。
// PowS 经 Pow 节点（record 调用与子调用：扁平表只记 Pow）。数值合理性：
// loss 有限为正、每行 total>0、calls 正确。
func TestProfilerTrainingLoopSmoke(t *testing.T) {
	ProfilerReset()
	defer ProfilerReset()
	ProfilerStart()

	x, err := New([]float64{0.5, -1.0, 2.0, 1.5, -0.5, 0.25}, 2, 3)
	if err != nil {
		t.Fatal(err)
	}
	if err := x.SetRequiresGrad(true); err != nil {
		t.Fatal(err)
	}
	w, err := New([]float64{0.1, -0.2, 0.3, 0.4, -0.5, 0.6}, 3, 2)
	if err != nil {
		t.Fatal(err)
	}
	if err := w.SetRequiresGrad(true); err != nil {
		t.Fatal(err)
	}
	const steps = 3
	lastLoss := 0.0
	for range steps {
		y, err := x.MatMul(w)
		if err != nil {
			t.Fatal(err)
		}
		p, err := y.AddS(0.1)
		if err != nil {
			t.Fatal(err)
		}
		l, err := p.Square()
		if err != nil {
			t.Fatal(err)
		}
		loss, err := l.Mean()
		if err != nil {
			t.Fatal(err)
		}
		if err := loss.Backward(nil); err != nil {
			t.Fatal(err)
		}
		v, err := loss.Item()
		if err != nil {
			t.Fatal(err)
		}
		lastLoss = v
		if math.IsNaN(lastLoss) || lastLoss < 0 {
			t.Fatalf("loss not sane: %v", lastLoss)
		}
		x.ZeroGrad()
		w.ZeroGrad()
	}
	pw, err := x.PowS(2.0)
	if err != nil {
		t.Fatal(err)
	}
	if _, err := pw.Sum(); err != nil {
		t.Fatal(err)
	}
	ProfilerStop()

	report := ProfilerReportString()
	rows := parseProfilerRows(t, report)
	if len(rows) == 0 {
		t.Fatal("empty report in profiled interval")
	}
	// 扁平表按 record 调用计：forward 每步 MatMul/Add/Square/Mean 各 1；
	// backward 里的 recorded 公式同样进表（Square 反向的 Mul、Mean 反向与
	// 显式求和的 Sum、AccumulateGrad 非连续梯度的 Contiguous——对本图逐轮
	// 确定）；末尾 PowS 经 Pow 节点 1 次。
	want := map[string]int{
		"MatMul": steps, "Mul": steps, "Mean": steps, "Add": steps,
		"Square": steps, "Sum": 2*steps + 1, "Pow": 1, "Contiguous": 2 * steps,
	}
	if len(rows) != len(want) {
		t.Fatalf("op coverage: got %d rows %v, want %v", len(rows), rowNames(rows), want)
	}
	totalNanos := time.Duration(0)
	for _, r := range rows {
		if r.calls != int64(want[r.name]) {
			t.Fatalf("%s calls = %d, want %d", r.name, r.calls, want[r.name])
		}
		if r.total <= 0 {
			t.Fatalf("%s total = %v, want > 0", r.name, r.total)
		}
		if r.avg != r.total/time.Duration(r.calls) {
			t.Fatalf("%s avg = %v, want %v", r.name, r.avg, r.total/time.Duration(r.calls))
		}
		totalNanos += r.total
	}
	if !strings.Contains(report, "gotorch profiler") {
		t.Fatal("missing report header")
	}
	if !strings.Contains(report, time.Duration(totalNanos).String()) {
		t.Fatalf("header total %v not in report:\n%s", totalNanos, report)
	}
	for i := 1; i < len(rows); i++ {
		if rows[i-1].total < rows[i].total {
			t.Fatalf("rows not sorted by total desc: %v then %v", rows[i-1].total, rows[i].total)
		}
	}
}

// TestProfilerOffEmpty：未开启（或 Stop 后）不累计——report 只有表头。
func TestProfilerOffEmpty(t *testing.T) {
	ProfilerReset()
	defer ProfilerReset()

	x := f64leaf(t, []float64{1, 2})
	y, err := x.MulS(2.0)
	if err != nil {
		t.Fatal(err)
	}
	if _, err := y.Sum(); err != nil {
		t.Fatal(err)
	}
	if report := ProfilerReportString(); report != "gotorch profiler: 0 ops, total 0s\n" {
		t.Fatalf("off report = %q, want header only", report)
	}

	// 开启区间之外的 record 不进表。
	ProfilerStart()
	in, err := x.MulS(3.0)
	if err != nil {
		t.Fatal(err)
	}
	ProfilerStop()
	out, err := in.MulS(4.0)
	if err != nil {
		t.Fatal(err)
	}
	if _, err := out.Sum(); err != nil {
		t.Fatal(err)
	}
	rows := parseProfilerRows(t, ProfilerReportString())
	if len(rows) != 1 || rows[0].name != "Mul" || rows[0].calls != 1 {
		t.Fatalf("rows outside interval leaked: %v", rows)
	}

	// Reset 清表。
	ProfilerReset()
	if report := ProfilerReportString(); report != "gotorch profiler: 0 ops, total 0s\n" {
		t.Fatalf("after reset report = %q", report)
	}
}

type profRow struct {
	name  string
	calls int64
	total time.Duration
	avg   time.Duration
}

func rowNames(rows []profRow) []string {
	names := make([]string, len(rows))
	for i, r := range rows {
		names[i] = r.name
	}
	return names
}

// parseProfilerRows parses the report table (op/calls/total/avg per row).
func parseProfilerRows(t *testing.T, report string) []profRow {
	t.Helper()
	lines := strings.Split(strings.TrimSpace(report), "\n")
	if len(lines) < 1 {
		t.Fatalf("bad report %q", report)
	}
	// 跳过表头与列头（无行时只有表头）。
	var rows []profRow
	for _, ln := range lines[1:] {
		if strings.HasPrefix(ln, "op ") {
			continue
		}
		f := strings.Fields(ln)
		if len(f) != 4 {
			t.Fatalf("bad row %q in report\n%s", ln, report)
		}
		var calls int64
		if _, err := fmt.Sscan(f[1], &calls); err != nil {
			t.Fatalf("bad calls %q: %v", f[1], err)
		}
		total, err := time.ParseDuration(f[2])
		if err != nil {
			t.Fatalf("bad total %q: %v", f[2], err)
		}
		avg, err := time.ParseDuration(f[3])
		if err != nil {
			t.Fatalf("bad avg %q: %v", f[3], err)
		}
		rows = append(rows, profRow{name: f[0], calls: calls, total: total, avg: avg})
	}
	return rows
}
