package gpu

import (
	"bytes"
	"strings"
	"testing"

	"github.com/aixfoundry/gotorch"
	igpu "github.com/aixfoundry/gotorch/internal/gpu"
)

// TestLeakAlarm pins the slope trigger: a rising series over the 32-step
// window past threshold warns once; a flat series stays silent.
func TestLeakAlarm(t *testing.T) {
	var buf bytes.Buffer
	gotorch.SetSink(&buf)
	t.Cleanup(func() { gotorch.SetSink(nil) })

	// 人为注入增长序列：绕过真实 census——SetLeakAlarm 后直接驱动
	// leakNote 不可行（包内函数），改用真实 census：alloc 不释放即
	// liveBytes 单调涨。阈值 0.001 MiB/step，4KiB/step 足够越线。
	SetLeakAlarm(0.001)
	t.Cleanup(func() { SetLeakAlarm(0) })
	for i := 0; i < 32; i++ {
		b, err := igpu.NewBuffer(4096)
		if err != nil {
			t.Skipf("no GPU: %v", err)
		}
		defer b.Free()
		AllocStepBoundary(i)
	}
	out := buf.String()
	if !strings.Contains(out, "WARN leak-alarm area=alloc step=") {
		t.Errorf("rising series silent:\n%s", out)
	}
	if strings.Count(out, "leak-alarm") != 1 {
		t.Errorf("alarm re-fired:\n%s", out)
	}
}

// TestLeakAlarmSilent pins the no-trigger path: flat series (alloc+free
// each step) stays under any positive threshold.
func TestLeakAlarmSilent(t *testing.T) {
	var buf bytes.Buffer
	gotorch.SetSink(&buf)
	t.Cleanup(func() { gotorch.SetSink(nil) })
	SetLeakAlarm(1) // 1 MiB/step：4KiB 波动远低于线
	t.Cleanup(func() { SetLeakAlarm(0) })
	for i := 0; i < 40; i++ {
		b, err := igpu.NewBuffer(4096)
		if err != nil {
			t.Skipf("no GPU: %v", err)
		}
		AllocStepBoundary(i)
		if err := b.Free(); err != nil {
			t.Fatal(err)
		}
	}
	if out := buf.String(); strings.Contains(out, "leak-alarm") {
		t.Errorf("flat series alarmed:\n%s", out)
	}
}

// TestDebugOnBundleGPU pins the user-facing promise: SetDebug(DebugOn) with
// zero extra calls yields alloc summary rows + op lines (the GPU-side
// facilities; watchdog/journal verified in internal tests).
func TestDebugOnBundleGPU(t *testing.T) {
	if !Available() {
		t.Skip("no GPU")
	}
	var buf bytes.Buffer
	gotorch.SetSink(&buf)
	t.Cleanup(func() { gotorch.SetDebug(gotorch.DebugOff); gotorch.SetSink(nil) })

	gotorch.SetDebug(gotorch.DebugOn) // 唯一调用
	x, err := gotorch.New([]float32{1, 2, 3, 4}, 2, 2)
	if err != nil {
		t.Fatal(err)
	}
	xd, err := Resident(x)
	if err != nil {
		t.Fatal(err)
	}
	// 真算子经 Record（数据面 New/Resident 不产 op 行）
	y, err := gotorch.MatMul(xd, xd)
	if err != nil {
		t.Fatal(err)
	}
	h, err := Fetch(y)
	if err != nil {
		t.Fatal(err)
	}
	_ = h
	AllocStepBoundary(1) // trainer 同点（bundle 后用户不再手动开聚合）
	out := buf.String()
	for _, want := range []string{
		"DEBUG ",                               // op 行（形状 tag）
		"INFO alloc_summary area=alloc step=1", // 聚合行
		"TRACE resident",                       // 驻留流量行（AreaAlloc 随 bundle 开）
	} {
		if !strings.Contains(out, want) {
			t.Errorf("DebugOn output missing %q:\n%s", want, out)
		}
	}
	// DebugOff 归零
	gotorch.SetDebug(gotorch.DebugOff)
	buf.Reset()
	x2, _ := gotorch.New([]float32{3}, 1)
	xd2, err := Resident(x2)
	if err != nil {
		t.Fatal(err)
	}
	_, _ = gotorch.MatMul(xd2, xd2)
	AllocStepBoundary(2)
	if out := buf.String(); strings.Contains(out, "DEBUG") || strings.Contains(out, "alloc_summary") {
		t.Errorf("DebugOff not silent:\n%s", out)
	}
}
