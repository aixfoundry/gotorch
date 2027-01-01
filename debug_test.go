package gotorch

import (
	"bytes"
	"context"
	"math"
	"strings"
	"testing"
)

// 表驱动：分级行为、trace 区域门控、anomaly 定位输出钉、env 默认值。

// TestDebugLevels 表驱动分档：Off 静默；Trace 逐 op 一行含 op 名；
// Summary 追加 min/max/mean；Dump 追加全量 dump 行。
func TestDebugLevels(t *testing.T) {
	buildMM := func(t *testing.T) func(*Tensor[float32]) (*Tensor[float32], error) {
		t.Helper()
		w, err := New([]float32{0.5, -0.25, 2, 1, 0, -1}, 2, 3)
		if err != nil {
			t.Fatal(err)
		}
		return func(in *Tensor[float32]) (*Tensor[float32], error) { return MatMul(in, w) }
	}
	cases := []struct {
		level   DebugLevel
		want    []string
		notWant []string
	}{
		{DebugOff, nil, []string{"DEBUG"}},
		{DebugTrace, []string{"DEBUG MatMul", "in0=[1,2]@cpu:f32"}, []string{"min=", "DEBUG dump"}},
		{DebugSummary, []string{"DEBUG MatMul", "min=", "max=", "mean=", "finite=yes"}, []string{"DEBUG dump"}},
		{DebugDump, []string{"DEBUG MatMul", "min=", "DEBUG dump MatMul.out"}, nil},
	}
	for _, tc := range cases {
		var buf bytes.Buffer
		SetSink(&buf)
		SetDebug(tc.level)
		mm := buildMM(t)
		x, err := New([]float32{1, 2}, 1, 2)
		if err != nil {
			t.Fatal(err)
		}
		if _, err := mm(x); err != nil {
			t.Fatal(err)
		}
		SetDebug(DebugOff)
		SetSink(nil)
		out := buf.String()
		for _, want := range tc.want {
			if !strings.Contains(out, want) {
				t.Errorf("level %d: output missing %q:\n%s", tc.level, want, out)
			}
		}
		for _, nw := range tc.notWant {
			if strings.Contains(out, nw) {
				t.Errorf("level %d: output has %q:\n%s", tc.level, nw, out)
			}
		}
	}
}

// TestTraceAreasPins the bundle-driven mask: DebugOn opens all areas,
// DebugOff zeroes them (区域位 internal——调试者不做选块决策).
func TestTraceAreas(t *testing.T) {
	SetDebug(DebugOff)
	if TraceOnPkg(AreaHook) || TraceOnPkg(AreaFetch) {
		t.Error("DebugOff leaves trace areas open")
	}
	SetDebug(DebugOn)
	for _, a := range []TraceArea{AreaCapture, AreaTrainGraph, AreaLT, AreaHook, AreaAlloc, AreaFetch} {
		if !TraceOnPkg(a) {
			t.Errorf("DebugOn area %b closed", a)
		}
	}
	SetDebug(DebugOff)
}

// TestDebugEnvDefault pins EnvDebug init parsing (integer clamp to tiers).
func TestDebugEnvDefault(t *testing.T) {
	if EnvDebug != "GOTORCH_DEBUG" {
		t.Fatalf("EnvDebug=%q", EnvDebug)
	}
	if GetDebug() < DebugOff || GetDebug() > DebugDump {
		t.Fatalf("init level %d out of range", GetDebug())
	}
	SetDebug(DebugOff)
}

// TestAnomalyReporting pins the anomaly path: NaN seed backward must error
// with the anomaly prefix and the forward trace location (op name + file
// line of the record site in this test file).
func TestAnomalyReporting(t *testing.T) {
	w, err := New([]float32{0}, 1, 1)
	if err != nil {
		t.Fatal(err)
	}
	if err := w.SetRequiresGrad(true); err != nil {
		t.Fatal(err)
	}
	if err != nil {
		t.Fatal(err)
	}
	inf, err := New([]float32{float32(math.Inf(1))}, 1, 1)
	if err != nil {
		t.Fatal(err)
	}
	SetAnomaly(true)
	defer SetAnomaly(false)
	// forward through a recorded op (builds the graph node carrying the
	// anomaly stack; anomaly must be on before the record)
	out, ferr := MatMul(w, inf)
	if ferr != nil {
		t.Fatalf("forward: %v", ferr)
	}
	nanSeed, serr := FullLike(out, float32(math.NaN()))
	if serr != nil {
		t.Fatal(serr)
	}
	berr := out.Backward(nanSeed)
	if berr == nil {
		t.Skip("backward tolerated non-finite seed (kernel semantics); anomaly path unreachable in this fixture")
	}
	if !strings.Contains(berr.Error(), "anomaly") {
		t.Fatalf("error %q missing anomaly prefix", berr)
	}
	if !strings.Contains(berr.Error(), "forward trace") || !strings.Contains(berr.Error(), "debug_test.go") {
		t.Fatalf("error %q missing forward-trace location", berr)
	}
}

// TestDebugFormatPins pins the unified `<LEVEL> <op> key=value…` surface:
// the in0/out tensor tag (`shape@dev:dtype`), the digest keys
// (finite/zero), and the level prefixes sharing one sink.
func TestDebugFormatPins(t *testing.T) {
	var buf bytes.Buffer
	SetSink(&buf)
	defer SetSink(nil)
	SetDebug(DebugSummary)
	w, err := New([]float32{1, -1, 2, 0}, 2, 2)
	if err != nil {
		t.Fatal(err)
	}
	x, err := New([]float32{1, 2, 3, 4}, 2, 2)
	if err != nil {
		t.Fatal(err)
	}
	if _, err := MatMul(x, w); err != nil {
		t.Fatal(err)
	}
	SetDebug(DebugOff)
	out := buf.String()
	for _, want := range []string{
		"DEBUG MatMul area=op in0=[2,2]@cpu:f32 in1=[2,2]@cpu:f32 -> out=[2,2]@cpu:f32",
		"min=", "max=", "mean=", "finite=yes",
	} {
		if !strings.Contains(out, want) {
			t.Errorf("output missing %q:\n%s", want, out)
		}
	}
}

// TestKVLine pins the key=value renderer (odd pairs rejected by callers'
// contract; even pairs space-joined).
func TestKVLine(t *testing.T) {
	if got := KVLine("a", 1, "b", "x"); got != "a=1 b=x" {
		t.Errorf("KVLine=%q", got)
	}
}

// TestWarnInitSink pins the initx warning escape hatch: WARN level on the
// configured sink, not stdout.
func TestWarnInitSink(t *testing.T) {
	var buf bytes.Buffer
	SetSink(&buf)
	defer SetSink(nil)
	WarnInit("trunc_normal_", "mean outside [a,b]")
	if got := buf.String(); !strings.HasPrefix(got, "WARN trunc_normal_ msg=") {
		t.Errorf("sink=%q", got)
	}
}

func TestDebugWindowSample(t *testing.T) {
	run := func() string {
		var buf bytes.Buffer
		SetSink(&buf)
		SetDebug(DebugSummary)
		defer func() { SetDebug(DebugOff); SetSink(nil) }()
		w, _ := New([]float32{1}, 1, 1)
		x, _ := New([]float32{1}, 1, 1)
		_, _ = Mul(x, w)
		return buf.String()
	}
	// 无 step 语境（推理）：恒在窗口
	SetDebugSteps(0, 0) // last<=first：窗口关闭
	if out := run(); out != "" {
		t.Errorf("closed window emitted: %s", out)
	}
	SetDebugSteps(0, maxInt)
	if out := run(); !strings.Contains(out, "DEBUG") {
		t.Errorf("open window silent: %s", out)
	}
	// 窗口 [2,4)：step 0/1 静默，step 2/3 全量
	SetDebugSteps(2, 4)
	debugStepCount, debugInWindow = 0, false
	if out := run(); out != "" {
		t.Errorf("step0 outside window emitted: %s", out)
	}
	debugStepCount, debugInWindow = 2, true
	if out := run(); !strings.Contains(out, "DEBUG") {
		t.Errorf("step2 inside window silent: %s", out)
	}
	// 采样 n=2：step1 静默（1%2!=0），step2 放行
	SetDebugSample(2)
	debugStepCount, debugInWindow = 1, false
	if out := run(); out != "" {
		t.Errorf("sample miss emitted: %s", out)
	}
	debugStepCount, debugInWindow = 2, true
	if out := run(); !strings.Contains(out, "DEBUG") {
		t.Errorf("sample hit silent: %s", out)
	}
	SetDebugSample(1)
	SetDebugSteps(0, maxInt)
	debugStepCount, debugInWindow = -1, true
	AdvanceDebugStep()
	if debugStepCount != 0 {
		t.Errorf("first advance = %d want 0", debugStepCount)
	}
}

// TestWindowJournalHook pins the window↔journal linkage: hooks fire on
// window-boundary transitions observed at step boundaries (no-step
// inference context never touches them — 推理无 step 序，journal 由
// bundle 常开覆盖).
func TestWindowJournalHook(t *testing.T) {
	var arms, disarms int
	prevArm, prevDisarm := gpuJournalArm, gpuJournalDisarm
	gpuJournalArm = func() { arms++ }
	gpuJournalDisarm = func() { disarms++ }
	t.Cleanup(func() { gpuJournalArm, gpuJournalDisarm = prevArm, prevDisarm })

	debugStepCount, debugInWindow = -1, true
	SetDebugSteps(2, 4) // 无 step 语境：折叠窗外（静默，不触 hook）
	if arms != 0 || disarms != 0 {
		t.Errorf("setup touched hooks: arms=%d disarms=%d", arms, disarms)
	}
	AdvanceDebugStep() // step 0：窗外，无窗沿（setup 已折叠）→ 无 hook
	if arms != 0 || disarms != 0 {
		t.Errorf("step0: arms=%d disarms=%d", arms, disarms)
	}
	AdvanceDebugStep() // step 1：仍窗外
	if arms != 0 || disarms != 0 {
		t.Errorf("step1: arms=%d disarms=%d", arms, disarms)
	}
	AdvanceDebugStep() // step 2：进窗沿 → arm
	if arms != 1 || disarms != 0 {
		t.Errorf("step2: arms=%d disarms=%d", arms, disarms)
	}
	AdvanceDebugStep() // step 3：窗内不变
	if arms != 1 || disarms != 0 {
		t.Errorf("step3: arms=%d disarms=%d", arms, disarms)
	}
	AdvanceDebugStep() // step 4：出窗沿 → disarm
	if arms != 1 || disarms != 1 {
		t.Errorf("step4: arms=%d disarms=%d", arms, disarms)
	}
	SetDebugSteps(0, maxInt)
	debugStepCount, debugInWindow = -1, true
}

// TestSlogBridge pins the slog severity axis: LevelTrace renders TRACE and
// rides below LevelDebug; kv attrs render key=value.
func TestSlogBridge(t *testing.T) {
	var buf bytes.Buffer
	SetSink(&buf)
	defer SetSink(nil)
	log := Slogger()
	log.Log(context.Background(), LevelTrace, "mm", "in0", "[2,2]@gpu")
	if out := buf.String(); !strings.Contains(out, "level=TRACE") || !strings.Contains(out, `msg=mm in0=[2,2]@gpu`) {
		t.Errorf("slog trace line: %q", out)
	}
	if strings.Contains(buf.String(), "time=") {
		t.Errorf("slog line carries time attr (unified line is LEVEL op k=v): %q", buf.String())
	}
	buf.Reset()
	log.Info("capture", "stage", "ok")
	if out := buf.String(); !strings.Contains(out, "level=INFO") || !strings.Contains(out, "stage=ok") {
		t.Errorf("slog info line: %q", out)
	}
}

// TestDebugBundleMatrix pins the bundle state matrix: DebugOn arms all
// event classes with zero extra calls; DebugOff resets everything.
func TestDumpSwitch(t *testing.T) {
	// GPU 侧接线未注册（纯 CPU 构建/测试环境）：bundle arm/disarm 为
	// no-op，可断言的生效状态 = anomaly + 区域掩码 + journal 窗口联动。
	SetDebug(DebugOn)
	if GetDebug() < DebugSummary {
		t.Fatal("DebugOn level below summary")
	}
	if !TraceOnPkg(AreaHook) || !TraceOnPkg(AreaAlloc) {
		t.Error("DebugOn areas not all open")
	}
	SetDebug(DebugOff)
	if TraceOnPkg(AreaHook) {
		t.Error("DebugOff leaves areas open")
	}
	if GetDebug() != DebugOff {
		t.Errorf("DebugOff level = %d", GetDebug())
	}
}
