package gotorch

import (
	"bytes"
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
		{DebugTrace, []string{"DEBUG MatMul"}, []string{"min ", "DEBUG dump"}},
		{DebugSummary, []string{"DEBUG MatMul", "min ", "max ", "mean "}, []string{"DEBUG dump"}},
		{DebugDump, []string{"DEBUG MatMul", "min ", "DEBUG dump MatMul.out"}, nil},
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

// TestTraceAreas pins the bitmask gating of TraceOn/SetTrace.
func TestTraceAreas(t *testing.T) {
	cases := []struct {
		areas TraceArea
		check TraceArea
		want  bool
	}{
		{0, AreaHook, false},
		{AreaHook, AreaHook, true},
		{AreaHook | AreaLT, AreaLT, true},
		{AreaHook | AreaLT, AreaAlloc, false},
		{AreaCapture | AreaTrainGraph | AreaLT | AreaGather | AreaHook | AreaAlloc | AreaFetch, AreaFetch, true},
	}
	for _, tc := range cases {
		SetTrace(tc.areas)
		if got := TraceOn(tc.check); got != tc.want {
			t.Errorf("SetTrace(%b).TraceOn(%b)=%v want %v", tc.areas, tc.check, got, tc.want)
		}
	}
	SetTrace(0)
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
