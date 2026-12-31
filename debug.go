package gotorch

import (
	"fmt"
	"io"
	"math"
	"os"
	"runtime"
	"strings"
	"sync"
)

// debug.go：分级调试面（API-first）。三档调试 + 区域 trace + anomaly
// 定位，单 goroutine 设计沿 profiler.go/gradMode 先例（引擎跑调用方
// goroutine，无锁）。
//
// 输出统一为 `<LEVEL> <op> key=value…`：DEBUG/TRACE/INFO/WARN/ERROR 五级
// 前缀，张量摘要用 `in0=[4,16,160,160]@gpu:f32` 记法（shape@dev:dtype，
// 多输入 in0/in1/in2）。诊断出口一律 SetSink（默认 stderr）——各包不得
// 直写 stdout/stderr。
//
// 零开销红线：DebugOff 时 record 热路径仅多一次 bool/整数比较（Record
// 分派器首行判断后直呼实现，profilerOn 同款模式）。值摘要绝不全量
// D2H——GPU 走现成 Reduce/Max 内核取标量；Dump 只对 numel ≤
// dumpMaxNumel 的小张量全量。性能敏感路径勿开（诊断面与 gomlx 的取舍
// 一致：调试输出贵在正确性定位，不在热路径）。

// DebugLevel is the per-op debug verbosity (torch._debug-like tiers).
type DebugLevel int

const (
	// DebugOff disables all per-op debug output (production default).
	DebugOff DebugLevel = iota
	// DebugTrace prints one line per record: op name, input shapes,
	// residency, output dtype.
	DebugTrace
	// DebugSummary adds a value digest per output tensor: min/max/mean via
	// scalar reductions (resident GPU tensors go through the Reduce/Max
	// hooks — scalar D2H only, never a full copy).
	DebugSummary
	// DebugDump additionally dumps small tensors fully (numel ≤
	// dumpMaxNumel); larger tensors stay summary-only.
	DebugDump
)

// dumpMaxNumel bounds the full-dump tier (DebugDump): larger tensors keep
// the summary digest.
const dumpMaxNumel = 4096

// TraceArea is one diagnostic trace region (bitmask).
type TraceArea uint32

// Trace regions (each replaces one former *_TRACE env var).
const (
	AreaCapture    TraceArea = 1 << iota // CUDA graph capture rejects + capture steps
	AreaTrainGraph                       // CaptureTrainGraph stages (arena alloc, fwd/bwd capture done)
	AreaLT                               // cublasLt plan hits/misses per GEMM
	AreaHook                             // GPU dispatch entries (per-op shapes/residency)
	AreaAlloc                            // device alloc/free lifecycle
	AreaFetch                            // D2H run-walk details
)

// EnvDebug is the single environment variable seeding the initial debug
// level (read once in init; integer DebugLevel value, empty/invalid = off).
// Runtime changes go through SetDebug; no per-area env split.
const EnvDebug = "GOTORCH_DEBUG"

var (
	debugLevel  = DebugOff
	traceAreas  TraceArea
	anomalyMode bool
	debugSink   io.Writer = os.Stderr
	// traceChanged propagates the trace mask into internal/gpu (set once
	// by gotorch/gpu's init via SetTracePropagator; nil-safe no-op before).
	traceChanged = func() {}
	// debugInside re-entrancy guard: the summary tier's Min/Max/Mean
	// reductions are recorded ops themselves — without the flag each one
	// re-enters debugRecordLine (infinite recursion).
	debugInside bool
)

// SetTracePropagator registers the internal/gpu mirror callback (called
// from gotorch/gpu init, which imports internal/gpu — gotorch itself must
// not, import cycle).
func SetTracePropagator(fn func(TraceArea)) { traceChanged = func() { fn(traceAreas) } }

func init() {
	if v := os.Getenv(EnvDebug); v != "" {
		var n int
		if _, err := fmt.Sscanf(v, "%d", &n); err == nil && n >= 0 && n <= int(DebugDump) {
			debugLevel = DebugLevel(n)
		}
	}
}

// SetDebug sets the per-op verbosity tier.
func SetDebug(l DebugLevel) { debugLevel = l }

// GetDebug reports the current verbosity tier.
func GetDebug() DebugLevel { return debugLevel }

// SetTrace selects the active trace regions (replaces the former set of
// per-region *_TRACE env vars; 0 disables all).
func SetTrace(areas TraceArea) {
	traceAreas = areas
	traceChanged()
}

// TraceOn reports whether a region is enabled (hot-path guard for other
// packages).
func TraceOn(a TraceArea) bool { return traceAreas&a != 0 }

// SetAnomaly toggles anomaly detection: every record stores its call stack
// on the graph node (bounded cost — one runtime.Callers per op), and a
// non-finite backward result reports "Error in 'X': forward trace: ..."
// (torch.autograd.set_detect_anomaly analogue).
func SetAnomaly(on bool) { anomalyMode = on }

// SetSink redirects debug/trace output (default stderr). nil resets to
// stderr.
func SetSink(w io.Writer) {
	if w == nil {
		w = os.Stderr
	}
	debugSink = w
}

// DebugSink returns the current diagnostic sink (internal escape hatch for
// gpu-layer taps that live outside this package's reach).
func DebugSink() io.Writer { return debugSink }

// debugActive reports whether the per-op tier is on (hot-path guard).
func debugActive() bool { return debugLevel != DebugOff }

// dbgLock serializes writes across debug sinks (output only; the state
// flags stay single-goroutine by design).
var dbgLock sync.Mutex

// debugf writes one formatted debug line to the sink.
func debugf(format string, args ...any) {
	dbgLock.Lock()
	defer dbgLock.Unlock()
	fmt.Fprintf(debugSink, format, args...)
}

// anomalyNode is the stored forward trace attached to a graph Node.
type anomalyNode struct {
	pcs  [32]uintptr
	n    int
	file string
	line int
}

// anomalyCapture records the caller stack at record time. file/line pin
// the first frame outside the gotorch package AND the stdlib (the op's
// application call site); runtime/testing frames are noise here.
func anomalyCapture() *anomalyNode {
	a := &anomalyNode{}
	a.n = runtime.Callers(4, a.pcs[:])
	if a.n > 0 {
		frames := runtime.CallersFrames(a.pcs[:a.n])
		for {
			f, more := frames.Next()
			// skip gotorch-internal frames by package-name prefix (file
			// paths can't discriminate — user code may live under a
			// /gotorch/ directory)
			if !strings.HasPrefix(f.Function, "gotorch.") {
				a.file, a.line = f.File, f.Line
				break
			}
			if !more {
				break
			}
		}
	}
	return a
}

// anomalyTrace renders the stored stack (frames outside gotorch; the
// op-defining call chain).
func (a *anomalyNode) anomalyTrace() string {
	var sb strings.Builder
	frames := runtime.CallersFrames(a.pcs[:a.n])
	for {
		f, more := frames.Next()
		if !strings.HasPrefix(f.Function, "gotorch.") {
			fmt.Fprintf(&sb, "\n  %s\n      %s:%d", f.Function, f.File, f.Line)
		}
		if !more {
			break
		}
	}
	return sb.String()
}

// anomalyCheck inspects one node's gradients for non-finite values (CPU
// Data() walk; resident grads fetch through the existing hook — anomaly
// mode is a diagnostics tier, the D2H is accepted). Fetch failure is a
// transport problem, not a numerics verdict: Warn (diagnosis continues on
// the remaining grads) instead of the non-finite error.
func anomalyCheck[T DType](n *Node[T], grads []*Tensor[T]) error {
	for i, g := range grads {
		if g == nil {
			continue
		}
		ok, ferr := finiteTensor(g)
		if ferr != nil {
			warnf("anomaly", "op", n.Name, "slot", i, "fetch_err", ferr)
			continue
		}
		if !ok {
			loc := ""
			if n.Anomaly != nil {
				loc = fmt.Sprintf("forward trace (op '%s' recorded at %s:%d):%s",
					n.Name, n.Anomaly.file, n.Anomaly.line, n.Anomaly.anomalyTrace())
			} else {
				loc = fmt.Sprintf("no forward trace (recorded before SetAnomaly(true)): op '%s'", n.Name)
			}
			return fmt.Errorf("anomaly: non-finite gradient in slot %d of '%s': %s", i, n.Name, loc)
		}
	}
	return nil
}

// finiteTensor reports whether every element is finite (float flavors; the
// int/bool dtypes are always finite). fetchErr distinguishes transport
// failure (Warn on the caller side) from a genuine non-finite verdict.
func finiteTensor[T DType](t *Tensor[T]) (ok bool, fetchErr error) {
	switch xs := any(t).(type) {
	case *Tensor[float32]:
		if xs.Impl.Dev != nil && GPUHook != nil && GPUHook.FetchToHost != nil {
			h, err := GPUHook.FetchToHost(xs.Contiguous())
			if err != nil {
				return false, err
			}
			xs = h
		}
		for _, v := range xs.Data() {
			if math.IsNaN(float64(v)) || math.IsInf(float64(v), 0) {
				return false, nil
			}
		}
	case *Tensor[float64]:
		for _, v := range xs.Data() {
			if math.IsNaN(v) || math.IsInf(v, 0) {
				return false, nil
			}
		}
	}
	return true, nil
}

// tensorDigest is one DebugSummary value digest: min/max/mean scalars.
type tensorDigest struct {
	min, max, mean float64
}

// digestOf computes the summary via scalar reductions only (CPU folds data
// in one pass; resident GPU tensors go through the Reduce/Max hooks —
// three scalar reads, never a full D2H).
func digestOf[T DType](t *Tensor[T]) (tensorDigest, error) {
	var d tensorDigest
	toF := func(v T) float64 {
		switch x := any(v).(type) {
		case float32:
			return float64(x)
		case float64:
			return x
		}
		return 0
	}
	mean, err := Mean(t)
	if err != nil {
		return d, err
	}
	mv, err := mean.Item()
	if err != nil {
		return d, err
	}
	d.mean = toF(mv)
	mx, err := Max(t)
	if err != nil {
		return d, err
	}
	mxv, err := mx.Item()
	if err != nil {
		return d, err
	}
	d.max = toF(mxv)
	mn, err := Min(t)
	if err != nil {
		return d, err
	}
	mnv, err := mn.Item()
	if err != nil {
		return d, err
	}
	d.min = toF(mnv)
	return d, nil
}

// debugDumpTensor prints the full payload of a small tensor; resident input
// is fetched (dump tier implies diagnostics, D2H acceptable here).
func debugDumpTensor[T DType](name string, t *Tensor[T]) {
	h := t
	if h.Impl.Dev != nil && GPUHook != nil && GPUHook.FetchToHost != nil {
		if hf, ok := any(h).(*Tensor[float32]); ok {
			if hAny, err2 := GPUHook.FetchToHost(hf.Contiguous()); err2 == nil {
				h = any(hAny).(*Tensor[T])
			} else {
				debugf("DEBUG dump %s fetch_err=%v\n", name, err2)
				return
			}
		}
	}
	d := h.Data()
	debugf("DEBUG dump %s shape=%v numel=%d data=%v\n", name, h.Impl.Sizes, h.Impl.Numel, debugClip(d, 64))
}

// tracef writes one `TRACE <op> key=value…` line to the sink (guard at the
// call site via TraceOn; this helper only formats).
func tracef(op string, kv ...any) {
	fmt.Fprintf(debugSink, "TRACE %s %s\n", op, kvLine(kv...))
}

// infof / warnf / errorf write the lifecycle/diagnostic levels to the sink
// (unified exit: no gotorch diagnostic prints to stdout/stderr directly).
func infof(op string, kv ...any)  { fmt.Fprintf(debugSink, "INFO %s %s\n", op, kvLine(kv...)) }
func warnf(op string, kv ...any)  { fmt.Fprintf(debugSink, "WARN %s %s\n", op, kvLine(kv...)) }
func errorf(op string, kv ...any) { fmt.Fprintf(debugSink, "ERROR %s %s\n", op, kvLine(kv...)) }

// WarnInit is the subpackage escape hatch (nn/initx etc. cannot reach the
// unexported warnf): one WARN line on the unified sink.
func WarnInit(op, msg string) { warnf(op, "msg", msg) }

// kvLine renders key=value pairs (k1,v1,k2,v2,…) with single spaces
// (debug-only; exported for the gpu-layer trace taps).
func KVLine(kv ...any) string {
	var sb strings.Builder
	for i := 0; i < len(kv); i += 2 {
		if i > 0 {
			sb.WriteByte(' ')
		}
		fmt.Fprintf(&sb, "%v=%v", kv[i], kv[i+1])
	}
	return sb.String()
}

// kvLine is the package-internal spelling.
func kvLine(kv ...any) string { return KVLine(kv...) }

// debugClip renders a numeric slice with head/tail truncation (debug-only;
// per-element fmt on the float flavors).
func debugClip[T DType](d []T, n int) string {
	if len(d) <= n {
		var parts []string
		for _, v := range d {
			parts = append(parts, fmt.Sprintf("%v", v))
		}
		return "[" + strings.Join(parts, " ") + "]"
	}
	var parts []string
	for _, v := range d[:n/2] {
		parts = append(parts, fmt.Sprintf("%v", v))
	}
	head := strings.Join(parts, " ")
	parts = nil
	for _, v := range d[len(d)-n/2:] {
		parts = append(parts, fmt.Sprintf("%v", v))
	}
	return "[" + head + " ... " + strings.Join(parts, " ") + "]"
}

// dtypeNameOf returns the element dtype label for debug lines.
func dtypeNameOf[T DType](t *Tensor[T]) string {
	switch any(t).(type) {
	case *Tensor[float32]:
		return "f32"
	case *Tensor[float64]:
		return "f64"
	case *Tensor[int64]:
		return "i64"
	case *Tensor[bool]:
		return "bool"
	default:
		return fmt.Sprintf("%T", any(t))
	}
}

// debugRecordLine is the DebugTrace/DebugSummary/DebugDump per-op line from
// the record dispatcher: `DEBUG <op> in0=[…]@cpu:f32 in1=… -> out=[…]@gpu:f32`
// plus the value digest at summary tier (`finite=yes|no` from the reduction
// results, `zero=true` when min==max==0; norm only on the dump tier).
func debugRecordLine[T DType](opName string, inputs []*Tensor[T], out *Tensor[T]) {
	if debugInside {
		return // digest reductions re-entering Record
	}
	var sb strings.Builder
	fmt.Fprintf(&sb, "DEBUG %s", opName)
	for i, in := range inputs {
		fmt.Fprintf(&sb, " in%d=%s", i, tensorTag(in))
	}
	fmt.Fprintf(&sb, " -> out=%s", tensorTag(out))
	if debugLevel >= DebugSummary {
		debugInside = true
		d, derr := digestOf(out)
		debugInside = false
		if derr == nil {
			fmt.Fprintf(&sb, " min=%.4g max=%.4g mean=%.4g finite=%s",
				d.min, d.max, d.mean, finiteWord(d.min, d.max))
			if d.min == 0 && d.max == 0 {
				sb.WriteString(" zero=true")
			}
		} else {
			fmt.Fprintf(&sb, " digest_err=%v", derr)
		}
	}
	debugf("%s\n", sb.String())
	if debugLevel >= DebugDump && out.Impl.Numel <= dumpMaxNumel {
		debugDumpTensor(opName+".out", out)
	}
}

// tensorTag renders the `shape@dev:dtype` summary (e.g.
// `[4,16,160,160]@gpu:f32`; resident tensors tag `@gpu`, host `@cpu`).
func tensorTag[T DType](t *Tensor[T]) string {
	dev := "cpu"
	if t.Impl.Dev != nil {
		dev = "gpu"
	}
	return fmt.Sprintf("%v@%s:%s", shapeCSV(t.Impl.Sizes), dev, dtypeNameOf(t))
}

// shapeCSV renders sizes comma-separated (`[4,16,160,160]`; %v gives
// space-separated — the audit spec pins commas).
func shapeCSV(sizes []int) string {
	var sb strings.Builder
	sb.WriteByte('[')
	for i, s := range sizes {
		if i > 0 {
			sb.WriteByte(',')
		}
		fmt.Fprintf(&sb, "%d", s)
	}
	sb.WriteByte(']')
	return sb.String()
}

// finiteWord summarizes finiteness from already-reduced scalars: the
// min/max pair bounds every element, so both finite ⇒ finite.
func finiteWord(min, max float64) string {
	if math.IsNaN(min) || math.IsNaN(max) || math.IsInf(min, 0) || math.IsInf(max, 0) {
		return "no"
	}
	return "yes"
}

// traceHookChanged propagates the trace/alloc/launch-sync switches into
// the gpu layer (no-op until gotorch/gpu links the GPUHook; kept separate
// from SetTrace to avoid an internal/gpu import cycle).
var traceHookChanged = func() {}
