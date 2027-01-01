package gotorch

import (
	"context"
	"fmt"
	"io"
	"log/slog"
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
	// DebugOff disables all diagnostics (production default): per-op lines,
	// lifecycle events, watchdog, leak alarm, launch journal, alloc summary
	// — everything resets.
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

	// DebugOn is the one-switch diagnostic bundle (值摘要行 + Info/Warn
	// 生命周期 + watchdog 60s + leak alarm 8MiB/step + launch journal 64
	// 条 + alloc 聚合行 + anomaly)。用户只需 SetDebug(DebugOn) 或
	// GOTORCH_DEBUG=1；定向排查（区域过滤/窗口采样/dump 体量）见
	// SetTrace/SetDebugSteps/SetDebugSample/SetDump 高级面。
	DebugOn = DebugSummary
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
	// debugSteps/[debugFirst,debugLast) 窗口与 debugSample 采样：step
	// 计数接 AdvanceDebugStep（trainer/Fit 每 step 调一次；无 step 语境
	// 的推理调用恒在窗口内——debugStepCount<0）。窗口外 level 视为 Off，
	// sink 与区域 trace filter 不受影响。
	debugFirst, debugLast int = 0, maxInt
	debugSample               = 1
	debugStepCount            = -1
	debugInWindow             = true
	// traceChanged propagates the trace mask into internal/gpu (set once
	// by gotorch/gpu's init via SetTracePropagator; nil-safe no-op before).
	traceChanged = func() {}
	// debugInside re-entrancy guard: the summary tier's Min/Max/Mean
	// reductions are recorded ops themselves — without the flag each one
	// re-enters debugRecordLine (infinite recursion).
	debugInside bool
)

// maxInt is the open-right window bound (no max-int literal in the
// language; arithmetic overflow unreachable at step counts).
const maxInt = int(^uint(0) >> 1)

// gpuJournalArm / gpuJournalDisarm 窗口联动的 journal 接线（注册点由
// gpu 包 init 写入；nil-safe no-op——纯 CPU 构建或未链接 gpu 包）。
var (
	gpuJournalArm    = func() {}
	gpuJournalDisarm = func() {}
)

// SetWindowJournalHooks 注册窗口→journal 联动钩子（gotorch/gpu init 调用；
// arm 进窗启用 journal，disarm 出窗恢复）。internal 布线点：debug 包不得
// import gpu（上层依赖方向）。
func SetWindowJournalHooks(arm, disarm func()) {
	gpuJournalArm, gpuJournalDisarm = arm, disarm
}

// SetDebugSteps restricts the level gate to [first, last) steps (torch
// profiler schedule 先例): outside the window debugActive reads Off, the
// sink and trace-area filters stay live. last<=first disables the level
// gate entirely. Inference callers without a step context are always
// inside (AdvanceDebugStep not called).
func SetDebugSteps(first, last int) {
	debugFirst, debugLast = first, last
	recalcDebugWindow()
}

// SetDebugSample admits one full step every n (n<=1 = every step; torch
// profiler schedule repeat 先例). Combines with SetDebugSteps: sample hits
// outside the window stay silent.
func SetDebugSample(n int) {
	debugSample = n
	recalcDebugWindow()
}

// AdvanceDebugStep advances the trainer step counter (Fit/Trainer step
// 序各调一次；推理链不调——恒在窗口内).
func AdvanceDebugStep() {
	if debugStepCount < 0 {
		debugStepCount = 0
	} else {
		debugStepCount++
	}
	recalcDebugWindow()
}

// recalcDebugWindow folds first/last/sample into the one hot-path bool.
// Steps never advanced (debugStepCount<0) ride the window gate too, but
// with the default open window (first=0,last=maxInt) they are always in —
// the inference-with-no-step-context case.
//
// 窗口=深查模式联动：进窗自动启用 launch journal（容量取当前 SetLaunch-
// Journal 设定或默认 64），出窗恢复——深查窗内的 CUDA error 自动带
// 第一现场，无需预先手工开 journal。
func recalcDebugWindow() {
	var in bool
	noStepCtx := debugStepCount < 0
	if noStepCtx {
		in = 0 < debugLast && debugFirst <= 0
	} else {
		in = debugStepCount >= debugFirst && debugStepCount < debugLast
		if debugSample > 1 {
			in = in && debugStepCount%debugSample == 0
		}
	}
	if in != debugInWindow {
		debugInWindow = in
		if !noStepCtx { // 无 step 语境的推理不联动（窗语义属训练步）
			if in {
				gpuJournalArm()
			} else {
				gpuJournalDisarm()
			}
		}
	}
}

// SetTracePropagator registers the internal/gpu mirror callback (called
// from gotorch/gpu init, which imports internal/gpu — gotorch itself must
// not, import cycle).
func SetTracePropagator(fn func(TraceArea)) { traceChanged = func() { fn(traceAreas) } }

// SetTrace sets the whole trace-area mask (propagates via
// SetTracePropagator; nil-safe no-op before gpu's init).
func SetTrace(a TraceArea) {
	traceAreas = a
	traceChanged()
}

// TraceAreas reports the current mask.
func TraceAreas() TraceArea { return traceAreas }

// TraceOn reports whether a region is enabled.
func TraceOn(a TraceArea) bool { return traceAreas&a != 0 }

func init() {
	if v := os.Getenv(EnvDebug); v != "" {
		var n int
		if _, err := fmt.Sscanf(v, "%d", &n); err == nil && n >= 0 && n <= int(DebugDump) {
			debugLevel = DebugLevel(n)
			if debugLevel >= DebugSummary { // env=1（或 2/3）触发整套 bundle
				SetAnomaly(true)
				traceAreas = AreaCapture | AreaTrainGraph | AreaLT | AreaHook | AreaAlloc | AreaFetch
				traceChanged()
			}
		}
	}
}

// ---- slog 桥 ----
//
// severity 主轴：Trace=逐 op 流量行、Debug=值摘要、Info=生命周期、
// Warn=降级/可疑、Error=已吞但值得留痕。自定义 LevelTrace=-8 在 slog
// 官方 Level 语义内（LevelDebug-4 之下）。桥接 Handler 把 slog 记录渲染
// 成统一 `<LEVEL> <op> key=value…` 行写 debugSink——TextHandler 兼容
// key=value 渲染，包一层级前缀。单 goroutine 无锁假设沿 profiler 先例
// （引擎跑调用方 goroutine）；并发使用者自行包同步（与 SetSink 同约）。

// LevelTrace is the per-op flow-line severity (slog custom level, -8).
const LevelTrace = slog.Level(-8)

// Handler adapts slog to the unified debug sink: renders `LEVEL op k=v…`.
// Level names print via the standard Label mapping plus Trace.
type Handler struct{ inner *slog.TextHandler }

// NewDebugHandler wraps debugSink as a slog handler.
func NewDebugHandler() slog.Handler {
	return &Handler{inner: slog.NewTextHandler(debugSink, &slog.HandlerOptions{
		Level: slog.LevelDebug - 4, // admit LevelTrace
		ReplaceAttr: func(groups []string, a slog.Attr) slog.Attr {
			if a.Key == slog.TimeKey && len(groups) == 0 {
				return slog.Attr{} // drop time — the unified line is LEVEL op k=v
			}
			if a.Key == slog.LevelKey && len(groups) == 0 {
				if lv, ok := a.Value.Any().(slog.Level); ok {
					name := "TRACE"
					switch {
					case lv >= slog.LevelError:
						name = "ERROR"
					case lv >= slog.LevelWarn:
						name = "WARN"
					case lv >= slog.LevelInfo:
						name = "INFO"
					case lv >= slog.LevelDebug:
						name = "DEBUG"
					}
					return slog.String(slog.LevelKey, name)
				}
			}
			return a
		},
	})}
}

// Handle renders one record through the TextHandler (the level prefix and
// key=value shape come from ReplaceAttr + TextHandler itself).
func (h *Handler) Handle(ctx context.Context, r slog.Record) error { return h.inner.Handle(ctx, r) }

// WithAttrs / WithGroup delegate (stateless adapter).
func (h *Handler) WithAttrs(attrs []slog.Attr) slog.Handler {
	return &Handler{inner: h.inner.WithAttrs(attrs).(*slog.TextHandler)}
}
func (h *Handler) WithGroup(name string) slog.Handler {
	return &Handler{inner: h.inner.WithGroup(name).(*slog.TextHandler)}
}
func (h *Handler) Enabled(ctx context.Context, l slog.Level) bool {
	return h.inner.Enabled(ctx, l)
}

// Slogger returns a *slog.Logger writing the unified format to the
// current sink. Severity axis: Trace=逐 op 流量、Debug=值摘要、
// Info=生命周期、Warn=降级、Error=已吞留痕。
func Slogger() *slog.Logger { return slog.New(NewDebugHandler()) }

// SetDebug shim mapping（slog 化后的兼容面）：Trace→LevelTrace 流量行、
// Summary→LevelDebug 值摘要、Dump→独立 SetDump（改变输出体量而非事件
// 重要性）。
//
// DebugOn/DebugOff 是整套诊断 bundle 的开关（不只是 per-op 分档）：
// DebugOn 同时启用 Info/Warn 生命周期事件、watchdog（60s）、leak alarm
// （8MiB/step）、launch journal（64 条）、alloc 聚合行与 anomaly——
// 事后第一现场四件套默认随 bundle 在，用户不需要知道它们存在；
// DebugOff 全关归零。bundle 的 GPU 侧接线经 debugBundleHooks 注册点
// （gotorch/gpu init 写入，纯 CPU 构建 nil-safe）。
func SetDebug(l DebugLevel) {
	prevOff, nowOff := debugLevel == DebugOff, l == DebugOff
	debugLevel = l
	switch {
	case l >= DebugSummary:
		SetAnomaly(true)
		traceAreas = AreaCapture | AreaTrainGraph | AreaLT | AreaHook | AreaAlloc | AreaFetch
		traceChanged()
		if !prevOff { // 已在 bundle：只调档，不重挂设施
			return
		}
		if fn := bundleHooks.arm; fn != nil {
			fn()
		}
	case nowOff:
		SetAnomaly(false)
		traceAreas = 0
		traceChanged()
		if fn := bundleHooks.disarm; fn != nil {
			fn()
		}
	}
}

// bundleHooks DebugOn/DebugOff 的 GPU 侧接线（arm=启用 watchdog/journal/
// alarm/alloc 聚合；disarm=全关归零）。gpu 包 init 注册。
var bundleHooks struct{ arm, disarm func() }

// SetDebugBundleHooks 注册 bundle GPU 侧接线（gotorch/gpu init 调用；
// internal 布线点，非用户面）。
func SetDebugBundleHooks(arm, disarm func()) { bundleHooks.arm, bundleHooks.disarm = arm, disarm }

// GetDebug reports the current verbosity tier.
func GetDebug() DebugLevel { return debugLevel }

// TraceOnPkg 区域守卫（gpu 层间接守卫；区域位掩码 internal——调试者
// 不做「选哪块」决策，DebugOn 全区域全事件。DebugOn 时掩码全开，
// DebugOff 全零——守卫结果随 bundle 走）。
func TraceOnPkg(a TraceArea) bool { return traceAreas&a != 0 }

// SetAnomaly toggles anomaly detection: every record stores its call stack
// on the graph node (bounded cost — one runtime.Callers per op), and a
// non-finite backward result reports "Error in 'X': forward trace: ..."
// (torch.autograd.set_detect_anomaly analogue). Bundle 接线点：DebugOn
// 自动置 true（internal 化——非用户面）。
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

// debugActive reports whether the per-op tier is on (hot-path guard: one
// bool + level check; the window fold lives in recalcDebugWindow).
func debugActive() bool { return debugLevel != DebugOff && debugInWindow }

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
// call site via TraceOnPkg; this helper only formats).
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
// the record dispatcher: `DEBUG <op> area=op in0=[…]@cpu:f32 … -> out=…`
// plus the value digest at summary tier (`finite=yes|no` from the reduction
// results, `zero=true` when min==max==0). 时机轴：窗口外（debugInWindow
// false）值摘要的 D2H 同步贵——行降为形状-only，窗口内全摘要。
func debugRecordLine[T DType](opName string, inputs []*Tensor[T], out *Tensor[T]) {
	if debugInside {
		return // digest reductions re-entering Record
	}
	var sb strings.Builder
	fmt.Fprintf(&sb, "DEBUG %s area=op", opName)
	for i, in := range inputs {
		fmt.Fprintf(&sb, " in%d=%s", i, tensorTag(in))
	}
	fmt.Fprintf(&sb, " -> out=%s", tensorTag(out))
	if debugLevel >= DebugSummary && debugInWindow {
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
	if debugLevel >= DebugDump && debugInWindow && out.Impl.Numel <= dumpMaxNumel {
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
