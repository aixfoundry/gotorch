package gotorch

// onnx_trace.go: ONNX 导出的 tracing 挂点（torch.onnx.export 的 trace 阶段
// 等价物）。沿 gradMode/autocast 先例：包级单 goroutine、无锁；tracingMode
// 默认关，关闭时 record 只多一次布尔比较，行为逐位不变。开启时 record 照常
// 执行真实前向（trace 需要值流动且保持 eager 语义），额外把每个算子捕获为
// 中性结构 TraceOp/TraceTensor——root 不认识 ONNX，onnx 子包消费该结构写
// wire，包分界防环。

// TraceValueKind classifies a captured value's role in the traced graph.
type TraceValueKind uint8

const (
	TraceInput TraceValueKind = iota + 1 // declared graph input (sample)
	TraceValue                           // op output
	TraceConst                           // first-touched tensor, baked as an initializer (parameters)
)

// TraceTensor is one traced value: a graph input, an op output, or a
// constant initializer. Data snapshots constants in logical element order
// ([]T, dtype visible via Elem's dynamic type); it is nil for inputs and
// op outputs.
type TraceTensor struct {
	ID    int64
	Kind  TraceValueKind
	Elem  any // zero value of the element type (float32(0) → ONNX FLOAT)
	Shape []int
	Data  any
}

// TraceOp is one captured forward step (a gotorch record op, not yet an
// ONNX node — the onnx package maps/decomposes it). Attrs carries the op's
// scalar geometry (kernel/stride/pad/dim/epsilon …) set via TraceAttrs
// before the record — values that are Go parameters, not tensors, and thus
// invisible to value-flow tracing.
type TraceOp struct {
	OpName   string         // record name, e.g. "MatMul", "GELU", "T"
	InputIDs []int64        // TraceTensor IDs in slot order
	OutputID int64          //
	Attrs    map[string]any // scalar parameters ([]int geometry, float64 eps, int64 trace IDs …)
}

// TraceGraph is the neutral capture one forward pass produces.
type TraceGraph struct {
	Inputs  []*TraceTensor         // declared sample inputs, in order
	Outputs []*TraceTensor         // graph outputs, in order
	Ops     []*TraceOp             // program order (= topological order)
	Values  map[int64]*TraceTensor // every ID → descriptor
}

var (
	tracingMode   = false
	traceActive   *TraceGraph
	traceSeen     = map[any]int64{} // tensor Impl → trace ID
	tracePend     map[string]any    // pending TraceAttrs payload (consumed by the next capture)
	traceSuppress int               // >0: fused-body records are not captured (TracePause)
)

// IsTracingEnabled reports whether forward calls are being captured.
func IsTracingEnabled() bool { return tracingMode }

// TraceGraphStart begins a fresh capture (resetting any previous one).
func TraceGraphStart() {
	tracingMode = true
	traceActive = &TraceGraph{Values: map[int64]*TraceTensor{}}
	traceSeen = map[any]int64{}
	tracePend = nil
	traceSuppress = 0
}

// TraceMarkInput declares t as a graph input of the active trace (call
// before the forward, in input order). Re-marking an already-captured
// tensor is a no-op (the first position wins).
func TraceMarkInput[T DType](t *Tensor[T]) {
	if traceActive == nil {
		return
	}
	if _, ok := traceSeen[any(t.Impl)]; ok {
		return // already captured; first position wins
	}
	var z T
	tt := &TraceTensor{ID: int64(len(traceSeen)), Kind: TraceInput, Elem: any(z), Shape: t.Shape()}
	traceSeen[any(t.Impl)] = tt.ID
	traceActive.Values[tt.ID] = tt
	traceActive.Inputs = append(traceActive.Inputs, tt)
}

// TraceMarkInputAny is TraceMarkInput for any single-dtype tensor wrapper
// (the onnx package's mixed-dtype ExportN entry; no-op off-trace and for
// unrecognized wrappers).
func TraceMarkInputAny(t any) {
	switch v := t.(type) {
	case *Tensor[float32]:
		TraceMarkInput(v)
	case *Tensor[float64]:
		TraceMarkInput(v)
	case *Tensor[int64]:
		TraceMarkInput(v)
	case *Tensor[bool]:
		TraceMarkInput(v)
	}
}

// TraceMarkOutputAny is TraceMarkOutput for any single-dtype tensor wrapper.
func TraceMarkOutputAny(t any) {
	switch v := t.(type) {
	case *Tensor[float32]:
		TraceMarkOutput(v)
	case *Tensor[float64]:
		TraceMarkOutput(v)
	case *Tensor[int64]:
		TraceMarkOutput(v)
	case *Tensor[bool]:
		TraceMarkOutput(v)
	}
}

// TraceMarkOutput declares t as a graph output of the active trace (call
// after the forward). Values outside the capture snapshot as initializers.
func TraceMarkOutput[T DType](t *Tensor[T]) {
	if traceActive == nil {
		return
	}
	id, ok := traceSeen[any(t.Impl)]
	if !ok {
		var z T
		tt := &TraceTensor{ID: int64(len(traceSeen)), Kind: TraceConst, Elem: any(z), Shape: t.Shape(), Data: any(t.CloneImpl().Data)}
		id = tt.ID
		traceSeen[any(t.Impl)] = id
		traceActive.Values[id] = tt
	}
	tt := traceActive.Values[id]
	traceActive.Outputs = append(traceActive.Outputs, tt)
}

// TraceMarkConst registers t in the active trace as a constant (initializer
// snapshot) without consuming it as an op slot — the onnx exporter uses the
// returned ID as an extra node input (e.g. BatchNormalization's running
// statistics). No-op off-trace; re-marking returns the existing ID.
func TraceMarkConst[T DType](t *Tensor[T]) (int64, bool) {
	if traceActive == nil {
		return 0, false
	}
	if id, ok := traceSeen[any(t.Impl)]; ok {
		return id, true
	}
	var z T
	tt := &TraceTensor{
		ID:    int64(len(traceSeen)),
		Kind:  TraceConst,
		Elem:  any(z),
		Shape: t.Shape(),
		Data:  any(t.CloneImpl().Data),
	}
	traceSeen[any(t.Impl)] = tt.ID
	traceActive.Values[tt.ID] = tt
	return tt.ID, true
}

// TraceGraphTake atomically disables tracing and returns the capture.
func TraceGraphTake() *TraceGraph {
	tracingMode = false
	t := traceActive
	traceActive = nil
	traceSeen = map[any]int64{}
	tracePend = nil
	traceSuppress = 0
	return t
}

// TraceAttrs stages scalar op parameters for the next capture. Off-trace
// this is one nil-map check plus an early return — no allocation; on-trace
// it must precede the record call whose op consumes the values (traceCapture
// takes and clears the payload, so non-attr ops are never polluted). kv is
// flat key/value pairs to keep the off-trace path allocation-free.
func TraceAttrs(kv ...any) {
	if traceActive == nil {
		return
	}
	m := make(map[string]any, len(kv)/2)
	for i := 0; i+1 < len(kv); i += 2 {
		m[kv[i].(string)] = kv[i+1]
	}
	tracePend = m
}

// TracePause suspends capture inside a fused body (nn Custom nodes compose
// root records like MatMul/Add internally; those are the Custom node's
// implementation detail, not the graph the caller expressed). The matching
// TraceResume re-enables; both nest. tracingMode itself stays on, so the
// Custom node's own record still captures.
func TracePause() {
	if traceActive != nil {
		traceSuppress++
	}
}

// TraceResume re-enables capture after TracePause (no-op off-trace).
func TraceResume() {
	if traceActive != nil && traceSuppress > 0 {
		traceSuppress--
	}
}

// TraceID returns the captured trace ID of t (a value captured earlier in
// the trace — e.g. an int64 index tensor consumed by a fused Custom node).
// ok is false when tracing is off or t has not been captured.
func TraceID[T DType](t *Tensor[T]) (int64, bool) {
	if traceActive == nil {
		return 0, false
	}
	id, ok := traceSeen[any(t.Impl)]
	return id, ok
}

// traceCapture records one op into the active trace. First-touched inputs
// become initializers (parameters bake into the model, torch.onnx style);
// sample inputs were pre-marked and hit the seen map.
func traceCapture[T DType](opName string, inputs []*Tensor[T], out *Tensor[T]) {
	if traceActive == nil || traceSuppress > 0 {
		return
	}
	idOf := func(t *Tensor[T]) int64 {
		key := any(t.Impl)
		if id, ok := traceSeen[key]; ok {
			return id
		}
		var z T
		tt := &TraceTensor{
			ID:    int64(len(traceSeen)),
			Kind:  TraceConst,
			Elem:  any(z),
			Shape: t.Shape(),
			Data:  any(t.CloneImpl().Data), // logical order whatever the strides
		}
		traceSeen[key] = tt.ID
		traceActive.Values[tt.ID] = tt
		return tt.ID
	}
	// identity op (forward returned an input alias, e.g. Contiguous on a
	// contiguous tensor): the node adds no value, drop it — the staged
	// attrs payload stays pending for the real op that follows.
	if len(inputs) == 1 && any(out.Impl) == any(inputs[0].Impl) {
		return
	}
	attrs := tracePend
	tracePend = nil
	op := &TraceOp{OpName: opName, InputIDs: make([]int64, len(inputs)), Attrs: attrs}
	for i, in := range inputs {
		op.InputIDs[i] = idOf(in)
	}
	op.OutputID = idOf(out)
	tt := traceActive.Values[op.OutputID]
	tt.Kind, tt.Data = TraceValue, nil // an op consumes the value, not a snapshot
	traceActive.Ops = append(traceActive.Ops, op)
}
