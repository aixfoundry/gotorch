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
// ONNX node — the onnx package maps/decomposes it).
type TraceOp struct {
	OpName   string  // record name, e.g. "MatMul", "GELU", "T"
	InputIDs []int64 // TraceTensor IDs in slot order
	OutputID int64
}

// TraceGraph is the neutral capture one forward pass produces.
type TraceGraph struct {
	Inputs  []*TraceTensor         // declared sample inputs, in order
	Outputs []*TraceTensor         // graph outputs, in order
	Ops     []*TraceOp             // program order (= topological order)
	Values  map[int64]*TraceTensor // every ID → descriptor
}

var (
	tracingMode = false
	traceActive *TraceGraph
	traceSeen   = map[any]int64{} // tensor Impl → trace ID
)

// IsTracingEnabled reports whether forward calls are being captured.
func IsTracingEnabled() bool { return tracingMode }

// TraceGraphStart begins a fresh capture (resetting any previous one).
func TraceGraphStart() {
	tracingMode = true
	traceActive = &TraceGraph{Values: map[int64]*TraceTensor{}}
	traceSeen = map[any]int64{}
}

// TraceMarkInput declares t as a graph input of the active trace (call
// before the forward, in input order).
func TraceMarkInput[T DType](t *Tensor[T]) {
	if traceActive == nil {
		return
	}
	var z T
	tt := &TraceTensor{ID: int64(len(traceSeen)), Kind: TraceInput, Elem: any(z), Shape: t.Shape()}
	traceSeen[any(t.Impl)] = tt.ID
	traceActive.Values[tt.ID] = tt
	traceActive.Inputs = append(traceActive.Inputs, tt)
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

// TraceGraphTake atomically disables tracing and returns the capture.
func TraceGraphTake() *TraceGraph {
	tracingMode = false
	t := traceActive
	traceActive = nil
	traceSeen = map[any]int64{}
	return t
}

// traceCapture records one op into the active trace. First-touched inputs
// become initializers (parameters bake into the model, torch.onnx style);
// sample inputs were pre-marked and hit the seen map.
func traceCapture[T DType](opName string, inputs []*Tensor[T], out *Tensor[T]) {
	if traceActive == nil {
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
	// contiguous tensor): the node adds no value, drop it.
	if len(inputs) == 1 && any(out.Impl) == any(inputs[0].Impl) {
		return
	}
	op := &TraceOp{OpName: opName, InputIDs: make([]int64, len(inputs))}
	for i, in := range inputs {
		op.InputIDs[i] = idOf(in)
	}
	op.OutputID = idOf(out)
	tt := traceActive.Values[op.OutputID]
	tt.Kind, tt.Data = TraceValue, nil // an op consumes the value, not a snapshot
	traceActive.Ops = append(traceActive.Ops, op)
}
