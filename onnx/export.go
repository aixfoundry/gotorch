package onnx

import (
	"encoding/binary"
	"fmt"
	"math"
	"os"

	torch "github.com/aixfoundry/gotorch"
)

// Forwarder is the export-side forward contract (nn.Forwarder[T] and any
// single-tensor module satisfy it structurally — this file-level interface
// avoids importing nn and keeps root free of onnx knowledge).
type Forwarder[T torch.DType] interface {
	Forward(*torch.Tensor[T]) (*torch.Tensor[T], error)
}

// Export traces model with sampleInputs (one Forward call each, in order)
// and writes the ONNX model file to path (torch.onnx.export semantics: run
// once, capture, serialize). Phase-one scope: float32/float64 matmul +
// elementwise graphs; parameters and constants bake into initializers.
func Export[T torch.DType](model Forwarder[T], path string, sampleInputs ...*torch.Tensor[T]) error {
	torch.TraceGraphStart()
	// defer TakeTrace unwinds tracingMode even when Forward errors (the
	// zero-regression red line: the flag must never leak).
	defer torch.TraceGraphTake()
	for _, in := range sampleInputs {
		torch.TraceMarkInput(in)
	}
	var outs []*torch.Tensor[T]
	for _, in := range sampleInputs {
		out, err := model.Forward(in)
		if err != nil {
			return fmt.Errorf("onnx: trace forward: %w", err)
		}
		outs = append(outs, out)
	}
	for _, o := range outs {
		torch.TraceMarkOutput(o)
	}
	trace := torch.TraceGraphTake()
	if len(trace.Ops) == 0 {
		return fmt.Errorf("onnx: empty trace (no ops captured)")
	}
	m, err := buildModel(trace)
	if err != nil {
		return err
	}
	return os.WriteFile(path, m, 0o644)
}

// exporter carries one export run's state.
type exporter struct {
	trace    *torch.TraceGraph
	wireName map[int64]string // trace ID → graph value name
	nodeMsgs [][]byte
	initMsgs [][]byte
	valInfos [][]byte // value_info for op outputs
	consts   map[string]int64
	tmp      int
}

// buildModel converts a trace into ModelProto wire bytes.
func buildModel(trace *torch.TraceGraph) ([]byte, error) {
	e := &exporter{
		trace:    trace,
		wireName: map[int64]string{},
		consts:   map[string]int64{},
	}
	g := &graphBuilder{}
	for _, in := range trace.Inputs {
		e.wireName[in.ID] = fmt.Sprintf("input_%d", in.ID)
		v := &valueInfoBuilder{}
		v.name(e.wireName[in.ID])
		v.tensorType(elemOf(in), dimsOf(in))
		g.input(v.w.b)
	}
	for _, op := range trace.Ops {
		if err := opEmitter(e, op); err != nil {
			return nil, err
		}
	}
	// value_info for every op output (ONNX GraphIR: intermediates typed)
	for _, op := range trace.Ops {
		v := &valueInfoBuilder{}
		v.name(e.wireName[op.OutputID])
		v.tensorType(elemOf(trace.Values[op.OutputID]), dimsOf(trace.Values[op.OutputID]))
		g.valueInfo(v.w.b)
	}
	for _, out := range trace.Outputs {
		v := &valueInfoBuilder{}
		v.name(e.wireName[out.ID])
		v.tensorType(elemOf(out), dimsOf(out))
		g.output(v.w.b)
	}
	for _, t := range e.initMsgs {
		g.initializer(t)
	}
	for _, n := range e.nodeMsgs {
		g.node(n)
	}
	g.name("gotorch_export")

	var m modelBuilder
	m.irVersion(irVersion)
	m.producerName("gotorch")
	m.graph(g.w.b)
	m.opsetImport("", opsetVersion) // default domain ai.onnx, opset 17
	return m.w.b, nil
}

// elemOf maps a trace tensor's Go element type to an ONNX elem_type.
func elemOf(t *torch.TraceTensor) int64 {
	switch t.Elem.(type) {
	case float32:
		return elemFloat
	case float64:
		return elemDouble
	case int32:
		return elemInt32
	case int64:
		return elemInt64
	case bool:
		return elemBool
	default:
		return elemFloat // unreachable for supported dtypes
	}
}

// dimsOf converts sizes to int64 dims.
func dimsOf(t *torch.TraceTensor) []int64 {
	dims := make([]int64, len(t.Shape))
	for i, d := range t.Shape {
		dims[i] = int64(d)
	}
	return dims
}

// nameOf resolves the graph value name of a trace ID. Outputs are claimed
// up-front by emit/helper/constF32; first touch of a remaining ID is a
// constant (parameter snapshot etc.).
func (e *exporter) nameOf(id int64) string {
	if n, ok := e.wireName[id]; ok {
		return n
	}
	if id >= synthID {
		panic(fmt.Sprintf("onnx: internal: unresolved synthetic id %d", id))
	}
	name, err := e.constOf(id)
	if err != nil {
		panic(err) // unreachable: emitters only reference captured IDs
	}
	return name
}

// emit builds a NodeProto via fn and appends it.
func (e *exporter) emit(opType string, inIDs []int64, outID int64, attrs func(*nodeBuilder)) {
	e.wireName[outID] = fmt.Sprintf("v_%d", outID) // claim before inputs resolve
	n := &nodeBuilder{}
	n.opType(opType)
	for _, id := range inIDs {
		n.input(e.nameOf(id))
	}
	n.output(e.wireName[outID])
	n.name(fmt.Sprintf("n_%d", len(e.nodeMsgs)))
	if attrs != nil {
		attrs(n)
	}
	e.nodeMsgs = append(e.nodeMsgs, n.w.b)
}

// synthID is the base of the synthetic ID space (trace IDs are dense from
// 0, so 1<<40 never collides).
const synthID = int64(1) << 40

// helper emits a node producing a fresh intermediate value (decomposition
// temporaries) and returns its synthetic trace ID.
func (e *exporter) helper(opType string, inIDs ...int64) int64 {
	e.tmp++
	id := synthID + int64(e.tmp)
	e.wireName[id] = fmt.Sprintf("tmp_%d", e.tmp)
	n := &nodeBuilder{}
	n.opType(opType)
	for _, in := range inIDs {
		n.input(e.nameOf(in))
	}
	n.output(e.wireName[id])
	n.name(e.wireName[id])
	e.nodeMsgs = append(e.nodeMsgs, n.w.b)
	return id
}

// constF32 registers a float32 scalar initializer and returns its synthetic
// ID (key dedupes across decomposition instances).
func (e *exporter) constF32(key string, v float32) int64 {
	if id, ok := e.consts[key]; ok {
		return id
	}
	e.tmp++
	id := synthID + int64(e.tmp)
	e.consts[key] = id
	e.wireName[id] = fmt.Sprintf("c_%d", e.tmp)
	t := &tensorBuilder{}
	t.name(e.wireName[id])
	t.dataType(elemFloat)
	t.dims([]int64{})
	t.floatData([]float32{v})
	e.initMsgs = append(e.initMsgs, t.w.b)
	return id
}

// constOf materializes a trace constant (parameter etc.) as an initializer
// on first touch and returns its wire name.
func (e *exporter) constOf(id int64) (string, error) {
	tt := e.trace.Values[id]
	if tt == nil || tt.Data == nil {
		return "", fmt.Errorf("onnx: trace value %d has no snapshot (op output referenced before its node)", id)
	}
	name := fmt.Sprintf("init_%d", id)
	e.wireName[id] = name
	t := &tensorBuilder{}
	t.name(name)
	t.dataType(elemOf(tt))
	t.dims(dimsOf(tt))
	switch data := tt.Data.(type) {
	case []float32:
		t.rawData(f32le(data))
	case []float64:
		t.rawData(f64le(data))
	case []int64:
		t.rawData(i64le(data))
	case []int32:
		t.rawData(i32le(data))
	case []bool:
		t.rawData(boo(data))
	default:
		return "", fmt.Errorf("onnx: unsupported initializer element type %T", tt.Data)
	}
	e.initMsgs = append(e.initMsgs, t.w.b)
	return name, nil
}

// little-endian raw_data encoders (ONNX raw_data is little-endian).
func f32le(vs []float32) []byte {
	b := make([]byte, 4*len(vs))
	for i, v := range vs {
		binary.LittleEndian.PutUint32(b[i*4:], math.Float32bits(v))
	}
	return b
}

func f64le(vs []float64) []byte {
	b := make([]byte, 8*len(vs))
	for i, v := range vs {
		binary.LittleEndian.PutUint64(b[i*8:], math.Float64bits(v))
	}
	return b
}

func i64le(vs []int64) []byte {
	b := make([]byte, 8*len(vs))
	for i, v := range vs {
		binary.LittleEndian.PutUint64(b[i*8:], uint64(v))
	}
	return b
}

func i32le(vs []int32) []byte {
	b := make([]byte, 4*len(vs))
	for i, v := range vs {
		binary.LittleEndian.PutUint32(b[i*4:], uint32(v))
	}
	return b
}

func boo(vs []bool) []byte {
	b := make([]byte, len(vs))
	for i, v := range vs {
		if v {
			b[i] = 1
		}
	}
	return b
}
