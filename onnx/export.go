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

// ExportN traces a multi-input forward (the transformer shape: several
// typed tensors — float activations plus int64 token indices) and writes
// the ONNX model. markInputs declares each graph input in order (any
// supported dtype); forward runs once and must return the graph output.
// dyn names symbolic dims per graph input name → dim index → dim_param
// (WithDynamicAxes semantics; onnxruntime propagates the shapes itself).
func ExportN(path string, dyn map[string]map[int]string, forward func() (*torch.Tensor[float32], error), markInputs ...any) error {
	torch.TraceGraphStart()
	defer torch.TraceGraphTake()
	for _, in := range markInputs {
		torch.TraceMarkInputAny(in)
	}
	out, err := forward()
	if err != nil {
		return fmt.Errorf("onnx: trace forward: %w", err)
	}
	torch.TraceMarkOutputAny(out)
	trace := torch.TraceGraphTake()
	if len(trace.Ops) == 0 {
		return fmt.Errorf("onnx: empty trace (no ops captured)")
	}
	// resolve dim_param specs from graph input names to positional maps
	inputNames := make([]string, len(trace.Inputs))
	for i, in := range trace.Inputs {
		inputNames[i] = fmt.Sprintf("input_%d", in.ID)
	}
	dynPos := make([]map[int]string, len(trace.Inputs))
	for name, m := range dyn {
		for i, n := range inputNames {
			if n == name {
				dynPos[i] = m
			}
		}
	}
	m, err := buildModelDyn(trace, dynPos)
	if err != nil {
		return err
	}
	return os.WriteFile(path, m, 0o644)
}

// exporter carries one export run's state.
type exporter struct {
	trace     *torch.TraceGraph
	wireName  map[int64]string // trace ID → graph value name
	nodeMsgs  [][]byte
	initMsgs  [][]byte
	valInfos  [][]byte // value_info for op outputs
	consts    map[string]int64
	tmp       int
	dyn       []map[int]string // per graph input: dim index → dim_param name
	lastShape []int64          // staged shape attrs (view/reshape double record)
}

// buildModel converts a trace into ModelProto wire bytes.
func buildModel(trace *torch.TraceGraph) ([]byte, error) {
	return buildModelDyn(trace, nil)
}

// buildModelDyn is buildModel with per-input dynamic dims (dim index →
// dim_param name); nil keeps every dim static.
func buildModelDyn(trace *torch.TraceGraph, dyn []map[int]string) ([]byte, error) {
	e := &exporter{
		trace:    trace,
		wireName: map[int64]string{},
		consts:   map[string]int64{},
		dyn:      dyn,
	}
	g := &graphBuilder{}
	for i, in := range trace.Inputs {
		e.wireName[in.ID] = fmt.Sprintf("input_%d", in.ID)
		v := &valueInfoBuilder{}
		v.name(e.wireName[in.ID])
		var dm map[int]string
		if i < len(dyn) {
			dm = dyn[i]
		}
		v.tensorTypeDyn(elemOf(in), dimsOf(in), dimNames(in, dm))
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
	for _, t := range e.shrinkDynConsts() {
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

// shrinkDynConsts rewrites initializers whose shape carries a multiple of
// the dynamic batch N and whose data is uniform (e.g. MHA's per-batch scale
// [N·H,1,1] holding one repeated scalar) into 0-d scalars — ONNX broadcast
// of a scalar equals the per-batch form elementwise, so numerics are
// unchanged while the graph becomes batch-shape agnostic. Returns the
// original slice when there is no dynamic dim.
func (e *exporter) shrinkDynConsts() [][]byte {
	d := int(e.dynBatchDim())
	if d <= 1 {
		return e.initMsgs
	}
	out := make([][]byte, len(e.initMsgs))
	copy(out, e.initMsgs)
	for i, raw := range e.initMsgs {
		// decode the tensorBuilder wire: dims (field 1, packed), elem_type
		// (2), float_data (4, packed), name (8)
		dims, elem, f32s, rest := decodeTensorInit(raw)
		_ = rest
		if elem != elemFloat || len(dims) == 0 || len(f32s) == 0 {
			continue
		}
		proportional := false
		for _, dd := range dims {
			if dd > 1 && int(dd)%d == 0 {
				proportional = true
			}
		}
		// rank ≥ 2 with a >1 dim keeps this to broadcast-scaffold shapes
		// ([N·H,1,1] scales); rank-1 vectors (bias initializers consumed
		// by Slice) keep their literal shape.
		if !proportional || len(dims) < 2 {
			continue
		}
		uniform := true
		for _, v := range f32s {
			if v != f32s[0] {
				uniform = false
				break
			}
		}
		if !uniform {
			continue
		}
		// rebuild as a 0-d scalar initializer
		t := &tensorBuilder{}
		t.name(rest)
		t.dataType(elemFloat)
		t.dims([]int64{})
		t.floatData([]float32{f32s[0]})
		out[i] = t.w.b
	}
	return out
}

// decodeTensorInit walks a TensorProto wire buffer for the fields the
// shrink pass needs; rest is the name field value.
func decodeTensorInit(raw []byte) (dims []int64, elem int64, f32s []float32, name string) {
	i := 0
	for i < len(raw) {
		tag, n := consumeVarint(raw, i)
		i = n
		field, wt := int(tag>>3), int(tag&7)
		switch {
		case wt == 0:
			v, n2 := consumeVarint(raw, i)
			i = n2
			if field == 2 {
				elem = int64(v)
			}
		case wt == 2:
			ln, n2 := consumeVarint(raw, i)
			i = n2
			body := raw[i : i+int(ln)]
			i += int(ln)
			switch field {
			case 1: // packed dims
				j := 0
				for j < len(body) {
					v, nj := consumeVarint(body, j)
					j = nj
					dims = append(dims, int64(v))
				}
			case 4: // packed float_data
				for k := 0; k+4 <= len(body); k += 4 {
					f32s = append(f32s, math.Float32frombits(binary.LittleEndian.Uint32(body[k:])))
				}
			case 9: // raw_data (little-endian f32)
				for k := 0; k+4 <= len(body); k += 4 {
					f32s = append(f32s, math.Float32frombits(binary.LittleEndian.Uint32(body[k:])))
				}
			case 8:
				name = string(body)
			}
		default:
			return
		}
	}
	return
}

// consumeVarint reads one varint at i, returning (value, next offset).
func consumeVarint(b []byte, i int) (uint64, int) {
	var v uint64
	var s uint
	for {
		c := b[i]
		i++
		v |= uint64(c&0x7f) << s
		if c < 0x80 {
			return v, i
		}
		s += 7
	}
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

// dimNames builds the dim_param slice for one input ("" = static).
func dimNames(t *torch.TraceTensor, dm map[int]string) []string {
	names := make([]string, len(t.Shape))
	for i := range names {
		if dm != nil {
			names[i] = dm[i]
		}
	}
	return names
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
