// Package onnx implements first-phase ONNX export (torch.onnx.export
// semantics): a recorded forward pass is traced and serialized into the
// protobuf wire format by a hand-written writer — zero third-party
// dependencies, per repo rules. Failures are loud: a wrong wire is
// rejected by onnx.checker/onnxruntime, never silently misparsed.
package onnx

import "math"

// Field numbers fixed against the official onnx.proto3 (onnx 1.18.0
// DESCRIPTOR dump, 2026-12):
//
//	ModelProto:   ir_version=1 producer_name=2 graph=7 opset_import=8 metadata_props=14
//	GraphProto:   node=1 name=2 initializer=5 input=11 output=12 value_info=13
//	NodeProto:    input=1(repeated) output=2(repeated) name=3 op_type=4 attribute=5 domain=7
//	TensorProto:  dims=1(packed) data_type=2 float_data=4(packed) int64_data=7(packed) name=8 raw_data=9 double_data=10
//	ValueInfoProto: name=1 type=2
//	TypeProto:    tensor_type=1; Tensor: elem_type=1 shape=2; TensorShapeProto: dim=1; Dimension: dim_value=1 dim_param=2
//	AttributeProto: name=1 f=2 i=3 s=4 t=5 type=20
//	OperatorSetIdProto: domain=1 version=2
//
// Only writing is implemented (no wire reader).

// opset & IR versions: 17 is the minimum opset that carries Erf (>=13),
// MatMul (>=13), Add (>=14) and Transpose; ir_version 8 is what torch 2.4
// emits and what onnxruntime 1.26 accepts.
const (
	irVersion    = 8
	opsetVersion = 17
)

// elemType codes (onnx.TensorProto.DataType): FLOAT=1 INT32=6 INT64=7
// BOOL=9 DOUBLE=11 — the set the first phase covers.
const (
	elemFloat  = 1
	elemInt32  = 6
	elemInt64  = 7
	elemBool   = 9
	elemDouble = 11
)

// buf is a minimal protobuf writer (varints + length-delimited fields).
type buf struct{ b []byte }

func (w *buf) varint(v uint64) {
	for v >= 0x80 {
		w.b = append(w.b, byte(v)|0x80)
		v >>= 7
	}
	w.b = append(w.b, byte(v))
}

// tag emits a field header: (field<<3)|wireType; type 2 = length-delimited.
func (w *buf) tag(field int, wt uint64) { w.varint(uint64(field)<<3 | wt) }

// bytesField writes a length-delimited field from raw bytes.
func (w *buf) bytesField(field int, v []byte) {
	w.tag(field, 2)
	w.varint(uint64(len(v)))
	w.b = append(w.b, v...)
}

// strField is bytesField for strings.
func (w *buf) strField(field int, s string) { w.bytesField(field, []byte(s)) }

// intField writes a varint field, skipping zero values (proto3 default).
func (w *buf) intField(field int, v int64) {
	if v == 0 {
		return
	}
	w.tag(field, 0)
	w.varint(uint64(v))
}

// packedInt64 writes field as packed repeated varint (skipped when empty).
func (w *buf) packedInt64(field int, vs []int64) {
	if len(vs) == 0 {
		return
	}
	var body buf
	for _, v := range vs {
		body.varint(uint64(v))
	}
	w.bytesField(field, body.b)
}

// packedFloat32 writes field as packed repeated fixed32.
func (w *buf) packedFloat32(field int, vs []float32) {
	if len(vs) == 0 {
		return
	}
	w.tag(field, 2)
	w.varint(uint64(len(vs)) * 4)
	for _, v := range vs {
		u := math.Float32bits(v)
		w.b = append(w.b, byte(u), byte(u>>8), byte(u>>16), byte(u>>24))
	}
}

// packedFloat64 writes field as packed repeated fixed64.
func (w *buf) packedFloat64(field int, vs []float64) {
	if len(vs) == 0 {
		return
	}
	w.tag(field, 2)
	w.varint(uint64(len(vs)) * 8)
	for _, v := range vs {
		u := math.Float64bits(v)
		w.b = append(w.b,
			byte(u), byte(u>>8), byte(u>>16), byte(u>>24),
			byte(u>>32), byte(u>>40), byte(u>>48), byte(u>>56))
	}
}

// modelBuilder assembles a ModelProto message.
type modelBuilder struct{ w buf }

func (m *modelBuilder) irVersion(v int64)     { m.w.intField(1, v) }
func (m *modelBuilder) producerName(s string) { m.w.strField(2, s) }
func (m *modelBuilder) graph(g []byte)        { m.w.bytesField(7, g) }

// opsetImport writes a repeated OperatorSetIdProto {domain=1, version=2}.
func (m *modelBuilder) opsetImport(domain string, version int64) {
	var f buf
	f.strField(1, domain)
	f.intField(2, version)
	m.w.bytesField(8, f.b)
}

// graphBuilder assembles a GraphProto message.
type graphBuilder struct{ w buf }

func (g *graphBuilder) node(n []byte)        { g.w.bytesField(1, n) }
func (g *graphBuilder) name(s string)        { g.w.strField(2, s) }
func (g *graphBuilder) initializer(t []byte) { g.w.bytesField(5, t) }
func (g *graphBuilder) input(v []byte)       { g.w.bytesField(11, v) }
func (g *graphBuilder) output(v []byte)      { g.w.bytesField(12, v) }
func (g *graphBuilder) valueInfo(v []byte)   { g.w.bytesField(13, v) }

// nodeBuilder assembles a NodeProto message.
type nodeBuilder struct{ w buf }

func (n *nodeBuilder) input(s string)  { n.w.strField(1, s) }
func (n *nodeBuilder) output(s string) { n.w.strField(2, s) }
func (n *nodeBuilder) name(s string)   { n.w.strField(3, s) }
func (n *nodeBuilder) opType(s string) { n.w.strField(4, s) }
func (n *nodeBuilder) domain(s string) { n.w.strField(7, s) }

// attribute writes a repeated AttributeProto {name=1, f=2, i=3, s=4, t=5,
// type=20} — the attribute kinds the first phase needs.
func (n *nodeBuilder) attrF(name string, v float32) {
	var a buf
	a.strField(1, name)
	u := math.Float32bits(v)
	a.tag(2, 5) // f: fixed32
	a.b = append(a.b, byte(u), byte(u>>8), byte(u>>16), byte(u>>24))
	a.intField(20, 1) // AttributeType.FLOAT
	n.w.bytesField(5, a.b)
}

func (n *nodeBuilder) attrI(name string, v int64) {
	var a buf
	a.strField(1, name)
	a.intField(3, v)
	a.intField(20, 2) // AttributeType.INT
	n.w.bytesField(5, a.b)
}

func (n *nodeBuilder) attrS(name string, s string) {
	var a buf
	a.strField(1, name)
	a.strField(4, s)
	a.intField(20, 3) // AttributeType.STRING
	n.w.bytesField(5, a.b)
}

func (n *nodeBuilder) attrInts(name string, vs []int64) {
	var a buf
	a.strField(1, name)
	a.packedInt64(8, vs) // ints=8, packed
	a.intField(20, 7)    // AttributeType.INTS
	n.w.bytesField(5, a.b)
}

// attrF64 writes a double attribute (type=10 DOUBLE, f=2 holds the double
// as little-endian fixed64).
func (n *nodeBuilder) attrF64(name string, v float64) {
	var a buf
	a.strField(1, name)
	a.tag(2, 1) // f: fixed64
	u := math.Float64bits(v)
	for range 8 {
		a.b = append(a.b, byte(u))
		u >>= 8
	}
	a.intField(20, 10) // AttributeType.DOUBLE
	n.w.bytesField(5, a.b)
} // tensorBuilder assembles a TensorProto message.
type tensorBuilder struct{ w buf }

func (t *tensorBuilder) dims(vs []int64)         { t.w.packedInt64(1, vs) }
func (t *tensorBuilder) dataType(v int64)        { t.w.intField(2, v) }
func (t *tensorBuilder) floatData(vs []float32)  { t.w.packedFloat32(4, vs) }
func (t *tensorBuilder) int64Data(vs []int64)    { t.w.packedInt64(7, vs) }
func (t *tensorBuilder) name(s string)           { t.w.strField(8, s) }
func (t *tensorBuilder) rawData(vs []byte)       { t.w.bytesField(9, vs) }
func (t *tensorBuilder) doubleData(vs []float64) { t.w.packedFloat64(10, vs) }

// valueInfoBuilder assembles a ValueInfoProto with a Tensor TypeProto.
type valueInfoBuilder struct{ w buf }

func (v *valueInfoBuilder) name(s string) { v.w.strField(1, s) }

// tensorType writes type=2 → TypeProto{tensor_type=1 → Tensor{elem_type=1,
// shape=2 → TensorShapeProto{dim=1 → Dimension{dim_value=1}}}}.
func (v *valueInfoBuilder) tensorType(elem int64, shape []int64) {
	v.tensorTypeDyn(elem, shape, nil)
}

// tensorTypeDyn writes the same TypeProto but names dims listed in dyn
// (non-empty strings, by index) as dim_param instead of dim_value — the
// symbolic-dynamic-shape form onnxruntime propagates on its own.
func (v *valueInfoBuilder) tensorTypeDyn(elem int64, shape []int64, dyn []string) {
	var shapeP, tensorP, typeP buf
	for i, d := range shape {
		var dim, one buf
		if i < len(dyn) && dyn[i] != "" {
			one.strField(2, dyn[i]) // dim_param
		} else {
			one.intField(1, d) // dim_value
		}
		dim.bytesField(1, one.b)    // Dimension wrapper
		shapeP.bytesField(1, dim.b) // dim: repeated message, one per dim
	}
	tensorP.intField(1, elem)       // Tensor.elem_type
	tensorP.bytesField(2, shapeP.b) // Tensor.shape
	typeP.bytesField(1, tensorP.b)  // TypeProto.tensor_type
	v.w.bytesField(2, typeP.b)
}
