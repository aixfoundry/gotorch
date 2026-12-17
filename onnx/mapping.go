package onnx

import (
	"errors"
	"fmt"
	"math"

	torch "github.com/aixfoundry/gotorch"
)

// ErrUnsupportedOp reports a recorded op with no ONNX mapping
// (zero-tolerance style: the message names the unmapped op).
var ErrUnsupportedOp = errors.New("onnx: unsupported op in trace")

// opEmitter converts one record op into one or more ONNX nodes (one record
// → many ONNX nodes decomposition, e.g. GELU → erf primitives).
func opEmitter(e *exporter, op *torch.TraceOp) error {
	i := op.InputIDs
	out := op.OutputID
	switch op.OpName {
	// ---- binary families ----
	case "Add":
		e.emit("Add", i[:2], out, nil)
	case "Sub":
		e.emit("Sub", i[:2], out, nil)
	case "Mul":
		e.emit("Mul", i[:2], out, nil)
	case "Div":
		e.emit("Div", i[:2], out, nil)
	case "Pow":
		e.emit("Pow", i[:2], out, nil)
	case "MatMul", "MM":
		e.emit("MatMul", i[:2], out, nil)
	case "AddMM", "Addmm":
		// record inputs are (m1, m2, input); two ONNX nodes, reusing the
		// record output name as the MatMul intermediate.
		mm := e.helper("MatMul", i[0], i[1])
		e.emit("Add", []int64{i[2], mm}, out, nil)

	// ---- unary families (direct ONNX ops) ----
	case "Relu":
		e.emit("Relu", i[:1], out, nil)
	case "Sigmoid":
		e.emit("Sigmoid", i[:1], out, nil)
	case "Tanh":
		e.emit("Tanh", i[:1], out, nil)
	case "Exp":
		e.emit("Exp", i[:1], out, nil)
	case "Log":
		e.emit("Log", i[:1], out, nil)
	case "Sqrt":
		e.emit("Sqrt", i[:1], out, nil)
	case "Abs":
		e.emit("Abs", i[:1], out, nil)
	case "Neg":
		e.emit("Neg", i[:1], out, nil)
	case "Sign":
		e.emit("Sign", i[:1], out, nil)
	case "Erf":
		e.emit("Erf", i[:1], out, nil)

	// ---- view/shape (attribute-carried) ----
	case "T": // 2-D transpose view → Transpose perm=[1,0]
		e.emit("Transpose", i[:1], out, func(n *nodeBuilder) { n.attrInts("perm", []int64{1, 0}) })
	case "Contiguous", "Clone":
		// the trace drops pure aliases (forward returned the input); a real
		// copy is a value-level identity in ONNX.
		e.emit("Identity", i[:1], out, nil)

	// ---- decompositions ----
	case "GELU": // exact erf form: 0.5·x·(1+erf(x/√2)) — Erf needs opset ≥ 13
		return e.emitGELU(op)
	case "GELUApprox": // tanh approximation
		return e.emitGELUApprox(op)
	case "SiLU": // x·σ(x)
		return e.emitSiLU(op)

	default:
		return fmt.Errorf("%w: %q (record name has no ONNX mapping)", ErrUnsupportedOp, op.OpName)
	}
	return nil
}

// emitGELU lowers record GELU into erf primitives:
// out = (0.5·x) · (1 + erf(x·(1/√2))) — Erf needs opset ≥ 13.
func (e *exporter) emitGELU(op *torch.TraceOp) error {
	x, out := op.InputIDs[0], op.OutputID
	half := e.constF32(fmt.Sprintf("gelu_half_%d", out), 0.5)
	r2 := e.constF32(fmt.Sprintf("gelu_rsqrt2_%d", out), float32(1/math.Sqrt2))
	one := e.constF32(fmt.Sprintf("gelu_one_%d", out), 1)
	xr := e.helper("Mul", x, r2)   // x/√2
	er := e.helper("Erf", xr)      // erf(x/√2)
	p1 := e.helper("Add", er, one) // 1+erf
	xh := e.helper("Mul", x, half) // 0.5x
	e.emit("Mul", []int64{xh, p1}, out, nil)
	return nil
}

// emitGELUApprox lowers the tanh approximation:
// (0.5·x)·(1+tanh(√(2/π)·(x+0.044715x³))).
func (e *exporter) emitGELUApprox(op *torch.TraceOp) error {
	x, out := op.InputIDs[0], op.OutputID
	one := e.constF32("ga_one", 1)
	c3 := e.constF32("ga_c3", 0.044715)
	k := e.constF32("ga_k", float32(math.Sqrt(2/math.Pi)))
	half := e.constF32("ga_half", 0.5)
	x2 := e.helper("Mul", x, x)
	x3 := e.helper("Mul", x2, x)
	inner := e.helper("Add", x, e.helper("Mul", x3, c3))
	th := e.helper("Tanh", e.helper("Mul", inner, k))
	p1 := e.helper("Add", th, one)
	xh := e.helper("Mul", x, half)
	e.emit("Mul", []int64{xh, p1}, out, nil)
	return nil
}

// emitSiLU lowers x·σ(x).
func (e *exporter) emitSiLU(op *torch.TraceOp) error {
	x, out := op.InputIDs[0], op.OutputID
	s := e.helper("Sigmoid", x)
	e.emit("Mul", []int64{x, s}, out, nil)
	return nil
}

// mappedNodes documents the mapping table (record name → ONNX lowering);
// tests assert coverage against it.
var mappedNodes = map[string]string{
	"Add": "Add", "Sub": "Sub", "Mul": "Mul", "Div": "Div", "Pow": "Pow",
	"MatMul": "MatMul", "MM": "MatMul",
	"AddMM": "MatMul+Add", "Addmm": "MatMul+Add",
	"Relu": "Relu", "Sigmoid": "Sigmoid", "Tanh": "Tanh", "Exp": "Exp",
	"Log": "Log", "Sqrt": "Sqrt", "Abs": "Abs", "Neg": "Neg",
	"Sign": "Sign", "Erf": "Erf", "T": "Transpose",
	"Contiguous": "Identity", "Clone": "Identity",
	"GELU":       "erf decomposition: Mul,Mul,Erf,Add,Mul,Mul",
	"GELUApprox": "tanh decomposition",
	"SiLU":       "Sigmoid+Mul",
}
