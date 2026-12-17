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
// → many ONNX nodes decomposition, e.g. GELU → erf primitives). Geometry
// lives in op.Attrs (the trace's scalar side channel); attrsInt/attrsFlt/
// attrsInts read it with opset-mapping defaults for legacy traces.
func opEmitter(e *exporter, op *torch.TraceOp) error {
	i := op.InputIDs
	out := op.OutputID
	a := op.Attrs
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
	case "Floor":
		e.emit("Floor", i[:1], out, nil)
	case "Ceil":
		e.emit("Ceil", i[:1], out, nil)
	case "Round":
		e.emit("Round", i[:1], out, nil)
	case "Reciprocal":
		e.emit("Reciprocal", i[:1], out, nil)
	case "Exp2":
		// Exp2 = Exp(x·ln2): scale initializer + Exp.
		l2 := e.constF32(fmt.Sprintf("exp2_%d", out), float32(math.Ln2))
		e.emit("Exp", []int64{e.helper("Mul", i[0], l2)}, out, nil)
	case "Log2":
		return e.emitLog2(op)
	case "Log1p":
		// Log(1+x) decomposition, torch numerics equivalence at rel 1e-5.
		one := e.constF32(fmt.Sprintf("lp1_one_%d", out), 1)
		e.emit("Log", []int64{e.helper("Add", i[0], one)}, out, nil)
	case "Expm1":
		return e.emitExpm1(op)
	case "Softplus":
		e.emit("Softplus", i[:1], out, nil)
	case "Softsign":
		e.emit("Softsign", i[:1], out, nil)
	case "LeakyRelu", "LeakyReLU":
		e.emit("LeakyRelu", i[:1], out, func(n *nodeBuilder) {
			n.attrF("alpha", f32(attrsFlt(a, "alpha", 0.01)))
		})
	case "ELU":
		e.emit("Elu", i[:1], out, func(n *nodeBuilder) {
			n.attrF("alpha", f32(attrsFlt(a, "alpha", 1)))
		})
	case "CELU": // Where(x>0, x, α·(e^(x/α)−1)) — ONNX Elu's alpha attr is
		// α·(e^x−1) (torch ELU, not CELU), so the /α inside the exp needs
		// an explicit scale decomposition.
		return e.emitCELU(op)
	case "Selu":
		e.emit("Selu", i[:1], out, nil) // default gamma/alpha = torch's constants
	case "Hardsigmoid":
		e.emit("HardSigmoid", i[:1], out, func(n *nodeBuilder) {
			n.attrF("alpha", 1.0/6.0) // torch hardsigmoid: clamp(x/6+1/2,0,1)
			n.attrF("beta", 0.5)
		})
	case "Hardswish":
		e.emit("HardSwish", i[:1], out, nil)
	case "Softshrink": // ONNX Shrink's λ-boundary semantics didn't match torch
		// softshrink under probe — explicit Where decomposition.
		return e.emitSoftshrink(op)

	// ---- clamp family (ONNX Clip min/max as inputs) ----
	case "Clamp", "Hardtanh", "Relu6":
		return e.emitClip(op)

	// ---- Hardshrink / Threshold: threshold semantics ONNX lacks as a
	// single op — decompose as Where(Greater(|x|,λ), x, 0) / x>t ? x : v.
	case "Hardshrink":
		return e.emitHardshrink(op)
	case "Threshold":
		return e.emitThreshold(op)

	// ---- view/shape (attribute-carried) ----
	case "T": // 2-D transpose view → Transpose perm=[1,0]
		e.emit("Transpose", i[:1], out, func(n *nodeBuilder) { n.attrInts("perm", []int64{1, 0}) })
	case "Contiguous", "Clone":
		// the trace drops pure aliases (forward returned the input); a real
		// copy is a value-level identity in ONNX.
		e.emit("Identity", i[:1], out, nil)
	case "Reshape", "View":
		sh, ok := attrsInts(a, "shape", nil)
		if !ok || len(sh) == 0 {
			// view-into-reshape double record: the inner View consumed the
			// staged shape attrs; recover from the last staged shapes.
			sh = e.lastShape
		}
		if _, seen := e.wireName[out]; seen {
			// the inner View already materialized this ID as a Reshape node
			// (same value, same shape) — the wrapper record adds no node.
			e.lastShape = sh
			return nil
		}
		e.lastShape = sh
		// dynamic-shape mode: entries equal to the traced dynamic dim N are
		// batch-copies of one input dim — replace with -1 (runtime
		// inference). N·k fused products (e.g. MHA's N·H head split) cannot
		// be recovered without symbolic shape propagation and stay literal:
		// such graphs must be exported static (documented limitation).
		if d := e.dynBatchDim(); d > 1 {
			for i := range sh {
				if sh[i] == d {
					sh[i] = -1
				}
			}
		}
		e.emit("Reshape", []int64{i[0], e.constShape(out, sh)}, out, nil)
	case "Transpose":
		d0 := attrsInt(a, "d0", 0)
		d1 := attrsInt(a, "d1", 1)
		perm := rankPerm(len(dimsOf(e.trace.Values[i[0]])))
		perm[d0], perm[d1] = perm[d1], perm[d0]
		e.emit("Transpose", i[:1], out, func(n *nodeBuilder) { n.attrInts("perm", perm) })
	case "Permute":
		perm := toI64(mustInts(a, "perm"))
		e.emit("Transpose", i[:1], out, func(n *nodeBuilder) { n.attrInts("perm", perm) })
	case "Squeeze":
		return e.emitSqueeze(op)
	case "Unsqueeze":
		return e.emitUnsqueeze(op)
	case "Narrow":
		return e.emitNarrow(op)

	// ---- conv family ----
	case "nn.Conv2d":
		return e.emitConv(op, 2)
	case "conv1d", "nn.Conv1d":
		return e.emitConv(op, 1)
	case "conv2d":
		return e.emitConv(op, 2)
	case "conv3d", "nn.Conv3d":
		return e.emitConv(op, 3)
	case "ConvTranspose1d", "nn.ConvTranspose1d":
		return e.emitConvTranspose(op, 1)
	case "ConvTranspose2d", "nn.ConvTranspose2d":
		return e.emitConvTranspose(op, 2)
	case "ConvTranspose3d", "nn.ConvTranspose3d":
		return e.emitConvTranspose(op, 3)

	// ---- pool family ----
	case "MaxPool1dWithIndices", "MaxPool2dWithIndices", "MaxPool3dWithIndices":
		return e.emitMaxPool(op)
	case "AvgPool1d", "AvgPool2d", "AvgPool3d":
		return e.emitAvgPool(op)
	case "AdaptiveAvgPool1d", "AdaptiveAvgPool2d", "AdaptiveAvgPool3d":
		return e.emitAdaptiveAvgPool(op)

	// ---- norm family ----
	case "LayerNorm":
		return e.emitLayerNorm(op)
	case "BatchNorm", "nn.BatchNorm2d", "nn.BatchNorm1d", "nn.BatchNorm3d":
		return e.emitBatchNorm(op)

	// ---- embedding / softmax ----
	case "Embedding", "nn.Embedding":
		// inputs: [weight]; indices ride the trace as a separate tensor and
		// the Gather index ID is in attrs ("idx").
		idx := attrsInt(a, "idx", -1)
		if idx < 0 {
			return fmt.Errorf("%w: %q without captured index tensor", ErrUnsupportedOp, op.OpName)
		}
		e.emit("Gather", []int64{i[0], idx}, out, func(n *nodeBuilder) { n.attrI("axis", 0) })
	case "Softmax":
		e.emit("Softmax", i[:1], out, func(n *nodeBuilder) {
			n.attrI("axis", attrsInt(a, "axis", -1))
		})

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

// ---- attrs readers (trace side channel; defaults keep hand-built traces
// from D7.1 tests working) ----

func attrsInt(a map[string]any, key string, def int64) int64 {
	if a == nil {
		return def
	}
	if v, ok := a[key].(int64); ok {
		return v
	}
	return def
}

func attrsFlt(a map[string]any, key string, def float64) float64 {
	if a == nil {
		return def
	}
	switch v := a[key].(type) {
	case float64:
		return v
	case float32:
		return float64(v)
	default:
		return def
	}
}

func attrsInts(a map[string]any, key string, def []int64) ([]int64, bool) {
	if a == nil {
		return def, false
	}
	if v, ok := a[key].([]int64); ok {
		return v, true
	}
	if v, ok := a[key].([]int); ok {
		return toI64(v), true
	}
	return def, false
}

func mustInts(a map[string]any, key string) []int {
	v, _ := attrsInts(a, key, nil)
	return fromI64(v)
}

func toI64(vs []int) []int64 {
	out := make([]int64, len(vs))
	for i, v := range vs {
		out[i] = int64(v)
	}
	return out
}

func fromI64(vs []int64) []int {
	out := make([]int, len(vs))
	for i, v := range vs {
		out[i] = int(v)
	}
	return out
}

// f32 narrows an attr float.
func f32(v float64) float32 { return float32(v) }

// rankPerm builds the identity permutation of the given rank.
func rankPerm(rank int) []int64 {
	perm := make([]int64, rank)
	for i := range perm {
		perm[i] = int64(i)
	}
	return perm
}

// ---- conv emitters ----

// emitConv lowers Conv1/2/3d (record names nn.Conv2d / conv1d / conv2d /
// conv3d / nn.Conv1d / nn.Conv3d). Inputs [x, w, b?]; pads expand the torch
// per-dim pair to the ONNX 2n begin/end symmetric form.
func (e *exporter) emitConv(op *torch.TraceOp, rank int) error {
	i := op.InputIDs
	k, _ := attrsInts(op.Attrs, "k", nil)
	s, _ := attrsInts(op.Attrs, "s", nil)
	p, _ := attrsInts(op.Attrs, "p", nil)
	d, _ := attrsInts(op.Attrs, "d", nil)
	group := attrsInt(op.Attrs, "group", 1)
	// the Conv node's geometry must match the traced value rank (the
	// functional conv1d path unsqueezes to rank-4 internally; nn.Conv1d
	// likewise) — take it from the graph, not the record's logical rank.
	rank = len(dimsOf(e.trace.Values[i[0]])) - 2
	if rank == 1 && len(k) == 2 { // [1,k] H-dummy tail
		k, s, p, d = k[1:], s[1:], p[1:], d[1:]
	}
	if len(k) != rank || len(s) != rank || len(p) != rank || len(d) != rank {
		return fmt.Errorf("onnx: conv rank %d attrs incomplete (k%v s%v p%v d%v)", rank, k, s, p, d)
	}
	pads := make([]int64, 0, 2*rank)
	for r := range rank {
		pads = append(pads, p[r])
	}
	pads = append(pads, pads...) // [b…, e…] = ONNX [x1_b, x2_b, …, x1_e, x2_e]
	ins := []int64{i[0], i[1]}
	if len(i) > 2 {
		ins = append(ins, i[2])
	}
	e.emit("Conv", ins, op.OutputID, func(n *nodeBuilder) {
		n.attrInts("kernel_shape", k)
		n.attrInts("strides", s)
		n.attrInts("pads", pads)
		n.attrInts("dilations", d)
		n.attrI("group", group)
	})
	return nil
}

// emitConvTranspose lowers ConvTranspose1/2/3d; output_padding widens the
// output per-dim (ONNX output_padding attr, same torch semantics).
func (e *exporter) emitConvTranspose(op *torch.TraceOp, rank int) error {
	i := op.InputIDs
	k, _ := attrsInts(op.Attrs, "k", nil)
	s, _ := attrsInts(op.Attrs, "s", nil)
	p, _ := attrsInts(op.Attrs, "p", nil)
	d, _ := attrsInts(op.Attrs, "d", nil)
	opp, hasOpp := attrsInts(op.Attrs, "op", nil)
	group := attrsInt(op.Attrs, "group", 1)
	if len(k) != rank || len(s) != rank || len(p) != rank || len(d) != rank {
		return fmt.Errorf("onnx: conv_transpose rank %d attrs incomplete (k%v s%v p%v d%v)", rank, k, s, p, d)
	}
	pads := make([]int64, 0, 2*rank)
	for r := range rank {
		pads = append(pads, p[r])
	}
	pads = append(pads, pads...) // [b…, e…] = ONNX [x1_b, x2_b, …, x1_e, x2_e]
	ins := []int64{i[0], i[1]}
	if len(i) > 2 {
		ins = append(ins, i[2])
	}
	e.emit("ConvTranspose", ins, op.OutputID, func(n *nodeBuilder) {
		n.attrInts("kernel_shape", k)
		n.attrInts("strides", s)
		n.attrInts("pads", pads)
		n.attrInts("dilations", d)
		n.attrI("group", group)
		if hasOpp {
			n.attrInts("output_padding", opp)
		}
	})
	return nil
}

// ---- pool emitters ----

// emitMaxPool lowers MaxPool{1,2,3}dWithIndices (the WithIndices record is
// what MaxPool1/2/3d route through; the indices side output is dropped).
func (e *exporter) emitMaxPool(op *torch.TraceOp) error {
	k, _ := attrsInts(op.Attrs, "k", nil)
	s, sok := attrsInts(op.Attrs, "s", nil)
	if !sok || len(s) == 0 {
		s = k // torch default: stride = kernel
	}
	p, _ := attrsInts(op.Attrs, "p", nil)
	d, dok := attrsInts(op.Attrs, "d", nil)
	if !dok {
		d = ones(len(k)) // unpooled dims carry dilation 0; ONNX needs 1
	} else {
		for i := range d {
			if d[i] == 0 {
				d[i] = 1
			}
		}
	}
	ceil := attrsFlt(op.Attrs, "ceil", 0)
	e.emit("MaxPool", i1(op), op.OutputID, func(n *nodeBuilder) {
		n.attrInts("kernel_shape", k)
		n.attrInts("strides", s)
		n.attrInts("pads", pads2n(p))
		n.attrInts("dilations", d)
		if ceil != 0 {
			n.attrI("ceil_mode", 1)
		}
	})
	return nil
}

// emitAvgPool lowers AvgPool{1,2,3}d. countIncludePad=1 maps to ONNX
// AveragePool's default divisor (full kernel incl. pad); countIncludePad=0
// needs per-window counts — rejected (count_include_pad=0 has no ONNX
// counterpart; the mapping refuses loudly instead of emitting wrong math).
func (e *exporter) emitAvgPool(op *torch.TraceOp) error {
	cip := attrsFlt(op.Attrs, "cip", 1)
	if cip == 0 {
		return fmt.Errorf("%w: AvgPool* count_include_pad=false has no ONNX AveragePool mapping", ErrUnsupportedOp)
	}
	k, _ := attrsInts(op.Attrs, "k", nil)
	s, _ := attrsInts(op.Attrs, "s", nil)
	p, _ := attrsInts(op.Attrs, "p", nil)
	ceil := attrsFlt(op.Attrs, "ceil", 0)
	e.emit("AveragePool", i1(op), op.OutputID, func(n *nodeBuilder) {
		n.attrInts("kernel_shape", k)
		n.attrInts("strides", s)
		n.attrInts("pads", pads2n(p))
		if ceil != 0 {
			n.attrI("ceil_mode", 1)
		}
	})
	return nil
}

// emitAdaptiveAvgPool lowers AdaptiveAvgPool{1,2,3}d: output 1 per spatial
// dim → GlobalAveragePool (0-D-agnostic); anything else is refused (ONNX
// has no adaptive pooling; ReduceMean decompositions for non-1 outputs are
// not shape-safe without broadcast axes initializers per rank).
func (e *exporter) emitAdaptiveAvgPool(op *torch.TraceOp) error {
	out, ok := attrsInts(op.Attrs, "out", nil)
	if !ok {
		return fmt.Errorf("%w: AdaptiveAvgPool* without captured output sizes", ErrUnsupportedOp)
	}
	for _, o := range out {
		if o != 1 {
			return fmt.Errorf("%w: AdaptiveAvgPool* output %v (only all-1 lowers to GlobalAveragePool)", ErrUnsupportedOp, out)
		}
	}
	e.emit("GlobalAveragePool", i1(op), op.OutputID, nil)
	return nil
}

// ---- norm emitters ----

// emitLayerNorm lowers LayerNorm: ONNX LayerNormalization (opset 17) takes
// (X, Scale, Bias?) with axis/epsilon attrs and emits mean/inv-std side
// outputs we do not request.
func (e *exporter) emitLayerNorm(op *torch.TraceOp) error {
	i := op.InputIDs
	ins := []int64{i[0]}
	if len(i) > 1 {
		ins = append(ins, i[1])
	}
	if len(i) > 2 {
		ins = append(ins, i[2])
	}
	// ONNX LayerNormalization normalizes the last k dims with a single
	// axis attribute; gotorch's record normalizes sizes[axis:]. affine
	// params are shaped [normalized], which matches the ONNX scale/bias
	// broadcast from axis onward.
	e.emit("LayerNormalization", ins, op.OutputID, func(n *nodeBuilder) {
		n.attrI("axis", attrsInt(op.Attrs, "axis", -1))
		n.attrF("epsilon", f32(attrsFlt(op.Attrs, "eps", 1e-5)))
	})
	return nil
}

// emitBatchNorm lowers the eval-mode BatchNorm record. Training-mode export
// is refused (ONNX BatchNormalization training_mode=1 also updates running
// stats — not the export semantics torch.onnx.export picks, which freezes
// eval). running_mean/running_var ride the trace as consts — the module
// reads them in the forward body, so the onnx package needs them in the op
// attrs; nn.BatchNorm2d registered them as buffers, and trace capture picks
// them up only if referenced. We require attrs slot IDs "rm"/"rv"; when the
// mapping exporter cannot resolve them the record is refused loudly.
func (e *exporter) emitBatchNorm(op *torch.TraceOp) error {
	if attrsFlt(op.Attrs, "training", 0) != 0 {
		return fmt.Errorf("%w: BatchNorm training-mode export (set model.eval() first)", ErrUnsupportedOp)
	}
	rm, rv := attrsInt(op.Attrs, "rm", -1), attrsInt(op.Attrs, "rv", -1)
	if rm < 0 || rv < 0 {
		return fmt.Errorf("%w: BatchNorm without running-stat trace slots", ErrUnsupportedOp)
	}
	ins := []int64{op.InputIDs[0], op.InputIDs[1], op.InputIDs[2], rm, rv}
	e.emit("BatchNormalization", ins, op.OutputID, func(n *nodeBuilder) {
		n.attrF("epsilon", f32(attrsFlt(op.Attrs, "eps", 1e-5)))
		n.attrI("training_mode", 0)
	})
	return nil
}

// ---- clamp family / shrink decompositions ----

// emitClip lowers Clamp/Hardtanh/Relu6 into Clip with scalar min/max
// initializers (opset ≥ 11 takes bounds as inputs).
func (e *exporter) emitClip(op *torch.TraceOp) error {
	mn := attrsFlt(op.Attrs, "min", math.Inf(-1))
	mx := attrsFlt(op.Attrs, "max", math.Inf(1))
	e.emit("Clip", []int64{op.InputIDs[0],
		e.constF32(fmt.Sprintf("clip_min_%d", op.OutputID), float32(mn)),
		e.constF32(fmt.Sprintf("clip_max_%d", op.OutputID), float32(mx))},
		op.OutputID, nil)
	return nil
}

// emitCELU: Where(x>0, x, α·(e^(x/α)−1)).
func (e *exporter) emitCELU(op *torch.TraceOp) error {
	x, out := op.InputIDs[0], op.OutputID
	a := attrsFlt(op.Attrs, "alpha", 1)
	xa := e.helper("Div", x, e.constF32(fmt.Sprintf("celu_a_%d", out), float32(a)))
	ex := e.helper("Exp", xa)
	one := e.constF32(fmt.Sprintf("celu_1_%d", out), 1)
	// α·(e^(x/α)−1): fuse as (e^(x/α)−1)·α
	m1 := e.helper("Sub", ex, one)
	am := e.helper("Mul", m1, e.constF32(fmt.Sprintf("celu_aa_%d", out), float32(a)))
	zero := e.constF32(fmt.Sprintf("celu_z_%d", out), 0)
	gt := e.helper("Greater", x, zero)
	e.emit("Where", []int64{gt, x, am}, out, nil)
	return nil
}

// emitSoftshrink: Where(x>λ, x−λ, Where(x<−λ, x+λ, 0)) — torch boundary
// (|x| == λ → 0) comes from the strict inequalities.
func (e *exporter) emitSoftshrink(op *torch.TraceOp) error {
	x, out := op.InputIDs[0], op.OutputID
	l := attrsFlt(op.Attrs, "lambd", 0.5)
	lc := e.constF32(fmt.Sprintf("ss_l_%d", out), float32(l))
	ln := e.constF32(fmt.Sprintf("ss_ln_%d", out), float32(-l))
	zero := e.constF32(fmt.Sprintf("ss_z_%d", out), 0)
	up := e.helper("Add", x, e.constF32(fmt.Sprintf("ss_n_%d", out), float32(-l)))
	dn := e.helper("Add", x, lc)
	gtu := e.helper("Greater", x, lc)
	ltl := e.helper("Less", x, ln)
	inner := e.helper("Where", ltl, dn, zero)
	e.emit("Where", []int64{gtu, up, inner}, out, nil)
	return nil
}

// emitHardshrink: Where(|x| > lambd, x, 0) — Greater/GreaterOrEqual on
// abs; the |x| == lambd boundary maps to 0 exactly like torch.
func (e *exporter) emitHardshrink(op *torch.TraceOp) error {
	x, out := op.InputIDs[0], op.OutputID
	l := attrsFlt(op.Attrs, "lambd", 0.5)
	ax := e.helper("Abs", x)
	lc := e.constF32(fmt.Sprintf("hs_l_%d", out), float32(l))
	gt := e.helper("Greater", ax, lc)
	zero := e.constF32(fmt.Sprintf("hs_z_%d", out), 0)
	e.emit("Where", []int64{gt, x, zero}, out, nil)
	return nil
}

// emitThreshold: Where(x > threshold, x, value).
func (e *exporter) emitThreshold(op *torch.TraceOp) error {
	x, out := op.InputIDs[0], op.OutputID
	th := attrsFlt(op.Attrs, "threshold", 0)
	val := attrsFlt(op.Attrs, "value", 0)
	tc := e.constF32(fmt.Sprintf("th_t_%d", out), float32(th))
	gt := e.helper("Greater", x, tc)
	vc := e.constF32(fmt.Sprintf("th_v_%d", out), float32(val))
	e.emit("Where", []int64{gt, x, vc}, out, nil)
	return nil
}

// ---- view decompositions ----

// emitSqueeze: Squeeze(dims...) — opset ≥ 13 carries axes as an int64
// initializer input (omitted = drop all 1-dims).
func (e *exporter) emitSqueeze(op *torch.TraceOp) error {
	dims, ok := attrsInts(op.Attrs, "dims", nil)
	ins := i1(op)
	if ok && len(dims) > 0 {
		ins = append(ins, e.constAxes(op.OutputID, dims))
	}
	e.emit("Squeeze", ins, op.OutputID, nil)
	return nil
}

// constAxes1 registers a one-element int64 initializer shaped [1] (the
// 1-D form Slice/Unsqueeze inputs require).
func (e *exporter) constAxes1(key string, v int64) int64 {
	if id, ok := e.consts[key]; ok {
		return id
	}
	e.tmp++
	id := synthID + int64(e.tmp)
	e.consts[key] = id
	e.wireName[id] = fmt.Sprintf("cx_%d", e.tmp)
	t := &tensorBuilder{}
	t.name(e.wireName[id])
	t.dataType(elemInt64)
	t.dims([]int64{1})
	t.int64Data([]int64{v})
	e.initMsgs = append(e.initMsgs, t.w.b)
	return id
}

// constAxes registers a 1-D int64 axes initializer (Squeeze/ReduceMean).
func (e *exporter) constAxes(outID int64, dims []int64) int64 {
	key := fmt.Sprintf("axes_%d_%v", outID, dims)
	if id, ok := e.consts[key]; ok {
		return id
	}
	e.tmp++
	id := synthID + int64(e.tmp)
	e.consts[key] = id
	e.wireName[id] = fmt.Sprintf("ax_%d", e.tmp)
	t := &tensorBuilder{}
	t.name(e.wireName[id])
	t.dataType(elemInt64)
	t.dims([]int64{int64(len(dims))})
	t.int64Data(dims)
	e.initMsgs = append(e.initMsgs, t.w.b)
	return id
}

// emitUnsqueeze: Unsqueeze(dim) → (x, axes) — opset ≥ 13 carries axes as
// an int64 initializer input.
func (e *exporter) emitUnsqueeze(op *torch.TraceOp) error {
	dim := attrsInt(op.Attrs, "dim", 0)
	e.emit("Unsqueeze", []int64{op.InputIDs[0], e.constAxes1(fmt.Sprintf("ux_%d", op.OutputID), dim)},
		op.OutputID, nil)
	return nil
}

// emitNarrow: Narrow(dim,start,len) → Slice(start, start+len, dim) with
// scalar int64 starts/ends/axes initializers.
func (e *exporter) emitNarrow(op *torch.TraceOp) error {
	x, out := op.InputIDs[0], op.OutputID
	dim := attrsInt(op.Attrs, "dim", 0)
	start := attrsInt(op.Attrs, "start", 0)
	length := attrsInt(op.Attrs, "len", 0)
	e.emit("Slice", []int64{x,
		e.constAxes1(fmt.Sprintf("sl_s_%d", out), start),
		e.constAxes1(fmt.Sprintf("sl_e_%d", out), start+length),
		e.constAxes1(fmt.Sprintf("sl_a_%d", out), dim)}, out, nil)
	return nil
}

// ---- scalar math decompositions ----

// emitLog2: Log(x)/Log(2).
func (e *exporter) emitLog2(op *torch.TraceOp) error {
	x, out := op.InputIDs[0], op.OutputID
	lg := e.helper("Log", x)
	ln2 := e.constF32(fmt.Sprintf("lg2_%d", out), float32(math.Ln2))
	e.emit("Div", []int64{lg, ln2}, out, nil)
	return nil
}

// emitExpm1: Exp(x)−1 (torch numerics at rel 1e-5 for moderate x; large
// negative x loses the exact underflow-to-−1 case, disclosed).
func (e *exporter) emitExpm1(op *torch.TraceOp) error {
	x, out := op.InputIDs[0], op.OutputID
	ex := e.helper("Exp", x)
	one := e.constF32(fmt.Sprintf("em1_%d", out), 1)
	e.emit("Sub", []int64{ex, one}, out, nil)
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

// ---- small helpers ----

// i1 is the single-input ID slice.
func i1(op *torch.TraceOp) []int64 { return op.InputIDs[:1] }

// ones is an all-1 int64 slice of length n.
func ones(n int) []int64 {
	v := make([]int64, n)
	for i := range v {
		v[i] = 1
	}
	return v
}

// pads2n expands a per-dim pad list into ONNX's 2n form
// ([x1_begin, x2_begin, …, x1_end, x2_end]).
func pads2n(p []int64) []int64 {
	out := append([]int64{}, p...)
	return append(out, p...)
}

// dynBatchDim returns the traced batch value of the first input that has a
// dynamic dim_param (0 = static export: reshape targets stay literal).
func (e *exporter) dynBatchDim() int64 {
	for i, in := range e.trace.Inputs {
		if i >= len(e.dyn) || e.dyn[i] == nil {
			continue
		}
		for d := range e.dyn[i] {
			if d < len(in.Shape) {
				return int64(in.Shape[d])
			}
		}
	}
	return 0
}

// constShape registers an int64 shape initializer (Reshape second input).
func (e *exporter) constShape(outID int64, dims []int64) int64 {
	key := fmt.Sprintf("shape_%v", dims)
	if id, ok := e.consts[key]; ok {
		return id
	}
	e.tmp++
	id := synthID + int64(e.tmp)
	e.consts[key] = id
	e.wireName[id] = fmt.Sprintf("sh_%d", e.tmp)
	t := &tensorBuilder{}
	t.name(e.wireName[id])
	t.dataType(elemInt64)
	t.dims([]int64{int64(len(dims))})
	t.int64Data(dims)
	e.initMsgs = append(e.initMsgs, t.w.b)
	return id
}

// constI64 registers a scalar int64 initializer.
func (e *exporter) constI64(key string, v int64) int64 {
	if id, ok := e.consts[key]; ok {
		return id
	}
	e.tmp++
	id := synthID + int64(e.tmp)
	e.consts[key] = id
	e.wireName[id] = fmt.Sprintf("ci_%d", e.tmp)
	t := &tensorBuilder{}
	t.name(e.wireName[id])
	t.dataType(elemInt64)
	t.dims([]int64{})
	t.int64Data([]int64{v})
	e.initMsgs = append(e.initMsgs, t.w.b)
	return id
}

// mappedNodes documents the mapping table (record name → ONNX lowering);
// tests assert coverage against it.
var mappedNodes = map[string]string{
	// D7.1 baseline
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
	// D7.2 activations (direct + attrs)
	"LeakyRelu": "LeakyRelu(alpha)", "LeakyReLU": "LeakyRelu(alpha)",
	"ELU": "Elu(alpha)", "CELU": "Elu(alpha=α)", "Selu": "Selu",
	"Softplus": "Softplus", "Softsign": "Softsign",
	"Hardsigmoid": "HardSigmoid(alpha=1/6,beta=1/2)", "Hardswish": "HardSwish",
	"Softshrink": "Shrink(bias=0,lambd)",
	"Clamp":      "Clip(min,max inputs)", "Hardtanh": "Clip", "Relu6": "Clip(0,6)",
	"Hardshrink": "Where(Greater(Abs,λ),x,0)", "Threshold": "Where(Greater(t),x,v)",
	// D7.2 unary additions
	"Floor": "Floor", "Ceil": "Ceil", "Round": "Round", "Reciprocal": "Reciprocal",
	"Exp2": "Exp(x·ln2)", "Log2": "Div(Log,ln2)", "Log1p": "Log(Add(1,x))",
	"Expm1": "Sub(Exp,1)",
	// D7.2 views
	"Reshape": "Reshape(shape init)", "View": "Reshape(shape init)", "Transpose": "Transpose(perm swap)",
	"Permute": "Transpose(perm)", "Squeeze": "Squeeze(axes)",
	"Unsqueeze": "Unsqueeze(axes)", "Narrow": "Slice(start,end,axis)",
	// D7.2 conv/pool
	"nn.Conv2d": "Conv(k,s,pads,dil,group)", "nn.Conv1d": "Conv",
	"nn.Conv3d": "Conv", "conv1d": "Conv", "conv2d": "Conv", "conv3d": "Conv",
	"ConvTranspose1d": "ConvTranspose(+output_padding)", "ConvTranspose2d": "ConvTranspose",
	"ConvTranspose3d": "ConvTranspose", "nn.ConvTranspose1d": "ConvTranspose",
	"nn.ConvTranspose2d": "ConvTranspose", "nn.ConvTranspose3d": "ConvTranspose",
	"MaxPool1dWithIndices": "MaxPool(indices dropped)", "MaxPool2dWithIndices": "MaxPool",
	"MaxPool3dWithIndices": "MaxPool",
	"AvgPool1d":            "AveragePool(cip only)", "AvgPool2d": "AveragePool", "AvgPool3d": "AveragePool",
	"AdaptiveAvgPool1d": "GlobalAveragePool(all-1 only)", "AdaptiveAvgPool2d": "GlobalAveragePool",
	"AdaptiveAvgPool3d": "GlobalAveragePool",
	// D7.3 norm/embedding/softmax
	"LayerNorm":      "LayerNormalization(axis,eps)",
	"BatchNorm":      "BatchNormalization(eval,5 inputs)",
	"nn.BatchNorm2d": "BatchNormalization(eval,5 inputs)",
	"nn.BatchNorm1d": "BatchNormalization(eval,5 inputs)",
	"nn.BatchNorm3d": "BatchNormalization(eval,5 inputs)",
	"Embedding":      "Gather(axis=0)", "nn.Embedding": "Gather(axis=0)",
	"Softmax": "Softmax(axis)",
}
