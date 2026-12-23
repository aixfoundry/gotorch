package gpu

import (
	"fmt"
	"math/rand"

	"github.com/aixfoundry/gotorch"
	igpu "github.com/aixfoundry/gotorch/internal/gpu"
)

// 逐元素算子族 + Softmax/log_softmax + Dropout 的 GPU 路径。
// 前向/反向全部为 ElemVM 字节码（融合程序，x 与 g 直接算 dx，不存
// 激活输出）；Softmax 用 RowReduce + ModeDiv 行广播组合。

// ---- 融合反向程序（in0=g, in1=x → out0=dx）----

func bwdProg(f func(b *igpu.Builder)) *igpu.Program {
	b := igpu.NewBuilder(igpu.DomainF32, igpu.DTF32)
	b.SetInput(0, igpu.DTF32, igpu.ModeFull, 0, 0)
	b.SetInput(1, igpu.DTF32, igpu.ModeFull, 0, 0)
	f(b)
	p, _ := b.Program()
	return p
}

func elemPrograms() map[string]struct {
	fwd *igpu.Program
	bwd *igpu.Program
} {
	one := func(b *igpu.Builder) uint8 { r, _ := b.LoadConstF32(1); return r }
	sig := func(b *igpu.Builder, x uint8) uint8 { r, _ := b.Emit(igpu.OpSigmoid, x); return r }
	return map[string]struct {
		fwd *igpu.Program
		bwd *igpu.Program
	}{
		"sigmoid": {
			fwd: unaryProgram(igpu.OpSigmoid),
			bwd: bwdProg(func(b *igpu.Builder) {
				g, _ := b.LoadInput(0)
				x, _ := b.LoadInput(1)
				s := sig(b, x)
				o, _ := b.Emit(igpu.OpSub, one(b), s)
				m, _ := b.Emit(igpu.OpMul, s, o)
				r, _ := b.Emit(igpu.OpMul, g, m)
				b.Store(0, r)
			}),
		},
		"tanh": {
			fwd: unaryProgram(igpu.OpTanh),
			bwd: bwdProg(func(b *igpu.Builder) {
				g, _ := b.LoadInput(0)
				x, _ := b.LoadInput(1)
				t, _ := b.Emit(igpu.OpTanh, x)
				q, _ := b.Emit(igpu.OpMul, t, t)
				o, _ := b.Emit(igpu.OpSub, one(b), q)
				r, _ := b.Emit(igpu.OpMul, g, o)
				b.Store(0, r)
			}),
		},
		"silu": {
			fwd: unaryProgram(igpu.OpSilu),
			bwd: bwdProg(func(b *igpu.Builder) {
				g, _ := b.LoadInput(0)
				x, _ := b.LoadInput(1)
				s := sig(b, x)
				u, _ := b.Emit(igpu.OpSub, one(b), s)
				v, _ := b.Emit(igpu.OpMul, x, u)
				w, _ := b.Emit(igpu.OpAdd, s, v)
				r, _ := b.Emit(igpu.OpMul, g, w)
				b.Store(0, r)
			}),
		},
		"softplus": {
			fwd: unaryProgram(igpu.OpSoftplus),
			bwd: bwdProg(func(b *igpu.Builder) {
				g, _ := b.LoadInput(0)
				x, _ := b.LoadInput(1)
				n, _ := b.Emit(igpu.OpNeg, x)
				e, _ := b.Emit(igpu.OpExp, n)
				d, _ := b.Emit(igpu.OpAdd, one(b), e)
				rr, _ := b.Emit(igpu.OpDiv, one(b), d)
				r, _ := b.Emit(igpu.OpMul, g, rr)
				b.Store(0, r)
			}),
		},
		"abs": {
			fwd: unaryProgram(igpu.OpAbs),
			bwd: bwdProg(func(b *igpu.Builder) {
				g, _ := b.LoadInput(0)
				x, _ := b.LoadInput(1)
				s, _ := b.Emit(igpu.OpSign, x)
				r, _ := b.Emit(igpu.OpMul, g, s)
				b.Store(0, r)
			}),
		},
		"neg": {
			fwd: unaryProgram(igpu.OpNeg),
			bwd: bwdProg(func(b *igpu.Builder) {
				g, _ := b.LoadInput(0)
				r, _ := b.Emit(igpu.OpNeg, g)
				b.Store(0, r)
			}),
		},
		"exp": {
			fwd: unaryProgram(igpu.OpExp),
			bwd: bwdProg(func(b *igpu.Builder) {
				g, _ := b.LoadInput(0)
				x, _ := b.LoadInput(1)
				e, _ := b.Emit(igpu.OpExp, x)
				r, _ := b.Emit(igpu.OpMul, g, e)
				b.Store(0, r)
			}),
		},
		"log": {
			fwd: unaryProgram(igpu.OpLog),
			bwd: bwdProg(func(b *igpu.Builder) {
				g, _ := b.LoadInput(0)
				x, _ := b.LoadInput(1)
				r, _ := b.Emit(igpu.OpDiv, g, x)
				b.Store(0, r)
			}),
		},
		"sqrt": {
			fwd: unaryProgram(igpu.OpSqrt),
			bwd: bwdProg(func(b *igpu.Builder) {
				g, _ := b.LoadInput(0)
				x, _ := b.LoadInput(1)
				s, _ := b.Emit(igpu.OpSqrt, x)
				d, _ := b.Emit(igpu.OpMul, must(b, 2), s)
				r, _ := b.Emit(igpu.OpDiv, g, d)
				b.Store(0, r)
			}),
		},
		// gelu/silu 程序待接线对拍后再启用
	}
}

// oneC 发射常量 1（bwd 程序共用）。
func oneC(b *igpu.Builder) uint8 {
	r, err := b.LoadConstF32(1)
	if err != nil {
		panic(err)
	}
	return r
}

// must 辅助：builder 常量发射（程序构造期错误直接 panic——构造期即发现）。
func must(b *igpu.Builder, v float32) uint8 {
	r, err := b.LoadConstF32(v)
	if err != nil {
		panic(err)
	}
	return r
}

var elemTable = elemPrograms()

// ---- 逐元素激活 dispatch ----

func dispatchUnary(name string, x *gotorch.Tensor[float32]) (*gotorch.Tensor[float32], bool, error) {
	if x.Impl.Dev == nil {
		return nil, false, nil
	}
	e, ok := elemTable[name]
	if !ok {
		return nil, true, fmt.Errorf("%w: gpu unary %q", ErrUnsupported, name)
	}
	// 视图（Split/Narrow 等）物化：内核从 Dev.Ptr() 读全量物理区，
	// 裸读无视 Offset/Strides 会静默错值（红线）
	xR, err := stage(x, "unary x")
	if err != nil {
		return nil, true, err
	}
	// 图输入用原 x（保 GradFn 边，与 dispatchBinary 同模式），仅计算走 xR
	n := x.Impl.Numel
	out, err := gotorch.Record("gpu.Unary:"+name, []*gotorch.Tensor[float32]{x},
		func() (*gotorch.Tensor[float32], error) {
			out, err := newResident(n, x.Impl.Sizes...)
			if err != nil {
				return nil, err
			}
			if err := launchUnary(e.fwd, xR.Impl.Dev, out.Impl.Dev, n); err != nil {
				return nil, err
			}
			return out, nil
		},
		func(g, _ *gotorch.Tensor[float32]) ([]*gotorch.Tensor[float32], error) {
			gR, err := stage(g, "grad")
			if err != nil {
				return nil, err
			}
			dx, err := newResident(n, x.Impl.Sizes...)
			if err != nil {
				return nil, err
			}
			if err := launchBinary(e.bwd, gR.Impl.Dev, xR.Impl.Dev, dx.Impl.Dev, n); err != nil {
				return nil, err
			}
			return []*gotorch.Tensor[float32]{dx}, nil
		})
	if err != nil {
		return nil, true, err
	}
	return out, true, nil
}

func dispatchLeakyRelu(x *gotorch.Tensor[float32], slope float64) (*gotorch.Tensor[float32], bool, error) {
	if x.Impl.Dev == nil {
		return nil, false, nil
	}
	s := float32(slope)
	fwd := func() *igpu.Program {
		b := igpu.NewBuilder(igpu.DomainF32, igpu.DTF32)
		b.SetInput(0, igpu.DTF32, igpu.ModeFull, 0, 0)
		x, _ := b.LoadInput(0)
		z, _ := b.LoadConstF32(0)
		hi, _ := b.Emit(igpu.OpMax, x, z)
		lo, _ := b.Emit(igpu.OpMin, x, z)
		ls, _ := b.Emit(igpu.OpMul, lo, must(b, s))
		r, _ := b.Emit(igpu.OpAdd, hi, ls)
		b.Store(0, r)
		p, _ := b.Program()
		return p
	}()
	bwd := bwdProg(func(b *igpu.Builder) {
		g, _ := b.LoadInput(0)
		x, _ := b.LoadInput(1)
		z, _ := b.LoadConstF32(0)
		mask, _ := b.Emit(igpu.OpGt, x, z)
		keep, _ := b.Emit(igpu.OpMul, g, mask)
		nm, _ := b.Emit(igpu.OpSub, oneC(b), mask)
		neg, _ := b.Emit(igpu.OpMul, nm, must(b, s))
		ng, _ := b.Emit(igpu.OpMul, g, neg)
		r, _ := b.Emit(igpu.OpAdd, keep, ng)
		b.Store(0, r)
	})
	n := x.Impl.Numel
	out, err := gotorch.Record("gpu.LeakyRelu", []*gotorch.Tensor[float32]{x},
		func() (*gotorch.Tensor[float32], error) {
			out, err := newResident(n, x.Impl.Sizes...)
			if err != nil {
				return nil, err
			}
			if err := launchUnary(fwd, x.Impl.Dev, out.Impl.Dev, n); err != nil {
				return nil, err
			}
			return out, nil
		},
		func(g, _ *gotorch.Tensor[float32]) ([]*gotorch.Tensor[float32], error) {
			gR, err := stage(g, "grad")
			if err != nil {
				return nil, err
			}
			dx, err := newResident(n, x.Impl.Sizes...)
			if err != nil {
				return nil, err
			}
			if err := launchBinary(bwd, gR.Impl.Dev, x.Impl.Dev, dx.Impl.Dev, n); err != nil {
				return nil, err
			}
			return []*gotorch.Tensor[float32]{dx}, nil
		})
	if err != nil {
		return nil, true, err
	}
	return out, true, nil
}

// ---- 同形二元 dispatch（mul/sub/div）----

func dispatchBinary(name string, x, y *gotorch.Tensor[float32]) (*gotorch.Tensor[float32], bool, error) {
	if traceHook {
		fmt.Println("HOOK Binary", name, x.Impl.Dev != nil, y.Impl.Dev != nil, x.Impl.Sizes, y.Impl.Sizes, x.Impl.Strides)
	}
	if x.Impl.Dev == nil && y.Impl.Dev == nil {
		return nil, false, nil
	}
	xs0, ys0 := x.Impl.Sizes, y.Impl.Sizes
	bcastDiv := 0
	if name == "mul" && len(xs0) == len(ys0) && len(ys0) >= 2 && ys0[0] == xs0[0] {
		allOnes := true
		for _, d := range ys0[1:] {
			if d != 1 {
				allOnes = false
			}
		}
		if allOnes {
			bcastDiv = x.Impl.Numel / ys0[0]
		}
	}
	// trailing broadcast: y numel == xs last dim (e.g. [1,4,8400] ×
	// [1,1,8400] — per-anchor normalization) → y index = out % ysLast,
	// the builder's ModeMod slot. Backward: dy sees g mod-expanded.
	ysLast := ys0[len(ys0)-1]
	if y.Impl.Numel == ysLast && fmt.Sprint(xs0[len(xs0)-1:]) == fmt.Sprint([]int{ysLast}) {
		xR, err := stage(x, "Binary x")
		if err != nil {
			return nil, true, err
		}
		yR, err := stage(y, "Binary y mod")
		if err != nil {
			return nil, true, err
		}
		n := xR.Impl.Numel
		out, err := gotorch.Record("gpu.Binary:mod:"+name, []*gotorch.Tensor[float32]{x, y},
			func() (*gotorch.Tensor[float32], error) {
				o, err := newResident(n, xR.Impl.Sizes...)
				if err != nil {
					return nil, err
				}
				var ptrs igpu.Ptrs
				ptrs.InPtrs[0] = uint64(xR.Impl.Dev.Ptr())
				ptrs.InPtrs[1] = uint64(yR.Impl.Dev.Ptr())
				ptrs.OutPtrs[0] = uint64(o.Impl.Dev.Ptr())
				if err := igpu.LaunchElemVM(modProg(name, ysLast), &ptrs, uint64(n)); err != nil {
					return nil, err
				}
				return o, nil
			},
			func(g, _ *gotorch.Tensor[float32]) ([]*gotorch.Tensor[float32], error) {
				// dy: g scattered-summed onto the ysLast slots — needs a
				// scatter kernel; unsupported until one lands (training
				// on GPU for these ops is N/A anyway)
				return nil, fmt.Errorf("%w: gpu mod broadcast %q backward (scatter)", ErrUnsupported, name)
			})
		if err != nil {
			return nil, true, err
		}
		return out, true, nil
	}

	// scalar y (numel 1): broadcast via ModeScalar over the resident y —
	// no host round trip at all. Backward treats y as a constant (dy=0).
	if y.Impl.Numel == 1 {
		xR, err := stage(x, "Binary x")
		if err != nil {
			return nil, true, err
		}
		yR, err := stage(y, "Binary y scalar")
		if err != nil {
			return nil, true, err
		}
		n := xR.Impl.Numel
		out, err := gotorch.Record("gpu.Binary:scalar:"+name, []*gotorch.Tensor[float32]{x, y},
			func() (*gotorch.Tensor[float32], error) {
				o, err := newResident(n, xR.Impl.Sizes...)
				if err != nil {
					return nil, err
				}
				var ptrs igpu.Ptrs
				ptrs.InPtrs[0] = uint64(xR.Impl.Dev.Ptr())
				ptrs.InPtrs[1] = uint64(yR.Impl.Dev.Ptr())
				ptrs.OutPtrs[0] = uint64(o.Impl.Dev.Ptr())
				if err := igpu.LaunchElemVM(scalarProg(name), &ptrs, uint64(n)); err != nil {
					return nil, err
				}
				return o, nil
			},
			func(g, _ *gotorch.Tensor[float32]) ([]*gotorch.Tensor[float32], error) {
				gR, err := stage(g, "scalar broadcast g")
				if err != nil {
					return nil, err
				}
				dx, err := newResident(n, xR.Impl.Sizes...)
				if err != nil {
					return nil, err
				}
				var ptrs igpu.Ptrs
				ptrs.InPtrs[0] = uint64(gR.Impl.Dev.Ptr())
				ptrs.InPtrs[1] = uint64(yR.Impl.Dev.Ptr())
				ptrs.OutPtrs[0] = uint64(dx.Impl.Dev.Ptr())
				if err := igpu.LaunchElemVM(scalarBwdProg(name), &ptrs, uint64(n)); err != nil {
					return nil, err
				}
				return []*gotorch.Tensor[float32]{dx}, nil
			})
		if err != nil {
			return nil, true, err
		}
		return out, true, nil
	}
	if bcastDiv == 0 && fmt.Sprint(xs0) != fmt.Sprint(ys0) {
		return nil, true, fmt.Errorf("%w: gpu Binary %q needs same shape (或 y 首维广播), got %v vs %v", ErrUnsupported, name, xs0, ys0)
	}
	xR, err := stage(x, "Binary x")
	if err != nil {
		return nil, true, err
	}
	yR, err := stage(y, "Binary y")
	if err != nil {
		return nil, true, err
	}
	n := xR.Impl.Numel
	if bcastDiv > 0 {
		return mulBcastDiv(x, y, xR, yR, bcastDiv, outShapeOf(x))
	}
	var fwdProg func(b *igpu.Builder, a, c uint8) uint8
	switch name {
	case "mul":
		fwdProg = func(b *igpu.Builder, a, c uint8) uint8 { r, _ := b.Emit(igpu.OpMul, a, c); return r }
	case "sub":
		fwdProg = func(b *igpu.Builder, a, c uint8) uint8 { r, _ := b.Emit(igpu.OpSub, a, c); return r }
	case "div":
		fwdProg = func(b *igpu.Builder, a, c uint8) uint8 { r, _ := b.Emit(igpu.OpDiv, a, c); return r }
	case "max":
		fwdProg = func(b *igpu.Builder, a, c uint8) uint8 { r, _ := b.Emit(igpu.OpMax, a, c); return r }
	case "min":
		fwdProg = func(b *igpu.Builder, a, c uint8) uint8 { r, _ := b.Emit(igpu.OpMin, a, c); return r }
	default:
		return nil, true, fmt.Errorf("%w: gpu binary %q", ErrUnsupported, name)
	}
	fwd := func() *igpu.Program {
		b := igpu.NewBuilder(igpu.DomainF32, igpu.DTF32)
		b.SetInput(0, igpu.DTF32, igpu.ModeFull, 0, 0)
		b.SetInput(1, igpu.DTF32, igpu.ModeFull, 0, 0)
		a, _ := b.LoadInput(0)
		c, _ := b.LoadInput(1)
		b.Store(0, fwdProg(b, a, c))
		p, _ := b.Program()
		return p
	}()
	var bwd *igpu.Program
	switch name {
	case "mul":
		bwd = bwdProg(func(b *igpu.Builder) {
			g, _ := b.LoadInput(0)
			x, _ := b.LoadInput(1)
			y, _ := b.LoadInput(2)
			dx, _ := b.Emit(igpu.OpMul, g, y)
			dy, _ := b.Emit(igpu.OpMul, g, x)
			b.SetOutputDType(1, igpu.DTF32)
			b.Store(0, dx)
			b.Store(1, dy)
		})
	case "sub":
		bwd = bwdProg(func(b *igpu.Builder) {
			g, _ := b.LoadInput(0)
			b.SetOutputDType(1, igpu.DTF32)
			r, _ := b.Emit(igpu.OpNeg, g)
			b.Store(0, g)
			b.Store(1, r)
		})
	case "max", "min":
		// torch maximum/minimum backward（宿主探针钉）：胜侧全量、tie
		// 两侧各 g/2
		isMax := name == "max"
		bwd = bwdProg(func(b *igpu.Builder) {
			g, _ := b.LoadInput(0)
			x, _ := b.LoadInput(1)
			y, _ := b.LoadInput(2)
			zero := must(b, 0)
			half := must(b, 0.5)
			gh, _ := b.Emit(igpu.OpMul, g, half)
			b.SetOutputDType(1, igpu.DTF32)
			var winA, winB uint8
			if isMax {
				winA, _ = b.Emit(igpu.OpGt, x, y)
				winB, _ = b.Emit(igpu.OpGt, y, x)
			} else {
				winA, _ = b.Emit(igpu.OpLt, x, y)
				winB, _ = b.Emit(igpu.OpLt, y, x)
			}
			eq, _ := b.Emit(igpu.OpEq, x, y)
			tieA, _ := b.EmitTernary(igpu.OpWhere, eq, gh, zero)
			tieB, _ := b.EmitTernary(igpu.OpWhere, eq, gh, zero)
			dx, _ := b.EmitTernary(igpu.OpWhere, winA, g, tieA)
			dy, _ := b.EmitTernary(igpu.OpWhere, winB, g, tieB)
			b.Store(0, dx)
			b.Store(1, dy)
		})
	default: // div
		bwd = bwdProg(func(b *igpu.Builder) {
			g, _ := b.LoadInput(0)
			x, _ := b.LoadInput(1)
			y, _ := b.LoadInput(2)
			dx, _ := b.Emit(igpu.OpDiv, g, y)
			yy, _ := b.Emit(igpu.OpMul, y, y)
			gx, _ := b.Emit(igpu.OpMul, g, x)
			ng, _ := b.Emit(igpu.OpNeg, gx)
			dy, _ := b.Emit(igpu.OpDiv, ng, yy)
			b.SetOutputDType(1, igpu.DTF32)
			b.Store(0, dx)
			b.Store(1, dy)
		})
	}
	// mul/sub 反向需要双输入（sub 只用 g），统一三输入槽填法。
	out, err := gotorch.Record("gpu.Binary:"+name, []*gotorch.Tensor[float32]{x, y},
		func() (*gotorch.Tensor[float32], error) {
			out, err := newResident(n, xR.Impl.Sizes...)
			if err != nil {
				return nil, err
			}
			if err := launchBinary(fwd, xR.Impl.Dev, yR.Impl.Dev, out.Impl.Dev, n); err != nil {
				return nil, err
			}
			return out, nil
		},
		func(g, _ *gotorch.Tensor[float32]) ([]*gotorch.Tensor[float32], error) {
			gR, err := stage(g, "grad")
			if err != nil {
				return nil, err
			}
			dx, err := newResident(n, xR.Impl.Sizes...)
			if err != nil {
				return nil, err
			}
			dy, err := newResident(n, yR.Impl.Sizes...)
			if err != nil {
				return nil, err
			}
			if err := launchBinary2Out(bwd, gR.Impl.Dev, xR.Impl.Dev, yR.Impl.Dev, dx.Impl.Dev, dy.Impl.Dev, n); err != nil {
				return nil, err
			}
			return []*gotorch.Tensor[float32]{dx, dy}, nil
		})
	if err != nil {
		return nil, true, err
	}
	return out, true, nil
}

// launchBinary2Out 双输入双输出程序（dy 侧对宿主常量也会算出但被丢弃）。
func launchBinary2Out(prog *igpu.Program, g, x, y, dx, dy *igpu.Buffer, n int) error {
	var ptrs igpu.Ptrs
	ptrs.InPtrs[0] = uint64(g.Ptr())
	ptrs.InPtrs[1] = uint64(x.Ptr())
	ptrs.InPtrs[2] = uint64(y.Ptr())
	ptrs.OutPtrs[0] = uint64(dx.Ptr())
	ptrs.OutPtrs[1] = uint64(dy.Ptr())
	return igpu.LaunchElemVM(prog, &ptrs, uint64(n))
}

// ---- Softmax / log_softmax（最后一维，2D 驻留）----

func dispatchSoftmax(x *gotorch.Tensor[float32], logMode bool) (*gotorch.Tensor[float32], bool, error) {
	if traceHook {
		fmt.Println("HOOK Softmax", x.Impl.Dev != nil, x.Impl.Sizes, x.Impl.Strides)
	}
	if x.Impl.Dev == nil {
		return nil, false, nil
	}
	xs := x.Impl.Sizes
	// 任意秩：rows=前面积乘，n=末维（MHA 的 (B·H, L, L) 等）
	if !x.Impl.Contig || len(xs) < 1 {
		return nil, true, fmt.Errorf("%w: gpu Softmax needs contiguous (last-dim), got %v", ErrUnsupported, xs)
	}
	m, n := x.Impl.Numel/xs[len(xs)-1], xs[len(xs)-1]
	xShape := append([]int(nil), xs...)
	name := "gpu.Softmax"
	if logMode {
		name = "gpu.LogSoftmax"
	}
	out, err := gotorch.Record(name, []*gotorch.Tensor[float32]{x},
		func() (*gotorch.Tensor[float32], error) {
			out, err := newResident(m*n, xShape...)
			if err != nil {
				return nil, err
			}
			t1, s, err := softmaxPrep(x.Impl.Dev, m, n)
			if err != nil {
				return nil, err
			}
			defer t1.Impl.Dev.Free()
			defer s.Impl.Dev.Free()
			if logMode {
				// lsm = t1 − log(rowsum)：行广播 Sub
				lg, err := newResident(m, m)
				if err != nil {
					return nil, err
				}
				defer lg.Impl.Dev.Free()
				if err := launchUnary(unaryProgram(igpu.OpLog), s.Impl.Dev, lg.Impl.Dev, m); err != nil {
					return nil, err
				}
				if err := broadcastRowOp(t1.Impl.Dev, lg.Impl.Dev, out.Impl.Dev, m, n, igpu.OpSub); err != nil {
					return nil, err
				}
			} else {
				// softmax = exp(t1)/rowsum：行广播 Div
				e, err := newResident(m*n, m, n)
				if err != nil {
					return nil, err
				}
				defer e.Impl.Dev.Free()
				if err := launchUnary(unaryProgram(igpu.OpExp), t1.Impl.Dev, e.Impl.Dev, m*n); err != nil {
					return nil, err
				}
				if err := broadcastRowOp(e.Impl.Dev, s.Impl.Dev, out.Impl.Dev, m, n, igpu.OpDiv); err != nil {
					return nil, err
				}
			}
			return out, nil
		},
		func(g, o *gotorch.Tensor[float32]) ([]*gotorch.Tensor[float32], error) {
			gR, err := stage(g, "grad")
			if err != nil {
				return nil, err
			}
			if !logMode {
				// softmax 反向内核链：dx = p·(g − Σg·p)，全驻留
				//（p=前向 out；Σg·p 走 RowReduce，广播减后逐元素乘）
				mulProg := sameShapeOpProgram(igpu.OpMul)
				gp, err := newResident(m*n, m, n)
				if err != nil {
					return nil, err
				}
				defer gp.Impl.Dev.Free()
				if err := launchBinary(mulProg, gR.Impl.Dev, o.Impl.Dev, gp.Impl.Dev, m*n); err != nil {
					return nil, err
				}
				s, err := newResident(m, m)
				if err != nil {
					return nil, err
				}
				defer s.Impl.Dev.Free()
				if err := igpu.RowReduceF32(gp.Impl.Dev.Ptr(), s.Impl.Dev.Ptr(), uint64(m), uint64(n), igpu.ReduceSum); err != nil {
					return nil, err
				}
				u, err := newResident(m*n, xShape...)
				if err != nil {
					return nil, err
				}
				if err := broadcastRowOp(gR.Impl.Dev, s.Impl.Dev, u.Impl.Dev, m, n, igpu.OpSub); err != nil {
					return nil, err
				}
				dx, err := newResident(m*n, xShape...)
				if err != nil {
					return nil, err
				}
				if err := launchBinary(mulProg, o.Impl.Dev, u.Impl.Dev, dx.Impl.Dev, m*n); err != nil {
					return nil, err
				}
				return []*gotorch.Tensor[float32]{dx}, nil
			}
			// log_softmax 反向内核链：dx = g − p·Σg，p=exp(out)（torch
			// _log_softmax_backward_data 语义；Σg 是 g 的裸行和，非加权），
			// 全驻留
			subProg := sameShapeOpProgram(igpu.OpSub)
			p, err := newResident(m*n, xShape...)
			if err != nil {
				return nil, err
			}
			defer p.Impl.Dev.Free()
			if err := launchUnary(unaryProgram(igpu.OpExp), o.Impl.Dev, p.Impl.Dev, m*n); err != nil {
				return nil, err
			}
			s, err := newResident(m, m)
			if err != nil {
				return nil, err
			}
			defer s.Impl.Dev.Free()
			if err := igpu.RowReduceF32(gR.Impl.Dev.Ptr(), s.Impl.Dev.Ptr(), uint64(m), uint64(n), igpu.ReduceSum); err != nil {
				return nil, err
			}
			ps, err := newResident(m*n, xShape...)
			if err != nil {
				return nil, err
			}
			// p·Σg：行广播 Mul
			if err := broadcastRowOp(p.Impl.Dev, s.Impl.Dev, ps.Impl.Dev, m, n, igpu.OpMul); err != nil {
				return nil, err
			}
			dx, err := newResident(m*n, xShape...)
			if err != nil {
				return nil, err
			}
			if err := launchBinary(subProg, gR.Impl.Dev, ps.Impl.Dev, dx.Impl.Dev, m*n); err != nil {
				return nil, err
			}
			return []*gotorch.Tensor[float32]{dx}, nil
		})
	if err != nil {
		return nil, true, err
	}
	return out, true, nil
}

// softmaxPrep 计算 t1=x−rowmax（(m,n)）与 s=rowsum(exp(t1))（(m)）。
func softmaxPrep(x *igpu.Buffer, m, n int) (t1, s *gotorch.Tensor[float32], err error) {
	rm, err := newResident(m, m)
	if err != nil {
		return nil, nil, err
	}
	if err := igpu.RowReduceF32(x.Ptr(), rm.Impl.Dev.Ptr(), uint64(m), uint64(n), igpu.ReduceMax); err != nil {
		return nil, nil, err
	}
	t1, err = newResident(m*n, m, n)
	if err != nil {
		return nil, nil, err
	}
	if err := broadcastRowOp(x, rm.Impl.Dev, t1.Impl.Dev, m, n, igpu.OpSub); err != nil {
		return nil, nil, err
	}
	e, err := newResident(m*n, m, n)
	if err != nil {
		return nil, nil, err
	}
	defer e.Impl.Dev.Free()
	if err := launchUnary(unaryProgram(igpu.OpExp), t1.Impl.Dev, e.Impl.Dev, m*n); err != nil {
		return nil, nil, err
	}
	s, err = newResident(m, m)
	if err != nil {
		return nil, nil, err
	}
	if err := igpu.RowReduceF32(e.Impl.Dev.Ptr(), s.Impl.Dev.Ptr(), uint64(m), uint64(n), igpu.ReduceSum); err != nil {
		return nil, nil, err
	}
	return t1, s, nil
}

// broadcastRowOp (m,n) op (m) 行广播（in1 ModeDiv param1=n 每行取同值）。
func broadcastRowOp(a, b, out *igpu.Buffer, m, n int, op uint8) error {
	bd := igpu.NewBuilder(igpu.DomainF32, igpu.DTF32)
	bd.SetInput(0, igpu.DTF32, igpu.ModeFull, 0, 0)
	bd.SetInput(1, igpu.DTF32, igpu.ModeDiv, uint32(n), 0)
	ra, _ := bd.LoadInput(0)
	rb, _ := bd.LoadInput(1)
	rr, err := bd.Emit(op, ra, rb)
	if err != nil {
		return err
	}
	bd.Store(0, rr)
	prog, _ := bd.Program()
	var ptrs igpu.Ptrs
	ptrs.InPtrs[0] = uint64(a.Ptr())
	ptrs.InPtrs[1] = uint64(b.Ptr())
	ptrs.OutPtrs[0] = uint64(out.Ptr())
	return igpu.LaunchElemVM(prog, &ptrs, uint64(m*n))
}

// broadcastRow1D (m) op (m) 同形一维。
func broadcastRow1D(a, b, out *igpu.Buffer, m int, op uint8) error {
	prog := func() *igpu.Program {
		bd := igpu.NewBuilder(igpu.DomainF32, igpu.DTF32)
		bd.SetInput(0, igpu.DTF32, igpu.ModeFull, 0, 0)
		bd.SetInput(1, igpu.DTF32, igpu.ModeFull, 0, 0)
		ra, _ := bd.LoadInput(0)
		rb, _ := bd.LoadInput(1)
		rr, _ := bd.Emit(op, ra, rb)
		bd.Store(0, rr)
		p, _ := bd.Program()
		return p
	}()
	var ptrs igpu.Ptrs
	ptrs.InPtrs[0] = uint64(a.Ptr())
	ptrs.InPtrs[1] = uint64(b.Ptr())
	ptrs.OutPtrs[0] = uint64(out.Ptr())
	return igpu.LaunchElemVM(prog, &ptrs, uint64(m))
}

// ---- Dropout（训练态 inverted dropout：宿主采样掩码 → H2D → 驻留乘）----

func dispatchDropout(x *gotorch.Tensor[float32], p float64, seed int64) (*gotorch.Tensor[float32], bool, error) {
	if x.Impl.Dev == nil || p <= 0 {
		return nil, false, nil
	}
	n := x.Impl.Numel
	scale := float32(1 / (1 - p))
	rng := rand.New(rand.NewSource(seed))
	mask := make([]float32, n)
	for i := range mask {
		if rng.Float64() < p {
			mask[i] = 0
		} else {
			mask[i] = scale
		}
	}
	mb, err := igpu.NewBuffer(uint64(n) * 4)
	if err != nil {
		return nil, true, err
	}
	if err := mb.Write(igpu.F32Bytes(mask)); err != nil {
		mb.Free()
		return nil, true, err
	}
	prog := sameShapeOpProgram(igpu.OpMul)
	// mask 缓冲被前向/反向闭包持有，finalizer 兜底回收。
	out, err := gotorch.Record("gpu.Dropout", []*gotorch.Tensor[float32]{x},
		func() (*gotorch.Tensor[float32], error) {
			out, err := newResident(n, x.Impl.Sizes...)
			if err != nil {
				return nil, err
			}
			if err := launchBinary(prog, x.Impl.Dev, mb, out.Impl.Dev, n); err != nil {
				return nil, err
			}
			return out, nil
		},
		func(g, _ *gotorch.Tensor[float32]) ([]*gotorch.Tensor[float32], error) {
			gR, err := stage(g, "grad")
			if err != nil {
				return nil, err
			}
			dx, err := newResident(n, x.Impl.Sizes...)
			if err != nil {
				return nil, err
			}
			if err := launchBinary(prog, gR.Impl.Dev, mb, dx.Impl.Dev, n); err != nil {
				return nil, err
			}
			return []*gotorch.Tensor[float32]{dx}, nil
		})
	if err != nil {
		return nil, true, err
	}
	return out, true, nil
}

// mulBcastDiv x(B,…)·y(B,1,1)（per-batch 标量广播乘）；反向 dy=Σ(g·x) per batch。
func mulBcastDiv(x, y, xR, yR *gotorch.Tensor[float32], bcastDiv int, outShape []int) (*gotorch.Tensor[float32], bool, error) {
	n := xR.Impl.Numel
	b := yR.Impl.Numel
	prog := func() *igpu.Program {
		bd := igpu.NewBuilder(igpu.DomainF32, igpu.DTF32)
		bd.SetInput(0, igpu.DTF32, igpu.ModeFull, 0, 0)
		bd.SetInput(1, igpu.DTF32, igpu.ModeDiv, uint32(bcastDiv), 0)
		ra, _ := bd.LoadInput(0)
		rb, _ := bd.LoadInput(1)
		rr, _ := bd.Emit(igpu.OpMul, ra, rb)
		bd.Store(0, rr)
		p, _ := bd.Program()
		return p
	}()
	out, err := gotorch.Record("gpu.Binary:mulB", []*gotorch.Tensor[float32]{x, y},
		func() (*gotorch.Tensor[float32], error) {
			out, err := newResident(n, outShape...)
			if err != nil {
				return nil, err
			}
			var ptrs igpu.Ptrs
			ptrs.InPtrs[0] = uint64(xR.Impl.Dev.Ptr())
			ptrs.InPtrs[1] = uint64(yR.Impl.Dev.Ptr())
			ptrs.OutPtrs[0] = uint64(out.Impl.Dev.Ptr())
			if err := igpu.LaunchElemVM(prog, &ptrs, uint64(n)); err != nil {
				return nil, err
			}
			return out, nil
		},
		func(g, _ *gotorch.Tensor[float32]) ([]*gotorch.Tensor[float32], error) {
			gR, err := stage(g, "grad")
			if err != nil {
				return nil, err
			}
			dx, err := newResident(n, outShape...)
			if err != nil {
				return nil, err
			}
			// dx = g·y_bcast：复用前向程序
			var ptrs igpu.Ptrs
			ptrs.InPtrs[0] = uint64(gR.Impl.Dev.Ptr())
			ptrs.InPtrs[1] = uint64(yR.Impl.Dev.Ptr())
			ptrs.OutPtrs[0] = uint64(dx.Impl.Dev.Ptr())
			if err := igpu.LaunchElemVM(prog, &ptrs, uint64(n)); err != nil {
				return nil, err
			}
			// dy = Σ(g·x) per batch：gs=g·x → ColReduce (b)
			gsx, err := newResident(n, n)
			if err != nil {
				return nil, err
			}
			defer gsx.Impl.Dev.Free()
			mulProg := sameShapeOpProgram(igpu.OpMul)
			var p2 igpu.Ptrs
			p2.InPtrs[0] = uint64(gR.Impl.Dev.Ptr())
			p2.InPtrs[1] = uint64(xR.Impl.Dev.Ptr())
			p2.OutPtrs[0] = uint64(gsx.Impl.Dev.Ptr())
			if err := igpu.LaunchElemVM(mulProg, &p2, uint64(n)); err != nil {
				return nil, err
			}
			dyFlat, err := newResident(b, b)
			if err != nil {
				return nil, err
			}
			if err := igpu.ColReduceF32(gsx.Impl.Dev.Ptr(), dyFlat.Impl.Dev.Ptr(), uint64(b), uint64(bcastDiv), igpu.ReduceSum); err != nil {
				return nil, err
			}
			dy, err := newResident(b, yR.Impl.Sizes...)
			if err != nil {
				return nil, err
			}
			if err := igpu.D2D(dy.Impl.Dev.Ptr(), dyFlat.Impl.Dev.Ptr(), uint64(b)*4); err != nil {
				return nil, err
			}
			return []*gotorch.Tensor[float32]{dx, dy}, nil
		})
	if err != nil {
		return nil, true, err
	}
	return out, true, nil
}

func outShapeOf(t *gotorch.Tensor[float32]) []int {
	return append([]int(nil), t.Impl.Sizes...)
}

// scalarProg / scalarBwdProg: static per-op programs with a ModeScalar
// y slot (y broadcasts over every output element).
func scalarProg(name string) *igpu.Program {
	b := igpu.NewBuilder(igpu.DomainF32, igpu.DTF32)
	b.SetInput(0, igpu.DTF32, igpu.ModeFull, 0, 0)
	b.SetInput(1, igpu.DTF32, igpu.ModeScalar, 0, 0)
	a, _ := b.LoadInput(0)
	yv, _ := b.LoadInput(1)
	var r uint8
	switch name {
	case "mul":
		r, _ = b.Emit(igpu.OpMul, a, yv)
	case "div":
		r, _ = b.Emit(igpu.OpDiv, a, yv)
	case "add":
		r, _ = b.Emit(igpu.OpAdd, a, yv)
	case "sub":
		r, _ = b.Emit(igpu.OpSub, a, yv)
	}
	b.Store(0, r)
	p, _ := b.Program()
	return p
}

// scalarBwdProg: dx = g·y (mul) / g÷y (div) / g (add, sub).
func scalarBwdProg(name string) *igpu.Program {
	b := igpu.NewBuilder(igpu.DomainF32, igpu.DTF32)
	b.SetInput(0, igpu.DTF32, igpu.ModeFull, 0, 0)
	b.SetInput(1, igpu.DTF32, igpu.ModeScalar, 0, 0)
	g, _ := b.LoadInput(0)
	yv, _ := b.LoadInput(1)
	var r uint8
	switch name {
	case "mul":
		r, _ = b.Emit(igpu.OpMul, g, yv)
	case "div":
		r, _ = b.Emit(igpu.OpDiv, g, yv)
	default:
		r = g
	}
	b.Store(0, r)
	p, _ := b.Program()
	return p
}

// modProg: x <op> y[i % ysLast] — the builder's ModeMod input slot maps
// each output index to its mod slot.
func modProg(name string, ysLast int) *igpu.Program {
	b := igpu.NewBuilder(igpu.DomainF32, igpu.DTF32)
	b.SetInput(0, igpu.DTF32, igpu.ModeFull, 0, 0)
	b.SetInput(1, igpu.DTF32, igpu.ModeMod, uint32(ysLast), 0)
	a, _ := b.LoadInput(0)
	yv, _ := b.LoadInput(1)
	var r uint8
	switch name {
	case "mul":
		r, _ = b.Emit(igpu.OpMul, a, yv)
	case "div":
		r, _ = b.Emit(igpu.OpDiv, a, yv)
	case "add":
		r, _ = b.Emit(igpu.OpAdd, a, yv)
	case "sub":
		r, _ = b.Emit(igpu.OpSub, a, yv)
	}
	b.Store(0, r)
	p, _ := b.Program()
	return p
}
