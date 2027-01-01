package gpu

import (
	"fmt"
	"math/rand"
	"os"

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
				v2, _ := b.Emit(igpu.OpMul, s, v) // σ·x·(1−σ)：导数第二项带 σ 因子
				w, _ := b.Emit(igpu.OpAdd, s, v2)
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
		"atan": {
			// atan(x) = atan2(x, 1)（VM 无一元 OpAtan，二元 Atan2 表达）；
			// bwd g/(1+x²)
			fwd: func() *igpu.Program {
				b := igpu.NewBuilder(igpu.DomainF32, igpu.DTF32)
				b.SetInput(0, igpu.DTF32, igpu.ModeFull, 0, 0)
				rx, _ := b.LoadInput(0)
				one, _ := b.LoadConstF32(1)
				rr, _ := b.Emit(igpu.OpAtan2, rx, one)
				b.Store(0, rr)
				p, _ := b.Program()
				return p
			}(),
			bwd: bwdProg(func(b *igpu.Builder) {
				g, _ := b.LoadInput(0)
				x, _ := b.LoadInput(1)
				x2, _ := b.Emit(igpu.OpMul, x, x)
				d, _ := b.Emit(igpu.OpAdd, oneC(b), x2)
				r, _ := b.Emit(igpu.OpDiv, g, d)
				b.Store(0, r)
			}),
		},
		// mish(x) = x·tanh(softplus(x))：单 program 融合（softplus→tanh
		// 组合，一次 launch）；bwd g·(th + xσ(1−th²))（同宿主解析式）
		"mish": {
			fwd: func() *igpu.Program {
				b := igpu.NewBuilder(igpu.DomainF32, igpu.DTF32)
				b.SetInput(0, igpu.DTF32, igpu.ModeFull, 0, 0)
				x, _ := b.LoadInput(0)
				sp, _ := b.Emit(igpu.OpSoftplus, x)
				th, _ := b.Emit(igpu.OpTanh, sp)
				r, _ := b.Emit(igpu.OpMul, x, th)
				b.Store(0, r)
				p, _ := b.Program()
				return p
			}(),
			bwd: bwdProg(func(b *igpu.Builder) {
				g, _ := b.LoadInput(0)
				x, _ := b.LoadInput(1)
				sp, _ := b.Emit(igpu.OpSoftplus, x)
				th, _ := b.Emit(igpu.OpTanh, sp)
				th2, _ := b.Emit(igpu.OpMul, th, th)
				o, _ := b.Emit(igpu.OpSub, oneC(b), th2)
				s, _ := b.Emit(igpu.OpSigmoid, x)
				xs, _ := b.Emit(igpu.OpMul, x, s)
				c, _ := b.Emit(igpu.OpMul, xs, o)
				f, _ := b.Emit(igpu.OpAdd, th, c)
				r, _ := b.Emit(igpu.OpMul, g, f)
				b.Store(0, r)
			}),
		},
		// gelu(x) = 0.5x(1+erf(x/√2))：VM OpErf 单 launch 融合；bwd
		// g·(cdf + x·pdf)（同宿主解析式；erff 域容差对拍）。寄存器 16
		// 上限内手工分配（EmitInto/LoadConstInto，勿走自动分配）。
		"gelu": {
			fwd: func() *igpu.Program {
				b := igpu.NewBuilder(igpu.DomainF32, igpu.DTF32)
				b.SetInput(0, igpu.DTF32, igpu.ModeFull, 0, 0)
				x, _ := b.LoadInput(0)
				r, _ := b.Emit(igpu.OpMul, x, must(b, invSqrt2)) // x/√2
				e, _ := b.Emit(igpu.OpErf, r)
				o, _ := b.Emit(igpu.OpAdd, e, oneC(b))
				_ = b.EmitInto(x, igpu.OpMul, x, must(b, 0.5)) // 复用 x 槽 = 0.5x
				out, _ := b.Emit(igpu.OpMul, x, o)
				b.Store(0, out)
				p, _ := b.Program()
				return p
			}(),
			bwd: bwdProg(func(b *igpu.Builder) {
				g, _ := b.LoadInput(0)
				x, _ := b.LoadInput(1)
				h, _ := b.Emit(igpu.OpMul, x, must(b, invSqrt2))
				e, _ := b.Emit(igpu.OpErf, h)
				_ = b.EmitInto(h, igpu.OpMul, e, must(b, 0.5))
				_ = b.EmitInto(h, igpu.OpAdd, h, must(b, 0.5))        // h = cdf
				_ = b.EmitInto(e, igpu.OpMul, x, x)                   // e = x²
				_ = b.EmitInto(e, igpu.OpMul, e, must(b, -0.5))       // e = −x²/2
				_ = b.EmitInto(e, igpu.OpExp, e)                      // e = exp(−x²/2)
				_ = b.EmitInto(e, igpu.OpMul, e, must(b, invSqrt2Pi)) // e = pdf
				_ = b.EmitInto(e, igpu.OpMul, x, e)                   // e = x·pdf
				_ = b.EmitInto(x, igpu.OpAdd, h, e)                   // x = cdf + x·pdf
				_ = b.EmitInto(x, igpu.OpMul, g, x)
				b.Store(0, x)
			}),
		},
		// gelugrad = cdf + x·pdf（GELU 一阶导；GeluGradF Custom 前向体，
		// 驻留二阶链用）
		"gelugrad": {
			fwd: func() *igpu.Program {
				b := igpu.NewBuilder(igpu.DomainF32, igpu.DTF32)
				b.SetInput(0, igpu.DTF32, igpu.ModeFull, 0, 0)
				x, _ := b.LoadInput(0)
				h, _ := b.Emit(igpu.OpMul, x, must(b, invSqrt2))
				e, _ := b.Emit(igpu.OpErf, h)
				cdf, _ := b.Emit(igpu.OpMul, e, must(b, 0.5))
				cdf, _ = b.Emit(igpu.OpAdd, cdf, must(b, 0.5))
				x2, _ := b.Emit(igpu.OpMul, x, x)
				nh, _ := b.Emit(igpu.OpMul, x2, must(b, -0.5))
				ep, _ := b.Emit(igpu.OpExp, nh)
				pdf, _ := b.Emit(igpu.OpMul, ep, must(b, invSqrt2Pi))
				xp, _ := b.Emit(igpu.OpMul, x, pdf)
				r, _ := b.Emit(igpu.OpAdd, cdf, xp)
				b.Store(0, r)
				p, _ := b.Program()
				return p
			}(),
			bwd: bwdProg(func(b *igpu.Builder) {
				// 二阶 d/dx geluGrad = pdf·(1 − x²)（宿主 GeluGradF 反向
				// 同构解析式）。
				g, _ := b.LoadInput(0)
				x, _ := b.LoadInput(1)
				x2, _ := b.Emit(igpu.OpMul, x, x)
				nh, _ := b.Emit(igpu.OpMul, x2, must(b, -0.5))
				ep, _ := b.Emit(igpu.OpExp, nh)
				pdf, _ := b.Emit(igpu.OpMul, ep, must(b, invSqrt2Pi))
				_ = b.EmitInto(x2, igpu.OpSub, oneC(b), x2) // 复用 x2 = 1−x²
				_ = b.EmitInto(pdf, igpu.OpMul, pdf, x2)    // pdf·(1−x²)
				_ = b.EmitInto(x, igpu.OpMul, g, pdf)       // g·…
				b.Store(0, x)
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

// gelu 常数域（宿主 f64 域对拍容差内）。
const (
	invSqrt2   float32 = 0.7071067811865476
	invSqrt2Pi float32 = 0.3989422804014327
)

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

// ---- 同形二元 dispatch（mul/sub/div + 首维广播 add 转发）----

func dispatchBinary(name string, x, y *gotorch.Tensor[float32]) (*gotorch.Tensor[float32], bool, error) {
	if gotorch.TraceOnPkg(gotorch.AreaHook) {
		fmt.Fprintf(os.Stderr, "TRACE %s in0=%s in1=%s shape=%v strides=%v\n", name, tagDev(x), tagDev(y), x.Impl.Sizes, x.Impl.Strides)
	}
	if x.Impl.Dev == nil && y.Impl.Dev == nil {
		return nil, false, nil
	}
	// 标量 x：add/mul 交换律换位走 y-标量路径；sub 专用（dx=Σg、dy=−g）
	if x.Impl.Numel == 1 && y.Impl.Numel > 1 {
		switch name {
		case "add", "mul":
			return dispatchBinary(name, y, x)
		case "sub":
			return dispatchScalarXSub(x, y)
		}
	}
	xs0, ys0 := x.Impl.Sizes, y.Impl.Sizes
	// rank-mismatch 首维广播（两侧 rank 差 1，如 [2,64,4]+[1,2,64,4]）：
	// 短的一侧 Unsqueeze(0) 对齐 rank（torch 对齐规则：左补 1）后交既有
	// bcast0（块重复）/same-shape 路径——梯度分别经 view squeeze 与跨块
	// 行归约落回原形，对所有二元算子成立。真实下游训练链 e2e 验收
	// 发现（父提交已复现，宿主路径本就支持）。
	if len(xs0)+1 == len(ys0) {
		xe, xerr := x.Unsqueeze(0)
		if xerr != nil {
			return nil, true, xerr
		}
		return dispatchBinary(name, xe, y)
	}
	if len(ys0)+1 == len(xs0) {
		ye, yerr := y.Unsqueeze(0)
		if yerr != nil {
			return nil, true, yerr
		}
		return dispatchBinary(name, x, ye)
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

	// ---- scalar y (numel 1 or 0-dim): ModeScalar broadcast ----
	// 仅实现 add/sub/mul/div：min/max 等其余算子若走此拦截，scalarProg 会
	// 以未初始化 opcode 出图——静默垃圾值（红线）。不支持的名显式落到
	// 同形检查的 unsupported 错误
	if y.Impl.Numel == 1 && scalarYOps[name] {
		out, err := gotorch.Record("gpu.Binary:scalar:"+name, []*gotorch.Tensor[float32]{x, y},
			func() (*gotorch.Tensor[float32], error) {
				o, serr := newResident(n, xR.Impl.Sizes...)
				if serr != nil {
					return nil, serr
				}
				var ptrs igpu.Ptrs
				ptrs.InPtrs[0] = uint64(xR.Impl.Dev.Ptr())
				ptrs.InPtrs[1] = uint64(yR.Impl.Dev.Ptr())
				ptrs.OutPtrs[0] = uint64(o.Impl.Dev.Ptr())
				if serr := igpu.LaunchElemVM(scalarProg(name), &ptrs, uint64(n)); serr != nil {
					return nil, serr
				}
				return o, nil
			},
			func(g, _ *gotorch.Tensor[float32]) ([]*gotorch.Tensor[float32], error) {
				gR, gerr := stage(g, "scalar broadcast g")
				if gerr != nil {
					return nil, gerr
				}
				dx, derr := newResident(n, xR.Impl.Sizes...)
				if derr != nil {
					return nil, derr
				}
				var ptrs igpu.Ptrs
				ptrs.InPtrs[0] = uint64(gR.Impl.Dev.Ptr())
				ptrs.InPtrs[1] = uint64(yR.Impl.Dev.Ptr())
				ptrs.OutPtrs[0] = uint64(dx.Impl.Dev.Ptr())
				if derr := igpu.LaunchElemVM(scalarBwdProg(name), &ptrs, uint64(n)); derr != nil {
					return nil, derr
				}
				// dy = Σv（v per-op：add +g / sub −g / mul g·x / div −g·x/y²）
				// ——标量即广播维全量求和；常数 y 返回 nil（引擎按位丢弃）。
				var gy *gotorch.Tensor[float32]
				if y.Impl.RequiresGrad || y.Impl.GradFn != nil {
					v, verr := newResident(n, n)
					if verr != nil {
						return nil, verr
					}
					var vptrs igpu.Ptrs
					vptrs.InPtrs[0] = uint64(gR.Impl.Dev.Ptr())
					vptrs.InPtrs[1] = uint64(yR.Impl.Dev.Ptr())
					vptrs.InPtrs[2] = uint64(xR.Impl.Dev.Ptr())
					vptrs.OutPtrs[0] = uint64(v.Impl.Dev.Ptr())
					if verr := igpu.LaunchElemVM(scalarDyProg(name), &vptrs, uint64(n)); verr != nil {
						return nil, verr
					}
					gy, verr = newResident(1, 1)
					if verr != nil {
						return nil, verr
					}
					if kerr := igpu.FullReduceF32(v.Impl.Dev.Ptr(), gy.Impl.Dev.Ptr(), uint64(n), igpu.ReduceSum); kerr != nil {
						return nil, kerr
					}
					v.Impl.Dev.Free()
				}
				return []*gotorch.Tensor[float32]{dx, gy}, nil
			})
		if err != nil {
			return nil, true, err
		}
		return out, true, nil
	}

	// ---- trailing broadcast: y broadcasts over the last dim（如
	// [1,4,N] × [1,1,N]）. ModeMod: y index =
	// out % ysLast. Backward needs a scatter — unsupported on device.
	ysLast := 0
	if len(ys0) > 0 {
		ysLast = ys0[len(ys0)-1]
	}
	if ysLast > 0 && y.Impl.Numel == ysLast && y.Impl.Numel != xR.Impl.Numel &&
		xR.Impl.Numel%ysLast == 0 &&
		scalarYOps[name] && // modProg 仅实现 add/sub/mul/div（红线同 scalar 拦截）
		fmt.Sprint(xR.Impl.Sizes[len(xR.Impl.Sizes)-1:]) == fmt.Sprint([]int{ysLast}) {
		out, err := gotorch.Record("gpu.Binary:mod:"+name, []*gotorch.Tensor[float32]{x, y},
			func() (*gotorch.Tensor[float32], error) {
				o, serr := newResident(n, xR.Impl.Sizes...)
				if serr != nil {
					return nil, serr
				}
				var ptrs igpu.Ptrs
				ptrs.InPtrs[0] = uint64(xR.Impl.Dev.Ptr())
				ptrs.InPtrs[1] = uint64(yR.Impl.Dev.Ptr())
				ptrs.OutPtrs[0] = uint64(o.Impl.Dev.Ptr())
				if serr := igpu.LaunchElemVM(modProg(name, ysLast), &ptrs, uint64(n)); serr != nil {
					return nil, serr
				}
				return o, nil
			},
			func(g, _ *gotorch.Tensor[float32]) ([]*gotorch.Tensor[float32], error) {
				// dy 在广播维归约回 y 原形：per-op 梯度式物化全形 dyF
				// （add 直传 / mul g·x / div −g·x/y²…与同形路径同源），
				// 再 [outer, ysLast] 行归约。非均匀映射才不可表——本分支
				// i%ysLast 均匀（numel%ysLast==0 已守卫）。
				gR, gerr := stage(g, "mod g")
				if gerr != nil {
					return nil, gerr
				}
				bw, berr := binaryBwdProg(name)
				if berr != nil {
					return nil, berr
				}
				// per-op 梯度式按全形逐元素求值——y 物化广播（bcast0 同
				// 模式）；否则 mul 的 dx=g·y 读越界小缓冲（静默错值）。
				yE, berr := yR.BroadcastTo(xR.Impl.Sizes...)
				if berr != nil {
					return nil, berr
				}
				yEx, berr := stage(yE, "mod y full")
				if berr != nil {
					return nil, berr
				}
				dxF, derr := newResident(n, xR.Impl.Sizes...)
				if derr != nil {
					return nil, derr
				}
				dyF, dyerr := newResident(n, xR.Impl.Sizes...)
				if dyerr != nil {
					return nil, dyerr
				}
				if lerr := launchBinary2Out(bw, gR.Impl.Dev, xR.Impl.Dev, yEx.Impl.Dev, dxF.Impl.Dev, dyF.Impl.Dev, n); lerr != nil {
					return nil, lerr
				}
				gy, gerr2 := newResident(ysLast, ys0...)
				if gerr2 != nil {
					return nil, gerr2
				}
				if kerr := igpu.ColReduceF32(dyF.Impl.Dev.Ptr(), gy.Impl.Dev.Ptr(),
					uint64(n/ysLast), uint64(ysLast), igpu.ReduceSum); kerr != nil {
					return nil, kerr
				}
				dyF.Impl.Dev.Free()
				return []*gotorch.Tensor[float32]{dxF, gy}, nil
			})
		if err != nil {
			return nil, true, err
		}
		return out, true, nil
	}

	// ---- mul first-dim broadcast ([OC,P] × [OC,1]) ----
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
	// bcastDiv==1 即同形（[N,1]·[N,1]）：无须广播，走同形路径——广播路径
	// 的 dy 按 rows=b、inner=bcastDiv 行归约，inner=1 时 ColReduce 塌缩成
	// [Σ,0…0]（CIoU pow2 反向逐元素错、训练链梯度毒化的根因）
	if bcastDiv > 1 {
		return mulBcastDiv(x, y, xR, yR, bcastDiv, outShapeOf(x))
	}

	// ---- first-dim broadcast（任一侧首维 1 → 另一侧 B>1）：块重复索引
	// idx % numelIn 对 x/y 同构（[1,C,A] 对 [B,C,A] 的块重复）。
	// backward：同形 per-op 梯度程序作用到物化广播张量——全形侧逐元素
	// 直传；广播侧跨块求和（[B,blk] 行归约）。广播侧 requires grad 时
	// 梯度必须显式算，直传/nil 都是静默错值。
	if len(xs0) == len(ys0) && len(xs0) >= 2 && (ys0[0] == 1 || xs0[0] == 1) &&
		xs0[0] != ys0[0] {
		bcastOK := scalarYOps[name] || name == "max" // bcast0Prog 无 min（min 落同形检查的显式错误）
		same := bcastOK
		for j := 1; j < len(xs0); j++ {
			if xs0[j] != ys0[j] {
				same = false
			}
		}
		if same {
			if xs0[0] == 1 && ys0[0] > 1 {
				// x 是广播侧：保持语义序 x op y——内核 In0=ModeMod(x 全形
				// 物化)、In1=ModeFull(y)。旧实现交换操作数后仍喂 In0-op-In1
				// 程序，sub/div 语义翻转（640² b>1 解码 anchors−lt 翻成
				// lt−anchors：box 行全错的根因；b=1 走同形路径故探针全绿）。
				// 反向同绑定：dIn0→x 跨块求和、dIn1→y 直传。
				blk := x.Impl.Numel
				xR2, err := stage(x, "Binary bcast0 x")
				if err != nil {
					return nil, true, err
				}
				yR2, err := stage(y, "Binary bcast0 y")
				if err != nil {
					return nil, true, err
				}
				out, err := gotorch.Record("gpu.Binary:bcast0:"+name, []*gotorch.Tensor[float32]{x, y},
					func() (*gotorch.Tensor[float32], error) {
						nOut := 1
						for _, d := range ys0 {
							nOut *= d
						}
						o, serr := newResident(nOut, ys0...)
						if serr != nil {
							return nil, serr
						}
						var ptrs igpu.Ptrs
						ptrs.InPtrs[0] = uint64(xR2.Impl.Dev.Ptr())
						ptrs.InPtrs[1] = uint64(yR2.Impl.Dev.Ptr())
						ptrs.OutPtrs[0] = uint64(o.Impl.Dev.Ptr())
						if serr := igpu.LaunchElemVM(bcast0ModProg(name, blk), &ptrs, uint64(nOut)); serr != nil {
							return nil, serr
						}
						return o, nil
					},
					func(g, _ *gotorch.Tensor[float32]) ([]*gotorch.Tensor[float32], error) {
						gR, gerr := stage(g, "bcast0 g")
						if gerr != nil {
							return nil, gerr
						}
						bw, berr := binaryBwdProg(name)
						if berr != nil {
							return nil, berr
						}
						// 广播侧按全形物化（反向程序以全长度索引两输入——
						// 裸传 blk 缓冲会越界读零段）
						xE, berr := xR2.BroadcastTo(ys0...)
						if berr != nil {
							return nil, berr
						}
						xEx, berr := stage(xE, "bcast0 x full")
						if berr != nil {
							return nil, berr
						}
						dxF, berr := newResident(g.Impl.Numel, ys0...)
						if berr != nil {
							return nil, berr
						}
						dyF, berr := newResident(g.Impl.Numel, ys0...)
						if berr != nil {
							return nil, berr
						}
						if lerr := launchBinary2Out(bw, gR.Impl.Dev, xEx.Impl.Dev, yR2.Impl.Dev, dxF.Impl.Dev, dyF.Impl.Dev, g.Impl.Numel); lerr != nil {
							return nil, lerr
						}
						gb, berr := newResident(blk, ys0[1:]...)
						if berr != nil {
							return nil, berr
						}
						if kerr := igpu.ColReduceF32(dxF.Impl.Dev.Ptr(), gb.Impl.Dev.Ptr(),
							uint64(g.Impl.Numel/blk), uint64(blk), igpu.ReduceSum); kerr != nil {
							return nil, kerr
						}
						return []*gotorch.Tensor[float32]{gb, dyF}, nil
					})
				if err != nil {
					return nil, true, err
				}
				return out, true, nil
			}
			// 剩余情形：y 是广播侧（ys0[0]==1, xs0[0]>1）——In0=xb 全形、
			// In1=yb 广播，输出取全形 xs0；add/mul 可交换无碍，sub/div 不会
			// 走到此（上方 x 广播分支已接手两种非交换情形）。
			xb, yb, yS := x, y, xs0
			blk := yb.Impl.Numel // 广播侧块大小（idx % blk 索引广播输入）
			xR2, err := stage(xb, "Binary bcast0 x")
			if err != nil {
				return nil, true, err
			}
			yR2, err := stage(yb, "Binary bcast0 y")
			if err != nil {
				return nil, true, err
			}
			out, err := gotorch.Record("gpu.Binary:bcast0:"+name, []*gotorch.Tensor[float32]{x, y},
				func() (*gotorch.Tensor[float32], error) {
					nOut := 1
					for _, d := range yS {
						nOut *= d
					}
					o, serr := newResident(nOut, yS...)
					if serr != nil {
						return nil, serr
					}
					var ptrs igpu.Ptrs
					ptrs.InPtrs[0] = uint64(xR2.Impl.Dev.Ptr())
					ptrs.InPtrs[1] = uint64(yR2.Impl.Dev.Ptr())
					ptrs.OutPtrs[0] = uint64(o.Impl.Dev.Ptr())
					if serr := igpu.LaunchElemVM(bcast0Prog(name, blk), &ptrs, uint64(nOut)); serr != nil {
						return nil, serr
					}
					return o, nil
				},
				func(g, _ *gotorch.Tensor[float32]) ([]*gotorch.Tensor[float32], error) {
					// 同形 per-op 梯度程序作用到物化广播张量：全形侧逐元素
					// 直传；广播侧 = 跨块求和（[B, blk] 行归约）——mul 的
					// dx=g·y、dy=Σg·x 等公式与同形路径同源，直传/nil 都是
					// 静默错值。
					gR, gerr := stage(g, "bcast0 g")
					if gerr != nil {
						return nil, gerr
					}
					bw, berr := binaryBwdProg(name)
					if berr != nil {
						return nil, berr
					}
					yE, berr := yR2.BroadcastTo(yS...)
					if berr != nil {
						return nil, berr
					}
					yEx, berr := stage(yE, "bcast0 y full")
					if berr != nil {
						return nil, berr
					}
					dxF, berr := newResident(g.Impl.Numel, yS...)
					if berr != nil {
						return nil, berr
					}
					dyF, berr := newResident(g.Impl.Numel, yS...)
					if berr != nil {
						return nil, berr
					}
					if lerr := launchBinary2Out(bw, gR.Impl.Dev, xR2.Impl.Dev, yEx.Impl.Dev, dxF.Impl.Dev, dyF.Impl.Dev, g.Impl.Numel); lerr != nil {
						return nil, lerr
					}
					gb, berr := newResident(blk, yS[1:]...)
					if berr != nil {
						return nil, berr
					}
					if kerr := igpu.ColReduceF32(dyF.Impl.Dev.Ptr(), gb.Impl.Dev.Ptr(),
						uint64(g.Impl.Numel/blk), uint64(blk), igpu.ReduceSum); kerr != nil {
						return nil, kerr
					}
					if x.Impl.Numel == blk {
						return []*gotorch.Tensor[float32]{gb, dxF}, nil
					}
					return []*gotorch.Tensor[float32]{dxF, gb}, nil
				})
			if err != nil {
				return nil, true, err
			}
			return out, true, nil
		}
	}

	// ---- same shape ----
	if fmt.Sprint(xs0) != fmt.Sprint(ys0) {
		return nil, true, fmt.Errorf("%w: gpu Binary %q needs same shape (或 y 首维广播), got %v vs %v", ErrUnsupported, name, xs0, ys0)
	}
	var fwdProg func(b *igpu.Builder, a, c uint8) uint8
	switch name {
	case "add":
		fwdProg = func(b *igpu.Builder, a, c uint8) uint8 { r, _ := b.Emit(igpu.OpAdd, a, c); return r }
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
	bwd, berr := binaryBwdProg(name)
	if berr != nil {
		return nil, true, berr
	}
	out, err := gotorch.Record("gpu.Binary:"+name, []*gotorch.Tensor[float32]{x, y},
		func() (*gotorch.Tensor[float32], error) {
			o, serr := newResident(n, xR.Impl.Sizes...)
			if serr != nil {
				return nil, serr
			}
			var ptrs igpu.Ptrs
			ptrs.InPtrs[0] = uint64(xR.Impl.Dev.Ptr())
			ptrs.InPtrs[1] = uint64(yR.Impl.Dev.Ptr())
			ptrs.OutPtrs[0] = uint64(o.Impl.Dev.Ptr())
			if serr := igpu.LaunchElemVM(fwd, &ptrs, uint64(n)); serr != nil {
				return nil, serr
			}
			return o, nil
		},
		func(g, _ *gotorch.Tensor[float32]) ([]*gotorch.Tensor[float32], error) {
			gR, gerr := stage(g, "Binary g")
			if gerr != nil {
				return nil, gerr
			}
			dx, derr := newResident(n, xR.Impl.Sizes...)
			if derr != nil {
				return nil, derr
			}
			dy, dyerr := newResident(yR.Impl.Numel, yR.Impl.Sizes...)
			if dyerr != nil {
				return nil, dyerr
			}
			if lerr := launchBinary2Out(bwd, gR.Impl.Dev, xR.Impl.Dev, yR.Impl.Dev, dx.Impl.Dev, dy.Impl.Dev, n); lerr != nil {
				return nil, lerr
			}
			return []*gotorch.Tensor[float32]{dx, dy}, nil
		})
	if err != nil {
		return nil, true, err
	}
	return out, true, nil
}

// binaryBwdProg 同形二元 backward 程序（per-op 解析式；mul/div/max/min
// 读双方元素，add/sub 仅 g）。
func binaryBwdProg(name string) (*igpu.Program, error) {
	var bwd *igpu.Program
	switch name {
	case "add":
		// dx=dy=g（双输出直传；bcast0 路径经 2-out 程序统一取梯度）
		bwd = bwdProg(func(b *igpu.Builder) {
			g, _ := b.LoadInput(0)
			_, _ = b.LoadInput(1)
			_, _ = b.LoadInput(2)
			b.SetOutputDType(1, igpu.DTF32)
			b.Store(0, g)
			b.Store(1, g)
		})
	case "mul":
		bwd = bwdProg(func(b *igpu.Builder) {
			g, _ := b.LoadInput(0)
			xs, _ := b.LoadInput(1)
			ys, _ := b.LoadInput(2)
			dx, _ := b.Emit(igpu.OpMul, g, ys)
			dy, _ := b.Emit(igpu.OpMul, g, xs)
			b.SetOutputDType(1, igpu.DTF32)
			b.Store(0, dx)
			b.Store(1, dy)
		})
	case "sub":
		bwd = bwdProg(func(b *igpu.Builder) {
			g, _ := b.LoadInput(0)
			neg, _ := b.Emit(igpu.OpNeg, g)
			b.Store(0, g)
			b.Store(1, neg)
		})
	case "div":
		bwd = bwdProg(func(b *igpu.Builder) {
			g, _ := b.LoadInput(0)
			xs, _ := b.LoadInput(1)
			ys, _ := b.LoadInput(2)
			ys2, _ := b.Emit(igpu.OpMul, ys, ys)
			q, _ := b.Emit(igpu.OpDiv, xs, ys2)
			dx, _ := b.Emit(igpu.OpDiv, g, ys)
			dy, _ := b.Emit(igpu.OpNeg, q)
			dy2, _ := b.Emit(igpu.OpMul, g, dy)
			b.SetOutputDType(1, igpu.DTF32)
			b.Store(0, dx)
			b.Store(1, dy2)
		})
	case "max", "min":
		// torch maximum/minimum backward（宿主探针钉）：胜侧全量、tie
		// 两侧各 g/2
		isMax := name == "max"
		bwd = bwdProg(func(b *igpu.Builder) {
			g, _ := b.LoadInput(0)
			xs, _ := b.LoadInput(1)
			ys, _ := b.LoadInput(2)
			zero := must(b, 0)
			half := must(b, 0.5)
			gh, _ := b.Emit(igpu.OpMul, g, half)
			b.SetOutputDType(1, igpu.DTF32)
			var winA, winB uint8
			if isMax {
				winA, _ = b.Emit(igpu.OpGt, xs, ys)
				winB, _ = b.Emit(igpu.OpGt, ys, xs)
			} else {
				winA, _ = b.Emit(igpu.OpLt, xs, ys)
				winB, _ = b.Emit(igpu.OpLt, ys, xs)
			}
			eq, _ := b.Emit(igpu.OpEq, xs, ys)
			tieA, _ := b.EmitTernary(igpu.OpWhere, eq, gh, zero)
			tieB, _ := b.EmitTernary(igpu.OpWhere, eq, gh, zero)
			dx, _ := b.EmitTernary(igpu.OpWhere, winA, g, tieA)
			dy, _ := b.EmitTernary(igpu.OpWhere, winB, g, tieB)
			b.Store(0, dx)
			b.Store(1, dy)
		})
	default:
		return nil, fmt.Errorf("%w: gpu binary %q backward", ErrUnsupported, name)
	}
	return bwd, nil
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
	if gotorch.TraceOnPkg(gotorch.AreaHook) {
		fmt.Fprintf(os.Stderr, "TRACE softmax in0=%s shape=%v strides=%v\n", tagDev(x), x.Impl.Sizes, x.Impl.Strides)
	}
	if x.Impl.Dev == nil {
		return nil, false, nil
	}
	xs := x.Impl.Sizes
	// 任意秩：rows=前面积乘，n=末维（MHA 的 (B·H, L, L) 等）
	if !x.Impl.Contig || len(xs) < 1 {
		return nil, true, fmt.Errorf("%w: gpu Softmax needs contiguous (last-dim), got %v", ErrUnsupported, xs)
	}
	// Offset>0 的自然 strides 视图（narrow batch 段）物化：内核裸读
	// Dev.Ptr() 拿错整段（parity sweep softmax narrow_b 钉；Relu 同款）。
	xR, err := stage(x, "Softmax x view")
	if err != nil {
		return nil, true, err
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
			t1, s, err := softmaxPrep(xR.Impl.Dev, m, n)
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

// dispatchScalarXSub 标量 x − 张量 y（RsubS 形态）：fwd x−y（ModeScalar
// x 槽）；bwd dx=Σg（标量 FullReduce）、dy=−g。
func dispatchScalarXSub(x, y *gotorch.Tensor[float32]) (*gotorch.Tensor[float32], bool, error) {
	xR, err := stage(x, "sub scalar x")
	if err != nil {
		return nil, true, err
	}
	yR, err := stage(y, "sub scalar y")
	if err != nil {
		return nil, true, err
	}
	n := y.Impl.Numel
	b := igpu.NewBuilder(igpu.DomainF32, igpu.DTF32)
	b.SetInput(0, igpu.DTF32, igpu.ModeScalar, 0, 0)
	b.SetInput(1, igpu.DTF32, igpu.ModeFull, 0, 0)
	a, _ := b.LoadInput(0)
	yv, _ := b.LoadInput(1)
	rr, _ := b.Emit(igpu.OpSub, a, yv)
	if err := b.Store(0, rr); err != nil {
		return nil, true, err
	}
	prog, perr := b.Program()
	if perr != nil {
		return nil, true, perr
	}
	out, err := gotorch.Record("gpu.Binary:scalarXSub", []*gotorch.Tensor[float32]{x, y},
		func() (*gotorch.Tensor[float32], error) {
			o, serr := newResident(n, y.Impl.Sizes...)
			if serr != nil {
				return nil, serr
			}
			var ptrs igpu.Ptrs
			ptrs.InPtrs[0] = uint64(xR.Impl.Dev.Ptr())
			ptrs.InPtrs[1] = uint64(yR.Impl.Dev.Ptr())
			ptrs.OutPtrs[0] = uint64(o.Impl.Dev.Ptr())
			if serr := igpu.LaunchElemVM(prog, &ptrs, uint64(n)); serr != nil {
				return nil, serr
			}
			return o, nil
		},
		func(g, _ *gotorch.Tensor[float32]) ([]*gotorch.Tensor[float32], error) {
			gR, gerr := stage(g, "scalarXSub g")
			if gerr != nil {
				return nil, gerr
			}
			// dx = Σg（标量驻留）
			dx, derr := newResident(1, 1)
			if derr != nil {
				return nil, derr
			}
			if kerr := igpu.FullReduceF32(gR.Impl.Dev.Ptr(), dx.Impl.Dev.Ptr(), uint64(n), igpu.ReduceSum); kerr != nil {
				return nil, kerr
			}
			// dy = −g
			dy, derr := newResident(n, y.Impl.Sizes...)
			if derr != nil {
				return nil, derr
			}
			if kerr := launchUnary(unaryProgram(igpu.OpNeg), gR.Impl.Dev, dy.Impl.Dev, n); kerr != nil {
				return nil, kerr
			}
			return []*gotorch.Tensor[float32]{dx, dy}, nil
		})
	if err != nil {
		return nil, true, err
	}
	return out, true, nil
}

// scalarProg / scalarBwdProg: static per-op programs with a ModeScalar
// y slot (y broadcasts over every output element).
// scalarYOps 是 scalar/mod/bcast0 拦截路径的程序表实际覆盖的二元算子名
// （scalarProg/modProg 仅 add/sub/mul/div，bcast0Prog 另含 max）。表外
// 名（min、pow…）不得走这些拦截——程序会以未初始化 opcode 出图。
var scalarYOps = map[string]bool{"add": true, "sub": true, "mul": true, "div": true}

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

// scalarDyProg 标量广播 dy 的逐元素项（dy = Σv 全量归约前的 v）：
// add +g / sub −g / mul g·x / div −g·x/y²。
func scalarDyProg(name string) *igpu.Program {
	b := igpu.NewBuilder(igpu.DomainF32, igpu.DTF32)
	b.SetInput(0, igpu.DTF32, igpu.ModeFull, 0, 0)   // g
	b.SetInput(1, igpu.DTF32, igpu.ModeScalar, 0, 0) // y
	b.SetInput(2, igpu.DTF32, igpu.ModeFull, 0, 0)   // x
	g, _ := b.LoadInput(0)
	yv, _ := b.LoadInput(1)
	xv, _ := b.LoadInput(2)
	var r uint8
	switch name {
	case "add":
		r = g
	case "sub":
		r, _ = b.Emit(igpu.OpNeg, g)
	case "mul":
		r, _ = b.Emit(igpu.OpMul, g, xv)
	case "div":
		yy, _ := b.Emit(igpu.OpMul, yv, yv)
		q, _ := b.Emit(igpu.OpDiv, xv, yy)
		nq, _ := b.Emit(igpu.OpNeg, q)
		r, _ = b.Emit(igpu.OpMul, g, nq)
	default:
		r = g
	}
	b.Store(0, r)
	p, _ := b.Program()
	return p
}

// bcast0Prog: x <op> y[i % blk] — y 的首维广播块重复（[1,C,A] 对 [B,C,A]），
// 参数 = y 的 numel（块大小）。
func bcast0Prog(name string, blk int) *igpu.Program {
	b := igpu.NewBuilder(igpu.DomainF32, igpu.DTF32)
	b.SetInput(0, igpu.DTF32, igpu.ModeFull, 0, 0)
	b.SetInput(1, igpu.DTF32, igpu.ModeMod, uint32(blk), 0)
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
	case "max":
		r, _ = b.Emit(igpu.OpMax, a, yv)
	}
	b.Store(0, r)
	p, _ := b.Program()
	return p
}

// bcast0ModProg x 是广播侧的变体：out[i] = x[i%blk] op y[i]——In0 绑定
// ModeMod 广播侧、In1 全形，sub/div 保持语义操作数序（x−y 而非 y−x）。
func bcast0ModProg(name string, blk int) *igpu.Program {
	b := igpu.NewBuilder(igpu.DomainF32, igpu.DTF32)
	b.SetInput(0, igpu.DTF32, igpu.ModeMod, uint32(blk), 0)
	b.SetInput(1, igpu.DTF32, igpu.ModeFull, 0, 0)
	xv, _ := b.LoadInput(0)
	a, _ := b.LoadInput(1)
	var r uint8
	switch name {
	case "mul":
		r, _ = b.Emit(igpu.OpMul, xv, a)
	case "div":
		r, _ = b.Emit(igpu.OpDiv, xv, a)
	case "add":
		r, _ = b.Emit(igpu.OpAdd, xv, a)
	case "sub":
		r, _ = b.Emit(igpu.OpSub, xv, a)
	case "max":
		r, _ = b.Emit(igpu.OpMax, xv, a)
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
