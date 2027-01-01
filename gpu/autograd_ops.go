package gpu

import (
	"fmt"

	"github.com/aixfoundry/gotorch"
	igpu "github.com/aixfoundry/gotorch/internal/gpu"
)

// GPU autograd 算子：输入输出均设备驻留，经 gotorch.Record 建图，
// 反向闭包跑 GPU 内核——autograd 引擎零改动接入。v1 覆盖 MLP 训练
// 面 MM/BiasAdd/Relu/MSELoss；更多算子按此模式扩。

// MM 计算驻留张量的 C(m,n) = A(m,k)·B(k,n)（2D 连续）。
// 反向：dA = g·B^T，dB = A^T·g（同 TrainMLP32 的 GEMM trans 组合）。
func MM(a, b *gotorch.Tensor[float32]) (*gotorch.Tensor[float32], error) {
	if err := resident(a, "MM a"); err != nil {
		return nil, err
	}
	if err := resident(b, "MM b"); err != nil {
		return nil, err
	}
	as, bs := a.Impl.Sizes, b.Impl.Sizes
	if len(as) != 2 || len(bs) != 2 || as[1] != bs[0] {
		return nil, fmt.Errorf("%w: MM needs 2D (m,k)·(k,n), got %v·%v", ErrUnsupported, as, bs)
	}
	m, k, n := as[0], as[1], bs[1]
	return gotorch.Record("gpu.MM", []*gotorch.Tensor[float32]{a, b},
		func() (*gotorch.Tensor[float32], error) {
			out, err := newResident(m*n, m, n)
			if err != nil {
				return nil, err
			}
			if err := igemm(a.Impl.Dev.Ptr(), b.Impl.Dev.Ptr(), out.Impl.Dev.Ptr(), m, n, k, false, false); err != nil {
				return nil, err
			}
			return out, nil
		},
		func(g, _ *gotorch.Tensor[float32]) ([]*gotorch.Tensor[float32], error) {
			gR, err := stage(g, "MM grad")
			if err != nil {
				return nil, err
			}
			ga, err := newResident(m*k, m, k)
			if err != nil {
				return nil, err
			}
			// dA = g·B^T：(m,n)·(n,k)，B 取 transB
			if err := igemm(gR.Impl.Dev.Ptr(), b.Impl.Dev.Ptr(), ga.Impl.Dev.Ptr(), m, k, n, false, true); err != nil {
				return nil, err
			}
			gb, err := newResident(k*n, k, n)
			if err != nil {
				return nil, err
			}
			// dB = A^T·g：(k,m)·(m,n)，A 取 transA
			if err := igemm(a.Impl.Dev.Ptr(), gR.Impl.Dev.Ptr(), gb.Impl.Dev.Ptr(), k, n, m, true, false); err != nil {
				return nil, err
			}
			return []*gotorch.Tensor[float32]{ga, gb}, nil
		})
}

// BiasAdd 列广播偏置加：out(m,n) = x(m,n) + b(n)。
// 反向：dx = g 直通；db = g 跨行求和（ColReduce）。
func BiasAdd(x, b *gotorch.Tensor[float32]) (*gotorch.Tensor[float32], error) {
	if err := resident(x, "BiasAdd x"); err != nil {
		return nil, err
	}
	if err := resident(b, "BiasAdd b"); err != nil {
		return nil, err
	}
	xs := x.Impl.Sizes
	if len(xs) != 2 || len(b.Impl.Sizes) != 1 || xs[1] != b.Impl.Sizes[0] {
		return nil, fmt.Errorf("%w: BiasAdd needs (m,n)+(n), got %v+%v", ErrUnsupported, xs, b.Impl.Sizes)
	}
	m, n := xs[0], xs[1]
	prog := biasAddProgram(n)
	return gotorch.Record("gpu.BiasAdd", []*gotorch.Tensor[float32]{x, b},
		func() (*gotorch.Tensor[float32], error) {
			out, err := newResident(m*n, m, n)
			if err != nil {
				return nil, err
			}
			if err := launchBinary(prog, x.Impl.Dev, b.Impl.Dev, out.Impl.Dev, m*n); err != nil {
				return nil, err
			}
			return out, nil
		},
		func(g, _ *gotorch.Tensor[float32]) ([]*gotorch.Tensor[float32], error) {
			// dx = g（广播加对 x 的梯度逐元素原样）；db 列归约
			gR, err := stage(g, "BiasAdd grad")
			if err != nil {
				return nil, err
			}
			db, err := newResident(n, n)
			if err != nil {
				return nil, err
			}
			if err := igpu.ColReduceF32(gR.Impl.Dev.Ptr(), db.Impl.Dev.Ptr(), uint64(m), uint64(n), igpu.ReduceSum); err != nil {
				return nil, err
			}
			return []*gotorch.Tensor[float32]{g, db}, nil
		})
}

// Relu 逐元素 ReLU。反向用 z（前向输入）符号掩码，避免额外保存输出。
func Relu(x *gotorch.Tensor[float32]) (*gotorch.Tensor[float32], error) {
	if err := resident(x, "Relu x"); err != nil {
		return nil, err
	}
	// Offset≠0/strided 视图（narrow/chunk 段）物化：内核从 Dev.Ptr() 裸读
	// 物理区，驻留视图直读拿错整段（parity sweep unary narrow_b 钉；
	// dispatchUnary 同款守卫）。
	xR, err := stage(x, "Relu x view")
	if err != nil {
		return nil, err
	}
	// 逐元素 op 与秩无关；连续性由 stage 物化保证。
	n := x.Impl.Numel
	prog := unaryProgram(igpu.OpRelu)
	bwd := reluBwdProgram()
	return gotorch.Record("gpu.Relu", []*gotorch.Tensor[float32]{x},
		func() (*gotorch.Tensor[float32], error) {
			out, err := newResident(n, x.Impl.Sizes...)
			if err != nil {
				return nil, err
			}
			if err := launchUnary(prog, xR.Impl.Dev, out.Impl.Dev, n); err != nil {
				return nil, err
			}
			return out, nil
		},
		func(g, _ *gotorch.Tensor[float32]) ([]*gotorch.Tensor[float32], error) {
			gR, err := stage(g, "Relu grad")
			if err != nil {
				return nil, err
			}
			dx, err := newResident(n, x.Impl.Sizes...)
			if err != nil {
				return nil, err
			}
			if err := launchReluBwd(bwd, gR.Impl.Dev, xR.Impl.Dev, dx.Impl.Dev, n); err != nil {
				return nil, err
			}
			return []*gotorch.Tensor[float32]{dx}, nil
		})
}

// MSELoss 计算 mean((yhat-y)²)，返回驻留标量。
// 反向：dY = 2·s/(m·n)·(yhat-y)（融合程序，s 为 seed 标量、宿主读取）。
func MSELoss(yhat, y *gotorch.Tensor[float32]) (*gotorch.Tensor[float32], error) {
	if err := resident(yhat, "MSELoss yhat"); err != nil {
		return nil, err
	}
	// target 侧允许宿主数据（train.Fit 每 step 的 y batch 自动 H2D）
	yR, err := stage(y, "MSELoss y")
	if err != nil {
		return nil, err
	}
	if yhat.Impl.Numel != y.Impl.Numel {
		return nil, fmt.Errorf("%w: MSELoss numel %v vs %v", ErrUnsupported, yhat.Impl.Numel, y.Impl.Numel)
	}
	n := yhat.Impl.Numel
	progLoss := mseLossProgram(1 / float32(n))
	return gotorch.Record("gpu.MSELoss", []*gotorch.Tensor[float32]{yhat, y},
		func() (*gotorch.Tensor[float32], error) {
			dsq, err := newResident(n, n)
			if err != nil {
				return nil, err
			}
			loss, err := newResident(1, 1)
			if err != nil {
				dsq.Impl.Dev.Free()
				return nil, err
			}
			// 双输入单输出程序：launchBinary 填满两个输入槽
			// （launchUnary 只填槽 0，槽 1 空指针 → 700）
			if err := launchBinary(progLoss, yhat.Impl.Dev, yR.Impl.Dev, dsq.Impl.Dev, n); err != nil {
				return nil, err
			}
			if err := igpu.FullReduceF32(dsq.Impl.Dev.Ptr(), loss.Impl.Dev.Ptr(), uint64(n), igpu.ReduceSum); err != nil {
				return nil, err
			}
			dsq.Impl.Dev.Free()
			return loss, nil
		},
		func(g, _ *gotorch.Tensor[float32]) ([]*gotorch.Tensor[float32], error) {
			// seed 标量在宿主（引擎 Backward(nil) 产 Ones）；scale 融入程序常量
			seed := g.Impl.Data[g.Impl.Offset] // Backward(nil) 的宿主 seed
			p := mseDyProgram(2 * seed / float32(n))
			dy, err := newResident(n, yhat.Impl.Sizes...)
			if err != nil {
				return nil, err
			}
			if err := launchBinary(p, yhat.Impl.Dev, yR.Impl.Dev, dy.Impl.Dev, n); err != nil {
				return nil, err
			}
			return []*gotorch.Tensor[float32]{dy, nil}, nil
		})
}

// SGDStep 对全部叶子参数做一次 fused SGD（单 launch，≤24 参数）并清零
// Grad 引用（语义同 ZeroGrad：跨 step 不累计）。参数须已 Backward 过。
func SGDStep(lr float32, params ...*gotorch.Tensor[float32]) error {
	if len(params) == 0 || len(params) > igpu.ElemVMMultiMaxItems {
		return fmt.Errorf("%w: SGDStep needs 1-%d params", ErrUnsupported, igpu.ElemVMMultiMaxItems)
	}
	prog := sgdProgram(lr, 0, 1)
	pairs := make([][2]*igpu.Buffer, 0, len(params))
	for i, p := range params {
		if err := resident(p, fmt.Sprintf("param %d", i)); err != nil {
			return err
		}
		g := p.Impl.Grad
		if g == nil || g.Impl.Dev == nil {
			return fmt.Errorf("%w: param %d has no resident grad (Backward first)", ErrUnsupported, i)
		}
		pairs = append(pairs, [2]*igpu.Buffer{p.Impl.Dev, g.Impl.Dev})
	}
	if err := launchSGDMulti(prog, pairs...); err != nil {
		return err
	}
	// set_to_none：就地清 Grad（torch 对齐）。图训练链的常驻梯度槽
	// 由 TrainGraph.SyncGrads 在每步 Step 前重挂（清 nil 后 Optimizer
	// 跳过无梯度参数——图链调用方须在 opt.Step 前调 SyncGrads）。
	for _, p := range params {
		p.Impl.Grad = nil
	}
	return nil
}

// newResident 分配 n 元素的连续驻留张量。
func newResident(n int, shape ...int) (*gotorch.Tensor[float32], error) {
	if len(shape) == 0 {
		shape = []int{n}
	}
	impl := &gotorch.TensorImpl[float32]{}
	if err := impl.SetSizesAndStrides(shape, nil); err != nil {
		return nil, err
	}
	b, err := igpu.NewBuffer(uint64(n) * 4)
	if err != nil {
		return nil, err
	}
	impl.Dev = b
	return &gotorch.Tensor[float32]{Impl: impl}, nil
}

// AddIntoF32 dst += src 的 GPU 内核直写（ElemVM Add，dst 作输入0与输出
// ——零新分配的流式累加，Backward 引擎 notReady 合并专用）。
func AddIntoF32(dst, src *gotorch.Tensor[float32]) error {
	if dst.Impl.Dev == nil || src.Impl.Dev == nil {
		return ErrUnsupported
	}
	// dst 写按【缓冲基址全量连续】假设（ElemVM ModeFull 从 Ptr() 起）：
	// 视图（Offset≠0/非连续）会写错位污染父缓冲——视图/非连续返回
	// 错误（调用方门关闭回落 Add-sum）。
	if dst.Impl.Offset != 0 || !dst.Impl.Contig || !src.Impl.Contig {
		return ErrUnsupported
	}
	acc := igpu.NewBuilder(igpu.DomainF32, igpu.DTF32)
	acc.SetInput(0, igpu.DTF32, igpu.ModeFull, 0, 0)
	acc.SetInput(1, igpu.DTF32, igpu.ModeFull, 0, 0)
	r0, _ := acc.LoadInput(0)
	r1, _ := acc.LoadInput(1)
	rr, _ := acc.Emit(igpu.OpAdd, r0, r1)
	acc.Store(0, rr)
	prog, err := acc.Program()
	if err != nil {
		return err
	}
	var ptrs igpu.Ptrs
	ptrs.InPtrs[0] = uint64(dst.Impl.Dev.Ptr())
	ptrs.InPtrs[1] = uint64(src.Impl.Dev.Ptr())
	ptrs.OutPtrs[0] = uint64(dst.Impl.Dev.Ptr())
	return igpu.LaunchElemVM(prog, &ptrs, uint64(dst.Impl.Numel))
}
