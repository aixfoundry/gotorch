package gpu

import (
	"fmt"
	"math"

	"github.com/aixfoundry/gotorch"
	igpu "github.com/aixfoundry/gotorch/internal/gpu"
)

// 批量/高维 MM：rank≥3（含转置视图）× 2D 广播或同秩批量。
// 约束：末维 stride=1、批量步长均匀（strides[0]，连续或简单 permute）；
// 每矩阵末两维构成行主或转置布局。反向 per-batch GEMM（b 广播时 dB 跨
// 批累加），转置视图梯度以转置视图回传（同 2D 路径）。

// mmMat 布局描述：每批一个 (rows, cols) 矩阵，物理 stride。
type mmMat struct {
	t             *gotorch.Tensor[float32]
	rows, cols    int
	batchStride   int // 批间元素步长
	rowStride     int // 矩阵行步长（物理）
	transposed    bool
	physicalCount int // 物理 (batch 部分) 元素数（梯度分配用）
}

// classifyMat 校验张量可作为 (batch, rows, cols) 矩阵序列。
func classifyMat(t *gotorch.Tensor[float32], batch, rows, cols int, what string) (*mmMat, error) {
	st := t.Impl.Strides
	if t.Impl.Offset != 0 {
		return nil, fmt.Errorf("%w: %s: non-zero offset", ErrUnsupported, what)
	}
	r := len(st)
	if st[r-1] != 1 {
		return nil, fmt.Errorf("%w: %s: last dim not contiguous", ErrUnsupported, what)
	}
	physRows, physCols := rows, cols
	rowStride := st[r-2]
	transposed := rowStride == 1 && st[r-1] == rows
	if transposed {
		physRows, physCols = cols, rows
		rowStride = st[r-1]
	} else if rowStride != cols {
		return nil, fmt.Errorf("%w: %s: unsupported matrix strides %v for %dx%d", ErrUnsupported, what, st, rows, cols)
	}
	phys := rows * cols
	if transposed {
		phys = physRows * physCols
	}
	// 批维 stride：batch 个矩阵由前 r-2 维的乘积构成，逐批指针推进
	// ib*batchStride 只对「前导维均匀切分矩阵块」合法。判据（torch
	// broadcast stride 语义）：从倒数第三维向左，每维 stride 须等于
	// 已累计块元素数乘同一外部因子 f（f=1 连续；f>1 外层转置视图整体
	// 缩放，如 (b0,b1)·Transpose(0,1)）。尺寸 1 维 stride 是垃圾值
	// （[1,84,4,16]→5376），跳过。典型合法：连续 [B,m,k]（批 stride
	// mk）、permute 批维 [4,2,N,h]（批 stride Nh）、批维 1 广播。
	// 不满足的布局显式拒绝——按错误 stride 迭代读穿缓冲
	// （ILLEGAL_ADDRESS 污染 context）或静默错值（v12/v13 注意力
	// [4,2,N,h] 单取 st[0] 的教训）。
	batchStride := 0
	{
		// 期望 stride 序列：末矩阵块元素数 phys，向左每维 ×dim；
		// 允许整体乘一个公共因子 f（外层转置视图会缩放全部 stride，
		// 如 contiguous (b0,b1) Transpose(0,1) → strides [f·b1·m·k, f·m·k,…]）。
		stride := phys
		var factor int = -1
		ok := true
		for d := r - 3; d >= 0; d-- {
			if t.Impl.Sizes[d] == 1 {
				continue
			}
			s := t.Impl.Strides[d]
			if s%stride != 0 {
				ok = false
				break
			}
			f := s / stride
			if factor == -1 {
				factor = f
			} else if f != factor {
				ok = false
				break
			}
			stride *= t.Impl.Sizes[d]
		}
		if !ok {
			return nil, fmt.Errorf("%w: %s: non-uniform batch dims %v/%v (batch %d needs uniform leading strides)",
				ErrUnsupported, what, t.Impl.Sizes, t.Impl.Strides, batch)
		}
		if factor == -1 {
			factor = 1
		}
		batchStride = phys * factor
	}
	if batchStride*batch > strideMax(t) {
		return nil, fmt.Errorf("%w: %s: batch span %d exceeds storage %d", ErrUnsupported, what, batchStride*batch, strideMax(t))
	}
	return &mmMat{
		t: t, rows: rows, cols: cols,
		batchStride:   batchStride,
		rowStride:     rowStride,
		transposed:    transposed,
		physicalCount: batch * phys,
	}, nil
}

// dispatchMMBatched 处理 dispatchMM 的 rank≥3 情形（b 2D 广播或同秩批量）。
func dispatchMMBatched(a, b *gotorch.Tensor[float32]) (*gotorch.Tensor[float32], bool, error) {
	as, bs := a.Impl.Sizes, b.Impl.Sizes
	// a 2D 连续 × b 批量（a 广播）：C_b = A·B_b
	if len(as) == 2 && len(bs) >= 3 && a.Impl.Contig && a.Impl.Strides[1] == 1 && len(bs) == 3 {
		if out, handled, err := dispatchMMaBroadcast(a, b); handled {
			return out, handled, err
		}
	}
	if len(as) < 3 {
		return nil, false, nil
	}
	// 先物化再判布局：permuted 输入（Q·Kᵀ 等）stage 后 contiguize 安全
	// 收集，不再早退拒收（裸 classify 在错误布局上是 ILLEGAL_ADDRESS）
	aR, err := stage(a, "MM a")
	if err != nil {
		return nil, true, err
	}
	if aR.Impl.Strides[len(as)-1] != 1 {
		aC, cerr := contiguizeMat(aR, a.Impl.Numel/(as[len(as)-2]*as[len(as)-1]), as[len(as)-2], as[len(as)-1])
		if cerr != nil {
			return nil, true, cerr
		}
		aR = aC
	}
	// a 批维 1 × b 批量（torch matmul 广播）：a 单矩阵逐批复用。
	// 形状门放行 as 批维全 1 的情形；batch 取 b 的批元素数。
	aBcast := len(as) == len(bs) && len(bs) >= 3 && allOnes(as[:len(as)-2]) &&
		!sameShape(as[:len(as)-2], bs[:len(bs)-2])
	if !(len(bs) == 2 || aBcast ||
		(len(bs) == len(as) && sameShape(as[:len(as)-2], bs[:len(bs)-2]))) {
		return nil, false, nil
	}
	k, n := as[len(as)-1], bs[len(bs)-1]
	am := as[len(as)-2]
	if len(bs) == 2 && bs[0] != k {
		return nil, true, fmt.Errorf("%w: gpu MM k mismatch %v·%v", ErrUnsupported, as, bs)
	}
	if len(bs) >= 3 && bs[len(bs)-2] != k {
		return nil, true, fmt.Errorf("%w: gpu MM k mismatch %v·%v", ErrUnsupported, as, bs)
	}
	batch := a.Impl.Numel / (am * k)
	if aBcast && len(bs) >= 3 {
		batch = b.Impl.Numel / (bs[len(bs)-2] * n)
	}
	bR, err := stage(b, "MM b")
	if err != nil {
		return nil, true, err
	}
	aBatch := batch // a 自身批元素数（aBcast 时 =1）
	if aBcast {
		aBatch = 1
	}
	ma, err := classifyMat(aR, aBatch, am, k, "MM a")
	if err != nil {
		// 行收集连续化（strided 视图 → 连续驻留副本）
		aC, cerr := contiguizeMat(aR, aBatch, am, k)
		if cerr != nil {
			return nil, true, cerr
		}
		ma, err = classifyMat(aC, aBatch, am, k, "MM a'")
		if err != nil {
			return nil, true, err
		}
	}
	var mb *mmMat
	if len(bs) >= 3 {
		if mb, err = classifyMat(bR, batch, k, n, "MM b"); err != nil {
			bC, cerr := contiguizeMat(bR, batch, k, n)
			if cerr != nil {
				return nil, true, cerr
			}
			if mb, err = classifyMat(bC, batch, k, n, "MM b'"); err != nil {
				return nil, true, err
			}
		}
	}
	// 输出形状：a 前导（广播时取 b 前导）+ (am, n)
	outLead := as[:len(as)-2]
	if aBcast {
		outLead = bs[:len(bs)-2]
	}
	outShape := append(append([]int(nil), outLead...), am, n)
	outShapeFlat := batch * am * n

	// b 2D 布局分类：行主 / (k,n) T 视图（物理 (n,k)，transB）/ 物化
	tB := false
	if len(bs) == 2 {
		if bR.Impl.Offset != 0 || bR.Impl.Strides[1] != 1 {
			bC, cerr := contiguizeMat2D(bR, k, n)
			if cerr != nil {
				return nil, true, cerr
			}
			bR = bC
		} else if bR.Impl.Strides[0] == 1 && bs[0] == k && bR.Impl.Strides[1] == n && n != 1 && bR.Impl.Strides[0] != n {
			// (k,n) T 视图 of (n,k) 物理（对称维时以 stride 语义判定）
			tB = true
		}
	}
	fwd := func() (*gotorch.Tensor[float32], error) {
		out, err := newResident(outShapeFlat, outShape...)
		if err != nil {
			return nil, err
		}
		op := ma
		// strided-batch 快路径：两操作数均批量且布局均匀（batchStride
		// 可直接作 GEMM 批步长）——单次 cuBLAS strided-batch 消 launch×batch。
		// b 2D 广播同样适用（strideB=0：B 单矩阵全批复用）；non-uniform
		// 布局 / a 广播仍走逐批循环。
		if !aBcast && batch > 1 && batch <= math.MaxInt32 &&
			int64(op.batchStride) <= math.MaxInt64 &&
			(mb == nil || int64(mb.batchStride) <= math.MaxInt64) {
			strideB := int64(0)
			bp := bR.Impl.Dev.Ptr()
			if mb != nil {
				strideB = int64(mb.batchStride)
				bp = mb.t.Impl.Dev.Ptr()
			}
			tb := tB || (mb != nil && mb.transposed)
			if err := igpu.GemmStridedBatchedF32(
				op.t.Impl.Dev.Ptr(), bp, out.Impl.Dev.Ptr(),
				int32(am), int32(n), int32(k), ma.transposed, tb,
				int64(op.batchStride), strideB, int64(am*n),
				int32(batch)); err != nil {
				return nil, fmt.Errorf("gpu MM strided-batch fwd (m=%d,n=%d,k=%d,batch=%d): %w", am, n, k, batch, err)
			}
			return out, nil
		}
		for ib := 0; ib < batch; ib++ {
			aOff := ib * op.batchStride * 4
			if aBcast {
				aOff = 0 // a 批维 1 广播：单矩阵逐批复用
			}
			ap := op.t.Impl.Dev.Ptr() + igpu.DevicePtr(aOff)
			var bp igpu.DevicePtr
			if mb != nil {
				bp = mb.t.Impl.Dev.Ptr() + igpu.DevicePtr(ib*mb.batchStride*4)
			} else {
				bp = bR.Impl.Dev.Ptr()
			}
			if err := igemm(ap, bp, out.Impl.Dev.Ptr()+igpu.DevicePtr(ib*am*n*4), am, n, k, ma.transposed, mb != nil && mb.transposed || (mb == nil && tB)); err != nil {
				return nil, fmt.Errorf("gpu MM fwd batch %d/%d (m=%d,n=%d,k=%d,bstride=%d,astr=%v,aoff=%d,abytes=%d): %w", ib, batch, am, n, k, ma.batchStride, a.Impl.Strides, a.Impl.Offset, ma.t.Impl.Dev.Bytes(), err)
			}
		}
		return out, nil
	}
	bwd := func(g, _ *gotorch.Tensor[float32]) ([]*gotorch.Tensor[float32], error) {
		gR, err := stage(g, "MM grad")
		if err != nil {
			return nil, err
		}
		// 上游可传广播塌缩梯度（torch 语义允许），扁平指针推进按连续
		// numel 计——形状不同但 numel 不符的梯度显式拒绝（防读穿缓冲）
		if gR.Impl.Numel != batch*am*n {
			return nil, fmt.Errorf("%w: gpu MM grad %v numel %d, want %d", ErrUnsupported, g.Impl.Sizes, gR.Impl.Numel, batch*am*n)
		}
		// ga = g·opB(B)（b 广播 → 同 B 全批；a 批维 1 广播 → 逐批计算后
		// 跨批累加回 a 的单矩阵）
		var gaAcc *gotorch.Tensor[float32]
		if aBcast {
			gaAcc, err = newResident(a.Impl.Numel, a.Impl.Sizes...)
			if err != nil {
				return nil, err
			}
			if err := igpu.Memset8(gaAcc.Impl.Dev.Ptr(), 0, uint64(gaAcc.Impl.Numel)*4); err != nil {
				return nil, err
			}
		}
		// 梯度形状跟随操作数形状（宿主 sumShapeG 语义，含前导 1 批维）：
		// 扁平 [batch,am,k] 会让下游节点形状校验失败（真实训练链）
		var ga *gotorch.Tensor[float32]
		if !aBcast {
			ga, err = newResident(a.Impl.Numel, a.Impl.Sizes...)
			if err != nil {
				return nil, err
			}
		}
		op := ma
		// ga strided-batch 快路径：g 布局均匀（batch·am·n 连续）且非 a
		// 广播时单次 cuBLAS（b 2D 广播 strideB=0；b 批量 strideB 批步长）。
		if !aBcast && batch > 1 && batch <= math.MaxInt32 &&
			int64(op.batchStride) <= math.MaxInt64 &&
			(mb == nil || int64(mb.batchStride) <= math.MaxInt64) {
			strideB := int64(0)
			bp := bR.Impl.Dev.Ptr()
			if mb != nil {
				strideB = int64(mb.batchStride)
				bp = mb.t.Impl.Dev.Ptr()
			}
			// dA_b = g_b·opB：B 转置视图时物理直接乘（transB=false），
			// 连续 B 需转置（transB=true）——与下方逐批 igemmAcc 同映射。
			tb := (mb == nil && tB) || (mb != nil && mb.transposed)
			if err := igpu.GemmStridedBatchedF32(
				gR.Impl.Dev.Ptr(), bp, ga.Impl.Dev.Ptr(),
				int32(am), int32(k), int32(n), false, !tb,
				int64(am*n), strideB, int64(op.batchStride),
				int32(batch)); err != nil {
				return nil, fmt.Errorf("gpu MM strided-batch bwd ga (m=%d,n=%d,k=%d,batch=%d): %w", am, k, n, batch, err)
			}
		} else {
			for ib := 0; ib < batch; ib++ {
				gp := gR.Impl.Dev.Ptr() + igpu.DevicePtr(ib*am*n*4)
				var bp igpu.DevicePtr
				if mb != nil {
					bp = mb.t.Impl.Dev.Ptr() + igpu.DevicePtr(ib*mb.batchStride*4)
				} else {
					bp = bR.Impl.Dev.Ptr()
				}
				beta := float32(0)
				if aBcast && ib > 0 {
					beta = 1 // a 批维 1 广播：跨批累加回单矩阵
				}
				var apOut igpu.DevicePtr
				if aBcast {
					apOut = gaAcc.Impl.Dev.Ptr()
				} else {
					apOut = ga.Impl.Dev.Ptr() + igpu.DevicePtr(ib*op.batchStride*4)
				}
				// dA_b = g_b·opB：B 转置视图时物理直接乘，否则 transB
				if err := igemmAcc(gp, bp, apOut, am, k, n, false, !(mb != nil && mb.transposed) && !(mb == nil && tB), beta); err != nil {
					return nil, err
				}
			}
		}
		if aBcast {
			ga = gaAcc
		}
		// gb：b 广播 → Σ A_bᵀ·g_b；(k,n)；b 批量 → per-batch
		var gb *gotorch.Tensor[float32]
		if mb == nil {
			gb, err = newResident(k*n, k, n)
			if err != nil {
				return nil, err
			}
			// dB strided-batch 快路径：dB = Σ_b A_bᵀ·g_b 拆为「逐批
			// A_bᵀ·g_b 写 [batch,k,n] + 跨批列归约」两步设备侧完成（单
			// cuBLAS + 单归约内核，消 launch×batch；aBcast 时 strideA=0
			// 复用单矩阵）。归约求和与逐批 β 累加的差异仅浮点加法顺序
			//（梯度侧，parity 容差内）。batch==1 退逐批（同一次 GEMM）。
			if batch > 1 && batch <= math.MaxInt32 &&
				int64(op.batchStride) <= math.MaxInt64 {
				gbs, gerr := newResident(batch*k*n, batch, k, n)
				if gerr != nil {
					return nil, gerr
				}
				strideA := int64(op.batchStride)
				if aBcast {
					strideA = 0
				}
				if err := igpu.GemmStridedBatchedF32(
					op.t.Impl.Dev.Ptr(), gR.Impl.Dev.Ptr(), gbs.Impl.Dev.Ptr(),
					int32(k), int32(n), int32(am), !ma.transposed, false,
					strideA, int64(am*n), int64(k*n), int32(batch)); err != nil {
					return nil, fmt.Errorf("gpu MM strided-batch bwd gb (k=%d,n=%d,am=%d,batch=%d): %w", k, n, am, batch, err)
				}
				if err := igpu.ColReduceF32(gbs.Impl.Dev.Ptr(), gb.Impl.Dev.Ptr(), uint64(batch), uint64(k*n), igpu.ReduceSum); err != nil {
					return nil, err
				}
				if ferr := gbs.Impl.Dev.Free(); ferr != nil {
					return nil, ferr
				}
			} else {
				for ib := 0; ib < batch; ib++ {
					gp := gR.Impl.Dev.Ptr() + igpu.DevicePtr(ib*am*n*4)
					aOff := ib * op.batchStride * 4
					if aBcast {
						aOff = 0 // a 广播：单矩阵参与每批
					}
					ap := op.t.Impl.Dev.Ptr() + igpu.DevicePtr(aOff)
					beta := float32(0)
					if ib > 0 {
						beta = 1
					}
					// dB = Σ Aᵀ·g_b：C(k,n) = A(k,am)ᵀ·g(am,n)——transA 取
					// ma 物理布局的反（连续 A 需 transA；T 布局直读）
					//（fce842d 同族；109 bcast 探针钉）。
					if err := igemmAcc(ap, gp, gb.Impl.Dev.Ptr(), k, n, am, !ma.transposed, false, beta); err != nil {
						return nil, err
					}
				}
			}
		} else if mb.transposed {
			// b 转置视图：物理 (batch,n,k)，dB_phys = gᵀ·A，回传转置视图
			dw, err := newResident(batch*n*k, batch, n, k)
			if err != nil {
				return nil, err
			}
			for ib := 0; ib < batch; ib++ {
				gp := gR.Impl.Dev.Ptr() + igpu.DevicePtr(ib*am*n*4)
				ap := op.t.Impl.Dev.Ptr() + igpu.DevicePtr(ib*op.batchStride*4)
				if err := igemm(gp, ap, dw.Impl.Dev.Ptr()+igpu.DevicePtr(ib*n*k*4), n, k, am, true, false); err != nil {
					return nil, err
				}
			}
			if err := dw.Impl.SetSizesAndStrides(bs, append(append([]int(nil), b.Impl.Strides[:len(bs)-2]...), 1, k)); err != nil {
				return nil, err
			}
			gb = dw
		} else {
			gb, err = newResident(b.Impl.Numel, b.Impl.Sizes...)
			if err != nil {
				return nil, err
			}
			for ib := 0; ib < batch; ib++ {
				gp := gR.Impl.Dev.Ptr() + igpu.DevicePtr(ib*am*n*4)
				aOff := ib * op.batchStride * 4
				if aBcast {
					aOff = 0
				}
				ap := op.t.Impl.Dev.Ptr() + igpu.DevicePtr(aOff)
				if err := igemm(ap, gp, gb.Impl.Dev.Ptr()+igpu.DevicePtr(ib*k*n*4), k, n, am, true, false); err != nil {
					return nil, err
				}
			}
		}
		return []*gotorch.Tensor[float32]{ga, gb}, nil
	}
	// 记录输入用原 a/b（保图边——staged/contiguized 克隆不携 GradFn，
	// 断链后 backward no grad_fn；parity sweep bmm 视图钉）。内核闭包
	// 已捕获 aR/bR 物化副本。
	out, err := gotorch.Record("gpu.MatMul", []*gotorch.Tensor[float32]{a, b},
		func() (*gotorch.Tensor[float32], error) { return fwd() },
		func(g, _ *gotorch.Tensor[float32]) ([]*gotorch.Tensor[float32], error) { return bwd(g, nil) })
	if err != nil {
		return nil, true, err
	}
	return out, true, nil
}

// contiguizeMat strided (batch,rows,cols) 矩阵视图 → 连续驻留副本
// （逐行 D2D 收集）。
func contiguizeMat(t *gotorch.Tensor[float32], batch, rows, cols int) (*gotorch.Tensor[float32], error) {
	st := t.Impl.Strides
	r := len(st)
	if st[r-1] != 1 {
		// 全 strided 视图兜底：物理区 D2H → 逻辑重排 → H2D
		return contiguizeViaHost(t, batch, rows, cols)
	}
	rowStride := st[r-2]
	batchStride := st[0]
	out, err := newResident(batch*rows*cols, batch, rows, cols)
	if err != nil {
		return nil, err
	}
	for ib := 0; ib < batch; ib++ {
		for ir := 0; ir < rows; ir++ {
			src := t.Impl.Dev.Ptr() + igpu.DevicePtr((ib*batchStride+ir*rowStride)*4)
			dst := out.Impl.Dev.Ptr() + igpu.DevicePtr(((ib*rows+ir)*cols)*4)
			if err := igpu.D2D(dst, src, uint64(cols)*4); err != nil {
				return nil, err
			}
		}
	}
	return out, nil
}

// gatherContig 通用 strided 视图 → 连续行主物化（设备侧 gather 内核，
// 替代宿主 round-trip：消 PCIe 往返且 CUDA Graph 捕获窗合法——D2H 守卫
// 会拒绝宿主中转）。
func gatherContig(t *gotorch.Tensor[float32], shape ...int) (*gotorch.Tensor[float32], error) {
	if t.Impl.Numel > 1<<31 || len(t.Impl.Sizes) > 8 {
		return nil, fmt.Errorf("%w: gather contig numel/rank out of kernel range", ErrUnsupported)
	}
	sizes := make([]int64, len(t.Impl.Sizes))
	strides := make([]int64, len(t.Impl.Strides))
	for i := range sizes {
		sizes[i] = int64(t.Impl.Sizes[i])
		strides[i] = int64(t.Impl.Strides[i])
	}
	b, err := igpu.NewBuffer(uint64(t.Impl.Numel) * 4)
	if err != nil {
		return nil, err
	}
	if err := igpu.StridedGatherF32(t.Impl.Dev.Ptr()+igpu.DevicePtr(t.Impl.Offset*4), b.Ptr(), 0, sizes, strides, int64(t.Impl.Numel)); err != nil {
		b.Free()
		return nil, err
	}
	out := &gotorch.TensorImpl[float32]{Dev: b}
	if err := out.SetSizesAndStrides(shape, nil); err != nil {
		b.Free()
		return nil, err
	}
	return &gotorch.Tensor[float32]{Impl: out}, nil
}

// contiguizeViaHost → gatherContig：全 strided 视图连续化（原宿主中转
// 路径已被设备侧 gather 内核取代）。
func contiguizeViaHost(t *gotorch.Tensor[float32], batch, rows, cols int) (*gotorch.Tensor[float32], error) {
	return gatherContig(t, batch, rows, cols)
}

// igemmAcc β 累加 GEMM（C += A·B）。
func igemmAcc(a, b, c igpu.DevicePtr, m, n, k int, transA, transB bool, beta float32) error {
	return igpu.GemmF32(a, b, c, int32(m), int32(n), int32(k), transA, transB, 1, beta)
}

func sameShape(x, y []int) bool {
	if len(x) != len(y) {
		return false
	}
	for i := range x {
		if x[i] != y[i] {
			return false
		}
	}
	return true
}

// dispatchMMaBroadcast A(m,k) 连续 × B(b,k,n)：C_b=A·B_b。
// 反向：dA = Σ_b g_b·B_bᵀ（跨批累加）；dB_b = Aᵀ·g_b。
func dispatchMMaBroadcast(a, b *gotorch.Tensor[float32]) (*gotorch.Tensor[float32], bool, error) {
	as, bs := a.Impl.Sizes, b.Impl.Sizes
	m, k := as[0], as[1]
	if bs[1] != k {
		return nil, true, fmt.Errorf("%w: gpu MM k mismatch %v·%v", ErrUnsupported, as, bs)
	}
	n, batch := bs[2], bs[0]
	bR, err := stage(b, "MM b")
	if err != nil {
		return nil, true, err
	}
	mb, err := classifyMat(bR, batch, k, n, "MM b")
	if err != nil {
		bC, cerr := contiguizeMat(bR, batch, k, n)
		if cerr != nil {
			return nil, true, cerr
		}
		if mb, err = classifyMat(bC, batch, k, n, "MM b'"); err != nil {
			return nil, true, err
		}
	}
	out, err := gotorch.Record("gpu.MatMul", []*gotorch.Tensor[float32]{a, b},
		func() (*gotorch.Tensor[float32], error) {
			o, err := newResident(batch*m*n, batch, m, n)
			if err != nil {
				return nil, err
			}
			for ib := 0; ib < batch; ib++ {
				bp := mb.t.Impl.Dev.Ptr() + igpu.DevicePtr(ib*mb.batchStride*4)
				if err := igemm(a.Impl.Dev.Ptr(), bp, o.Impl.Dev.Ptr()+igpu.DevicePtr(ib*m*n*4), m, n, k, false, mb.transposed); err != nil {
					return nil, err
				}
			}
			return o, nil
		},
		func(g, _ *gotorch.Tensor[float32]) ([]*gotorch.Tensor[float32], error) {
			gR, err := stage(g, "MM grad")
			if err != nil {
				return nil, err
			}
			if gR.Impl.Numel != batch*m*n {
				return nil, fmt.Errorf("%w: gpu MM grad %v numel %d, want %d", ErrUnsupported, g.Impl.Sizes, gR.Impl.Numel, batch*m*n)
			}
			// dA = Σ_b g_b·opB(B_b)
			ga, err := newResident(m*k, m, k)
			if err != nil {
				return nil, err
			}
			for ib := 0; ib < batch; ib++ {
				gp := gR.Impl.Dev.Ptr() + igpu.DevicePtr(ib*m*n*4)
				bp := mb.t.Impl.Dev.Ptr() + igpu.DevicePtr(ib*mb.batchStride*4)
				beta := float32(0)
				if ib > 0 {
					beta = 1
				}
				if err := igemmAcc(gp, bp, ga.Impl.Dev.Ptr(), m, k, n, false, !mb.transposed, beta); err != nil {
					return nil, err
				}
			}
			// dB_b = Aᵀ·g_b
			var gb *gotorch.Tensor[float32]
			if mb.transposed {
				dw, err := newResident(batch*n*k, batch, n, k)
				if err != nil {
					return nil, err
				}
				for ib := 0; ib < batch; ib++ {
					gp := gR.Impl.Dev.Ptr() + igpu.DevicePtr(ib*m*n*4)
					if err := igemm(gp, a.Impl.Dev.Ptr(), dw.Impl.Dev.Ptr()+igpu.DevicePtr(ib*n*k*4), n, k, m, true, false); err != nil {
						return nil, err
					}
				}
				if err := dw.Impl.SetSizesAndStrides(bs, append(append([]int(nil), b.Impl.Strides[:1]...), 1, k)); err != nil {
					return nil, err
				}
				gb = dw
			} else {
				gb, err = newResident(b.Impl.Numel, b.Impl.Sizes...)
				if err != nil {
					return nil, err
				}
				for ib := 0; ib < batch; ib++ {
					gp := gR.Impl.Dev.Ptr() + igpu.DevicePtr(ib*m*n*4)
					if err := igemm(a.Impl.Dev.Ptr(), gp, gb.Impl.Dev.Ptr()+igpu.DevicePtr(ib*k*n*4), k, n, m, true, false); err != nil {
						return nil, err
					}
				}
			}
			return []*gotorch.Tensor[float32]{ga, gb}, nil
		})
	if err != nil {
		return nil, true, err
	}
	return out, true, nil
}

// contiguizeMat2D 2D offset/strided 视图 → 连续驻留副本（设备侧 gather
// 内核；原宿主中转不可入捕获图且逐 iter PCIe 往返）。
func contiguizeMat2D(t *gotorch.Tensor[float32], rows, cols int) (*gotorch.Tensor[float32], error) {
	st := t.Impl.Strides
	if st[len(st)-1] == 1 && st[len(st)-2] == cols && t.Impl.Offset == 0 {
		return t, nil
	}
	return gatherContig(t, rows, cols)
}

// allOnes 批维全 1（torch 广播批维判定）。
func allOnes(dims []int) bool {
	for _, d := range dims {
		if d != 1 {
			return false
		}
	}
	return true
}

// strideMax 返回驻留缓冲可容纳的元素数（批迭代越界守卫用）。
func strideMax(t *gotorch.Tensor[float32]) int {
	return int(t.Impl.Dev.Bytes() / 4)
}
