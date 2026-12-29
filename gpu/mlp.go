package gpu

import (
	"fmt"
	"math"
	"math/rand"

	"github.com/aixfoundry/gotorch"
	igpu "github.com/aixfoundry/gotorch/internal/gpu"
)

// TrainMLP32 是设备驻留的 GPU 训练预演：2 层 MLP（ReLU 隐层）全批 SGD 拟合
// 均方误差。权重/激活/梯度显存跨 step 常驻，反向全部由已对拍的内核组合
// （GEMM trans + ElemVM 字节码 + 跨行归约）完成——train.Fit 设备驻留集成
// 的内核级验证。
type MLPResult struct {
	W1, B1, W2, B2 []float32 // 训练后参数（row-major，W1 (in,h) B1 (h) W2 (h,out) B2 (out)）
	FinalLoss      float32
	InitialLoss    float32
}

// TrainMLP32 在 GPU 上训练 steps 步，返回训练后参数与损失。
// x: m×in, y: m×out，均 row-major。

// TrainMLPAuto 是 TrainMLP32 的 autograd 版：同一 MLP/初始化/超参，
// 前向经 gotorch.Record 建图（GPU autograd 算子），Backward 由引擎
// 调度反向闭包（GPU 内核），参数更新走 SGDStep（fused 单 launch）。
// 这是 Tensor 设备驻留 + autograd 接入的端到端验证。
func TrainMLPAuto(x, y []float32, m, inDim, hidden, outDim, steps int, lr float32, seed int64) (*MLPResult, error) {
	if m <= 0 || inDim <= 0 || hidden <= 0 || outDim <= 0 {
		return nil, fmt.Errorf("gpu: TrainMLPAuto invalid dims m=%d in=%d h=%d out=%d", m, inDim, hidden, outDim)
	}
	if len(x) != m*inDim || len(y) != m*outDim {
		return nil, fmt.Errorf("gpu: TrainMLPAuto data size mismatch: x %d want %d, y %d want %d",
			len(x), m*inDim, len(y), m*outDim)
	}
	if err := igpu.Init(); err != nil {
		return nil, err
	}
	// 与 TrainMLP32 相同的初始化（同 seed 同分布），结果可对拍
	rng := rand.New(rand.NewSource(seed))
	heStd := func(fanIn int) float32 { return float32(math.Sqrt(2 / float64(fanIn))) }
	randSlice := func(n int, std float32) []float32 {
		s := make([]float32, n)
		for i := range s {
			s[i] = float32(rng.NormFloat64()) * std
		}
		return s
	}
	w1, err := NewLeafParam(randSlice(inDim*hidden, heStd(inDim)), inDim, hidden)
	if err != nil {
		return nil, err
	}
	w2, err := NewLeafParam(randSlice(hidden*outDim, heStd(hidden)), hidden, outDim)
	if err != nil {
		return nil, err
	}
	b1, err := NewLeafParam(make([]float32, hidden), hidden)
	if err != nil {
		return nil, err
	}
	b2, err := NewLeafParam(make([]float32, outDim), outDim)
	if err != nil {
		return nil, err
	}
	xt, err := gotorch.New(x, m, inDim)
	if err != nil {
		return nil, err
	}
	yt, err := gotorch.New(y, m, outDim)
	if err != nil {
		return nil, err
	}
	xr, err := Resident(xt)
	if err != nil {
		return nil, err
	}
	yr, err := Resident(yt)
	if err != nil {
		return nil, err
	}

	var initial, final float32
	for step := 0; step <= steps; step++ {
		z1, err := MM(xr, w1)
		if err != nil {
			return nil, err
		}
		z1b, err := BiasAdd(z1, b1)
		if err != nil {
			return nil, err
		}
		h, err := Relu(z1b)
		if err != nil {
			return nil, err
		}
		yhat, err := MM(h, w2)
		if err != nil {
			return nil, err
		}
		yhatb, err := BiasAdd(yhat, b2)
		if err != nil {
			return nil, err
		}
		loss, err := MSELoss(yhatb, yr)
		if err != nil {
			return nil, err
		}
		lv, err := Fetch(loss)
		if err != nil {
			return nil, err
		}
		// MSELoss 已返回均值
		l := lv.Impl.Data[0]
		if step == 0 {
			initial = l
		}
		if step == steps {
			final = l
			break
		}
		if err := loss.Backward(nil); err != nil {
			return nil, err
		}
		if err := SGDStep(lr, w1, b1, w2, b2); err != nil {
			return nil, err
		}
	}
	// 参数拷回宿主
	res := &MLPResult{FinalLoss: final, InitialLoss: initial}
	fw1, err := Fetch(w1)
	if err != nil {
		return nil, err
	}
	res.W1 = fw1.Impl.Data
	fw2, err := Fetch(w2)
	if err != nil {
		return nil, err
	}
	res.W2 = fw2.Impl.Data
	fb1, err := Fetch(b1)
	if err != nil {
		return nil, err
	}
	res.B1 = fb1.Impl.Data
	fb2, err := Fetch(b2)
	if err != nil {
		return nil, err
	}
	res.B2 = fb2.Impl.Data
	return res, nil
}

// TrainMLP32 在 GPU 上训练 steps 步，返回训练后参数与损失。
// x: m×in, y: m×out，均 row-major。
func TrainMLP32(x, y []float32, m, inDim, hidden, outDim, steps int, lr float32, seed int64) (*MLPResult, error) {
	if len(x) != m*inDim || len(y) != m*outDim {
		return nil, fmt.Errorf("gpu: TrainMLP32 data size mismatch: x %d want %d, y %d want %d",
			len(x), m*inDim, len(y), m*outDim)
	}
	if err := igpu.Init(); err != nil {
		return nil, err
	}
	rng := rand.New(rand.NewSource(seed))
	heStd := func(fanIn int) float32 { return float32(math.Sqrt(2 / float64(fanIn))) }
	randSlice := func(n int, std float32) []float32 {
		s := make([]float32, n)
		for i := range s {
			s[i] = float32(rng.NormFloat64()) * std
		}
		return s
	}
	w1 := randSlice(inDim*hidden, heStd(inDim))
	w2 := randSlice(hidden*outDim, heStd(hidden))
	b1 := make([]float32, hidden)
	b2 := make([]float32, outDim)

	buf := func(n int) (*igpu.Buffer, error) { return igpu.NewBuffer(uint64(n) * 4) }
	// 常驻显存
	xb, err := buf(len(x))
	if err != nil {
		return nil, err
	}
	yb, err := buf(len(y))
	if err != nil {
		return nil, err
	}
	w1b, err := buf(len(w1))
	if err != nil {
		return nil, err
	}
	b1b, err := buf(len(b1))
	if err != nil {
		return nil, err
	}
	w2b, err := buf(len(w2))
	if err != nil {
		return nil, err
	}
	b2b, err := buf(len(b2))
	if err != nil {
		return nil, err
	}
	hb, err := buf(m * hidden)
	if err != nil {
		return nil, err
	}
	z1b, err := buf(m * hidden)
	if err != nil {
		return nil, err
	}
	yhatb, err := buf(m * outDim)
	if err != nil {
		return nil, err
	}
	dyb, err := buf(m * outDim)
	if err != nil {
		return nil, err
	}
	dhb, err := buf(m * hidden)
	if err != nil {
		return nil, err
	}
	dz1b, err := buf(m * hidden)
	if err != nil {
		return nil, err
	}
	diffsqb, err := buf(m * outDim)
	if err != nil {
		return nil, err
	}
	lossb, err := buf(4)
	if err != nil {
		return nil, err
	}
	grads := map[string]*igpu.Buffer{}
	for name, n := range map[string]int{"w1": len(w1), "b1": len(b1), "w2": len(w2), "b2": len(b2)} {
		g, err := buf(n)
		if err != nil {
			return nil, err
		}
		grads[name] = g
	}
	// 上传初值
	if err := xb.Write(igpu.F32Bytes(x)); err != nil {
		return nil, err
	}
	if err := yb.Write(igpu.F32Bytes(y)); err != nil {
		return nil, err
	}
	if err := w1b.Write(igpu.F32Bytes(w1)); err != nil {
		return nil, err
	}
	if err := b1b.Write(igpu.F32Bytes(b1)); err != nil {
		return nil, err
	}
	if err := w2b.Write(igpu.F32Bytes(w2)); err != nil {
		return nil, err
	}
	if err := b2b.Write(igpu.F32Bytes(b2)); err != nil {
		return nil, err
	}

	defer func() {
		for _, b := range []*igpu.Buffer{xb, yb, w1b, b1b, w2b, b2b, hb, z1b, yhatb, dyb, dhb, dz1b, diffsqb, lossb} {
			b.Free()
		}
		for _, g := range grads {
			g.Free()
		}
	}()

	// 复用字节码程序（b1/b2 行长不同，各需一个 bias-add 程序）
	progBiasAdd1 := biasAddProgram(hidden)
	progBiasAdd2 := biasAddProgram(outDim)
	progRelu := unaryProgram(igpu.OpRelu)
	progReluBwd := reluBwdProgram()
	progMSE := mseGradProgram(2 / float32(m*outDim))
	progSGD := sgdProgram(lr, 0, 1)

	readF32 := func(b *igpu.Buffer, n int) ([]float32, error) {
		out := make([]float32, n)
		if err := b.Read(igpu.F32Bytes(out)); err != nil {
			return nil, err
		}
		return out, nil
	}

	var initial, final float32
	for step := 0; step <= steps; step++ {
		// 前向
		if err := igemm(xb.Ptr(), w1b.Ptr(), z1b.Ptr(), m, hidden, inDim, false, false); err != nil {
			return nil, err
		}
		if err := launchBinary(progBiasAdd1, z1b, b1b, z1b, m*hidden); err != nil {
			return nil, err
		}
		if err := launchUnary(progRelu, z1b, hb, m*hidden); err != nil {
			return nil, err
		}
		if err := igemm(hb.Ptr(), w2b.Ptr(), yhatb.Ptr(), m, outDim, hidden, false, false); err != nil {
			return nil, err
		}
		if err := launchBinary(progBiasAdd2, yhatb, b2b, yhatb, m*outDim); err != nil {
			return nil, err
		}
		// 损失 + dY（融合程序：out0=diffSq, out1=dY）
		if err := launchMSE(progMSE, yhatb, yb, dyb, diffsqb, m*outDim); err != nil {
			return nil, err
		}
		if err := igpu.FullReduceF32(diffsqb.Ptr(), lossb.Ptr(), uint64(m*outDim), igpu.ReduceSum); err != nil {
			return nil, err
		}
		lossv := make([]float32, 1)
		if err := lossb.Read(igpu.F32Bytes(lossv)); err != nil {
			return nil, err
		}
		if step == 0 {
			initial = lossv[0] / float32(m*outDim)
		}
		if step == steps {
			final = lossv[0] / float32(m*outDim)
			break
		}
		// 反向
		if err := igemm(hb.Ptr(), dyb.Ptr(), grads["w2"].Ptr(), hidden, outDim, m, true, false); err != nil {
			return nil, err // dW2^T = H^T·dY：(h,m)·(m,out)——直接产出 (hidden,out)
			// 布局与 W2 一致；若按 dW2=(out,h) 算再逐元素减会应用转置梯度
		}
		if err := igpu.ColReduceF32(dyb.Ptr(), grads["b2"].Ptr(), uint64(m), uint64(outDim), igpu.ReduceSum); err != nil {
			return nil, err
		}
		if err := igemm(dyb.Ptr(), w2b.Ptr(), dhb.Ptr(), m, hidden, outDim, false, true); err != nil {
			return nil, err // dH = dY·W2^T
		}
		if err := launchReluBwd(progReluBwd, dhb, z1b, dz1b, m*hidden); err != nil {
			return nil, err
		}
		if err := igemm(xb.Ptr(), dz1b.Ptr(), grads["w1"].Ptr(), inDim, hidden, m, true, false); err != nil {
			return nil, err // dW1 = X^T·dZ1：(in,m)·(m,h)
		}
		if err := igpu.ColReduceF32(dz1b.Ptr(), grads["b1"].Ptr(), uint64(m), uint64(hidden), igpu.ReduceSum); err != nil {
			return nil, err
		}
		// SGD：全部参数一次 fused launch
		if err := launchSGDMulti(progSGD,
			[2]*igpu.Buffer{w1b, grads["w1"]}, [2]*igpu.Buffer{b1b, grads["b1"]},
			[2]*igpu.Buffer{w2b, grads["w2"]}, [2]*igpu.Buffer{b2b, grads["b2"]}); err != nil {
			return nil, err
		}
	}

	w1r, err := readF32(w1b, len(w1))
	if err != nil {
		return nil, err
	}
	b1r, err := readF32(b1b, len(b1))
	if err != nil {
		return nil, err
	}
	w2r, err := readF32(w2b, len(w2))
	if err != nil {
		return nil, err
	}
	b2r, err := readF32(b2b, len(b2))
	if err != nil {
		return nil, err
	}
	return &MLPResult{W1: w1r, B1: b1r, W2: w2r, B2: b2r, FinalLoss: final, InitialLoss: initial}, nil
}

// igemm 是 GemmF32 的形参直通别名（可读性：训练循环里只关心谁乘谁）。
func igemm(a, b, c igpu.DevicePtr, m, n, k int, transA, transB bool) error {
	return igpu.GemmF32(a, b, c, int32(m), int32(n), int32(k), transA, transB, 1, 0)
}

// ---- 复用字节码程序 ----

func biasAddProgram(rowLen int) *igpu.Program {
	b := igpu.NewBuilder(igpu.DomainF32, igpu.DTF32)
	b.SetInput(0, igpu.DTF32, igpu.ModeFull, 0, 0)
	b.SetInput(1, igpu.DTF32, igpu.ModeMod, uint32(rowLen), 0) // bias 列广播：idx = i%rowLen
	rx, _ := b.LoadInput(0)
	rb, _ := b.LoadInput(1)
	rr, _ := b.Emit(igpu.OpAdd, rx, rb)
	b.Store(0, rr)
	p, _ := b.Program()
	return p
}

// sameShapeOpProgram 同形双输入单输出程序：out[i] = in0[i] op in1[i]。
func sameShapeOpProgram(op uint8) *igpu.Program {
	bd := igpu.NewBuilder(igpu.DomainF32, igpu.DTF32)
	bd.SetInput(0, igpu.DTF32, igpu.ModeFull, 0, 0)
	bd.SetInput(1, igpu.DTF32, igpu.ModeFull, 0, 0)
	ra, _ := bd.LoadInput(0)
	rb, _ := bd.LoadInput(1)
	rr, _ := bd.Emit(op, ra, rb)
	bd.Store(0, rr)
	p, _ := bd.Program()
	return p
}

// gradHostValues 梯度的逻辑序宿主取值（宿主原样；驻留 D2H）。
func gradHostValues(g *gotorch.Tensor[float32]) ([]float32, error) {
	if g.Impl.Dev == nil {
		return g.Impl.Data[g.Impl.Offset : g.Impl.Offset+g.Impl.Numel], nil
	}
	f, err := Fetch(g)
	if err != nil {
		return nil, err
	}
	return f.Impl.Data[f.Impl.Offset : f.Impl.Offset+f.Impl.Numel], nil
}

func unaryProgram(op uint8) *igpu.Program {
	b := igpu.NewBuilder(igpu.DomainF32, igpu.DTF32)
	b.SetInput(0, igpu.DTF32, igpu.ModeFull, 0, 0)
	rx, _ := b.LoadInput(0)
	rr, _ := b.Emit(op, rx)
	b.Store(0, rr)
	p, _ := b.Program()
	return p
}

func reluBwdProgram() *igpu.Program {
	b := igpu.NewBuilder(igpu.DomainF32, igpu.DTF32)
	b.SetInput(0, igpu.DTF32, igpu.ModeFull, 0, 0) // dH
	b.SetInput(1, igpu.DTF32, igpu.ModeFull, 0, 0) // Z1
	rdh, _ := b.LoadInput(0)
	rz, _ := b.LoadInput(1)
	r0, _ := b.LoadConstF32(0)
	rmask, _ := b.Emit(igpu.OpGt, rz, r0)
	rr, _ := b.Emit(igpu.OpMul, rdh, rmask)
	b.Store(0, rr)
	p, _ := b.Program()
	return p
}

func mseGradProgram(scale float32) *igpu.Program {
	b := igpu.NewBuilder(igpu.DomainF32, igpu.DTF32)
	b.SetInput(0, igpu.DTF32, igpu.ModeFull, 0, 0) // yhat
	b.SetInput(1, igpu.DTF32, igpu.ModeFull, 0, 0) // y
	b.SetOutputDType(1, igpu.DTF32)
	r0, _ := b.LoadInput(0)
	r1, _ := b.LoadInput(1)
	rd, _ := b.Emit(igpu.OpSub, r0, r1) // yhat - y
	rc, _ := b.LoadConstF32(scale)
	rdy, _ := b.Emit(igpu.OpMul, rd, rc)
	b.Store(1, rdy) // out1: dY
	rsq, _ := b.Emit(igpu.OpMul, rd, rd)
	b.Store(0, rsq) // out0: diffSq
	p, _ := b.Program()
	return p
}

// mseLossProgram 单输出（mean((x-y)²)）：MSELoss 前向用，逐元素乘 invN
// 后全量和即均值；不写 dY 槽。
func mseLossProgram(invN float32) *igpu.Program {
	b := igpu.NewBuilder(igpu.DomainF32, igpu.DTF32)
	b.SetInput(0, igpu.DTF32, igpu.ModeFull, 0, 0)
	b.SetInput(1, igpu.DTF32, igpu.ModeFull, 0, 0)
	r0, _ := b.LoadInput(0)
	r1, _ := b.LoadInput(1)
	rd, _ := b.Emit(igpu.OpSub, r0, r1)
	rsq, _ := b.Emit(igpu.OpMul, rd, rd)
	rc, _ := b.LoadConstF32(invN)
	rm, _ := b.Emit(igpu.OpMul, rsq, rc)
	b.Store(0, rm)
	p, _ := b.Program()
	return p
}

// mseDyProgram 单输出（seed 缩放的 dY）：MSELoss 反向用。
func mseDyProgram(scale float32) *igpu.Program {
	b := igpu.NewBuilder(igpu.DomainF32, igpu.DTF32)
	b.SetInput(0, igpu.DTF32, igpu.ModeFull, 0, 0)
	b.SetInput(1, igpu.DTF32, igpu.ModeFull, 0, 0)
	r0, _ := b.LoadInput(0)
	r1, _ := b.LoadInput(1)
	rd, _ := b.Emit(igpu.OpSub, r0, r1)
	rc, _ := b.LoadConstF32(scale)
	rdy, _ := b.Emit(igpu.OpMul, rd, rc)
	b.Store(0, rdy)
	p, _ := b.Program()
	return p
}

func sgdProgram(lr, wd, gs float32) *igpu.Program {
	b := igpu.NewBuilder(igpu.DomainF32, igpu.DTF32)
	b.SetInput(0, igpu.DTF32, igpu.ModeFull, 0, 0)
	b.SetInput(1, igpu.DTF32, igpu.ModeFull, 0, 0)
	rw, _ := b.LoadInput(0)
	rg, _ := b.LoadInput(1)
	rl, _ := b.LoadConstF32(lr)
	d := rg
	if gs != 1 { // clip_grad_norm_ 的 .grad 预缩放
		cgs, _ := b.LoadConstF32(gs)
		d, _ = b.Emit(igpu.OpMul, rg, cgs)
	}
	if wd != 0 { // d = g + wd·p（torch sgd.py:350）
		cwd, _ := b.LoadConstF32(wd)
		wp, _ := b.Emit(igpu.OpMul, rw, cwd)
		d, _ = b.Emit(igpu.OpAdd, d, wp)
	}
	rgl, _ := b.Emit(igpu.OpMul, d, rl)
	rr, _ := b.Emit(igpu.OpSub, rw, rgl)
	b.Store(0, rr)
	p, _ := b.Program()
	return p
}

// ---- 单程序启动封装（输入/输出缓冲直通）----

func launchBinary(prog *igpu.Program, a, b, out *igpu.Buffer, n int) error {
	var ptrs igpu.Ptrs
	ptrs.InPtrs[0] = uint64(a.Ptr())
	ptrs.InPtrs[1] = uint64(b.Ptr())
	ptrs.OutPtrs[0] = uint64(out.Ptr())
	return igpu.LaunchElemVM(prog, &ptrs, uint64(n))
}

func launchUnary(prog *igpu.Program, a, out *igpu.Buffer, n int) error {
	// 仅限单输入程序：槽 1 指针不填（Program 读槽 1 即空指针 700）。
	// 双输入单输出程序走 launchBinary。
	var ptrs igpu.Ptrs
	ptrs.InPtrs[0] = uint64(a.Ptr())
	ptrs.OutPtrs[0] = uint64(out.Ptr())
	return igpu.LaunchElemVM(prog, &ptrs, uint64(n))
}

func launchSGD(prog *igpu.Program, w, g *igpu.Buffer) error {
	var ptrs igpu.Ptrs
	ptrs.InPtrs[0] = uint64(w.Ptr())
	ptrs.InPtrs[1] = uint64(g.Ptr())
	ptrs.OutPtrs[0] = uint64(w.Ptr())
	return igpu.LaunchElemVM(prog, &ptrs, uint64(w.Bytes()/4))
}

// launchSGDMulti 用 fused_multi_tensor_vm 一次 launch 更新 ≤24 组 (参数, 梯度)。
// 槽 0=参数、槽 1=梯度均为变量槽（随 item 变化）；输出原地写参数。
func launchSGDMulti(prog *igpu.Program, pairs ...[2]*igpu.Buffer) error {
	if len(pairs) > igpu.ElemVMMultiMaxItems {
		return fmt.Errorf("sgd multi: %d pairs > max %d", len(pairs), igpu.ElemVMMultiMaxItems)
	}
	var batch igpu.MultiBatch
	batch.NumItems = uint32(len(pairs))
	batch.VarSlotMap[0], batch.VarSlotMap[1] = 0, 1
	for slot := 2; slot < igpu.ElemVMMaxInputs; slot++ {
		batch.VarSlotMap[slot] = igpu.ElemVMSharedSlotMark
	}
	for i, p := range pairs {
		batch.Items[i].InPtrs[0] = uint64(p[0].Ptr())
		batch.Items[i].InPtrs[1] = uint64(p[1].Ptr())
		batch.Items[i].OutPtrs[0] = uint64(p[0].Ptr())
		batch.Items[i].N = uint32(p[0].Bytes() / 4)
	}
	return igpu.LaunchElemVMMulti(prog, &batch)
}

func launchReluBwd(prog *igpu.Program, dh, z1, out *igpu.Buffer, n int) error {
	var ptrs igpu.Ptrs
	ptrs.InPtrs[0] = uint64(dh.Ptr())
	ptrs.InPtrs[1] = uint64(z1.Ptr())
	ptrs.OutPtrs[0] = uint64(out.Ptr())
	return igpu.LaunchElemVM(prog, &ptrs, uint64(n))
}

func launchMSE(prog *igpu.Program, yhat, y, dy, diffsq *igpu.Buffer, n int) error {
	var ptrs igpu.Ptrs
	ptrs.InPtrs[0] = uint64(yhat.Ptr())
	ptrs.InPtrs[1] = uint64(y.Ptr())
	ptrs.OutPtrs[0] = uint64(diffsq.Ptr())
	if dy != nil {
		ptrs.OutPtrs[1] = uint64(dy.Ptr())
	}
	return igpu.LaunchElemVM(prog, &ptrs, uint64(n))
}
