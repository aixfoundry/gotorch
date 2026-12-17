package gotorch

// fastpath.go: 快路径协商契约（fast-path negotiation contract）——本仓库所有
// 「尝试 → 拒绝 → 回退」链共同遵守的规范。已知链（调用点即协商点，顺序由
// 调用方写死）：MatMul matmulND 的 mmParallel→mmFast→mmLoop（matmul.go）；
// BinaryOp AddTo/SubTo/MulTo/DivTo 的 binParallel→binaryOpFast→binaryOp
// （ops.go），并行 wrapper 内层再协商 binFastRange→binScalarRange
// （parallel.go）；opsfast_simd/opsfast_nosimd 双构建按 GOEXPERIMENT 静态
// 分档（simd 档拒绝即标量核）；nn/conv 的 colAxpyF32 simd 专用内核
// （nn/conv_axpy_simd.go，经 axpyT 分派）；fused 尝试 addReluFastRange→
// Add+Relu 复合（本文件，首个 fused 协商试点）。SDPA 目前只有数学复合路径
// （attention_sdpa.go），无 fused 内核、无协商点——出现 fused 内核时按本契
// 约接入。
//
// gomlx 的 FusedOpCaller 用 ErrNotImplemented 哨兵 + 容差回退；本仓库与之
// 两点本质差异，见条文 4/6。
//
// 契约条文：
//
//  1. 尝试形态：快路径函数一律返回 (结果, bool)（内核级 range 变体是
//     (ok bool)，写调用方持有的 dst）。false = 本档拒绝该调用，调用方按固
//     定优先级落下一档。bool 判定必须廉价：只查元数据（shape/strides/
//     dtype/构建标签/并行阈值），不得触碰或写数据。
//
//  2. 拒绝必须干净：返回 false 前不得有任何可观察副作用——不部分写入输出、
//     不改全局状态；分配也算副作用，拒绝判定（含 dtype 门）必须先于一切
//     分配（binPrepare 先例：不合格在分配前返回）。
//
//  3. 接受必须完整：返回 true 时输出必须已全部写完，等同该调用的唯一作者。
//     空区间/空输出视为完整（true + 零写入，如 mmFastF32Range 的空分支——
//     与串行空循环位级等价）。
//
//  4. 位级一致红线：同一链的所有档位对同一输入产出逐位相同的结果
//     （bit-exact），不是 gomlx 式容差回退。硬约束：钉值测试、GOEXPERIMENT
//     双构建对拍、并行/串行切换都依赖「档位选择不影响数值」。新快路径无法
//     位级对齐标量核时（向量指令的 -0/NaN/累加顺序差异），要么拒绝相关输
//     入，要么按 fnRelu 先例钉死逐 lane 语义并逐项探针验证。
//
//  5. 多级链顺序由调用方固定：fused 尝试在最前，回退既有序列
//     parallel→simd→scalar。调用点写显式 if !fast1 && !fast2 { slow() }，
//     禁止注册表/动态派发——链是编译期事实，协商只发生在调用点，一眼可读。
//
//  6. 裁决——bool vs ErrFastPathUnavailable 哨兵：维持 bool。哨兵错误的价
//     值在跨边界携带「为什么拒绝」：gomlx 面对编译期不可知的任意 Op 联盟，
//     必须(不)用错误类型让 fused caller 通用化并区分回退原因；本仓库快慢档
//     同包同进程、链在调用点静态可见，bool 即完整信息且零分配零包装。引入
//     哨兵的时机是出现跨能力协商（未来 backend/fused registry 跨包询问
//     「支持该算子形态吗」并需区分拒绝原因）——届时加 ErrFastPathUnavailable
//     并在调用点 errors.Is 分流，条文 1-5 不变。
//
//  7. 可观察面豁免：fused 档与复合档位级一致仅指数据；autograd op-name、
//     profiler 条目、JVP 切线传播是复合档的职责。fused 尝试只在复合档也会
//     产出无图普通张量时接管（record 的 plain 门 !gradMode ||
//     !anyRequiresGrad || (inBackward>0 && !createGraph)，外加 jvpDepth==0
//     ——切线经复合档注册的 Add/Relu 规则传播，fused 档会吞切线）。

// addReluFastRange is the fused tier of AddRelu over the slice range
// [lo,hi): dst[i] = max(a[i]+b[i], 0). It returns false when this build has
// no fused kernel (decline before touching dst; 契约条文 2), true when
// [lo,hi) is fully written (条文 3). Lane semantics are bitwise pinned to
// the scalar fallback fnRelu∘add: vector Add lane == scalar +, vector Max
// lane == Go max (probe: max(±0,0)=+0 canonicalization, NaN passthrough,
// ±inf preserved — fastpath_test.go 对拍钉值).
func addReluFastRange[T DType](dst, a, b []T, lo, hi int) bool {
	switch x := any(dst).(type) {
	case []float32:
		return addReluF32Range(x, any(a).([]float32), any(b).([]float32), lo, hi)
	case []float64:
		return addReluF64Range(x, any(a).([]float64), any(b).([]float64), lo, hi)
	}
	return false
}

// addReluTry runs the fused AddRelu tier: the gate is binPrepare (same
// eligibility as the elementwise fast paths — same-shape contiguous
// float32/64 with a linear dst), whose declines all return before allocating
// (条文 2). Returns (nil, false) on decline.
func addReluTry[T DType](t, b *Tensor[T]) (*Tensor[T], bool) {
	dst, n, ok := binPrepare(nil, t, b)
	if !ok {
		return nil, false
	}
	a := t.Impl.Data[t.Impl.Offset : t.Impl.Offset+n]
	bd := b.Impl.Data[b.Impl.Offset : b.Impl.Offset+n]
	if !addReluFastRange(dst.Impl.Data[:n], a, bd, 0, n) {
		return nil, false
	}
	return dst, true
}

// AddRelu computes relu(t + b) elementwise with broadcasting
// (aten::_add_relu; 原 matmul.go thin shell 移入本文件协商化). Negotiation
// per fastpath.go 契约: the fused add+relu kernel is attempted first
// (addReluTry; only when the composite would also yield an untracked plain
// tensor — 条文 7), on decline it falls back to the recorded Add+Relu
// composite, which itself re-enters the binaryOp parallel→simd→scalar
// chain. Both tiers are bitwise identical (fastpath_test.go 对拍); the only
// observable difference is autograd op-name/profiler entries ("Add"/"Relu"
// nodes vs none).
func AddRelu[T DType](t, b *Tensor[T]) (*Tensor[T], error) {
	shape, err := broadcastShapes(t.Impl.Sizes, b.Impl.Sizes)
	if err != nil {
		return nil, err
	}
	_ = shape // 广播合法性先行：与复合档 binaryOp 同一错误面
	if jvpDepth == 0 && (!gradMode || (inBackward > 0 && !createGraph) ||
		(!requiresGradOf(t) && !requiresGradOf(b))) {
		if fused, ok := addReluTry(t, b); ok {
			return fused, nil
		}
	}
	y, err := t.Add(b)
	if err != nil {
		return nil, err
	}
	return y.Relu()
}
