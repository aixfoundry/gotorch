package gotorch

// GPU 分发钩子：gotorch/gpu 包 init 注册（nil = 纯 CPU 构建）。
// 算子收到任一 f32 操作数时先询问钩子：
//   - handled=true：结果可用（可能携带 error）；
//   - handled=false：无操作数驻留，回落 CPU 路径。
//
// 任一操作数驻留而算子不支持时钩子返回 error（红线：拒绝静默错值，
// 绝不把驻留张量漏进读 Data 的 CPU 内核）。仅 f32：GPU 内核资产 v1 只
// 覆盖 float32 域。由 gpu 包注册，其余调用方只读。
type GPUDispatch struct {
	// MatMul 2D·2D 矩阵乘；B 允许转置视图（nn.Linear 的 w.T()）。
	MatMul func(a, b *Tensor[float32]) (*Tensor[float32], bool, error)
	// Add 全同形或 (m,n)+(n) 行广播；反向对应 passthrough/列归约。
	Add func(x, y *Tensor[float32]) (*Tensor[float32], bool, error)
	// Relu 逐元素。
	Relu func(x *Tensor[float32]) (*Tensor[float32], bool, error)
	// MseLoss mean 归约（融合单内核）；Sum/None 回落 CPU。
	MseLoss func(input, target *Tensor[float32]) (*Tensor[float32], bool, error)
	// CrossEntropy [N,C] logits + []int64 target，Mean 归约；Sum/None 回落 CPU。
	CrossEntropy func(input *Tensor[float32], target []int64) (*Tensor[float32], bool, error)
	// Pool2D 2D 池化（max / avg），NCHW f32、dilation=1；avg 需常量 count。
	Pool2D func(x *Tensor[float32], kh, kw, sh, sw, ph, pw int, ismax, countIncludePad bool) (*Tensor[float32], bool, error)
	// BatchNorm 前向/反向：x [N,C,*] 驻留 f32；saved 为 2C 驻留 [mean|var]；
	// meanStat/varStat 为宿主批量统计（training 且 running 未驻留时供 nn
	// 更新 running；running 驻留时设备侧已按 momentum 混合，返回 nil）。
	BNForward  func(x, w, b, rm, rv *Tensor[float32], training bool, eps, momentum float64, n, c, inner int) (out, saved *Tensor[float32], meanStat, varStat []float32, handled bool, err error)
	BNBackward func(x, w, b, g, saved *Tensor[float32], eps float64, n, c, inner int, training, hasAffine bool) (dx, dgamma, dbeta *Tensor[float32], handled bool, err error)
	// SGDStep 单参数原地更新：buf=nil 为 vanilla（p -= lr·(gs·g+wd·p)）；
	// buf 非 nil 为 momentum 路径（d=gs·g+wd·p，buf'=μ·buf+d，p -= lr·buf'；
	// nesterov 时 p -= lr·(buf'+μ·buf')）。gs 为梯度预缩放系数（torch
	// clip_grad_norm_ 先缩 .grad 再 SGD；1 = 不缩）。dampening=0 语义
	//（torch sgd.py dampening≠0 的中间衰减不内建）。
	SGDStep func(p, buf *Tensor[float32], lr, momentum, weightDecay float64, nesterov bool, gradScale float64) (bool, error)
	// AdamStep 单参数原地更新（vanilla 或 AdamW decoupled weight decay，
	// weightDecay>0 时先 p·(1-lr·wd)）；不支持 coupled L2/amsgrad/maximize。
	AdamStep func(p, m, v *Tensor[float32], lr, beta1, beta2, eps, weightDecay float64, step int64) (bool, error)
	// ResidentFromHost 上传宿主张量到设备（H2D；f32 连续）——驻留算子的
	// CPU fallback 中转（upsample 等）。
	ResidentFromHost func(*Tensor[float32]) (*Tensor[float32], error)
	// SyncHook 全流同步（引擎显式归还梯度缓冲前的尾 kernel 排空）。
	SyncHook func() error
	// FetchToHost 取回驻留张量的宿主副本（D2H）——同上中转的另一半。
	FetchToHost func(*Tensor[float32]) (*Tensor[float32], error)
	// AddIntoF32 dst += src 的设备内核直写（引擎 notReady 流式累加：
	// 零新分配的梯度合并——steal 门命中时的合并路径）。
	AddInto func(dst, src *Tensor[float32]) error
	// ZerosResident 创建全零驻留张量（优化器设备状态初始化）。
	ZerosResident func(shape []int) (*Tensor[float32], error)
	// IndexScatterAdd 索引散布累加（驻留 f32 连续 g → [outShape] 驻留
	// dst，dst[idx[i]] += g[i]；idx 宿主 int64 线性索引）。驻留 unfold/
	// reorg 反向（驻留梯度路径）——重叠窗口原子累加，dst 预清零语义。
	IndexScatterAdd func(g *Tensor[float32], idx []int64, outShape []int) (*Tensor[float32], bool, error)
	// IndexGather 索引聚集（驻留 f32 连续 src → out[i]=src[idx[i]]，
	// [outShape] 驻留）。驻留 reorg/space-to-depth 前向（无宿主往返）。
	IndexGather func(src *Tensor[float32], idx []int64, outShape []int) (*Tensor[float32], bool, error)
	// Conv2DForward/Conv2DBackward NCHW f32 conv（groups=1）。
	// 前向由 nn.Conv2d 的 Custom 前向体调用（NoGrad 内，直接出内核结果）；
	// 反向由 Custom 反向闭包调用（g 为 (B,cOut,oH,oW) 驻留梯度），返回
	// (dx, dw, db)；db 为 nil 当 withBias=false。
	Conv2DForward  func(x, w, b *Tensor[float32], bN, cIn, h, wDim, cOut, kH, kW, sH, sW, pH, pW, kdh, kdw, groups int) (*Tensor[float32], bool, error)
	Conv2DBackward func(x, w, g *Tensor[float32], bN, cIn, h, wDim, cOut, oH, oW, kH, kW, sH, sW, pH, pW, kdh, kdw, groups int, withBias bool) (dx, dw, db *Tensor[float32], handled bool, err error)
	// ConvTranspose2DForward/ConvTranspose2DBackward NCHW f32 转置 conv
	//（groups=1）。分发约定同 Conv2D*：前向由 nn.ConvTranspose2d 的
	// Custom 前向体调用（含 JVP 切线核）；反向由 Custom 反向闭包调用
	//（g 为 (B,cOut,oH,oW) 驻留梯度），返回 (dx, dw, db)；db 为 nil 当
	// withBias=false。w 为 torch 转置布局 [cIn,cOut,kH,kW]。
	ConvTranspose2DForward  func(x, w, b *Tensor[float32], bN, cIn, h, wDim, cOut, oH, oW, kH, kW, sH, sW, pH, pW, kdh, kdw, oPH, oPW int) (*Tensor[float32], bool, error)
	ConvTranspose2DBackward func(x, w, g *Tensor[float32], bN, cIn, h, wDim, cOut, oH, oW, kH, kW, sH, sW, pH, pW, kdh, kdw int, withBias bool) (dx, dw, db *Tensor[float32], handled bool, err error)
	// Unary 逐元素激活族（sigmoid/tanh/silu/softplus/gelu），反向融合内核。
	Unary func(name string, x *Tensor[float32]) (*Tensor[float32], bool, error)
	// LeakyRelu 负斜率激活（slope 融入程序常量）。
	LeakyRelu func(x *Tensor[float32], slope float64) (*Tensor[float32], bool, error)
	// Binary 同形逐元素 mul/sub/div（广播回落 CPU 报错语义）。
	Binary func(name string, x, y *Tensor[float32]) (*Tensor[float32], bool, error)
	// SoftmaxLastDim 2D 最后一维 softmax（logMode=true 为 log_softmax）。
	SoftmaxLastDim func(x *Tensor[float32], logMode bool) (*Tensor[float32], bool, error)
	// DropoutTrain 训练态 inverted dropout（宿主采样掩码 H2D 后驻留乘）。
	DropoutTrain func(x *Tensor[float32], p float64, seed int64) (*Tensor[float32], bool, error)
	// LayerNorm 最后一维归一化（m×n 驻留）：前向驻留内核链；反向宿主
	// f64 计算后 dx/dγ/dβ 均驻留返回。w/b 可为 nil（无仿射）。
	LayerNorm func(x, w, b *Tensor[float32], eps float64, m, n int) (*Tensor[float32], bool, error)
	// GroupNorm (N,C,·…) 驻留按 G 组归一化（InstanceNorm=G=C 特例）。
	// inner=空间元素数；前向驻留，反向宿主 f64 后驻留返回。
	GroupNorm func(x, w, b *Tensor[float32], groups int, eps float64, inner int) (*Tensor[float32], bool, error)
	// Embedding 权重 (V,D) 驻留 gather（indices 宿主或驻留均可）；
	// 反向 scatter-add 到 dW（驻留）。
	Embedding func(w *Tensor[float32], idx *Tensor[int64]) (*Tensor[float32], bool, error)
	// IndexSelect dim0 行聚集（驻留 f32 连续，indices 宿主 1D）：前向
	// gather 内核；反向确定性 scatter-add（重复索引按索引序累加）。
	IndexSelect func(x *Tensor[float32], dim int, indices *Tensor[int64]) (*Tensor[float32], bool, error)
	// RMSNorm 最后一维均方根归一化（无 β）；模式同 LayerNorm。
	RMSNorm func(x, w *Tensor[float32], eps float64, m, n int) (*Tensor[float32], bool, error)
	// ElemLoss 逐元素损失族（Mean 归约融合单内核）：name ∈
	// {"bce_with_logits","l1","smooth_l1","huber","kl_div"}；param 为
	// beta/delta（bce/l1 忽略）或 kl_div 的归约尺度；Sum/None 由调用方
	// 回落 CPU（驻留守卫显式报错）。
	ElemLoss func(name string, input, target *Tensor[float32], param float64) (*Tensor[float32], bool, error)
	// Reduce 全量（dim=-1，出 0-dim 标量）或任意单维（dim≥0，出去掉该
	// 维的形状）归约，name ∈ {"sum","mean"}；驻留 f32 连续输入专用，
	// 反向广播填充驻留。Max/Min 走 FetchToHost round-trip（保 torch
	// NaN/平局语义）；无 argmax 内核，Argmax 驻留显式报错。
	Reduce func(name string, x *Tensor[float32], dim int) (*Tensor[float32], bool, error)
	// ClampMin 下界裁剪（OpMax(x, min) 融合；反向 x>min 掩码），min 融入
	// 程序常量。
	ClampMin func(x *Tensor[float32], min float64) (*Tensor[float32], bool, error)
	// Conv2DBNSiluForward 推理融合 conv：单内核 conv + 逐通道 BN 折叠
	// (scale, shift) + SiLU。scale/shift 由调用方按
	// scale=γ/√(σ²+eps)、shift=β−γμ/√(σ²+eps)+convBias 折叠（GPU 路径
	// 纯推理优化；仅 f32；无可融合组合时调用方不走此 hook）。
	Conv2DBNSiluForward func(x, w, scale, shift *Tensor[float32], b, cIn, h, wDim, cOut, oH, oW, kH, kW, sH, sW, pH, pW, kdh, kdw, groups int) (*Tensor[float32], bool, error)
	// Capturing 报告当前处于 CUDA Graph 捕获窗或其测量暖机（依赖宿主
	// 回读/上传的组合路径须让位——fold 类每 iter 重算的宿主中转不可
	// 入图，且测量/捕获两遍须同一算子序列）。nil = 非 GPU 构建。
	Capturing func() bool
}

// GPUHook 当前注册的 GPU 分发实现；只由 gotorch/gpu 包写一次。
var GPUHook *GPUDispatch

// RegisterGPUHook 注册 GPU 分发实现（gotorch/gpu 包 init 调用）。
func RegisterGPUHook(h *GPUDispatch) { GPUHook = h }

// gpuElemLoss 逐元素损失族 hook 分发（f32 双操作数 + 标量参数）。仅 f32
// 张量参与；handled=false 时调用方走 CPU 路径。
func gpuElemLoss[T DType](input, target *Tensor[T], name string, param float64) (*Tensor[T], bool, error) {
	if GPUHook == nil || GPUHook.ElemLoss == nil {
		return nil, false, nil
	}
	af, okA := any(input).(*Tensor[float32])
	bf, okB := any(target).(*Tensor[float32])
	if !okA || !okB {
		return nil, false, nil
	}
	out, handled, err := GPUHook.ElemLoss(name, af, bf, param)
	if !handled {
		return nil, false, nil
	}
	if err != nil {
		return nil, true, err
	}
	return any(out).(*Tensor[T]), true, nil
}

// gpuReduce 归约族 hook 分发（驻留 f32）。dim=-1 全量，dim≥0 单维
// （已 normDim）。handled=false 时调用方走 CPU。
func gpuReduce[T DType](t *Tensor[T], name string, dim int) (*Tensor[T], bool, error) {
	if GPUHook == nil || GPUHook.Reduce == nil {
		return nil, false, nil
	}
	af, ok := any(t).(*Tensor[float32])
	if !ok {
		return nil, false, nil
	}
	out, handled, err := GPUHook.Reduce(name, af, dim)
	if !handled {
		return nil, false, nil
	}
	if err != nil {
		return nil, true, err
	}
	return any(out).(*Tensor[T]), true, nil
}

// gpuDispatch 以 f32 钩子分发双操作数泛型算子。仅 f32 张量参与；
// 返回 handled=false 时调用方走 CPU 路径。
func gpuDispatch2[T DType](a, b *Tensor[T], h func(*Tensor[float32], *Tensor[float32]) (*Tensor[float32], bool, error)) (*Tensor[T], bool, error) {
	if h == nil {
		return nil, false, nil
	}
	af, okA := any(a).(*Tensor[float32])
	bf, okB := any(b).(*Tensor[float32])
	if !okA || !okB {
		return nil, false, nil
	}
	out, handled, err := h(af, bf)
	if !handled {
		return nil, false, nil
	}
	if err != nil {
		return nil, true, err
	}
	return any(out).(*Tensor[T]), true, nil
}

func gpuDispatch1[T DType](a *Tensor[T], h func(*Tensor[float32]) (*Tensor[float32], bool, error)) (*Tensor[T], bool, error) {
	if h == nil {
		return nil, false, nil
	}
	af, ok := any(a).(*Tensor[float32])
	if !ok {
		return nil, false, nil
	}
	out, handled, err := h(af)
	if !handled {
		return nil, false, nil
	}
	if err != nil {
		return nil, true, err
	}
	return any(out).(*Tensor[T]), true, nil
}

// gpuDispatchNamed1 带名一元钩子（激活族）：仅 f32 张量分发。
func gpuDispatchNamed1[T DType](a *Tensor[T], name string, h func(string, *Tensor[float32]) (*Tensor[float32], bool, error)) (*Tensor[T], bool, error) {
	if h == nil {
		return nil, false, nil
	}
	af, ok := any(a).(*Tensor[float32])
	if !ok {
		return nil, false, nil
	}
	out, handled, err := h(name, af)
	if !handled {
		return nil, false, nil
	}
	if err != nil {
		return nil, true, err
	}
	return any(out).(*Tensor[T]), true, nil
}

// gpuDispatchNamed2 带名二元钩子（mul/sub/div 同形）。
func gpuDispatchNamed2[T DType](a, b *Tensor[T], name string, h func(string, *Tensor[float32], *Tensor[float32]) (*Tensor[float32], bool, error)) (*Tensor[T], bool, error) {
	if h == nil {
		return nil, false, nil
	}
	af, okA := any(a).(*Tensor[float32])
	bf, okB := any(b).(*Tensor[float32])
	if !okA || !okB {
		return nil, false, nil
	}
	out, handled, err := h(name, af, bf)
	if !handled {
		return nil, false, nil
	}
	if err != nil {
		return nil, true, err
	}
	return any(out).(*Tensor[T]), true, nil
}

// gpuDispatchSoftmax softmax 钩子（仅 f32）。
func gpuDispatchSoftmax[T DType](a *Tensor[T], logMode bool, h func(*Tensor[float32], bool) (*Tensor[float32], bool, error)) (*Tensor[T], bool, error) {
	if h == nil {
		return nil, false, nil
	}
	af, ok := any(a).(*Tensor[float32])
	if !ok {
		return nil, false, nil
	}
	out, handled, err := h(af, logMode)
	if !handled {
		return nil, false, nil
	}
	if err != nil {
		return nil, true, err
	}
	return any(out).(*Tensor[T]), true, nil
}
