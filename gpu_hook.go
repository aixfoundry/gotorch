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
	// SGDStep vanilla SGD（lr-only）单参数原地更新；momentum 等
	// 非朴素超参返回 error（设备张量无 CPU 回落路径）。
	SGDStep func(p *Tensor[float32], lr float32) (bool, error)
	// AdamStep vanilla Adam 单参数原地更新（无 weight_decay/amsgrad/
	// maximize，调用方负责超参校验与状态创建）。m/v 为驻留动量状态。
	AdamStep func(p, m, v *Tensor[float32], lr, beta1, beta2, eps float64, step int64) (bool, error)
	// ZerosResident 创建全零驻留张量（优化器设备状态初始化）。
	ZerosResident func(shape []int) (*Tensor[float32], error)
	// Conv2DForward/Conv2DBackward NCHW f32 conv（groups=1，dilation=1）。
	// 前向由 nn.Conv2d 的 Custom 前向体调用（NoGrad 内，直接出内核结果）；
	// 反向由 Custom 反向闭包调用（g 为 (B,cOut,oH,oW) 驻留梯度），返回
	// (dx, dw, db)；db 为 nil 当 withBias=false。
	Conv2DForward  func(x, w, b *Tensor[float32], bN, cIn, h, wDim, cOut, kH, kW, sH, sW, pH, pW int) (*Tensor[float32], bool, error)
	Conv2DBackward func(x, w, g *Tensor[float32], bN, cIn, h, wDim, cOut, oH, oW, kH, kW, sH, sW, pH, pW int, withBias bool) (dx, dw, db *Tensor[float32], handled bool, err error)
}

// GPUHook 当前注册的 GPU 分发实现；只由 gotorch/gpu 包写一次。
var GPUHook *GPUDispatch

// RegisterGPUHook 注册 GPU 分发实现（gotorch/gpu 包 init 调用）。
func RegisterGPUHook(h *GPUDispatch) { GPUHook = h }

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
