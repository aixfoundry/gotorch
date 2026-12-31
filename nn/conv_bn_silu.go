package nn

import (
	"fmt"
	"math"

	"github.com/aixfoundry/gotorch"
)

// Conv2D+BN+SiLU 推理融合入口（GPU 驻留 f32 专用）。调用形态：
//
//	out, handled, err := nn.ConvBNSiluForward(conv, bn, x)
//
// handled=false 时调用方回落 conv→bn→SiLU 逐层路径（非 f32、非驻留、
// 训练态、几何不支持）。融合条件：conv 无 groups 变体限制（depthwise
// groups=cIn 同样覆盖）、bn 为 eval（running stats 常量）、激活 SiLU。
// 数学规则：Conv→AffinePerChannel→Act 的标准融合——BN 参数与 conv bias
// 一起折叠为逐输出通道 (scale, shift)，非版本特例。
// GPU 侧（gotorch/gpu）注册 Conv2DBNSiluForward hook 后生效；纯 CPU
// 构建恒 handled=false。

// ConvBNSiluForward 见包注释；handled=false 时零副作用回落逐层路径。
func ConvBNSiluForward[T gotorch.DType](c *Conv2d[T], b *BatchNorm2d[T], x *gotorch.Tensor[T]) (*gotorch.Tensor[T], bool, error) {
	hook := gotorch.GPUHook
	if hook == nil || hook.Conv2DBNSiluForward == nil || b.Training {
		return nil, false, nil
	}
	// 捕获窗内融合不可图（fold 每调用 D2H×5+H2D×2）：让位给可图的
	// conv→BN(eval)→SiLU 逐层内核链——图内节点近似零 launch 开销。
	// hook.Capturing 含测量暖机（true = 捕获窗或准备会话）：测量与捕获
	// 两遍同一算子序列，窗内 GEMM 形状全部由测量遍登记并完成 cublasLt
	// 计划构建/捕获流预热。
	if hook.Capturing != nil && hook.Capturing() {
		return nil, false, nil
	}
	xf, okX := any(x).(*gotorch.Tensor[float32])
	wEff, werr := c.Module.effWeight(c.weight)
	if werr != nil {
		return nil, false, werr
	}
	wf, okW := any(wEff).(*gotorch.Tensor[float32])
	if !okX || !okW {
		return nil, false, nil
	}
	var bf *gotorch.Tensor[float32]
	if c.bias != nil {
		f, ok := any(c.bias).(*gotorch.Tensor[float32])
		if !ok {
			return nil, false, nil
		}
		bf = f
	}
	gf, ok := any(b.weight).(*gotorch.Tensor[float32])
	if !ok {
		return nil, false, nil
	}
	btf, ok := any(b.bias).(*gotorch.Tensor[float32])
	if !ok {
		return nil, false, nil
	}
	if b.runningMean == nil || b.runningVar == nil {
		return nil, false, nil
	}
	rmf, ok := any(b.runningMean).(*gotorch.Tensor[float32])
	if !ok {
		return nil, false, nil
	}
	rvf, ok := any(b.runningVar).(*gotorch.Tensor[float32])
	if !ok {
		return nil, false, nil
	}
	if x.Impl.Dev == nil && wf.Impl.Dev == nil {
		return nil, false, nil
	}
	if len(x.Shape()) != 4 || x.Shape()[1] != c.InChannels {
		return nil, false, nil
	}
	n, ih, iw := x.Shape()[0], x.Shape()[2], x.Shape()[3]
	oh := (ih+2*c.Padding[0]-c.KernelSize[0])/c.Stride[0] + 1
	ow := (iw+2*c.Padding[1]-c.KernelSize[1])/c.Stride[1] + 1
	if oh <= 0 || ow <= 0 {
		return nil, false, nil
	}
	if b.numFeatures != c.OutChannels {
		return nil, false, nil
	}
	// BN 参数折叠（host 数值，D2H 可忽略——C 长向量，一次性）。
	sc, sh, err := foldBNHost(gf, btf, rmf, rvf, bf, b.eps, c.OutChannels)
	if err != nil {
		return nil, true, err
	}
	// foldBNHost 返回宿主切片；hook 分发要求驻留——H2D 一次性。
	scaleT, err := gotorch.New(sc, c.OutChannels)
	if err != nil {
		return nil, true, err
	}
	shiftT, err := gotorch.New(sh, c.OutChannels)
	if err != nil {
		return nil, true, err
	}
	scaleR, err := hook.ResidentFromHost(scaleT)
	if err != nil {
		return nil, true, err
	}
	shiftR, err := hook.ResidentFromHost(shiftT)
	if err != nil {
		return nil, true, err
	}
	out, handled, err := hook.Conv2DBNSiluForward(xf, wf, scaleR, shiftR,
		n, c.InChannels, ih, iw, c.OutChannels, oh, ow,
		c.KernelSize[0], c.KernelSize[1], c.Stride[0], c.Stride[1],
		c.Padding[0], c.Padding[1], c.Dilation[0], c.Dilation[1], c.Groups)
	if !handled {
		return nil, false, nil
	}
	if err != nil {
		return nil, true, err
	}
	return any(out).(*gotorch.Tensor[T]), true, nil
}

// foldBNHost BN 参数折叠为 (scale, shift)（宿主数值；γ/β/μ/σ²/bias 全
// 宿主或驻留均可）。scale=γ/√(σ²+eps)，shift=β−scale·μ+convBias。
func foldBNHost(gamma, beta, rmean, rvar, cbias *gotorch.Tensor[float32], eps float64, c int) (sc, sh []float32, err error) {
	host := func(t *gotorch.Tensor[float32], fill float32) ([]float32, error) {
		if t == nil {
			v := make([]float32, c)
			for i := range v {
				v[i] = fill
			}
			return v, nil
		}
		if t.Impl.Dev != nil {
			f, ferr := gotorch.GPUHook.FetchToHost(t)
			if ferr != nil {
				return nil, ferr
			}
			t = f
		}
		if !t.Impl.Contig || t.Impl.Numel != c {
			return nil, fmt.Errorf("nn: bn fold param must be contiguous (C=%d)", c)
		}
		return t.Impl.Data[t.Impl.Offset : t.Impl.Offset+t.Impl.Numel], nil
	}
	g, gerr := host(gamma, 1)
	if gerr != nil {
		return nil, nil, gerr
	}
	bt, bterr := host(beta, 0)
	if bterr != nil {
		return nil, nil, bterr
	}
	mu, muerr := host(rmean, 0)
	if muerr != nil {
		return nil, nil, muerr
	}
	va, vaerr := host(rvar, 1)
	if vaerr != nil {
		return nil, nil, vaerr
	}
	bi, bierr := host(cbias, 0)
	if bierr != nil {
		return nil, nil, bierr
	}
	outsc := make([]float32, c)
	outsh := make([]float32, c)
	for i := range c {
		inv := 1 / math.Sqrt(float64(va[i])+eps)
		s := float64(g[i]) * inv
		outsc[i] = float32(s)
		// shift = s·convBias + β − s·μ（内核只算 conv，bias 以 s 缩放
		// 并入仿射平移——y = s·(conv+bias) + β − s·μ）
		outsh[i] = float32(s*float64(bi[i]) + float64(bt[i]) - s*float64(mu[i]))
	}
	return outsc, outsh, nil
}
