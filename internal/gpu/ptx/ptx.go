// Package ptx 内嵌预编译的 compute_75 PTX 内核 module（拷贝自
// github.com/gomlx/compute-cuda v0.1.10，Apache-2.0）。
//
// ABI 契约冻结在 v0.1.10 快照：ElemVMProgram 等结构布局以
// kernels/gomlx/elem_vm_core.cuh 为准，由 internal/gpu/vm.go 镜像。
// 新架构 GPU 经驱动 JIT 前向兼容；缺内核时用离线 nvcc 编译自有 .cu
// 后加入本目录 embed（go:generate），不做运行时编译。
//
// PTX 供给政策（不要全量 fork 快照 .cu 自编译——已验证产物不可轻易
// 替换，且 nvcc 版本差异会引入未验证状态）：
//
//   - compute-cuda 有且语义相符 → 直接用快照 PTX 原样
//
//   - compute-cuda 没有 / 语义不符 / 需改行为 → fork 对应单个 .cu 到
//     src/（文件头标注 fork 来源与差异点），离线编译替换：
//
//     go generate ./internal/gpu/ptx   # 需要有 nvcc 12.x 的机器（远端）
//     或手动： nvcc -arch=compute_75 -ptx src/<name>.cu -o gen_<name>.ptx
//
// 触发全量重编的条件：某些环境的驱动过旧不认快照的 .version 8.4
// （目前权威校验=驱动 JIT，无此问题）。
package ptx

import (
	"embed"
	"fmt"
	"strings"
)

//go:embed gen_bootstrap.ptx gen_convert.ptx gen_unary.ptx gen_binary.ptx gen_shape.ptx gen_reduce.ptx gen_elem_vm.ptx gen_elem_vm_reduce.ptx gen_conv_pool_bn.ptx gen_conv_grad.ptx gen_conv_transpose.ptx gen_conv_fused.ptx gen_conv_dw.ptx gen_pool_grad.ptx gen_embedding.ptx gen_strided_gather.ptx gen_strided_scatter.ptx gen_upsample_nearest2d.ptx gen_dfl_gather.ptx gen_index_scatter.ptx gen_gemm_own.ptx
var files embed.FS

// Module 名 → PTX 文件名（不含扩展名）。首批只需 elem_vm 家族与 bootstrap。
const (
	ModuleBootstrap    = "bootstrap"
	ModuleElemVM       = "elem_vm"
	ModuleElemVMReduce = "elem_vm_reduce"
	ModuleReduce       = "reduce"
	ModuleConvPoolBN   = "conv_pool_bn"
	// ModuleConvGrad 自有内核（ptx/src/conv_input_grad.cu，MIT）：标准 conv
	// 输入梯度 scatter（atomicAdd）——compute-cuda col2im_2d_nchw 是
	// transposed-conv 专用（stride 语义不符），见 gpu/conv.go。
	ModuleConvGrad = "conv_grad"
	// ModuleConvTranspose 自有内核（ptx/src/conv_transpose.cu，MIT）：
	// ConvTranspose2d 前向与 dx 的 gather 内核（确定性、无 atomic）——
	// compute-cuda col2im_2d_nchw 的 kh 方向符号与 torch gather 相反，不可用。
	ModuleConvTranspose = "conv_transpose"
	// ModuleIndexScatter 自有内核（ptx/src/index_scatter.cu，MIT）：
	// 索引 gather/scatter_add（驻留 reorg/space-to-depth 前向与
	// unfold/reorg 反向驻留梯度——重叠窗口原子累加）。
	ModuleIndexScatter = "index_scatter"
	// ModuleConvFused 自有内核（ptx/src/conv_bn_silu.cu，MIT）：Conv2D+BN+SiLU
	// 推理融合（每线程一个输出元素直连 conv，BN 折叠为逐通道 scale/shift，
	// SiLU 尾段）——替代 im2col→GEMM→BN→SiLU 三连发，消两次 launch 与
	// 中间缓冲物化。depthwise（groups=cIn）前向同内核覆盖。
	ModuleConvFused = "conv_fused"
	// ModuleConvDW 自有内核（ptx/src/conv_dw.cu，MIT）：depthwise conv
	// 前向直连 + 反向 dx（gather 确定性）与 dW（per-tap 归约）——替代
	// gather→per-group GEMM→scatter 链。
	ModuleConvDW = "conv_dw"
	// ModulePoolGrad 自有内核（ptx/src/pool_input_grad.cu，MIT）：pool
	// 输入梯度 scatter（max first-seen / avg 均匀散布）。
	ModulePoolGrad = "pool_grad"
	// ModuleEmbedding 自有内核（ptx/src/embedding.cu，MIT）：embedding
	// 行 gather 与梯度 scatter-add（atomicAdd）。
	ModuleEmbedding = "embedding"
	// ModuleStridedGather 自有内核（ptx/src/strided_gather.cu，MIT）：通用
	// strided → contiguous f32 拷贝（驻留视图物化，替代宿主 round-trip）。
	ModuleStridedGather = "strided_gather"
	// ModuleStridedScatter 自有内核（ptx/src/strided_scatter.cu，MIT）：
	// contiguous → strided f32 散布（gather 的写入镜像；驻留 Cat 段写入
	// 单内核 D2D，替代宿主中转整缓冲往返）。
	ModuleStridedScatter = "strided_scatter"
	// ModuleUpsampleNearest 自有内核（ptx/src/upsample_nearest2d.cu，MIT）：
	// nearest 2D 上采样（floor(dst·in/out)，与宿主 nearestMaps 逐位一致）。
	ModuleUpsampleNearest = "upsample_nearest"
	// ModuleDFLGather 自有内核（ptx/src/dfl_gather.cu，MIT）：DFL 两桶
	// gather 前向与梯度散布（索引数组驻留，CUDA Graph 训练链专用）。
	ModuleDFLGather = "dfl_gather"
	// ModuleGemmOwn 自有内核（ptx/src/gemm_own.cu，MIT）：f32 GEMM
	//（row-major 逻辑域，opA/opB/lda/ldb 直传）——cublas 非法形状族的
	// 替代路径（混合策略：非法形状走自有内核，安全形状走 cublasLt）。
	ModuleGemmOwn = "gemm_own"
	ModuleShape   = "shape"
	ModuleUnary   = "unary"
	ModuleBinary  = "binary"
	ModuleConvert = "convert"
)

var moduleFiles = map[string]string{
	ModuleBootstrap:       "gen_bootstrap.ptx",
	ModuleElemVM:          "gen_elem_vm.ptx",
	ModuleElemVMReduce:    "gen_elem_vm_reduce.ptx",
	ModuleReduce:          "gen_reduce.ptx",
	ModuleConvPoolBN:      "gen_conv_pool_bn.ptx",
	ModuleConvGrad:        "gen_conv_grad.ptx",
	ModuleConvTranspose:   "gen_conv_transpose.ptx",
	ModuleConvFused:       "gen_conv_fused.ptx",
	ModuleConvDW:          "gen_conv_dw.ptx",
	ModulePoolGrad:        "gen_pool_grad.ptx",
	ModuleEmbedding:       "gen_embedding.ptx",
	ModuleStridedGather:   "gen_strided_gather.ptx",
	ModuleStridedScatter:  "gen_strided_scatter.ptx",
	ModuleUpsampleNearest: "gen_upsample_nearest2d.ptx",
	ModuleDFLGather:       "gen_dfl_gather.ptx",
	ModuleGemmOwn:         "gen_gemm_own.ptx",
	ModuleIndexScatter:    "gen_index_scatter.ptx",
	ModuleShape:           "gen_shape.ptx",
	ModuleUnary:           "gen_unary.ptx",
	ModuleBinary:          "gen_binary.ptx",
	ModuleConvert:         "gen_convert.ptx",
}

// Get 返回指定 module 的 PTX 镜像。
func Get(module string) ([]byte, error) {
	f, ok := moduleFiles[module]
	if !ok {
		return nil, fmt.Errorf("gpu/ptx: unknown module %q (known: %s)",
			module, strings.Join(known(), ", "))
	}
	b, err := files.ReadFile(f)
	if err != nil {
		return nil, fmt.Errorf("gpu/ptx: %w", err)
	}
	return b, nil
}

func known() []string {
	var s []string
	for k := range moduleFiles {
		s = append(s, k)
	}
	return s
}
