// Package ptx 内嵌预编译的 compute_75 PTX 内核 module（拷贝自
// github.com/gomlx/compute-cuda v0.1.10，Apache-2.0）。
//
// ABI 契约冻结在 v0.1.10 快照：ElemVMProgram 等结构布局以
// kernels/gomlx/elem_vm_core.cuh 为准，由 internal/gpu/vm.go 镜像。
// 新架构 GPU 经驱动 JIT 前向兼容；缺内核时用离线 nvcc 编译自有 .cu
// 后加入本目录 embed（go:generate），不做运行时编译。
package ptx

import (
	"embed"
	"fmt"
	"strings"
)

//go:embed gen_bootstrap.ptx gen_convert.ptx gen_unary.ptx gen_binary.ptx gen_shape.ptx gen_reduce.ptx gen_elem_vm.ptx gen_elem_vm_reduce.ptx gen_conv_pool_bn.ptx gen_conv_grad.ptx gen_pool_grad.ptx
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
	// ModulePoolGrad 自有内核（ptx/src/pool_input_grad.cu，MIT）：pool
	// 输入梯度 scatter（max first-seen / avg 均匀散布）。
	ModulePoolGrad = "pool_grad"
	ModuleShape    = "shape"
	ModuleUnary    = "unary"
	ModuleBinary   = "binary"
	ModuleConvert  = "convert"
)

var moduleFiles = map[string]string{
	ModuleBootstrap:    "gen_bootstrap.ptx",
	ModuleElemVM:       "gen_elem_vm.ptx",
	ModuleElemVMReduce: "gen_elem_vm_reduce.ptx",
	ModuleReduce:       "gen_reduce.ptx",
	ModuleConvPoolBN:   "gen_conv_pool_bn.ptx",
	ModuleConvGrad:     "gen_conv_grad.ptx",
	ModulePoolGrad:     "gen_pool_grad.ptx",
	ModuleShape:        "gen_shape.ptx",
	ModuleUnary:        "gen_unary.ptx",
	ModuleBinary:       "gen_binary.ptx",
	ModuleConvert:      "gen_convert.ptx",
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
