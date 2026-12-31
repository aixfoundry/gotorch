// 以下 go:generate 指令在装有 CUDA 12.x nvcc 的机器上从 .cu 生成全部
// PTX（compute_75 target，驱动 JIT 前向兼容）。仓库内嵌的是生成的
// .ptx；.cu 是生成源，不参与 embed。
//
// src/ 是 compute-cuda v0.1.10 快照的原始 .cu（Apache-2.0，
// 逐字 vendor，见其 README.txt）——committed 的快照 .ptx 是上游构建
// （.version 8.4），本地重编得 .version 8.0，替换前须跑全部 GPU 对拍。

package ptx

// ---- 自有内核（MIT，src/）----
//go:generate sh -c "nvcc -arch=compute_75 -ptx src/conv_input_grad.cu -o gen_conv_grad.ptx"
//go:generate sh -c "nvcc -arch=compute_75 -ptx src/conv_transpose.cu -o gen_conv_transpose.ptx"
//go:generate sh -c "nvcc -arch=compute_75 -ptx src/conv_bn_silu.cu -o gen_conv_fused.ptx"
//go:generate sh -c "nvcc -arch=compute_75 -ptx src/conv_dw.cu -o gen_conv_dw.ptx"
//go:generate sh -c "nvcc -arch=compute_75 -ptx src/pool_input_grad.cu -o gen_pool_grad.ptx"
//go:generate sh -c "nvcc -arch=compute_75 -ptx src/embedding.cu -o gen_embedding.ptx"
//go:generate sh -c "nvcc -arch=compute_75 -ptx src/strided_gather.cu -o gen_strided_gather.ptx"
//go:generate sh -c "nvcc -arch=compute_75 -ptx src/strided_scatter.cu -o gen_strided_scatter.ptx"
//go:generate sh -c "nvcc -arch=compute_75 -ptx src/upsample_nearest2d.cu -o gen_upsample_nearest2d.ptx"
//go:generate sh -c "nvcc -arch=compute_75 -ptx src/dfl_gather.cu -o gen_dfl_gather.ptx"
//go:generate sh -c "nvcc -arch=compute_75 -ptx src/index_scatter.cu -o gen_index_scatter.ptx"
//go:generate sh -c "nvcc -arch=compute_75 -ptx src/gemm_own.cu -o gen_gemm_own.ptx"

// ---- 快照内核（Apache-2.0，src/ 逐字 vendor）----
//go:generate sh -c "nvcc -arch=compute_75 -ptx src/binary.cu -o gen_binary.ptx"
//go:generate sh -c "nvcc -arch=compute_75 -ptx src/bootstrap.cu -o gen_bootstrap.ptx"
//go:generate sh -c "nvcc -arch=compute_75 -ptx src/convert.cu -o gen_convert.ptx"
//go:generate sh -c "nvcc -arch=compute_75 -ptx src/conv_pool_bn.cu -o gen_conv_pool_bn.ptx"
//go:generate sh -c "nvcc -arch=compute_75 -ptx src/elem_vm.cu -o gen_elem_vm.ptx"
//go:generate sh -c "nvcc -arch=compute_75 -ptx src/elem_vm_reduce.cu -o gen_elem_vm_reduce.ptx"
//go:generate sh -c "nvcc -arch=compute_75 -ptx src/reduce.cu -o gen_reduce.ptx"
//go:generate sh -c "nvcc -arch=compute_75 -ptx src/shape.cu -o gen_shape.ptx"
//go:generate sh -c "nvcc -arch=compute_75 -ptx src/unary.cu -o gen_unary.ptx"
