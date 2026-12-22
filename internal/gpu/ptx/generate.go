// 以下 go:generate 指令在装有 CUDA 12.x nvcc 的机器上重编自有内核
// （compute_75 target，驱动 JIT 前向兼容）。快照 PTX 不经此流程——
// 见 ptx.go 头部的供给政策。
// 当前自有内核：conv_input_grad（标准 conv 输入梯度 scatter）、
// pool_input_grad（pool 反向 scatter，max first-seen / avg 均匀散布）。

package ptx

//go:generate sh -c "nvcc -arch=compute_75 -ptx src/conv_input_grad.cu -o gen_conv_grad.ptx"
//go:generate sh -c "nvcc -arch=compute_75 -ptx src/pool_input_grad.cu -o gen_pool_grad.ptx"
