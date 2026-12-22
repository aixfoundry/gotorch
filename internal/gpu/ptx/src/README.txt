PTX 生成源（.cu 不参与 embed，只嵌生成的 .ptx；重编 go generate ./internal/gpu/ptx，需 nvcc 12.x）。

自有内核（MIT，gotorch 本仓库）：
  conv_input_grad.cu  标准 conv 输入梯度 scatter（atomicAdd）
  pool_input_grad.cu  pool 反向 scatter（max first-seen / avg 均匀散布）

vendor 内核（Apache-2.0，compute-cuda v0.1.10 kernels/gomlx/ 逐字拷贝
——含许可证头，内容零修改；committed 快照 .ptx 即其上游构建
.version 8.4；本地重编得 8.0，替换前须跑全部 GPU 对拍）：
  binary.cu bootstrap.cu convert.cu conv_pool_bn.cu elem_vm.cu
  elem_vm_reduce.cu reduce.cu shape.cu unary.cu

依赖头文件（同样逐字 vendor，2026-12-22 用 nvcc 12.0/compute_75 实测
9 个 .cu 全部编译通过）：
  common.cuh conv_epilogue.cuh elem_vm_core.cuh

需要改某内核语义时 fork 对应单个 .cu 在原文件上标注差异点修改，
不要全量盲目重编。
