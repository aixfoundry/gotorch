# GPU 层参考（internal/gpu）

权威文档链接与本项目已实证的契约。只记结论与出处，不复述 NVIDIA 文档。

## 权威文档

| 文档 | 地址 | 何时需要 |
|---|---|---|
| PTX ISA（GPU 汇编） | docs.nvidia.com/cuda/parallel-thread-execution/ | 核对 PTX 内核入口签名/指令语义 |
| CUDA Driver API | docs.nvidia.com/cuda/cuda-driver-api/ | 绑定函数签名、错误码 |
| cuBLAS API | docs.nvidia.com/cuda/cublas/ | Gemm 参数与 ld 约束 |
| CUDA C++ Programming Guide | docs.nvidia.com/cuda/cuda-c-programming-guide/ | context/stream 语义 |
| NVVM IR Spec | docs.nvidia.com/cuda/nvvm-ir-spec/ | **与本仓库无关**（nvcc 内部 IR，非汇编）；仅当未来离线编译自有 .cu 且调试 nvcc 时可能涉及 |

注意区分三层：CUDA C（.cu 源码）→ NVVM IR（nvcc 内部）→ PTX（汇编，我们内嵌的资产）。
本项目只接触 PTX 与 Driver API 层。

### PTX 语法校验与修正

内嵌资产为 `.version 8.4` / `.target sm_75`（CUDA 13 工具链产出）。校验策略：

- **权威校验 = 驱动 JIT**：`cuModuleLoadData` 失败即语法/版本错误，测试已覆盖
  （TestPTXAssetsPresent + 各内核加载）
- **离线校验**：`ptxas --gpu-name=sm_75 -c file.ptx -o /dev/null` 可定位行号，
  但必须用与产出工具链匹配的版本——CUDA 12.9 的 ptxas 只认 `.version 8.0`，
  会误报（2026-12 实证：远端 /usr/bin/ptxas 对 8.4 资产全报
  "Unsupported .version"，而驱动 JIT 正常）。离线校验需装 CUDA 13 ptxas
- **修正路径**：手改 PTX 不是常规操作；资产问题应回溯到 compute-cuda 上游
  `kernels/gomlx/*.cu` 源码重新编译，或按 ABI 契约重产对应 module
- PTX ISA 文档（docs.nvidia.com/cuda/parallel-thread-execution/）仅在核对
  指令语义/入口签名时查阅，本仓库不手写 PTX、不抄录其语法

## 内嵌内核 ABI 契约（冻结于 compute-cuda v0.1.10 快照）

- `ElemVMProgram`（536B）/`ElemVMPtrs`（144B）/`ElemVMMultiBatch`（2224B）/
  `ReduceSpec`（528B）逐字节布局以 `elem_vm_core.cuh` + `elem_vm_specs.go` 为准，
  Go 侧镜像在 internal/gpu/vm.go、reduce.go，init 哨兵断言兜底
- `transpose_tiled_bN`：block (32,8,1)，grid (ceil(cols/32), ceil(rows/32), batch)，
  out[b,c,r]=in[b,r,c]（实证自 compute-cuda exec_shape.go）

## 已实证的坑（勿重复踩）

1. **CUDA context 是 OS 线程局部的**，Go goroutine 会迁移线程 → 所有 driver 调用
   必须过 withCtx（LockOSThread + cuCtxSetCurrent），否则随机
   CUDA_ERROR_INVALID_CONTEXT(201)
2. **libcuda/libcublas 有 legacy 与 _v2 双符号**：未带后缀的 cuMemAlloc 等是 32 位
   size 签名，Go 传 uint64 参数损坏 → 201。必须绑 `cuMemAlloc_v2`/
   `cuMemFree_v2`/`cuMemcpyHtoDAsync_v2`/`cuMemcpyDtoHAsync_v2`/`cublasSgemm_v2`/
   `cublasDgemm_v2`；`cuMemsetD8Async`、`cuStreamCreate` 无 legacy 分叉用原名。
   可用 `nm -D libcuda.so.1` 核对
3. **cuBLAS op/ld 约束硬校验**（status 7）：row-major 映射下 base=!trans 用 op=N、
   ld=行长；trans 用 op=T、ld=内维 k；`transA && m<k` 无解，物理转置兜底
   （internal/gpu/cublas.go 注释含实验标定）
4. PTX 冻结 compute_75：低于 Turing 的 GPU 驱动拒绝 JIT（Init 里查 capability，
   <7.5 报 ErrGPUNotAvailable）；新架构由驱动前向兼容（sm_86 实证）
5. module 常驻不 unload（连续 load/unload 会触发 201）

## 验证环境

- 本机 GTX 970（sm_52）：测试自动 skip（预期）
- 远端 pana@192.168.1.175：4×RTX 3090（sm_86），go 在 /usr/local/go/bin，
  `GOTOOLCHAIN=auto CGO_ENABLED=0 go test ./internal/gpu/`（需 sshpass 同步
  internal/gpu/ 后远端构建）
