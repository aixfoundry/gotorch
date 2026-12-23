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

内嵌 PTX 资产清单（`internal/gpu/ptx/`，测试 TestPTXAssetsPresent 覆盖加载）：

- `gen_conv_pool_bn.ptx` — compute-cuda v0.1.10 快照（133 内核，conv/pool/bn 域）
- `gen_conv_grad.ptx` — 自有 MIT 内核，源码在 `ptx/src/conv_input_grad.cu`
  （标准 conv 输入梯度 scatter，atomicAdd；离线 nvcc 12.0 编译）
- 其余 gen_*.ptx — compute-cuda 快照（elem_vm / reduce / shape / unary /
  binary / convert / bootstrap）

逐字节布局契约：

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
6. **cudaMalloc 不清零**：显存分配是垃圾值起步。优化器动量状态若不显式
   memset，更新方向从垃圾起步被静默毁掉——`ZerosResident` 必须 memset
   （748d295 调试实证）
7. **Builder Emit 自动分配寄存器会静默耗尽**：内核程序寄存器上限 16，
   Adam 融合程序 4 输入 + 7 常量 + 临时需 15/16，Emit 自动分配要 23 个，
   alloc 失败回卷寄存器 0 → 静默垃圾输出（不报错）。必须用 EmitInto/
   LoadConstInto 手工分配（748d295 调试实证）
8. **compute-cuda 的 col2im_2d_nchw 是 transposed-conv 专用**（stride =
   input dilation 语义，conv_pool_bn.cu 源码核实），不可用于标准 conv
   backward——标准 conv 输入梯度走自有 scatter 内核 conv_input_grad.cu
   （gen_conv_grad.ptx，atomicAdd）（2ec7989）
9. **Conv2D 内核标定参数易反**：bias 广播 DIV_MOD 参数应为
   (i/(OH·OW))%cOut（初版误用 (i/W)%C）；db 首次归约是行归约（初版
   归约轴用反）（2ec7989 调试实证）
10. **MSELoss 语义核对**：root 层前向曾返回 sum 而非 mean（梯度差 n 倍），
    上层读出后手除掩盖了错误——融合 GPU 分发后此类语义必须在算子层
    就位（d18c575 调试实证修复）

## GPU 分发钩子（GPUHook）约定

root 算子（MatMul/Add/Relu/MseLoss/SGDStep/AdamStep/Conv2D*）经
gpu_hook.go 的 GPUDispatch 分发，nn/optim 零改动接入（d18c575/748d295/
2ec7989）。红线约定（gpu_hook.go 注释为准）：

- **无操作数驻留 → 回落 CPU**（handled=false），GPU 与 CPU 路径可混跑
- **任一操作数驻留而不支持 → error**：拒绝静默错值，绝不把驻留张量漏进
  读 Data 的 CPU 内核
- `Tensor.Data()` 遇驻留张量 panic（Data 为 nil，CPU 侧消费方此前会
  静默 no-op 循环零次）（748d295）
- 仅 f32：内核资产 v1 只覆盖 float32 域；非朴素超参（SGD momentum 之外的
  Adam wd/amsgrad/maximize）显式 panic，不做静默 CPU 回落
- 宿主操作数自动 H2D 暂存；视图构造传播 Dev 字段（转置视图保持驻留）；
  `Item()` 驻留标量 D2H（Fit 每 step 读 loss）；`gpu.ToDevice` 模块参数
  递归就地驻留（训练循环前一次调用）

### 确定性与随机数

参数初始化用 nn/initx 包内独立 RNG（defaultRNG），与 root 生成器
（ManualSeed/GetRNGState，torch.manual_seed 语义）是两条独立流：跨 run
复现确定性须调 `initx.SetSeed`，只 ManualSeed 不钉住初始化（d18c575
测试实证两处都钉）。DefaultRNG 仅供 initx 分裂前已消费该流的老模块
（如 Dropout mask）续用。

## 异步执行模型（033afbc）

每 op `cuCtxSynchronize` 已去除：内核与 cuBLAS 全部 stream 0 排队按序
执行，同步点收敛到 H2D/D2H 阻塞拷贝（Go 切片生命周期天然安全）。
后果：**内核错误归因点后移**——launch 本身不再同步报错，错误要到下一个
阻塞拷贝处才显现，调试时勿按 launch 位置归因。cuMemFree 对在用显存
驱动延迟回收，无 use-after-free。RTX 3090 实测各 op 时延 -26%~-46%。

## 端到端验收结论（08b3037）

TestFitGPUCNN：train.Fit + Sequential(Conv2d 3×3 pad1 → Relu → Flatten →
Linear) + MseLoss + SGD，60 epochs 全循环 GPU 执行（conv im2col/GEMM/
bias 前向、scatter/GEMM/双归约反向、逐元素、优化器、loss 读取）。
RTX 3090 验证：gpu final 3.58982e-05 vs cpu 3.58983e-05（相对差 2.7e-6），
双侧收敛阈值 <1e-3 全过。Relu 已解除 1D/2D 秩限制（逐元素 op 与秩无关，
连续性守卫已有）。此前 MLP 级验收（d18c575）：300ep 收敛 1.5e-9，
gpu/cpu 相对差 8.8e-7。

## 验证环境

- 本机 GTX 970（sm_52）：测试自动 skip（预期）
- 远端 pana@192.168.1.175：4×RTX 3090（sm_86），go 在 /usr/local/go/bin，
  `GOTOOLCHAIN=auto CGO_ENABLED=0 go test ./internal/gpu/`（需 sshpass 同步
  internal/gpu/ 后远端构建）


## PTX 供给政策（.cu 为生成源，embed 只嵌 .ptx）

全部内嵌 .ptx 均可溯源到仓库内 .cu：
- `ptx/src/`：全部生成源同层——自有内核 .cu（MIT：conv/pool 输入梯度 scatter）与 compute-cuda v0.1.10 逐字 vendor 的快照 .cu（Apache-2.0，逐字含许可证头，内容零修改）与依赖头文件（common/conv_epilogue/elem_vm_core.cuh）并列，区分与编译验证记录见 src/README.txt；committed 快照 .ptx 为上游构建（nvvm CL-34097967，.version 8.4，已全量对拍验证），本地重编得 .version 8.0（nvcc 12.0），替换前须跑全部 GPU 对拍
- embed 只嵌 .ptx；.cu 不进二进制
- 重编：`go generate ./internal/gpu/ptx`（需 nvcc 12.x 机器）
- 需要改快照内核语义：按需 fork 单个 .cu（标注来源与差异），不要全量盲目重编——快照是已验证状态
- 触发全量重编的条件：环境驱动过旧不认快照 `.version 8.4`（目前驱动 JIT 无此问题）
