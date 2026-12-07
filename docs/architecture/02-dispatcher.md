# 分发器（PyTorch → gotorch）

> 事实来源：`aten/src/ATen/core/dispatch/`、`c10/core/DispatchKey.h`（本地快照）。

## PyTorch 机制

- **调用路径**：`Dispatcher::call` → `DispatchKeyExtractor` 从参数张量 + TLS 提取 `DispatchKeySet` → `OperatorEntry::lookup(ks)` 按 key set 查 `dispatchTable_`（`std::array<KernelFunction, N>`）→ 调 kernel（boxed/unboxed 两态）→ 无匹配走 fallback。见 `Dispatcher.h`、`OperatorEntry.h`。
- **DispatchKey 分层**（`c10/core/DispatchKey.h`）：
  - 后端组件位：CPU/CUDA/Meta/XPU…
  - 功能 key：Dense/Sparse/Quantized/AutogradFunctionality/ADInplaceOrView/Functionalize/BackendSelect/Autocast…，可与后端位组合（AutogradCPU 等）
  - 别名 key：`Autograd`、`CompositeImplicitAutograd`、`CompositeExplicitAutograd`——注册时展开填表，运行时不出现
  - 优先级数值越大越高：Autocast > Autograd > ADInplaceOrView > 后端
- **注册**：`TORCH_LIBRARY(ns, m)` 定 schema、`TORCH_LIBRARY_IMPL(ns, Key, m)` 注册 kernel（`aten/src/ATen/core/library.h`）；`OperatorEntry` 按 key 存多份 kernel。
- **ADInplaceOrView**：inplace op bump `version_counter_`；view op 设置 DifferentiableViewMeta；其余 fallthrough。

## 复杂度归因

DispatchKeySet（64-bit 位集）+ TLS + per-backend 功能组合，全部服务于：多后端（CPU/CUDA/XPU…）、多模式（autocast/tracer/vmap/functionalize）、动态注册。gotorch 单 CPU 后端、无模式叠加、静态编译，这些前提都不存在。

## gotorch 设计

```go
// 前向 kernel 注册表：op 名 → 实现。Autograd 在 kernel 外层包装（见 03-autograd.md）。
var kernels = map[string]kernel{}
```

- 只保留两层概念：**前向实现**与**backward 函数**成对注册；GradMode 是包级开关（`no_grad`）。
- 每个算子一个函数族：`Add(dst, a, b)`（核心）、`t.Add(b)` / `t.Add_(b)`（便捷与原地包装），对应 PyTorch `op` / `op.out` / `op_` 三分法，但不需要 YAML 与代码生成。
- schema 校验（shape/dtype 检查）在各 kernel 入口手写，不建 schema 系统。
- **重引入条件**（写进代码注释的升级点）：出现第二个后端（GPU/Metal）时，把 `map[string]kernel` 换成 `map[OpKey]kernel`，OpKey = op × device；在此之前不做。
- view/inplace 的版本号机制不在本层，归 autograd（03 分册）。
