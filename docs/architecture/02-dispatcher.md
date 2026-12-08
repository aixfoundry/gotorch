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
// 无注册表：每个 op 一个类型化函数/方法，前向直调；Autograd 在入口统一包装（见 03-autograd.md）。
```

- 只保留两层概念：**前向实现**与**backward 函数**成对手写；GradMode 是包级开关（`no_grad`）。
- 每个算子一个函数族：`Add(dst, a, b)`（核心）、`t.Add(b)` / `t.Add_(b)`（便捷与原地包装），对应 PyTorch `op` / `op.out` / `op_` 三分法，但不需要 YAML 与代码生成。
- schema 校验（shape/dtype 检查）在各 kernel 入口手写，不建 schema 系统。
- view/inplace 的版本号机制不在本层，归 autograd（03 分册）。

## 决策记录：是否引入 Dispatcher 解耦（不引入，2026-12）

**问题**：能否复刻 PyTorch 的 Dispatcher，实现 tensor/autograd/后端解耦？

**结论**：不引入。当前用「编译期分发 + 泛型直调」，动态分发表只在明确需求出现时再评估。

### 若引入 Go 版 Dispatcher 的形态与代价

```
注册表: map[OpKey]Kernel    OpKey = {opName, dispatchKey(后端/模式)}
调用:   Dispatch("add", args...) → 查表 → boxed kernel
```

| 代价 | 说明 |
|---|---|
| 热点性能 | map 查找 + 接口虚调用 + 参数装箱（PyTorch 用 IValue，靠 codegen 拆回）；小张量点位算子耗时即调用开销；阻断内联，侵蚀 SIMD 快路径收益（Add≈8×） |
| 类型安全 | 注册表必须类型擦除（`any`+switch 或反射）；PyTorch 为补回这点付出整个 codegen（boxed→unboxed） |
| 样板量 | 每 op×key 注册点 + fallback 链 + schema 系统（PyTorch 上万行机制）；~50 个手写 op 直调短得多 |
| 可调试性 | 调用栈穿表，堆栈丢失 op 名 |
| 泛型不兼容 | 泛型方法无法进运行时注册表；后端选择已由 build tag 编译期分发覆盖（opsfast 钩子） |

### 收益侧归零的原因

Dispatcher 的四个存在理由 gotorch 均不存在：多后端（单 CPU）、多模式叠加（仅 no_grad 布尔）、2500+ 算子胶水生成（手写 ~50）、动态注册（静态编译）。

### 真需要解耦时的静态方案

- 包边界：接口倒置（根包定义 autograd meta 接口，autograd 实现），不需要 Dispatcher。
- 后端抽象：`Backend` 接口 / build tag 二选一（SIMD 已是雏形），静态绑定可内联。
- **重引入条件**：出现第二个真实后端（GPU/Metal）或第三方 op 扩展需求时，改为 `map[OpKey]Kernel`；在此之前不做。

## 决策记录 2：是否建 internal/aten 算子包（不建，2026-12）

**问题**：仿照 PyTorch 的 ATen，把算子收进独立的 `aten` 包解耦核心？

**结论**：不建。**Go 的方法必须定义在类型所在包**——`t.Add(b)` 这类方法式算子只能住在 `Tensor` 所在的根包；而独立 aten 包的 kernel 必然引用 `*Tensor`（反向 import 根包）→ 循环依赖。可建的前提是把 API 全面改为函数式（`aten.Add(a, b)`），用户将直接接触 aten 包——违背「PyTorch 用户从不接触 ATen」的体验（ATen 在 torch 里是 dispatcher+绑定层之下的纯内部层，Go 没有这层绑定机制）。

**根包增长的吸收手段**：领域文件收敛（W16 已做：batch 后缀清零，136→117 文件）；子包只收「纯消费导出 API」的领域（nn/optim 已拆）；阈值后优先迁移此类领域，内核与算子留在根包。

**重引入条件**：若未来决定整体切换函数式 API（`aten.Add(a,b)` 风格，如 torch.nn.functional 的 Go 形态），则 aten 包成立——届时按「Tensor 类型下沉独立 core 包 + 全算子函数化」一次性重构。

## 决策记录 2：是否建 internal/aten 算子包（不建，2026-12）

**问题**：仿照 PyTorch 的 ATen，把算子收进独立的 `aten` 包解耦核心？

**结论**：不建。**Go 的方法必须定义在类型所在包**——`t.Add(b)` 这类方法式算子只能住在 `Tensor` 所在的根包；而独立 aten 包的 kernel 必然引用 `*Tensor`（反向 import 根包）→ 循环依赖。可建的前提是把 API 全面改为函数式（`aten.Add(a, b)`），用户将直接接触 aten 包——违背「PyTorch 用户从不接触 ATen」的体验（ATen 在 torch 里是 dispatcher+绑定层之下的纯内部层，Go 没有这层绑定机制）。

**根包增长的吸收手段**：领域文件收敛（W16 已做：batch 后缀清零，136→117 文件）；子包只收「纯消费导出 API」的领域（nn/optim 已拆）；阈值后优先迁移此类领域，内核与算子留在根包。

**重引入条件**：若未来决定整体切换函数式 API（`aten.Add(a,b)` 风格，如 torch.nn.functional 的 Go 形态），则 aten 包成立——届时按「Tensor 类型下沉独立 core 包 + 全算子函数化」一次性重构。

## 决策记录 3：算子双形态（方法 + 包级函数，2026-12）

**对齐目标**：PyTorch 同一算子的多入口（`torch.add(A,B)` / `A.add(B)` / `add_` / out 变体）——一份实现（native_functions.yaml 的 variants 声明）经代码生成产出全部绑定。

**gotorch 形态**：同包薄包装即可实现同体验——每算子同时提供「张量方法」与「包级函数」，二者共享同一内部实现（一行为主的包装，无需代码生成）。裸 ATen 形态（`torch.ops.aten.*`）无对应需求，不实现。约定写入 AGENTS.md；新算子落地时两种形态同步提供。
