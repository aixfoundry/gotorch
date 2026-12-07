# 自动求导（PyTorch → gotorch）

> 事实来源：`torch/csrc/autograd/`、`tools/autograd/derivatives.yaml`（本地快照）。

## PyTorch 机制

### 计算图结构

- `Node`（`torch/csrc/autograd/node.h`）：`next_edges_`（梯度流向的下游）、`input_metadata_`（输出的 shape/dtype/device）、`sequence_nr_`（全局递增定序）、虚函数 `apply(variable_list) -> variable_list` 即 backward 计算。
- `Edge`（`edge.h`）：`{fn *Node, inputNr uint32}`——指向下游 Node 及其输入槽位。
- `AutogradMeta`（`variable.h`）：`grad_`、`grad_fn_`（非叶）、`grad_accumulator_`（叶，惰性创建的 AccumulateGrad）、`requires_grad_`。判定：`requires_grad = requires_grad_ || grad_fn_ != nil`。

### 前向建图

- 生成的 Autograd kernel（模板 `tools/autograd/templates/VariableType.cpp`）对每个 op 执行同一骨架：
  1. `compute_requires_grad = GradMode && 任一可导输入 requires_grad`
  2. false → 直接 redispatch 后端 kernel（零开销）
  3. true → 创建 `XxxBackward` Node、保存需要的输入/输出（SavedVariable）、对每个输出 `rebase_history(output, edge)` 挂 grad_fn
- `SavedVariable`：反向所需前向张量快照，带 `saved_version_`（配合 TensorImpl 版本号检测 inplace 修改失效）。

### 引擎执行（`engine.cpp`）

- `execute` 构造 `GraphTask`：从 roots 反向遍历数**每个节点的未完成依赖数**；worker 从就绪队列取 NodeTask → `apply` → 输出沿 `next_edges_` 分发，多源梯度在 `not_ready_`（InputBuffer）聚合，依赖数归零才入队。
- **纯 CPU 图 = 调用者线程单线程执行**（无额外线程）。
- 梯度落地：`AccumulateGrad`（叶变量专属 Node）把梯度累加进 `Tensor.grad_`。
- **高阶导**（`create_graph`）：反向执行期间保持 GradMode，反向 op 再次建图；`derivatives.yaml` 的 `result:` 公式给出双反向。

### 梯度公式（derivatives.yaml，路径在 tools/autograd/ 非 ATen/native）

每条 = schema 行 + 每个可导输入一行公式，可引用 `result`（前向输出经 SavedVariable 回放）：

```yaml
add.Tensor:  self: grad;  other: grad * alpha
mm:          self: mm(grad, mat2.T);  other: mm(mat1.T, grad)
exp:         self: grad * result
relu:        self: threshold_backward(grad, result, 0)
```

由 `tools/autograd/gen_autograd.py` 渲染为 `XxxBackward: Node` 子类（生成代码）。**公式本身是手写 backward 的正确性对照表**。

## gotorch 设计

```go
type Node struct {
	NextEdges []Edge
	InputMeta []TensorMeta // 每个输出的 shape/dtype，用于形状校验
	Apply     func(grads []*Tensor) []*Tensor
}
type Edge struct {
	Fn       *Node
	InputNr  uint32
}

type AutogradMeta struct {
	Grad         *Tensor // 惰性分配
	GradFn       *Node   // 非叶
	RequiresGrad bool
	Version      int     // SavedVariable 失效检测，首版只留 int
}
```

- **建图时机与 PyTorch 一致**：前向每 op 判断「GradMode && 任一输入 RequiresGrad」→ 挂 Node；否则纯算。
- **引擎砍成单线程就绪队列**：依赖计数 map + 梯度聚合 map + FIFO（按序入队即可，seqNr 可省）；调用者 goroutine 执行。砍掉 per-device 线程池、reentrant、stream 同步。
- **AccumulateGrad 单独一个 Node 类型**，apply 时 `grad = grad + g`。
- **环引用无忧**：Node↔Tensor 双向引用在 C++ 靠 release_resources 手动破环，Go GC 直接收集环——不需要等价机制。
- **初版范围**：一阶导；`view + inplace + grad` 组合不支持（无 DifferentiableViewMeta/CopySlices）；`create_graph` 高阶导不做（公式已存档在 derivatives.yaml 对照表里，需要时再转录 `result:` 公式）。
- 核心 backward 集手写（~30 个 op），逐条对照 derivatives.yaml 原文与 PyTorch 数值结果验证。
