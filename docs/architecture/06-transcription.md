# 转录映射与路线图

## 概念映射总表

| PyTorch | gotorch | 处理 |
|---|---|---|
| `at::Tensor` / TensorImpl / Storage | `Tensor[T]` 句柄 + 共享 `tensorImpl[T]` | GC 替代引用计数；view=共享 data 切片 |
| ScalarType（48 值） | 编译期 `DType` 泛型约束 | 首版 float32/64、int64、bool；枚举仅在序列化时引入 |
| DispatchKeySet / Dispatcher | `map[opName]kernel` + `GradMode` | 全砍多后端机制（02 分册） |
| native_functions.yaml（2599 ops） | 手写 ~30 个核心 op（`op`/`op.out`/`op_` 三分法） | 无 codegen |
| VariableType 自动建图 | kernel 外层统一建图包装（03 分册） | 手写同骨架 |
| derivatives.yaml | 手写 backward 的对照表 | 不生成代码 |
| Node / Edge / GraphTask / 引擎 | Node/Edge struct + 单线程就绪队列 | 依赖计数 + 梯度聚合，CPU 本就单线程 |
| SavedVariable + 版本计数 | 存 `*Tensor` + `Version int` | view+inplace+grad 组合初版不支持 |
| `nn.Module` 三字典 | struct 组合 + 显式 Register | `iter.Seq2` 遍历（04 分册） |
| optimizer state dict | 每优化器具名 state struct | Python 动态性静态化（05 分册） |
| TensorIterator 广播循环 | 输出索引→输入偏移反算循环 | stride=0 天然兼容 |

## 路线图

| 阶段 | 内容 | 验收 |
|---|---|---|
| **P1 张量核心** | `Tensor[T]`、view/reshape/transpose、广播、contiguous、点位算子（add/mul/exp/relu…）、matmul、reductions（sum/mean/max） | 数值对照 PyTorch；基准测试（AGENTS.md 要求） |
| **P2 自动求导** | Node/Edge/引擎/建图包装、核心 op backward 集、AccumulateGrad、no_grad | 与 PyTorch autograd 逐 op 数值对齐（容差写在用例里） |
| **P3 NN** | Module 基类、init、Linear/Dropout/BatchNorm2d/Conv2d、损失函数（mse/cross_entropy/bce/l1） | 小型 MLP/CNN 在固定种子下与 PyTorch 前向+梯度一致 |
| **P4 优化器** | SGD（momentum/nesterov/dampening/wd）、Adam/AdamW（bias correction、amsgrad） | 收敛曲线对照 PyTorch 同种子结果 |
| **P5 增强** | `GOEXPERIMENT=simd` 快路径（matmul/点位）、ChannelsLast、state_dict 序列化、更多 op | SIMD 与纯 Go 路径数值一致（AGENTS.md） |

## 明确不做（初版）

分布式（c10d）、CUDA/多设备、JIT/TorchScript、functorch/vmap、autocast、量化、forward-AD/高阶导、前向钩子、lr_scheduler、代码生成体系。需要时按 02/03 分册的「重引入条件」逐项评估。

## 不做的筛选标准

三项标准：**(a)** 是否属于纯 CPU 训练/推理核心闭环（张量→算子→autograd→nn→optim）；**(b)** 转录成本是否大于价值——尤其是否依赖 PyTorch 特有基础设施（Python 运行时、第三方内核库、代码生成）；**(c)** 是否阻塞前置阶段。逐项归因：

| 功能 | 结论 | 原因 |
|---|---|---|
| 量化 | 暂不做 | 收益全在底层内核（PyTorch 依赖 fbgemm/qnnpack/xnnpack），纯 Go 须手写 SIMD 内核才有意义，而 SIMD 排 P5；不阻塞 P1-P4。SIMD 建成后最有价值的后置项 |
| functorch/vmap | 暂不做 | 实现要求每 op 额外注册 batch rule，实现成本 ×2；批维度向量化可用 reshape+广播手动等价完成，属抽象糖非能力 |
| 前向 AD | 暂不做 | 服务 JVP/隐函数求导，训练/推理主路径不依赖；同样每 op 多一份公式（derivatives.yaml `result:`）。一阶反向导覆盖 95% 用例，公式已存对照表 |
| torch.compile/Dynamo | 结构性不做 | Python 字节码追踪解释器 + FX 图 + Inductor（生成 Triton GPU kernel）；Go 无字节码层可追，Inductor 价值在 GPU 代码生成。Go 等价物是 AOT 静态图优化/算子融合，属另立项目 |
| DataLoader | 不转录、Go 自建 | Python 生态设施（multiprocessing/pin_memory/sampler）；Go 对应物是 goroutine+channel，转录反而违背 Go 惯例；数据格式与框架正交，零依赖下不绑死格式 |

共性：除 torch.compile 外均有重引入条件；清单（ops.md/features.md）保留全部条目，便于追踪后续纳入。

## 包布局（已决策，P3 前执行）

- 根包 `gotorch`：tensor + autograd 一体（建图包装直接读写 `tensorImpl` 私有字段，拆开即循环依赖；PyTorch 靠 Dispatcher 解耦，本转录砍掉了该层）。
- 子包 `gotorch/nn`（P3）、`gotorch/optim`（P4）：单向依赖根包，对齐 PyTorch 的 `torch.nn`/`torch.optim` 导入结构。
- 根包需为子包导出自定义建图入口（对应 `torch.autograd.Function` 模式），供 nn 的 conv/batchnorm 等复杂算子挂 backward。

