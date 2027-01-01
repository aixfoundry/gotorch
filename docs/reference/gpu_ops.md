# 算子支持矩阵（CPU / GPU）

> CPU 列：全部已实现算子（见 [ops.md](ops.md)，2067/2599）均 ✓。
> GPU 列按域给支持级别；**GPU 单一事实源 = 根包 `GPUDispatch`**
> （gpu_hook.go，26 个 hook，gotorch/gpu 包 init 注册）。本文档的
> GPU 列与该结构体逐字段对应，由 `TestGPUDispatchDocSync` 钉住——
> hook 增删必须同步本文档。

## 契约

- **GPU 仅 f32**：内核资产只覆盖 float32 域；其它 dtype 无 GPU 路径。
- **显式 opt-in**：`gpu.Resident(x)` / `gpu.ToDevice(&model.Module)` 驻留后
  GPU 算子经 hook 自动接管；无驻留操作数 = 纯 CPU。
- **红线**：任一操作数驻留而算子不支持 → **显式报错**，绝不静默回落 CPU
  错算（读 `Data()` 的 CPU 内核对驻留张量直接 panic 守卫）。
- 标记含义：**✓** = GPU 内核（f32 驻留直走）；**⚠** = 受限（条件注明，
  条件外按注明行为回落/报错）；**↺** = CPU 中转（H2D → CPU 内核 → D2H，
  值正确但有一次往返）；**✗** = 驻留显式报错。

## 逐元素与激活

| 算子族 | CPU | GPU | 说明 |
|---|---|---|---|
| Add / Sub / Mul / Div | ✓ | ⚠ | GPU：Add 支持同形与 (m,n)+(n) 行广播；Mul/Sub/Div 仅同形（广播回落报错） |
| AddTo/SubTo/MulTo/DivTo（out= 形态） | ✓ | ✗ | |
| Relu | ✓ | ✓ | |
| Sigmoid / Tanh / SiLU / Softplus / GELU | ✓ | ✓ | Unary 融合族（含反向融合内核） |
| LeakyRelu | ✓ | ✓ | slope 融入程序常量 |
| 其余逐元素数学（Exp/Log/Sqrt/Pow/Abs/Sign/Floor/… 700+） | ✓ | ✗ | 驻留报错 |
| ClampMin | ✓ | ✓ | OpMax 融合，min 融入常量；反向 x>min 掩码 |
| Clamp / ClampMax | ✓ | ✗ | |

## Softmax

| 算子族 | CPU | GPU | 说明 |
|---|---|---|---|
| Softmax / LogSoftmax（2D 最后一维） | ✓ | ✓ | |
| Softmax（其它维数/维度） | ✓ | ↺ | CPU 中转 |
| LogSumExp 等派生 | ✓ | ✗ | |

## 归一化

| 算子族 | CPU | GPU | 说明 |
|---|---|---|---|
| BatchNorm2d（fwd+bwd，train/eval） | ✓ | ✓ | running 统计驻留时设备侧按 momentum 混合 |
| LayerNorm（最后一维） | ✓ | ✓ | w/b 可 nil（无仿射）；反向宿主 f64 计算后驻留返回 |
| GroupNorm / InstanceNorm | ✓ | ✓ | InstanceNorm = G=C 特例 |
| RMSNorm | ✓ | ✓ | |
| 其余 Norm（LocalResponseNorm 等） | ✓ | ✗ | |

## 卷积与池化

| 算子族 | CPU | GPU | 说明 |
|---|---|---|---|
| Conv2d fwd / bwd | ✓ | ✓ | NCHW f32，groups 支持 |
| ConvTranspose2d fwd / bwd | ✓ | ✓ | 含 JVP 切线核 |
| Conv2d+BN+SiLU 推理融合 | ✓（逐层） | ✓ | 单内核 conv + BN 折叠 + SiLU |
| MaxPool2d / AvgPool2d | ✓ | ⚠ | dilation=1（d≠1 驻留报错、宿主回退 CPU）；avg 需常量 count |
| MaxUnpool2d / 池化 WithIndices | ✓ | ✗ | |
| Conv1d/3d、ConvTranspose1d/3d、Pool1d/3d、自适应/分数池化 | ✓ | ✗ | 驻留报错 |
| Upsample（nearest/bilinear） | ✓ | ↺ | CPU 中转（H2D→算→D2H） |
| Pad（反射/复制/常数） | ✓ | ↺ | 前向 CPU 中转；反向驻留梯度走 Fetch 中转 |

## 归约与统计

| 算子族 | CPU | GPU | 说明 |
|---|---|---|---|
| Sum / Mean（全量或单维） | ✓ | ✓ | 全量出 0-dim 标量；单维出去维形状；反向广播填充驻留 |
| Max / Min | ✓ | ↺ | D2H round-trip（保 torch NaN/平局语义） |
| Argmax / Argmin | ✓ | ✗ | 无内核，驻留显式报错 |
| 其余归约（Var/Std/Norm/Cumsum/Sort/TopK/Unique/直方图…） | ✓ | ✗ | |

## 损失函数

| 算子族 | CPU | GPU | 说明 |
|---|---|---|---|
| MSELoss | ✓ | ⚠ | Mean 归约（融合单内核）；Sum/None 回落 CPU |
| CrossEntropyLoss | ✓ | ⚠ | Mean 归约；Sum/None 回落 CPU |
| BCEWithLogits / L1 / SmoothL1 / Huber / KLDiv | ✓ | ⚠ | Mean 归约融合内核；Sum/None 驻留守卫报错 |
| 其余损失（20+ 族：Triplet/CTC/Margin/…） | ✓ | ✗ | |

## 索引与嵌入

| 算子族 | CPU | GPU | 说明 |
|---|---|---|---|
| Embedding（fwd gather + bwd scatter-add） | ✓ | ✓ | indices 宿主/驻留均可 |
| IndexSelect（dim 0） | ✓ | ✓ | 前向 gather；反向确定性 scatter-add（重复索引按索引序累加） |
| IndexGather / IndexScatterAdd | ✓ | ✓ | reorg / space-to-depth / unfold 驻留前向与反向的底层 |
| Narrow / Slice / Reshape / Transpose 等视图族 | ✓ | ✓ | 零拷贝视图跟随驻留（不落内核）；跨 stride 段按需物化 |
| 高级索引（index_put/gather 任意维、masked_scatter） | ✓ | ✗ | |

## 优化器

| 算子族 | CPU | GPU | 说明 |
|---|---|---|---|
| SGD（momentum/nesterov/wd/clip 预缩放） | ✓ | ✓ | gs 项 = clip_grad_norm_ 等价；dampening≠0 不内建 |
| Adam / AdamW（vanilla + decoupled wd） | ✓ | ✓ | coupled L2 / amsgrad / maximize ✗ |
| 其余优化器（11 类）+ LBFGS | ✓ | ✗ | 驻留报错 |
| ClipGradNorm | ✓ | ✓ | 驻留梯度 D2H 取范数，缩放设备侧 |

## 随机与 Dropout

| 算子族 | CPU | GPU | 说明 |
|---|---|---|---|
| Dropout（训练态 inverted） | ✓ | ✓ | 宿主采样掩码 H2D 后驻留乘 |
| Randn/Rand/ Randint 等 RNG 算子 | ✓ | ✗ | 采样在 CPU RNG 流，结果 H2D 可用但内核不驻留 |

## 其它域

| 域 | CPU | GPU | 说明 |
|---|---|---|---|
| linalg（分解/求解） | ✓ | ✗ | |
| FFT | ✓ | ✗ | |
| special | ✓ | ✗ | |
| ONNX 导出 | ✓ | — | trace 走已物化图，与设备无关 |
| 序列化（Save/Load/.pt/safetensors） | ✓ | ✓ | 驻留张量落盘自动 D2H |

## GPUDispatch 字段对照（单一事实源）

| Hook 字段 | 用户面算子 |
|---|---|
| `MatMul` | MatMul（2D·2D，b 允许转置视图） |
| `Add` | Add（同形 / 行广播） |
| `Binary` | Mul / Sub / Div（同形） |
| `Relu` / `LeakyRelu` / `Unary` | Relu、LeakyRelu、Sigmoid/Tanh/SiLU/Softplus/GELU |
| `SoftmaxLastDim` | Softmax / LogSoftmax（2D 最后一维） |
| `Reduce` | Sum / Mean（Max/Min 经 FetchToHost round-trip） |
| `MseLoss` | MSELoss（Mean） |
| `CrossEntropy` | CrossEntropyLoss（Mean） |
| `ElemLoss` | BCEWithLogits / L1 / SmoothL1 / Huber / KLDiv（Mean） |
| `ClampMin` | ClampMin |
| `Pool2D` | MaxPool2d / AvgPool2d |
| `Conv2DForward` / `Conv2DBackward` | Conv2d fwd/bwd |
| `ConvTranspose2DForward` / `ConvTranspose2DBackward` | ConvTranspose2d fwd/bwd |
| `Conv2DBNSiluForward` | Conv2d+BN+SiLU 推理融合 |
| `BNForward` / `BNBackward` | BatchNorm2d |
| `LayerNorm` | LayerNorm |
| `GroupNorm` | GroupNorm / InstanceNorm |
| `RMSNorm` | RMSNorm |
| `Embedding` | Embedding |
| `IndexSelect` | IndexSelect（dim 0） |
| `IndexGather` / `IndexScatterAdd` | reorg / space-to-depth / unfold 驻留路径 |
| `DropoutTrain` | Dropout（训练态） |
| `SGDStep` | optim.SGD |
| `AdamStep` | optim.Adam / AdamW |
| `ResidentFromHost` / `FetchToHost` | CPU 中转（upsample/pad/softmax 派生维） |
| `AddInto` / `ZerosResident` / `SyncHook` | 引擎/优化器基建 |
| `Capturing` | CUDA Graph 捕获窗状态（图化训练） |

## 复现与验收

- 内核数值契约：parity sweep 容差分级（CPU/跨后端 rtol 2e-5·atol 1e-5，
  训练链 golden rtol 1e-4，梯度类 1e-3），见 AGENTS.md。
- GPU 链端到端验收：golden parity（probe+full 档）+ 逐层 640² 对拍 +
  YOLO 全版本训练链，见 goyolo docs/bench_matrix.md。
