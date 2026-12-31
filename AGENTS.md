# gotorch 开发约定（AGENTS）

面向在本仓库工作的 AI agent 与人类贡献者的硬性约定。

## 依赖

- **零第三方依赖**：只允许 Go 官方标准库（`std`）。
- `golang.org/x/*` 视为官方库，允许使用。
- **例外：`github.com/ebitengine/purego`**（仅限 `internal/gpu`）：CGO-free 动态
  加载 libcuda/libcublas 所必需；替代方案是自写 ~300 行高风险 dlopen/dlsym
  syscall 桥接。
- 不使用 CGO、不调用 libtorch / BLAS 等外部库；默认纯 Go 构建。

## 命名与风格

- 遵循 Effective Go、Go Code Review Comments；提交前 `gofmt -l .` 必须为空。
- 文件名全小写，单词用下划线：`tensor.go`、`linear.go`、`matmul_amd64.go`。
- **禁止批次/序号/日期后缀**（`_batch11`、`_w27`、`_extra`、`_v2` 等）——文件名=领域名；新算子并入既有领域文件，无对应领域才以领域名新建；交付前 `ls *.go` 自查。
- 导出标识符用 PascalCase 并附 doc comment；非导出用 camelCase。
- 缩写词保持一致大小写：`URL`、`ID`、`API`（不是 `Url`/`Id`）。
- 单方法接口用 `-er` 后缀（如 `Optimizer` 例外按语义命名）。
- 错误处理：哨兵错误用 `var ErrXxx = errors.New(...)`；包装用 `fmt.Errorf("...: %w", err)`；聚合用 `errors.Join`。
- 接收器命名短且在同文件内一致（`t *Tensor`）。

## 现代 Go 语法（Go 1.23+）

- 优先使用标准库泛型容器：`slices`、`maps`、`cmp`，不手写等价循环。
- 迭代器用 `iter.Seq` / `iter.Seq2` 与 `range over func`。
- 内置 `min` / `max` / `clear` 代替手写实现。
- 泛型数值约束可用仓库内定义或 `golang.org/x/exp/constraints`：

```go
type Float interface {
	~float32 | ~float64
}
```

- 泛型方法（Go 1.27+ 支持，已在 go1.27.0 实测）：优先在泛型类型上声明带类型参数的方法：

```go
func (t *Tensor[T]) Map[U any](f func(T) U) *Tensor[U]
```

## 构建与性能

- 默认构建必须是纯 Go：`go build ./...` 无任何特殊环境即可通过。
- 可选 SIMD 加速：`GOEXPERIMENT=simd go build ./...`（Go 1.26+ 实验）。
  - 使用 `simd` 包的代码放独立文件，与纯 Go 回退实现一一对应；
  - 关闭实验时功能完整，只是走慢路径。
- 平台特定内核用文件名后缀：`*_amd64.go`、`*_other.go`。
- 性能敏感代码须有基准测试（`go test -bench`）佐证快路径收益。
- **优化共通性**：内核优化不得为某个下游库/某类网络做特例。改进必须以
  张量形状与布局的一般规则表达（如「行主 b 的小 m 大 n GEMM 走输出 2D
  切分」「连续大张量逐元素并行」），对所有合法形状正确且在容差契约内；
  形状阈值写成通用启发式并在注释给出依据（如并行分块下限=微内核行组宽）。
  基准须覆盖多种形状族（GEMM/conv/池化/逐元素/归约），不许只对单一
  工作负载调参。
- **数值契约：容差制**。
  数值验证 = parity sweep 容差分级（对齐 torch 语义）：CPU/跨后端对拍
  rtol 2e-5·atol 1e-5；训练链 golden rtol 1e-4·atol 1e-4（梯度类放大到
  rtol 1e-3）；差异必须显式写在用例里。FMA/多累加器/f64 中间/近似数学
  快路径均可在容差内使用。确定性训练如需逐位复现，用 GPU 驻留链——其
  确定性由固定内核序列保证，而非 CPU 位级。内核替换或累加序变更时跑
  parity sweep + goyolo 全版本 golden 确认容差内，并在 commit 注明。
- **容差内 ≠ 训练等价**：累加序变化产生的逐元素舍入差（1e-4 级）经
  多步 SGD 混沌放大可到梯度 norm 8-20%、小范数抵消参数 5-8 倍、元素级
  符号翻转——训练门对这类模型的逐元素轨迹界不可达，门容差只能按实测
  噪声地板标定。训练等价的判据是双门：①单步内核逐元素容差（对照独立
  f64 参照，非生产同构参照）；②端到端训练 mAP 同带 + loss 轨迹同带
  （同 seed 同数据双内核对训对评）。
- 基准循环用 `b.Loop()`（Go 1.24+），不用 `for i := 0; i < b.N; i++`。
- 纯计数循环用 range over int（`for i := range n`，Go 1.22+），不用三段式 for。
- **算子双形态**：每个算子同时提供张量方法与包级函数（对齐 torch 的 `A.add(B)`/`torch.add(A,B)`），共享同一内部实现；新算子落地时两种形态同步提供。
- 泛型调用实参已携带类型时省略显式类型实参（`record(g, a, b)` 不写 `record[T](...)`）；无 T 实参可推断时（`arith[T]()`、`Zeros[T]`）仍需显式。

## 测试与验证

- **不要在本机跑全量 CPU 测试套**（`go test ./...`、大范围包测试）：会把本机开发卡死。
  本机只做 `go build ./...`、`go vet ./...` 与单个包的定点测试；全量测试在多核远端测试机执行
  （机器与凭据属私有环境配置，不入库）。
- 表驱动测试（table-driven）为默认风格。
- 数值结果与参考实现（PyTorch）对比时，容差显式写在用例里。
- GPU 驻留算子：前向与 backward 都须过 hook，backward 必须显式处理
  驻留梯度（`g.Impl.Dev != nil`，训练链上游 loss 产驻留梯度）；测试须含
  「驻留 loss→算子→Backward」链式场景——仅 Backward(host seed) 的对拍
  不算数，真实训练链会 panic（见 gpu/dispatch.go 头注释约定）。
- 数值参考可对照真实 PyTorch（本地私有环境，配置细节不入库；版本以当时安装为准）。
- 期望值优先用该 torch 生成，再写死进测试并注明来源。
- **差分对拍 golden parity**（配套差分参考生成器（私有工作区）产出，格式见其
  schema 文档）：`go test -run TestParityGolden` 跑 probe 快档
  （<64²，golden 路径由 `PARITY_GOLDEN` 环境变量提供
  （不入库）；未设置或不可用即 skip 不算失败）；`PARITY_FULL=1` 跑全量含 640² real 档。
  golden 不入库（约 9.3 GB）。640² 驻留逐层门禁：`go test ./gpu -run
  TestLayerParity640`（宿主 vs 设备逐层对拍，需 GPU）。
- 每个 PR 至少通过：`gofmt -l .`（空）、`go vet ./...`、`go test ./...`。

- **文档与注释铁律**：文档与代码注释只描述**当前行为**，禁止写入历史过程
  说明（生效日期、"替代原 X"、"曾为/曾是 Y"、"修复于 Z"、阶段与批次编号等）。
  历史记录归 commit message 与 CHANGELOG；修改文档/注释时同步清除被替代的
  旧表述，保持自洽与最新。讣告式对比表（"X 已被 Y 替代"）一律改写为 Y 的
  现状描述。

## 目录

- `docs/`：设计与使用文档。

## 环境变量政策

env 只保留两类：

- `GOTORCH_DEBUG`：初始调试分档（debug.go init 读一次；运行时走 API）。
- `PARITY_GOLDEN` / `PARITY_FULL`：差分对拍 golden 路径与全量档开关（测试面）。

其余诊断/行为开关一律走 API（`SetTrace` / `SetAllocDiagnostics` /
`SetLaunchSync` / `SetCublasLtEnabled` / `SetOwnGemmAllForTest` 等接线
函数），不设 env。新功能默认启用不设开关；测试面行为走 API（如
`SetOwnGemmAllForTest`），实验性开关结案后随代码一起删除（POOL /
ENGINE_RELEASE / LIVENESS / OWN_GEMM / NO_LT / DETACH_LOSS / V2_FREEZE_BN
/ V4_LOSS_GPU 均已按此处置）。

## Cloned Dependency Source

Read-only dependency source repositories are available under
`.slim/clonedeps/repos/` for inspection. Do not edit these clones.

- `.slim/clonedeps/repos/gonum__gonum/` - `github.com/gonum/gonum` at `v0.18.0`；纯 Go + Go 汇编 sgemm（64×64 块 + 向量化 axpy 内核）参考——gotorch mmParallel 的 axpy 块内核（axpy_amd64.s）内嵌自其 `internal/asm/f32/axpyunitary_amd64.s`。
