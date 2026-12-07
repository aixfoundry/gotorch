# gotorch 开发约定（AGENTS）

面向在本仓库工作的 AI agent 与人类贡献者的硬性约定。

## 依赖

- **零第三方依赖**：只允许 Go 官方标准库（`std`）。
- `golang.org/x/*` 视为第三方，未经明确批准不得引入。
- 不使用 CGO、不调用 libtorch / BLAS 等外部库；默认纯 Go 构建。

## 命名与风格

- 遵循 Effective Go、Go Code Review Comments；提交前 `gofmt -l .` 必须为空。
- 文件名全小写，单词用下划线：`tensor.go`、`linear.go`、`matmul_amd64.go`。
- 导出标识符用 PascalCase 并附 doc comment；非导出用 camelCase。
- 缩写词保持一致大小写：`URL`、`ID`、`API`（不是 `Url`/`Id`）。
- 单方法接口用 `-er` 后缀（如 `Optimizer` 例外按语义命名）。
- 错误处理：哨兵错误用 `var ErrXxx = errors.New(...)`；包装用 `fmt.Errorf("...: %w", err)`；聚合用 `errors.Join`。
- 接收器命名短且在同文件内一致（`t *Tensor`）。

## 现代 Go 语法（Go 1.23+）

- 优先使用标准库泛型容器：`slices`、`maps`、`cmp`，不手写等价循环。
- 迭代器用 `iter.Seq` / `iter.Seq2` 与 `range over func`。
- 内置 `min` / `max` / `clear` 代替手写实现。
- 泛型数值约束定义在仓库内（标准库没有 constraints 包，禁用 `golang.org/x/exp/constraints`）：

```go
type Float interface {
	~float32 | ~float64
}
```

- **注意**：Go 的方法不能声明自己的类型参数。泛型以「泛型类型 + 包级泛型函数」表达，例如 `func Add[T Float](a, b *Tensor[T]) *Tensor[T]`；不要尝试写 `func (t *Tensor[T]) Map[U any](...)`——无法编译。

## 构建与性能

- 默认构建必须是纯 Go：`go build ./...` 无任何特殊环境即可通过。
- 可选 SIMD 加速：`GOEXPERIMENT=simd go build ./...`（Go 1.26+ 实验）。
  - 使用 `simd` 包的代码放独立文件，与纯 Go 回退实现一一对应；
  - 关闭实验时功能完整，只是走慢路径。
- 平台特定内核用文件名后缀：`*_amd64.go`、`*_other.go`。
- 性能敏感代码须有基准测试（`go test -bench`）佐证快路径收益。

## 测试与验证

- 表驱动测试（table-driven）为默认风格。
- 数值结果与参考实现（PyTorch）对比时，容差显式写在用例里。
- 每个 PR 至少通过：`gofmt -l .`（空）、`go vet ./...`、`go test ./...`。

## 目录

- `docs/`：设计与使用文档。
