# 张量核心（PyTorch → gotorch）

> 事实来源：`c10/core/`、`aten/src/ATen/`（本地快照，路径相对 PyTorch 仓库根）。

## PyTorch 内存模型

- **Storage 不懂形状**：`StorageImpl`（`c10/core/StorageImpl.h`）只有 `DataPtr + size_bytes + resizable`，纯字节数组。形状元数据全在 Tensor 上。
- **TensorImpl 关键字段**（`c10/core/TensorImpl.h`）：
  - `storage_`（共享数据块）、`sizes_and_strides_`（小维度内联、超出堆分配）、`storage_offset_`（**元素数**，非字节）、`numel_`（0-dim 默认 1）、`data_type_`（dtype 句柄）、`device_opt_`
  - 缓存位标志：`is_contiguous_`、`is_channels_last_` 等——元数据变更时重算一次，之后是 O(1) 读
  - `autograd_meta_`：可为 null（不参与求导的张量零开销）
- **多 Tensor 共享同一 Storage** 是 view 的基础：同 Storage、不同 offset/sizes/strides。约束：`storage.nbytes() >= (offset + numel) * itemsize`（`c10/core/TensorImpl.cpp:253`）。
- **所有权**：`intrusive_ptr` 侵入式引用计数贯穿 Tensor→TensorImpl→Storage。句柄拷贝是廉价的（共享 impl）。

## dtype（ScalarType）

- 全集 48 个值（`torch/headeronly/core/ScalarType.h` X-macro）：u8..u64、i8..i64、Half/Float/Double/BFloat16、Float8 系列、复数×3、Bool、量化与位类型。
- 元信息（itemsize、is_floating_point 等）是全局表 + 头文件内联 switch，**不是**每个 dtype 一个类型。

## strides / contiguity / MemoryFormat

- contiguous 判据（`c10/core/Contiguity.h:14`）：`stride[last]==1`，逐维 `stride[i] == stride[i+1]*size[i+1]`；`numel==0` 恒 true。
- `storage_offset_` 使 view 免拷贝。
- `MemoryFormat` 仅 4 值：Contiguous / Preserve / ChannelsLast / ChannelsLast3d。
- **广播只发生在元数据层**（`aten/src/ATen/ExpandUtils.cpp:17` `infer_size`）：右对齐 shape，从后往前逐维，缺省补 1；两维均非 1 且不等则报错；1 被覆盖。展开 = 广播维 stride 置 0，零拷贝。点位算子统一走 TensorIterator：对每个输出索引反算各输入偏移（天然兼容 stride=0）。

## gotorch 设计

```go
// DType 是编译期 dtype 约束；运行时 dtype 信息由类型参数承载，无需 ScalarType 表。
type DType interface {
	~float32 | ~float64 | ~int32 | ~int64 | ~uint8 | ~bool
}

// Tensor 是轻句柄；impl 共享即 view 语义。
type Tensor[T DType] struct {
	impl *tensorImpl[T]
}

type tensorImpl[T DType] struct {
	data   []T    // 共享存储（等价 Storage），view 与父张量共享同一底层数组
	offset int    // storage_offset（元素数）
	sizes  []int
	strides []int
	numel  int
	contig bool   // 缓存位，setSizesAndStrides 时重算
	// autograd 相关字段见 03-autograd.md
}
```

- **泛型方法承载算子**（Go 1.27+）：`func (t *Tensor[T]) Add(other *Tensor[T], alpha T) *Tensor[T]`；跨 dtype 提升用包级泛型函数或显式 `To` 转换。
- **内核统一形态**：`out := op(dst, args...)` 三分法对应 PyTorch 的 `op` / `op.out` / `op_`；`out` 变体保留「复用 dst 避免分配」的价值。
- 广播内核 = 输出索引 → 各输入偏移的反算循环，天然支持 stride=0 展开，不需要独立 Expand 分配。
- 首版 dtype 只做 float32/float64/int64/bool；ScalarType 枚举仅序列化时需要（存档格式里写数字），届时再引入。
- MemoryFormat 首版只实现 Contiguous + Preserve；ChannelsLast 是另一组 stride 约定，可后补。
- Device 收窄为 CPU（字段预留，`index=-1` 语义不转录）。
- 特殊情形显式处理：0-dim（numel=1）、空张量（numel=0）、广播产生的 stride=0 只读语义。

## PyTorch 的互操作（numpy / matplotlib，转录参考）

机制不是接口声明，是三层：

1. **C 层内存共享（零拷贝核心）**
   - Tensor→numpy（`torch/csrc/utils/tensor_numpy.cpp:150-200`）：`PyArray_New` 直接包张量裸指针 `data_ptr()`，`PyArray_SetBaseObject` 以张量为 numpy 数组 base 保活内存。守卫：requires_grad 报错（先 detach）、conj/neg 位 resolve、非 CPU 先 `.cpu()`、stride 元素数→字节换算。
   - numpy→Tensor（同文件 `:240-270`）：`at::from_blob(data_ptr, sizes, strides, deleter)` 包外部内存，deleter 持 Py_INCREF 的数组引用；拒绝负 stride、要求本机字节序。
2. **Python 协议**：`Tensor.__array__` 使任何调 `np.asarray` 的库（含 matplotlib——它零 torch 专属代码，纯 numpy 消费者）自动支持张量；`torch/overrides.py` 的 `__torch_function__` 反向拦截 numpy 函数分发。
3. **DLPack**（`torch/utils/dlpack`）：跨框架（JAX/TF/CuPy）零拷贝 capsule，含 CUDA 显存。

**gotorch 对应**：Go 无统一数组生态，第 1 层机制近乎免费——slice 头即共享内存，`FromSlice(data []T)` 直接包调用方底层数组，等价 `from_blob`；`Data() []T` / `Sizes()` 暴露原始访问供适配器使用。gonum 等第三方适配放可选子包，核心保持零依赖（AGENTS.md）。
