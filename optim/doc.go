// Package optim provides PyTorch-style optimizers transcribed from
// torch/optim (Python side is the semantic authority; see
// docs/architecture/05-optim.md).
//
// Contents: the Optimizer interface (the group-based optimizers implement it;
// LBFGS is exempt — its Step requires a closure), ParamGroup (defaults
// inheritance per optimizer.py), SGD (momentum/dampening/nesterov/weight-
// decay/maximize), Adam and AdamW (bias correction, amsgrad, decoupled
// decay), plus lr schedulers and per-optimizer state serialization. It
// depends one-way on the root gotorch package (tensor + autograd).
//
// # Half 参数（Float16/BFloat16）
//
// torch CPU 接受 half 参数的优化器（2.4.0 探针：SGD/Adam/AdamW/Adagrad/
// RMSprop/Adadelta/Adamax/ASGD/NAdam/RAdam/Rprop 全族），状态张量跟参数
// dtype，标量状态（step/mu_product/eta/mu）保持 f32。计算是逐 op 混合形态：
// f32 域算术、half 存储（每个 TensorIterator op 结束 RNE 回写）；本实现按
// 同一 op 序列逐 op decode→f32→encode，与 torch 位级对齐（optim/
// testdata/optim_half_pins.json，52 case 钉值）。实践推荐不变：half 训练
// 建议主参数用混合精度（f32 主权重 + half 前向），half 直接做可训练参数时
// 注意 half 的 ~3e-3 相对精度会放大动量累积误差——本实现 parity 口径是
// "与 torch CPU 同形态同位型"，不是"高精度"。LBFGS 仍限 realFloat。
package optim
