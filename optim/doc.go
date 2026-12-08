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
package optim
