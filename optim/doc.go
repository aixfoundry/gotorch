// Package optim provides PyTorch-style optimizers transcribed from
// torch/optim (Python side is the semantic authority; see
// docs/architecture/05-optim.md).
//
// Planned contents (P4): ParamGroup, SGD (momentum/dampening/nesterov/
// weight-decay), Adam/AdamW (bias correction, amsgrad). It depends one-way
// on the root gotorch package (tensor + autograd).
package optim
