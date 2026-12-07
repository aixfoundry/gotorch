// Package nn provides PyTorch-style neural network modules transcribed from
// torch/nn (Python side is the semantic authority; see
// docs/architecture/04-nn.md).
//
// Planned contents (P3): Module base struct (parameter/buffer/child
// registration), init functions, Linear/Dropout/BatchNorm2d/Conv2d,
// Sequential, and loss functions. It depends one-way on the root gotorch
// package (tensor + autograd).
package nn
