// Package nn provides PyTorch-style neural network modules transcribed from
// torch/nn (Python side is the semantic authority; see
// docs/architecture/04-nn.md).
//
// P3 contents: Module base struct (explicit parameter/buffer/child
// registration, deterministic iter.Seq2 traversal), init functions
// (uniform/normal/kaiming/xavier on math/rand/v2), Linear, Dropout,
// BatchNorm2d, Conv2d (im2col+matmul, groups=1), Sequential, lightweight
// activations, and losses (MSE/L1/BCEWithLogits/CrossEntropy). All tensors
// are float32; int64/float64 module generics are deferred. Custom fused ops
// (Dropout/BatchNorm/Conv2d/losses) attach backward graphs through the root
// package's gotorch.Custom entry. It depends one-way on the root gotorch
// package (tensor + autograd).
package nn
