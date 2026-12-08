// Package nn provides PyTorch-style neural network modules transcribed from
// torch/nn (Python side is the semantic authority; see
// docs/architecture/04-nn.md).
//
// Contents: Module base struct (explicit parameter/buffer/child
// registration, deterministic iter.Seq2 traversal), init functions
// (uniform/normal/kaiming/xavier on math/rand/v2), Linear, Dropout,
// BatchNorm2d, Conv1d/2d/3d + transposed convs, LSTM/RNN/GRU (cells and
// sequence layers, packed sequences), MultiheadAttention + Transformer,
// LayerNorm, Embedding, Sequential/containers, lightweight activations,
// pooling/upsampling/padding, losses (MSE/L1/BCEWithLogits/CrossEntropy and
// the wider functional set), and GTCH StateDict save/load.
//
// Every module is generic over DType: Module[T] plus explicit instantiation
// (nn.NewLinear[float32](...) or nn.NewLinear[float64](...)) — constructors
// cannot infer T from their arguments. float32 and float64 models both work
// end to end (forward, backward, StateDict round-trip); Embedding weights
// are generic while indices stay int64. Custom fused ops
// (Dropout/BatchNorm/Conv/losses) attach backward graphs through the root
// package's gotorch.Custom. optim still assumes float32 parameters: float64
// models support forward/backward but need manual optimizers until the
// optim adaptation batch. It depends one-way on the root gotorch package
// (tensor + autograd).
package nn
