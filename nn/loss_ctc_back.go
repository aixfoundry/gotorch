package nn

import (
	"github.com/aixfoundry/gotorch"
)

// loss_ctc_back.go：aten::_ctc_loss_backward.Tensor 薄壳（W85 misc-backward
// lane）。复用 loss_ctc.go 既有的非导出 alpha/beta DP 内核 ctcDP——CTCLoss
// 图反向闭包里就是同一套递推；本函数只做入参校验 + 逐行 seed 装配，
// 语义对齐 torch 2.12.1（探针：torch.ops.aten._ctc_loss_backward）。
// 仅函数形态（aten 裸 backward 入口，无对应前向方法形态，双形态豁免）。

// CtcLossBackward computes the gradient of the (unreduced, per-sample) CTC
// losses w.r.t. logProbs (aten::_ctc_loss_backward.Tensor 薄壳). The DP
// kernel lives in root CtcLossBackward (loss.go, 与 CtcLoss 图反向同一套
// ctcDP)；本包装委托。
func CtcLossBackward(grad, logProbs *gotorch.Tensor[float32], targets *gotorch.Tensor[int64], inputLengths, targetLengths []int64, blank int64, zeroInfinity bool) (*gotorch.Tensor[float32], error) {
	return gotorch.CtcLossBackward(grad, logProbs, targets, inputLengths, targetLengths, blank, zeroInfinity)
}
