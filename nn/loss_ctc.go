package nn

import (
	"github.com/aixfoundry/gotorch"
)

// CTCLoss implements the connectionist temporal classification objective
// (functional.ctc_loss, functional.py:3900) on log-probs [T,N,C]. 计算
// 内核（alpha/beta DP）已下沉 root CtcLoss（loss.go，torch F 实现本体）；
// 本包装委托——torch 的架构（F 是实现本体，nn 模块包装 F）。Targets come
// either padded [N,Smax] (rows padded with blank) or concatenated [1,ΣS];
// mean/sum/none 与 zeroInfinity 语义见 root CtcLoss doc（torch 2.12.1 探针
// 钉值在 loss_ctc_test.go）。
func CTCLoss(logProbs *gotorch.Tensor[float32], targets *gotorch.Tensor[int64], inputLengths, targetLengths []int64, blank int64, reduction Reduction, zeroInfinity bool) (*gotorch.Tensor[float32], error) {
	return gotorch.CtcLoss(logProbs, targets, inputLengths, targetLengths, blank, gotorch.Reduction(reduction), zeroInfinity)
}
