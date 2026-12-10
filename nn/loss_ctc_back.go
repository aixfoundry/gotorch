package nn

import (
	"fmt"

	"github.com/aixfoundry/gotorch"
)

// loss_ctc_back.go：aten::_ctc_loss_backward.Tensor 薄壳（W85 misc-backward
// lane）。复用 loss_ctc.go 既有的非导出 alpha/beta DP 内核 ctcDP——CTCLoss
// 图反向闭包里就是同一套递推；本函数只做入参校验 + 逐行 seed 装配，
// 语义对齐 torch 2.12.1（探针：torch.ops.aten._ctc_loss_backward）。
// 仅函数形态（aten 裸 backward 入口，无对应前向方法形态，双形态豁免）。

// CtcLossBackward computes the gradient of the (unreduced, per-sample) CTC
// losses w.r.t. logProbs, given the incoming per-sample gradient grad [N]
// (or scalar seed broadcast to all samples). Targets follow CTCLoss's two
// forms: padded [N,Smax] or concatenated [1,ΣS]. zeroInfinity skips the
// gradient of rows whose forward loss is +Inf (torch zero_infinity
// semantics, matching CTCLoss's skipInfeasibleGrad). The DP is re-run here
// (torch's kernel also recomputes alpha in backward) and each finite (t,s)
// contributes −seed·(posterior(t,s) − posteriorRow(t)·prob(cell)), verified
// against torch autograd in loss_ctc_test.go fixtures.
func CtcLossBackward(grad, logProbs *gotorch.Tensor[float32], targets *gotorch.Tensor[int64], inputLengths, targetLengths []int64, blank int64, zeroInfinity bool) (*gotorch.Tensor[float32], error) {
	shape := logProbs.Shape()
	if len(shape) != 3 {
		return nil, fmt.Errorf("nn: ctc backward expects [T,N,C] log-probs, got %v", shape)
	}
	tMax, n, c := shape[0], shape[1], shape[2]
	gd := grad.Data()
	if len(gd) != n && len(gd) != 1 {
		return nil, fmt.Errorf("nn: ctc backward grad must be [N]=%d or scalar, got %d", n, len(gd))
	}
	if len(inputLengths) != n || len(targetLengths) != n {
		return nil, fmt.Errorf("nn: ctc backward %d/%d lengths for batch %d", len(inputLengths), len(targetLengths), n)
	}
	ts := targets.Shape()
	concat := len(ts) == 2 && ts[0] == 1 && n > 1
	if len(ts) != 2 || (!concat && ts[0] != n) {
		return nil, fmt.Errorf("nn: ctc backward targets must be [N,Smax] or concatenated [1,ΣS], got %v for batch %d", ts, n)
	}
	tgt := targets.Data()
	rows := make([][]int64, n)
	var sumLen int64
	for i := range n {
		if inputLengths[i] < 0 || inputLengths[i] > int64(tMax) {
			return nil, fmt.Errorf("nn: ctc backward inputLengths[%d]=%d outside [0,%d]", i, inputLengths[i], tMax)
		}
		L := int(targetLengths[i])
		if L < 0 || (!concat && L > ts[1]) || (concat && sumLen+int64(L) > int64(ts[1])) {
			return nil, fmt.Errorf("nn: ctc backward targetLengths[%d]=%d exceeds target storage", i, targetLengths[i])
		}
		if concat {
			rows[i] = tgt[sumLen : sumLen+int64(L)]
		} else {
			rows[i] = tgt[i*ts[1] : i*ts[1]+L]
		}
		sumLen += int64(L)
		for _, y := range rows[i] {
			if y < 0 || y >= int64(c) {
				return nil, fmt.Errorf("nn: ctc backward target[%d] label %d outside [0,%d)", i, y, c)
			}
		}
	}
	gl := make([]float64, len(logProbs.Data()))
	for i := range n {
		seed := float64(gd[0])
		if len(gd) == n {
			seed = float64(gd[i])
		}
		ctcDP(logProbs.Data(), int(inputLengths[i]), rows[i], c*shape[1], int64(i)*int64(c), blank, gl, seed, zeroInfinity)
	}
	gx := make([]float32, len(gl))
	for i, v := range gl {
		gx[i] = float32(v)
	}
	return gotorch.New(gx, shape...)
}
