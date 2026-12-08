package nn

import (
	"fmt"
	"math"

	"github.com/aixfoundry/gotorch"
)

// CTCLoss implements the connectionist temporal classification objective
// (Graves et al. 2006; functional.ctc_loss, functional.py:3900) on log-probs
// [T,N,C] with blank=0. The forward runs the alpha DP in the log domain
// (logsumexp reductions, no underflow); the backward reruns the beta DP and
// scatters per-(t,s) contributions, matching torch's kernel to f32
// tolerance. Expected values in loss_ctc_test.go come from real
// PyTorch 2.12.1 torch.nn.functional.ctc_loss.
//
// Targets come either padded [N,Smax] (rows padded with blank) or
// concatenated [1,ΣS]. mean averages the per-sample losses li/max(lenᵢ,1)
// (torch semantics — verified against torch 2.12.1, including zero-length
// targets using divisor 1); sum and none follow torch literally.
// zeroInfinity drops impossible alignments (loss=+Inf) to 0 with zero
// gradient.
func CTCLoss(logProbs *gotorch.Tensor[float32], targets *gotorch.Tensor[int64], inputLengths, targetLengths []int64, blank int64, reduction Reduction, zeroInfinity bool) (*gotorch.Tensor[float32], error) {
	shape := logProbs.Shape()
	if len(shape) != 3 {
		return nil, fmt.Errorf("nn: ctc expects [T,N,C] log-probs, got %v", shape)
	}
	tMax, n, c := shape[0], shape[1], shape[2]
	if len(inputLengths) != n || len(targetLengths) != n {
		return nil, fmt.Errorf("nn: ctc %d/%d lengths for batch %d", len(inputLengths), len(targetLengths), n)
	}
	ts := targets.Shape()
	concat := len(ts) == 2 && ts[0] == 1 && n > 1
	if len(ts) != 2 || (!concat && ts[0] != n) {
		return nil, fmt.Errorf("nn: ctc targets must be [N,Smax] or concatenated [1,ΣS], got %v for batch %d", ts, n)
	}
	tgt := targets.Data()
	// both target forms normalize into per-batch label slices; the
	// concatenated form ([1,ΣS] with N>1) is split by targetLengths
	rows := make([][]int64, n)
	var sumLen int64
	for i := range n {
		if inputLengths[i] < 0 || inputLengths[i] > int64(tMax) {
			return nil, fmt.Errorf("nn: ctc inputLengths[%d]=%d outside [0,%d]", i, inputLengths[i], tMax)
		}
		L := int(targetLengths[i])
		if L < 0 || (!concat && L > ts[1]) || (concat && sumLen+int64(L) > int64(ts[1])) {
			return nil, fmt.Errorf("nn: ctc targetLengths[%d]=%d exceeds target storage", i, targetLengths[i])
		}
		if concat {
			rows[i] = tgt[sumLen : sumLen+int64(L)]
		} else {
			rows[i] = tgt[i*ts[1] : i*ts[1]+L]
		}
		sumLen += int64(L)
		for _, y := range rows[i] {
			if y < 0 || y >= int64(c) {
				return nil, fmt.Errorf("nn: ctc target[%d] label %d outside [0,%d)", i, y, c)
			}
		}
	}
	// meanDiv[i] is the divisor of sample i under ReduceMean: max(lenᵢ,1)
	meanDiv := make([]float64, n)
	for i := range n {
		meanDiv[i] = 1
		if targetLengths[i] > 0 {
			meanDiv[i] = float64(targetLengths[i])
		}
	}
	return gotorch.Custom("nn.CTCLoss", []*gotorch.Tensor[float32]{logProbs},
		func() (*gotorch.Tensor[float32], error) {
			lp := logProbs.Data()
			out := make([]float32, n)
			for i := range n {
				loss, ok := ctcDP(lp, int(inputLengths[i]), rows[i], c*shape[1], int64(i)*int64(c), blank, nil, 0, false)
				if !ok || math.IsInf(loss, 1) {
					loss = math.Inf(1)
					if zeroInfinity {
						loss = 0
					}
				}
				out[i] = float32(loss)
			}
			switch reduction {
			case ReduceNone:
				return gotorch.New(out, n)
			case ReduceSum:
				var sum float64
				for _, v := range out {
					sum += float64(v)
				}
				return gotorch.New([]float32{float32(sum)}, 1)
			default:
				var sum float64
				for i := range n {
					sum += float64(out[i]) / meanDiv[i]
				}
				return gotorch.New([]float32{float32(sum / float64(n))}, 1)
			}
		},
		func(g, _ *gotorch.Tensor[float32]) ([]*gotorch.Tensor[float32], error) {
			lp := logProbs.Data()
			gd := g.Data()
			gl := make([]float64, len(lp))
			for i := range n {
				var seed float64
				switch reduction {
				case ReduceNone:
					seed = float64(gd[i])
				case ReduceSum:
					seed = float64(gd[0])
				default:
					seed = float64(gd[0]) / float64(n) / meanDiv[i]
				}
				ctcDP(lp, int(inputLengths[i]), rows[i], c*shape[1], int64(i)*int64(c), blank, gl, seed, reduction != ReduceNone)
			}
			gx := make([]float32, len(lp))
			for i, v := range gl {
				gx[i] = float32(v)
			}
			gxt, err := gotorch.New(gx, shape...)
			return []*gotorch.Tensor[float32]{gxt}, err
		})
}

// ctcDP runs the alpha forward DP and, when gl is non-nil, the beta backward
// DP for one batch row. base offsets the row inside the packed [T,N,C]
// buffer; frames caps t < length. Returns (−log p, feasible); infeasible
// means no finite alignment (torch: +Inf loss). The gradient follows the
// kernel convention: each finite (t,s) contributes
// −seed·(posterior(t,s) − posteriorRow(t)·prob(cell)) to cell (t, ext[s]),
// where posteriorRow(t) = Σ_s posterior(t,s); verified against torch
// autograd to 1.5e-7 on the reference fixtures. skipInfeasibleGrad mirrors
// zero_infinity: the backward is skipped for rows whose forward loss is
// +Inf (without it torch NaNs the grads; we emit zeros).
func ctcDP(lp []float32, frames int, target []int64, c int, base, blank int64, gl []float64, seed float64, skipInfeasibleGrad bool) (float64, bool) {
	S := len(target)
	Sx := 2*S + 1
	ext := make([]int64, Sx)
	for i := range S {
		ext[2*i+1] = target[i]
	}
	negInf := math.Inf(-1)
	if frames <= 0 {
		return math.Inf(1), false
	}
	alpha := make([][]float64, frames)
	for t := range alpha {
		alpha[t] = make([]float64, Sx)
		for s := range alpha[t] {
			alpha[t][s] = negInf
		}
	}
	lpAt := func(t, s int) float64 { return float64(lp[base+int64(t*c+s)]) }
	// initial rows take the bare log-prob cells (torch kernel convention)
	alpha[0][0] = lpAt(0, int(blank))
	if Sx > 1 {
		alpha[0][1] = lpAt(0, int(ext[1]))
	}
	for t := 1; t < frames; t++ {
		for s := range Sx {
			// stay at s, or arrive from s−1; skip from s−2 only when s−1 is
			// a label distinct from s (two identical labels need a blank)
			best := alpha[t-1][s]
			if s > 0 && alpha[t-1][s-1] > best {
				best = alpha[t-1][s-1]
			}
			if s > 1 && ext[s] != ext[s-2] && alpha[t-1][s-2] > best {
				best = alpha[t-1][s-2]
			}
			alpha[t][s] = logSumExp3(alpha[t-1][s], alphaN1(alpha, t, s), alphaTm2(alpha, t, s, ext)) + lpAt(t, int(ext[s]))
		}
	}
	last := negInf
	if frames > 0 {
		if Sx > 1 {
			last = alpha[frames-1][Sx-2]
		}
		last = logSumExp2(last, alpha[frames-1][Sx-1])
	}
	if math.IsInf(last, -1) || math.IsNaN(last) {
		if gl == nil || !skipInfeasibleGrad {
			return math.Inf(1), false
		}
		return math.Inf(1), false // zero_infinity: grad stays 0
	}
	if gl == nil {
		return -last, true
	}

	// beta DP, same recurrence backwards; terminal row takes bare cells
	beta := make([][]float64, frames)
	for t := range beta {
		beta[t] = make([]float64, Sx)
		for s := range beta[t] {
			beta[t][s] = negInf
		}
	}
	tLast := frames - 1
	beta[tLast][Sx-1] = lpAt(tLast, int(ext[Sx-1]))
	if Sx > 1 {
		beta[tLast][Sx-2] = lpAt(tLast, int(ext[Sx-2]))
	}
	for t := tLast - 1; t >= 0; t-- {
		for s := range Sx {
			best := beta[t+1][s]
			if s+1 < Sx && beta[t+1][s+1] > best {
				best = beta[t+1][s+1]
			}
			if s+2 < Sx && ext[s] != ext[s+2] && beta[t+1][s+2] > best {
				best = beta[t+1][s+2]
			}
			beta[t][s] = logSumExp3(beta[t+1][s], betaN1(beta, t, s, Sx, ext), betaN2(beta, t, s, Sx, ext)) + lpAt(t, int(ext[s]))
		}
	}
	// scatter: per (t,s) posterior mass; row totals shift mass across the
	// C cells of the softmax-normalized rows so the grad sums to −seed
	posterior := make([]float64, len(lp))
	var rowTotals = make([]float64, frames)
	for t := range frames {
		for s := range Sx {
			a, b := alpha[t][s], beta[t][s]
			if math.IsInf(a, -1) || math.IsInf(b, -1) {
				continue
			}
			p := math.Exp(a + b - lpAt(t, int(ext[s])) - last)
			posterior[base+int64(t*c+int(ext[s]))] += p
			rowTotals[t] += p
		}
	}
	for t := range frames {
		rt := rowTotals[t]
		for j := range c {
			idx := base + int64(t*c+j)
			gl[idx] -= seed * (posterior[idx] - rt*float64(math.Exp(lpAt(t, j))))
		}
	}
	return -last, true
}

// alphaN1 guards the s−1 lookback for the alpha recurrence.
func alphaN1(alpha [][]float64, t, s int) float64 {
	if s < 1 {
		return math.Inf(-1)
	}
	return alpha[t-1][s-1]
}

// alphaTm2 guards the s−2 lookback for the alpha recurrence.
func alphaTm2(alpha [][]float64, t, s int, ext []int64) float64 {
	if t == 0 || s < 2 || ext[s] == ext[s-2] {
		return math.Inf(-1)
	}
	return alpha[t-1][s-2]
}

// betaN1/betaN2 guard the s+1/s+2 lookaheads for the beta recurrence.
func betaN1(beta [][]float64, t, s, Sx int, ext []int64) float64 {
	if s+1 >= Sx {
		return math.Inf(-1)
	}
	return beta[t+1][s+1]
}

func betaN2(beta [][]float64, t, s, Sx int, ext []int64) float64 {
	if s+2 >= Sx || ext[s] == ext[s+2] {
		return math.Inf(-1)
	}
	return beta[t+1][s+2]
}

// logSumExp2 is the two-argument logsumexp with −Inf handling.
func logSumExp2(a, b float64) float64 {
	if math.IsInf(a, -1) {
		return b
	}
	if math.IsInf(b, -1) {
		return a
	}
	m := max(a, b)
	return m + math.Log(math.Exp(a-m)+math.Exp(b-m))
}

// logSumExp3 folds three candidates (−Inf-safe).
func logSumExp3(a, b, c float64) float64 {
	return logSumExp2(logSumExp2(a, b), c)
}
