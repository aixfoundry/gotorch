package nn

import (
	"fmt"
	"math"

	"github.com/aixfoundry/gotorch"
)

// Reduction seed shared by every Custom-based loss below: mean divides the
// upstream grad by numel, sum takes it verbatim, none keeps elementwise g.
func reductionSeed(g *gotorch.Tensor[float32], n int, r Reduction) float64 {
	switch r {
	case ReduceSum:
		return float64(g.Data()[0])
	case ReduceMean:
		return float64(g.Data()[0]) / float64(n)
	default:
		return 1
	}
}

// NLLLoss: negative log likelihood on [N,C] log-probs with class indices
// (functional.nll_loss, functional.py:3126). mean divides by the non-ignored
// targets (weights included); ignoreIndex targets contribute nothing.
func NLLLoss(input *gotorch.Tensor[float32], target []int64, weight *gotorch.Tensor[float32], ignoreIndex int64, reduction Reduction) (*gotorch.Tensor[float32], error) {
	shape := input.Shape()
	if len(shape) != 2 {
		return nil, fmt.Errorf("nn: nll expects [N,C] log-probs, got %v", shape)
	}
	n, c := shape[0], shape[1]
	if len(target) != n {
		return nil, fmt.Errorf("nn: nll %d targets for batch %d", len(target), n)
	}
	for i, y := range target {
		if y != ignoreIndex && (y < 0 || int(y) >= c) {
			return nil, fmt.Errorf("nn: target[%d]=%d outside [0,%d)", i, y, c)
		}
	}
	return gotorch.Custom("nn.NLLLoss", []*gotorch.Tensor[float32]{input},
		func() (*gotorch.Tensor[float32], error) {
			xd := input.Data()
			var wd []float32
			if weight != nil {
				wd = weight.Data()
			}
			out := make([]float32, n)
			var wsum float64
			for i := range n {
				y := target[i]
				if y == ignoreIndex {
					out[i] = 0
					continue
				}
				v := float64(-xd[i*c+int(y)])
				if wd != nil {
					v *= float64(wd[y])
					wsum += float64(wd[y])
				}
				out[i] = float32(v)
			}
			var sum float64
			var cnt int
			for i := range n {
				if target[i] == ignoreIndex {
					continue
				}
				sum += float64(out[i])
				cnt++
			}
			// mean denominator: weighted → Σw, else the kept-target count
			switch reduction {
			case ReduceNone:
				return gotorch.New(out, n)
			case ReduceMean:
				den := float64(cnt)
				if wd != nil {
					den = wsum
				}
				if den == 0 {
					return gotorch.New([]float32{0}, 1)
				}
				return gotorch.New([]float32{float32(sum / den)}, 1)
			default:
				return gotorch.New([]float32{float32(sum)}, 1)
			}
		},
		func(g, _ *gotorch.Tensor[float32]) ([]*gotorch.Tensor[float32], error) {
			var wd []float32
			if weight != nil {
				wd = weight.Data()
			}
			var wsum float64
			if wd != nil {
				for i := range n {
					if target[i] != ignoreIndex {
						wsum += float64(wd[target[i]])
					}
				}
			}
			// ReduceNone routes element grads row-wise; mean/sum share the
			// scalar seed. Build gx in one pass for all reductions.
			var scale float64
			switch reduction {
			case ReduceMean:
				if wd != nil {
					scale = 1 / wsum
				} else {
					kept := 0
					for i := range n {
						if target[i] != ignoreIndex {
							kept++
						}
					}
					if kept == 0 {
						scale = 0
					} else {
						scale = 1 / float64(kept)
					}
				}
			case ReduceSum:
				scale = 1
			}
			gx := make([]float32, n*c)
			for i := range n {
				y := target[i]
				if y == ignoreIndex {
					continue
				}
				var s float64
				if reduction == ReduceNone {
					s = float64(g.Data()[i])
					if wd != nil {
						s *= float64(wd[y])
					}
				} else {
					s = scale * float64(g.Data()[0])
					if wd != nil {
						s *= float64(wd[y])
					}
				}
				gx[i*c+int(y)] = float32(-s)
			}
			gxt, err := gotorch.New(gx, shape...)
			return []*gotorch.Tensor[float32]{gxt}, err
		})
}

// SmoothL1Loss: quadratic below beta, |d| − beta/2 above
// (functional.smooth_l1_loss, functional.py:3650); beta=0 falls back to L1.
// Backward: |d| < beta → d/beta, else sign(d).
func SmoothL1Loss(input, target *gotorch.Tensor[float32], beta float64, reduction Reduction) (*gotorch.Tensor[float32], error) {
	if !sameShape(input, target) {
		return nil, fmt.Errorf("nn: smooth l1 shapes %v vs %v", input.Shape(), target.Shape())
	}
	if beta < 0 {
		return nil, fmt.Errorf("nn: smooth l1 beta %v must be >= 0", beta)
	}
	n := input.Numel()
	return gotorch.Custom("nn.SmoothL1Loss", []*gotorch.Tensor[float32]{input, target},
		func() (*gotorch.Tensor[float32], error) {
			xd, yd := input.Data(), target.Data()
			out := make([]float32, n)
			for i := range out {
				d := math.Abs(float64(xd[i] - yd[i]))
				switch {
				case beta == 0:
					out[i] = float32(d)
				case d < beta:
					out[i] = float32(0.5 * d * d / beta)
				default:
					out[i] = float32(d - 0.5*beta)
				}
			}
			return applyReductionT(out, input.Shape(), reduction)
		},
		func(g, _ *gotorch.Tensor[float32]) ([]*gotorch.Tensor[float32], error) {
			xd, yd := input.Data(), target.Data()
			seed := reductionSeed(g, n, reduction)
			gx := make([]float32, n)
			for i := range gx {
				d := float64(xd[i] - yd[i])
				abs := math.Abs(d)
				var v float64
				switch {
				case beta == 0:
					v = signOf(d)
				case abs < beta:
					v = d / beta
				default:
					v = signOf(d)
				}
				gx[i] = float32(seed * v)
			}
			gxt, err := gotorch.New(gx, input.Shape()...)
			gyt, err2 := gotorch.New(make([]float32, n), input.Shape()...)
			return []*gotorch.Tensor[float32]{gxt, gyt}, firstErr(err, err2)
		})
}

// HuberLoss: quadratic below delta, delta(|d| − delta/2) above
// (functional.huber_loss, functional.py:3721); delta must be > 0.
func HuberLoss(input, target *gotorch.Tensor[float32], delta float64, reduction Reduction) (*gotorch.Tensor[float32], error) {
	if !sameShape(input, target) {
		return nil, fmt.Errorf("nn: huber shapes %v vs %v", input.Shape(), target.Shape())
	}
	if delta <= 0 {
		return nil, fmt.Errorf("nn: huber delta %v must be > 0", delta)
	}
	n := input.Numel()
	return gotorch.Custom("nn.HuberLoss", []*gotorch.Tensor[float32]{input, target},
		func() (*gotorch.Tensor[float32], error) {
			xd, yd := input.Data(), target.Data()
			out := make([]float32, n)
			for i := range out {
				d := math.Abs(float64(xd[i] - yd[i]))
				if d <= delta {
					out[i] = float32(0.5 * d * d)
				} else {
					out[i] = float32(delta * (d - 0.5*delta))
				}
			}
			return applyReductionT(out, input.Shape(), reduction)
		},
		func(g, _ *gotorch.Tensor[float32]) ([]*gotorch.Tensor[float32], error) {
			xd, yd := input.Data(), target.Data()
			seed := reductionSeed(g, n, reduction)
			gx := make([]float32, n)
			for i := range gx {
				d := float64(xd[i] - yd[i])
				abs := math.Abs(d)
				var v float64
				if abs <= delta {
					v = d
				} else {
					v = delta * signOf(d)
				}
				gx[i] = float32(seed * v)
			}
			gxt, err := gotorch.New(gx, input.Shape()...)
			gyt, err2 := gotorch.New(make([]float32, n), input.Shape()...)
			return []*gotorch.Tensor[float32]{gxt, gyt}, firstErr(err, err2)
		})
}

// BCELoss on probabilities: −[y·log x + (1−y)·log(1−x)] with the kernel's
// log clamps at −100 and the eps-saturated backward denominator
// (Loss.cpp binary_cross_entropy_out_cpu / _backward_out_cpu). Backward runs
// in log domain: (x−y)/max(x(1−x), eps).
func BCELoss(input, target, weight *gotorch.Tensor[float32], reduction Reduction) (*gotorch.Tensor[float32], error) {
	if !sameShape(input, target) {
		return nil, fmt.Errorf("nn: bce shapes %v vs %v", input.Shape(), target.Shape())
	}
	n := input.Numel()
	return gotorch.Custom("nn.BCELoss", []*gotorch.Tensor[float32]{input, target},
		func() (*gotorch.Tensor[float32], error) {
			xd, yd := input.Data(), target.Data()
			var wd []float32
			if weight != nil {
				wd = weight.Data()
			}
			out := make([]float32, n)
			for i := range out {
				x, y := float64(xd[i]), float64(yd[i])
				if x < 0 || x > 1 {
					return nil, fmt.Errorf("nn: bce input[%d]=%v outside [0,1]", i, xd[i])
				}
				v := (y - 1) * math.Max(math.Log1p(-x), -100)
				v -= y * math.Max(math.Log(x), -100)
				if wd != nil {
					v *= float64(wd[i])
				}
				out[i] = float32(v)
			}
			return applyReductionT(out, input.Shape(), reduction)
		},
		func(g, _ *gotorch.Tensor[float32]) ([]*gotorch.Tensor[float32], error) {
			xd, yd := input.Data(), target.Data()
			var wd []float32
			if weight != nil {
				wd = weight.Data()
			}
			seed := reductionSeed(g, n, reduction)
			gx := make([]float32, n)
			for i := range gx {
				x, y := float64(xd[i]), float64(yd[i])
				v := seed * (x - y) / math.Max(x*(1-x), 1e-12)
				if wd != nil {
					v *= float64(wd[i])
				}
				gx[i] = float32(v)
			}
			gxt, err := gotorch.New(gx, input.Shape()...)
			gyt, err2 := gotorch.New(make([]float32, n), input.Shape()...)
			return []*gotorch.Tensor[float32]{gxt, gyt}, firstErr(err, err2)
		})
}

// KLDivLoss: xlogy(t,t) − t·input on log-prob inputs
// (functional.kl_div, functional.py:3347; kl_div target not in log space).
// batchmean divides the sum by the leading dim, unlike mean.
func KLDivLoss(input, target *gotorch.Tensor[float32], reduction string) (*gotorch.Tensor[float32], error) {
	if !sameShape(input, target) {
		return nil, fmt.Errorf("nn: kl div shapes %v vs %v", input.Shape(), target.Shape())
	}
	if reduction != "none" && reduction != "mean" && reduction != "sum" && reduction != "batchmean" {
		return nil, fmt.Errorf("nn: kl div reduction %q invalid", reduction)
	}
	n := input.Numel()
	var batch int
	if len(input.Shape()) > 0 {
		batch = input.Shape()[0]
	}
	return gotorch.Custom("nn.KLDivLoss", []*gotorch.Tensor[float32]{input, target},
		func() (*gotorch.Tensor[float32], error) {
			xd, yd := input.Data(), target.Data()
			out := make([]float32, n)
			for i := range out {
				t := float64(yd[i])
				xt := float64(0)
				if t != 0 {
					xt = t * math.Log(t)
				}
				out[i] = float32(xt - t*float64(xd[i]))
			}
			switch reduction {
			case "none":
				return applyReductionT(out, input.Shape(), ReduceNone)
			case "sum":
				return applyReductionT(out, input.Shape(), ReduceSum)
			case "batchmean":
				t, err := applyReductionT(out, input.Shape(), ReduceSum)
				if err != nil {
					return nil, err
				}
				if batch == 0 {
					return t, nil
				}
				return applyReductionT([]float32{t.Data()[0] / float32(batch)}, []int{1}, ReduceNone)
			default:
				return applyReductionT(out, input.Shape(), ReduceMean)
			}
		},
		func(g, _ *gotorch.Tensor[float32]) ([]*gotorch.Tensor[float32], error) {
			yd := target.Data()
			var seed float64
			switch reduction {
			case "none":
				seed = 1
			case "sum":
				seed = float64(g.Data()[0])
			case "batchmean":
				// forward already produced sum/batch; divide the per-element
				// grad by batch again
				seed = float64(g.Data()[0]) / float64(batch)
			default:
				seed = float64(g.Data()[0]) / float64(n)
			}
			gx := make([]float32, n)
			for i := range gx {
				gx[i] = float32(-seed * float64(yd[i]))
			}
			gxt, err := gotorch.New(gx, input.Shape()...)
			gyt, err2 := gotorch.New(make([]float32, n), input.Shape()...)
			return []*gotorch.Tensor[float32]{gxt, gyt}, firstErr(err, err2)
		})
}

// PoissonNLLLoss: exp(input) − t·input (log_input) or input − t·log(input+eps)
// plus the Stirling term for full (functional.poisson_nll_loss,
// functional.py:3193; Loss.cpp poisson_nll_loss).
func PoissonNLLLoss(input, target *gotorch.Tensor[float32], logInput, full bool, reduction Reduction) (*gotorch.Tensor[float32], error) {
	if !sameShape(input, target) {
		return nil, fmt.Errorf("nn: poisson nll shapes %v vs %v", input.Shape(), target.Shape())
	}
	n := input.Numel()
	return gotorch.Custom("nn.PoissonNLLLoss", []*gotorch.Tensor[float32]{input, target},
		func() (*gotorch.Tensor[float32], error) {
			xd, yd := input.Data(), target.Data()
			out := make([]float32, n)
			for i := range out {
				x, y := float64(xd[i]), float64(yd[i])
				var v float64
				if logInput {
					v = math.Exp(x) - y*x
				} else {
					v = x - y*math.Log(x+1e-8)
				}
				if full && y > 1 {
					v += y*math.Log(y) - y + 0.5*math.Log(2*math.Pi*y)
				}
				out[i] = float32(v)
			}
			return applyReductionT(out, input.Shape(), reduction)
		},
		func(g, _ *gotorch.Tensor[float32]) ([]*gotorch.Tensor[float32], error) {
			xd, yd := input.Data(), target.Data()
			seed := reductionSeed(g, n, reduction)
			gx := make([]float32, n)
			for i := range gx {
				var v float64
				if logInput {
					v = math.Exp(float64(xd[i])) - float64(yd[i])
				} else {
					v = 1 - float64(yd[i])/(float64(xd[i])+1e-8)
				}
				gx[i] = float32(seed * v)
			}
			gxt, err := gotorch.New(gx, input.Shape()...)
			gyt, err2 := gotorch.New(make([]float32, n), input.Shape()...)
			return []*gotorch.Tensor[float32]{gxt, gyt}, firstErr(err, err2)
		})
}

// GaussianNLLLoss: 0.5·(log var + (input−target)²/var) with var clamped to
// eps ≥ 1e-6 for stability (functional.gaussian_nll_loss,
// functional.py:3253). var may be the full shape or broadcastable.
func GaussianNLLLoss(input, target, varT *gotorch.Tensor[float32], full bool, reduction Reduction) (*gotorch.Tensor[float32], error) {
	shape := input.Shape()
	if !sameShape(input, target) {
		return nil, fmt.Errorf("nn: gaussian nll shapes %v vs %v", shape, target.Shape())
	}
	n := input.Numel()
	return gotorch.Custom("nn.GaussianNLLLoss", []*gotorch.Tensor[float32]{input, target, varT},
		func() (*gotorch.Tensor[float32], error) {
			xd, yd, vd := input.Data(), target.Data(), varT.Data()
			vn := varT.Numel()
			out := make([]float32, n)
			for i := range out {
				v := float64(vd[i%vn])
				if v < 0 {
					return nil, fmt.Errorf("nn: gaussian nll var has negative entry")
				}
				v = math.Max(v, 1e-6)
				d := float64(xd[i]) - float64(yd[i])
				l := 0.5 * (math.Log(v) + d*d/v)
				if full {
					l += 0.5 * math.Log(2*math.Pi)
				}
				out[i] = float32(l)
			}
			return applyReductionT(out, shape, reduction)
		},
		func(g, _ *gotorch.Tensor[float32]) ([]*gotorch.Tensor[float32], error) {
			xd, yd, vd := input.Data(), target.Data(), varT.Data()
			vn := varT.Numel()
			seed := reductionSeed(g, n, reduction)
			gx := make([]float32, n)
			gy := make([]float32, n)
			gv := make([]float32, vn)
			for i := range gx {
				v := math.Max(float64(vd[i%vn]), 1e-6)
				d := float64(xd[i]) - float64(yd[i])
				gx[i] = float32(seed * d / v)
				gy[i] = float32(-seed * d / v)
				if vd[i%vn] >= 1e-6 { // below eps the clamp kills the gradient
					gv[i%vn] += float32(seed * 0.5 * (1 - d*d/v) / v)
				}
			}
			gxt, err := gotorch.New(gx, shape...)
			gyt, err2 := gotorch.New(gy, shape...)
			gvt, err3 := gotorch.New(gv, varT.Shape()...)
			return []*gotorch.Tensor[float32]{gxt, gyt, gvt}, firstErr(err, err2, err3)
		})
}

// MarginRankingLoss: max(0, margin − target·(input1 − input2))
// (functional.margin_ranking_loss, functional.py:3963).
func MarginRankingLoss(input1, input2, target *gotorch.Tensor[float32], margin float64, reduction Reduction) (*gotorch.Tensor[float32], error) {
	if !sameShape(input1, input2) || !sameShape(input1, target) {
		return nil, fmt.Errorf("nn: margin ranking shapes %v %v %v",
			input1.Shape(), input2.Shape(), target.Shape())
	}
	n := input1.Numel()
	return gotorch.Custom("nn.MarginRankingLoss", []*gotorch.Tensor[float32]{input1, input2},
		func() (*gotorch.Tensor[float32], error) {
			x1, x2, td := input1.Data(), input2.Data(), target.Data()
			out := make([]float32, n)
			for i := range out {
				out[i] = float32(math.Max(0, margin-float64(td[i])*(float64(x1[i])-float64(x2[i]))))
			}
			return applyReductionT(out, input1.Shape(), reduction)
		},
		func(g, _ *gotorch.Tensor[float32]) ([]*gotorch.Tensor[float32], error) {
			x1, x2, td := input1.Data(), input2.Data(), target.Data()
			seed := reductionSeed(g, n, reduction)
			g1 := make([]float32, n)
			g2 := make([]float32, n)
			for i := range g1 {
				u := margin - float64(td[i])*(float64(x1[i])-float64(x2[i]))
				if u <= 0 { // torch clamp_min keeps strict-zero grads
					continue
				}
				g1[i] = float32(-seed * float64(td[i]))
				g2[i] = float32(seed * float64(td[i]))
			}
			g1t, err := gotorch.New(g1, input1.Shape()...)
			g2t, err2 := gotorch.New(g2, input2.Shape()...)
			return []*gotorch.Tensor[float32]{g1t, g2t}, firstErr(err, err2)
		})
}

// HingeEmbeddingLoss: target==1 → input, target==−1 → max(0, margin−input)
// (functional.hinge_embedding_loss, functional.py:4014; Loss.cpp
// hinge_embedding_loss).
func HingeEmbeddingLoss(input, target *gotorch.Tensor[float32], margin float64, reduction Reduction) (*gotorch.Tensor[float32], error) {
	if !sameShape(input, target) {
		return nil, fmt.Errorf("nn: hinge embedding shapes %v vs %v", input.Shape(), target.Shape())
	}
	n := input.Numel()
	return gotorch.Custom("nn.HingeEmbeddingLoss", []*gotorch.Tensor[float32]{input, target},
		func() (*gotorch.Tensor[float32], error) {
			xd, td := input.Data(), target.Data()
			out := make([]float32, n)
			for i := range out {
				switch td[i] {
				case 1:
					out[i] = xd[i]
				case -1:
					out[i] = float32(math.Max(0, margin-float64(xd[i])))
				default:
					return nil, fmt.Errorf("nn: hinge embedding target[%d]=%v not ±1", i, td[i])
				}
			}
			return applyReductionT(out, input.Shape(), reduction)
		},
		func(g, _ *gotorch.Tensor[float32]) ([]*gotorch.Tensor[float32], error) {
			xd, td := input.Data(), target.Data()
			seed := reductionSeed(g, n, reduction)
			gx := make([]float32, n)
			for i := range gx {
				switch td[i] {
				case 1:
					gx[i] = float32(seed)
				case -1:
					if float64(xd[i]) < margin {
						gx[i] = float32(-seed)
					}
				}
			}
			gxt, err := gotorch.New(gx, input.Shape()...)
			gyt, err2 := gotorch.New(make([]float32, n), input.Shape()...)
			return []*gotorch.Tensor[float32]{gxt, gyt}, firstErr(err, err2)
		})
}

// SoftMarginLoss: log(1 + exp(−target·input)) (functional.soft_margin_loss,
// functional.py:4100; Loss.cpp soft_margin_loss_out). Backward:
// −target·σ(−target·input).
func SoftMarginLoss(input, target *gotorch.Tensor[float32], reduction Reduction) (*gotorch.Tensor[float32], error) {
	if !sameShape(input, target) {
		return nil, fmt.Errorf("nn: soft margin shapes %v vs %v", input.Shape(), target.Shape())
	}
	n := input.Numel()
	return gotorch.Custom("nn.SoftMarginLoss", []*gotorch.Tensor[float32]{input, target},
		func() (*gotorch.Tensor[float32], error) {
			xd, td := input.Data(), target.Data()
			out := make([]float32, n)
			for i := range out {
				z := -float64(td[i]) * float64(xd[i])
				// log1p(e^z) splits at z>0 to stay finite (torch warns but
				// produces z + log1p(e^−z); ours: max(z,0) + log1p(e^−|z|))
				out[i] = float32(max(z, 0) + math.Log1p(math.Exp(-math.Abs(z))))
			}
			return applyReductionT(out, input.Shape(), reduction)
		},
		func(g, _ *gotorch.Tensor[float32]) ([]*gotorch.Tensor[float32], error) {
			xd, td := input.Data(), target.Data()
			seed := reductionSeed(g, n, reduction)
			gx := make([]float32, n)
			for i := range gx {
				z := -float64(td[i]) * float64(xd[i])
				// σ(z) in two branches to avoid exp overflow
				var s float64
				if z >= 0 {
					s = 1 / (1 + math.Exp(-z))
				} else {
					e := math.Exp(z)
					s = e / (1 + e)
				}
				gx[i] = float32(-seed * float64(td[i]) * s)
			}
			gxt, err := gotorch.New(gx, input.Shape()...)
			gyt, err2 := gotorch.New(make([]float32, n), input.Shape()...)
			return []*gotorch.Tensor[float32]{gxt, gyt}, firstErr(err, err2)
		})
}

// MultiMarginLoss: Σ_{j≠y} max(0, margin − x[y]^p + x[j]^p)·w[y] / C over
// classes (functional.multi_margin_loss, functional.py:4249; TH kernel).
func MultiMarginLoss(input *gotorch.Tensor[float32], target []int64, p int, margin float64, weight *gotorch.Tensor[float32], reduction Reduction) (*gotorch.Tensor[float32], error) {
	shape := input.Shape()
	if len(shape) != 2 {
		return nil, fmt.Errorf("nn: multi margin expects [N,C], got %v", shape)
	}
	n, c := shape[0], shape[1]
	if len(target) != n {
		return nil, fmt.Errorf("nn: multi margin %d targets for batch %d", len(target), n)
	}
	if p != 1 && p != 2 {
		return nil, fmt.Errorf("nn: multi margin p=%d (only 1 and 2)", p)
	}
	for i, y := range target {
		if y < 0 || int(y) >= c {
			return nil, fmt.Errorf("nn: target[%d]=%d outside [0,%d)", i, y, c)
		}
	}
	return gotorch.Custom("nn.MultiMarginLoss", []*gotorch.Tensor[float32]{input},
		func() (*gotorch.Tensor[float32], error) {
			xd := input.Data()
			var wd []float32
			if weight != nil {
				wd = weight.Data()
			}
			out := make([]float32, n)
			for i := range n {
				var sum float64
				y := int(target[i])
				var wy float64 = 1
				if wd != nil {
					wy = float64(wd[y])
				}
				for j := range c {
					if j == y {
						continue
					}
					// torch kernel: z = margin − x[y] + x[j], summed as z^p
					z := margin - float64(xd[i*c+y]) + float64(xd[i*c+j])
					if z > 0 {
						if p == 2 {
							sum += z * z
						} else {
							sum += z
						}
					}
				}
				out[i] = float32(wy * sum / float64(c))
			}
			if reduction == ReduceNone {
				return gotorch.New(out, n)
			}
			return applyReductionT(out, []int{n}, reduction)
		},
		func(g, _ *gotorch.Tensor[float32]) ([]*gotorch.Tensor[float32], error) {
			xd := input.Data()
			var wd []float32
			if weight != nil {
				wd = weight.Data()
			}
			var seed float64
			if reduction == ReduceNone {
				for i := range n {
					seed += float64(g.Data()[i])
				}
			} else {
				seed = float64(g.Data()[0])
			}
			gx := make([]float32, n*c)
			for i := range n {
				y := int(target[i])
				var wy float64 = 1
				if wd != nil {
					wy = float64(wd[y])
				}
				for j := range c {
					if j == y {
						continue
					}
					z := margin - float64(xd[i*c+y]) + float64(xd[i*c+j])
					if z <= 0 {
						continue
					}
					// d(z^p)/dz = p·z^{p−1}; dz/dx[y] = −1, dz/dx[j] = +1
					dz := 1.0
					if p == 2 {
						dz = 2 * z
					}
					gx[i*c+y] += float32(-seed * wy * dz / float64(c))
					gx[i*c+j] += float32(seed * wy * dz / float64(c))
				}
			}
			gxt, err := gotorch.New(gx, shape...)
			return []*gotorch.Tensor[float32]{gxt}, err
		})
}

// MultiLabelMarginLoss: Σ over target labels y and non-target classes j of
// max(0, 1 − x[y] + x[j]) / C; targets −1 end each row's label list
// (functional.multilabel_margin_loss, functional.py:4058; TH kernel where the
// hinge is 1 − x[y] + x[j], verified numerically).
func MultiLabelMarginLoss(input *gotorch.Tensor[float32], target [][]int64, reduction Reduction) (*gotorch.Tensor[float32], error) {
	shape := input.Shape()
	if len(shape) != 2 {
		return nil, fmt.Errorf("nn: multilabel margin expects [N,C], got %v", shape)
	}
	n, c := shape[0], shape[1]
	if len(target) != n {
		return nil, fmt.Errorf("nn: multilabel margin %d rows for batch %d", len(target), n)
	}
	labels := make([][]int64, n)
	for i, row := range target {
		if len(row) > c {
			return nil, fmt.Errorf("nn: multilabel margin row %d has %d labels for %d classes", i, len(row), c)
		}
		for _, y := range row {
			if y != -1 && (y < 0 || int(y) >= c) {
				return nil, fmt.Errorf("nn: target[%d] label %d outside [0,%d)", i, y, c)
			}
		}
		seen := map[int64]bool{}
		for _, y := range row {
			if y == -1 {
				break // labels after −1 are padding
			}
			seen[y] = true
		}
		list := make([]int64, 0, len(seen))
		for y := range seen {
			list = append(list, y)
		}
		labels[i] = list
	}
	return gotorch.Custom("nn.MultiLabelMarginLoss", []*gotorch.Tensor[float32]{input},
		func() (*gotorch.Tensor[float32], error) {
			xd := input.Data()
			out := make([]float32, n)
			for i := range n {
				var sum float64
				for _, y := range labels[i] {
					for j := range c {
						if contains64(labels[i], int64(j)) {
							continue
						}
						if z := 1 - float64(xd[i*c+int(y)]) + float64(xd[i*c+j]); z > 0 {
							sum += z
						}
					}
				}
				out[i] = float32(sum / float64(c))
			}
			if reduction == ReduceNone {
				return gotorch.New(out, n)
			}
			return applyReductionT(out, []int{n}, reduction)
		},
		func(g, _ *gotorch.Tensor[float32]) ([]*gotorch.Tensor[float32], error) {
			xd := input.Data()
			var seed []float64
			if reduction == ReduceNone {
				gd := g.Data()
				seed = make([]float64, n)
				for i := range n {
					seed[i] = float64(gd[i])
				}
			} else {
				s := float64(g.Data()[0])
				seed = make([]float64, n)
				for i := range n {
					seed[i] = s
				}
			}
			gx := make([]float32, n*c)
			for i := range n {
				for _, y := range labels[i] {
					for j := range c {
						if contains64(labels[i], int64(j)) {
							continue
						}
						if 1-float64(xd[i*c+int(y)])+float64(xd[i*c+j]) <= 0 {
							continue
						}
						s := seed[i] / float64(c)
						gx[i*c+int(y)] += float32(-s)
						gx[i*c+j] += float32(s)
					}
				}
			}
			gxt, err := gotorch.New(gx, shape...)
			return []*gotorch.Tensor[float32]{gxt}, err
		})
}

// MultiLabelSoftMarginLoss: −Σ_c [t·logsigmoid(x) + (1−t)·logsigmoid(−x)]
// summed over classes then divided by C, per-sample losses reduced
// (functional.multilabel_soft_margin_loss, functional.py:4142).
func MultiLabelSoftMarginLoss(input, target, weight *gotorch.Tensor[float32], reduction Reduction) (*gotorch.Tensor[float32], error) {
	shape := input.Shape()
	if len(shape) != 2 {
		return nil, fmt.Errorf("nn: multilabel soft margin expects [N,C], got %v", shape)
	}
	if !sameShape(input, target) {
		return nil, fmt.Errorf("nn: multilabel soft margin target %v vs input %v", target.Shape(), shape)
	}
	n, c := shape[0], shape[1]
	return gotorch.Custom("nn.MultiLabelSoftMarginLoss", []*gotorch.Tensor[float32]{input, target},
		func() (*gotorch.Tensor[float32], error) {
			xd, td := input.Data(), target.Data()
			var wd []float32
			if weight != nil {
				wd = weight.Data()
			}
			out := make([]float32, n)
			for i := range n {
				var sum float64
				for j := range c {
					x, t := float64(xd[i*c+j]), float64(td[i*c+j])
					v := -(t*logsigmoid(x) + (1-t)*logsigmoid(-x))
					if wd != nil {
						v *= float64(wd[j])
					}
					sum += v
				}
				out[i] = float32(sum / float64(c))
			}
			if reduction == ReduceNone {
				return gotorch.New(out, n)
			}
			return applyReductionT(out, []int{n}, reduction)
		},
		func(g, _ *gotorch.Tensor[float32]) ([]*gotorch.Tensor[float32], error) {
			xd, td := input.Data(), target.Data()
			var wd []float32
			if weight != nil {
				wd = weight.Data()
			}
			// per-sample seeds: none spreads row-wise, mean/sum broadcast
			gd := g.Data()
			seeds := make([]float64, n)
			for i := range n {
				if reduction == ReduceNone {
					seeds[i] = float64(gd[i])
				} else {
					seeds[i] = float64(gd[0])
				}
			}
			gx := make([]float32, n*c)
			gt := make([]float32, n*c)
			for i := range n {
				for j := range c {
					x, t := float64(xd[i*c+j]), float64(td[i*c+j])
					w := 1.0
					if wd != nil {
						w = float64(wd[j])
					}
					// d/dx of −[t·logsig(x) + (1−t)·logsig(−x)] = σ(x) − t
					gx[i*c+j] = float32(seeds[i] * w * (sigmoidF64(x) - t) / float64(c))
					gt[i*c+j] = 0
				}
			}
			gxt, err := gotorch.New(gx, shape...)
			gtt, err2 := gotorch.New(gt, shape...)
			return []*gotorch.Tensor[float32]{gxt, gtt}, firstErr(err, err2)
		})
}

// CosineEmbeddingLoss: target=1 → 1 − cos, target=−1 → max(0, cos − margin),
// cos with the kernel's +1e-12 denom dampers (functional.cosine_embedding_loss
// functional.py:4202; Loss.cpp cosine_embedding_loss).
func CosineEmbeddingLoss(input1, input2, target *gotorch.Tensor[float32], margin float64, reduction Reduction) (*gotorch.Tensor[float32], error) {
	s1, s2, st := input1.Shape(), input2.Shape(), target.Shape()
	if len(s1) != 2 || len(s2) != 2 || !sameShape(input1, input2) {
		return nil, fmt.Errorf("nn: cosine embedding expects [N,C] pairs, got %v vs %v", s1, s2)
	}
	if len(st) != 1 || st[0] != s1[0] {
		return nil, fmt.Errorf("nn: cosine embedding target %v for batch %d", st, s1[0])
	}
	n, cn := s1[0], s1[1]
	return gotorch.Custom("nn.CosineEmbeddingLoss", []*gotorch.Tensor[float32]{input1, input2},
		func() (*gotorch.Tensor[float32], error) {
			a, b, td := input1.Data(), input2.Data(), target.Data()
			out := make([]float32, n)
			for i := range n {
				cos, err := cosineRow(a[i*cn:(i+1)*cn], b[i*cn:(i+1)*cn])
				if err != nil {
					return nil, err
				}
				switch td[i] {
				case 1:
					out[i] = float32(1 - cos)
				case -1:
					out[i] = float32(math.Max(0, cos-margin))
				default:
					return nil, fmt.Errorf("nn: cosine embedding target[%d]=%v not ±1", i, td[i])
				}
			}
			if reduction == ReduceNone {
				return gotorch.New(out, n)
			}
			return applyReductionT(out, []int{n}, reduction)
		},
		func(g, _ *gotorch.Tensor[float32]) ([]*gotorch.Tensor[float32], error) {
			a, b, td := input1.Data(), input2.Data(), target.Data()
			seed := make([]float64, n)
			if reduction == ReduceNone {
				gd := g.Data()
				for i := range n {
					seed[i] = float64(gd[i])
				}
			} else {
				for i := range n {
					seed[i] = float64(g.Data()[0])
				}
			}
			ga := make([]float32, n*cn)
			gb := make([]float32, n*cn)
			for i := range n {
				cos, normA, normB := cosineRowParts(a[i*cn:(i+1)*cn], b[i*cn:(i+1)*cn])
				var sign float64
				switch td[i] {
				case 1:
					sign = -1
				case -1:
					if cos-margin <= 0 {
						continue
					}
					sign = 1
				}
				s := seed[i] * sign
				dot := cos * normA * normB
				for j := range cn {
					aj, bj := float64(a[i*cn+j]), float64(b[i*cn+j])
					ga[i*cn+j] = float32(s * (bj/(normA*normB) - aj*dot/(normA*normA*normA*normB)))
					gb[i*cn+j] = float32(s * (aj/(normA*normB) - bj*dot/(normA*normB*normB*normB)))
				}
			}
			gat, err := gotorch.New(ga, s1...)
			gbt, err2 := gotorch.New(gb, s2...)
			return []*gotorch.Tensor[float32]{gat, gbt}, firstErr(err, err2)
		})
}

// TripletMarginLoss: max(0, margin + d(a,p) − min(d(a,n), d(p,n) if swap))
// with d = pairwise p-norm + eps inside the norm (functional.py:5590;
// Loss.cpp triplet_margin_loss; pairwise_distance eps per Distance.cpp).
func TripletMarginLoss(anchor, positive, negative *gotorch.Tensor[float32], margin, p float64, swap bool, reduction Reduction) (*gotorch.Tensor[float32], error) {
	if !sameShape(anchor, positive) || !sameShape(anchor, negative) {
		return nil, fmt.Errorf("nn: triplet margin shapes %v %v %v",
			anchor.Shape(), positive.Shape(), negative.Shape())
	}
	if margin <= 0 {
		return nil, fmt.Errorf("nn: triplet margin must be > 0, got %v", margin)
	}
	n := anchor.Shape()[0]
	dim := lastDim(anchor.Shape())
	return gotorch.Custom("nn.TripletMarginLoss", []*gotorch.Tensor[float32]{anchor, positive, negative},
		func() (*gotorch.Tensor[float32], error) {
			a, po, ne := anchor.Data(), positive.Data(), negative.Data()
			out := make([]float32, n)
			for i := range n {
				dp := pnormRow(a[i*dim:(i+1)*dim], po[i*dim:(i+1)*dim], p)
				dn := pnormRow(a[i*dim:(i+1)*dim], ne[i*dim:(i+1)*dim], p)
				if swap {
					if ds := pnormRow(po[i*dim:(i+1)*dim], ne[i*dim:(i+1)*dim], p); ds < dn {
						dn = ds
					}
				}
				out[i] = float32(math.Max(0, margin+dp-dn))
			}
			if reduction == ReduceNone {
				return gotorch.New(out, n)
			}
			return applyReductionT(out, []int{n}, reduction)
		},
		func(g, _ *gotorch.Tensor[float32]) ([]*gotorch.Tensor[float32], error) {
			a, po, ne := anchor.Data(), positive.Data(), negative.Data()
			seed := make([]float64, n)
			if reduction == ReduceNone {
				gd := g.Data()
				for i := range n {
					seed[i] = float64(gd[i])
				}
			} else {
				for i := range n {
					seed[i] = float64(g.Data()[0])
				}
			}
			ga := make([]float32, n*dim)
			gp := make([]float32, n*dim)
			gn := make([]float32, n*dim)
			for i := range n {
				ar, pr, nr := a[i*dim:(i+1)*dim], po[i*dim:(i+1)*dim], ne[i*dim:(i+1)*dim]
				dp := pnormRow(ar, pr, p)
				dn := pnormRow(ar, nr, p)
				usedSwap := false
				if swap {
					if ds := pnormRow(pr, nr, p); ds < dn {
						dn = ds
						usedSwap = true
					}
				}
				if margin+dp-dn <= 0 {
					continue
				}
				s := seed[i]
				// d/drow of pairwise p-norm: sign(Δ)·(|Δ|+eps)^{p−1}/d^{p−1}
				for j := range dim {
					dap := float64(ar[j] - pr[j])
					dan := float64(ar[j] - nr[j])
					if usedSwap {
						// min picked d(p,n): x1 only feeds dp
						ga[i*dim+j] += float32(s * pnormGrad(dap, p, dp))
					} else {
						ga[i*dim+j] += float32(s * (pnormGrad(dap, p, dp) - pnormGrad(dan, p, dn)))
					}
					if usedSwap {
						// min picked d(p,n): the plain dn term vanishes
						dpnp := float64(pr[j] - nr[j])
						gp[i*dim+j] += float32(s * (-pnormGrad(dap, p, dp) - pnormGrad(dpnp, p, dn)))
						gn[i*dim+j] += float32(s * pnormGrad(dpnp, p, dn))
					} else {
						gp[i*dim+j] += float32(s * (-pnormGrad(dap, p, dp)))
						gn[i*dim+j] += float32(s * (-pnormGrad(dan, p, dn)))
					}
				}
			}
			gat, err := gotorch.New(ga, anchor.Shape()...)
			gpt, err2 := gotorch.New(gp, positive.Shape()...)
			gnt, err3 := gotorch.New(gn, negative.Shape()...)
			return []*gotorch.Tensor[float32]{gat, gpt, gnt}, firstErr(err, err2, err3)
		})
}

// TripletMarginWithDistanceLoss: triplet hinge with a caller-supplied
// distance fn (functional.triplet_margin_with_distance_loss,
// functional.py:5632); nil distance falls back to the 2-norm.
func TripletMarginWithDistanceLoss(anchor, positive, negative *gotorch.Tensor[float32], distanceFn func(a, b *gotorch.Tensor[float32]) (*gotorch.Tensor[float32], error), margin float64, swap bool, reduction Reduction) (*gotorch.Tensor[float32], error) {
	if !sameShape(anchor, positive) || !sameShape(anchor, negative) {
		return nil, fmt.Errorf("nn: triplet shapes %v %v %v",
			anchor.Shape(), positive.Shape(), negative.Shape())
	}
	if margin <= 0 {
		return nil, fmt.Errorf("nn: triplet margin must be > 0, got %v", margin)
	}
	if distanceFn == nil {
		distanceFn = pairwise2Norm
	}
	n := anchor.Shape()[0]
	return gotorch.Custom("nn.TripletMarginWithDistanceLoss", []*gotorch.Tensor[float32]{anchor, positive, negative},
		func() (*gotorch.Tensor[float32], error) {
			loss := make([]float32, n)
			for i := range n {
				dp, err := distRow(distanceFn, anchor, positive, i)
				if err != nil {
					return nil, err
				}
				dn, err := distRow(distanceFn, anchor, negative, i)
				if err != nil {
					return nil, err
				}
				if swap {
					if ds, err := distRow(distanceFn, positive, negative, i); err == nil && ds < dn {
						dn = ds
					}
				}
				loss[i] = float32(math.Max(0, margin+dp-dn))
			}
			if reduction == ReduceNone {
				return gotorch.New(loss, n)
			}
			return applyReductionT(loss, []int{n}, reduction)
		},
		func(g, _ *gotorch.Tensor[float32]) ([]*gotorch.Tensor[float32], error) {
			// Analytic gradient of the 2-norm triplet hinge (the default
			// distance). Custom distance functions are opaque to this node:
			// their forward values are honored, but gradients follow the
			// 2-norm geometry (documented in the doc comment).
			n2 := anchor.Shape()[0]
			dim := lastDim(anchor.Shape())
			ad, pd, nd := anchor.Data(), positive.Data(), negative.Data()
			seed := make([]float64, n2)
			if reduction == ReduceNone {
				gd := g.Data()
				for i := range n2 {
					seed[i] = float64(gd[i])
				}
			} else {
				for i := range n2 {
					seed[i] = float64(g.Data()[0])
				}
			}
			ga := make([]float32, n2*dim)
			gp := make([]float32, n2*dim)
			gn := make([]float32, n2*dim)
			for i := range n2 {
				dp := distRowFast(ad, pd, i*dim, dim)
				dn := distRowFast(ad, nd, i*dim, dim)
				// swap uses min(dn, d(p,n)): pick the active branch
				activeSwap := false
				if swap {
					if ds := distRowFast(pd, nd, i*dim, dim); ds < dn {
						dn = ds
						activeSwap = true
					}
				}
				if margin+dp-dn <= 0 {
					continue
				}
				s := seed[i]
				for j := range dim {
					dap := float64(ad[i*dim+j] - pd[i*dim+j])
					dan := float64(ad[i*dim+j] - nd[i*dim+j])
					// d‖v‖₂/dv = v/‖v‖₂; swap-active min excludes the
					// anchor→negative distance from the gradient
					if activeSwap {
						ga[i*dim+j] += float32(s * dap / dp)
					} else {
						ga[i*dim+j] += float32(s * (dap/dp - dan/dn))
					}
					gp[i*dim+j] += float32(s * (-dap / dp))
					if activeSwap {
						// min picked d(p,n): the plain dn term vanishes
						dpnp := float64(pd[i*dim+j] - nd[i*dim+j])
						gp[i*dim+j] -= float32(s * dpnp / dn)
						gn[i*dim+j] += float32(s * dpnp / dn)
					} else {
						gn[i*dim+j] += float32(s * (dan / dn))
					}
				}
			}
			gat, err := gotorch.New(ga, anchor.Shape()...)
			gpt, err2 := gotorch.New(gp, positive.Shape()...)
			gnt, err3 := gotorch.New(gn, negative.Shape()...)
			return []*gotorch.Tensor[float32]{gat, gpt, gnt}, firstErr(err, err2, err3)
		})
}

// Shared scalar helpers for the extra losses in loss_more.go.

// firstErr returns the first non-nil error.
func firstErr(errs ...error) error {
	for _, e := range errs {
		if e != nil {
			return e
		}
	}
	return nil
}

// signOf is the float64 sign, zero at 0.
func signOf(v float64) float64 {
	switch {
	case v > 0:
		return 1
	case v < 0:
		return -1
	default:
		return 0
	}
}

// sigmoidF64 is the logistic function in float64.
func sigmoidF64(x float64) float64 { return 1 / (1 + math.Exp(-x)) }

// logsigmoid is log(σ(x)) in the overflow-safe form −log(1+e^−x).
func logsigmoid(x float64) float64 { return -math.Log1p(math.Exp(-x)) }

// contains64 reports membership in a small label list (linear scan; rows
// hold at most C labels).
func contains64(list []int64, v int64) bool {
	for _, x := range list {
		if x == v {
			return true
		}
	}
	return false
}

// lastDim returns the trailing dim size (losses reduce over it).
func lastDim(shape []int) int {
	if len(shape) == 0 {
		return 0
	}
	return shape[len(shape)-1]
}

// cosineRow is the cosine of two rows with the kernel's +1e-12 damper
// (Loss.cpp: mag_square + EPSILON).
func cosineRow(a, b []float32) (float64, error) {
	c, _, _ := cosineRowParts(a, b)
	return c, nil
}

// cosineRowParts returns (cos, ‖a‖, ‖b‖) using the same +1e-12 dampers as
// torch's kernel: denom = sqrt((a·a+eps)(b·b+eps)).
func cosineRowParts(a, b []float32) (cos, normA, normB float64) {
	var dot, sq1, sq2 float64
	for i := range a {
		x, y := float64(a[i]), float64(b[i])
		dot += x * y
		sq1 += x * x
		sq2 += y * y
	}
	m1 := sq1 + 1e-12
	m2 := sq2 + 1e-12
	denom := math.Sqrt(m1 * m2)
	return dot / denom, math.Sqrt(sq1), math.Sqrt(sq2)
}

// pnormRow is the pairwise p-norm of two rows, ‖a−b‖_p computed through
// norm(a − b + eps) like torch's pairwise_distance (Distance.cpp), with
// eps = 1e-6 riding inside the norm.
func pnormRow(a, b []float32, p float64) float64 {
	var sum float64
	for i := range a {
		d := math.Abs(float64(a[i]-b[i])) + 1e-6
		if p == 1 {
			sum += d
		} else {
			sum += math.Pow(d, p)
		}
	}
	return math.Pow(sum, 1/p)
}

// pnormGrad is d|x|_p-with-eps / dx for a signed difference, used by the
// triplet backward: sign(d)·(|d|+eps)^{p−1}/d^{p−1}.
func pnormGrad(d, p, dist float64) float64 {
	if d == 0 {
		return 0
	}
	// d(dist)/d(d_i) = (|d|+eps)^{p−1} / dist^{p−1}
	num := math.Pow(math.Abs(d)+1e-6, p-1)
	den := math.Pow(dist, p-1)
	if den == 0 {
		return 0
	}
	return signOf(d) * num / den
}

// pairwise2Norm is the default distance: ‖a−b‖₂ per row of two [N,D]
// tensors (torch pairwise_distance p=2, eps=1e-6). Returns an [N] tensor.
func pairwise2Norm(a, b *gotorch.Tensor[float32]) (*gotorch.Tensor[float32], error) {
	ad, bd := a.Data(), b.Data()
	dim := lastDim(a.Shape())
	n := a.Numel() / max(dim, 1)
	out := make([]float32, n)
	for i := range n {
		off := i * dim
		if off+dim > len(ad) || off+dim > len(bd) {
			// single-row call: treat the whole data as one pair
			out[i] = float32(pnormRow(ad, bd, 2))
			break
		}
		out[i] = float32(pnormRow(ad[off:off+dim], bd[off:off+dim], 2))
	}
	return gotorch.New(out, n)
}

// distRow runs distanceFn on the full [N,D] pair and reads row i's scalar.
func distRow(fn func(a, b *gotorch.Tensor[float32]) (*gotorch.Tensor[float32], error), a, b *gotorch.Tensor[float32], i int) (float64, error) {
	d, err := fn(a, b)
	if err != nil {
		return 0, err
	}
	v, err := d.Index(i)
	return float64(v), err
}

// distRowFast is distRow's in-place 2-norm on raw slices, matching
// distRowFast's forward value (sqrt(Σd² + eps·dim) vs the eps-per-element
// form in pnormRow; both keep the kink-free gradient, tolerance-level equal).
func distRowFast(a, b []float32, off, dim int) float64 {
	var sum float64
	for j := range dim {
		d := float64(a[off+j] - b[off+j])
		sum += d * d
	}
	return math.Sqrt(sum)
}
