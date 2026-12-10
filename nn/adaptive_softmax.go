package nn

// AdaptiveLogSoftmaxWithLoss (torch/nn/modules/adaptive.py, transcribed
// 2.12.1): Grave et al. 2016 efficient softmax approximation for large
// output spaces. Targets are partitioned by an increasing cutoff sequence:
// [0, cutoffs[0]) is the shortlist scored by one head matrix; targets
// [cutoffs[i], cutoffs[i+1]) form cluster i, scored by a two-layer cluster
// projection (Linear(in→in/div^i+1, bias=False) → Linear(hsz→osz,
// bias=False)). Every row's log-prob is head_logprob[gather] plus, for
// cluster targets, the cluster's local log_softmax; loss = (−output).mean().
//
// Layout (probed on torch 2.12.1, adaptive.py __init__): head_weight is
// [shortlist_size + n_clusters, in_features]; cluster i's projection is
// [clusterSize+1, in] → [osz, clusterSize+1] with
// hsz = floor(in_features / div_value^(i+1)) (a 0-size hidden dim is legal —
// probed [0,8]/[10,0] on torch); shortlist gather index for target t is t,
// for cluster i it is shortlist_size + i. predict() = argmax over the head
// with non-shortlist rows resolved through the full log-prob.

import (
	"fmt"
	"math"

	"github.com/aixfoundry/gotorch"
)

// ASMOutput carries AdaptiveLogSoftmaxWithLoss.Forward's two results
// (adaptive.py _ASMoutput namedtuple): the per-example target log-prob [N]
// and the scalar mean NLL. Loss carries the graph (Neg → Mean over the
// fused output node); Backward on it reaches input, head and engaged
// cluster projections.
type ASMOutput[T gotorch.DType] struct {
	Output *gotorch.Tensor[T] // [N] target log-probs
	Loss   *gotorch.Tensor[T] // 0-dim mean negative log likelihood
}

// AdaptiveLogSoftmaxWithLoss holds the head affine map and one two-layer
// projection per cluster. Children register as "head" and "0","1",… with
// the projections' own "0"/"1" linears so Parameters() mirrors
// named_parameters ("head.weight", "0.0.weight", …).
type AdaptiveLogSoftmaxWithLoss[T gotorch.DType] struct {
	Module[T]
	InFeatures, NClasses int
	Cutoffs              []int64 // validated input cutoffs (n_classes appended internally)
	DivValue             float64
	HeadBias             bool

	ShortlistSize int64
	NClusters     int
	HeadSize      int

	head      *Linear[T]
	tail      []*tailProjection[T]
	cutoffsEx []int64 // cutoffs + [n_classes]
}

// tailProjection is cluster i's two-layer projection (adaptive.py:
// Sequential(Linear(in, hsz, bias=False), Linear(hsz, osz, bias=False))).
type tailProjection[T gotorch.DType] struct {
	Module[T]
	i2h, h2o *Linear[T]
}

// newTailProjection builds one cluster projection; hsz may be 0 (torch
// probes allow the degenerate floor division result).
func newTailProjection[T gotorch.DType](inFeatures, hsz, osz int) (*tailProjection[T], error) {
	i2h, err := NewLinear[T](inFeatures, hsz, false)
	if err != nil {
		return nil, err
	}
	h2o, err := NewLinear[T](hsz, osz, false)
	if err != nil {
		return nil, err
	}
	return &tailProjection[T]{i2h: i2h, h2o: h2o}, nil
}

// forward runs the projection chain (cluster branch only; the shortlist
// score is the head log-prob itself).
func (p *tailProjection[T]) forward(input *gotorch.Tensor[T]) (*gotorch.Tensor[T], error) {
	h, err := p.i2h.Forward(input)
	if err != nil {
		return nil, err
	}
	return p.h2o.Forward(h)
}

// NewAdaptiveLogSoftmaxWithLoss validates cutoffs per adaptive.py __init__
// (non-empty, unique, strictly increasing ints in (0, n_classes−1]) and
// registers headWeight/headBias/tail parameters.
func NewAdaptiveLogSoftmaxWithLoss[T gotorch.DType](inFeatures, nClasses int, cutoffs []int64, divValue float64, headBias bool) (*AdaptiveLogSoftmaxWithLoss[T], error) {
	if len(cutoffs) == 0 {
		return nil, fmt.Errorf("nn: adaptive_log_softmax cutoffs should be a sequence of length larger than 0")
	}
	valid := true
	for i := range cutoffs {
		if cutoffs[i] <= 0 || int(cutoffs[i]) > nClasses-1 {
			valid = false
			break
		}
		if i > 0 && cutoffs[i] <= cutoffs[i-1] {
			valid = false
			break
		}
	}
	if !valid {
		return nil, fmt.Errorf("nn: adaptive_log_softmax cutoffs should be a sequence of unique, positive integers sorted in an increasing order, where each value is between 1 and n_classes-1 (got %v)", cutoffs)
	}
	if divValue <= 0 {
		return nil, fmt.Errorf("nn: adaptive_log_softmax div_value %v must be > 0", divValue)
	}
	m := &AdaptiveLogSoftmaxWithLoss[T]{
		InFeatures: inFeatures, NClasses: nClasses,
		Cutoffs:  append([]int64(nil), cutoffs...),
		DivValue: divValue, HeadBias: headBias,
	}
	m.cutoffsEx = append(append([]int64(nil), cutoffs...), int64(nClasses))
	m.ShortlistSize = m.cutoffsEx[0]
	m.NClusters = len(m.cutoffsEx) - 1
	m.HeadSize = int(m.ShortlistSize) + m.NClusters

	head, err := NewLinear[T](inFeatures, m.HeadSize, headBias)
	if err != nil {
		return nil, err
	}
	m.head = head
	if err := m.Module.RegisterModule("head", &head.Module); err != nil {
		return nil, err
	}
	for i := range m.NClusters {
		osz := int(m.cutoffsEx[i+1] - m.cutoffsEx[i])
		hsz := int(float64(inFeatures) / math.Pow(divValue, float64(i+1)))
		proj, err := newTailProjection[T](inFeatures, hsz, osz)
		if err != nil {
			return nil, err
		}
		m.tail = append(m.tail, proj)
		if err := proj.Module.RegisterModule("0", &proj.i2h.Module); err != nil {
			return nil, err
		}
		if err := proj.Module.RegisterModule("1", &proj.h2o.Module); err != nil {
			return nil, err
		}
		if err := m.Module.RegisterModule(fmt.Sprint(i), &proj.Module); err != nil {
			return nil, err
		}
	}
	return m, nil
}

// Head exposes the head affine layer (headWeight/headBias live there).
func (m *AdaptiveLogSoftmaxWithLoss[T]) Head() *Linear[T] { return m.head }

// Tail exposes cluster i's projection (nil out of range).
func (m *AdaptiveLogSoftmaxWithLoss[T]) Tail(i int) *tailProjection[T] {
	if i < 0 || i >= len(m.tail) {
		return nil
	}
	return m.tail[i]
}

// Forward computes (output, loss) per adaptive.py forward: rows whose target
// sits in the shortlist take head_logprob[target]; cluster rows take
// cluster_logprob[relative] + head_logprob[shortlist_size + cluster]; loss =
// (−output).mean() built as real Neg/Mean nodes over the fused output.
// Clusters with no target in the batch skip their projection entirely
// (adaptive.py's used_rows loop; gradient contribution of skipped rows is
// zero either way, full-batch projection values are row-independent).
// Target range, batch size and input rank are validated first (torch
// RuntimeError paths, probed).
func (m *AdaptiveLogSoftmaxWithLoss[T]) Forward(input *gotorch.Tensor[T], target []int64) (*ASMOutput[T], error) {
	shape := input.Shape()
	if len(shape) != 2 {
		return nil, fmt.Errorf("nn: adaptive_log_softmax expects [N,in] input, got %v", shape)
	}
	n := shape[0]
	if len(target) != n {
		return nil, fmt.Errorf("nn: adaptive_log_softmax %d targets for batch %d", len(target), n)
	}
	for i, t := range target {
		if t < 0 || int(t) >= m.NClasses {
			return nil, fmt.Errorf("nn: adaptive_log_softmax target values should be in [0,%d], but target[%d]=%d was found", m.NClasses-1, i, t)
		}
	}
	headOut, err := m.head.Forward(input)
	if err != nil {
		return nil, err
	}
	// Engaged clusters project the full batch; row routing happens in the
	// fused node (values) and its backward (row-scattered grads).
	type engaged struct {
		ci int
		co *gotorch.Tensor[T] // projection output [N, osz] (graph tensor)
	}
	branches := make([]engaged, 0, m.NClusters)
	inputs := []*gotorch.Tensor[T]{headOut}
	for i := range m.NClusters {
		lo, hi := m.cutoffsEx[i], m.cutoffsEx[i+1]
		used := false
		for _, t := range target {
			if t >= lo && t < hi {
				used = true
				break
			}
		}
		if !used {
			continue
		}
		co, err := m.tail[i].forward(input)
		if err != nil {
			return nil, err
		}
		branches = append(branches, engaged{ci: i, co: co})
		inputs = append(inputs, co)
	}
	// Routing table: per row the branch index into branches (−1 = shortlist)
	// and the gathered column (target, or relative target per cluster).
	rowBranch := make([]int, n)
	rowCol := make([]int, n)
	for r, t := range target {
		if t < m.ShortlistSize {
			rowBranch[r], rowCol[r] = -1, int(t)
			continue
		}
		for bi, b := range branches {
			if t >= m.cutoffsEx[b.ci] && t < m.cutoffsEx[b.ci+1] {
				rowBranch[r], rowCol[r] = bi, int(t)-int(m.cutoffsEx[b.ci])
				break
			}
		}
	}
	// Saved raw data for the fused forward/backward (Closures pin the
	// forward storage so backward never re-runs the projections).
	hd := append([]T(nil), headOut.Data()...)
	hc := headOut.Shape()[1]
	type savedCo struct {
		data []T
		osz  int
	}
	saved := make([]savedCo, len(branches))
	for bi, b := range branches {
		saved[bi] = savedCo{append([]T(nil), b.co.Data()...), b.co.Shape()[1]}
	}
	shortlist := int(m.ShortlistSize)

	out, err := gotorch.Custom("nn.AdaptiveLogSoftmaxWithLoss", inputs,
		func() (*gotorch.Tensor[T], error) {
			// head log-softmax rows (stable), then per-row gather
			gh := make([]float64, n*hc)
			for r := range n {
				base := r * hc
				mx := toF64(hd[base])
				for j := 1; j < hc; j++ {
					mx = max(mx, toF64(hd[base+j]))
				}
				var sum float64
				for j := range hc {
					sum += math.Exp(toF64(hd[base+j]) - mx)
				}
				logZ := mx + math.Log(sum)
				for j := range hc {
					gh[base+j] = toF64(hd[base+j]) - logZ
				}
			}
			out := make([]T, n)
			for r := range n {
				bi := rowBranch[r]
				if bi < 0 {
					out[r] = fromF64[T](gh[r*hc+rowCol[r]])
					continue
				}
				// cluster branch: local log-softmax + head gate column
				co := saved[bi]
				base := r * co.osz
				mx := toF64(co.data[base])
				for j := 1; j < co.osz; j++ {
					mx = max(mx, toF64(co.data[base+j]))
				}
				var sum float64
				for j := range co.osz {
					sum += math.Exp(toF64(co.data[base+j]) - mx)
				}
				logZ := mx + math.Log(sum)
				local := toF64(co.data[base+rowCol[r]]) - logZ
				out[r] = fromF64[T](local + gh[r*hc+shortlist+branches[bi].ci])
			}
			return gotorch.New(out, n)
		},
		func(g, _ *gotorch.Tensor[T]) ([]*gotorch.Tensor[T], error) {
			gd := g.Data()
			// dL/d head_logprob: seed at each row's gathered column; then
			// through the row log-softmax jacobian dz = g − p·Σg.
			gh := make([]float64, n*hc)
			for r := range n {
				col := rowCol[r]
				if rowBranch[r] >= 0 {
					col = shortlist + branches[rowBranch[r]].ci
				}
				gh[r*hc+col] = toF64(gd[r])
			}
			ghd := make([]T, n*hc)
			for r := range n {
				base := r * hc
				mx := toF64(hd[base])
				for j := 1; j < hc; j++ {
					mx = max(mx, toF64(hd[base+j]))
				}
				var sum float64
				for j := range hc {
					sum += math.Exp(toF64(hd[base+j]) - mx)
				}
				logZ := mx + math.Log(sum)
				var gsum float64
				for j := range hc {
					gsum += gh[base+j]
				}
				for j := range hc {
					p := math.Exp(toF64(hd[base+j]) - logZ)
					ghd[base+j] = fromF64[T](gh[base+j] - p*gsum)
				}
			}
			gHead, err := gotorch.New(ghd, n, hc)
			if err != nil {
				return nil, err
			}
			grads := []*gotorch.Tensor[T]{gHead}
			// cluster proj grads: seed δ(col) rows, log-softmax jacobian, zero
			// on non-target rows (skipped clusters drop their slot via the
			// inputs list — one grad per input, in order).
			for bi := range branches {
				co := saved[bi]
				gco := make([]T, n*co.osz)
				for r := range n {
					if rowBranch[r] != bi {
						continue
					}
					base := r * co.osz
					mx := toF64(co.data[base])
					for j := 1; j < co.osz; j++ {
						mx = max(mx, toF64(co.data[base+j]))
					}
					var sum float64
					for j := range co.osz {
						sum += math.Exp(toF64(co.data[base+j]) - mx)
					}
					logZ := mx + math.Log(sum)
					seed := toF64(gd[r])
					for j := range co.osz {
						p := math.Exp(toF64(co.data[base+j]) - logZ)
						var gj float64
						if j == rowCol[r] {
							gj = seed - p*seed
						} else {
							gj = -p * seed
						}
						gco[base+j] = fromF64[T](gj)
					}
				}
				gt, err := gotorch.New(gco, n, co.osz)
				if err != nil {
					return nil, err
				}
				grads = append(grads, gt)
			}
			return grads, nil
		})
	if err != nil {
		return nil, err
	}
	neg, err := out.Neg()
	if err != nil {
		return nil, err
	}
	loss, err := neg.Mean()
	if err != nil {
		return nil, err
	}
	return &ASMOutput[T]{Output: out, Loss: loss}, nil
}

// FullLogProb computes log-probs for all n_classes (adaptive.py
// _get_full_log_prob/log_prob): shortlist columns are the head log-probs;
// cluster class c in cluster i gets cluster_log_softmax(c) +
// head_logprob[shortlist_size + i]. Values-only (NoGrad): the predict path
// is non-differentiable in torch usage and the loss node owns the graph.
func (m *AdaptiveLogSoftmaxWithLoss[T]) FullLogProb(input *gotorch.Tensor[T]) (*gotorch.Tensor[T], error) {
	var out *gotorch.Tensor[T]
	var ferr error
	gotorch.NoGrad(func() error {
		out, ferr = m.fullLogProb(input)
		return ferr
	})
	return out, ferr
}

// fullLogProb is FullLogProb's body without the NoGrad wrapper (predict
// calls it inside its own NoGrad).
func (m *AdaptiveLogSoftmaxWithLoss[T]) fullLogProb(input *gotorch.Tensor[T]) (*gotorch.Tensor[T], error) {
	shape := input.Shape()
	if len(shape) != 2 {
		return nil, fmt.Errorf("nn: adaptive_log_softmax expects [N,in] input, got %v", shape)
	}
	n := shape[0]
	headOut, err := m.head.Forward(input)
	if err != nil {
		return nil, err
	}
	hd := headOut.Data()
	hc := headOut.Shape()[1]
	gh := make([]float64, n*hc)
	for r := range n {
		base := r * hc
		mx := toF64(hd[base])
		for j := 1; j < hc; j++ {
			mx = max(mx, toF64(hd[base+j]))
		}
		var sum float64
		for j := range hc {
			sum += math.Exp(toF64(hd[base+j]) - mx)
		}
		logZ := mx + math.Log(sum)
		for j := range hc {
			gh[base+j] = toF64(hd[base+j]) - logZ
		}
	}
	out := make([]T, n*m.NClasses)
	shortlist := int(m.ShortlistSize)
	for r := range n {
		for j := range shortlist {
			out[r*m.NClasses+j] = fromF64[T](gh[r*hc+j])
		}
	}
	for i := range m.NClusters {
		co, err := m.tail[i].forward(input)
		if err != nil {
			return nil, err
		}
		cd := co.Data()
		osz := co.Shape()[1]
		lo := int(m.cutoffsEx[i])
		for r := range n {
			base := r * osz
			mx := toF64(cd[base])
			for j := 1; j < osz; j++ {
				mx = max(mx, toF64(cd[base+j]))
			}
			var sum float64
			for j := range osz {
				sum += math.Exp(toF64(cd[base+j]) - mx)
			}
			logZ := mx + math.Log(sum)
			gate := gh[r*hc+shortlist+i]
			for j := range osz {
				out[r*m.NClasses+lo+j] = fromF64[T](toF64(cd[base+j]) - logZ + gate)
			}
		}
	}
	return gotorch.New(out, n, m.NClasses)
}

// Predict returns the per-row argmax class (adaptive.py predict): rows whose
// head argmax stays in the shortlist take it directly; the rest resolve
// through the full log-prob. Non-differentiable (values-only, NoGrad).
func (m *AdaptiveLogSoftmaxWithLoss[T]) Predict(input *gotorch.Tensor[T]) (*gotorch.Tensor[int64], error) {
	var out *gotorch.Tensor[int64]
	var perr error
	gotorch.NoGrad(func() error {
		out, perr = m.predict(input)
		return perr
	})
	return out, perr
}

// predict is Predict's body without the NoGrad wrapper.
func (m *AdaptiveLogSoftmaxWithLoss[T]) predict(input *gotorch.Tensor[T]) (*gotorch.Tensor[int64], error) {
	shape := input.Shape()
	if len(shape) != 2 {
		return nil, fmt.Errorf("nn: adaptive_log_softmax expects [N,in] input, got %v", shape)
	}
	n := shape[0]
	headOut, err := m.head.Forward(input)
	if err != nil {
		return nil, err
	}
	hd := headOut.Data()
	hc := headOut.Shape()[1]
	shortlist := int(m.ShortlistSize)
	res := make([]int64, n)
	need := []int{}
	for r := range n {
		best, bi := toF64(hd[r*hc]), 0
		for j := 1; j < hc; j++ {
			if v := toF64(hd[r*hc+j]); v > best {
				best, bi = v, j
			}
		}
		if bi < shortlist {
			res[r] = int64(bi)
		} else {
			need = append(need, r)
			res[r] = -1
		}
	}
	if len(need) == 0 {
		return gotorch.New(res, n)
	}
	lp, err := m.fullLogProb(input)
	if err != nil {
		return nil, err
	}
	ld := lp.Data()
	for _, r := range need {
		best, bi := toF64(ld[r*m.NClasses]), 0
		for j := 1; j < m.NClasses; j++ {
			if v := toF64(ld[r*m.NClasses+j]); v > best {
				best, bi = v, j
			}
		}
		res[r] = int64(bi)
	}
	return gotorch.New(res, n)
}
