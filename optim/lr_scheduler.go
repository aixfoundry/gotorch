package optim

import (
	"math"

	"github.com/aixfoundry/gotorch"
)

// lr_scheduler.py transcription (torch/optim/lr_scheduler.py is the semantic
// authority; formulas cite the snapshot's line numbers). The scheduler wraps
// any Optimizer[T] by its Groups() slice — one concrete LRScheduler serves all
// eleven group-based optimizers at a given dtype (LBFGS has no per-group LR
// and is outside the Optimizer interface).
//
// Design: PyTorch subclasses override get_lr(); here each constructor binds a
// plain function computing the per-group next LRs from (epoch, baseLRs,
// currentLRs). Step() bumps last_epoch, calls the function, writes the LRs
// back into the optimizer's groups (lr_scheduler.py:284-302 _update_lr) and
// caches them for LR(). Construction runs step() once with last_epoch 0
// semantics (initial_lr preserved, lr_scheduler.py:130-148 + :176-180
// _initial_step), so epoch 0 keeps the base LR.

// LRScheduler adjusts every param group's LR on Step (lr_scheduler.py:95).
// LR() returns the last computed rate of the first group (all groups move
// together under these schedules unless their base LRs differ; per-group
// rates are readable from the optimizer's Groups afterwards).
type LRScheduler[T gotorch.Float] struct {
	opt     Optimizer[T]
	baseLRs []float64 // initial_lr per group (lr_scheduler.py:145-147)
	epoch   int       // last_epoch, counts Step() calls
	lastLRs []float64 // _last_lr (lr_scheduler.py:201-217)
	getLR   func(s *LRScheduler[T], baseLRs, lrs []float64) []float64
}

// newScheduler snapshots the group LRs as base_lrs and performs the initial
// step WITHOUT advancing the epoch (lr_scheduler.py:176-180: the constructor
// step leaves last_epoch at 0 with lr = base).
func newScheduler[T gotorch.Float](o Optimizer[T], getLR func(s *LRScheduler[T], baseLRs, lrs []float64) []float64) *LRScheduler[T] {
	gs := o.Groups()
	s := &LRScheduler[T]{opt: o, getLR: getLR}
	for _, g := range gs {
		s.baseLRs = append(s.baseLRs, g.LR)
	}
	s.lastLRs = getLR(s, s.baseLRs, s.baseLRs)
	return s
}

// writeLRs stores computed rates into the live groups (lr_scheduler.py:296-297).
func (s *LRScheduler[T]) writeLRs(lrs []float64) {
	gs := s.opt.Groups()
	for i := range gs {
		gs[i].LR = lrs[i]
	}
	s.lastLRs = append([]float64(nil), lrs...)
}

// Step advances last_epoch and updates every group's LR
// (lr_scheduler.py:238-302: last_epoch += 1 then get_lr, no closed-form
// epoch-arg path — the deprecated step(epoch) form is not exposed).
func (s *LRScheduler[T]) Step() {
	s.epoch++ // lr_scheduler.py:287
	lrs := make([]float64, len(s.baseLRs))
	cur := s.opt.Groups()
	for i := range cur {
		lrs[i] = cur[i].LR
	}
	s.writeLRs(s.getLR(s, s.baseLRs, lrs))
}

// LR returns the current (last computed) LR of the first group; groups with
// distinct base LRs can be read from the optimizer's Groups.
func (s *LRScheduler[T]) LR() float64 { return s.lastLRs[0] }

// — concrete schedules —
// Every constructor accepts any Optimizer[T] (SGD, Adam, AdamW, Adagrad,
// RMSProp, Adadelta, Adamax, ASGD, NAdam, RAdam); T is inferred from the
// optimizer, so scheduler call sites stay unchanged. The *SGD names are
// historical from when the scheduler was bound to concrete types.

// NewStepLR decays each group's LR by gamma every stepSize epochs
// (lr_scheduler.py:592-681 StepLR). get_lr :661-663: at epoch 0 (and any
// non-multiple) keep the current LR; at a positive multiple multiply the
// current LR by gamma.
func NewStepLR[T gotorch.Float](o Optimizer[T], stepSize int, gamma float64) *LRScheduler[T] {
	if stepSize <= 0 {
		panic("optim: step_size must be a positive integer") // :628-631
	}
	return newScheduler(o, func(s *LRScheduler[T], _, lrs []float64) []float64 {
		if s.epoch == 0 || s.epoch%stepSize != 0 { // :661
			return lrs
		}
		out := append([]float64(nil), lrs...)
		for i := range out {
			out[i] *= gamma // :663
		}
		return out
	})
}

// NewExponentialLRSGD multiplies each group's LR by gamma every epoch
// (lr_scheduler.py:1020-1092 ExponentialLR). get_lr :1073-1077: the
// constructor's initial step returns the LR unchanged (_is_initial), every
// real step multiplies by gamma.
func NewExponentialLRSGD[T gotorch.Float](o Optimizer[T], gamma float64) *LRScheduler[T] {
	return newScheduler(o, func(s *LRScheduler[T], baseLRs, lrs []float64) []float64 {
		if s.epoch == 0 { // _is_initial :1075
			return lrs
		}
		out := append([]float64(nil), lrs...)
		for i := range out {
			out[i] *= gamma // :1077
		}
		return out
	})
}

// NewCosineAnnealingLR anneals each group's LR with a cosine envelope over
// tMax epochs (lr_scheduler.py:1351-1488 CosineAnnealingLR, eta_min=0). The
// closed form :1482-1488 is used at every step (its recursive form :1461-1467
// is numerically identical for eta_min=0; the :1443-1452 warm-resume branch
// does not apply without checkpoint restoration).
func NewCosineAnnealingLR[T gotorch.Float](o Optimizer[T], tMax int) *LRScheduler[T] {
	return newScheduler(o, func(s *LRScheduler[T], baseLRs, _ []float64) []float64 {
		out := make([]float64, len(baseLRs))
		for i, b := range baseLRs {
			// lr_scheduler.py:1483-1487 (eta_min = 0)
			out[i] = b * (1 + math.Cos(math.Pi*float64(s.epoch)/float64(tMax))) / 2
		}
		return out
	})
}

// NewMultiStepLR decays each group's LR by gamma when the epoch reaches any
// milestone (lr_scheduler.py:684-775 MultiStepLR). get_lr :751-756: at a
// milestone multiply the current LR by gamma^count (Counter semantics,
// duplicate milestones compound — rejected here as invalid input instead).
func NewMultiStepLR[T gotorch.Float](o Optimizer[T], milestones []int, gamma float64) *LRScheduler[T] {
	for i, m := range milestones {
		if i > 0 && m <= milestones[i-1] {
			panic("optim: milestones must be increasing") // :692 "Must be increasing"
		}
	}
	return newScheduler(o, func(s *LRScheduler[T], _, lrs []float64) []float64 {
		out := append([]float64(nil), lrs...)
		for _, m := range milestones {
			if s.epoch == m {
				for i := range out {
					out[i] *= gamma // :753-756 (count==1 after the sorted check)
				}
			}
		}
		return out
	})
}

// NewLambdaLR scales each group's base LR by fn(epoch)
// (lr_scheduler.py:343-466 LambdaLR). get_lr :463-466: base_lr·lambda(epoch).
func NewLambdaLR[T gotorch.Float](o Optimizer[T], fn func(epoch int) float64) *LRScheduler[T] {
	return newScheduler(o, func(s *LRScheduler[T], baseLRs, _ []float64) []float64 {
		f := fn(s.epoch)
		out := make([]float64, len(baseLRs))
		for i, b := range baseLRs {
			out[i] = b * f // :464
		}
		return out
	})
}
