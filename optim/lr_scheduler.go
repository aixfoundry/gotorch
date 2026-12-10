package optim

import (
	"fmt"
	"math"
	"slices"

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
	for i := range gs {
		if gs[i].schedBase == nil { // initial_lr setdefault, lr_scheduler.py:128-131
			v := gs[i].LR
			gs[i].schedBase = &v
		}
		s.baseLRs = append(s.baseLRs, *gs[i].schedBase)
	}
	// The initial step also writes the computed LRs into the live groups
	// (lr_scheduler.py:176-180 _initial_step → step → _update_lr :296-297);
	// recursive schedules such as ConstantLR/LinearLR read group["lr"] back.
	s.writeLRs(getLR(s, s.baseLRs, s.baseLRs))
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

// resetTo re-anchors a sub-scheduler at its epoch-0 value computed from its
// base LRs — the Go equivalent of torch's SequentialLR milestone jump
// (lr_scheduler.py:1191 scheduler._update_lr(0), which applies the incoming
// scheduler's closed-form epoch-0 LR). Sub-schedulers whose torch closed form
// differs from the epoch-0 recursive path (MultiplicativeLR applies λ(0))
// deviate at the single boundary step.
func resetTo[T gotorch.Float](s *LRScheduler[T]) {
	s.epoch = 0
	s.writeLRs(s.getLR(s, s.baseLRs, s.baseLRs))
}

// — additional schedules (lr_scheduler.py transcriptions, torch 2.12.1) —

// NewConstantLR holds each group's LR at factor×base for the first totalIters
// steps, then restores the base LR (lr_scheduler.py:773-875 ConstantLR).
// get_lr :858-865: at epoch 0 scale by factor; when the epoch REACHES
// total_iters unscale by 1/factor; all other epochs keep the LR.
func NewConstantLR[T gotorch.Float](o Optimizer[T], factor float64, totalIters int) *LRScheduler[T] {
	if factor > 1.0 || factor < 0 {
		panic("optim: Constant multiplicative factor expected to be between 0 and 1") // :806-809
	}
	if totalIters <= 0 {
		panic("optim: total_iters must be a positive integer")
	}
	return newScheduler(o, func(s *LRScheduler[T], _, lrs []float64) []float64 {
		out := append([]float64(nil), lrs...)
		switch {
		case s.epoch == 0: // :858
			for i := range out {
				out[i] *= factor
			}
		case s.epoch != totalIters: // :861-862 unchanged
		default: // epoch == total_iters :863-865
			for i := range out {
				out[i] *= 1.0 / factor
			}
		}
		return out
	})
}

// NewLinearLR interpolates each group's LR multiplicatively from startFactor
// to endFactor across totalIters steps (lr_scheduler.py:877-1080 LinearLR).
// get_lr :959-976: at epoch 0 scale by start_factor; after total_iters keep
// the LR; otherwise the recursive ratio :967-976.
func NewLinearLR[T gotorch.Float](o Optimizer[T], startFactor, endFactor float64, totalIters int) *LRScheduler[T] {
	if startFactor > 1.0 || startFactor <= 0 {
		panic("optim: Starting multiplicative factor expected to be greater than 0 and less or equal to 1") // :919-922
	}
	if endFactor > 1.0 || endFactor < 0 {
		panic("optim: Ending multiplicative factor expected to be between 0 and 1") // :924-927
	}
	if totalIters <= 0 {
		panic("optim: total_iters must be a positive integer")
	}
	return newScheduler(o, func(s *LRScheduler[T], _, lrs []float64) []float64 {
		if s.epoch == 0 { // :959
			out := append([]float64(nil), lrs...)
			for i := range out {
				out[i] *= startFactor
			}
			return out
		}
		if s.epoch > totalIters { // :966 (epoch 0 is the initial step here)
			return lrs
		}
		ratio := 1.0 + (endFactor-startFactor)/
			(float64(totalIters)*startFactor+float64(s.epoch-1)*(endFactor-startFactor)) // :967-975
		out := append([]float64(nil), lrs...)
		for i := range out {
			out[i] *= ratio
		}
		return out
	})
}

// NewMultiplicativeLR multiplies each group's current LR by fn(step) every
// step (lr_scheduler.py:469-660 MultiplicativeLR). get_lr :575-585: the
// initial step keeps the LR; each real step applies lambda(last_epoch).
func NewMultiplicativeLR[T gotorch.Float](o Optimizer[T], fn func(step int) float64) *LRScheduler[T] {
	if fn == nil {
		panic("optim: lr_lambda should be a function") // :506-508
	}
	return newScheduler(o, func(s *LRScheduler[T], _, lrs []float64) []float64 {
		if s.epoch == 0 { // initial step keeps the LR (:581 _is_initial)
			return lrs
		}
		f := fn(s.epoch)
		out := append([]float64(nil), lrs...)
		for i := range out {
			out[i] *= f // :583
		}
		return out
	})
}

// NewPolynomialLR decays each group's LR by the polynomial
// base·(endFactor + (1−endFactor)·(1 − min(epoch,totalIters)/totalIters)^power)
// (lr_scheduler.py:1236-1330 PolynomialLR; closed form :1314-1330).
// endFactor=0 reproduces torch exactly (decay to 0); endFactor>0 generalizes
// the common "decay to a floor" variant. The closed form is used at every
// step; torch's recursive step path (:1305-1310) matches it to ~1 ulp.
func NewPolynomialLR[T gotorch.Float](o Optimizer[T], power float64, totalIters int, endFactor float64) *LRScheduler[T] {
	if totalIters <= 0 {
		panic("optim: total_iters must be a positive integer")
	}
	return newScheduler(o, func(s *LRScheduler[T], baseLRs, _ []float64) []float64 {
		e := min(s.epoch, totalIters) // :1318 min(total_iters, last_epoch)
		decay := math.Pow(1.0-float64(e)/float64(totalIters), power)
		out := make([]float64, len(baseLRs))
		for i, b := range baseLRs {
			out[i] = b * (endFactor + (1.0-endFactor)*decay)
		}
		return out
	})
}

// NewCosineAnnealingWarmRestarts anneals each group's LR with warm restarts
// (lr_scheduler.py:2097-2275 CosineAnnealingWarmRestarts, eta_min=0): the LR
// follows base·(1+cos(π·T_cur/T_i))/2, restarting at base every T_0 steps
// with the period growing by T_mult. step :2240-2246: advance T_cur; when it
// reaches T_i wrap modulo and grow T_i. The restart state lives in the
// closure; the constructor's initial step (epoch 0) computes the epoch-0 value
// without advancing (:2237 epoch=0 when last_epoch<0).
func NewCosineAnnealingWarmRestarts[T gotorch.Float](o Optimizer[T], t0, tMult int) *LRScheduler[T] {
	if t0 <= 0 {
		panic("optim: Expected positive integer T_0") // :2180-2181
	}
	if tMult < 1 {
		panic("optim: Expected integer T_mult >= 1") // :2182-2183
	}
	ti, tcur := t0, 0
	return newScheduler(o, func(s *LRScheduler[T], baseLRs, _ []float64) []float64 {
		if s.epoch > 0 { // :2239-2246 (the constructor call is the epoch-0 step)
			tcur++
			if tcur >= ti {
				tcur %= ti
				ti *= tMult
			}
		}
		out := make([]float64, len(baseLRs))
		for i, b := range baseLRs {
			out[i] = b * (1 + math.Cos(math.Pi*float64(tcur)/float64(ti))) / 2 // :2222-2227
		}
		return out
	})
}

// NewCyclicLR triangles each group's LR between baseLR and maxLR over a cycle
// of stepSizeUp + stepSizeDown steps (lr_scheduler.py:1780-2100 CyclicLR).
// get_lr :2036-2049: cycle = floor(1 + epoch/total_size); x is the fractional
// position in the cycle; scale rises linearly to the stepSizeUp fraction and
// falls back. Modes: "triangular" (no scaling), "triangular2" (halve the
// amplitude each cycle :1998-2000), "exp_range" (gamma^epoch, per-iteration
// scaling :2001-2003). stepSizeDown <= 0 means "same as up" (torch None).
// Unlike the other schedulers, the constructor replaces the group LR with
// baseLR (:1951-1953). Momentum cycling is not implemented; pass
// cycle_momentum=False semantics.
func NewCyclicLR[T gotorch.Float](o Optimizer[T], baseLR, maxLR float64, stepSizeUp, stepSizeDown int, mode string, gamma float64) *LRScheduler[T] {
	if stepSizeUp <= 0 {
		panic("optim: step_size_up must be a positive integer")
	}
	if stepSizeDown <= 0 { // torch None → step_size_up :1957-1960
		stepSizeDown = stepSizeUp
	}
	switch mode {
	case "triangular", "triangular2", "exp_range":
	default:
		panic("optim: mode is invalid and scale_fn is None") // :1970-1972
	}
	// torch overrides the group LR with base_lr (:1951-1953) before the
	// initial step, so the scheduler's base snapshot is the provided floor.
	for i := range o.Groups() {
		o.Groups()[i].LR = baseLR
	}
	totalSize := float64(stepSizeUp + stepSizeDown)
	stepRatio := float64(stepSizeUp) / totalSize
	return newScheduler(o, func(s *LRScheduler[T], baseLRs, _ []float64) []float64 {
		cycle := math.Floor(1 + float64(s.epoch)/totalSize) // :2037
		x := 1.0 + float64(s.epoch)/totalSize - cycle       // :2038
		scale := x / stepRatio                              // :2040
		if x > stepRatio {
			scale = (x - 1) / (stepRatio - 1) // :2042
		}
		out := make([]float64, len(baseLRs))
		for i, b := range baseLRs {
			height := (maxLR - b) * scale // :2045 base_height
			var lr float64
			switch mode { // :2047-2051
			case "triangular2":
				lr = b + height*(1/math.Pow(2, float64(cycle-1))) // :1998-2000
			case "exp_range":
				lr = b + height*math.Pow(gamma, float64(s.epoch)) // :2001-2003
			default:
				lr = b + height // triangular: scale_fn == 1
			}
			out[i] = lr
		}
		return out
	})
}

// NewOneCycleLR applies the 1cycle policy: cosine warm-up from
// maxLR/divFactor to maxLR over pctStart·totalSteps steps, then cosine decay
// to initial/finalDivFactor (lr_scheduler.py:2277-2620 OneCycleLR, anneal
// strategy "cos", two-phase :2431-2444). get_lr :2556-2612: locate the phase
// for the current step and interpolate; stepping beyond totalSteps (the
// last_epoch > total_steps check :2568-2570) panics. The constructor replaces
// the group LR with maxLR/divFactor (:2471-2475). Momentum cycling is not
// implemented; pass cycle_momentum=False semantics.
func NewOneCycleLR[T gotorch.Float](o Optimizer[T], maxLR float64, totalSteps int, pctStart, divFactor, finalDivFactor float64) *LRScheduler[T] {
	if totalSteps <= 0 {
		panic("optim: Expected positive integer total_steps") // :2351-2353
	}
	if pctStart < 0 || pctStart > 1 {
		panic("optim: Expected float between 0 and 1 pct_start") // :2447-2450
	}
	if divFactor <= 0 || finalDivFactor <= 0 {
		panic("optim: div_factor and final_div_factor must be positive")
	}
	initial := maxLR / divFactor                  // :2472
	minLR := initial / finalDivFactor             // :2474
	endWarmup := pctStart*float64(totalSteps) - 1 // phase 0 end_step :2433
	for i := range o.Groups() {
		o.Groups()[i].LR = initial // :2472
	}
	return newScheduler(o, func(s *LRScheduler[T], baseLRs, _ []float64) []float64 {
		if s.epoch > totalSteps { // :2568-2570
			panic(fmt.Sprintf("optim: Tried to step %d times. The specified number of total steps is %d", s.epoch, totalSteps))
		}
		startStep, startLR, endLR := 0.0, baseLRs[0], maxLR // phase 0 :2431-2437
		phaseEnd := endWarmup
		if float64(s.epoch) > endWarmup { // phase 1 (last) :2438-2444
			startStep, startLR, endLR = endWarmup, maxLR, minLR
			phaseEnd = float64(totalSteps - 1) // :2440
		}
		pct := (float64(s.epoch) - startStep) / (phaseEnd - startStep) // :2580
		cosOut := math.Cos(math.Pi*pct) + 1                            // :2516-2518 _annealing_cos
		out := make([]float64, len(baseLRs))
		for i := range baseLRs {
			out[i] = endLR + (startLR-endLR)/2.0*cosOut
		}
		return out
	})
}

// milestoneIndex reports which sequential segment owns epoch: idx counts the
// milestones ≤ epoch (bisect_right, lr_scheduler.py:1189) and atBoundary says
// the epoch REACHED a milestone (the incoming scheduler re-anchors there,
// :1191 _update_lr(0)).
func milestoneIndex(milestones []int, epoch int) (idx int, atBoundary bool) {
	pos, found := slices.BinarySearch(milestones, epoch)
	if found {
		return pos + 1, true
	}
	return pos, false
}

// NewSequentialLR chains schedulers so each is active between consecutive
// milestones (lr_scheduler.py:1082-1233 SequentialLR). At each Step the
// scheduler owning the current segment advances (:1192); when the epoch
// REACHES a milestone the incoming scheduler is re-anchored at its epoch-0
// value from its base LRs (:1191 _update_lr(0), closed-form semantics — see
// resetTo). The constructor re-applies the first scheduler's initial step so
// the LR is the first schedule's epoch-0 value (:1172-1184).
func NewSequentialLR[T gotorch.Float](o Optimizer[T], schedulers []*LRScheduler[T], milestones []int) *LRScheduler[T] {
	if len(schedulers) < 1 {
		panic("optim: SequentialLR expects at least one scheduler") // :1115-1117
	}
	if len(milestones) != len(schedulers)-1 {
		panic("optim: SequentialLR expects number of schedulers provided to be one more than the number of milestone points") // :1156-1160
	}
	for i, m := range milestones {
		if i > 0 && m <= milestones[i-1] {
			panic("optim: milestones must be increasing")
		}
	}
	for _, s := range schedulers {
		if s.opt != o {
			panic("optim: SequentialLR expects all schedulers to belong to the same optimizer") // :1140-1145
		}
	}
	// The chain's own epoch drives segment selection; the active segment's
	// cached LRs are mirrored into the chain (:1193 _last_lr).
	chain := newScheduler(o, func(s *LRScheduler[T], _, _ []float64) []float64 {
		if s.epoch > 0 { // constructor pass must not advance anyone
			idx, atBoundary := milestoneIndex(milestones, s.epoch)
			if atBoundary {
				resetTo(schedulers[idx]) // :1191 _update_lr(0)
			} else {
				schedulers[idx].Step() // :1192
			}
		}
		idx, _ := milestoneIndex(milestones, s.epoch)
		return schedulers[idx].lastLRs
	})
	// The sub-scheduler constructors each wrote their epoch-0 LR to the shared
	// groups; re-anchor the first so the group LR is the first schedule's
	// epoch-0 value (:1172-1184).
	resetTo(schedulers[0])
	chain.writeLRs(schedulers[0].lastLRs)
	return chain
}

// NewChainedScheduler advances every sub-scheduler on each Step; the LRs
// compound because all sub-schedulers write the same optimizer groups
// (lr_scheduler.py:1477-1575 ChainedScheduler). step :1538-1542: call each
// scheduler's step, then read the last scheduler's LR — so LR() reports the
// tail scheduler's value and the group LR carries the product of all factors.
func NewChainedScheduler[T gotorch.Float](schedulers []*LRScheduler[T]) *LRScheduler[T] {
	if len(schedulers) < 1 {
		panic("optim: ChainedScheduler expects at least one scheduler") // :1504-1506
	}
	for _, s := range schedulers {
		if s.opt != schedulers[0].opt {
			panic("optim: ChainedScheduler expects all schedulers to belong to the same optimizer") // :1524-1529
		}
	}
	chain := newScheduler(schedulers[0].opt, func(s *LRScheduler[T], _, lrs []float64) []float64 {
		if s.epoch == 0 {
			return lrs // constructor must not touch the LR (:1543 reads only)
		}
		for _, sub := range schedulers {
			sub.Step()
		}
		return schedulers[len(schedulers)-1].lastLRs // :1541 _last_lr
	})
	return chain
}

// ReduceLROnPlateau reduces every group's LR by factor when the monitored
// metric stops improving for patience+1 steps (lr_scheduler.py:1583-1780
// ReduceLROnPlateau). Event-driven: Step takes the metric (torch
// scheduler.step(metrics), :1688). Improvement uses a relative threshold
// (min: current < best·(1−threshold); max: current > best·(1+threshold),
// :1755-1770). After a reduction the scheduler ignores metrics for cooldown
// steps (:1704-1708) and floors reductions at min_lr with an eps no-op guard
// (:1718-1742).
type ReduceLROnPlateau[T gotorch.Float] struct {
	opt         Optimizer[T]
	factor      float64
	patience    int
	threshold   float64
	cooldown    int
	eps         float64
	minLRs      []float64
	best        float64
	cooldownCnt int
	numBad      int
	lastLRs     []float64
	isBetter    func(current, best float64) bool
}

// NewReduceLROnPlateau binds the plateau scheduler to an optimizer.
// factor must be < 1 (:1665-1667); mode is "min" or "max"; the threshold is
// relative (torch threshold_mode="rel"). min_lr 0 and eps 1e-8 (defaults).
func NewReduceLROnPlateau[T gotorch.Float](o Optimizer[T], mode string, factor float64, patience int, threshold float64, cooldown int) *ReduceLROnPlateau[T] {
	if factor >= 1.0 {
		panic("optim: Factor should be < 1.0") // :1665-1667
	}
	var isBetter func(current, best float64) bool
	worse := math.Inf(1)
	switch mode {
	case "min": // :1755-1757
		isBetter = func(cur, best float64) bool { return cur < best*(1.0-threshold) }
	case "max": // :1761-1763
		worse = math.Inf(-1)
		isBetter = func(cur, best float64) bool { return cur > best*(1.0+threshold) }
	default:
		panic("optim: mode " + mode + " is unknown!") // :1773-1775
	}
	s := &ReduceLROnPlateau[T]{
		opt:       o,
		factor:    factor,
		patience:  patience,
		threshold: threshold,
		cooldown:  cooldown,
		eps:       1e-8,
		best:      worse, // _reset :1680-1684
		isBetter:  isBetter,
	}
	gs := o.Groups()
	s.minLRs = make([]float64, len(gs))
	s.lastLRs = make([]float64, len(gs))
	for i := range gs {
		s.lastLRs[i] = gs[i].LR // :1671-1672
	}
	return s
}

// Step feeds one metric value and maybe reduces the LR (lr_scheduler.py
// :1688-1716): track the best; count bad steps; cooldown steps reset the bad
// counter (:1704-1708); num_bad_epochs > patience triggers a reduction.
func (s *ReduceLROnPlateau[T]) Step(metric float64) {
	if s.isBetter(metric, s.best) { // :1697-1700
		s.best = metric
		s.numBad = 0
	} else {
		s.numBad++
	}
	if s.cooldownCnt > 0 { // in_cooldown :1704-1708
		s.cooldownCnt--
		s.numBad = 0
	}
	if s.numBad > s.patience { // :1710-1714
		s.reduceLR()
		s.cooldownCnt = s.cooldown
		s.numBad = 0
	}
}

// reduceLR scales every group's LR by factor, floored at the group's min_lr
// and skipped when the change is below eps (lr_scheduler.py:1718-1742).
func (s *ReduceLROnPlateau[T]) reduceLR() {
	gs := s.opt.Groups()
	for i := range gs {
		oldLR := gs[i].LR
		newLR := max(oldLR*s.factor, s.minLRs[i]) // :1736
		if oldLR-newLR > s.eps {                  // :1737-1739
			gs[i].LR = newLR
		}
	}
	s.syncLRs()
}

func (s *ReduceLROnPlateau[T]) syncLRs() {
	gs := s.opt.Groups()
	for i := range gs {
		s.lastLRs[i] = gs[i].LR
	}
}

// LR returns the current LR of the first group (:1715 _last_lr).
func (s *ReduceLROnPlateau[T]) LR() float64 { return s.lastLRs[0] }
