package optim

import (
	"math"

	"github.com/aixfoundry/gotorch"
)

// LBFGSOption overrides one LBFGS hyperparameter (lbfgs.py:233-241).
type LBFGSOption func(*lbfgsCfg)

type lbfgsCfg struct {
	lr            float64
	maxIter       int
	maxEval       int
	tolGrad       float64
	tolChange     float64
	historySize   int
	lineSearchFn  string
	maximize      bool
	lineSearchSet bool
}

// LBFGSLR sets the step scale (lbfgs.py default 1).
func LBFGSLR(v float64) LBFGSOption { return func(c *lbfgsCfg) { c.lr = v } }

// LBFGSMaxIter sets the max updates per Step call (default 20).
func LBFGSMaxIter(v int) LBFGSOption { return func(c *lbfgsCfg) { c.maxIter = v } }

// LBFGSMaxEval sets the max closure evaluations per Step call
// (default maxIter*5/4, lbfgs.py:237-239).
func LBFGSMaxEval(v int) LBFGSOption { return func(c *lbfgsCfg) { c.maxEval = v } }

// LBFGSToleranceGrad sets the first-order optimality tolerance (default 1e-7).
func LBFGSToleranceGrad(v float64) LBFGSOption { return func(c *lbfgsCfg) { c.tolGrad = v } }

// LBFGSToleranceChange sets the function/parameter change tolerance
// (default 1e-9).
func LBFGSToleranceChange(v float64) LBFGSOption { return func(c *lbfgsCfg) { c.tolChange = v } }

// LBFGSHistorySize sets the memory-pair history size (default 100).
func LBFGSHistorySize(v int) LBFGSOption { return func(c *lbfgsCfg) { c.historySize = v } }

// LBFGSLineSearchFn selects the line search: "strong_wolfe" or "" (fixed
// step). Only "strong_wolfe" is supported with a value, like torch
// (lbfgs.py:476-478).
func LBFGSLineSearchFn(v string) LBFGSOption {
	return func(c *lbfgsCfg) { c.lineSearchFn, c.lineSearchSet = v, true }
}

// LBFGSMaximize ascends the objective instead of descending it.
func LBFGSMaximize(v bool) LBFGSOption { return func(c *lbfgsCfg) { c.maximize = v } }

// lbfgsState is the global optimizer state torch keeps on the first param
// (lbfgs.py:329-336): iteration/eval counters plus the L-BFGS memory.
type lbfgsState[T gotorch.Float] struct {
	FuncEvals    int
	NIter        int
	OldDirs      [][]T     // y vectors (grad deltas)
	OldStps      [][]T     // s vectors (step deltas)
	Ro           []float64 // 1/(y·s) per memory pair (f64 accumulation like torch)
	HDiag        float64   // ys/yy, scale of the initial Hessian approx
	PrevFlatGrad []T
	PrevLoss     float64
	havePrevLoss bool
	D            []T     // last search direction (state["d"], lbfgs.py:352)
	T            float64 // last accepted step length (state["t"], lbfgs.py:353)
}

// LBFGS is limited-memory BFGS, transcribed from torch/optim/lbfgs.py.
// Unlike torch's tensor state, history buffers are flat T-slices over the
// concatenated parameters.
type LBFGS[T gotorch.Float] struct {
	Params []*gotorch.Tensor[T]
	cfg    lbfgsCfg
	State  lbfgsState[T]
}

// NewLBFGS builds LBFGS over one flat parameter list. Like torch
// (lbfgs.py:249-252) it does not support per-parameter options: multiple
// groups would need distinct lrs, which the two-loop recursion does not use.
func NewLBFGS[T gotorch.Float](params []*gotorch.Tensor[T], opts ...LBFGSOption) *LBFGS[T] {
	c := lbfgsCfg{lr: 1, maxIter: 20, tolGrad: 1e-7, tolChange: 1e-9, historySize: 100}
	for _, o := range opts {
		o(&c)
	}
	if c.maxEval == 0 {
		c.maxEval = c.maxIter * 5 / 4 // lbfgs.py:237-239
	}
	if c.lineSearchSet && c.lineSearchFn != "strong_wolfe" {
		panic("optim: only 'strong_wolfe' is supported") // lbfgs.py:477-478
	}
	if c.lr < 0 {
		panic("optim: invalid learning rate") // lbfgs.py:235-236
	}
	if len(params) == 0 {
		panic("optim: LBFGS needs at least one parameter")
	}
	return &LBFGS[T]{Params: params, cfg: c}
}

// Step runs up to MaxIter L-BFGS updates, evaluating the closure (which must
// backprop and return the loss) as needed, and returns the original loss
// (lbfgs.py:303-548). closure is required, as in torch.
func (o *LBFGS[T]) Step(closure func() float64) float64 {
	if closure == nil {
		panic("optim: LBFGS requires a closure")
	}
	cfg := &o.cfg
	// evaluate initial f(x) and df/dx (lbfgs.py:341-344).
	origLoss := closure()
	loss := origLoss
	if cfg.maximize {
		loss = -loss
	}
	currentEvals := 1
	o.State.FuncEvals++
	flatGrad := o.gatherFlatGrad(cfg.maximize) // lbfgs.py:273-275 negates on maximize
	optCond := maxAbs(flatGrad) <= cfg.tolGrad // lbfgs.py:345-346
	if optCond {
		return origLoss
	}

	var d []T     // search direction
	var t float64 // accepted step length
	st := &o.State
	// restore the cross-call direction/step state (lbfgs.py:352-355).
	d, t = st.D, st.T
	nIter := 0
	for nIter < cfg.maxIter { // lbfgs.py:356
		nIter++
		st.NIter++

		// compute the gradient descent direction (lbfgs.py:363-421).
		if st.NIter == 1 {
			d = neg(flatGrad)
			st.HDiag = 1
		} else {
			numOld := o.lbfgsUpdate(flatGrad, d, t)
			d = o.twoLoopRecursion(flatGrad, numOld)
		}

		if st.PrevFlatGrad == nil {
			st.PrevFlatGrad = append([]T(nil), flatGrad...) // lbfgs.py:423-425
		} else {
			copy(st.PrevFlatGrad, flatGrad)
		}
		st.PrevLoss, st.havePrevLoss = loss, true // lbfgs.py:426

		// initial step-size guess (lbfgs.py:431-435).
		if st.NIter == 1 {
			t = math.Min(1.0, 1.0/float64(sumAbs(flatGrad))) * cfg.lr
		} else {
			t = cfg.lr
		}

		gtd := dot(flatGrad, d) // directional derivative (lbfgs.py:438)
		if gtd > -cfg.tolChange {
			break // lbfgs.py:440-441
		}

		lsFuncEvals := 0
		if cfg.lineSearchFn == "strong_wolfe" {
			// lbfgs.py:480-494: line search on a cloned parameter set.
			xInit := o.cloneFlat()
			loss, flatGrad, t, lsFuncEvals = strongWolfe(o, closure, xInit, t, d, loss, flatGrad, gtd, cfg.maxEval-currentEvals)
			o.addGrad(t, d)
			optCond = maxAbs(flatGrad) <= cfg.tolGrad
		} else {
			// fixed step (lbfgs.py:495-508): move, then re-evaluate unless
			// this is the last iteration.
			o.addGrad(t, d)
			if nIter != cfg.maxIter {
				l := closure()
				loss = l
				if cfg.maximize {
					loss = -l
				}
				flatGrad = o.gatherFlatGrad(cfg.maximize)
				optCond = maxAbs(flatGrad) <= cfg.tolGrad
				lsFuncEvals = 1
			}
		}

		currentEvals += lsFuncEvals
		st.FuncEvals += lsFuncEvals

		// termination checks (lbfgs.py:521-543).
		if nIter == cfg.maxIter {
			break
		}
		if currentEvals >= cfg.maxEval {
			break
		}
		if optCond {
			break
		}
		if float64(maxAbs(scale(d, T(t)))) <= cfg.tolChange {
			break
		}
		if st.havePrevLoss && math.Abs(loss-st.PrevLoss) < cfg.tolChange {
			break
		}
	}
	// persist d/t for the next Step call (lbfgs.py:546-553).
	st.D, st.T = d, t
	return origLoss
}

// ZeroGrad resets every optimized param's grad to nil (set_to_none=True).
func (o *LBFGS[T]) ZeroGrad() {
	for _, p := range o.Params {
		p.ZeroGrad()
	}
}

// lbfgsUpdate shifts the memory (lbfgs.py:371-390): y = grad - prev_grad,
// s = t*d; the pair enters the history only when ys > 1e-10, and H_diag is
// rescaled to ys/yy.
func (o *LBFGS[T]) lbfgsUpdate(flatGrad, d []T, t float64) int {
	st := &o.State
	y := sub(flatGrad, st.PrevFlatGrad)
	s := scale(d, T(t))
	ys := dot(y, s)
	if ys > 1e-10 {
		if len(st.OldDirs) == o.cfg.historySize { // shift history by one
			st.OldDirs = st.OldDirs[1:]
			st.OldStps = st.OldStps[1:]
			st.Ro = st.Ro[1:]
		}
		st.OldDirs = append(st.OldDirs, y)
		st.OldStps = append(st.OldStps, s)
		st.Ro = append(st.Ro, 1.0/ys)
		st.HDiag = ys / dot(y, y) // lbfgs.py:401-402
	}
	return len(st.OldDirs)
}

// twoLoopRecursion computes d = -H·g with the collapsed single-buffer loop
// (lbfgs.py:404-421).
func (o *LBFGS[T]) twoLoopRecursion(flatGrad []T, numOld int) []T {
	st := &o.State
	al := make([]float64, numOld)
	q := neg(flatGrad)
	for i := numOld - 1; i >= 0; i-- {
		al[i] = dot(st.OldStps[i], q) * st.Ro[i]
		q = sub(q, scale(st.OldDirs[i], T(al[i])))
	}
	r := scale(q, T(st.HDiag))
	for i := range numOld {
		be := dot(st.OldDirs[i], r) * st.Ro[i]
		r = add(r, scale(st.OldStps[i], T(al[i]-be)))
	}
	return r
}

// flat concatenates the params' data in group order (lbfgs.py _gather_flat_grad
// view/cat, lbfgs.py:257-272). maximize negates.
func (o *LBFGS[T]) flat(maximize bool) []T {
	n := 0
	for _, p := range o.Params {
		n += len(p.Data())
	}
	out := make([]T, 0, n)
	for _, p := range o.Params {
		out = append(out, p.Data()...)
	}
	if maximize {
		return neg(out)
	}
	return out
}

// gatherFlatGrad concatenates grads, zero-filling params without one
// (lbfgs.py:257-272); maximize negates (lbfgs.py:273-275).
func (o *LBFGS[T]) gatherFlatGrad(maximize bool) []T {
	out := []T{}
	for _, p := range o.Params {
		if g := p.Grad(); g == nil {
			out = append(out, make([]T, len(p.Data()))...)
		} else {
			out = append(out, g.Data()...)
		}
	}
	if maximize {
		return neg(out)
	}
	return out
}

// addGrad applies p += step*update (lbfgs.py _add_grad, lbfgs.py:274-285).
func (o *LBFGS[T]) addGrad(step float64, update []T) {
	off := 0
	for _, p := range o.Params {
		data := p.Data()
		s := T(step)
		for i := range data {
			data[i] += s * update[off+i]
		}
		off += len(data)
	}
}

// cloneFlat snapshots the parameters (lbfgs.py _clone_param) for the line
// search's rollback.
func (o *LBFGS[T]) cloneFlat() []T {
	return o.flat(false)
}

// setFlat writes a snapshot back (lbfgs.py _set_param).
func (o *LBFGS[T]) setFlat(x []T) {
	off := 0
	for _, p := range o.Params {
		copy(p.Data(), x[off:off+len(p.Data())])
		off += len(p.Data())
	}
}

// directionalEvaluate implements lbfgs.py _directional_evaluate: move to
// x+t*d, run the closure, gather the grad, roll back to x.
func (o *LBFGS[T]) directionalEvaluate(closure func() float64, x []T, t float64, d []T) (float64, []T) {
	o.addGrad(t, d)
	loss := closure()
	if o.cfg.maximize {
		loss = -loss
	}
	g := o.gatherFlatGrad(o.cfg.maximize)
	o.setFlat(x)
	return loss, g
}

// strongWolfe ports lbfgs.py _strong_wolfe (lbfgs.py:40-252): bracket then
// zoom with cubic interpolation until the strong Wolfe conditions hold or
// maxLS evals run out. Returns the accepted loss/grad/t and evals used.
func strongWolfe[T gotorch.Float](o *LBFGS[T], closure func() float64, x []T, t float64, d []T, f float64, g []T, gtd float64, maxLS int) (float64, []T, float64, int) {
	const c1 = 1e-4
	const c2 = 0.9
	const toleranceChange = 1e-9
	objFunc := func(t float64) (float64, []T) {
		return o.directionalEvaluate(closure, x, t, d)
	}
	dNorm := maxAbs(d) // lbfgs.py:44
	fNew, gNew := objFunc(t)
	lsFuncEvals := 1
	gtdNew := dot(gNew, d)

	// bracket an interval containing a Wolfe point (lbfgs.py:51-107).
	type bracketPoint struct {
		t   float64
		f   float64
		g   []T
		gtd float64
	}
	var bracket []bracketPoint
	done := false
	lsIter := 0
	tPrev, fPrev, gPrev, gtdPrev := 0.0, f, g, gtd
	for lsIter < maxLS {
		if fNew > f+c1*t*gtd || (lsIter > 1 && fNew >= fPrev) {
			bracket = []bracketPoint{{tPrev, fPrev, gPrev, gtdPrev}, {t, fNew, gNew, gtdNew}}
			break
		}
		if abs(gtdNew) <= -c2*gtd {
			bracket = []bracketPoint{{t, fNew, gNew, gtdNew}}
			done = true
			break
		}
		if gtdNew >= 0 {
			bracket = []bracketPoint{{tPrev, fPrev, gPrev, gtdPrev}, {t, fNew, gNew, gtdNew}}
			break
		}
		// interpolate (lbfgs.py:109-124).
		minStep := t + 0.01*(t-tPrev)
		maxStep := t * 10
		tmp := t
		t = cubicInterpolate(tPrev, fPrev, gtdPrev, t, fNew, gtdNew, minStep, maxStep)
		tPrev, fPrev, gPrev, gtdPrev = tmp, fNew, gNew, gtdNew
		fNew, gNew = objFunc(t)
		lsFuncEvals++
		gtdNew = dot(gNew, d)
		lsIter++
	}
	if lsIter == maxLS && bracket == nil {
		// reached max evals without a bracket (lbfgs.py:109-113).
		bracket = []bracketPoint{{0, f, g, gtd}, {t, fNew, gNew, gtdNew}}
	}

	// zoom phase (lbfgs.py:115-249): refine until Wolfe holds.
	insufProgress := false
	low, high := 0, 1
	if len(bracket) == 1 {
		low, high = 0, 0
	}
	if len(bracket) == 2 && bracket[0].f > bracket[1].f {
		low, high = 1, 0
	}
	for !done && lsIter < maxLS {
		if len(bracket) == 1 {
			break
		}
		if abs(bracket[1].t-bracket[0].t)*float64(dNorm) < toleranceChange {
			break // bracket is so small (lbfgs.py:125-127)
		}
		t = cubicInterpolate(bracket[0].t, bracket[0].f, bracket[0].gtd,
			bracket[1].t, bracket[1].f, bracket[1].gtd, 0, 0) // lbfgs.py:129-136

		// sufficient-progress guard (lbfgs.py:138-166).
		bmin, bmax := min(bracket[0].t, bracket[1].t), max(bracket[0].t, bracket[1].t)
		eps := 0.1 * (bmax - bmin)
		if min(bmax-t, t-bmin) < eps {
			if insufProgress || t >= bmax || t <= bmin {
				if abs(t-bmax) < abs(t-bmin) {
					t = bmax - eps
				} else {
					t = bmin + eps
				}
				insufProgress = false
			} else {
				insufProgress = true
			}
		} else {
			insufProgress = false
		}

		fNew, gNew = objFunc(t)
		lsFuncEvals++
		gtdNew = dot(gNew, d)
		lsIter++
		if fNew > f+c1*t*gtd || fNew >= bracket[low].f {
			// Armijo fails or not lower than the lowest point (lbfgs.py:168-181).
			bracket[high] = bracketPoint{t, fNew, gNew, gtdNew}
			if bracket[0].f <= bracket[1].f {
				low, high = 0, 1
			} else {
				low, high = 1, 0
			}
		} else {
			if abs(gtdNew) <= -c2*gtd {
				done = true // Wolfe conditions satisfied (lbfgs.py:185-187)
			} else if gtdNew*(bracket[high].t-bracket[low].t) >= 0 {
				bracket[high] = bracket[low] // old high becomes new low
			}
			bracket[low] = bracketPoint{t, fNew, gNew, gtdNew} // new low
		}
	}
	best := bracket[low] // lbfgs.py:251-253
	return best.f, best.g, best.t, lsFuncEvals
}

// cubicInterpolate ports lbfgs.py _cubic_interpolate (lbfgs.py:12-37). bounds
// active when xmax > 0 (the zoom phase passes 0,0 to mean unbounded, matching
// torch's bounds=None).
func cubicInterpolate(x1, f1, g1, x2, f2, g2, xminBound, xmaxBound float64) float64 {
	if xmaxBound == 0 && xminBound == 0 {
		if x1 <= x2 {
			xminBound, xmaxBound = x1, x2
		} else {
			xminBound, xmaxBound = x2, x1
		}
	}
	if x1 == x2 {
		return (xminBound + xmaxBound) / 2.0
	}
	d1 := g1 + g2 - 3*(f1-f2)/(x1-x2)
	d2Square := d1*d1 - g1*g2
	if d2Square >= 0 {
		d2 := math.Sqrt(d2Square)
		var minPos float64
		if x1 <= x2 {
			minPos = x2 - (x2-x1)*((g2+d2-d1)/(g2-g1+2*d2))
		} else {
			minPos = x1 - (x1-x2)*((g1+d2-d1)/(g1-g2+2*d2))
		}
		return min(max(minPos, xminBound), xmaxBound)
	}
	return (xminBound + xmaxBound) / 2.0
}

// flat-vector helpers over T slices. Dot products accumulate in f64 like
// torch (and like the f32 path did via per-element widening).
func neg[T gotorch.Float](v []T) []T {
	out := make([]T, len(v))
	for i := range v {
		out[i] = -v[i]
	}
	return out
}

func scale[T gotorch.Float](v []T, s T) []T {
	out := make([]T, len(v))
	for i := range v {
		out[i] = v[i] * s
	}
	return out
}

func add[T gotorch.Float](a, b []T) []T {
	out := make([]T, len(a))
	for i := range a {
		out[i] = a[i] + b[i]
	}
	return out
}

func sub[T gotorch.Float](a, b []T) []T {
	out := make([]T, len(a))
	for i := range a {
		out[i] = a[i] - b[i]
	}
	return out
}

func dot[T gotorch.Float](a, b []T) float64 {
	var s float64
	for i := range a {
		s += float64(a[i]) * float64(b[i])
	}
	return s
}

func maxAbs[T gotorch.Float](v []T) float64 {
	var m float64
	for _, x := range v {
		if a := abs(float64(x)); a > m {
			m = a
		}
	}
	return m
}

func sumAbs[T gotorch.Float](v []T) float64 {
	var s float64
	for _, x := range v {
		s += abs(float64(x))
	}
	return s
}

func abs(v float64) float64 {
	if v < 0 {
		return -v
	}
	return v
}
