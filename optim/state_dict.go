package optim

import (
	"fmt"
	"math"
	"slices"
	"strconv"
	"strings"

	"github.com/aixfoundry/gotorch"
)

// StateDict is serializable optimizer state: "<param index>.<field>" → tensor,
// indexed by flattened group/param order (optimizer.py state_dict's index
// mapping). Adam's "<i>.step" is an int64 0-dim tensor; tensor-valued entries
// use the optimizer's parameter dtype T (float32 and float64 optimizers both
// serialize in their native dtype — the container format itself is
// dtype-tagged, so no precision is lost on f64).
//
// ParamGroupsDict serializes the hyperparameters and param layout as
// []map[string]any ({lr, momentum, weight_decay, dampening, nesterov,
// maximize, betas, eps, amsgrad, params []int}, optimizer.py:749-802
// pack_group). Only fields the optimizer actually uses are written: SGD
// omits betas/eps/amsgrad, Adam omits momentum/dampening/nesterov. It is kept
// out of StateDict (a tensor-only map passed to SaveTensors) and restored by
// LoadStateDictWithGroups alongside the tensor state.
type StateDict map[string]any

// packGroups serializes the groups (optimizer.py:780-794 pack_group: per-group
// hyperparameters plus the flattened param indices). Field keys:
// SGD → lr, momentum, weight_decay, dampening, nesterov, maximize;
// Adam → lr, weight_decay, betas, eps, amsgrad, maximize.
func packGroups[T gotorch.Float](groups []ParamGroup[T], adam bool) []map[string]any {
	flat := 0
	out := make([]map[string]any, len(groups))
	for i, g := range groups {
		pg := map[string]any{"params": []int{}}
		for j := range g.Params {
			pg["params"] = append(pg["params"].([]int), flat+j) // optimizer.py:789-791
		}
		flat += len(g.Params)
		pg["lr"] = g.LR
		if adam {
			pg["weight_decay"] = g.WeightDecay
			pg["betas"] = g.Betas
			pg["eps"] = g.Eps
			pg["amsgrad"] = g.Amsgrad
			// RMSprop shares the Adam field layout and adds a momentum.
			pg["momentum"] = g.Momentum
		} else {
			pg["momentum"] = g.Momentum
			pg["weight_decay"] = g.WeightDecay
			pg["dampening"] = g.Dampening
			pg["nesterov"] = g.Nesterov
		}
		// Optimizer-specific extras: written for every optimizer so the
		// effective defaults survive a round-trip (loadGroups skips keys a
		// different optimizer never wrote; a zero here means the group's
		// effective value is 0, which the per-optimizer semantics define).
		pg["lr_decay"] = g.LRDecay
		pg["initial_accumulator_value"] = g.InitialAccum
		pg["alpha"] = g.Alpha
		pg["rho"] = g.Rho
		pg["lambd"] = g.Lambd
		pg["t0"] = g.T0
		pg["centered"] = g.Centered
		pg["momentum_decay"] = g.MomentumDecay
		pg["decoupled_weight_decay"] = g.DecoupledWD
		pg["etas"] = g.Etas
		pg["step_sizes"] = g.StepSizes
		pg["maximize"] = g.Maximize
		out[i] = pg
	}
	return out
}

// loadGroups restores hyperparameters from packed groups onto the live ones.
// Group count and per-group param count must match (optimizer.py:825-830
// zips saved and live groups in order).
func loadGroups[T gotorch.Float](groups []ParamGroup[T], packed []map[string]any) error {
	if len(packed) != len(groups) {
		return fmt.Errorf("optim: %d param groups in state, want %d", len(packed), len(groups))
	}
	for i, pg := range packed {
		ps, ok := pg["params"].([]int)
		if !ok {
			return fmt.Errorf("optim: param_groups[%d] missing params", i)
		}
		if len(ps) != len(groups[i].Params) {
			return fmt.Errorf("optim: param_groups[%d] holds %d params, want %d", i, len(ps), len(groups[i].Params))
		}
		for _, f := range []string{"lr", "momentum", "weight_decay", "dampening", "nesterov",
			"maximize", "betas", "eps", "amsgrad", "lr_decay", "initial_accumulator_value",
			"alpha", "rho", "lambd", "t0", "centered", "momentum_decay",
			"decoupled_weight_decay"} { // union of all optimizers' fields
			v, ok := pg[f]
			if !ok {
				continue // forward-compatible with dicts missing a field
			}
			g := &groups[i]
			switch f {
			case "lr":
				g.LR = v.(float64)
			case "etas":
				g.Etas = v.([2]float64)
			case "step_sizes":
				g.StepSizes = v.([2]float64)
			case "momentum":
				g.Momentum = v.(float64)
			case "weight_decay":
				g.WeightDecay = v.(float64)
			case "dampening":
				g.Dampening = v.(float64)
			case "nesterov":
				g.Nesterov = v.(bool)
			case "maximize":
				g.Maximize = v.(bool)
			case "betas":
				g.Betas = v.([2]float64)
			case "eps":
				g.Eps = v.(float64)
			case "amsgrad":
				g.Amsgrad = v.(bool)
			case "lr_decay":
				g.LRDecay = v.(float64)
			case "initial_accumulator_value":
				g.InitialAccum = v.(float64)
			case "alpha":
				g.Alpha = v.(float64)
			case "rho":
				g.Rho = v.(float64)
			case "lambd":
				g.Lambd = v.(float64)
			case "t0":
				g.T0 = v.(float64)
			case "centered":
				g.Centered = v.(bool)
			case "momentum_decay":
				g.MomentumDecay = v.(float64)
			case "decoupled_weight_decay":
				g.DecoupledWD = v.(bool)
			}
		}
	}
	return nil
}

// flatParams is the index space of StateDict and of the state maps.
func flatParams[T gotorch.Float](groups []ParamGroup[T]) []*gotorch.Tensor[T] {
	var ps []*gotorch.Tensor[T]
	for _, g := range groups {
		ps = append(ps, g.Params...)
	}
	return ps
}

// splitStateName splits "12.exp_avg" into 12 and "exp_avg".
func splitStateName(name string) (int, string, error) {
	before, after, ok := strings.Cut(name, ".")
	if !ok {
		return 0, "", fmt.Errorf("optim: malformed state name %q", name)
	}
	idx, err := strconv.Atoi(before)
	if err != nil || idx < 0 {
		return 0, "", fmt.Errorf("optim: malformed state name %q", name)
	}
	return idx, after, nil
}

// storedTensor type-checks a T-typed state tensor against the param shape and
// returns a copy (load adopts values, it does not alias the caller's dict).
func storedTensor[T gotorch.Float](name string, v any, p *gotorch.Tensor[T]) (*gotorch.Tensor[T], error) {
	t, ok := v.(*gotorch.Tensor[T])
	if !ok || t == nil {
		return nil, fmt.Errorf("optim: state %q has type %T, want *gotorch.Tensor[%T]", name, v, *new(T))
	}
	if !slices.Equal(t.Shape(), p.Shape()) {
		return nil, fmt.Errorf("optim: state %q has shape %v, want %v", name, t.Shape(), p.Shape())
	}
	return t.Clone(), nil
}

// storedStep type-checks an int64 step entry and returns its value.
func storedStep(name string, v any) (int, error) {
	t, ok := v.(*gotorch.Tensor[int64])
	if !ok || t == nil {
		return 0, fmt.Errorf("optim: state %q has type %T, want *gotorch.Tensor[int64]", name, v)
	}
	if len(t.Shape()) != 0 {
		return 0, fmt.Errorf("optim: state %q has shape %v, want a 0-dim tensor", name, t.Shape())
	}
	val, err := t.Item()
	if err != nil {
		return 0, err
	}
	if val <= 0 || val > int64(math.MaxInt) {
		return 0, fmt.Errorf("optim: state %q has invalid step %d", name, val)
	}
	return int(val), nil
}

// scalarInt64 wraps a step counter as a 0-dim int64 tensor.
func scalarInt64(v int64) *gotorch.Tensor[int64] {
	t, err := gotorch.New([]int64{v})
	if err != nil {
		panic("optim: " + err.Error()) // only a length bug
	}
	return t
}

// StateDict returns "<i>.momentum_buffer" for every param with momentum state.
func (o *SGD[T]) StateDict() StateDict {
	sd := StateDict{}
	for i, p := range flatParams(o.groups) {
		if st, ok := o.State[p]; ok && st.MomentumBuffer != nil {
			sd[fmt.Sprintf("%d.momentum_buffer", i)] = st.MomentumBuffer
		}
	}
	return sd
}

// ParamGroupsDict serializes the group hyperparameters and layout
// (optimizer.py:753-802 pack_group).
func (o *SGD[T]) ParamGroupsDict() []map[string]any { return packGroups(o.groups, false) }

// LoadStateDict replaces SGD state from sd (strict field names and shapes),
// leaving group hyperparameters untouched. Params are addressed by flattened
// group/param index; an index beyond this optimizer's param count errors.
func (o *SGD[T]) LoadStateDict(sd StateDict) error { return o.LoadStateDictWithGroups(sd, nil) }

// LoadStateDictWithGroups is LoadStateDict plus hyperparameter restoration
// from ParamGroupsDict output: groups, when non-nil, must match this
// optimizer's group/param structure and is written onto the live groups.
func (o *SGD[T]) LoadStateDictWithGroups(sd StateDict, groups []map[string]any) error {
	if groups != nil {
		if err := loadGroups(o.groups, groups); err != nil {
			return err
		}
	}
	ps := flatParams(o.groups)
	next := make(map[*gotorch.Tensor[T]]sgdState[T], len(ps))
	for name, v := range sd {
		i, field, err := splitStateName(name)
		if err != nil {
			return err
		}
		if i >= len(ps) {
			return fmt.Errorf("optim: state %q index %d out of range for %d params", name, i, len(ps))
		}
		if field != "momentum_buffer" {
			return fmt.Errorf("optim: unknown SGD state field %q", field)
		}
		t, err := storedTensor(name, v, ps[i])
		if err != nil {
			return err
		}
		next[ps[i]] = sgdState[T]{MomentumBuffer: t}
	}
	o.State = next
	return nil
}

// StateDict returns "<i>.step", "<i>.exp_avg", "<i>.exp_avg_sq" for every param
// with state, plus "<i>.max_exp_avg_sq" under AMSGrad.
func (o *Adam[T]) StateDict() StateDict {
	sd := StateDict{}
	for i, p := range flatParams(o.groups) {
		st, ok := o.State[p]
		if !ok {
			continue
		}
		sd[fmt.Sprintf("%d.step", i)] = scalarInt64(int64(st.Step))
		if st.ExpAvg != nil {
			sd[fmt.Sprintf("%d.exp_avg", i)] = st.ExpAvg
		}
		if st.ExpAvgSq != nil {
			sd[fmt.Sprintf("%d.exp_avg_sq", i)] = st.ExpAvgSq
		}
		if st.MaxExpAvgSq != nil {
			sd[fmt.Sprintf("%d.max_exp_avg_sq", i)] = st.MaxExpAvgSq
		}
	}
	return sd
}

// ParamGroupsDict serializes the group hyperparameters and layout
// (optimizer.py:753-802 pack_group).
func (o *Adam[T]) ParamGroupsDict() []map[string]any { return packGroups(o.groups, true) }

// LoadStateDict replaces Adam state from sd, leaving group hyperparameters
// untouched. Every parameter touched by sd must carry the full
// step/exp_avg/exp_avg_sq triple (max_exp_avg_sq is optional); a partial
// state or an out-of-range param index errors.
func (o *Adam[T]) LoadStateDict(sd StateDict) error { return o.LoadStateDictWithGroups(sd, nil) }

// LoadStateDictWithGroups is LoadStateDict plus hyperparameter restoration
// from ParamGroupsDict output: groups, when non-nil, must match this
// optimizer's group/param structure and is written onto the live groups.
func (o *Adam[T]) LoadStateDictWithGroups(sd StateDict, groups []map[string]any) error {
	if groups != nil {
		if err := loadGroups(o.groups, groups); err != nil {
			return err
		}
	}
	ps := flatParams(o.groups)
	next := make(map[*gotorch.Tensor[T]]adamState[T], len(ps))
	hasStep := make(map[*gotorch.Tensor[T]]bool, len(ps))
	for name, v := range sd {
		i, field, err := splitStateName(name)
		if err != nil {
			return err
		}
		if i >= len(ps) {
			return fmt.Errorf("optim: state %q index %d out of range for %d params", name, i, len(ps))
		}
		p := ps[i]
		st := next[p]
		switch field {
		case "step":
			val, err := storedStep(name, v)
			if err != nil {
				return err
			}
			st.Step = val
			hasStep[p] = true
		case "exp_avg":
			if st.ExpAvg, err = storedTensor(name, v, p); err != nil {
				return err
			}
		case "exp_avg_sq":
			if st.ExpAvgSq, err = storedTensor(name, v, p); err != nil {
				return err
			}
		case "max_exp_avg_sq":
			if st.MaxExpAvgSq, err = storedTensor(name, v, p); err != nil {
				return err
			}
		default:
			return fmt.Errorf("optim: unknown Adam state field %q", field)
		}
		next[p] = st
	}
	for p := range next {
		st := next[p]
		if !hasStep[p] || st.ExpAvg == nil || st.ExpAvgSq == nil {
			return fmt.Errorf("optim: incomplete Adam state (need step, exp_avg, exp_avg_sq)")
		}
	}
	o.State = next
	return nil
}

// StateDict returns "<i>.step" and "<i>.sum" for every param with Adagrad
// state (adagrad.py state: step, sum).
func (o *Adagrad[T]) StateDict() StateDict {
	sd := StateDict{}
	for i, p := range flatParams(o.groups) {
		st, ok := o.State[p]
		if !ok {
			continue
		}
		sd[fmt.Sprintf("%d.step", i)] = scalarInt64(int64(st.Step))
		if st.Sum != nil {
			sd[fmt.Sprintf("%d.sum", i)] = st.Sum
		}
	}
	return sd
}

// ParamGroupsDict serializes the group hyperparameters and layout
// (optimizer.py:753-802 pack_group).
func (o *Adagrad[T]) ParamGroupsDict() []map[string]any { return packGroups(o.groups, true) }

// LoadStateDict replaces Adagrad state from sd; a param touched by sd must
// carry both step and sum.
func (o *Adagrad[T]) LoadStateDict(sd StateDict) error { return o.LoadStateDictWithGroups(sd, nil) }

// LoadStateDictWithGroups is LoadStateDict plus hyperparameter restoration
// from ParamGroupsDict output.
func (o *Adagrad[T]) LoadStateDictWithGroups(sd StateDict, groups []map[string]any) error {
	if groups != nil {
		if err := loadGroups(o.groups, groups); err != nil {
			return err
		}
	}
	ps := flatParams(o.groups)
	next := make(map[*gotorch.Tensor[T]]adagradState[T], len(ps))
	hasStep := make(map[*gotorch.Tensor[T]]bool, len(ps))
	for name, v := range sd {
		i, field, err := splitStateName(name)
		if err != nil {
			return err
		}
		if i >= len(ps) {
			return fmt.Errorf("optim: state %q index %d out of range for %d params", name, i, len(ps))
		}
		p := ps[i]
		st := next[p]
		switch field {
		case "step":
			if st.Step, err = storedStep(name, v); err != nil {
				return err
			}
			hasStep[p] = true
		case "sum":
			if st.Sum, err = storedTensor(name, v, p); err != nil {
				return err
			}
		default:
			return fmt.Errorf("optim: unknown Adagrad state field %q", field)
		}
		next[p] = st
	}
	for p := range next {
		st := next[p]
		if !hasStep[p] || st.Sum == nil {
			return fmt.Errorf("optim: incomplete Adagrad state (need step, sum)")
		}
	}
	o.State = next
	return nil
}

// StateDict returns "<i>.step", "<i>.square_avg" plus "<i>.momentum_buffer"
// / "<i>.grad_avg" when those branches are enabled (rmsprop.py:118-134).
func (o *RMSProp[T]) StateDict() StateDict {
	sd := StateDict{}
	for i, p := range flatParams(o.groups) {
		st, ok := o.State[p]
		if !ok {
			continue
		}
		sd[fmt.Sprintf("%d.step", i)] = scalarInt64(int64(st.Step))
		if st.SquareAvg != nil {
			sd[fmt.Sprintf("%d.square_avg", i)] = st.SquareAvg
		}
		if st.MomentumBuffer != nil {
			sd[fmt.Sprintf("%d.momentum_buffer", i)] = st.MomentumBuffer
		}
		if st.GradAvg != nil {
			sd[fmt.Sprintf("%d.grad_avg", i)] = st.GradAvg
		}
	}
	return sd
}

// ParamGroupsDict serializes the group hyperparameters and layout
// (optimizer.py:753-802 pack_group).
func (o *RMSProp[T]) ParamGroupsDict() []map[string]any { return packGroups(o.groups, true) }

// LoadStateDict replaces RMSprop state from sd; a param touched by sd must
// carry step and square_avg (momentum_buffer/grad_avg when in use).
func (o *RMSProp[T]) LoadStateDict(sd StateDict) error { return o.LoadStateDictWithGroups(sd, nil) }

// LoadStateDictWithGroups is LoadStateDict plus hyperparameter restoration
// from ParamGroupsDict output.
func (o *RMSProp[T]) LoadStateDictWithGroups(sd StateDict, groups []map[string]any) error {
	if groups != nil {
		if err := loadGroups(o.groups, groups); err != nil {
			return err
		}
	}
	ps := flatParams(o.groups)
	next := make(map[*gotorch.Tensor[T]]rmspropState[T], len(ps))
	hasStep := make(map[*gotorch.Tensor[T]]bool, len(ps))
	for name, v := range sd {
		i, field, err := splitStateName(name)
		if err != nil {
			return err
		}
		if i >= len(ps) {
			return fmt.Errorf("optim: state %q index %d out of range for %d params", name, i, len(ps))
		}
		p := ps[i]
		st := next[p]
		switch field {
		case "step":
			if st.Step, err = storedStep(name, v); err != nil {
				return err
			}
			hasStep[p] = true
		case "square_avg":
			if st.SquareAvg, err = storedTensor(name, v, p); err != nil {
				return err
			}
		case "momentum_buffer":
			if st.MomentumBuffer, err = storedTensor(name, v, p); err != nil {
				return err
			}
		case "grad_avg":
			if st.GradAvg, err = storedTensor(name, v, p); err != nil {
				return err
			}
		default:
			return fmt.Errorf("optim: unknown RMSprop state field %q", field)
		}
		next[p] = st
	}
	for p := range next {
		st := next[p]
		if !hasStep[p] || st.SquareAvg == nil {
			return fmt.Errorf("optim: incomplete RMSprop state (need step, square_avg)")
		}
	}
	o.State = next
	return nil
}

// StateDict returns "<i>.step", "<i>.square_avg", "<i>.acc_delta"
// (adadelta.py:108-120).
func (o *Adadelta[T]) StateDict() StateDict {
	sd := StateDict{}
	for i, p := range flatParams(o.groups) {
		st, ok := o.State[p]
		if !ok {
			continue
		}
		sd[fmt.Sprintf("%d.step", i)] = scalarInt64(int64(st.Step))
		if st.SquareAvg != nil {
			sd[fmt.Sprintf("%d.square_avg", i)] = st.SquareAvg
		}
		if st.AccDelta != nil {
			sd[fmt.Sprintf("%d.acc_delta", i)] = st.AccDelta
		}
	}
	return sd
}

// ParamGroupsDict serializes the group hyperparameters and layout
// (optimizer.py:753-802 pack_group).
func (o *Adadelta[T]) ParamGroupsDict() []map[string]any { return packGroups(o.groups, true) }

// LoadStateDict replaces Adadelta state from sd; a param touched by sd must
// carry step, square_avg and acc_delta.
func (o *Adadelta[T]) LoadStateDict(sd StateDict) error { return o.LoadStateDictWithGroups(sd, nil) }

// LoadStateDictWithGroups is LoadStateDict plus hyperparameter restoration
// from ParamGroupsDict output.
func (o *Adadelta[T]) LoadStateDictWithGroups(sd StateDict, groups []map[string]any) error {
	if groups != nil {
		if err := loadGroups(o.groups, groups); err != nil {
			return err
		}
	}
	ps := flatParams(o.groups)
	next := make(map[*gotorch.Tensor[T]]adadeltaState[T], len(ps))
	hasStep := make(map[*gotorch.Tensor[T]]bool, len(ps))
	for name, v := range sd {
		i, field, err := splitStateName(name)
		if err != nil {
			return err
		}
		if i >= len(ps) {
			return fmt.Errorf("optim: state %q index %d out of range for %d params", name, i, len(ps))
		}
		p := ps[i]
		st := next[p]
		switch field {
		case "step":
			if st.Step, err = storedStep(name, v); err != nil {
				return err
			}
			hasStep[p] = true
		case "square_avg":
			if st.SquareAvg, err = storedTensor(name, v, p); err != nil {
				return err
			}
		case "acc_delta":
			if st.AccDelta, err = storedTensor(name, v, p); err != nil {
				return err
			}
		default:
			return fmt.Errorf("optim: unknown Adadelta state field %q", field)
		}
		next[p] = st
	}
	for p := range next {
		st := next[p]
		if !hasStep[p] || st.SquareAvg == nil || st.AccDelta == nil {
			return fmt.Errorf("optim: incomplete Adadelta state (need step, square_avg, acc_delta)")
		}
	}
	o.State = next
	return nil
}

// StateDict returns "<i>.step", "<i>.exp_avg", "<i>.exp_inf"
// (adamax.py:105-114).
func (o *Adamax[T]) StateDict() StateDict {
	sd := StateDict{}
	for i, p := range flatParams(o.groups) {
		st, ok := o.State[p]
		if !ok {
			continue
		}
		sd[fmt.Sprintf("%d.step", i)] = scalarInt64(int64(st.Step))
		if st.ExpAvg != nil {
			sd[fmt.Sprintf("%d.exp_avg", i)] = st.ExpAvg
		}
		if st.ExpInf != nil {
			sd[fmt.Sprintf("%d.exp_inf", i)] = st.ExpInf
		}
	}
	return sd
}

// ParamGroupsDict serializes the group hyperparameters and layout
// (optimizer.py:753-802 pack_group).
func (o *Adamax[T]) ParamGroupsDict() []map[string]any { return packGroups(o.groups, true) }

// LoadStateDict replaces Adamax state from sd; a param touched by sd must
// carry step, exp_avg and exp_inf.
func (o *Adamax[T]) LoadStateDict(sd StateDict) error { return o.LoadStateDictWithGroups(sd, nil) }

// LoadStateDictWithGroups is LoadStateDict plus hyperparameter restoration
// from ParamGroupsDict output.
func (o *Adamax[T]) LoadStateDictWithGroups(sd StateDict, groups []map[string]any) error {
	if groups != nil {
		if err := loadGroups(o.groups, groups); err != nil {
			return err
		}
	}
	ps := flatParams(o.groups)
	next := make(map[*gotorch.Tensor[T]]adamaxState[T], len(ps))
	hasStep := make(map[*gotorch.Tensor[T]]bool, len(ps))
	for name, v := range sd {
		i, field, err := splitStateName(name)
		if err != nil {
			return err
		}
		if i >= len(ps) {
			return fmt.Errorf("optim: state %q index %d out of range for %d params", name, i, len(ps))
		}
		p := ps[i]
		st := next[p]
		switch field {
		case "step":
			if st.Step, err = storedStep(name, v); err != nil {
				return err
			}
			hasStep[p] = true
		case "exp_avg":
			if st.ExpAvg, err = storedTensor(name, v, p); err != nil {
				return err
			}
		case "exp_inf":
			if st.ExpInf, err = storedTensor(name, v, p); err != nil {
				return err
			}
		default:
			return fmt.Errorf("optim: unknown Adamax state field %q", field)
		}
		next[p] = st
	}
	for p := range next {
		st := next[p]
		if !hasStep[p] || st.ExpAvg == nil || st.ExpInf == nil {
			return fmt.Errorf("optim: incomplete Adamax state (need step, exp_avg, exp_inf)")
		}
	}
	o.State = next
	return nil
}

// StateDict returns "<i>.step", "<i>.eta", "<i>.mu", "<i>.ax"
// (asgd.py:104-122). eta and mu are 0-dim float64 tensors like torch's
// scalar state.
func (o *ASGD[T]) StateDict() StateDict {
	sd := StateDict{}
	for i, p := range flatParams(o.groups) {
		st, ok := o.State[p]
		if !ok {
			continue
		}
		sd[fmt.Sprintf("%d.step", i)] = scalarInt64(int64(st.Step))
		sd[fmt.Sprintf("%d.eta", i)] = scalarF64(st.Eta)
		sd[fmt.Sprintf("%d.mu", i)] = scalarF64(st.Mu)
		if st.Ax != nil {
			sd[fmt.Sprintf("%d.ax", i)] = st.Ax
		}
	}
	return sd
}

// scalarF64 wraps a float scalar as a 0-dim float64 tensor.
func scalarF64(v float64) *gotorch.Tensor[float64] {
	t, err := gotorch.New([]float64{v})
	if err != nil {
		panic("optim: " + err.Error()) // only a length bug
	}
	return t
}

// storedFloat64 type-checks a 0-dim float64 scalar entry.
func storedFloat64(name string, v any) (float64, error) {
	t, ok := v.(*gotorch.Tensor[float64])
	if !ok || t == nil {
		return 0, fmt.Errorf("optim: state %q has type %T, want *gotorch.Tensor[float64]", name, v)
	}
	if len(t.Shape()) != 0 {
		return 0, fmt.Errorf("optim: state %q has shape %v, want a 0-dim tensor", name, t.Shape())
	}
	val, err := t.Item()
	if err != nil {
		return 0, err
	}
	return float64(val), nil
}

// ParamGroupsDict serializes the group hyperparameters and layout
// (optimizer.py:753-802 pack_group).
func (o *ASGD[T]) ParamGroupsDict() []map[string]any { return packGroups(o.groups, true) }

// LoadStateDict replaces ASGD state from sd; a param touched by sd must
// carry step, eta, mu and ax.
func (o *ASGD[T]) LoadStateDict(sd StateDict) error { return o.LoadStateDictWithGroups(sd, nil) }

// LoadStateDictWithGroups is LoadStateDict plus hyperparameter restoration
// from ParamGroupsDict output.
func (o *ASGD[T]) LoadStateDictWithGroups(sd StateDict, groups []map[string]any) error {
	if groups != nil {
		if err := loadGroups(o.groups, groups); err != nil {
			return err
		}
	}
	ps := flatParams(o.groups)
	next := make(map[*gotorch.Tensor[T]]asgdState[T], len(ps))
	hasStep := make(map[*gotorch.Tensor[T]]bool, len(ps))
	for name, v := range sd {
		i, field, err := splitStateName(name)
		if err != nil {
			return err
		}
		if i >= len(ps) {
			return fmt.Errorf("optim: state %q index %d out of range for %d params", name, i, len(ps))
		}
		p := ps[i]
		st := next[p]
		switch field {
		case "step":
			if st.Step, err = storedStep(name, v); err != nil {
				return err
			}
			hasStep[p] = true
		case "eta":
			if st.Eta, err = storedFloat64(name, v); err != nil {
				return err
			}
		case "mu":
			if st.Mu, err = storedFloat64(name, v); err != nil {
				return err
			}
		case "ax":
			if st.Ax, err = storedTensor(name, v, p); err != nil {
				return err
			}
		default:
			return fmt.Errorf("optim: unknown ASGD state field %q", field)
		}
		next[p] = st
	}
	for p := range next {
		st := next[p]
		if !hasStep[p] || st.Ax == nil {
			return fmt.Errorf("optim: incomplete ASGD state (need step, eta, mu, ax)")
		}
	}
	o.State = next
	return nil
}

// StateDict returns "<i>.step", "<i>.mu_product", "<i>.exp_avg",
// "<i>.exp_avg_sq" (nadam.py:130-150). mu_product is a 0-dim float64 tensor
// like torch's scalar state.
func (o *NAdam[T]) StateDict() StateDict {
	sd := StateDict{}
	for i, p := range flatParams(o.groups) {
		st, ok := o.State[p]
		if !ok {
			continue
		}
		sd[fmt.Sprintf("%d.step", i)] = scalarInt64(int64(st.Step))
		sd[fmt.Sprintf("%d.mu_product", i)] = scalarF64(st.MuProduct)
		if st.ExpAvg != nil {
			sd[fmt.Sprintf("%d.exp_avg", i)] = st.ExpAvg
		}
		if st.ExpAvgSq != nil {
			sd[fmt.Sprintf("%d.exp_avg_sq", i)] = st.ExpAvgSq
		}
	}
	return sd
}

// ParamGroupsDict serializes the group hyperparameters and layout
// (optimizer.py:753-802 pack_group).
func (o *NAdam[T]) ParamGroupsDict() []map[string]any { return packGroups(o.groups, true) }

// LoadStateDict replaces NAdam state from sd; a param touched by sd must
// carry step, mu_product, exp_avg and exp_avg_sq.
func (o *NAdam[T]) LoadStateDict(sd StateDict) error { return o.LoadStateDictWithGroups(sd, nil) }

// LoadStateDictWithGroups is LoadStateDict plus hyperparameter restoration
// from ParamGroupsDict output.
func (o *NAdam[T]) LoadStateDictWithGroups(sd StateDict, groups []map[string]any) error {
	if groups != nil {
		if err := loadGroups(o.groups, groups); err != nil {
			return err
		}
	}
	ps := flatParams(o.groups)
	next := make(map[*gotorch.Tensor[T]]nadamState[T], len(ps))
	hasStep := make(map[*gotorch.Tensor[T]]bool, len(ps))
	hasMuProduct := make(map[*gotorch.Tensor[T]]bool, len(ps))
	for name, v := range sd {
		i, field, err := splitStateName(name)
		if err != nil {
			return err
		}
		if i >= len(ps) {
			return fmt.Errorf("optim: state %q index %d out of range for %d params", name, i, len(ps))
		}
		p := ps[i]
		st := next[p]
		switch field {
		case "step":
			if st.Step, err = storedStep(name, v); err != nil {
				return err
			}
			hasStep[p] = true
		case "mu_product":
			if st.MuProduct, err = storedFloat64(name, v); err != nil {
				return err
			}
			hasMuProduct[p] = true
		case "exp_avg":
			if st.ExpAvg, err = storedTensor(name, v, p); err != nil {
				return err
			}
		case "exp_avg_sq":
			if st.ExpAvgSq, err = storedTensor(name, v, p); err != nil {
				return err
			}
		default:
			return fmt.Errorf("optim: unknown NAdam state field %q", field)
		}
		next[p] = st
	}
	for p := range next {
		st := next[p]
		if !hasStep[p] || !hasMuProduct[p] || st.ExpAvg == nil || st.ExpAvgSq == nil {
			return fmt.Errorf("optim: incomplete NAdam state (need step, mu_product, exp_avg, exp_avg_sq)")
		}
	}
	o.State = next
	return nil
}

// StateDict returns "<i>.step", "<i>.exp_avg", "<i>.exp_avg_sq"
// (radam.py:105-125).
func (o *RAdam[T]) StateDict() StateDict {
	sd := StateDict{}
	for i, p := range flatParams(o.groups) {
		st, ok := o.State[p]
		if !ok {
			continue
		}
		sd[fmt.Sprintf("%d.step", i)] = scalarInt64(int64(st.Step))
		if st.ExpAvg != nil {
			sd[fmt.Sprintf("%d.exp_avg", i)] = st.ExpAvg
		}
		if st.ExpAvgSq != nil {
			sd[fmt.Sprintf("%d.exp_avg_sq", i)] = st.ExpAvgSq
		}
	}
	return sd
}

// ParamGroupsDict serializes the group hyperparameters and layout
// (optimizer.py:753-802 pack_group).
func (o *RAdam[T]) ParamGroupsDict() []map[string]any { return packGroups(o.groups, true) }

// LoadStateDict replaces RAdam state from sd; a param touched by sd must
// carry step, exp_avg and exp_avg_sq.
func (o *RAdam[T]) LoadStateDict(sd StateDict) error { return o.LoadStateDictWithGroups(sd, nil) }

// LoadStateDictWithGroups is LoadStateDict plus hyperparameter restoration
// from ParamGroupsDict output.
func (o *RAdam[T]) LoadStateDictWithGroups(sd StateDict, groups []map[string]any) error {
	if groups != nil {
		if err := loadGroups(o.groups, groups); err != nil {
			return err
		}
	}
	ps := flatParams(o.groups)
	next := make(map[*gotorch.Tensor[T]]radamState[T], len(ps))
	hasStep := make(map[*gotorch.Tensor[T]]bool, len(ps))
	for name, v := range sd {
		i, field, err := splitStateName(name)
		if err != nil {
			return err
		}
		if i >= len(ps) {
			return fmt.Errorf("optim: state %q index %d out of range for %d params", name, i, len(ps))
		}
		p := ps[i]
		st := next[p]
		switch field {
		case "step":
			if st.Step, err = storedStep(name, v); err != nil {
				return err
			}
			hasStep[p] = true
		case "exp_avg":
			if st.ExpAvg, err = storedTensor(name, v, p); err != nil {
				return err
			}
		case "exp_avg_sq":
			if st.ExpAvgSq, err = storedTensor(name, v, p); err != nil {
				return err
			}
		default:
			return fmt.Errorf("optim: unknown RAdam state field %q", field)
		}
		next[p] = st
	}
	for p := range next {
		st := next[p]
		if !hasStep[p] || st.ExpAvg == nil || st.ExpAvgSq == nil {
			return fmt.Errorf("optim: incomplete RAdam state (need step, exp_avg, exp_avg_sq)")
		}
	}
	o.State = next
	return nil
}

// StateDict returns "<i>.step", "<i>.prev", "<i>.step_size" for every param
// with Rprop state (rprop.py:95-110: step, prev, step_size).
func (o *Rprop[T]) StateDict() StateDict {
	sd := StateDict{}
	for i, p := range flatParams(o.groups) {
		st, ok := o.State[p]
		if !ok {
			continue
		}
		sd[fmt.Sprintf("%d.step", i)] = scalarInt64(int64(st.Step))
		if st.Prev != nil {
			sd[fmt.Sprintf("%d.prev", i)] = st.Prev
		}
		if st.StepSize != nil {
			sd[fmt.Sprintf("%d.step_size", i)] = st.StepSize
		}
	}
	return sd
}

// ParamGroupsDict serializes the group hyperparameters and layout
// (optimizer.py:753-802 pack_group).
func (o *Rprop[T]) ParamGroupsDict() []map[string]any { return packGroups(o.groups, true) }

// LoadStateDict replaces Rprop state from sd; a param touched by sd must
// carry step, prev and step_size.
func (o *Rprop[T]) LoadStateDict(sd StateDict) error { return o.LoadStateDictWithGroups(sd, nil) }

// LoadStateDictWithGroups is LoadStateDict plus hyperparameter restoration
// from ParamGroupsDict output.
func (o *Rprop[T]) LoadStateDictWithGroups(sd StateDict, groups []map[string]any) error {
	if groups != nil {
		if err := loadGroups(o.groups, groups); err != nil {
			return err
		}
	}
	ps := flatParams(o.groups)
	next := make(map[*gotorch.Tensor[T]]rpropState[T], len(ps))
	hasStep := make(map[*gotorch.Tensor[T]]bool, len(ps))
	for name, v := range sd {
		i, field, err := splitStateName(name)
		if err != nil {
			return err
		}
		if i >= len(ps) {
			return fmt.Errorf("optim: state %q index %d out of range for %d params", name, i, len(ps))
		}
		p := ps[i]
		st := next[p]
		switch field {
		case "step":
			if st.Step, err = storedStep(name, v); err != nil {
				return err
			}
			hasStep[p] = true
		case "prev":
			if st.Prev, err = storedTensor(name, v, p); err != nil {
				return err
			}
		case "step_size":
			if st.StepSize, err = storedTensor(name, v, p); err != nil {
				return err
			}
		default:
			return fmt.Errorf("optim: unknown Rprop state field %q", field)
		}
		next[p] = st
	}
	for p := range next {
		st := next[p]
		if !hasStep[p] || st.Prev == nil || st.StepSize == nil {
			return fmt.Errorf("optim: incomplete Rprop state (need step, prev, step_size)")
		}
	}
	o.State = next
	return nil
}

// LBFGS state keys mirror torch lbfgs.py:329-336 + :521-528: the whole
// optimizer state is global and registered on the first param, so LBFGS uses
// bare names ("<field>") instead of "<param index>.<field>". Counters are
// 0-dim int64, scalars 0-dim float64, flat vectors [numel] T-typed, and the
// L-BFGS memory stacks old_dirs/old_stps into [history, numel] T-typed with
// ro as [history] float64. historySize stays a constructor option like
// torch's group hyperparameter; StateDict is empty before the first Step
// (torch only materializes state during step).
const (
	lbfgsFuncEvals    = "func_evals"
	lbfgsNIter        = "n_iter"
	lbfgsD            = "d"
	lbfgsT            = "t"
	lbfgsOldDirs      = "old_dirs"
	lbfgsOldStps      = "old_stps"
	lbfgsRo           = "ro"
	lbfgsHDiag        = "H_diag"
	lbfgsPrevFlatGrad = "prev_flat_grad"
	lbfgsPrevLoss     = "prev_loss"
)

// StateDict serializes the LBFGS global state (lbfgs.py:521-528). All entries
// appear only after a Step populated the memory.
func (o *LBFGS[T]) StateDict() StateDict {
	sd := StateDict{}
	if o.State.PrevFlatGrad == nil {
		return sd
	}
	sd[lbfgsFuncEvals] = scalarInt64(int64(o.State.FuncEvals))
	sd[lbfgsNIter] = scalarInt64(int64(o.State.NIter))
	if o.State.D != nil {
		sd[lbfgsD] = mustTensor(o.State.D, []int{len(o.State.D)})
	}
	if o.State.T != 0 || o.State.NIter > 0 {
		sd[lbfgsT] = scalarF64(o.State.T)
	}
	if n := len(o.State.OldDirs); n > 0 {
		numel := len(o.State.OldDirs[0])
		dirs := make([]T, 0, n*numel)
		for _, y := range o.State.OldDirs {
			dirs = append(dirs, y...)
		}
		sd[lbfgsOldDirs] = mustTensor(dirs, []int{n, numel})
		stps := make([]T, 0, n*numel)
		for _, s := range o.State.OldStps {
			stps = append(stps, s...)
		}
		sd[lbfgsOldStps] = mustTensor(stps, []int{n, numel})
		sd[lbfgsRo] = mustTensorF64(o.State.Ro, []int{n})
	}
	if o.State.HDiag != 0 {
		sd[lbfgsHDiag] = scalarF64(o.State.HDiag)
	}
	sd[lbfgsPrevFlatGrad] = mustTensor(o.State.PrevFlatGrad, []int{len(o.State.PrevFlatGrad)})
	sd[lbfgsPrevLoss] = scalarF64(o.State.PrevLoss)
	return sd
}

// mustTensorF64 wraps float64 slice data into a tensor (length-bug panic only).
func mustTensorF64(data []float64, shape []int) *gotorch.Tensor[float64] {
	t, err := gotorch.New(data, shape...)
	if err != nil {
		panic("optim: " + err.Error())
	}
	return t
}

// storedTSlice type-checks a T-typed tensor of any shape and returns a copy.
func storedTSlice[T gotorch.Float](name string, v any) ([]T, error) {
	t, ok := v.(*gotorch.Tensor[T])
	if !ok || t == nil {
		return nil, fmt.Errorf("optim: state %q has type %T, want *gotorch.Tensor[%T]", name, v, *new(T))
	}
	return t.Clone().Data(), nil
}

// storedF64Slice type-checks a 1-dim float64 tensor and returns a copy.
func storedF64Slice(name string, v any) ([]float64, error) {
	t, ok := v.(*gotorch.Tensor[float64])
	if !ok || t == nil {
		return nil, fmt.Errorf("optim: state %q has type %T, want *gotorch.Tensor[float64]", name, v)
	}
	if len(t.Shape()) != 1 {
		return nil, fmt.Errorf("optim: state %q has shape %v, want 1-dim", name, t.Shape())
	}
	return t.Clone().Data(), nil
}

// LoadStateDict replaces the LBFGS global state from sd. Field names are
// strict; flat vectors must match the total parameter count. prev_flat_grad
// restores the have-prev-loss flag (both are written together in Step,
// lbfgs.go Step lines around :423-426 semantics).
func (o *LBFGS[T]) LoadStateDict(sd StateDict) error {
	numel := 0
	for _, p := range o.Params {
		numel += len(p.Data())
	}
	var st lbfgsState[T]
	for name, v := range sd {
		switch name {
		case lbfgsFuncEvals, lbfgsNIter:
			n, err := storedStep(name, v)
			if err != nil {
				return err
			}
			if name == lbfgsFuncEvals {
				st.FuncEvals = n
			} else {
				st.NIter = n
			}
		case lbfgsT, lbfgsHDiag, lbfgsPrevLoss:
			f, err := storedFloat64(name, v)
			if err != nil {
				return err
			}
			switch name {
			case lbfgsT:
				st.T = f
			case lbfgsHDiag:
				st.HDiag = f
			case lbfgsPrevLoss:
				st.PrevLoss = f
			}
		case lbfgsD, lbfgsPrevFlatGrad:
			g, err := storedTSlice[T](name, v)
			if err != nil {
				return err
			}
			if len(g) != numel {
				return fmt.Errorf("optim: state %q has %d elements, want %d", name, len(g), numel)
			}
			if name == lbfgsD {
				st.D = g
			} else {
				st.PrevFlatGrad = g
			}
		case lbfgsOldDirs, lbfgsOldStps:
			g, err := storedTSlice[T](name, v)
			if err != nil {
				return err
			}
			if numel == 0 || len(g)%numel != 0 {
				return fmt.Errorf("optim: state %q holds %d elements, want a multiple of %d", name, len(g), numel)
			}
			n := len(g) / numel
			rows := make([][]T, n)
			for i := range rows {
				rows[i] = g[i*numel : (i+1)*numel]
			}
			if name == lbfgsOldDirs {
				st.OldDirs = rows
			} else {
				st.OldStps = rows
			}
		case lbfgsRo:
			ro, err := storedF64Slice(name, v)
			if err != nil {
				return err
			}
			st.Ro = ro
		default:
			return fmt.Errorf("optim: unknown LBFGS state field %q", name)
		}
	}
	// Cross-checks (strict, like the other optimizers' completeness rules).
	if len(st.OldDirs) != len(st.OldStps) || len(st.OldDirs) != len(st.Ro) {
		return fmt.Errorf("optim: incomplete LBFGS memory (old_dirs %d, old_stps %d, ro %d)",
			len(st.OldDirs), len(st.OldStps), len(st.Ro))
	}
	if st.PrevFlatGrad == nil && (st.NIter > 0 || st.FuncEvals > 0) {
		// counters written without the gradient snapshot cannot happen from
		// our StateDict output; reject foreign dicts missing it.
		return fmt.Errorf("optim: incomplete LBFGS state (missing prev_flat_grad)")
	}
	if st.PrevFlatGrad != nil {
		st.havePrevLoss = true
	}
	o.State = st
	return nil
}
