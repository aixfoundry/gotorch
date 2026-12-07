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
// mapping). Adam's "<i>.step" is an int64 0-dim tensor; other entries are
// float32.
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
func packGroups(groups []ParamGroup, adam bool) []map[string]any {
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
		} else {
			pg["momentum"] = g.Momentum
			pg["weight_decay"] = g.WeightDecay
			pg["dampening"] = g.Dampening
			pg["nesterov"] = g.Nesterov
		}
		pg["maximize"] = g.Maximize
		out[i] = pg
	}
	return out
}

// loadGroups restores hyperparameters from packed groups onto the live ones.
// Group count and per-group param count must match (optimizer.py:825-830
// zips saved and live groups in order).
func loadGroups(groups []ParamGroup, packed []map[string]any) error {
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
			"maximize", "betas", "eps", "amsgrad"} { // union of both optimizers' fields
			v, ok := pg[f]
			if !ok {
				continue // forward-compatible with dicts missing a field
			}
			g := &groups[i]
			switch f {
			case "lr":
				g.LR = v.(float64)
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
			}
		}
	}
	return nil
}

// flatParams is the index space of StateDict and of the state maps.
func flatParams(groups []ParamGroup) []*gotorch.Tensor[float32] {
	var ps []*gotorch.Tensor[float32]
	for _, g := range groups {
		ps = append(ps, g.Params...)
	}
	return ps
}

// splitStateName splits "12.exp_avg" into 12 and "exp_avg".
func splitStateName(name string) (int, string, error) {
	i := strings.IndexByte(name, '.')
	if i < 0 {
		return 0, "", fmt.Errorf("optim: malformed state name %q", name)
	}
	idx, err := strconv.Atoi(name[:i])
	if err != nil || idx < 0 {
		return 0, "", fmt.Errorf("optim: malformed state name %q", name)
	}
	return idx, name[i+1:], nil
}

// storedFloat32 type-checks a float32 state tensor against the param shape and
// returns a copy (load adopts values, it does not alias the caller's dict).
func storedFloat32(name string, v any, p *gotorch.Tensor[float32]) (*gotorch.Tensor[float32], error) {
	t, ok := v.(*gotorch.Tensor[float32])
	if !ok || t == nil {
		return nil, fmt.Errorf("optim: state %q has type %T, want *gotorch.Tensor[float32]", name, v)
	}
	if !slices.Equal(t.Shape(), p.Shape()) {
		return nil, fmt.Errorf("optim: state %q has shape %v, want %v", name, t.Shape(), p.Shape())
	}
	return t.Clone(), nil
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
func (o *SGD) StateDict() StateDict {
	sd := StateDict{}
	for i, p := range flatParams(o.Groups) {
		if st, ok := o.State[p]; ok && st.MomentumBuffer != nil {
			sd[fmt.Sprintf("%d.momentum_buffer", i)] = st.MomentumBuffer
		}
	}
	return sd
}

// ParamGroupsDict serializes the group hyperparameters and layout
// (optimizer.py:753-802 pack_group).
func (o *SGD) ParamGroupsDict() []map[string]any { return packGroups(o.Groups, false) }

// LoadStateDict replaces SGD state from sd (strict field names and shapes),
// leaving group hyperparameters untouched. Params are addressed by flattened
// group/param index; an index beyond this optimizer's param count errors.
func (o *SGD) LoadStateDict(sd StateDict) error { return o.LoadStateDictWithGroups(sd, nil) }

// LoadStateDictWithGroups is LoadStateDict plus hyperparameter restoration
// from ParamGroupsDict output: groups, when non-nil, must match this
// optimizer's group/param structure and is written onto the live groups.
func (o *SGD) LoadStateDictWithGroups(sd StateDict, groups []map[string]any) error {
	if groups != nil {
		if err := loadGroups(o.Groups, groups); err != nil {
			return err
		}
	}
	ps := flatParams(o.Groups)
	next := make(map[*gotorch.Tensor[float32]]sgdState, len(ps))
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
		t, err := storedFloat32(name, v, ps[i])
		if err != nil {
			return err
		}
		next[ps[i]] = sgdState{MomentumBuffer: t}
	}
	o.State = next
	return nil
}

// StateDict returns "<i>.step", "<i>.exp_avg", "<i>.exp_avg_sq" for every param
// with state, plus "<i>.max_exp_avg_sq" under AMSGrad.
func (o *Adam) StateDict() StateDict {
	sd := StateDict{}
	for i, p := range flatParams(o.Groups) {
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
func (o *Adam) ParamGroupsDict() []map[string]any { return packGroups(o.Groups, true) }

// LoadStateDict replaces Adam state from sd, leaving group hyperparameters
// untouched. Every parameter touched by sd must carry the full
// step/exp_avg/exp_avg_sq triple (max_exp_avg_sq is optional); a partial
// state or an out-of-range param index errors.
func (o *Adam) LoadStateDict(sd StateDict) error { return o.LoadStateDictWithGroups(sd, nil) }

// LoadStateDictWithGroups is LoadStateDict plus hyperparameter restoration
// from ParamGroupsDict output: groups, when non-nil, must match this
// optimizer's group/param structure and is written onto the live groups.
func (o *Adam) LoadStateDictWithGroups(sd StateDict, groups []map[string]any) error {
	if groups != nil {
		if err := loadGroups(o.Groups, groups); err != nil {
			return err
		}
	}
	ps := flatParams(o.Groups)
	next := make(map[*gotorch.Tensor[float32]]adamState, len(ps))
	hasStep := make(map[*gotorch.Tensor[float32]]bool, len(ps))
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
			t, ok := v.(*gotorch.Tensor[int64])
			if !ok || t == nil {
				return fmt.Errorf("optim: state %q has type %T, want *gotorch.Tensor[int64]", name, v)
			}
			if len(t.Shape()) != 0 {
				return fmt.Errorf("optim: state %q has shape %v, want a 0-dim tensor", name, t.Shape())
			}
			val, err := t.Item()
			if err != nil {
				return err
			}
			if val <= 0 || val > int64(math.MaxInt) {
				return fmt.Errorf("optim: state %q has invalid step %d", name, val)
			}
			st.Step = int(val)
			hasStep[p] = true
		case "exp_avg":
			if st.ExpAvg, err = storedFloat32(name, v, p); err != nil {
				return err
			}
		case "exp_avg_sq":
			if st.ExpAvgSq, err = storedFloat32(name, v, p); err != nil {
				return err
			}
		case "max_exp_avg_sq":
			if st.MaxExpAvgSq, err = storedFloat32(name, v, p); err != nil {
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
