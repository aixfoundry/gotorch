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
// Hyperparameters are NOT included (torch's state_dict also carries
// param_groups): rebuild the optimizer with the same groups/options before
// LoadStateDict. Serializing param_groups is a P5+ gap.
type StateDict map[string]any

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

// LoadStateDict replaces SGD state from sd (strict field names and shapes).
// Params are addressed by flattened group/param index; an index beyond this
// optimizer's param count errors.
func (o *SGD) LoadStateDict(sd StateDict) error {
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

// LoadStateDict replaces Adam state from sd. Every parameter touched by sd must
// carry the full step/exp_avg/exp_avg_sq triple (max_exp_avg_sq is optional);
// a partial state or an out-of-range param index errors.
func (o *Adam) LoadStateDict(sd StateDict) error {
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
