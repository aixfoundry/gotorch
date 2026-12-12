package optim

// optimizer_half_test.go：half 参数（Float16/BFloat16）优化器位型钉值。
// 期望值来自真 torch 2.4.0+cu121 CPU（wrapper /home/pana/.local/share/
// gotorch-pylibs/gotorch-py3，探针 optim_half_probe.py）：同一 p0 与逐步
// 梯度喂 torch.optim.*，3 步演化的参数与状态张量以原始位型（uint16）钉死，
// 全部位级比对（非容差）。52 case 覆盖 11 个优化器 × {f16, bf16} × 多超参
// 态（weight_decay 三形态、momentum/dampening、amsgrad、centered、
// decoupled、maximize、lr_decay、initial_accum、etas/step_sizes）。

import (
	"encoding/json"
	"math"
	"os"
	"testing"

	"github.com/aixfoundry/gotorch"
)

type halfPinCase struct {
	Name string         `json:"name"`
	DT   string         `json:"dt"`
	Cfg  map[string]any `json:"cfg"`
	Ins  map[string]struct {
		Bits []uint16 `json:"bits"`
	} `json:"ins"`
	Outs map[string]struct {
		Bits []uint16 `json:"bits"`
	} `json:"outs"`
}

// f16BitsToF32 widens binary16 bits to float32 (expansion is exact).
func f16BitsToF32(b uint16) float32 {
	sign := uint32(b&0x8000) << 16
	e := uint32(b>>10) & 0x1f
	m := uint32(b & 0x3ff)
	switch e {
	case 0:
		if m == 0 {
			return math.Float32frombits(sign)
		}
		exp := uint32(113)
		for m&0x400 == 0 {
			m <<= 1
			exp--
		}
		return math.Float32frombits(sign | exp<<23 | (m&0x3ff)<<13)
	case 31:
		return math.Float32frombits(sign | 0x7f800000 | m<<13)
	}
	return math.Float32frombits(sign | (e+112)<<23 | m<<13)
}

// halfBits decodes a bit table into the half flavor (f16→f32→f16 roundtrip is
// the identity, so gotorch.F16/BF16 reproduce the original bits).
func halfBits[T halfLike](bits []uint16) []T {
	out := make([]T, len(bits))
	var z T
	if _, isF16 := any(z).(gotorch.Float16); isF16 {
		for i, b := range bits {
			out[i] = any(gotorch.F16(f16BitsToF32(b))).(T)
		}
		return out
	}
	for i, b := range bits {
		out[i] = any(gotorch.BF16(math.Float32frombits(uint32(b) << 16))).(T)
	}
	return out
}

func bitsOf[T halfLike](v []T) []uint16 {
	out := make([]uint16, len(v))
	for i, x := range v {
		switch h := any(x).(type) {
		case gotorch.Float16:
			out[i] = h.Bits()
		case gotorch.BFloat16:
			out[i] = h.Bits()
		}
	}
	return out
}

func cfgF64(c map[string]any, k string) float64 {
	if v, ok := c[k].(float64); ok {
		return v
	}
	return 0
}

func cfgBool(c map[string]any, k string) bool {
	v, _ := c[k].(bool)
	return v
}

func halfOpts(cfg map[string]any) []GroupOption {
	switch cfg["opt"] {
	case "sgd":
		return []GroupOption{WithLR(cfgF64(cfg, "lr")), WithMomentum(cfgF64(cfg, "momentum")),
			WithDampening(cfgF64(cfg, "dampening")), WithNesterov(cfgBool(cfg, "nesterov")),
			WithWeightDecay(cfgF64(cfg, "weightDecay")), WithMaximize(cfgBool(cfg, "maximize"))}
	case "adam", "adamw", "nadam", "radam", "adamax":
		betas := cfg["betas"].([]any)
		opts := []GroupOption{WithLR(cfgF64(cfg, "lr")), WithBetas(betas[0].(float64), betas[1].(float64)),
			WithEps(cfgF64(cfg, "eps")), WithWeightDecay(cfgF64(cfg, "weightDecay")),
			WithAmsgrad(cfgBool(cfg, "amsgrad")), WithMaximize(cfgBool(cfg, "maximize"))}
		if _, ok := cfg["decoupledWD"]; ok {
			opts = append(opts, WithDecoupledWD(cfgBool(cfg, "decoupledWD")))
		}
		if _, ok := cfg["momentumDecay"]; ok {
			opts = append(opts, WithMomentumDecay(cfgF64(cfg, "momentumDecay")))
		}
		return opts
	case "adagrad":
		return []GroupOption{WithLR(cfgF64(cfg, "lr")), WithLRDecay(cfgF64(cfg, "lrDecay")),
			WithInitialAccum(cfgF64(cfg, "initialAccum")), WithEps(cfgF64(cfg, "eps")),
			WithWeightDecay(cfgF64(cfg, "weightDecay")), WithMaximize(cfgBool(cfg, "maximize"))}
	case "rmsprop":
		return []GroupOption{WithLR(cfgF64(cfg, "lr")), WithAlpha(cfgF64(cfg, "alpha")),
			WithEps(cfgF64(cfg, "eps")), WithWeightDecay(cfgF64(cfg, "weightDecay")),
			WithMomentum(cfgF64(cfg, "momentum")), WithCentered(cfgBool(cfg, "centered")),
			WithMaximize(cfgBool(cfg, "maximize"))}
	case "adadelta":
		return []GroupOption{WithRho(cfgF64(cfg, "rho")), WithEps(cfgF64(cfg, "eps")),
			WithWeightDecay(cfgF64(cfg, "weightDecay")), WithMaximize(cfgBool(cfg, "maximize"))}
	case "asgd":
		return []GroupOption{WithLR(cfgF64(cfg, "lr")), WithLambd(cfgF64(cfg, "lambd")),
			WithAlpha(cfgF64(cfg, "alpha")), WithT0(cfgF64(cfg, "t0")),
			WithWeightDecay(cfgF64(cfg, "weightDecay")), WithMaximize(cfgBool(cfg, "maximize"))}
	case "rprop":
		etas := cfg["etas"].([]any)
		sizes := cfg["stepSizes"].([]any)
		return []GroupOption{WithEtas(etas[0].(float64), etas[1].(float64)),
			WithStepSizes(sizes[0].(float64), sizes[1].(float64)), WithMaximize(cfgBool(cfg, "maximize"))}
	}
	panic("unknown opt " + cfg["opt"].(string))
}

func halfOptimizer[T halfLike](cfg map[string]any, p *gotorch.Tensor[T]) interface {
	Step(closure func() float64) float64
} {
	params := []*gotorch.Tensor[T]{p}
	opts := halfOpts(cfg)
	switch cfg["opt"] {
	case "sgd":
		return NewSGD(params, opts...)
	case "adam":
		return NewAdam(params, opts...)
	case "adamw":
		return NewAdamW(params, opts...)
	case "adagrad":
		return NewAdagrad(params, opts...)
	case "rmsprop":
		return NewRMSProp(params, opts...)
	case "adadelta":
		return NewAdadelta(params, opts...)
	case "adamax":
		return NewAdamax(params, opts...)
	case "asgd":
		return NewASGD(params, opts...)
	case "nadam":
		return NewNAdam(params, opts...)
	case "radam":
		return NewRAdam(params, opts...)
	case "rprop":
		return NewRprop(params, opts...)
	}
	panic("unknown opt")
}

// stateOf is the Step-only view shared by all optimizers.
type stateOf interface {
	Step(closure func() float64) float64
}

// halfState extracts the named state tensor for comparison.
func halfState[T halfLike](t *testing.T, cfg map[string]any, o stateOf, key string) []T {
	t.Helper()
	switch cfg["opt"] {
	case "sgd":
		s := any(o).(*SGD[T]).State[any(o).(*SGD[T]).groups[0].Params[0]]
		return tensorDataMaybe(s.MomentumBuffer, key == "buf")
	case "adam", "adamw":
		var a *Adam[T]
		if aw, ok := any(o).(*AdamW[T]); ok {
			a = aw.Adam
		} else {
			a = any(o).(*Adam[T])
		}
		p := a.groups[0].Params[0]
		s := a.State[p]
		switch key {
		case "exp_avg":
			return tensorDataMaybe(s.ExpAvg, true)
		case "exp_avg_sq":
			return tensorDataMaybe(s.ExpAvgSq, true)
		case "max_exp_avg_sq":
			return tensorDataMaybe(s.MaxExpAvgSq, s.MaxExpAvgSq != nil)
		}
	case "adagrad":
		a := any(o).(*Adagrad[T])
		return tensorDataMaybe(a.State[a.groups[0].Params[0]].Sum, true)
	case "rmsprop":
		r := any(o).(*RMSProp[T])
		s := r.State[r.groups[0].Params[0]]
		switch key {
		case "square_avg":
			return tensorDataMaybe(s.SquareAvg, true)
		case "grad_avg":
			return tensorDataMaybe(s.GradAvg, s.GradAvg != nil)
		case "momentum_buffer":
			return tensorDataMaybe(s.MomentumBuffer, s.MomentumBuffer != nil)
		}
	case "adadelta":
		a := any(o).(*Adadelta[T])
		s := a.State[a.groups[0].Params[0]]
		switch key {
		case "square_avg":
			return tensorDataMaybe(s.SquareAvg, true)
		case "acc_delta":
			return tensorDataMaybe(s.AccDelta, true)
		}
	case "adamax":
		a := any(o).(*Adamax[T])
		s := a.State[a.groups[0].Params[0]]
		switch key {
		case "exp_avg":
			return tensorDataMaybe(s.ExpAvg, true)
		case "exp_inf":
			return tensorDataMaybe(s.ExpInf, true)
		}
	case "asgd":
		a := any(o).(*ASGD[T])
		return tensorDataMaybe(a.State[a.groups[0].Params[0]].Ax, true)
	case "nadam":
		n := any(o).(*NAdam[T])
		s := n.State[n.groups[0].Params[0]]
		switch key {
		case "exp_avg":
			return tensorDataMaybe(s.ExpAvg, true)
		case "exp_avg_sq":
			return tensorDataMaybe(s.ExpAvgSq, true)
		}
	case "radam":
		r := any(o).(*RAdam[T])
		s := r.State[r.groups[0].Params[0]]
		switch key {
		case "exp_avg":
			return tensorDataMaybe(s.ExpAvg, true)
		case "exp_avg_sq":
			return tensorDataMaybe(s.ExpAvgSq, true)
		}
	case "rprop":
		r := any(o).(*Rprop[T])
		s := r.State[r.groups[0].Params[0]]
		switch key {
		case "prev":
			return tensorDataMaybe(s.Prev, true)
		case "step_size":
			return tensorDataMaybe(s.StepSize, true)
		}
	}
	return nil
}

func tensorDataMaybe[T halfLike](t *gotorch.Tensor[T], want bool) []T {
	if !want || t == nil {
		return nil
	}
	return t.Data()
}

func runHalfPins[T halfLike](t *testing.T, cases []halfPinCase) {
	for _, c := range cases {
		c := c
		t.Run(c.Name, func(t *testing.T) {
			p, err := gotorch.New(halfBits[T](c.Ins["p0"].Bits), 4)
			if err != nil {
				t.Fatalf("New p: %v", err)
			}
			g1, g2, g3 := halfBits[T](c.Ins["g1"].Bits), halfBits[T](c.Ins["g2"].Bits), halfBits[T](c.Ins["g3"].Bits)
			o := halfOptimizer(c.Cfg, p)
			grads := [][]T{g1, g2, g3}
			for k := 0; k < 3; k++ {
				gt, err := gotorch.New(append([]T(nil), grads[k]...), 4)
				if err != nil {
					t.Fatalf("New grad: %v", err)
				}
				p.Impl.Grad = gt
				o.Step(nil)
				want, ok := c.Outs[keyP(k+1)]
				if !ok {
					t.Fatalf("missing pin %s", keyP(k+1))
				}
				gotBits := bitsOf(p.Data())
				for i := range gotBits {
					if gotBits[i] != want.Bits[i] {
						t.Fatalf("step %d elem %d: bits %d (%v), want %d (%v)",
							k+1, i, gotBits[i], p.Data()[i], want.Bits[i],
							f16BitsToF32(want.Bits[i]))
					}
				}
			}
			// 状态张量位型
			for key, want := range c.Outs {
				if key[0] == 'p' && len(key) == 2 {
					continue
				}
				got := halfState[T](t, c.Cfg, o, key)
				if got == nil {
					t.Fatalf("state %s: got nil", key)
				}
				gotBits := bitsOf(got)
				if len(gotBits) != len(want.Bits) {
					t.Fatalf("state %s: len %d, want %d", key, len(gotBits), len(want.Bits))
				}
				for i := range gotBits {
					if gotBits[i] != want.Bits[i] {
						t.Fatalf("state %s elem %d: bits %d, want %d", key, i, gotBits[i], want.Bits[i])
					}
				}
			}
		})
	}
}

func keyP(k int) string { return "p" + string(rune('0'+k)) }

func loadHalfPins(t *testing.T) []halfPinCase {
	t.Helper()
	raw, err := os.ReadFile("testdata/optim_half_pins.json")
	if err != nil {
		t.Fatalf("read pins: %v", err)
	}
	var doc struct {
		Cases []halfPinCase `json:"cases"`
	}
	if err := json.Unmarshal(raw, &doc); err != nil {
		t.Fatalf("unmarshal: %v", err)
	}
	if len(doc.Cases) == 0 {
		t.Fatal("pin fixture empty")
	}
	return doc.Cases
}

func TestOptimizerHalfPinsFloat16(t *testing.T) {
	var cases []halfPinCase
	for _, c := range loadHalfPins(t) {
		if c.DT == "f16" {
			cases = append(cases, c)
		}
	}
	if len(cases) != 26 {
		t.Fatalf("f16 cases = %d, want 26", len(cases))
	}
	runHalfPins[gotorch.Float16](t, cases)
}

func TestOptimizerHalfPinsBFloat16(t *testing.T) {
	var cases []halfPinCase
	for _, c := range loadHalfPins(t) {
		if c.DT == "bf16" {
			cases = append(cases, c)
		}
	}
	if len(cases) != 26 {
		t.Fatalf("bf16 cases = %d, want 26", len(cases))
	}
	runHalfPins[gotorch.BFloat16](t, cases)
}

// TestHalfStateDictRoundTrip: half 参数的 state_dict 保存/加载回环（GTCH 码
// 5/6 与 PT HalfStorage 写路径），加载后继续 step 的轨迹与原优化器一致。
func TestHalfStateDictRoundTrip(t *testing.T) {
	t.Run("f16", func(t *testing.T) { halfRoundTrip[gotorch.Float16](t) })
	t.Run("bf16", func(t *testing.T) { halfRoundTrip[gotorch.BFloat16](t) })
}

func halfRoundTrip[T halfLike](t *testing.T) {
	t.Helper()
	var c *halfPinCase
	for i := range loadHalfPins(t) {
		cc := loadHalfPins(t)[i]
		if cc.Cfg["opt"] == "adam" && !cfgBool(cc.Cfg, "amsgrad") {
			c = &cc
			break
		}
	}
	p, _ := gotorch.New(halfBits[T](c.Ins["p0"].Bits), 4)
	g, _ := gotorch.New(halfBits[T](c.Ins["g1"].Bits), 4)
	o := NewAdam([]*gotorch.Tensor[T]{p}, WithLR(0.01))
	p.Impl.Grad = g
	o.Step(nil)
	sd := o.StateDict()

	// torch state_dict 不含参数：p2 取原优化器步进后的参数值再加载状态。
	p2, _ := gotorch.New(append([]T(nil), p.Data()...), 4)
	o2 := NewAdam([]*gotorch.Tensor[T]{p2}, WithLR(0.01))
	if err := o2.LoadStateDict(sd); err != nil {
		t.Fatalf("load: %v", err)
	}
	// 加载后继续演化与原优化器逐步一致
	for _, k := range [][]uint16{c.Ins["g2"].Bits, c.Ins["g3"].Bits} {
		gn, _ := gotorch.New(halfBits[T](k), 4)
		p.Impl.Grad = gn
		p2.Impl.Grad = gn
		o.Step(nil)
		o2.Step(nil)
		for i := range p.Data() {
			got := bitsOf(p.Data()[i : i+1])[0]
			want := bitsOf(p2.Data()[i : i+1])[0]
			if got != want {
				t.Fatalf("post-load step diverged at %d: %d vs %d", i, got, want)
			}
		}
	}
}
