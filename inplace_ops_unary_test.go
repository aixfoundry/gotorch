package gotorch

import (
	"errors"
	"math"
	"slices"
	"strings"
	"testing"
)

// TestInplaceSeluPinned：selu_ 钉值（torch 2.12.1 F.selu(inplace=True)）：
// [-1,0,2] → [-1.1113307476043701, 0, 2.1014020442962646]。
func TestInplaceSeluPinned(t *testing.T) {
	x := ipNew(t, []float64{-1, 0, 2}, 3)
	if r, err := x.SeluInplace(); err != nil || r != x {
		t.Fatalf("selu_: %v", err)
	}
	ipWant(t, x.Data(), []float64{-1.1113307378125625, 0, 2.101401974710961}, 1e-12, "selu_")
}

// TestInplaceUnaryPinned：一元 in-place 补全 torch 2.12.1 钉值。探针脚本
// 对 [-2,-0.5,0,0.7,1.5] 逐算子（asin/acos/atanh 用 [-0.5,0,0.5,0.7,0.9]、
// acosh 用 [1.5,2,2.5,3,4]、log 族用 [0.5,1,2,0.7,1.5]、sqrt 用 [4,9,0.25,2,0]）。
func TestInplaceUnaryPinned(t *testing.T) {
	type uc struct {
		name string
		run  func(x *Tensor[float64]) (*Tensor[float64], error)
		in   []float64
		want []float64
	}
	cases := []uc{
		{"abs_", func(x *Tensor[float64]) (*Tensor[float64], error) { return x.AbsInplace() },
			[]float64{-2, -0.5, 0, 0.7, 1.5}, []float64{2, 0.5, 0, 0.7, 1.5}},
		{"neg_", func(x *Tensor[float64]) (*Tensor[float64], error) { return x.NegInplace() },
			[]float64{-2, -0.5, 0, 0.7, 1.5}, []float64{2, 0.5, -0, -0.7, -1.5}},
		{"exp_", func(x *Tensor[float64]) (*Tensor[float64], error) { return x.ExpInplace() },
			[]float64{-2, -0.5, 0, 0.7, 1.5},
			[]float64{0.1353352832366127, 0.6065306597126334, 1, 2.0137527074704766, 4.4816890703380645}},
		{"expm1_", func(x *Tensor[float64]) (*Tensor[float64], error) { return x.Expm1Inplace() },
			[]float64{-2, -0.5, 0, 0.7, 1.5},
			[]float64{-0.8646647167633873, -0.3934693402873666, 0, 1.0137527074704764, 3.481689070338065}},
		{"sin_", func(x *Tensor[float64]) (*Tensor[float64], error) { return x.SinInplace() },
			[]float64{-2, -0.5, 0, 0.7, 1.5},
			[]float64{-0.9092974268256817, -0.479425538604203, 0, 0.644217687237691, 0.9974949866040544}},
		{"sinh_", func(x *Tensor[float64]) (*Tensor[float64], error) { return x.SinhInplace() },
			[]float64{-2, -0.5, 0, 0.7, 1.5},
			[]float64{-3.626860407847019, -0.5210953054937474, 0, 0.7585837018395334, 2.1292794550948173}},
		{"tan_", func(x *Tensor[float64]) (*Tensor[float64], error) { return x.TanInplace() },
			[]float64{-2, -0.5, 0, 0.7, 1.5},
			[]float64{2.185039863261519, -0.5463024898437905, 0, 0.8422883804630794, 14.101419947171719}},
		{"tanh_", func(x *Tensor[float64]) (*Tensor[float64], error) { return x.TanhInplace() },
			[]float64{-2, -0.5, 0, 0.7, 1.5},
			[]float64{-0.9640275800758169, -0.46211715726000974, 0, 0.6043677771171635, 0.9051482536448664}},
		{"sigmoid_", func(x *Tensor[float64]) (*Tensor[float64], error) { return x.SigmoidInplace() },
			[]float64{-2, -0.5, 0, 0.7, 1.5},
			[]float64{0.11920292202211755, 0.3775406687981454, 0.5, 0.6681877721681662, 0.8175744761936437}},
		{"erf_", func(x *Tensor[float64]) (*Tensor[float64], error) { return x.ErfInplace() },
			[]float64{-2, -0.5, 0, 0.7, 1.5},
			[]float64{-0.9953222650189527, -0.5204998778130465, 0, 0.6778011938374184, 0.9661051464753108}},
		{"erfc_", func(x *Tensor[float64]) (*Tensor[float64], error) { return x.ErfcInplace() },
			[]float64{-2, -0.5, 0, 0.7, 1.5},
			[]float64{1.9953222650189528, 1.5204998778130465, 1, 0.32219880616258156, 0.033894853524689274}},
		{"sqrt_", func(x *Tensor[float64]) (*Tensor[float64], error) { return x.SqrtInplace() },
			[]float64{4, 9, 0.25, 2, 0}, []float64{2, 3, 0.5, 1.4142135623730951, 0}},
		{"trunc_", func(x *Tensor[float64]) (*Tensor[float64], error) { return x.TruncInplace() },
			[]float64{-2, -0.5, 0, 0.7, 1.5}, []float64{-2, -0, 0, 0, 1}},
		{"frac_", func(x *Tensor[float64]) (*Tensor[float64], error) { return x.FracInplace() },
			[]float64{-2, -0.5, 0, 0.7, 1.5}, []float64{0, -0.5, 0, 0.7, 0.5}},
		{"round_", func(x *Tensor[float64]) (*Tensor[float64], error) { return x.RoundInplace() },
			[]float64{-2, -0.5, 0, 0.7, 1.5}, []float64{-2, -0, 0, 1, 2}},
		{"ceil_", func(x *Tensor[float64]) (*Tensor[float64], error) { return x.CeilInplace() },
			[]float64{-2, -0.5, 0, 0.7, 1.5}, []float64{-2, -0, 0, 1, 2}},
		{"floor_", func(x *Tensor[float64]) (*Tensor[float64], error) { return x.FloorInplace() },
			[]float64{-2, -0.5, 0, 0.7, 1.5}, []float64{-2, -1, 0, 0, 1}},
		{"log_", func(x *Tensor[float64]) (*Tensor[float64], error) { return x.LogInplace() },
			[]float64{0.5, 1, 2, 0.7, 1.5},
			[]float64{-0.6931471805599453, 0, 0.6931471805599453, -0.35667494393873245, 0.4054651081081644}},
		{"log2_", func(x *Tensor[float64]) (*Tensor[float64], error) { return x.Log2Inplace() },
			[]float64{0.5, 1, 2, 0.7, 1.5},
			[]float64{-1, 0, 1, -0.5145731728297583, 0.5849625007211562}},
		{"log10_", func(x *Tensor[float64]) (*Tensor[float64], error) { return x.Log10Inplace() },
			[]float64{0.5, 1, 2, 0.7, 1.5},
			[]float64{-0.3010299956639812, 0, 0.3010299956639812, -0.1549019599857432, 0.17609125905568124}},
		{"log1p_", func(x *Tensor[float64]) (*Tensor[float64], error) { return x.Log1pInplace() },
			[]float64{0.5, 1, 2, 0.7, 1.5},
			[]float64{0.4054651081081644, 0.6931471805599453, 1.0986122886681098, 0.5306282510621704, 0.9162907318741551}},
		{"atan_", func(x *Tensor[float64]) (*Tensor[float64], error) { return x.AtanInplace() },
			[]float64{-2, -0.5, 0, 0.7, 1.5},
			[]float64{-1.1071487177940904, -0.4636476090008061, 0, 0.6107259643892086, 0.982793723247329}},
		{"asin_", func(x *Tensor[float64]) (*Tensor[float64], error) { return x.AsinInplace() },
			[]float64{-0.5, 0, 0.5, 0.7, 0.9},
			[]float64{-0.5235987755982989, 0, 0.5235987755982989, 0.775397496610753, 1.1197695149986342}},
		{"acos_", func(x *Tensor[float64]) (*Tensor[float64], error) { return x.AcosInplace() },
			[]float64{-0.5, 0, 0.5, 0.7, 0.9},
			[]float64{2.0943951023931957, 1.5707963267948966, 1.0471975511965976, 0.7953988301841436, 0.45102681179626236}},
		{"atanh_", func(x *Tensor[float64]) (*Tensor[float64], error) { return x.AtanhInplace() },
			[]float64{-0.5, 0, 0.5, 0.7, 0.9},
			[]float64{-0.5493061443340548, 0, 0.5493061443340548, 0.8673005276940531, 1.4722194895832204}},
		{"asinh_", func(x *Tensor[float64]) (*Tensor[float64], error) { return x.AsinhInplace() },
			[]float64{-2, -0.5, 0, 0.7, 1.5},
			[]float64{-1.4436354751788103, -0.48121182505960347, 0, 0.6526665660823557, 1.1947632172871094}},
		{"acosh_", func(x *Tensor[float64]) (*Tensor[float64], error) { return x.AcoshInplace() },
			[]float64{1.5, 2, 2.5, 3, 4},
			[]float64{0.9624236501192069, 1.3169578969248166, 1.566799236972411, 1.762747174039086, 2.0634370688955608}},
		{"atan2_", func(x *Tensor[float64]) (*Tensor[float64], error) {
			return x.Atan2Inplace(ipNew(t, []float64{2, 1, -0.5, 4, 1}, 5))
		},
			[]float64{1, -2, 0.5, 3, -1},
			[]float64{0.4636476090008061, -1.1071487177940904, 2.356194490192345, 0.6435011087932844, -0.7853981633974483}},
		{"celu_", func(x *Tensor[float64]) (*Tensor[float64], error) { return x.CeluInplace(1.5) },
			[]float64{-2, 0.5, 1}, []float64{-1.10460429282641, 0.5, 1}},
	}
	for _, c := range cases {
		t.Run(c.name, func(t *testing.T) {
			x := ipNew(t, c.in, len(c.in))
			r, err := c.run(x)
			if err != nil {
				t.Fatalf("%s: %v", c.name, err)
			}
			if r != x {
				t.Fatalf("%s: must return self", c.name)
			}
			for i := range c.want {
				d := x.Data()[i] - c.want[i]
				if d < -1e-12 || d > 1e-12 {
					t.Fatalf("%s: [%d] %v != %v", c.name, i, x.Data()[i], c.want[i])
				}
			}
		})
	}
}

// TestInplaceUnaryGradGuard：一元族 guard 抽查（沿 W50 requiresGradOf 判据）。
func TestInplaceUnaryGradGuard(t *testing.T) {
	leaf, _ := Ones[float64](2)
	if err := leaf.SetRequiresGrad(true); err != nil {
		t.Fatalf("SetRequiresGrad: %v", err)
	}
	for name, run := range map[string]func(*Tensor[float64]) (*Tensor[float64], error){
		"abs_":     func(x *Tensor[float64]) (*Tensor[float64], error) { return x.AbsInplace() },
		"exp_":     func(x *Tensor[float64]) (*Tensor[float64], error) { return x.ExpInplace() },
		"neg_":     func(x *Tensor[float64]) (*Tensor[float64], error) { return x.NegInplace() },
		"sqrt_":    func(x *Tensor[float64]) (*Tensor[float64], error) { return x.SqrtInplace() },
		"atan2_":   func(x *Tensor[float64]) (*Tensor[float64], error) { return x.Atan2Inplace(x) },
		"sigmoid_": func(x *Tensor[float64]) (*Tensor[float64], error) { return x.SigmoidInplace() },
		"addcmul_": func(x *Tensor[float64]) (*Tensor[float64], error) {
			return x.AddCMulInplace(x, x, 2)
		},
		"addcdiv_": func(x *Tensor[float64]) (*Tensor[float64], error) {
			return x.AddCDivInplace(x, x, 2)
		},
		"clampT_": func(x *Tensor[float64]) (*Tensor[float64], error) {
			return x.ClampTInplace(ipNew(t, []float64{0, 0}, 2), nil)
		},
		"frac_": func(x *Tensor[float64]) (*Tensor[float64], error) { return x.FracInplace() },
	} {
		if _, err := run(leaf); !errors.Is(err, ErrInplaceGrad) {
			t.Fatalf("%s: want ErrInplaceGrad, got %v", name, err)
		}
	}
}

// TestW58ActivationInplacePinned：激活 in-place 钉值（torch 2.12.1 f64 探针，
// 输入 [-2,-0.5,0.25,3]）：
// gelu_=[-0.04550026389635842,-0.15426876936299344,0.14967658142073093,2.99595030590511]
// silu_=[-0.2384058440442351,-0.1887703343990727,0.14054412522144952,2.8577223804672998]
// leaky_relu_(0.2)=[-0.4,-0.1,0.25,3]；hardtanh_(-0.5,1)=[-0.5,-0.5,0.25,1]
// hardsigmoid_=[1/6,5/12,13/24,1]；hardswish_=[-1/3,-5/24,0.13541666666666666,3]
// elu_(1.5)=[-1.296997075145081,-0.5902040104310499,0.25,3]
func TestW58ActivationInplacePinned(t *testing.T) {
	in := []float64{-2, -0.5, 0.25, 3}
	type c struct {
		name string
		run  func(x *Tensor[float64]) (*Tensor[float64], error)
		want []float64
	}
	cases := []c{
		{"gelu_", func(x *Tensor[float64]) (*Tensor[float64], error) { return x.GeluInplace() },
			[]float64{-0.04550026389635842, -0.15426876936299344, 0.14967658142073093, 2.99595030590511}},
		{"silu_", func(x *Tensor[float64]) (*Tensor[float64], error) { return x.SiluInplace() },
			[]float64{-0.2384058440442351, -0.1887703343990727, 0.14054412522144952, 2.8577223804672998}},
		{"leaky_relu_", func(x *Tensor[float64]) (*Tensor[float64], error) { return x.LeakyReLUInplace(0.2) },
			[]float64{-0.4, -0.1, 0.25, 3}},
		{"hardtanh_", func(x *Tensor[float64]) (*Tensor[float64], error) { return x.HardtanhInplace(-0.5, 1) },
			[]float64{-0.5, -0.5, 0.25, 1}},
		{"hardsigmoid_", func(x *Tensor[float64]) (*Tensor[float64], error) { return x.HardsigmoidInplace() },
			[]float64{1.0 / 6, 5.0 / 12, 13.0 / 24, 1}},
		{"hardswish_", func(x *Tensor[float64]) (*Tensor[float64], error) { return x.HardswishInplace() },
			[]float64{-1.0 / 3, -5.0 / 24, 0.13541666666666666, 3}},
		{"elu_", func(x *Tensor[float64]) (*Tensor[float64], error) { return x.ELUInplace(1.5) },
			[]float64{-1.296997075145081, -0.5902040104310499, 0.25, 3}},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			// New 不复制输入切片（视图语义）：in-place 写进共享底层数组，
			// 每例必须复制，避免污染后续用例的输入。
			x := ipNew(t, append([]float64(nil), in...), len(in))
			r, err := tc.run(x)
			if err != nil || r != x {
				t.Fatalf("%s: err %v, self %v", tc.name, err, r == x)
			}
			ipWant(t, x.Data(), tc.want, 1e-12, tc.name)
		})
	}
	// celu_ 已由 W55 提供（回归抽查：F.celu(α=1.5,inplace) f64 探针）。
	x := ipNew(t, append([]float64(nil), in...), len(in))
	if _, err := x.CeluInplace(1.5); err != nil {
		t.Fatalf("celu_: %v", err)
	}
	ipWant(t, x.Data(), []float64{-1.10460429282641, -0.4252030341393161, 0.25, 3}, 1e-12, "celu_")
	// Hardtanh 的 min>max：torch clamp 语义 min(max(x,min),max) → 全 max
	// （torch 探针钉 [0.5]→[-1]）；本仓库 Hardtanh 分支序（minVal 优先）给
	// minVal——记录 divergence，回归钉本仓库行为。
	y := ipNew(t, []float64{0.5}, 1)
	if _, err := y.HardtanhInplace(1, -1); err != nil {
		t.Fatalf("hardtanh_ min>max: %v", err)
	}
	ipWant(t, y.Data(), []float64{1}, 0, "hardtanh_ min>max (divergence pinned)")
}

// TestW58ActivationInplaceGradGuard：激活 in-place 全族 grad 叶子 guard。
func TestW58ActivationInplaceGradGuard(t *testing.T) {
	leaf, _ := Ones[float64](2)
	if err := leaf.SetRequiresGrad(true); err != nil {
		t.Fatalf("SetRequiresGrad: %v", err)
	}
	for name, run := range map[string]func(*Tensor[float64]) (*Tensor[float64], error){
		"gelu_":        func(x *Tensor[float64]) (*Tensor[float64], error) { return x.GeluInplace() },
		"silu_":        func(x *Tensor[float64]) (*Tensor[float64], error) { return x.SiluInplace() },
		"leaky_relu_":  func(x *Tensor[float64]) (*Tensor[float64], error) { return x.LeakyReLUInplace(0.2) },
		"hardtanh_":    func(x *Tensor[float64]) (*Tensor[float64], error) { return x.HardtanhInplace(-1, 1) },
		"hardsigmoid_": func(x *Tensor[float64]) (*Tensor[float64], error) { return x.HardsigmoidInplace() },
		"hardswish_":   func(x *Tensor[float64]) (*Tensor[float64], error) { return x.HardswishInplace() },
		"elu_":         func(x *Tensor[float64]) (*Tensor[float64], error) { return x.ELUInplace(1) },
		"cos_":         func(x *Tensor[float64]) (*Tensor[float64], error) { return x.CosInplace() },
		"cosh_":        func(x *Tensor[float64]) (*Tensor[float64], error) { return x.CoshInplace() },
		"digamma_":     func(x *Tensor[float64]) (*Tensor[float64], error) { return x.DigammaInplace() },
		"lgamma_":      func(x *Tensor[float64]) (*Tensor[float64], error) { return x.LgammaInplace() },
		"erfinv_":      func(x *Tensor[float64]) (*Tensor[float64], error) { return x.ErfinvInplace() },
		"exp2_":        func(x *Tensor[float64]) (*Tensor[float64], error) { return x.Exp2Inplace() },
		"float_power_": func(x *Tensor[float64]) (*Tensor[float64], error) { return x.FloatPowerSInplace(2) },
		"cumsum_":      func(x *Tensor[float64]) (*Tensor[float64], error) { return x.CumSumInplace(0) },
		"cumprod_":     func(x *Tensor[float64]) (*Tensor[float64], error) { return x.CumProdInplace(0) },
		"lerp_":        func(x *Tensor[float64]) (*Tensor[float64], error) { return x.LerpSInplace(x, 0.5) },
		"lerp_ T":      func(x *Tensor[float64]) (*Tensor[float64], error) { return x.LerpInplace(x, scalarTensor(0.5)) },
		"exponential_": func(x *Tensor[float64]) (*Tensor[float64], error) { return x.ExponentialInplace(1) },
		"dropout_":     func(x *Tensor[float64]) (*Tensor[float64], error) { return x.DropoutInplace(0.5, true) },
		"feat_drop_":   func(x *Tensor[float64]) (*Tensor[float64], error) { return x.FeatureDropoutInplace(0.5, true) },
		"feat_alpha_":  func(x *Tensor[float64]) (*Tensor[float64], error) { return x.FeatureAlphaDropoutInplace(0.5, true) },
	} {
		if _, err := run(leaf); !errors.Is(err, ErrInplaceGrad) {
			t.Fatalf("%s: want ErrInplaceGrad, got %v", name, err)
		}
	}
}

// TestW58HardsigmoidBase：Hardsigmoid base 钉值 + 梯度三态（torch：公式
// clamp(x/6+1/2,0,1)；f64 探针 [-3,0,3]→[0,0.5,1]；边界 ±3 grad=0）。
func TestW58HardsigmoidBase(t *testing.T) {
	x := ipNew(t, []float64{-3, 0, 0.25, 3}, 4)
	y, err := x.Hardsigmoid()
	if err != nil {
		t.Fatalf("hardsigmoid: %v", err)
	}
	ipWant(t, y.Data(), []float64{0, 0.5, 13.0 / 24, 1}, 1e-12, "hardsigmoid")
	// 梯度：|x|<3 → 1/6，边界为 0（torch 探针 hsig grad [-3,3]=[0,0]）。
	leaf := fdLeafT([]float64{-3, 0, 0.25, 3}, 4)
	out, err := leaf.Hardsigmoid()
	if err != nil {
		t.Fatalf("forward: %v", err)
	}
	seed, _ := Ones[float64](4)
	if err := out.Backward(seed); err != nil {
		t.Fatalf("backward: %v", err)
	}
	ipWant(t, leaf.Grad().Data(), []float64{0, 1.0 / 6, 1.0 / 6, 0}, 1e-12, "hardsigmoid grad")
	runFDAll(t, "hardsigmoid", []*Tensor[float64]{fdLeafT([]float64{-2.9, 0.1, 2.9, -0.1}, 4)},
		func(ls []*Tensor[float64]) (*Tensor[float64], error) { return ls[0].Hardsigmoid() })
	// 函数形态 + dtype：torch hardsigmoid 拒绝 Long/Bool（"not implemented
	// for 'Long'"）；本仓库 floatKernel 对非 float 落 0（与 SeluInplace 同一
	// 记录 divergence），回归钉本仓库行为（int64 → 全 0）。
	f, err := Hardsigmoid(x)
	if err != nil || f == x {
		t.Fatalf("Hardsigmoid func: %v", err)
	}
	j, _ := New([]int64{1, 2}, 2)
	jo, err := j.Hardsigmoid()
	if err != nil {
		t.Fatalf("hardsigmoid int (divergence): %v", err)
	}
	if !slices.Equal(jo.Data(), []int64{0, 0}) {
		t.Fatalf("hardsigmoid int divergence: %v", jo.Data())
	}
}

// TestW58UnaryTailPinned：一元尾巴钉值（torch 2.12.1 f64 探针，输入
// [-2,-0.5,0.25,3]；digamma/lgamma 用 [0.5,1,2,3]）。
func TestW58UnaryTailPinned(t *testing.T) {
	x := ipNew(t, []float64{-2, -0.5, 0.25, 3}, 4)
	if r, err := x.CosInplace(); err != nil || r != x {
		t.Fatalf("cos_: %v", err)
	}
	ipWant(t, x.Data(), []float64{-0.4161468365471424, 0.8775825618903728, 0.9689124217106447, -0.9899924966004454}, 1e-12, "cos_")
	y := ipNew(t, []float64{-2, -0.5, 0.25, 3}, 4)
	if _, err := y.CoshInplace(); err != nil {
		t.Fatalf("cosh_: %v", err)
	}
	ipWant(t, y.Data(), []float64{3.7621956910836314, 1.1276259652063807, 1.0314130998795732, 10.067661995777765}, 1e-12, "cosh_")
	d := ipNew(t, []float64{0.5, 1, 2, 3}, 4)
	if _, err := d.DigammaInplace(); err != nil {
		t.Fatalf("digamma_: %v", err)
	}
	ipWant(t, d.Data(), []float64{-1.9635100260214229, -0.5772156649015328, 0.422784335098467, 0.922784335098467}, 1e-8, "digamma_")
	l := ipNew(t, []float64{0.5, 1, 2, 3}, 4)
	if _, err := l.LgammaInplace(); err != nil {
		t.Fatalf("lgamma_: %v", err)
	}
	ipWant(t, l.Data(), []float64{0.5723649429247001, 0, 0, 0.6931471805599453}, 1e-12, "lgamma_")
	e := ipNew(t, []float64{0, 0.5, -0.9}, 3)
	if _, err := e.ErfinvInplace(); err != nil {
		t.Fatalf("erfinv_: %v", err)
	}
	ipWant(t, e.Data(), []float64{0, 0.4769362762044699, -1.1630871536766743}, 1e-12, "erfinv_")
	p := ipNew(t, []float64{0.5, 2, -1}, 3)
	if _, err := p.Exp2Inplace(); err != nil {
		t.Fatalf("exp2_: %v", err)
	}
	ipWant(t, p.Data(), []float64{1.4142135623730951, 4, 0.5}, 1e-12, "exp2_")
	// float_power_：torch 探针 [2,4,0.25]^0.5 = [√2,2,0.5]（f64）；f32 T 的
	// 写回截断是 FloatPowerS 的文档化 divergence。
	z := ipNew(t, []float64{2, 4, 0.25}, 3)
	if r, err := z.FloatPowerSInplace(0.5); err != nil || r != z {
		t.Fatalf("float_power_: %v", err)
	}
	ipWant(t, z.Data(), []float64{1.4142135623730951, 2, 0.5}, 1e-12, "float_power_")
	// float_power_ 对 int T：torch 报 "requires dtype Double"——本仓库写回
	// 截断（divergence，接 FloatPowerS 的既有语义），只验证不 panic。
	ii, _ := New([]int64{4, 9}, 2)
	if _, err := ii.FloatPowerSInplace(0.5); err != nil {
		t.Fatalf("float_power_ int: %v", err)
	}
}

// TestW58CumInplacePinned：cumsum_/cumprod_ 钉值（torch 2.12.1 f64 探针：
// [[1,2],[3,4]] cumsum_(0)=[[1,2],[4,6]]、cumsum_(-1)=[[1,3],[3,7]]、
// cumprod_(0)=[[1,2],[3,8]]、cumprod_(-1)=[[1,2],[3,12]]）；越界 dim 报错。
func TestW58CumInplacePinned(t *testing.T) {
	base := []float64{1, 2, 3, 4}
	cs := ipNew(t, append([]float64(nil), base...), 2, 2)
	if r, err := cs.CumSumInplace(0); err != nil || r != cs {
		t.Fatalf("cumsum_: %v", err)
	}
	ipWant(t, cs.Data(), []float64{1, 2, 4, 6}, 1e-12, "cumsum_ 0")
	cs2 := ipNew(t, append([]float64(nil), base...), 2, 2)
	if _, err := cs2.CumSumInplace(-1); err != nil {
		t.Fatalf("cumsum_ -1: %v", err)
	}
	ipWant(t, cs2.Data(), []float64{1, 3, 3, 7}, 1e-12, "cumsum_ -1")
	cp := ipNew(t, append([]float64(nil), base...), 2, 2)
	if _, err := cp.CumProdInplace(0); err != nil {
		t.Fatalf("cumprod_: %v", err)
	}
	ipWant(t, cp.Data(), []float64{1, 2, 3, 8}, 1e-12, "cumprod_ 0")
	cp2 := ipNew(t, append([]float64(nil), base...), 2, 2)
	if _, err := cp2.CumProdInplace(-1); err != nil {
		t.Fatalf("cumprod_ -1: %v", err)
	}
	ipWant(t, cp2.Data(), []float64{1, 2, 3, 12}, 1e-12, "cumprod_ -1")
	bad, _ := Zeros[float64](2)
	if _, err := bad.CumSumInplace(5); err == nil {
		t.Fatal("cumsum_ dim oob: want error")
	}
	if _, err := bad.CumProdInplace(-5); err == nil {
		t.Fatal("cumprod_ dim oob: want error")
	}
}

// TestW58ExponentialInplace：exponential_ 统计断言（Exp(λ)：均值 1/λ、
// std 1/λ、非负；torch 探钉 lam=-1/0 报错文案）；float-only 校验。
func TestW58ExponentialInplace(t *testing.T) {
	Seed(3)
	x, _ := Zeros[float64](200000)
	if _, err := x.ExponentialInplace(2.0); err != nil {
		t.Fatalf("exponential_: %v", err)
	}
	var sum, sum2 float64
	for _, v := range x.Data() {
		if v < 0 {
			t.Fatalf("exponential_ negative: %v", v)
		}
		sum += v
		sum2 += v * v
	}
	n := float64(len(x.Data()))
	mean := sum / n
	std := math.Sqrt(sum2/n - mean*mean)
	if math.Abs(mean-0.5) > 0.01 || math.Abs(std-0.5) > 0.01 {
		t.Fatalf("exponential_(λ=2): mean %v std %v, want ~0.5", mean, std)
	}
	// λ 校验（torch 文案钉）。
	if _, err := x.ExponentialInplace(0); err == nil {
		t.Fatal("lam=0: want error")
	} else if !strings.Contains(err.Error(), "lambda") {
		t.Fatalf("lam=0 msg: %v", err)
	}
	if _, err := x.ExponentialInplace(-1); err == nil {
		t.Fatal("lam<0: want error")
	}
	// float-only（torch uniform_ 同族文案）。
	ii, _ := New([]int64{1, 2}, 2)
	if _, err := ii.ExponentialInplace(1); err == nil {
		t.Fatal("exponential_ int: want error")
	}
	// 返回 self。
	r, err := x.ExponentialInplace(1)
	if err != nil || r != x {
		t.Fatalf("self: %v", err)
	}
}

// TestThresholdMishRad2DegNextAfterInplace: 探针 threshold_ [-2,0.5,3] th=-0.5
// val=-1 → [-1,0.5,3]、int [-2,5] th=0 val=-1 → [-1,5]；mish_ [-1,0,1] →
// [-0.30340146137410895, 0, 0.8650983882673103]；rad2deg_ [0.5,1] →
// [28.64788975654116, 57.29577951308232]；nextafter_ f64 1→2 = 1+2⁻⁵²。
func TestThresholdMishRad2DegNextAfterInplace(t *testing.T) {
	a := mfF(t, []float64{-2, 0.5, 3}, 3)
	ret, err := a.ThresholdInplace(-0.5, -1)
	if err != nil || ret != a || !slices.Equal(a.Data(), []float64{-1, 0.5, 3}) {
		t.Fatalf("threshold_ %v self=%v err=%v", a.Data(), ret == a, err)
	}
	ai, err := New([]int64{-2, 5}, 2)
	if err != nil {
		t.Fatal(err)
	}
	if _, err := ai.ThresholdInplace(0, -1); err != nil {
		t.Fatal(err)
	}
	if !slices.Equal(ai.Data(), []int64{-1, 5}) {
		t.Fatalf("threshold_ int %v", ai.Data())
	}
	m := mfF(t, []float64{-1, 0, 1}, 3)
	if _, err := m.MishInplace(); err != nil {
		t.Fatal(err)
	}
	if !approxF(m.Data(), []float64{-0.30340146137410895, 0, 0.8650983882673103}, 1e-12) {
		t.Fatalf("mish_ %v", m.Data())
	}
	r := mfF(t, []float64{0.5, 1}, 2)
	if _, err := r.Rad2DegInplace(); err != nil {
		t.Fatal(err)
	}
	if !approxF(r.Data(), []float64{28.64788975654116, 57.29577951308232}, 1e-9) {
		t.Fatalf("rad2deg_ %v", r.Data())
	}
	na := mfF(t, []float64{1}, 1)
	nb := mfF(t, []float64{2}, 1)
	if _, err := na.NextAfterInplace(nb); err != nil {
		t.Fatal(err)
	}
	if !approxF(na.Data(), []float64{1 + math.Pow(2, -52)}, 1e-18) {
		t.Fatalf("nextafter_ %v", na.Data())
	}
	// renorm_ 复用 base（base 已 FD+钉值），仅断言写回 self。
	rr := mfF(t, []float64{3, 4, 1, 1}, 2, 2)
	if _, err := rr.RenormInplace(2, 1, 2.5); err != nil {
		t.Fatal(err)
	}
	if !approxF(rr.Data(), []float64{2.5 / math.Sqrt(10) * 3, 2.5 / math.Sqrt(17) * 4,
		2.5 / math.Sqrt(10) * 1, 2.5 / math.Sqrt(17) * 1}, 1e-12) {
		t.Fatalf("renorm_ %v", rr.Data())
	}
}
