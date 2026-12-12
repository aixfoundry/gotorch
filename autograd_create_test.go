package gotorch

import (
	"errors"
	"fmt"
	"math"
	"strings"
	"testing"
)

// autograd_create_test.go：create_graph / 二阶导首期验收。全部钉值来源
// torch 2.12.1 探针（wrapper /home/pana/.local/share/gotorch-pylibs/
// gotorch-py3，torch.autograd.grad 双重 create_graph）；f64 容差 1e-12
// （确定性对照），f32 5e-6，f16 5e-3（半精度单列）。f=Σx³/复合 Hessian、
// WGAN-GP 惩罚、MAML 内步、子集算子逐个 double-backward。

func cgLeaf(t *testing.T, data []float64, size ...int) *Tensor[float64] {
	t.Helper()
	if len(size) == 0 {
		size = []int{len(data)}
	}
	x, err := New(append([]float64{}, data...), size...)
	if err != nil {
		t.Fatal(err)
	}
	if err := x.SetRequiresGrad(true); err != nil {
		t.Fatal(err)
	}
	return x
}

func cgConst(t *testing.T, data []float64, size ...int) *Tensor[float64] {
	t.Helper()
	if len(size) == 0 {
		size = []int{len(data)}
	}
	x, err := New(append([]float64{}, data...), size...)
	if err != nil {
		t.Fatal(err)
	}
	return x
}

func cgCheck(t *testing.T, name string, got, want []float64, tol float64) {
	t.Helper()
	if len(got) != len(want) {
		t.Fatalf("%s: len %d want %d", name, len(got), len(want))
	}
	for i := range want {
		d := math.Abs(got[i] - want[i])
		scale := math.Max(1, math.Abs(want[i]))
		if d > tol*scale {
			t.Fatalf("%s[%d] = %v, want %v (diff %v > %v)", name, i, got[i], want[i], d, tol)
		}
	}
}

// 单值 helpers：测试里链式调用 (tensor, error) 双返回值。
func cgMul(t *testing.T, a, b *Tensor[float64]) *Tensor[float64] {
	t.Helper()
	r, err := a.Mul(b)
	if err != nil {
		t.Fatal(err)
	}
	return r
}
func cgSumAll(t *testing.T, a *Tensor[float64]) *Tensor[float64] {
	t.Helper()
	r, err := a.Sum()
	if err != nil {
		t.Fatal(err)
	}
	return r
}
func cgSumDims(t *testing.T, a *Tensor[float64], dims ...int) *Tensor[float64] {
	t.Helper()
	r, err := a.Sum(dims...)
	if err != nil {
		t.Fatal(err)
	}
	return r
}
func cgMean(t *testing.T, a *Tensor[float64]) *Tensor[float64] {
	t.Helper()
	r, err := a.Mean()
	if err != nil {
		t.Fatal(err)
	}
	return r
}
func cgMatMul(t *testing.T, a, b *Tensor[float64]) *Tensor[float64] {
	t.Helper()
	r, err := MatMul(a, b)
	if err != nil {
		t.Fatal(err)
	}
	return r
}
func cgT(t *testing.T, a *Tensor[float64]) *Tensor[float64] {
	t.Helper()
	r, err := a.T()
	if err != nil {
		t.Fatal(err)
	}
	return r
}

func cgGrad(t *testing.T, out *Tensor[float64], ins []*Tensor[float64], seed *Tensor[float64], create bool) []*Tensor[float64] {
	t.Helper()
	opts := GradOpts[float64]{CreateGraph: create}
	if seed != nil {
		opts.Seeds = []*Tensor[float64]{seed}
	}
	gs, err := Grad(out, ins, opts)
	if err != nil {
		t.Fatalf("Grad: %v", err)
	}
	return gs
}

var cgX = []float64{0.7, -1.2, 2.0}

// TestCreateGraphHessianDiag：f=Σx³ 的 Hessian 对角（torch 探针 P1）。
// g1 = 3x²，H_diag = 6x。
func TestCreateGraphHessianDiag(t *testing.T) {
	x := cgLeaf(t, cgX)
	x3 := cgMul(t, cgMul(t, x, x), x)
	y := cgSumAll(t, x3)
	g1 := cgGrad(t, y, []*Tensor[float64]{x}, nil, true)
	cgCheck(t, "g1", g1[0].Data(), []float64{1.4699999999999998, 4.32, 12.0}, 1e-12)
	if g1[0].Impl.GradFn == nil {
		t.Fatal("create_graph: first gradient lost its graph")
	}
	h := cgGrad(t, cgSumAll(t, g1[0]), []*Tensor[float64]{x}, nil, false)
	cgCheck(t, "H_diag", h[0].Data(), []float64{4.199999999999999, -7.199999999999999, 12.0}, 1e-12)
}

// TestCreateGraphHessianDense：f=(W@x).square().sum() 的稠密 Hessian
// （torch 探针 P2，非对角元非零——验证跨分量混洗的二阶正确性）。
func TestCreateGraphHessianDense(t *testing.T) {
	w := cgConst(t, []float64{0.5, -0.3, 0.9, 0.2, 0.8, -0.4}, 2, 3)
	x := cgLeaf(t, cgX)
	wx := cgMatMul(t, w, x)
	y := cgSumAll(t, cgMul(t, wx, wx))
	g1 := cgGrad(t, y, []*Tensor[float64]{x}, nil, true)
	cgCheck(t, "g1", g1[0].Data(), []float64{1.8619999999999997, -4.098000000000001, 5.814}, 1e-12)
	h := cgDenseH(t, g1[0], x)
	cgCheck(t, "H", h, []float64{0.58, 0.02, 0.74, 0.02, 1.46, -1.18, 0.74, -1.18, 1.94}, 1e-12)
}

// cgDenseH computes the full dense Hessian rows via per-component unit seeds
// （torch 探针同构：grad(g, x, e_i) 逐行）。
func cgDenseH(t *testing.T, g1, x *Tensor[float64]) []float64 {
	t.Helper()
	n := len(x.Data())
	sizes := append([]int(nil), g1.Impl.Sizes...)
	out := make([]float64, 0, n*n)
	for i := range n {
		e := make([]float64, n)
		e[i] = 1
		seed := cgConst(t, e, sizes...)
		hi := cgGrad(t, g1, []*Tensor[float64]{x}, seed, false)
		out = append(out, hi[0].Data()...)
	}
	return out
}

// TestCreateGraphSigmoidComposite：f=Σ sigmoid(W@x) 的 Hessian（探针 P3）。
func TestCreateGraphSigmoidComposite(t *testing.T) {
	w := cgConst(t, []float64{0.5, -0.3, 0.9, 0.2, 0.8, -0.4}, 2, 3)
	x := cgLeaf(t, cgX)
	wx := cgMatMul(t, w, x)
	sig, err := wx.Sigmoid()
	if err != nil {
		t.Fatal(err)
	}
	y := cgSumAll(t, sig)
	g1 := cgGrad(t, y, []*Tensor[float64]{x}, nil, true)
	cgCheck(t, "g1", g1[0].Data(), []float64{0.06233797792356403, 0.08947645661730504, 0.007395072259918478}, 1e-12)
	h := cgDenseH(t, g1[0], x)
	cgCheck(t, "H", h, []float64{
		-0.011071749941200753, 0.02363447106658406, -0.033965541239179116,
		0.023634471066584062, 0.05378500176750399, -0.01360351746021974,
		-0.03396554123917912, -0.01360351746021974, -0.03306519154048689}, 1e-12)
}

// TestCreateGraphGradPenalty：WGAN-GP 形态端到端——两层 sigmoid 网（含 bias
// 广播，走 recorded Sum(0) 归约支），grad→(‖g‖−1)²→backward 对 torch
// （探针 P4）。f64。
func TestCreateGraphGradPenalty(t *testing.T) {
	l1w := cgLeaf(t, []float64{0.3, -0.2, 0.5, 0.7, 0.4, -0.6, -0.1, 0.9, 0.2, 0.5, 0.5, -0.5}, 4, 3)
	l1b := cgLeaf(t, []float64{0.1, -0.2, 0.3, 0.0}, 4)
	l2w := cgLeaf(t, []float64{0.4, -0.3, 0.6, 0.2}, 1, 4)
	xs := cgLeaf(t, []float64{0.5, 1.0, -0.5, 1.5, -0.7, 0.3}, 2, 3)

	h1 := cgMatMul(t, xs, cgT(t, l1w))
	h1, err := h1.Add(l1b)
	if err != nil {
		t.Fatal(err)
	}
	h1, err = h1.Sigmoid()
	if err != nil {
		t.Fatal(err)
	}
	out := cgMatMul(t, h1, cgT(t, l2w))
	seed, _ := Ones[float64](2, 1)
	g := cgGrad(t, out, []*Tensor[float64]{xs}, seed, true)
	cgCheck(t, "g", g[0].Data(), []float64{
		-0.006210757311421278, 0.07838195082288513, 0.09064452281385113,
		-0.015023902563024473, 0.10809418379147434, 0.08955518490024783}, 1e-12)

	s := cgSumDims(t, cgMul(t, g[0], g[0]), 1)
	one, _ := Ones[float64](2)
	rt, err := s.Sqrt()
	if err != nil {
		t.Fatal(err)
	}
	dm, err := rt.Sub(one)
	if err != nil {
		t.Fatal(err)
	}
	pen := cgMean(t, cgMul(t, dm, dm))
	if v, err := pen.Item(); err != nil || math.Abs(v-0.7559953804965762) > 1e-12 {
		t.Fatalf("pen = %v, want 0.7559953804965762", v)
	}
	gs := cgGrad(t, pen, []*Tensor[float64]{xs, l1w, l1b, l2w}, nil, false)
	cgCheck(t, "pen_dx", gs[0].Data(), []float64{
		-0.0013034716725996039, 0.03451393121201638, 0.003835234221036218,
		0.004524909304337567, -0.0190010688823551, -0.003421331687747445}, 1e-12)
	sum := func(x *Tensor[float64]) float64 {
		var acc float64
		for _, v := range x.Data() {
			acc += v
		}
		return acc
	}
	if d := math.Abs(sum(gs[1]) - (-0.43400531297661726)); d > 1e-12 {
		t.Fatalf("l1w_grad_sum = %v", sum(gs[1]))
	}
	if d := math.Abs(sum(gs[2]) - 0.02270236276252837); d > 1e-12 {
		t.Fatalf("l1b_grad_sum = %v", sum(gs[2]))
	}
	if d := math.Abs(sum(gs[3]) - (-0.2863754354115917)); d > 1e-12 {
		t.Fatalf("l2w_grad_sum = %v", sum(gs[3]))
	}
}

// TestCreateGraphMAML：一步内循环（参数在 inner loss 反向中被微分）对 torch
// （探针 P5）：inner=Σ(w·x)²，g1=2w·x²，outer=Σ g1·w，d_outer/dw=[2,−4.8]。
func TestCreateGraphMAML(t *testing.T) {
	w := cgLeaf(t, []float64{0.5, -0.3})
	xd := cgConst(t, []float64{1.0, 2.0})
	wx := cgMul(t, w, xd)
	inner := cgSumAll(t, cgMul(t, wx, wx))
	g1 := cgGrad(t, inner, []*Tensor[float64]{w}, nil, true)
	cgCheck(t, "g1", g1[0].Data(), []float64{1.0, -2.4}, 1e-12)
	outer := cgSumAll(t, cgMul(t, g1[0], w))
	if v, err := outer.Item(); err != nil || math.Abs(v-1.22) > 1e-12 {
		t.Fatalf("outer = %v, want 1.22", v)
	}
	go2 := cgGrad(t, outer, []*Tensor[float64]{w}, nil, false)
	cgCheck(t, "d_outer_dw", go2[0].Data(), []float64{2.0, -4.8}, 1e-12)
}

// TestCreateGraphDoubleBackwardPerOp：子集算子逐个 double-backward 钉值
// （探针 P7；log/sqrt/rsqrt/recip 用正域 x=|X|+0.5=[1.2,1.7,2.5]；relu/
// leaky 走 maskGrad Custom——torch 探针 double backward = 零）。
func TestCreateGraphDoubleBackwardPerOp(t *testing.T) {
	type tc struct {
		name string
		x    []float64
		fn   func(*Tensor[float64]) (*Tensor[float64], error)
		want []float64
	}
	cases := []tc{
		{"exp", cgX, func(x *Tensor[float64]) (*Tensor[float64], error) {
			e, err := x.Exp()
			if err != nil {
				return nil, err
			}
			return e.Sum()
		},
			[]float64{2.0137527074704766, 0.30119421191220214, 7.38905609893065}},
		{"log", []float64{1.2, 1.7, 2.5}, func(x *Tensor[float64]) (*Tensor[float64], error) {
			e, err := x.Log()
			if err != nil {
				return nil, err
			}
			return e.Sum()
		},
			[]float64{-0.6944444444444445, -0.34602076124567477, -0.16}},
		{"sqrt", []float64{1.2, 1.7, 2.5}, func(x *Tensor[float64]) (*Tensor[float64], error) {
			e, err := x.Sqrt()
			if err != nil {
				return nil, err
			}
			return e.Sum()
		},
			[]float64{-0.19018144357818273, -0.11278896894814272, -0.06324555320336758}},
		{"rsqrt", []float64{1.2, 1.7, 2.5}, func(x *Tensor[float64]) (*Tensor[float64], error) {
			e, err := x.Rsqrt()
			if err != nil {
				return nil, err
			}
			return e.Sum()
		},
			[]float64{0.47545360894545674, 0.1990393569673106, 0.07589466384404113}},
		{"recip", []float64{1.2, 1.7, 2.5}, func(x *Tensor[float64]) (*Tensor[float64], error) {
			e, err := x.Reciprocal()
			if err != nil {
				return nil, err
			}
			return e.Sum()
		},
			[]float64{1.1574074074074077, 0.40708324852432326, 0.12800000000000003}},
		{"abs", cgX, func(x *Tensor[float64]) (*Tensor[float64], error) {
			e, err := x.Abs()
			if err != nil {
				return nil, err
			}
			return e.Sum()
		},
			[]float64{0, 0, 0}},
		{"relu", cgX, func(x *Tensor[float64]) (*Tensor[float64], error) {
			e, err := x.Relu()
			if err != nil {
				return nil, err
			}
			return e.Sum()
		},
			[]float64{0, 0, 0}},
		{"leaky", cgX, func(x *Tensor[float64]) (*Tensor[float64], error) {
			e, err := x.LeakyRelu(0.2)
			if err != nil {
				return nil, err
			}
			return e.Sum()
		},
			[]float64{0, 0, 0}},
		{"silu", cgX, func(x *Tensor[float64]) (*Tensor[float64], error) {
			e, err := x.SiLU()
			if err != nil {
				return nil, err
			}
			return e.Sum()
		},
			[]float64{0.3912205946779789, 0.24114312250874181, 0.05006216869470701}},
		{"softplus", cgX, func(x *Tensor[float64]) (*Tensor[float64], error) {
			e, err := x.Softplus()
			if err != nil {
				return nil, err
			}
			return e.Sum()
		},
			[]float64{0.22171287329310904, 0.1778944406468057, 0.10499358540350662}},
		{"gelu", cgX, func(x *Tensor[float64]) (*Tensor[float64], error) {
			e, err := x.GELU()
			if err != nil {
				return nil, err
			}
			return e.Sum()
		},
			[]float64{0.47150343938380956, 0.10874419079059927, -0.10798193302637613}},
		{"square", cgX, func(x *Tensor[float64]) (*Tensor[float64], error) {
			e, err := x.Square()
			if err != nil {
				return nil, err
			}
			return e.Sum()
		},
			[]float64{2, 2, 2}},
		{"sigmoid", cgX, func(x *Tensor[float64]) (*Tensor[float64], error) {
			e, err := x.Sigmoid()
			if err != nil {
				return nil, err
			}
			return e.Sum()
		},
			[]float64{-0.07457878844034183, 0.0955381323207247, -0.07996250105615312}},
		{"tanh", cgX, func(x *Tensor[float64]) (*Tensor[float64], error) {
			e, err := x.Tanh()
			if err != nil {
				return nil, err
			}
			return e.Sum()
		},
			[]float64{-0.7672323100919166, 0.5085626501382733, -0.13621868742711296}},
		{"sin", cgX, func(x *Tensor[float64]) (*Tensor[float64], error) {
			e, err := x.Sin()
			if err != nil {
				return nil, err
			}
			return e.Sum()
		},
			[]float64{-0.644217687237691, 0.9320390859672263, -0.9092974268256817}},
		{"cos", cgX, func(x *Tensor[float64]) (*Tensor[float64], error) {
			e, err := x.Cos()
			if err != nil {
				return nil, err
			}
			return e.Sum()
		},
			[]float64{-0.7648421872844885, -0.3623577544766736, 0.4161468365471424}},
		{"mulS", cgX, func(x *Tensor[float64]) (*Tensor[float64], error) {
			m, err := x.MulS(1.5)
			if err != nil {
				return nil, err
			}
			sq, err := m.Square()
			if err != nil {
				return nil, err
			}
			return sq.Sum()
		}, []float64{4.5, 4.5, 4.5}},
		// 二阶子集扩展（R-next 首期；钉值 torch 2.12.1 探针 probe1/probe5）：
		{"clamp", cgX, func(x *Tensor[float64]) (*Tensor[float64], error) {
			c, err := x.Clamp(-1.0, 1.5)
			if err != nil {
				return nil, err
			}
			return c.Sum()
		},
			[]float64{0, 0, 0}},
		{"clampMin", cgX, func(x *Tensor[float64]) (*Tensor[float64], error) {
			c, err := x.ClampMin(-1.0)
			if err != nil {
				return nil, err
			}
			return c.Sum()
		},
			[]float64{0, 0, 0}},
		{"clampMax", cgX, func(x *Tensor[float64]) (*Tensor[float64], error) {
			c, err := x.ClampMax(1.5)
			if err != nil {
				return nil, err
			}
			return c.Sum()
		},
			[]float64{0, 0, 0}},
		{"elu", cgX, func(x *Tensor[float64]) (*Tensor[float64], error) {
			e, err := x.ELU(1.5)
			if err != nil {
				return nil, err
			}
			return e.Sum()
		},
			[]float64{0, 0.4517913178683032, 0}},
		{"eluA1", cgX, func(x *Tensor[float64]) (*Tensor[float64], error) {
			e, err := x.ELU(1.0)
			if err != nil {
				return nil, err
			}
			return e.Sum()
		},
			[]float64{0, 0.30119421191220214, 0}},
		{"selu", cgX, func(x *Tensor[float64]) (*Tensor[float64], error) {
			e, err := x.Selu()
			if err != nil {
				return nil, err
			}
			return e.Sum()
		},
			[]float64{0, 0.5295293454298876, 0}},
		{"hardswish", cgX, func(x *Tensor[float64]) (*Tensor[float64], error) {
			e, err := x.Hardswish()
			if err != nil {
				return nil, err
			}
			return e.Sum()
		},
			[]float64{1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0}},
		{"mish", cgX, func(x *Tensor[float64]) (*Tensor[float64], error) {
			e, err := x.Mish()
			if err != nil {
				return nil, err
			}
			return e.Sum()
		},
			[]float64{0.3539764156171277, 0.2638560171683234, -0.05772466740829399}},
		{"powS", cgX, func(x *Tensor[float64]) (*Tensor[float64], error) {
			e, err := x.PowS(3.0)
			if err != nil {
				return nil, err
			}
			return e.Sum()
		},
			[]float64{4.2, -7.2, 12.0}},
	}
	for _, c := range cases {
		t.Run(c.name, func(t *testing.T) {
			x := cgLeaf(t, c.x)
			y, err := c.fn(x)
			if err != nil {
				t.Fatal(err)
			}
			g1 := cgGrad(t, y, []*Tensor[float64]{x}, nil, true)
			h := cgGrad(t, cgSumAll(t, g1[0]), []*Tensor[float64]{x}, nil, false)
			cgCheck(t, "d2", h[0].Data(), c.want, 1e-12)
		})
	}
}

// TestCreateGraphActBoundaries：二阶出域/边界钉值（torch 探针 probe5）——
// hardswish 带内二阶 ⅓ 严格开区间 (−3,3)（一阶边界 x=±3 归带，二阶 ±3 → 0）；
// elu/selu 二阶负支严格 x<0（x=0 → 0，与一阶 x=0 归负支不同）。
func TestCreateGraphActBoundaries(t *testing.T) {
	x := cgLeaf(t, []float64{0, 3, -3, 3.1, -3.1})
	h, err := x.Hardswish()
	if err != nil {
		t.Fatal(err)
	}
	y, err := h.Sum()
	if err != nil {
		t.Fatal(err)
	}
	g1 := cgGrad(t, y, []*Tensor[float64]{x}, nil, true)
	d2 := cgGrad(t, cgSumAll(t, g1[0]), []*Tensor[float64]{x}, nil, false)
	cgCheck(t, "hardswish d2", d2[0].Data(),
		[]float64{1.0 / 3.0, 0, 0, 0, 0}, 1e-12)

	xe := cgLeaf(t, []float64{0, 0.5})
	for _, tc := range []struct {
		name string
		fn   func(*Tensor[float64]) (*Tensor[float64], error)
	}{
		{"elu", func(x *Tensor[float64]) (*Tensor[float64], error) { return x.ELU(1.5) }},
		{"selu", func(x *Tensor[float64]) (*Tensor[float64], error) { return x.Selu() }},
	} {
		t.Run(tc.name, func(t *testing.T) {
			a, err := tc.fn(xe)
			if err != nil {
				t.Fatal(err)
			}
			ys, err := a.Sum()
			if err != nil {
				t.Fatal(err)
			}
			g1 := cgGrad(t, ys, []*Tensor[float64]{xe}, nil, true)
			d2 := cgGrad(t, cgSumAll(t, g1[0]), []*Tensor[float64]{xe}, nil, false)
			cgCheck(t, tc.name+" d2", d2[0].Data(), []float64{0, 0}, 1e-12)
		})
	}
}

// TestCreateGraphPowTwoVar：双变量 pow 二阶（torch 探针 probe5 powT/powxx/
// pow(−2,3)）：d²/da = b(b−1)a^(b−2)，混合 = a^(b−1)(1+b·ln a)，
// d²/db = a^b·ln²a；负底数整数指数对 base 梯度正常（12）、对 exponent NaN
// （ln(−2)），与 torch 逐位同构。
func TestCreateGraphPowTwoVar(t *testing.T) {
	xa := cgLeaf(t, []float64{2.0, 3.0})
	bb := cgLeaf(t, []float64{2.0, 3.0})
	p, err := xa.Pow(bb)
	if err != nil {
		t.Fatal(err)
	}
	ys, err := p.Sum()
	if err != nil {
		t.Fatal(err)
	}
	g1 := cgGrad(t, ys, []*Tensor[float64]{xa, bb}, nil, true)
	ha := cgGrad(t, cgSumAll(t, g1[0]), []*Tensor[float64]{xa, bb}, nil, false)
	cgCheck(t, "d2/da", ha[0].Data(), []float64{2.0, 18.0}, 1e-12)
	cgCheck(t, "mixed a", ha[1].Data(), []float64{4.772588722239782, 38.66253179403896}, 1e-12)
	hb := cgGrad(t, cgSumAll(t, g1[1]), []*Tensor[float64]{xa, bb}, nil, false)
	cgCheck(t, "mixed b", hb[0].Data(), []float64{4.772588722239782, 38.66253179403897}, 1e-12)
	cgCheck(t, "d2/db", hb[1].Data(), []float64{1.9218120556728056, 32.58762194193972}, 1e-12)

	// 单 leaf b=x（pow(x,x)）。
	xs := cgLeaf(t, []float64{1.5, 2.5})
	pp, err := xs.Pow(xs)
	if err != nil {
		t.Fatal(err)
	}
	ys2, err := pp.Sum()
	if err != nil {
		t.Fatal(err)
	}
	g2 := cgGrad(t, ys2, []*Tensor[float64]{xs}, nil, true)
	d2 := cgGrad(t, cgSumAll(t, g2[0]), []*Tensor[float64]{xs}, nil, false)
	cgCheck(t, "powxx d2", d2[0].Data(), []float64{4.85366178834622, 40.24166485638746}, 1e-12)

	// 负底数：base 梯度 12，exponent 梯度 NaN（torch pow(−2,3) 探针）。
	n := cgLeaf(t, []float64{-2.0})
	e := cgLeaf(t, []float64{3.0})
	np, err := n.Pow(e)
	if err != nil {
		t.Fatal(err)
	}
	g3 := cgGrad(t, np, []*Tensor[float64]{n, e}, nil, false)
	cgCheck(t, "pow(-2,3) d base", g3[0].Data(), []float64{12.0}, 1e-12)
	if !math.IsNaN(g3[1].Data()[0]) {
		t.Fatalf("pow(-2,3) d exponent = %v, want NaN", g3[1].Data()[0])
	}
}

// TestCreateGraphWhereThreeBranch：where 三分支二阶（torch 探针 probe3）：
// f = where(c, x², y²)，g1 = [2x·mask, 2y·(1−mask)]，二阶只经分支公式链
// 流动（掩码因子常数）：d²/dx = [2,0,2]、d²/dy = [0,2,0]。
func TestCreateGraphWhereThreeBranch(t *testing.T) {
	x := cgLeaf(t, cgX)
	y := cgLeaf(t, []float64{1.5, -0.5, 3.0})
	cond, err := x.GtS(0)
	if err != nil {
		t.Fatal(err)
	}
	x2, err := x.Square()
	if err != nil {
		t.Fatal(err)
	}
	y2, err := y.Square()
	if err != nil {
		t.Fatal(err)
	}
	w, err := Where(cond, x2, y2)
	if err != nil {
		t.Fatal(err)
	}
	ys, err := w.Sum()
	if err != nil {
		t.Fatal(err)
	}
	g1 := cgGrad(t, ys, []*Tensor[float64]{x, y}, nil, true)
	cgCheck(t, "g1 x", g1[0].Data(), []float64{1.4, 0, 4.0}, 1e-12)
	cgCheck(t, "g1 y", g1[1].Data(), []float64{0, -1.0, 0}, 1e-12)
	hx := cgGrad(t, cgSumAll(t, g1[0]), []*Tensor[float64]{x, y}, nil, false)
	cgCheck(t, "d2/dx", hx[0].Data(), []float64{2, 0, 2}, 1e-12)
	hy := cgGrad(t, cgSumAll(t, g1[1]), []*Tensor[float64]{x, y}, nil, false)
	cgCheck(t, "d2/dy", hy[1].Data(), []float64{0, 2, 0}, 1e-12)
}

// TestCreateGraphClampUpstream：clamp 二阶的掩码路由只经 grad 链（torch 探针
// probe6：clamp(x·y) 二阶对 y = 掩码 [1,0,0]）；对 x 的掩码槽零贡献
// （torch allow_unused 下为 None，got 为零张量——掩码槽语义一致的形态差）。
func TestCreateGraphClampUpstream(t *testing.T) {
	x := cgLeaf(t, cgX)
	y := cgLeaf(t, []float64{1.0, 2.0, 3.0})
	xy, err := x.Mul(y)
	if err != nil {
		t.Fatal(err)
	}
	c, err := xy.Clamp(-2.0, 2.0)
	if err != nil {
		t.Fatal(err)
	}
	ys, err := c.Sum()
	if err != nil {
		t.Fatal(err)
	}
	g1 := cgGrad(t, ys, []*Tensor[float64]{x}, nil, true)
	cgCheck(t, "g1", g1[0].Data(), []float64{1.0, 0, 0}, 1e-12)
	hy := cgGrad(t, cgSumAll(t, g1[0]), []*Tensor[float64]{y}, nil, false)
	cgCheck(t, "d2/dy", hy[0].Data(), []float64{1.0, 0, 0}, 1e-12)
}

// TestGradUnusedPolicy：GradOpts AllowUnused / MaterializeGrads（torch 探针
// probe4b：默认报错、allow_unused → None、materialize_grads → 零张量且不
// 报错、materialize 优先于 allow_unused）。
func TestGradUnusedPolicy(t *testing.T) {
	x := cgLeaf(t, []float64{1.5, 3.0})
	w := cgLeaf(t, []float64{1.0, 2.0})
	f, err := x.MulS(2.0)
	if err != nil {
		t.Fatal(err)
	}
	ys, err := f.Sum()
	if err != nil {
		t.Fatal(err)
	}
	_, err = Grad(ys, []*Tensor[float64]{x, w})
	if !errors.Is(err, ErrUnusedInput) {
		t.Fatalf("default: want ErrUnusedInput, got %v", err)
	}
	g, err := Grad(ys, []*Tensor[float64]{x, w}, GradOpts[float64]{AllowUnused: true})
	if err != nil {
		t.Fatal(err)
	}
	if g[0] == nil || g[1] != nil {
		t.Fatalf("allow_unused: got [%v, %v], want [grad, nil]", g[0] != nil, g[1] != nil)
	}
	cgCheck(t, "allow_unused grad", g[0].Data(), []float64{2, 2}, 1e-12)
	g, err = Grad(ys, []*Tensor[float64]{x, w}, GradOpts[float64]{MaterializeGrads: true})
	if err != nil {
		t.Fatalf("materialize alone must not error, got %v", err)
	}
	cgCheck(t, "materialize grad", g[0].Data(), []float64{2, 2}, 1e-12)
	cgCheck(t, "materialize unused", g[1].Data(), []float64{0, 0}, 1e-12)
}

// TestGradMany：多输出 Grad（torch 探针 probe4b/c）：逐输出梯度累加
// （[5,7] = 3 + 2a² 的 2a 贡献）、seed 加权（[16,26] = 2·3 + 5·2a）、
// seed 数/形状不符报错（torch "Mismatch in shape"，标量 seed 不广播）。
func TestGradMany(t *testing.T) {
	a := cgLeaf(t, []float64{1.0, 2.0})
	o1, err := a.MulS(3.0)
	if err != nil {
		t.Fatal(err)
	}
	o1s, err := o1.Sum()
	if err != nil {
		t.Fatal(err)
	}
	o2, err := a.Square()
	if err != nil {
		t.Fatal(err)
	}
	o2s, err := o2.Sum()
	if err != nil {
		t.Fatal(err)
	}
	g, err := GradMany([]*Tensor[float64]{o1s, o2s}, []*Tensor[float64]{a})
	if err != nil {
		t.Fatal(err)
	}
	cgCheck(t, "multi-out", g[0].Data(), []float64{5, 7}, 1e-12)

	s1, err := Ones[float64]()
	if err != nil {
		t.Fatal(err)
	}
	s1w, err := s1.MulS(2.0)
	if err != nil {
		t.Fatal(err)
	}
	s2, err := Ones[float64]()
	if err != nil {
		t.Fatal(err)
	}
	s2w, err := s2.MulS(5.0)
	if err != nil {
		t.Fatal(err)
	}
	g, err = GradMany([]*Tensor[float64]{o1s, o2s}, []*Tensor[float64]{a},
		GradOpts[float64]{Seeds: []*Tensor[float64]{s1w, s2w}})
	if err != nil {
		t.Fatal(err)
	}
	cgCheck(t, "multi-out seeds", g[0].Data(), []float64{16, 26}, 1e-12)

	if _, err := GradMany([]*Tensor[float64]{o1s}, []*Tensor[float64]{a},
		GradOpts[float64]{Seeds: []*Tensor[float64]{s1w, s2w}}); err == nil {
		t.Fatal("seed count mismatch must error")
	}
	if _, err := GradMany([]*Tensor[float64]{o1}, []*Tensor[float64]{a}); err == nil {
		t.Fatal("non-scalar out without seed must error")
	}
	// 未使用输入走同一 AllowUnused/MaterializeGrads 策略。
	unused := cgLeaf(t, []float64{9.0, 9.0})
	g, err = GradMany([]*Tensor[float64]{o1s}, []*Tensor[float64]{a, unused})
	if !errors.Is(err, ErrUnusedInput) {
		t.Fatalf("multi-out default unused: want ErrUnusedInput, got %v", err)
	}
	g, err = GradMany([]*Tensor[float64]{o1s}, []*Tensor[float64]{a, unused},
		GradOpts[float64]{MaterializeGrads: true})
	if err != nil {
		t.Fatal(err)
	}
	cgCheck(t, "multi-out materialized", g[1].Data(), []float64{0, 0}, 1e-12)

	// 二阶：多输出累积梯度保留图（recorded Add）——d²/da = d(3+2a)/da = 2。
	g, err = GradMany([]*Tensor[float64]{o1s, o2s}, []*Tensor[float64]{a},
		GradOpts[float64]{CreateGraph: true})
	if err != nil {
		t.Fatal(err)
	}
	d2 := cgGrad(t, cgSumAll(t, g[0]), []*Tensor[float64]{a}, nil, false)
	cgCheck(t, "multi-out d2", d2[0].Data(), []float64{2, 2}, 1e-12)
}

// TestCreateGraphConstGradErrors：首梯度为常数（无 grad_fn）时的二阶
// backward 与 torch 同样干净报错（探针 P7：neg/mulS/divS/addS/mean/max/min
// 在 torch 报 "does not require grad"）。
func TestCreateGraphConstGradErrors(t *testing.T) {
	forms := map[string]func(*Tensor[float64]) (*Tensor[float64], error){
		"addS": func(x *Tensor[float64]) (*Tensor[float64], error) {
			a, err := x.AddS(0.5)
			if err != nil {
				return nil, err
			}
			return a.Sum()
		},
		"neg": func(x *Tensor[float64]) (*Tensor[float64], error) {
			n, err := x.Neg()
			if err != nil {
				return nil, err
			}
			return n.Sum()
		},
		"mulS": func(x *Tensor[float64]) (*Tensor[float64], error) {
			m, err := x.MulS(1.5)
			if err != nil {
				return nil, err
			}
			return m.Sum()
		},
		"divS": func(x *Tensor[float64]) (*Tensor[float64], error) {
			d, err := x.DivS(1.5)
			if err != nil {
				return nil, err
			}
			return d.Sum()
		},
		"mean": func(x *Tensor[float64]) (*Tensor[float64], error) { return x.Mean() },
		"max":  func(x *Tensor[float64]) (*Tensor[float64], error) { return x.Max() },
		"min":  func(x *Tensor[float64]) (*Tensor[float64], error) { return x.Min() },
		"sumDim": func(x *Tensor[float64]) (*Tensor[float64], error) {
			s, err := x.Sum(0)
			if err != nil {
				return nil, err
			}
			return s.Sum()
		},
	}
	for name, fn := range forms {
		t.Run(name, func(t *testing.T) {
			x := cgLeaf(t, cgX)
			y, err := fn(x)
			if err != nil {
				t.Fatal(err)
			}
			g1 := cgGrad(t, y, []*Tensor[float64]{x}, nil, true)
			if g1[0].Impl.GradFn != nil {
				t.Fatalf("%s: first gradient should be a constant (no grad_fn), like torch", name)
			}
			ones, _ := Ones[float64](len(cgX))
			opts := GradOpts[float64]{Seeds: []*Tensor[float64]{ones}}
			if _, err := Grad(g1[0], []*Tensor[float64]{x}, opts); !errors.Is(err, ErrNoGradFn) {
				t.Fatalf("%s: want ErrNoGradFn, got %v", name, err)
			}
		})
	}
}

// TestCreateGraphSoftmaxLogSoftmax：加权归约的 softmax/logsoftmax Hessian
// （探针 P9b；逐行块对角）。
func TestCreateGraphSoftmaxLogSoftmax(t *testing.T) {
	wData := []float64{0.5, -0.3, 0.9, 0.2, 0.8, -0.4}
	smW := cgConst(t, wData, 2, 3)
	xs := cgLeaf(t, []float64{0.7, -1.2, 2.0, 0.4, 0.9, -0.3}, 2, 3)
	sm, err := xs.Softmax(1)
	if err != nil {
		t.Fatal(err)
	}
	y := cgSumAll(t, cgMul(t, sm, smW))
	g1 := cgGrad(t, y, []*Tensor[float64]{xs}, nil, true)
	cgCheck(t, "sm g1", g1[0].Data(), []float64{
		-0.05805249186192527, -0.03351334368248588, 0.09156583554441101,
		-0.06987615819794926, 0.19930445205966335, -0.12942829386171403}, 1e-12)
	h := cgDenseH(t, g1[0], xs)
	cgCheck(t, "sm H", h, []float64{
		-0.03395864884853366, 0.008756454522172635, 0.02520219432636105, 0, 0, 0,
		0.008756454522172634, -0.03143295992334241, 0.022676505401169784, 0, 0, 0,
		0.02520219432636105, 0.02267650540116979, -0.04787869972753082, 0, 0, 0,
		0, 0, 0, -0.025444140813923488, -0.026737661888330322, 0.05218180270225384,
		0, 0, 0, -0.026737661888330336, -0.00964019716526707, 0.0363778590535974,
		0, 0, 0, 0.052181802702253845, 0.03637785905359741, -0.08855966175585123}, 1e-12)

	xs2 := cgLeaf(t, []float64{0.7, -1.2, 2.0, 0.4, 0.9, -0.3}, 2, 3)
	lsm, err := xs2.LogSoftmax(1)
	if err != nil {
		t.Fatal(err)
	}
	y2 := cgSumAll(t, cgMul(t, lsm, smW))
	g2 := cgGrad(t, y2, []*Tensor[float64]{xs2}, nil, true)
	cgCheck(t, "lsm g1", g2[0].Data(), []float64{
		0.2717304936903719, -0.33414195486936366, 0.06241146117899155,
		0.009239581010638206, 0.48548923960457063, -0.4947288206152088}, 1e-12)
	h2 := cgDenseH(t, g2[0], xs2)
	cgCheck(t, "lsm H", h2, []float64{
		-0.1808995358452269, 0.007085061074977493, 0.17381447477024942, 0, 0, 0,
		0.007085061074977493, -0.03308225206727122, 0.025997190992293737, 0, 0, 0,
		0.17381447477024942, 0.025997190992293737, -0.19981166576254306, 0, 0, 0,
		0, 0, 0, -0.13011118990103368, 0.09999367404949148, 0.030117515851542202,
		0, 0, 0, 0.0999936740494915, -0.1496490630545774, 0.049655389005085905,
		0, 0, 0, 0.030117515851542202, 0.049655389005085905, -0.07977290485662811}, 1e-12)
}

// TestCreateGraphMatmulFamily：mm/addmm 的 d2 连通性钉值（探针 P13：
// 线性因子 d2 = 权重回传；f64 逐位）。
func TestCreateGraphMatmulFamily(t *testing.T) {
	a := cgLeaf(t, []float64{0.5, -0.3, 0.9, 0.2, 0.8, -0.4}, 2, 3)
	b := cgLeaf(t, []float64{0.7, -0.1, 0.3, 0.6, 0.2, -0.5}, 3, 2)
	mm, err := MM(a, b)
	if err != nil {
		t.Fatal(err)
	}
	mw, err := mm.MulS(0.7)
	if err != nil {
		t.Fatal(err)
	}
	ym, err := mw.Sum()
	if err != nil {
		t.Fatal(err)
	}
	// 解析：gA = 0.7·rowsum(B) 行广播、gB = 0.7·colsum(A) 列广播；
	// d2 = 一阶权重回传（线性因子，torch 探针同构验证）。
	gAB := cgGrad(t, ym, []*Tensor[float64]{a, b}, nil, true)
	cgCheck(t, "mm gA", gAB[0].Data(), []float64{
		0.42, 0.63, -0.21, 0.42, 0.63, -0.21}, 1e-12)
	cgCheck(t, "mm gB", gAB[1].Data(), []float64{
		0.49, 0.49, 0.35, 0.35, 0.35, 0.35}, 1e-12)
	comb, err := cgSumAll(t, gAB[0]).Add(cgSumAll(t, gAB[1]))
	if err != nil {
		t.Fatal(err)
	}
	h := cgGrad(t, comb, []*Tensor[float64]{a, b}, nil, false)
	// d2A 来自 gB 对 A 的依赖（跨向连通），torch 探针：恒 1.4。
	cgCheck(t, "mm d2A", h[0].Data(), []float64{1.4, 1.4, 1.4, 1.4, 1.4, 1.4}, 1e-12)
	cgCheck(t, "mm d2B", h[1].Data(), []float64{1.4, 1.4, 1.4, 1.4, 1.4, 1.4}, 1e-12)

	// addmm 三向一阶 + input/a 的二阶常数路径（探针 P13c）。
	inp := cgLeaf(t, []float64{0.4, -0.3, 0.6, 0.2}, 2, 2)
	y3, err := Addmm(inp, a, b, 1, 1)
	if err != nil {
		t.Fatal(err)
	}
	gi := cgGrad(t, cgSumAll(t, y3), []*Tensor[float64]{inp, a, b}, nil, true)
	cgCheck(t, "addmm gi", gi[0].Data(), []float64{1, 1, 1, 1}, 1e-12)
	cgCheck(t, "addmm gA", gi[1].Data(), []float64{0.6, 0.9, -0.3, 0.6, 0.9, -0.3}, 1e-12)
	cgCheck(t, "addmm gB", gi[2].Data(), []float64{0.7, 0.7, 0.5, 0.5, 0.5, 0.5}, 1e-12)
	// 二次 Grad 与 torch 同样干净报错（探针）：gi 常数 → ErrNoGradFn；
	// gA 的子图不含 a（y 对 a 线性）→ ErrUnusedInput。
	_, hiErr := Grad(cgSumAll(t, gi[0]), []*Tensor[float64]{inp})
	if !errors.Is(hiErr, ErrNoGradFn) {
		t.Fatalf("addmm d2i: want ErrNoGradFn (const grad), got %v", hiErr)
	}
	if _, haErr := Grad(cgSumAll(t, gi[1]), []*Tensor[float64]{a}); !errors.Is(haErr, ErrUnusedInput) {
		t.Fatalf("addmm d2A: want ErrUnusedInput, got %v", haErr)
	}
}

// TestCreateGraphSumToShapeGBranches：广播归约支（(b) size-1 维 Sum+
// Unsqueeze、(c) expand）在 create_graph 下连通且值正确（解析模型）。
func TestCreateGraphSumToShapeGBranches(t *testing.T) {
	// (b): x2 (3,5) + b (3,1)：L=Σ(x2+b)² → g1=10b → h = 200b。
	x2 := cgConst(t, make([]float64, 15), 3, 5)
	b := cgLeaf(t, []float64{1, 2, 3}, 3, 1)
	y, err := x2.Add(b)
	if err != nil {
		t.Fatal(err)
	}
	l := cgSumAll(t, cgMul(t, y, y))
	g1 := cgGrad(t, l, []*Tensor[float64]{b}, nil, true)
	cgCheck(t, "g1", g1[0].Data(), []float64{10, 20, 30}, 1e-12)
	h := cgGrad(t, cgSumAll(t, cgMul(t, g1[0], g1[0])), []*Tensor[float64]{b}, nil, false)
	cgCheck(t, "d2", h[0].Data(), []float64{200, 400, 600}, 1e-12)

	// (c): mean 的标量展开：g1 = 2x/3 连通，h = 4x/3。
	x := cgLeaf(t, cgX)
	y2 := cgMean(t, cgMul(t, x, x))
	g2 := cgGrad(t, y2, []*Tensor[float64]{x}, nil, true)
	cgCheck(t, "g2", g2[0].Data(), []float64{2.0 / 3 * 0.7, 2.0 / 3 * -1.2, 2.0 / 3 * 2.0}, 1e-12)
	h2 := cgGrad(t, cgSumAll(t, cgMul(t, g2[0], x)), []*Tensor[float64]{x}, nil, false)
	cgCheck(t, "h2", h2[0].Data(), []float64{4.0 / 3 * 0.7, 4.0 / 3 * -1.2, 4.0 / 3 * 2.0}, 1e-12)
}

// TestCreateGraphF32F16：f32 钉值（容差 5e-6）；f16 半精度单列（容差 5e-3，
// torch 探针 P10/P11）。
func TestCreateGraphF32F16(t *testing.T) {
	g32 := cgLeafF32(t, cgX)
	sig32, err := g32.Sigmoid()
	if err != nil {
		t.Fatal(err)
	}
	y, err := sig32.Sum()
	if err != nil {
		t.Fatal(err)
	}
	g1 := cgGrad32(t, y, []*Tensor[float32]{g32}, true)
	s1, err := g1[0].Sum()
	if err != nil {
		t.Fatal(err)
	}
	h := cgGrad32(t, s1, []*Tensor[float32]{g32}, false)
	want := []float64{-0.07457877695560455, 0.09553812444210052, -0.07996252179145813}
	for i := range want {
		if math.Abs(float64(h[0].Data()[i])-want[i]) > 5e-6 {
			t.Fatalf("f32 sigmoid d2[%d] = %v, want %v", i, h[0].Data()[i], want[i])
		}
	}

	// f16：sigmoid d2 半精度对照。
	g16 := cgLeafF16(t, cgX)
	sig16, err := g16.Sigmoid()
	if err != nil {
		t.Fatal(err)
	}
	y16, err := sig16.Sum()
	if err != nil {
		t.Fatal(err)
	}
	g116 := cgGrad16(t, y16, []*Tensor[Float16]{g16}, true)
	s16, err := g116[0].Sum()
	if err != nil {
		t.Fatal(err)
	}
	h16 := cgGrad16(t, s16, []*Tensor[Float16]{g16}, false)
	want16 := []float64{-0.07464599609375, 0.09552001953125, -0.0799560546875}
	for i := range want16 {
		if math.Abs(asFloat64(h16[0].Data()[i])-want16[i]) > 5e-3 {
			t.Fatalf("f16 sigmoid d2[%d] = %v, want %v", i, asFloat64(h16[0].Data()[i]), want16[i])
		}
	}

	// 扩展算子 f32/f16 d2（torch 探针 probe5 f32 / probe7 f16，容差单列）。
	cases32 := []struct {
		name string
		fn   func(*Tensor[float32]) (*Tensor[float32], error)
		want []float64
	}{
		{"elu", func(x *Tensor[float32]) (*Tensor[float32], error) { return x.ELU(1.5) },
			[]float64{0, 0.45179128646850586, 0}},
		{"selu", func(x *Tensor[float32]) (*Tensor[float32], error) { return x.Selu() },
			[]float64{0, 0.5295292735099792, 0}},
		{"hardswish", func(x *Tensor[float32]) (*Tensor[float32], error) { return x.Hardswish() },
			[]float64{0.3333333432674408, 0.3333333432674408, 0.3333333432674408}},
		{"mish", func(x *Tensor[float32]) (*Tensor[float32], error) { return x.Mish() },
			[]float64{0.35397642850875854, 0.2638559937477112, -0.05772464722394943}},
	}
	for _, c := range cases32 {
		t.Run(c.name+"32", func(t *testing.T) {
			x := cgLeafF32(t, cgX)
			y, err := c.fn(x)
			if err != nil {
				t.Fatal(err)
			}
			ys, err := y.Sum()
			if err != nil {
				t.Fatal(err)
			}
			g1 := cgGrad32(t, ys, []*Tensor[float32]{x}, true)
			s1, err := g1[0].Sum()
			if err != nil {
				t.Fatal(err)
			}
			h := cgGrad32(t, s1, []*Tensor[float32]{x}, false)
			for i := range c.want {
				if math.Abs(float64(h[0].Data()[i])-c.want[i]) > 5e-6 {
					t.Fatalf("f32 %s d2[%d] = %v, want %v", c.name, i, h[0].Data()[i], c.want[i])
				}
			}
		})
	}
	cases16 := []struct {
		name string
		fn   func(*Tensor[Float16]) (*Tensor[Float16], error)
		want []float64
	}{
		{"elu", func(x *Tensor[Float16]) (*Tensor[Float16], error) { return x.ELU(F16(1.5)) },
			[]float64{0, 0.45166015625, 0}},
		{"selu", func(x *Tensor[Float16]) (*Tensor[Float16], error) { return x.Selu() },
			[]float64{0, 0.529296875, 0}},
		{"hardswish", func(x *Tensor[Float16]) (*Tensor[Float16], error) { return x.Hardswish() },
			[]float64{0.333251953125, 0.333251953125, 0.333251953125}},
		{"mish", func(x *Tensor[Float16]) (*Tensor[Float16], error) { return x.Mish() },
			[]float64{0.35400390625, 0.263916015625, -0.05767822265625}},
		{"powS", func(x *Tensor[Float16]) (*Tensor[Float16], error) { return x.PowS(F16(3.0)) },
			[]float64{4.203125, -7.203125, 12.0}},
	}
	for _, c := range cases16 {
		t.Run(c.name+"16", func(t *testing.T) {
			x := cgLeafF16(t, cgX)
			y, err := c.fn(x)
			if err != nil {
				t.Fatal(err)
			}
			ys, err := y.Sum()
			if err != nil {
				t.Fatal(err)
			}
			g1 := cgGrad16(t, ys, []*Tensor[Float16]{x}, true)
			s1, err := g1[0].Sum()
			if err != nil {
				t.Fatal(err)
			}
			h := cgGrad16(t, s1, []*Tensor[Float16]{x}, false)
			for i := range c.want {
				if math.Abs(asFloat64(h[0].Data()[i])-c.want[i]) > 5e-3 {
					t.Fatalf("f16 %s d2[%d] = %v, want %v", c.name, i, asFloat64(h[0].Data()[i]), c.want[i])
				}
			}
		})
	}
}

func cgLeafF32(t *testing.T, data []float64) *Tensor[float32] {
	t.Helper()
	d := make([]float32, len(data))
	for i, v := range data {
		d[i] = float32(v)
	}
	x, err := New(d, len(d))
	if err != nil {
		t.Fatal(err)
	}
	if err := x.SetRequiresGrad(true); err != nil {
		t.Fatal(err)
	}
	return x
}

func cgGrad32(t *testing.T, out *Tensor[float32], ins []*Tensor[float32], create bool) []*Tensor[float32] {
	t.Helper()
	gs, err := Grad(out, ins, GradOpts[float32]{CreateGraph: create})
	if err != nil {
		t.Fatal(err)
	}
	return gs
}

func cgLeafF16(t *testing.T, data []float64) *Tensor[Float16] {
	t.Helper()
	d := make([]Float16, len(data))
	for i, v := range data {
		d[i] = F16(float32(v))
	}
	x, err := New(d, len(d))
	if err != nil {
		t.Fatal(err)
	}
	if err := x.SetRequiresGrad(true); err != nil {
		t.Fatal(err)
	}
	return x
}

func cgGrad16(t *testing.T, out *Tensor[Float16], ins []*Tensor[Float16], create bool) []*Tensor[Float16] {
	t.Helper()
	gs, err := Grad(out, ins, GradOpts[Float16]{CreateGraph: create})
	if err != nil {
		t.Fatal(err)
	}
	return gs
}

// TestCreateGraphZeroGradRetain：create_graph 后的组合语义——.grad 保留图、
// ZeroGrad 复位、普通 backward 不断图、三阶 d(Σg²)/dx = 36x³（解析，torch
// P12 语义：zero_grad(set_to_none) 后重新 accumulate）。
func TestCreateGraphZeroGradRetain(t *testing.T) {
	x := cgLeaf(t, cgX)
	x3 := cgMul(t, cgMul(t, x, x), x)
	y := cgSumAll(t, x3)
	// backward(create_graph=True)
	saved := IsCreateGraph()
	SetCreateGraph(true)
	if err := y.Backward(nil); err != nil {
		t.Fatal(err)
	}
	SetCreateGraph(saved)
	g := x.Grad()
	cgCheck(t, "grad", g.Data(), []float64{1.4699999999999998, 4.32, 12.0}, 1e-12)
	if g.Impl.GradFn == nil {
		t.Fatal("create_graph backward: .grad must keep its graph")
	}
	// ZeroGrad + 普通 backward：常量梯度（torch set_to_none 后重累计）。
	x.ZeroGrad()
	if err := y.Backward(nil); err != nil {
		t.Fatal(err)
	}
	g = x.Grad()
	cgCheck(t, "plain grad", g.Data(), []float64{1.4699999999999998, 4.32, 12.0}, 1e-12)
	if g.Impl.GradFn != nil {
		t.Fatal("plain backward: .grad must stay detached")
	}
	// 三阶：d(Σ g²)/dx = 36x³（g=3x²）。
	x.ZeroGrad()
	SetCreateGraph(true)
	if err := y.Backward(nil); err != nil {
		t.Fatal(err)
	}
	SetCreateGraph(saved)
	gg := x.Grad()
	gsq := cgSumAll(t, cgMul(t, gg, gg))
	h := cgGrad(t, gsq, []*Tensor[float64]{x}, nil, false)
	cgCheck(t, "third order 36x^3", h[0].Data(), []float64{
		36 * 0.343, 36 * -1.728, 36 * 8}, 1e-12)
}

// TestCreateGraphGradDoesNotTouchGrad：Grad 不落 .grad（torch 语义）。
func TestCreateGraphGradDoesNotTouchGrad(t *testing.T) {
	x := cgLeaf(t, cgX)
	gs := cgGrad(t, cgSumAll(t, cgMul(t, x, x)), []*Tensor[float64]{x}, nil, true)
	cgCheck(t, "g1", gs[0].Data(), []float64{1.4, -2.4, 4.0}, 1e-12)
	if x.Grad() != nil {
		t.Fatal("Grad must not accumulate into .grad (torch semantics)")
	}
}

// TestCreateGraphUnusedInput：图外输入干净报错（torch 探针 P6 消息对齐）。
func TestCreateGraphUnusedInput(t *testing.T) {
	x := cgLeaf(t, cgX)
	z := cgLeaf(t, []float64{1, 1, 1})
	ym, err := x.MulS(2)
	if err != nil {
		t.Fatal(err)
	}
	y, err := ym.Sum()
	if err != nil {
		t.Fatal(err)
	}
	_, err = Grad(y, []*Tensor[float64]{x, z})
	if !errors.Is(err, ErrUnusedInput) {
		t.Fatalf("want ErrUnusedInput, got %v", err)
	}
}

// TestCreateGraphNonSubsetError：白名单外算子（PowS，原始内核 backward）在
// create_graph 引擎运行前干净报错并列出算子名（红线）。
func TestCreateGraphNonSubsetError(t *testing.T) {
	x := cgLeaf(t, cgX)
	p2, err := x.Tanhshrink()
	if err != nil {
		t.Fatal(err)
	}
	ys, err := p2.Sum()
	if err != nil {
		t.Fatal(err)
	}
	saved := IsCreateGraph()
	SetCreateGraph(true)
	err = ys.Backward(nil)
	SetCreateGraph(saved)
	if !errors.Is(err, ErrNotDoubleBackward) {
		t.Fatalf("want ErrNotDoubleBackward, got %v", err)
	}
	if !strings.Contains(err.Error(), "Tanhshrink") {
		t.Fatalf("error must list the op name, got %v", err)
	}
	// 普通路径不受影响。
	if err := ys.Backward(nil); err != nil {
		t.Fatalf("plain backward after failed create_graph run: %v", err)
	}
}

// TestCreateGraphFirstOrderDetached：非 createGraph 路径契约——普通 backward
// 的 .grad 无图。
func TestCreateGraphFirstOrderDetached(t *testing.T) {
	x := cgLeaf(t, cgX)
	e, err := x.Exp()
	if err != nil {
		t.Fatal(err)
	}
	y, err := e.Sum()
	if err != nil {
		t.Fatal(err)
	}
	if err := y.Backward(nil); err != nil {
		t.Fatal(err)
	}
	g := x.Grad()
	cgCheck(t, "first order", g.Data(), []float64{math.Exp(0.7), math.Exp(-1.2), math.Exp(2.0)}, 1e-12)
	if g.Impl.GradFn != nil {
		t.Fatal("plain backward .grad must not carry a graph")
	}
}

// TestCreateGraphPoolGradM：pool 全族二阶白名单收官（探针
// /tmp/opencode/probe_pool_pins.py，torch wrapper 逐值钉值）：backward 对 g
// 线性、与 x 无关——grad 槽导数 = 转置核（spread↔forward 平均、scatter↔
// gather；maxunpool 重复索引累加），d²/dx² = 0（maxunpool 的 x 未使用 →
// nil，torch allow_unused=None 同型）。f16 探针 NA：torch CPU avg_pool3d/
// max_unpool2d 无 Half 内核（f16 1d/2d 池化由 jvp 切线列覆盖线性性）。
type poolGradMPin struct {
	gx []float64
	dg []float64
}

var poolGradMPins = map[string]map[string]poolGradMPin{
	"avgpool2d": {
		"f64": poolGradMPin{
			gx: []float64{
				-0.375, -0.375, -0.25, -0.25, -0.375, -0.375, -0.25, -0.25,
				-0.125, -0.125, 0, 0, -0.125, -0.125, 0, 0,
			},
			dg: []float64{
				0.125, 0.024999999999999974, -0.275, -0.375,
			},
		},
		"f32": poolGradMPin{
			gx: []float64{
				-0.375, -0.375, -0.25, -0.25, -0.375, -0.375, -0.25, -0.25,
				-0.125, -0.125, 0, 0, -0.125, -0.125, 0, 0,
			},
			dg: []float64{
				0.125, 0.02500000037252903, -0.2750000059604645, -0.375,
			},
		},
		"f16": poolGradMPin{
			gx: []float64{
				-0.375, -0.375, -0.25, -0.25, -0.375, -0.375, -0.25, -0.25,
				-0.125, -0.125, 0, 0, -0.125, -0.125, 0, 0,
			},
			dg: []float64{
				0.125, 0.0250091552734375, -0.27490234375, -0.375,
			},
		},
	},
	"maxpool2d": {
		"f64": poolGradMPin{
			gx: []float64{
				0, 0, 0, 0, 0, -1.5, 0, -1,
				0, 0, 0, 0, 0, -0.5, 0, 0,
			},
			dg: []float64{
				0, -0.10000000000000003, -0.4, -0.5,
			},
		},
		"f32": poolGradMPin{
			gx: []float64{
				0, 0, 0, 0, 0, -1.5, 0, -1,
				0, 0, 0, 0, 0, -0.5, 0, 0,
			},
			dg: []float64{
				0, -0.10000000149011612, -0.4000000059604645, -0.5,
			},
		},
		"f16": poolGradMPin{
			gx: []float64{
				0, 0, 0, 0, 0, -1.5, 0, -1,
				0, 0, 0, 0, 0, -0.5, 0, 0,
			},
			dg: []float64{
				0, -0.0999755859375, -0.39990234375, -0.5,
			},
		},
	},
	"adaptiveavgpool2d": {
		"f64": poolGradMPin{
			gx: []float64{
				-0.375, -0.625, -0.375, -0.125, -0.375, -0.625, -0.375, -0.125,
				0, 0.125, 0.375, 0.25, 0, 0.125, 0.375, 0.25,
			},
			dg: []float64{
				0.125, 0.07499999999999998, 0.024999999999999974, -0.275, -0.32500000000000007, -0.375,
			},
		},
		"f32": poolGradMPin{
			gx: []float64{
				-0.375, -0.625, -0.375, -0.125, -0.375, -0.625, -0.375, -0.125,
				0, 0.125, 0.375, 0.25, 0, 0.125, 0.375, 0.25,
			},
			dg: []float64{
				0.125, 0.07500000298023224, 0.02500000037252903, -0.2750000059604645, -0.32499998807907104, -0.375,
			},
		},
		"f16": poolGradMPin{
			gx: []float64{
				-0.375, -0.625, -0.375, -0.125, -0.375, -0.625, -0.375, -0.125,
				0, 0.125, 0.375, 0.25, 0, 0.125, 0.375, 0.25,
			},
			dg: []float64{
				0.125, 0.07501220703125, 0.0250091552734375, -0.27490234375, -0.324951171875, -0.375,
			},
		},
	},
	"adaptivemaxpool2d": {
		"f64": poolGradMPin{
			gx: []float64{
				0, 0, 0, 0, 0, -1.5, -1, -0.5,
				0, 0, 0, 0, 0, 0, 0.5, 1,
			},
			dg: []float64{
				0, -0.050000000000000044, -0.10000000000000003, -0.4, -0.45000000000000007, -0.5,
			},
		},
		"f32": poolGradMPin{
			gx: []float64{
				0, 0, 0, 0, 0, -1.5, -1, -0.5,
				0, 0, 0, 0, 0, 0, 0.5, 1,
			},
			dg: []float64{
				0, -0.05000000074505806, -0.10000000149011612, -0.4000000059604645, -0.44999998807907104, -0.5,
			},
		},
		"f16": poolGradMPin{
			gx: []float64{
				0, 0, 0, 0, 0, -1.5, -1, -0.5,
				0, 0, 0, 0, 0, 0, 0.5, 1,
			},
			dg: []float64{
				0, -0.04998779296875, -0.0999755859375, -0.39990234375, -0.449951171875, -0.5,
			},
		},
	},
	"avgpool1d": {
		"f64": poolGradMPin{
			gx: []float64{
				-0.75, -0.75, -0.5, -0.5,
			},
			dg: []float64{
				0.225, 0.12499999999999999,
			},
		},
		"f32": poolGradMPin{
			gx: []float64{
				-0.75, -0.75, -0.5, -0.5,
			},
			dg: []float64{
				0.22499999403953552, 0.125,
			},
		},
		"f16": poolGradMPin{
			gx: []float64{
				-0.75, -0.75, -0.5, -0.5,
			},
			dg: []float64{
				0.2249755859375, 0.125,
			},
		},
	},
	"maxpool1d": {
		"f64": poolGradMPin{
			gx: []float64{
				0, -1.5, 0, -1,
			},
			dg: []float64{
				0.2, 0.09999999999999998,
			},
		},
		"f32": poolGradMPin{
			gx: []float64{
				0, -1.5, 0, -1,
			},
			dg: []float64{
				0.20000000298023224, 0.10000000149011612,
			},
		},
		"f16": poolGradMPin{
			gx: []float64{
				0, -1.5, 0, -1,
			},
			dg: []float64{
				0.199951171875, 0.0999755859375,
			},
		},
	},
	"adaptiveavgpool1d": {
		"f64": poolGradMPin{
			gx: []float64{
				-0.75, -1.25, -0.75, -0.25,
			},
			dg: []float64{
				0.225, 0.175, 0.12499999999999999,
			},
		},
		"f32": poolGradMPin{
			gx: []float64{
				-0.75, -1.25, -0.75, -0.25,
			},
			dg: []float64{
				0.22499999403953552, 0.17500001192092896, 0.125,
			},
		},
		"f16": poolGradMPin{
			gx: []float64{
				-0.75, -1.25, -0.75, -0.25,
			},
			dg: []float64{
				0.2249755859375, 0.175048828125, 0.125,
			},
		},
	},
	"adaptivemaxpool1d": {
		"f64": poolGradMPin{
			gx: []float64{
				0, -1.5, -1, -0.5,
			},
			dg: []float64{
				0.2, 0.15, 0.09999999999999998,
			},
		},
		"f32": poolGradMPin{
			gx: []float64{
				0, -1.5, -1, -0.5,
			},
			dg: []float64{
				0.20000000298023224, 0.15000000596046448, 0.10000000149011612,
			},
		},
		"f16": poolGradMPin{
			gx: []float64{
				0, -1.5, -1, -0.5,
			},
			dg: []float64{
				0.199951171875, 0.1500244140625, 0.0999755859375,
			},
		},
	},
	"avgpool3d": {
		"f64": poolGradMPin{
			gx: []float64{
				-0.1875, -0.1875, -0.1875, -0.1875, -0.1875, -0.1875, -0.1875, -0.1875,
			},
			dg: []float64{
				0.07499999999999998,
			},
		},
		"f32": poolGradMPin{
			gx: []float64{
				-0.1875, -0.1875, -0.1875, -0.1875, -0.1875, -0.1875, -0.1875, -0.1875,
			},
			dg: []float64{
				0.07500000298023224,
			},
		},
		"f16": poolGradMPin{}, // torch: not implemented for Half
	},
	"maxpool3d": {
		"f64": poolGradMPin{
			gx: []float64{
				0, 0, 0, 0, 0, 0, 0, -1.5,
			},
			dg: []float64{
				-0.10000000000000003,
			},
		},
		"f32": poolGradMPin{
			gx: []float64{
				0, 0, 0, 0, 0, 0, 0, -1.5,
			},
			dg: []float64{
				-0.10000000149011612,
			},
		},
		"f16": poolGradMPin{}, // torch: not implemented for Half
	},
	"maxunpool2d": {
		"f64": poolGradMPin{
			gx: []float64{
				-1.5, -0.5, -0.5, 1, 1.5, -1.5, 0, -1,
			},
			dg: []float64{
				0.25, -0.10000000000000003, 0.35, -0.050000000000000044, 0, 0.09999999999999998, 0.04999999999999999, 0,
			},
		},
		"f32": poolGradMPin{
			gx: []float64{
				-1.5, -0.5, -0.5, 1, 1.5, -1.5, 0, -1,
			},
			dg: []float64{
				0.25, -0.10000000149011612, 0.3500000238418579, -0.05000000074505806, 0, 0.10000000149011612, 0.05000000074505806, 0,
			},
		},
		"f16": poolGradMPin{}, // torch: not implemented for Half
	},
}

// poolGradMDtype is the per-dtype runner (f64 bit-exact, f32 5e-7 容差对齐
// 探针；GradM forward 与 raw 路径同核，值差异仅来自 dtype 舍入)。
func poolGradMDtype[T DType](t *testing.T, tolFor func() float64,
	newT func([]float64, []int) *Tensor[T], xvals []float64, shape []int,
	build func(*Tensor[T]) (*Tensor[T], error), want poolGradMPin) {
	t.Helper()
	tol := tolFor()
	x := newT(xvals, shape)
	if err := x.SetRequiresGrad(true); err != nil {
		t.Fatal(err)
	}
	y, err := build(x)
	if err != nil {
		t.Fatal(err)
	}
	g := newT(gPoolSeed(y.Impl.Numel), shapeOfT(y))
	if err := g.SetRequiresGrad(true); err != nil {
		t.Fatal(err)
	}
	gx, err := Grad(y, []*Tensor[T]{x}, GradOpts[T]{Seeds: []*Tensor[T]{g}, CreateGraph: true})
	if err != nil {
		t.Fatalf("first grad: %v", err)
	}
	if gx[0] == nil || gx[0].Impl.GradFn == nil {
		t.Fatal("gradient graph missing (GradM node)")
	}
	checkPoolVals(t, "gx", flatFloats(gx[0]), want.gx, tol)
	s2 := newT(sPoolSeed(x.Impl.Numel), shape)
	second, err := Grad(gx[0], []*Tensor[T]{g, x}, GradOpts[T]{Seeds: []*Tensor[T]{s2}})
	if err != nil {
		t.Fatalf("second grad: %v", err)
	}
	checkPoolVals(t, "dg", flatFloats(second[0]), want.dg, tol)
	var zero T
	for i, v := range second[1].Impl.Data {
		if v != zero {
			t.Fatalf("d2x[%d]=%v want 0", i, v)
		}
	}
}

// gPoolSeed/sPoolSeed reproduce the probe seeds (g[i] = ((i%7)-3)*0.5 on the
// output shape, s2[i] = 0.25-0.05i on the input shape).
func gPoolSeed(n int) []float64 {
	out := make([]float64, n)
	for i := range out {
		out[i] = float64((i%7)-3) * 0.5
	}
	return out
}

func sPoolSeed(n int) []float64 {
	out := make([]float64, n)
	for i := range out {
		out[i] = 0.25 - 0.05*float64(i)
	}
	return out
}

func shapeOfT[T DType](t *Tensor[T]) []int {
	return append([]int(nil), t.Impl.Sizes...)
}

func checkPoolVals(t *testing.T, tag string, got, want []float64, tol float64) {
	t.Helper()
	if len(got) != len(want) {
		t.Fatalf("%s: numel %d want %d", tag, len(got), len(want))
	}
	for i := range got {
		if d := math.Abs(got[i] - want[i]); d > tol {
			t.Fatalf("%s[%d]=%v want %v (d %v > %v)", tag, i, got[i], want[i], d, tol)
		}
	}
}

func TestCreateGraphPoolGradM(t *testing.T) {
	p16 := func(n int) []float64 { return jvpP16[:n] }
	cases := []struct {
		name  string
		shape []int
		build func(*Tensor[float64]) (*Tensor[float64], error)
	}{
		{"avgpool2d", []int{1, 1, 4, 4}, func(x *Tensor[float64]) (*Tensor[float64], error) {
			return x.AvgPool2d([]int{2, 2}, []int{2, 2}, 0, 1, true)
		}},
		{"maxpool2d", []int{1, 1, 4, 4}, func(x *Tensor[float64]) (*Tensor[float64], error) {
			return x.MaxPool2d([]int{2, 2}, []int{2, 2}, 0, 1)
		}},
		{"adaptiveavgpool2d", []int{1, 1, 4, 4}, func(x *Tensor[float64]) (*Tensor[float64], error) {
			return x.AdaptiveAvgPool2d(2, 3)
		}},
		{"adaptivemaxpool2d", []int{1, 1, 4, 4}, func(x *Tensor[float64]) (*Tensor[float64], error) {
			return x.AdaptiveMaxPool2d(2, 3)
		}},
		{"avgpool1d", []int{1, 1, 4}, func(x *Tensor[float64]) (*Tensor[float64], error) {
			return x.AvgPool1d([]int{2}, []int{2}, 0, true, false)
		}},
		{"maxpool1d", []int{1, 1, 4}, func(x *Tensor[float64]) (*Tensor[float64], error) {
			return x.MaxPool1d([]int{2}, []int{2}, 0, 1)
		}},
		{"adaptiveavgpool1d", []int{1, 1, 4}, func(x *Tensor[float64]) (*Tensor[float64], error) {
			return x.AdaptiveAvgPool1d(3)
		}},
		{"adaptivemaxpool1d", []int{1, 1, 4}, func(x *Tensor[float64]) (*Tensor[float64], error) {
			v, _, err := x.AdaptiveMaxPool1dWithIndices(3)
			return v, err
		}},
		{"avgpool3d", []int{1, 1, 2, 2, 2}, func(x *Tensor[float64]) (*Tensor[float64], error) {
			return x.AvgPool3d([]int{2, 2, 2}, []int{2, 2, 2}, 0, 1, true)
		}},
		{"maxpool3d", []int{1, 1, 2, 2, 2}, func(x *Tensor[float64]) (*Tensor[float64], error) {
			return x.MaxPool3d([]int{2, 2, 2}, []int{2, 2, 2}, 0, 1)
		}},
	}
	for _, c := range cases {
		c := c
		t.Run(c.name, func(t *testing.T) {
			pin := poolGradMPins[c.name]
			if pin == nil {
				t.Fatalf("no pin for %s", c.name)
			}
			poolGradMDtype(t, func() float64 { return 1e-12 },
				func(vals []float64, sizes []int) *Tensor[float64] {
					return newF64T(vals, sizes)
				}, p16(product(c.shape)), c.shape, c.build, pin["f64"])
			poolGradMDtype(t, func() float64 { return 5e-7 },
				func(vals []float64, sizes []int) *Tensor[float32] {
					data := make([]float32, len(vals))
					for i, v := range vals {
						data[i] = float32(v)
					}
					tt, err := tensorFrom(data, sizes)
					if err != nil {
						panic(err)
					}
					return tt
				}, p16(product(c.shape)), c.shape, func(x *Tensor[float32]) (*Tensor[float32], error) {
					return poolBuildF32(c.name, x)
				}, pin["f32"])
		})
	}
	// maxunpool2d：input 未使用（torch allow_unused=None）→ x 槽 nil；grad 槽
	// 散射加（重复索引 2 处 s2[1]+s2[2] 探针累加）。kernel(1,1)/out(1,8) 与
	// gotorch 平面语义对齐（torch out spatial quirk 只比前 8 位）。
	t.Run("maxunpool2d", func(t *testing.T) {
		pin := poolGradMPins["maxunpool2d"]
		if pin == nil {
			t.Fatal("no pin for maxunpool2d")
		}
		runPoolUnpool(t, pin["f64"], 1e-12, func(vals []float64, sizes []int) *Tensor[float64] {
			return newF64T(vals, sizes)
		})
		runPoolUnpool(t, pin["f32"], 5e-7, func(vals []float64, sizes []int) *Tensor[float32] {
			data := make([]float32, len(vals))
			for i, v := range vals {
				data[i] = float32(v)
			}
			tt, err := tensorFrom(data, sizes)
			if err != nil {
				panic(err)
			}
			return tt
		})
	})
}

// runPoolUnpool is the maxunpool2d dtype runner (input unused → nil slot,
// grad slot scatter-add with duplicate-index accumulation).
func runPoolUnpool[T DType](t *testing.T, want poolGradMPin, tol float64, newT func([]float64, []int) *Tensor[T]) {
	t.Helper()
	xv := []float64{0.1, 0.4, 0.7, 1.0, 0.2, 0.5, 0.8, 1.1}
	x := newT(xv, []int{1, 1, 1, 8})
	idx, err := tensorFrom([]int64{0, 2, 2, 5, 6, 7, 3, 1}, []int{1, 1, 1, 8})
	if err != nil {
		t.Fatal(err)
	}
	if err := x.SetRequiresGrad(true); err != nil {
		t.Fatal(err)
	}
	y, err := x.MaxUnpool2d(idx, []int{1, 8})
	if err != nil {
		t.Fatal(err)
	}
	g := newT(gPoolSeed(8), []int{1, 1, 1, 8})
	if err := g.SetRequiresGrad(true); err != nil {
		t.Fatal(err)
	}
	gx, err := Grad(y, []*Tensor[T]{x}, GradOpts[T]{Seeds: []*Tensor[T]{g}, CreateGraph: true})
	if err != nil {
		t.Fatal(err)
	}
	if gx[0] == nil || gx[0].Impl.GradFn == nil {
		t.Fatal("unpool gradient graph missing")
	}
	checkPoolVals(t, "gx", flatFloats(gx[0]), want.gx, tol)
	s2 := newT(sPoolSeed(8), []int{1, 1, 1, 8})
	second, err := Grad(gx[0], []*Tensor[T]{g, x}, GradOpts[T]{Seeds: []*Tensor[T]{s2}, AllowUnused: true})
	if err != nil {
		t.Fatal(err)
	}
	checkPoolVals(t, "dg", flatFloats(second[0]), want.dg, tol)
	if second[1] != nil {
		t.Fatal("unpool x slot should be unused (nil)")
	}
}

// poolBuildF32 replays the float64 case table's build on float32 tensors.
func poolBuildF32(name string, x *Tensor[float32]) (*Tensor[float32], error) {
	switch name {
	case "avgpool2d":
		return x.AvgPool2d([]int{2, 2}, []int{2, 2}, 0, 1, true)
	case "maxpool2d":
		return x.MaxPool2d([]int{2, 2}, []int{2, 2}, 0, 1)
	case "adaptiveavgpool2d":
		return x.AdaptiveAvgPool2d(2, 3)
	case "adaptivemaxpool2d":
		return x.AdaptiveMaxPool2d(2, 3)
	case "avgpool1d":
		return x.AvgPool1d([]int{2}, []int{2}, 0, true, false)
	case "maxpool1d":
		return x.MaxPool1d([]int{2}, []int{2}, 0, 1)
	case "adaptiveavgpool1d":
		return x.AdaptiveAvgPool1d(3)
	case "adaptivemaxpool1d":
		return x.AdaptiveMaxPool1d(3)
	case "avgpool3d":
		return x.AvgPool3d([]int{2, 2, 2}, []int{2, 2, 2}, 0, 1, true)
	case "maxpool3d":
		return x.MaxPool3d([]int{2, 2, 2}, []int{2, 2, 2}, 0, 1)
	}
	return nil, fmt.Errorf("unknown pool case %s", name)
}

// newF64T builds a float64 tensor or panics (pin-table helper).
func newF64T(vals []float64, sizes []int) *Tensor[float64] {
	tt, err := New(vals, sizes...)
	if err != nil {
		panic(err)
	}
	return tt
}
