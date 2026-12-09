package optim

// float64 end-to-end pins: a small MLP (an nn.Module[float64] whose registered
// parameters are Linear-like leaves) trained 3 steps with SGD and Adam,
// compared step-by-step against real torch 2.12.1 f64 trajectories
// (wrapper /home/pana/.local/share/gotorch-pylibs/gotorch-py3). Tolerance
// 1e-12 L2 per step. This exercises the T-generic update path directly in
// float64 (no f32 detour): the f32 arm of every existing pin stays untouched.

// Pin provenance (torch 2.12.1+cu130, float64):
//
//	w1 = [[0.1,-0.2],[0.3,0.05],[-0.4,0.25]]; b1 = [0.01,-0.02,0.03]
//	w2 = [[0.15,-0.1,0.2],[-0.3,0.35,-0.05]]; b2 = [0.05,-0.05]
//	x  = [[0.5,-1.25],[2.0,0.75]]; y = [[1.0,-0.5],[0.25,1.5]]
//	forward: x@w1ᵀ+b1 → relu → @w2ᵀ+b2, loss MSE(mean); 3 steps of
//	  SGD(lr=0.1) / Adam(lr=0.05); params flattened in w1,b1,w2,b2 order.
//
// import torch, torch.nn.functional as F
// torch.set_default_dtype(torch.float64)
// def run(mk):
//     ps=[w1.clone().requires_grad_(),b1.clone().requires_grad_(),
//         w2.clone().requires_grad_(),b2.clone().requires_grad_()]
//     opt=mk(ps); steps=[]
//     for _ in range(3):
//         opt.zero_grad()
//         out=F.linear(F.relu(F.linear(x,ps[0],ps[1])),ps[2],ps[3])
//         loss=F.mse_loss(out,y); loss.backward(); opt.step()
//         steps.append([t.detach().flatten().tolist() for t in ps])
//     return steps
// sgd = run(lambda ps: torch.optim.SGD(ps, lr=0.1))
// adam = run(lambda ps: torch.optim.Adam(ps, lr=0.05))

import (
	"math"
	"testing"

	"github.com/aixfoundry/gotorch"
	"github.com/aixfoundry/gotorch/nn"
)

// pinSteps holds the torch f64 trajectory: steps[s][p] = flattened param p
// after training step s+1.
type pinSteps [3][4][]float64

var (
	sgdPins = pinSteps{
		{{0.069503125, -0.22945718750000002, 0.33918203125, 0.08081078125, -0.4, 0.25},
			{0.004153749999999997, -0.008818125, 0.03},
			{0.164867125, -0.08912425, 0.2, -0.3018440625, 0.39045453124999996, -0.05},
			{0.10815000000000001, -0.0014374999999999917}},
		{{0.07617601094533345, -0.24613940236333365, 0.378816555257244, 0.11296409507325064, -0.4, 0.25},
			{0.017499521890666902, 0.001978075792908515, 0.03},
			{0.17860423527876693, -0.07904963804086407, 0.2, -0.30874258366041907, 0.433594875154049, -0.05},
			{0.16066994010729346, 0.038200920933336185}},
		{{0.08310813505606011, -0.2634697126401503, 0.4186993000595344, 0.14629852302914248, -0.4, 0.25},
			{0.03136377011212023, 0.012330718460993045, 0.03},
			{0.19274268846985534, -0.07050759512309808, 0.2, -0.31687610331196114, 0.4787281604464772, -0.05},
			{0.20739449776657093, 0.07059568121199382}},
	}
	adamPins = pinSteps{
		{{0.050000001639512195, -0.24999999830262146, 0.34999999872390486, 0.09999999837719148, -0.4, 0.25},
			{-0.039999991447510534, 0.029999995528478398, 0.03},
			{0.1999999966368752, -0.05000000459738368, 0.2, -0.34999997288596624, 0.3999999987640445, -0.05},
			{0.09999999914015478, -1.0296010155563806e-09}},
		{{0.02699387187032341, -0.29859698099390747, 0.4000431542051417, 0.1499929720292622, -0.4, 0.25},
			{-0.016604076529040404, 0.08006788653269588, 0.03},
			{0.24960603272267012, 1.7671674849784047e-05, 0.2, -0.39505763628042134, 0.45006597417829197, -0.05},
			{0.14976322446042448, 0.04926031661240251}},
		{{0.018798786410871245, -0.34746375907663174, 0.4500775482922741, 0.19990417948639744, -0.4, 0.25},
			{0.019102221847267127, 0.1301999298877599, 0.03},
			{0.29939058592536927, 0.04927318352108545, 0.2, -0.4417775687920403, 0.5002291298731032, -0.05},
			{0.1988734021821659, 0.09715987383207357}},
	}
)

// pinMLP is a two-layer Linear→ReLU→Linear module over pinned f64 leaves
// (Linear-shaped params registered on the generic nn.Module base).
type pinMLP struct {
	nn.Module[float64]
	l1, b1, l2, b2 *gotorch.Tensor[float64]
}

// newPinMLP builds the module with the exact torch init values and returns
// the input batch too.
func newPinMLP(t *testing.T) (*pinMLP, *gotorch.Tensor[float64]) {
	t.Helper()
	newLeaf := func(data []float64, rows, cols int) *gotorch.Tensor[float64] {
		p, err := gotorch.New(data, rows, cols)
		if err != nil {
			t.Fatalf("New: %v", err)
		}
		if err := p.SetRequiresGrad(true); err != nil {
			t.Fatalf("SetRequiresGrad: %v", err)
		}
		return p
	}
	m := &pinMLP{
		l1: newLeaf([]float64{0.1, -0.2, 0.3, 0.05, -0.4, 0.25}, 3, 2),
		b1: newLeaf([]float64{0.01, -0.02, 0.03}, 1, 3),
		l2: newLeaf([]float64{0.15, -0.1, 0.2, -0.3, 0.35, -0.05}, 2, 3),
		b2: newLeaf([]float64{0.05, -0.05}, 1, 2),
	}
	for name, p := range map[string]*gotorch.Tensor[float64]{
		"l1.weight": m.l1, "l1.bias": m.b1, "l2.weight": m.l2, "l2.bias": m.b2,
	} {
		if err := m.RegisterParameter(name, p); err != nil {
			t.Fatal(err)
		}
	}
	x, err := gotorch.New([]float64{0.5, -1.25, 2.0, 0.75}, 2, 2)
	if err != nil {
		t.Fatal(err)
	}
	return m, x
}

// Forward runs x@w1ᵀ+b1 → ReLU → x@w2ᵀ+b2 (F.linear chain).
func (m *pinMLP) Forward(t *testing.T, x *gotorch.Tensor[float64]) *gotorch.Tensor[float64] {
	t.Helper()
	w1t, err := m.l1.T()
	if err != nil {
		t.Fatal(err)
	}
	h, err := gotorch.MatMul(x, w1t)
	if err != nil {
		t.Fatal(err)
	}
	if h, err = h.Add(m.b1); err != nil {
		t.Fatal(err)
	}
	if h, err = h.Relu(); err != nil {
		t.Fatal(err)
	}
	w2t, err := m.l2.T()
	if err != nil {
		t.Fatal(err)
	}
	out, err := gotorch.MatMul(h, w2t)
	if err != nil {
		t.Fatal(err)
	}
	if out, err = out.Add(m.b2); err != nil {
		t.Fatal(err)
	}
	return out
}

// runF64Training trains the fixture 3 steps with newOpt and returns per-step
// flattened params in [w1,b1,w2,b2] order.
func runF64Training(t *testing.T, newOpt func([]*gotorch.Tensor[float64]) interface {
	Step(func() float64) float64
	ZeroGrad()
}) pinSteps {
	t.Helper()
	m, x := newPinMLP(t)
	y, err := gotorch.New([]float64{1.0, -0.5, 0.25, 1.5}, 2, 2)
	if err != nil {
		t.Fatal(err)
	}
	params := []*gotorch.Tensor[float64]{m.l1, m.b1, m.l2, m.b2}
	opt := newOpt(params)
	var steps pinSteps
	for i := range 3 {
		opt.ZeroGrad()
		out := m.Forward(t, x)
		loss, err := nn.MSELoss[float64](out, y, nn.ReduceMean)
		if err != nil {
			t.Fatal(err)
		}
		if err := loss.Backward(nil); err != nil {
			t.Fatal(err)
		}
		opt.Step(nil)
		for p, param := range params {
			steps[i][p] = append([]float64(nil), param.Data()...)
		}
	}
	return steps
}

// checkAgainstPins requires the trajectory to match torch f64 within 1e-12
// L2 per step, reporting each step's distance.
func checkAgainstPins(t *testing.T, name string, got pinSteps, want pinSteps) {
	t.Helper()
	const tol = 1e-12
	for s := range want {
		var maxL2 float64
		for p := range want[s] {
			if l := l2(got[s][p], want[s][p]); l > maxL2 {
				maxL2 = l
			}
		}
		if maxL2 > tol {
			t.Fatalf("%s step %d: max param L2 = %g, want ≤ %g\ngot  %v\nwant %v",
				name, s+1, maxL2, tol, got[s], want[s])
		}
		t.Logf("%s step %d: max param L2 = %g", name, s+1, maxL2)
	}
}

// TestF64SGDPin: gotorch SGD[float64] vs torch.optim.SGD(lr=0.1) on the
// pin MLP — 3 steps, per-step L2 ≤ 1e-12.
func TestF64SGDPin(t *testing.T) {
	got := runF64Training(t, func(ps []*gotorch.Tensor[float64]) interface {
		Step(func() float64) float64
		ZeroGrad()
	} {
		return NewSGD(ps, WithLR(0.1))
	})
	checkAgainstPins(t, "sgd", got, sgdPins)
}

// TestF64AdamPin: gotorch Adam[float64] vs torch.optim.Adam(lr=0.05) on the
// pin MLP — 3 steps, per-step L2 ≤ 1e-12.
func TestF64AdamPin(t *testing.T) {
	got := runF64Training(t, func(ps []*gotorch.Tensor[float64]) interface {
		Step(func() float64) float64
		ZeroGrad()
	} {
		return NewAdam(ps, WithLR(0.05))
	})
	checkAgainstPins(t, "adam", got, adamPins)
}

// l2 reports the L2 distance between two flat slices.
func l2(a, b []float64) float64 {
	var s float64
	for i := range a {
		d := a[i] - b[i]
		s += d * d
	}
	return math.Sqrt(s)
}
