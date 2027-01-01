package gpu

import (
	"math/rand"
	"testing"

	"github.com/aixfoundry/gotorch"
)

// 最小 fan-in steal 对照 probe：两条分支共享 leaf（notReady 合并点），
// steal(AddInto) vs Add-sum 的梯度对照——定位 normRel 0.44 污染形态。
func TestNotReadyStealProbe(t *testing.T) {
	requireGPU(t)
	rng := rand.New(rand.NewSource(17))
	const n = 512
	xh := make([]float32, n)
	wh := make([]float32, n)
	uh := make([]float32, n)
	for i := range xh {
		xh[i] = float32(rng.NormFloat64())
		wh[i] = float32(rng.NormFloat64()) * 0.1
		uh[i] = float32(rng.NormFloat64()) * 0.1
	}
	// 单 leaf x，两分支：y1 = x*w, y2 = (x*x)*u —— fan-in 到 Add。
	run := func() (gx, gw, gu []float32) {
		x, _ := Resident(mustR(t, xh, n))
		w, _ := Resident(mustR(t, wh, n))
		u, _ := Resident(mustR(t, uh, n))
		for _, p := range []*gotorch.Tensor[float32]{x, w, u} {
			_ = p.SetRequiresGrad(true)
		}
		y1, err := x.Mul(w)
		if err != nil {
			t.Fatal(err)
		}
		x2, err := x.Mul(x)
		if err != nil {
			t.Fatal(err)
		}
		y2, err := x2.Mul(u)
		if err != nil {
			t.Fatal(err)
		}
		total, err := y1.Add(y2)
		if err != nil {
			t.Fatal(err)
		}
		seedHost := make([]float32, total.Impl.Numel)
		for i := range seedHost {
			seedHost[i] = 1
		}
		seed, err := gotorch.New(seedHost, total.Shape()...)
		if err != nil {
			t.Fatal(err)
		}
		seedR, err := Resident(seed)
		if err != nil {
			t.Fatal(err)
		}
		if err := total.Backward(seedR); err != nil {
			t.Fatal(err)
		}
		gx = gradOf(t, x)
		gw = gradOf(t, w)
		gu = gradOf(t, u)
		return
	}
	gx, gw, gu := run()
	// 宿主参照
	hx := make([]float32, n)
	hw := make([]float32, n)
	hu := make([]float32, n)
	for i := range xh {
		hw[i] = xh[i]                 // d(y1)/dw = x
		hu[i] = xh[i] * xh[i]         // d(y2)/du = x²
		hx[i] = wh[i] + 2*xh[i]*uh[i] // d/dx = w + 2*x*u
	}
	bad := 0
	for i := range hx {
		d := abs64(float64(gx[i]) - float64(hx[i]))
		if d > 1e-3*maxAbsRef(1, abs64(float64(hx[i]))) {
			if bad < 3 {
				t.Logf("gx[%d]: got %v want %v", i, gx[i], hx[i])
			}
			bad++
		}
	}
	dw := abs64(float64(gw[0]) - float64(hw[0]))
	du := abs64(float64(gu[0]) - float64(hu[0]))
	t.Logf("bad=%d/%d dw0-diff=%.4g du0-diff=%.4g", bad, n, dw, du)
	if bad > 0 {
		t.Fail()
	}
}

func abs64(v float64) float64 {
	if v < 0 {
		return -v
	}
	return v
}

func mustR(t *testing.T, v []float32, n int) *gotorch.Tensor[float32] {
	t.Helper()
	x, err := gotorch.New(v, n)
	if err != nil {
		t.Fatal(err)
	}
	r, err := Resident(x)
	if err != nil {
		t.Fatal(err)
	}
	return r
}

func gradOf(t *testing.T, p *gotorch.Tensor[float32]) []float32 {
	t.Helper()
	g := p.Grad()
	if g == nil {
		t.Fatal("nil grad")
	}
	f, err := Fetch(g)
	if err != nil {
		t.Fatal(err)
	}
	return f.Impl.Data[f.Impl.Offset : f.Impl.Offset+f.Impl.Numel]
}

func maxAbsRef(a, b float64) float64 {
	if a > b {
		return a
	}
	return b
}
