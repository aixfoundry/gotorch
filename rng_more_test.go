package gotorch

import (
	"math"
	"strings"
	"testing"
)

func TestLstmCellPin(t *testing.T) {
	x := f32T([]float64{0.5, -1.0, 2.0}, 1, 3)
	h := f32T([]float64{0.1, -0.2}, 1, 2)
	c := f32T([]float64{0.3, 0.4}, 1, 2)
	wIh := f32T([]float64{
		-1.0, 0.2, 0.5, 0.3, 0.1, -0.4, 0.7, -0.9, 0.2, -0.5, 0.6, 0.8,
		1.1, -0.3, 0.4, 0.2, 0.5, -0.7, -0.8, 0.4, 0.3, 0.6, -0.2, 0.9}, 4*2, 3)
	wHh := f32T([]float64{
		0.5, -0.3, -0.2, 0.4, 0.1, 0.7, -0.6, 0.2,
		0.3, -0.5, 0.8, 0.1, -0.4, 0.6, 0.2, -0.8}, 4*2, 2)
	bIh := f32T([]float64{0.01, -0.02, 0.03, -0.01, 0.02, -0.03, 0.04, 0.01}, 4*2)
	bHh := f32T([]float64{-0.01, 0.02, -0.03, 0.01, -0.02, 0.03, -0.04, -0.01}, 4*2)
	h2, c2, err := LstmCell(x, h, c, wIh, wHh, bIh, bHh)
	if err != nil {
		t.Fatalf("lstm cell: %v", err)
	}
	checkF32(t, "lstm h'", h2.Data(), []float64{0.27608034, -0.01728121}, 1e-5)
	checkF32(t, "lstm c'", c2.Data(), []float64{0.81400639, -0.01873058}, 1e-5)
	// FD：h' 对 x/h/c 全链可微（f64 权重重建）。
	wIh64, e1 := CastTo[float32, float64](wIh)
	wHh64, e2 := CastTo[float32, float64](wHh)
	bIh64, e3 := CastTo[float32, float64](bIh)
	bHh64, e4 := CastTo[float32, float64](bHh)
	if err := firstErr(e1, e2, e3, e4); err != nil {
		t.Fatalf("cast: %v", err)
	}
	xf := fdLeafT([]float64{0.5, -1.0, 2.0}, 1, 3)
	hf := fdLeafT([]float64{0.1, -0.2}, 1, 2)
	cf := fdLeafT([]float64{0.3, 0.4}, 1, 2)
	runFDAll(t, "lstm FD", []*Tensor[float64]{xf, hf, cf}, func(ls []*Tensor[float64]) (*Tensor[float64], error) {
		hh, _, err := LstmCell(ls[0], ls[1], ls[2], wIh64, wHh64, bIh64, bHh64)
		return hh, err
	})
}

// TestRnnCellsPin: torch RNNCell tanh/relu f32 探针钉值 + FD。

func TestRnnCellsPin(t *testing.T) {
	x := f32T([]float64{0.5, -1.0, 2.0}, 1, 3)
	h := f32T([]float64{0.1, -0.2}, 1, 2)
	wIh := f32T([]float64{0.2, -0.1, 0.3, 0.4, 0.5, -0.2, -0.3, 0.1, 0.6}, 3, 3)
	wHh := f32T([]float64{0.1, -0.2, 0.3, 0.4, -0.5, 0.2}, 3, 2)
	bIh := f32T([]float64{0.01, 0.02, 0.03}, 3)
	bHh := f32T([]float64{-0.01, -0.02, -0.03}, 3)
	ht, err := RnnTanhCell(x, h, wIh, wHh, bIh, bHh)
	if err != nil {
		t.Fatalf("tanh cell: %v", err)
	}
	checkF32(t, "rnn tanh", ht.Data(), []float64{0.69106948, -0.63514900, 0.69625765}, 1e-5)
	hr, err := RnnReluCell(x, h, wIh, wHh, bIh, bHh)
	if err != nil {
		t.Fatalf("relu cell: %v", err)
	}
	checkF32(t, "rnn relu", hr.Data(), []float64{0.85000002, 0, 0.86000001}, 1e-5)
	// FD（relu 于正域 — 激活为恒等段也过 FD 路径）。
	wIh64, e1 := CastTo[float32, float64](wIh)
	wHh64, e2 := CastTo[float32, float64](wHh)
	bIh64, e3 := CastTo[float32, float64](bIh)
	bHh64, e4 := CastTo[float32, float64](bHh)
	if err := firstErr(e1, e2, e3, e4); err != nil {
		t.Fatalf("cast: %v", err)
	}
	xf := fdLeafT([]float64{0.5, -1.0, 2.0}, 1, 3)
	hf := fdLeafT([]float64{0.1, -0.2}, 1, 2)
	runFDAll(t, "rnn relu FD", []*Tensor[float64]{xf, hf}, func(ls []*Tensor[float64]) (*Tensor[float64], error) {
		return RnnReluCell(ls[0], ls[1], wIh64, wHh64, bIh64, bHh64)
	})
}

// TestNllLoss2dPins: torch nll_loss2d f64 探针钉值（mean/sum/none/ignore/
// weight 归一）+ grad 探针。

func TestPoissonStats(t *testing.T) {
	Seed(123)
	for _, tc := range []struct {
		lam  float64
		mean float64
		tol  float64
		n    int
	}{{0.5, 0.5, 0.15, 20000}, {4.0, 4.0, 0.6, 20000}, {25.0, 25.0, 1.5, 20000}, {60.0, 60.0, 3.0, 20000}} {
		s, err := Poisson[float64](tc.lam, tc.n)
		if err != nil {
			t.Fatalf("poisson %v: %v", tc.lam, err)
		}
		sum := 0.0
		for _, v := range s.Data() {
			if v < 0 {
				t.Fatalf("poisson %v negative sample %v", tc.lam, v)
			}
			sum += v
		}
		m := sum / float64(tc.n)
		if math.Abs(m-tc.mean) > tc.tol {
			t.Fatalf("poisson λ=%v mean %v want %v ±%v", tc.lam, m, tc.mean, tc.tol)
		}
	}
	// 错误路径：负 λ。
	if _, err := Poisson[float64](-1, 3); err == nil || !strings.Contains(err.Error(), "non-negative") {
		t.Fatal("negative λ should error")
	}
	// 张量 λ 形态：形状保留 + 0 → 0。
	lam, _ := tensorFrom([]float64{0, 1, 20}, []int{3})
	pt, err := lam.PoissonT()
	if err != nil {
		t.Fatalf("poisson tensor: %v", err)
	}
	if !shapeEq(pt.Shape(), []int{3}) || asFloat64(pt.Data()[0]) != 0 {
		t.Fatalf("poisson tensor shape/λ0: %v %v", pt.Shape(), pt.Data()[0])
	}
}

// TestStandardGammaStats: Marsaglia-Tsang 统计断言 + 形状语义。

func TestStandardGammaStats(t *testing.T) {
	Seed(77)
	// mean(k)=k, var(k)=k（θ=1）。k=0.5 与 k=3。
	for _, tc := range []struct {
		k    float64
		n    int
		tolM float64
		tolV float64
	}{{0.5, 40000, 0.05, 0.12}, {3.0, 40000, 0.1, 0.7}} {
		// 统计断言（大批量 α 同值 — mean/var → k）。
		n := 40000
		alpha := make([]float64, n)
		for i := range alpha {
			alpha[i] = tc.k
		}
		a, _ := tensorFrom(alpha, []int{n})
		s, err := a.StandardGamma()
		if err != nil {
			t.Fatalf("gamma: %v", err)
		}
		if !shapeEq(s.Shape(), []int{n}) {
			t.Fatalf("gamma shape %v (torch _standard_gamma 形状=α 形状)", s.Shape())
		}
		sum, sum2 := 0.0, 0.0
		for _, v := range s.Data() {
			if v <= 0 {
				t.Fatalf("gamma sample %v must be positive", v)
			}
			sum += v
			sum2 += v * v
		}
		m := sum / float64(n)
		vari := sum2/float64(n) - m*m
		if math.Abs(m-tc.k) > tc.tolM || math.Abs(vari-tc.k) > tc.tolV {
			t.Fatalf("gamma k=%v mean %v var %v want %v/%v ±%v/%v", tc.k, m, vari, tc.k, tc.k, tc.tolM, tc.tolV)
		}
		// 广播/形状语义：α [4,2] → [4,2]。
		ab, _ := tensorFrom([]float64{tc.k, tc.k, tc.k, tc.k, tc.k, tc.k, tc.k, tc.k}, []int{4, 2})
		sb, err := ab.StandardGamma()
		if err != nil {
			t.Fatalf("gamma bcast: %v", err)
		}
		if !shapeEq(sb.Shape(), []int{4, 2}) {
			t.Fatalf("gamma bcast shape %v", sb.Shape())
		}
	}
	// 错误路径：α ≤ 0。
	bad, _ := tensorFrom([]float64{0, 1}, []int{2})
	if _, err := StandardGamma[float64](bad); err == nil {
		t.Fatal("α=0 should error")
	}
}

// TestSampleDirichlet: gamma 归一化组合 — 单纯形约束 + 逐坐标均值 α/Σα。

func TestSampleDirichlet(t *testing.T) {
	Seed(99)
	alpha, _ := tensorFrom([]float64{1, 2, 3}, []int{3})
	mean := 0.0
	n := 6000
	sums := make([]float64, 3)
	for range n {
		s, err := SampleDirichlet[float64](alpha)
		if err != nil {
			t.Fatalf("dirichlet: %v", err)
		}
		sum := 0.0
		for i, v := range s.Data() {
			sum += asFloat64(v)
			sums[i] += asFloat64(v)
		}
		if math.Abs(sum-1) > 1e-9 {
			t.Fatalf("dirichlet simplex sum %v", sum)
		}
		mean += sum
	}
	_ = mean
	// 期望 E[x_i] = α_i/Σα = [1/6, 2/6, 3/6]（统计断言 2σ ≈ 0.02 量级）。
	for i, want := range []float64{1.0 / 6, 2.0 / 6, 3.0 / 6} {
		m := sums[i] / float64(n)
		if math.Abs(m-want) > 0.02 {
			t.Fatalf("dirichlet E[x%d]=%v want %v", i, m, want)
		}
	}
	// 错误路径：α 含 0。
	bad, _ := tensorFrom([]float64{1, 0, 2}, []int{3})
	if _, err := SampleDirichlet[float64](bad); err == nil {
		t.Fatal("α=0 should error")
	}
}

// TestBernoulliTensorInplace: p 张量版（0→0 恒、1→1 恒、0.5 均值近似）。

func TestBernoulliTensorInplace(t *testing.T) {
	Seed(5)
	dst, _ := tensorFrom([]float64{0, 0, 0}, []int{3})
	p, _ := tensorFrom([]float64{0, 1, 0.5}, []int{3})
	out, err := BernoulliTensorInplace(dst, p)
	if err != nil {
		t.Fatalf("bernoulli_: %v", err)
	}
	if out != dst {
		t.Fatal("in-place should return self")
	}
	d := dst.Data()
	if asFloat64(d[0]) != 0 || asFloat64(d[1]) != 1 {
		t.Fatalf("p=0/1 pins: %v", d)
	}
	sum := 0.0
	for range 4000 {
		dst2, _ := tensorFrom([]float64{0, 0, 0}, []int{3})
		if _, err := dst2.BernoulliTensorInplace(p); err != nil {
			t.Fatal(err)
		}
		sum += asFloat64(dst2.Data()[2])
	}
	if math.Abs(sum/4000-0.5) > 0.05 {
		t.Fatalf("p=0.5 mean %v", sum/4000)
	}
	// 错误路径：p 越界。
	pbad, _ := tensorFrom([]float64{1.5}, []int{1})
	d2, _ := tensorFrom([]float64{0}, []int{1})
	if _, err := BernoulliTensorInplace(d2, pbad); err == nil || !strings.Contains(err.Error(), "[0, 1]") {
		t.Fatal("p=1.5 should error")
	}
}

// TestRandomFromTo: 单边界变体（random_.from = [low, dtypeHigh)；random_.to
// = [0, high)）— torch 探针 random_(2,7) 值域内。

func TestRandomFromTo(t *testing.T) {
	Seed(3)
	t1, _ := tensorFrom([]float64{0, 0, 0, 0}, []int{4})
	if _, err := t1.RandomFrom(2, 7); err != nil {
		t.Fatalf("random_ from: %v", err)
	}
	for _, v := range t1.Data() {
		f := asFloat64(v)
		if f < 2 || f >= 7 || f != math.Trunc(f) {
			t.Fatalf("random_ from value %v outside [2,7) ints", f)
		}
	}
	t2, _ := tensorFrom([]float64{0, 0, 0, 0}, []int{4})
	if _, err := t2.RandomTo(5); err != nil {
		t.Fatalf("random_ to: %v", err)
	}
	for _, v := range t2.Data() {
		f := asFloat64(v)
		if f < 0 || f >= 5 || f != math.Trunc(f) {
			t.Fatalf("random_ to value %v outside [0,5) ints", f)
		}
	}
	// 错误路径：空区间。
	t3, _ := tensorFrom([]float64{0}, []int{1})
	if _, err := t3.RandomTo(0); err == nil {
		t.Fatal("empty interval should error")
	}
}

// TestRRelu: train 态 slope ∈ [l,u] 保存进图（backward 对采样值可微 — torch
// 探针 grad = slope）；eval 态 slope = (l+u)/2（探针 0.22916666…）。
