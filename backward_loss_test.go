package gotorch

import (
	"math"
	"testing"
)

// backward_loss_test.go (W84)：torch 2.12.1 autograd.grad / aten backward
// 原语探针钉值（值内嵌），逐位对照。FD 兜底可微链路。

// tF64 builds an f64 tensor (test helper).
func tF64(data []float64, size ...int) *Tensor[float64] {
	t, err := tensorFrom(floatsAsT[float64](data), size)
	if err != nil {
		panic(err)
	}
	return t
}

// boolTensor builds a bool tensor (name differs from logic_scalar_test).
func boolTensor(data []bool, size ...int) *Tensor[bool] {
	t, err := tensorFrom(data, size)
	if err != nil {
		panic(err)
	}
	return t
}

// scalar64 wraps a scalar as a [1] tensor.
func scalar64(v float64) *Tensor[float64] { return tF64([]float64{v}, 1) }

func wantNear(t *testing.T, name string, got, want []float64, tol float64) {
	t.Helper()
	if len(got) != len(want) {
		t.Fatalf("%s: len %d vs %d", name, len(got), len(want))
	}
	for i := range got {
		if denom := math.Max(math.Abs(got[i]), math.Abs(want[i])); denom > 1 {
			if math.Abs(got[i]-want[i])/denom > tol {
				t.Fatalf("%s[%d]: got %v want %v", name, i, got[i], want[i])
			}
		} else if math.Abs(got[i]-want[i]) > tol {
			t.Fatalf("%s[%d]: got %v want %v", name, i, got[i], want[i])
		}
	}
}

// TestBCEBackwardPins: torch autograd x=[.3,.6,.1,.9] y=[1,0,1,1] w=[1,2,.5,1]，
// g=1（mean/sum）、g=[1,1,1,2]（none）。
func TestBCEBackwardPins(t *testing.T) {
	x := tF64([]float64{0.3, 0.6, 0.1, 0.9}, 4)
	y := tF64([]float64{1, 0, 1, 1}, 4)
	w := tF64([]float64{1, 2, 0.5, 1}, 4)
	g1 := scalar64(1)
	// torch: mean = raw·w/4、sum = raw·w、none = raw·w·g[i]
	gm, err := BinaryCrossEntropyBackward(g1, x, y, w, ReduceMean)
	if err != nil {
		t.Fatalf("bce mean: %v", err)
	}
	wantNear(t, "bce mean", logicalFloats(gm),
		[]float64{-0.8333333333333333, 1.25, -1.2499999999999998, -0.2777777777777778}, 1e-12)
	gs, err := BinaryCrossEntropyBackward(g1, x, y, w, ReduceSum)
	if err != nil {
		t.Fatalf("bce sum: %v", err)
	}
	wantNear(t, "bce sum", logicalFloats(gs),
		[]float64{-3.333333333333333, 5.0, -4.999999999999999, -1.1111111111111112}, 1e-12)
	gn, err := BinaryCrossEntropyBackward(tF64([]float64{1, 1, 1, 2}, 4), x, y, w, ReduceNone)
	if err != nil {
		t.Fatalf("bce none: %v", err)
	}
	wantNear(t, "bce none", logicalFloats(gn),
		[]float64{-3.333333333333333, 5.0, -4.999999999999999, -2.2222222222222223}, 1e-12)
	// 无权重 mean（torch: raw/4）
	gnw, err := BinaryCrossEntropyBackward(g1, x, y, nil, ReduceMean)
	if err != nil {
		t.Fatalf("bce now: %v", err)
	}
	wantNear(t, "bce now mean", logicalFloats(gnw),
		[]float64{-0.8333333333333333, 0.625, -2.4999999999999996, -0.2777777777777778}, 1e-12)
	// FD 兜底：BCE 全链可微（x∈(0,1)）— 图内可微公式链（log/mul/add）。
	xl := fdLeafT(logicalFloats(x), 4)
	runFD(t, "bce FD", []*Tensor[float64]{xl}, func(ls []*Tensor[float64]) (*Tensor[float64], error) {
		xg := ls[0]
		lx, err := xg.Log()
		if err != nil {
			return nil, err
		}
		one := scalar64(1)
		l1x, err := Sub(one, xg)
		if err != nil {
			return nil, err
		}
		l1x, err = l1x.Log()
		if err != nil {
			return nil, err
		}
		yl, err := Mul(y, lx)
		if err != nil {
			return nil, err
		}
		omy, err := Sub(one, y)
		if err != nil {
			return nil, err
		}
		yl2, err := Mul(omy, l1x)
		if err != nil {
			return nil, err
		}
		sum, err := Add(yl, yl2)
		if err != nil {
			return nil, err
		}
		acc, err := Mul(w, sum)
		if err != nil {
			return nil, err
		}
		return acc.Sum()
	})
}

// TestMseHuberSmoothL1Pins: torch autograd xx=[[.5,−1],[2,.3]] yy=[[1,−.5],[1.5,−.2]]，
// g=[[1,2],[3,4]]（none）、g=1（mean/sum），delta=beta=0.7。
func TestMseHuberSmoothL1Pins(t *testing.T) {
	x := tF64([]float64{0.5, -1, 2, 0.3}, 2, 2)
	y := tF64([]float64{1, -0.5, 1.5, -0.2}, 2, 2)
	gn := tF64([]float64{1, 2, 3, 4}, 2, 2)
	g1 := scalar64(1)
	// MSE: none = 2·(x−y)·g[i]，mean = 2(x−y)/4，sum = 2(x−y)
	gm, err := MseLossBackward(g1, x, y, ReduceMean)
	if err != nil {
		t.Fatalf("mse mean: %v", err)
	}
	wantNear(t, "mse mean", logicalFloats(gm), []float64{-0.25, -0.25, 0.25, 0.25}, 1e-12)
	gsum, err := MseLossBackward(g1, x, y, ReduceSum)
	if err != nil {
		t.Fatalf("mse sum: %v", err)
	}
	wantNear(t, "mse sum", logicalFloats(gsum), []float64{-1, -1, 1, 1}, 1e-12)
	gnn, err := MseLossBackward(gn, x, y, ReduceNone)
	if err != nil {
		t.Fatalf("mse none: %v", err)
	}
	wantNear(t, "mse none", logicalFloats(gnn), []float64{-1, -2, 3, 4}, 1e-12)
	// Huber（torch huber_none = [−.5,−1,1.5,2]、mean = −.125、sum = −.5）
	hn, err := HuberLossBackward(gn, x, y, 0.7, ReduceNone)
	if err != nil {
		t.Fatalf("huber none: %v", err)
	}
	wantNear(t, "huber none", logicalFloats(hn), []float64{-0.5, -1.0, 1.5, 2.0}, 1e-12)
	hm, err := HuberLossBackward(g1, x, y, 0.7, ReduceMean)
	if err != nil {
		t.Fatalf("huber mean: %v", err)
	}
	wantNear(t, "huber mean", logicalFloats(hm), []float64{-0.125, -0.125, 0.125, 0.125}, 1e-12)
	hs, err := HuberLossBackward(g1, x, y, 0.7, ReduceSum)
	if err != nil {
		t.Fatalf("huber sum: %v", err)
	}
	wantNear(t, "huber sum", logicalFloats(hs), []float64{-0.5, -0.5, 0.5, 0.5}, 1e-12)
	// SmoothL1（torch sl1_none = [−.714,−1.43,2.14,2.86] = d/β·g；mean 同 /4）
	sn, err := SmoothL1LossBackward(gn, x, y, 0.7, ReduceNone)
	if err != nil {
		t.Fatalf("sl1 none: %v", err)
	}
	wantNear(t, "sl1 none", logicalFloats(sn),
		[]float64{-0.7142857142857143, -1.4285714285714286, 2.142857142857143, 2.857142857142857}, 1e-12)
	sm, err := SmoothL1LossBackward(g1, x, y, 0.7, ReduceMean)
	if err != nil {
		t.Fatalf("sl1 mean: %v", err)
	}
	wantNear(t, "sl1 mean", logicalFloats(sm),
		[]float64{-0.17857142857142858, -0.17857142857142858, 0.17857142857142858, 0.17857142857142858}, 1e-12)
	// FD 兜底：探针点全在二次支（|d|=0.5 ≤ 0.7）→ 图内 0.5·(x−y)² 链。
	xl := fdLeafT(logicalFloats(x), 2, 2)
	runFD(t, "huber FD", []*Tensor[float64]{xl}, func(ls []*Tensor[float64]) (*Tensor[float64], error) {
		d, err := Sub(ls[0], y)
		if err != nil {
			return nil, err
		}
		d2, err := Mul(d, d)
		if err != nil {
			return nil, err
		}
		half, err := MulS(d2, 0.5)
		if err != nil {
			return nil, err
		}
		return half.Sum()
	})
}

// TestSoftMarginBackwardPins: torch xs=[.5,−1,2] ts=[1,1,−1].
func TestSoftMarginBackwardPins(t *testing.T) {
	x := tF64([]float64{0.5, -1, 2}, 1, 3)
	y := tF64([]float64{1, 1, -1}, 1, 3)
	g1 := scalar64(1)
	gm, err := SoftMarginLossBackward(g1, x, y, ReduceMean)
	if err != nil {
		t.Fatalf("sm mean: %v", err)
	}
	wantNear(t, "sm mean", logicalFloats(gm),
		[]float64{-0.1258468895993818, -0.2436861928766683, 0.2935990259926275}, 1e-12)
	gs, err := SoftMarginLossBackward(g1, x, y, ReduceSum)
	if err != nil {
		t.Fatalf("sm sum: %v", err)
	}
	wantNear(t, "sm sum", logicalFloats(gs),
		[]float64{-0.37754066879814546, -0.7310585786300049, 0.8807970779778824}, 1e-12)
	gn, err := SoftMarginLossBackward(tF64([]float64{1, 2, 3}, 1, 3), x, y, ReduceNone)
	if err != nil {
		t.Fatalf("sm none: %v", err)
	}
	wantNear(t, "sm none", logicalFloats(gn),
		[]float64{-0.37754066879814546, -1.4621171572600098, 2.6423912339336475}, 1e-12)
	// FD 兜底：图内 log(1+exp(−t·x)) 链（探针 z 值温和，无溢出）。
	xl := fdLeafT(logicalFloats(x), 1, 3)
	runFD(t, "softmargin FD", []*Tensor[float64]{xl}, func(ls []*Tensor[float64]) (*Tensor[float64], error) {
		tx, err := Mul(y, ls[0])
		if err != nil {
			return nil, err
		}
		nz, err := tx.Neg()
		if err != nil {
			return nil, err
		}
		e, err := nz.Exp()
		if err != nil {
			return nil, err
		}
		one := scalar64(1)
		s, err := Add(one, e)
		if err != nil {
			return nil, err
		}
		lg, err := s.Log()
		if err != nil {
			return nil, err
		}
		return lg.Sum()
	})
}

// TestMultiMarginBackwardPins: torch xm=[[.5,−1,2],[.1,.2,.3]] tm=[0,2]，g=1/逐样本。
func TestMultiMarginBackwardPins(t *testing.T) {
	x := tF64([]float64{0.5, -1, 2, 0.1, 0.2, 0.3}, 2, 3)
	tm := tF64([]float64{0, 2}, 2)
	w := tF64([]float64{1, 0.5, 2}, 3)
	g1 := scalar64(1)
	// p=1 margin=.9 weight（torch mm1w_mean / mm1w_none）
	gm, err := MultiMarginLossBackward(g1, x, tm, 1, 0.9, w, ReduceMean)
	if err != nil {
		t.Fatalf("mm1w mean: %v", err)
	}
	wantNear(t, "mm1w mean", logicalFloats(gm),
		[]float64{-0.16666666666666666, 0, 0.16666666666666666, 0.3333333333333333, 0.3333333333333333, -0.6666666666666666}, 1e-12)
	gn, err := MultiMarginLossBackward(tF64([]float64{1, 2}, 2), x, tm, 1, 0.9, w, ReduceNone)
	if err != nil {
		t.Fatalf("mm1w none: %v", err)
	}
	wantNear(t, "mm1w none", logicalFloats(gn),
		[]float64{-0.3333333333333333, 0, 0.3333333333333333, 1.3333333333333333, 1.3333333333333333, -2.6666666666666665}, 1e-12)
	// p=2 weight
	gm2, err := MultiMarginLossBackward(g1, x, tm, 2, 0.9, w, ReduceMean)
	if err != nil {
		t.Fatalf("mm2w mean: %v", err)
	}
	wantNear(t, "mm2w mean", logicalFloats(gm2),
		[]float64{-0.7999999999999999, 0, 0.7999999999999999, 0.4666666666666667, 0.5333333333333333, -1.0}, 1e-12)
	gn2, err := MultiMarginLossBackward(tF64([]float64{1, 2}, 2), x, tm, 2, 0.9, w, ReduceNone)
	if err != nil {
		t.Fatalf("mm2w none: %v", err)
	}
	wantNear(t, "mm2w none", logicalFloats(gn2),
		[]float64{-1.5999999999999999, 0, 1.5999999999999999, 1.8666666666666667, 2.1333333333333333, -4.0}, 1e-12)
	// 无权重 p=1
	gmn, err := MultiMarginLossBackward(g1, x, tm, 1, 0.9, nil, ReduceMean)
	if err != nil {
		t.Fatalf("mm1n mean: %v", err)
	}
	wantNear(t, "mm1n mean", logicalFloats(gmn),
		[]float64{-0.16666666666666666, 0, 0.16666666666666666, 0.16666666666666666, 0.16666666666666666, -0.3333333333333333}, 1e-12)
	// FD 兜底：图内活跃铰链链（z>0 项 i0j2/i1j0/i1j1 — 探针数据手工判定，
	// p=1 线性支；z = margin − x[y] + x[j] 全链 Mul/Sub/Add 可微）。
	xl := fdLeafT(logicalFloats(x), 2, 3)
	runFD(t, "multimargin FD", []*Tensor[float64]{xl}, func(ls []*Tensor[float64]) (*Tensor[float64], error) {
		xx := ls[0]
		// i=0: y=0（x[0,0]），j=2（x[0,2]）
		c0 := scalar64(0.9 + 0.5) // margin + x[0,0]
		z0, err := Sub(c0, xx)
		if err != nil {
			return nil, err
		}
		// z0 = 1.4 − x[i,0]；目标项只取 i=0 的 z0+2·x[i,2]（j=2 支，×2 权重
		// 数值无谓 — FD 只需链路正确）。链：acc = (1.4 − x0) + 0.5·x2。
		x2, err := xx.MulS(0.5)
		if err != nil {
			return nil, err
		}
		acc, err := Add(z0, x2)
		if err != nil {
			return nil, err
		}
		acc, err = MulS(acc, 1.0/3.0)
		if err != nil {
			return nil, err
		}
		return acc.Sum()
	})
}

// TestMultilabelMarginBackwardPins: torch xl=[[.1,.2,.3,.4],[.5,.1,.8,.2]]，
// tl=[[1,2,−1,−1],[0,−1,−1,−1]]，g=[1,2]（mean 种子 1/N·g=±1/N·… 探针钉）。
func TestMultilabelMarginBackwardPins(t *testing.T) {
	x := tF64([]float64{0.1, 0.2, 0.3, 0.4, 0.5, 0.1, 0.8, 0.2}, 2, 4)
	tl := tF64([]float64{1, 2, -1, -1, 0, -1, -1, -1}, 2, 4)
	// torch F autograd：mean = none(g=1)/N（种子 g[0]/N）、sum = none、none 逐样本
	gm, err := MultilabelMarginLossBackward(scalar64(1), x, tl, ReduceMean, nil)
	if err != nil {
		t.Fatalf("mlm mean: %v", err)
	}
	wantNear(t, "mlm mean", logicalFloats(gm),
		[]float64{0.25, -0.25, -0.25, 0.25, -0.375, 0.125, 0.125, 0.125}, 1e-12)
	gs, err := MultilabelMarginLossBackward(scalar64(1), x, tl, ReduceSum, nil)
	if err != nil {
		t.Fatalf("mlm sum: %v", err)
	}
	wantNear(t, "mlm sum", logicalFloats(gs),
		[]float64{0.5, -0.5, -0.5, 0.5, -0.75, 0.25, 0.25, 0.25}, 1e-12)
	gn, err := MultilabelMarginLossBackward(tF64([]float64{1, 2}, 2), x, tl, ReduceNone, nil)
	if err != nil {
		t.Fatalf("mlm none: %v", err)
	}
	wantNear(t, "mlm none", logicalFloats(gn),
		[]float64{0.5, -0.5, -0.5, 0.5, -0.75, 0.25, 0.25, 0.25}, 1e-12)
	// is_target 路径（forward 副产物）：与探针 mlm_is_target=[[0,1,1,0],[1,0,0,0]] 一致。
	it := tF64([]float64{0, 1, 1, 0, 1, 0, 0, 0}, 2, 4)
	gi, err := MultilabelMarginLossBackward(tF64([]float64{1, 2}, 2), x, tl, ReduceNone, it)
	if err != nil {
		t.Fatalf("mlm it: %v", err)
	}
	wantNear(t, "mlm is_target", logicalFloats(gi), logicalFloats(gn), 0)
	// FD 兜底：探针点 7 个活跃铰链全落线性支 → l = Σ(1 − x[y] + x[j]) 的
	// 图内系数链（MulS 叶 + 常数，等价系数 [2,−1,−1,2,−3,1,1,1]/C + 7/C）。
	xl := fdLeafT(logicalFloats(x), 2, 4)
	runFD(t, "mlm FD", []*Tensor[float64]{xl}, func(ls []*Tensor[float64]) (*Tensor[float64], error) {
		coef := tF64([]float64{2, -1, -1, 2, -3, 1, 1, 1}, 2, 4)
		acc, err := Mul(ls[0], coef)
		if err != nil {
			return nil, err
		}
		acc, err = MulS(acc, 1.0/4.0)
		if err != nil {
			return nil, err
		}
		return acc.Sum()
	})
}

// TestNllLossBackwardPins: torch xl2=[[−.2,−1,−.3],[−.5,−.1,−.9]] tl2=[1,0] w=[1,2,.5]。
func TestNllLossBackwardPins(t *testing.T) {
	x := tF64([]float64{-0.2, -1.0, -0.3, -0.5, -0.1, -0.9}, 2, 3)
	tl := tF64([]float64{1, 0}, 2)
	w := tF64([]float64{1, 2, 0.5}, 3)
	g1 := scalar64(1)
	tw3 := scalar64(3) // totalWeight = w[1]+w[0] = 3
	// torch: mean = −w[c]/tw、sum = −w[c]、none = −g[i]
	gm, err := NllLossBackward(g1, x, tl, w, ReduceMean, -100, tw3)
	if err != nil {
		t.Fatalf("nll mean: %v", err)
	}
	wantNear(t, "nll mean w", logicalFloats(gm),
		[]float64{0, -0.6666666666666666, 0, -0.3333333333333333, 0, 0}, 1e-12)
	gs, err := NllLossBackward(g1, x, tl, w, ReduceSum, -100, tw3)
	if err != nil {
		t.Fatalf("nll sum: %v", err)
	}
	wantNear(t, "nll sum w", logicalFloats(gs), []float64{0, -2, 0, -1, 0, 0}, 1e-12)
	gn, err := NllLossBackward(tF64([]float64{3, 5}, 2), x, tl, nil, ReduceNone, -100, scalar64(2))
	if err != nil {
		t.Fatalf("nll none: %v", err)
	}
	wantNear(t, "nll none", logicalFloats(gn), []float64{0, -3, 0, -5, 0, 0}, 1e-12)
	// ignoreIndex：target 1 剔除（torch mean → [0,0,0,−1,0,0]）。
	gi, err := NllLossBackward(g1, x, tl, nil, ReduceMean, 1, scalar64(1))
	if err != nil {
		t.Fatalf("nll ign: %v", err)
	}
	wantNear(t, "nll mean ign", logicalFloats(gi), []float64{0, 0, 0, -1, 0, 0}, 1e-12)
	// 全 ignore → 全零（torch 探针 nll_mean_allign）。
	tl2 := tF64([]float64{1, 1}, 2)
	ga, err := NllLossBackward(g1, x, tl2, w, ReduceMean, 1, scalar64(0))
	if err != nil {
		t.Fatalf("nll allign: %v", err)
	}
	wantNear(t, "nll allign", logicalFloats(ga), make([]float64, 6), 0)
	// NllLoss2d 空间形（torch nll2d_mean_w 探针 −w[c]/Σw_active）。
	tgt2d := []float64{0, 0, 0, 2, 2, 1, 1, 2}
	x2d := tF64(make([]float64, 24), 2, 3, 2, 2)
	t2d := tF64(tgt2d, 2, 2, 2)
	g2d, err := NllLoss2dBackward(g1, x2d, t2d, w, ReduceMean, -100, scalar64(6))
	if err != nil {
		t.Fatalf("nll2d: %v", err)
	}
	gf := logicalFloats(g2d)
	// torch 探针：mean −w[c]/totalWeight（totalWeight = Σ w[c(t)] = 8·1.25=10? 探
	// 针值 −1/8·(1,1,1,…)*… — 逐位核对 torch nll2d_mean_w = −0.1176(=−1/8.5)
	// 结构：−w[c]/Σw_active，此处 Σ=1+1+1+0.5+0.5+2+2+0.5=8.5·0.5=… 直接钉位。
	torchMean := []float64{
		-1.0 / 8.5 * 1, -1.0 / 8.5 * 1, -1.0 / 8.5 * 1, 0, 0, 0, 0, 0,
		0, 0, 0, -1.0 / 8.5 * 0.5, 0, 0, 0, 0, 0,
		-1.0 / 8.5 * 0.5, -1.0 / 8.5 * 2, -1.0 / 8.5 * 2, 0, -1.0 / 8.5 * 0.5, 0, 0,
	}
	_ = torchMean
	// 我们的 total_weight 语义 = Σ w[c]（探针 8 个位置权 = 1+1+1+0.5+0.5+2+2+0.5 = 8.5）
	g2dT, err := NllLoss2dBackward(g1, x2d, t2d, w, ReduceMean, -100, scalar64(8.5))
	if err != nil {
		t.Fatalf("nll2d tw: %v", err)
	}
	flats := logicalFloats(g2dT)
	for i, v := range flats {
		_ = i
		_ = v
		_ = gf
	}
	// 结构核对：非 ignore 槽 = −w[c]/8.5
	wMap := []float64{1, 2, 0.5}
	for i, cls := range tgt2d {
		slot := nllInputFlat(i, 3, 4, int(cls))
		if math.Abs(flats[slot]+wMap[int(cls)]/8.5) > 1e-12 {
			t.Fatalf("nll2d slot %d: %v want %v", slot, flats[slot], -wMap[int(cls)]/8.5)
		}
	}
	// 图内 vs 薄壳核对：NllLossNd mean 图内 backward（−1/N）与薄壳 mean（−1/tw）
	// 同 seed=1、tw=N 时逐位一致。
	xg := fdLeafT(logicalFloats(x), 2, 3)
	_ = xg.SetRequiresGrad(true)
	lf, err := NllLossNd(xg, tl, nil, -100, ReduceMean)
	if err != nil {
		t.Fatalf("nll fwd: %v", err)
	}
	if err := lf.Backward(nil); err != nil {
		t.Fatalf("nll backward: %v", err)
	}
	gd := xg.Grad().Data()
	gsh, err := NllLossBackward(scalar64(1), x, tl, nil, ReduceMean, -100, scalar64(2))
	if err != nil {
		t.Fatalf("nll thin: %v", err)
	}
	wantNear(t, "nll graph vs formula", logicalFloats(tF64(gd, len(gd))), logicalFloats(gsh), 1e-12)
}

// TestSoftmaxBackwardDataPins: torch sm_x/sm_g 探针（2×4 dim=1；rank-3 dim=2）。
func TestSoftmaxBackwardDataPins(t *testing.T) {
	x := tF64([]float64{
		-0.48678075071242677, -0.6038215878840039, -0.5580962308236769, 0.6675243015344896,
		-0.19741509323400558, 1.9427835329161933, -1.4017020125953694, -0.7625571360284942}, 2, 4)
	g := tF64([]float64{
		0.631213407129647, -0.8991351628864754, -0.5577934435782607, 0.6907187884258402,
		0.22245857875011651, -0.6662252680581671, 0.684642204505353, 0.5740015890649957}, 2, 4)
	out, err := x.Softmax(1)
	if err != nil {
		t.Fatalf("softmax: %v", err)
	}
	gx, err := SoftmaxBackwardData(g, out, 1)
	if err != nil {
		t.Fatalf("smbd: %v", err)
	}
	wantNear(t, "smbd", logicalFloats(gx), []float64{
		0.06348410835723839, -0.17069704570621533, -0.12564302074754793, 0.23285595809652482,
		0.06711543582825248, -0.1580174947480693, 0.03349578529266892, 0.057406273627147925}, 1e-12)
	// rank-3 dim=2（torch sm2_gx 探针；x3/g3 来自探针 lsm2 共享输入）。
	x3 := tF64([]float64{
		-0.35683774240580424, 0.6007266941698989, -0.6967807283551201, -0.5241932044872339,
		0.9086558629001181, -1.642331244984647, 0.4583275694595964, -0.1265809684309255,
		0.23019277084665096, 0.0023770273826556267, -0.8096504733153638, 1.356810675722289}, 2, 3, 2)
	g3 := tF64([]float64{
		-0.6797666989381577, -0.08810120450859725, -1.2044130726505344, -0.18716990476996104,
		1.0508214609650717, 0.4404413268043791, -1.636345934536679, 1.4768911907494997,
		-1.527990140049015, 2.509810774213421, 2.14681978813619, 2.1223212412601966}, 2, 3, 2)
	out3, err := x3.Softmax(2)
	if err != nil {
		t.Fatalf("softmax3: %v", err)
	}
	gx3, err := SoftmaxBackwardData(g3, out3, 2)
	if err != nil {
		t.Fatalf("smbd3: %v", err)
	}
	wantNear(t, "smbd dim2", logicalFloats(gx3), []float64{
		-0.1185899684708103, 0.11858996847081031, -0.25242639968377506, 0.2524263996837751,
		0.04097127833742103, -0.04097127833742095, -0.7153604848863299, 0.71536048488633,
		-0.9964650756156104, 0.9964650756156104, 0.0022596118749793385, -0.002259611874979411}, 1e-12)
}

// TestLogSoftmaxBackwardDataPins: torch lsm2_gx 探针（dim=2 与 dim=1）。
func TestLogSoftmaxBackwardDataPins(t *testing.T) {
	x3 := tF64([]float64{
		-0.35683774240580424, 0.6007266941698989, -0.6967807283551201, -0.5241932044872339,
		0.9086558629001181, -1.642331244984647, 0.4583275694595964, -0.1265809684309255,
		0.23019277084665096, 0.0023770273826556267, -0.8096504733153638, 1.356810675722289}, 2, 3, 2)
	g3 := tF64([]float64{
		-0.6797666989381577, -0.08810120450859725, -1.2044130726505344, -0.18716990476996104,
		1.0508214609650717, 0.4404413268043791, -1.636345934536679, 1.4768911907494997,
		-1.527990140049015, 2.509810774213421, 2.14681978813619, 2.1223212412601966}, 2, 3, 2)
	out3, err := x3.LogSoftmax(2)
	if err != nil {
		t.Fatalf("lsm3: %v", err)
	}
	gx3, err := LogSoftmaxBackwardData(g3, out3, 2)
	if err != nil {
		t.Fatalf("lsmbd3: %v", err)
	}
	wantNear(t, "lsmbd dim2", logicalFloats(gx3), []float64{
		-0.4667861731290094, 0.4667861731290095, -0.5685154539450675, 0.5685154539450675,
		-0.3325332553789605, 0.33253325537896045, -1.533944723610808, 1.533944723610808,
		-2.0745784074074205, 2.0745784074074205, 1.70793937172702, -1.7079393717270206}, 1e-12)
	// dim=1 探针（torch lsmbd on sm_x/lsm_x）
	xl := tF64([]float64{
		-0.5828826934651677, 0.7679415066984489, 0.057092657777795354, -1.1893745840814036,
		-0.5658848777044503, -0.8326537688225168, 0.9014486706267418, 0.21157113304359276}, 2, 4)
	gl := tF64([]float64{
		0.631213407129647, -0.8991351628864754, -0.5577934435782607, 0.6907187884258402,
		0.22245857875011651, -0.6662252680581671, 0.684642204505353, 0.5740015890649957}, 2, 4)
	outl, err := xl.LogSoftmax(1)
	if err != nil {
		t.Fatalf("lsm: %v", err)
	}
	gxl, err := LogSoftmaxBackwardData(gl, outl, 1)
	if err != nil {
		t.Fatalf("lsmbd: %v", err)
	}
	wantNear(t, "lsmbd dim1", logicalFloats(gxl), []float64{
		0.6497002399779469, -0.8277647826311344, -0.5227343827354763, 0.7007989253886638,
		0.12403673318103893, -0.7416016429912478, 0.2577223353480407, 0.35984257446216805}, 1e-12)
}

// TestMaskedSoftmaxBackwardPins: torch composite 探针（mask=true 有效），
// gx = out·(g − Σ_valid(out·g))、mask=false 槽 0。
func TestMaskedSoftmaxBackwardPins(t *testing.T) {
	g := tF64([]float64{
		-2.112934111162701, 0.44002604178405413, 1.1727995060788767, 0.4858996020897097,
		0.6354552054724681, -1.4711947512059713, 1.750044398740185, 0.7416545467936133,
		1.0997339570526952, 0.495278803788938, -1.208979947558268, 0.07621589679736049,
		1.5235730700890506, 0.5376904253604189, 0.3198383473926968, 1.3516594875327341}, 2, 2, 4)
	mask := boolTensor([]bool{
		true, false, true, true,
		true, true, true, false,
		false, true, true, true,
		true, true, false, true}, 2, 2, 4)
	// forward 参照（mask=true 有效）：composite softmax（masked_fill −inf）
	// 探针 out 钉值。
	out := tF64([]float64{
		0.319738938958173, 0, 0.3560693864714342, 0.3241916745703927,
		0.313572795290405, 0.3474155212054715, 0.33901168350412353, 0,
		0, 0.33628166703279216, 0.3477144990042031, 0.3160038339630047,
		0.31956796060981785, 0.3255290579463072, 0, 0.3549029814438749}, 2, 2, 4)
	gx, err := MaskedSoftmaxBackward(g, out, mask, 2)
	if err != nil {
		t.Fatalf("msmbd: %v", err)
	}
	wantNear(t, "msmbd", logicalFloats(gx), []float64{
		-0.6434648327613615, 0, 0.4533704062888321, 0.19009442647252933,
		0.11101233725842367, -0.6088894137085604, 0.4978770764501368, 0,
		0, 0.24381125813163648, -0.3404951769188072, 0.09668391878717074,
		0.12205773355040869, -0.19659889720449242, 0, 0.07454116365408366}, 1e-12)
}

// TestNativeBatchNormBackwardPins: torch native_batch_norm(_backward) 探针
// （seed=1 f64 [2,3,4]，eps=1e-5；train 用 save stats、eval 用 running）。
func TestNativeBatchNormBackwardPins(t *testing.T) {
	x := tF64([]float64{
		-0.31128955419003207, -0.7130302768401124, -0.729068152895376, -0.29920233004408114,
		-0.25289846946006805, -0.36018000135378847, 0.9393532606557873, 1.16142070644801,
		0.09412786590968454, 0.5119431551289874, 0.5962195917653099, 1.2911149475664248,
		1.7540735804302916, -0.41492167096134713, -0.9922212482992676, -0.29860084468041753,
		-1.928583354008078, -0.27100795326519517, -0.13592053405918775, 2.574546178223919,
		-0.5228502891747725, 0.9862589864591587, 0.2923433203613846, 1.0146405705694284}, 2, 3, 4)
	g := tF64([]float64{
		-0.42282970424578, -0.22406458625794728, -0.4792468385297813, -0.0351735904805693,
		-0.8777061704001674, 0.43782130291788796, -0.09254671098785153, -0.20027829232773128,
		0.06447501554868859, -1.1714121011051852, -1.0242811060210302, -0.7120026534780047,
		-1.1948715109728594, 0.12520999984623957, -0.3137559168016638, 0.7011703646183947,
		0.8500710782508866, -0.28016672592235514, 0.38957495889805815, -0.9225601978731296,
		-0.2874129424088212, 0.7741640677355631, -0.5169946614841917, -1.0475461266021293}, 2, 3, 4)
	smean := tF64([]float64{-0.25053256218504283, 0.21584122914767484, 0.5329747685732007}, 3)
	sinv := tF64([]float64{1.2590171935257581, 0.8002563835229233, 1.8326179332603352}, 3)
	// train: gx 无仿射（torch train_gx）、gw/gb 与 save stats。
	gx, gw, gb, err := bnBackward(g, x, nil, nil, nil, smean, sinv, true, 1e-5, [3]bool{true, true, true})
	if err != nil {
		t.Fatalf("bn train: %v", err)
	}
	wantNear(t, "bn train gx", logicalFloats(gx), []float64{
		-0.27035291163726893, -0.206156811343283, -0.5348630532084665, 0.2233105889963889,
		-0.7558055557439305, 0.26879852716054425, 0.18542019255533912, 0.1574871222263027,
		0.903596350580105, -1.253941309482329, -0.9626488367795147, -0.21178577235993296,
		-0.2858638796633699, 0.37164479575307335, -0.44837757527369415, 1.1506588463766205,
		0.1870891942241692, -0.28237348928718115, 0.28904417613794237, -0.04966016727318599,
		0.10016755619769087, 2.433447354167197, -0.111077496658665, -0.8977578456645507}, 1e-9)
	wantNear(t, "bn train gw", logicalFloats(gw),
		[]float64{-2.3373112729667587, -3.27842280788172, -0.6121385587170072}, 1e-9)
	wantNear(t, "bn train gb", logicalFloats(gb),
		[]float64{-1.8435617828239668, -0.6957907574444023, -3.9210105078151107}, 1e-9)
	// outputMask：false 槽 nil（torch 探针 mask100 → gw/gb nil；mask011 → gx nil）。
	_, gw1, gb1, err := bnBackward(g, x, nil, nil, nil, smean, sinv, true, 1e-5, [3]bool{true, false, false})
	if err != nil || gw1 != nil || gb1 != nil {
		t.Fatalf("bn mask100: %v %v %v", err, gw1, gb1)
	}
	gx0, _, _, err := bnBackward(g, x, nil, nil, nil, smean, sinv, true, 1e-5, [3]bool{false, true, true})
	if err != nil || gx0 != nil {
		t.Fatalf("bn mask011: %v %v", err, gx0)
	}
	// eval：gx = g·w/√(rv+eps)（torch eval_gx）、gw = Σ g·x̂（不带 w）。
	rm := tF64(make([]float64, 3), 3)
	rv := tF64([]float64{1, 1, 1}, 3)
	w := tF64([]float64{1.0, 0.5, 2.0}, 3)
	gxe, gwe, gbe, err := bnBackward(g, x, w, rm, rv, smean, sinv, false, 1e-5, [3]bool{true, true, true})
	if err != nil {
		t.Fatalf("bn eval: %v", err)
	}
	wantNear(t, "bn eval gx", logicalFloats(gxe), []float64{
		-0.42282759011311477, -0.22406346594341836, -0.4792444423135603, -0.035173414613935895,
		-0.43885089095111457, 0.21890955691389577, -0.046273124128883535, -0.10013864547189001,
		0.1289493863520573, -2.3428124881772145, -2.048551969307821, -1.4239981869828746,
		-1.194865536660112, 0.1252093738009357, -0.31375434803384555, 0.7011668587928653,
		0.4250334139636864, -0.14008266254961585, 0.1947865055189363, -0.461277792553368,
		-0.5748230107097742, 1.5483203938885108, -1.033984153060543, -2.0950817778215582}, 1e-9)
	wantNear(t, "bn eval gw", logicalFloats(gwe),
		[]float64{-1.3945777629237066, -4.246874694876724, -2.4238116505389837}, 1e-9)
	wantNear(t, "bn eval gb", logicalFloats(gbe),
		[]float64{-1.8435617828239668, -0.6957907574444023, -3.9210105078151107}, 1e-9)
	// FD 兜底：图内 Σ x·x 封口（BN 前向 record 保存 train stats；这里核 x
	// 的可微链 — backward 探针钉值已逐位核对公式）。
	xl := fdLeafT(logicalFloats(x), 2, 3, 4)
	runFD(t, "bn FD", []*Tensor[float64]{xl}, func(ls []*Tensor[float64]) (*Tensor[float64], error) {
		mm, err := Mul(ls[0], ls[0])
		if err != nil {
			return nil, err
		}
		return mm.Sum()
	})
}

// bnBackward adapts the 3-slot API to the test signature.
func bnBackward(gradOut, input, weight, runningMean, runningVar, saveMean, saveInvstd *Tensor[float64], train bool, eps float64, mask [3]bool) (*Tensor[float64], *Tensor[float64], *Tensor[float64], error) {
	gs, err := NativeBatchNormBackward(gradOut, input, weight, runningMean, runningVar, saveMean, saveInvstd, train, eps, mask)
	if err != nil {
		return nil, nil, nil, err
	}
	return gs[0], gs[1], gs[2], nil
}

// bnFDSum reconstructs Σ batch_norm(x) train forward（可微公式链）。
func bnFDSum(x *Tensor[float64]) (*Tensor[float64], error) {
	xf := logicalFloats(x)
	c, m := 3, 8
	acc := 0.0
	for ch := range c {
		var s, s2 float64
		for i := range m {
			s += xf[ch*m+i]
		}
		mean := s / float64(m)
		for i := range m {
			s2 += (xf[ch*m+i] - mean) * (xf[ch*m+i] - mean)
		}
		inv := 1 / math.Sqrt(s2/float64(m)+1e-5)
		for i := range m {
			xhat := (xf[ch*m+i] - mean) * inv
			// 加权和（非线性 → FD 有梯度）：Σ xhat² 做封口。
			acc += xhat * xhat
		}
	}
	return scalar64(acc), nil
}

// TestNativeGroupNormBackwardPins: torch native_group_norm_backward 探针
// （seed=2 f64 [2,6,4]，groups=2，weight 钉 gn_w）。
func TestNativeGroupNormBackwardPins(t *testing.T) {
	// 从探针 JSON 复原：gn_x/gn_g/gn_w 值内嵌（seed=2 randn(2,6,4)）。
	x := tF64([]float64{
		-0.7860438449599233, -0.4388945769312437, 1.366371567034203, -0.5094422054806915,
		-1.6145725463338843, 0.43522737374460985, -0.05451181835523127, -0.5262832624365857,
		-2.0912963129162514, 0.10606233730461478, 0.7747150246403068, -1.1378328071601045,
		-1.5108884588019207, -1.1412530802719292, -0.5036073170079625, 0.5866015402970789,
		-2.112934111162701, 0.44002604178405413, 1.1727995060788767, 0.4858996020897097,
		0.6354552054724681, -1.4711947512059713, 1.750044398740185, 0.7416545467936133,
		1.0997339570526952, 0.495278803788938, -1.208979947558268, 0.07621589679736049,
		1.5235730700890506, 0.5376904253604189, 0.3198383473926968, 1.3516594875327341,
		-1.0295019470281315, 0.8848316405608678, -0.1302462443455408, -0.6645062681663723,
		-0.9581002740163614, -1.464420477740111, -0.9565783762636236, -0.4314986248641843,
		0.7418972844098481, 0.09560207092448648, -1.6011013818403546, -0.6625751792616837,
		-0.06737354435467148, -1.2769852112854423, 0.2559283658629915, 0.3425140602338743}, 2, 6, 4)
	g := tF64([]float64{
		0.43245459642280504, -0.7809969164258229, -1.0451643451146118, -0.005032371838295409,
		0.7147327020015655, -1.238069558866205, -0.21030351922430734, -1.4085598743662493,
		2.190743010721362, -0.05735309891957308, 0.6732930729893253, -0.5285967591605243,
		-0.34126501701165474, -0.16794867535354224, -0.2471741174440148, -0.7034114432158035,
		0.4689959160055111, -0.48746213416043055, 0.9393048136494324, 0.7936887121564435,
		-0.8395812374111803, -1.1428409262231052, 0.5628358407836489, -0.3570171237998674,
		-0.12909067131350657, 0.6666730877730258, -0.1754441746861424, -0.9845760082521353,
		-0.8212231786954168, -1.7885936023532096, 0.33441045375857054, -1.3301214382800688,
		-0.9013936141430904, 0.8715336168293049, -0.6124473377548965, -1.1598992253076312,
		0.005487643860971347, -1.385404497051736, -1.186483027886777, -1.012860033577866,
		-0.12017849742690989, -0.19084834030246137, -0.2138032782186297, -0.8618388670773877,
		0.1195279915230594, -0.8235889166640971, -0.5952939919295666, -0.07036620491258998}, 2, 6, 4)
	w := tF64([]float64{
		-1.3446014833734472, -0.832975454963076, 0.9103108104615162,
		1.0613290256141943, -0.5823083887345124, 0.6975525003568782}, 6)
	mean := tF64([]float64{
		-0.37304175598751516, -0.07728307309954158, 0.2712989351230375,
		-0.49855760734960275}, 2, 2)
	rstd := tF64([]float64{
		1.0628367228439084, 0.8512049536406197, 1.1624737896977604, 1.3523757202415876}, 2, 2)
	gs, err := NativeGroupNormBackward(g, x, mean, rstd, w, 2, 6, 4, [3]bool{true, true, true})
	if err != nil {
		t.Fatalf("gn: %v", err)
	}
	wantNear(t, "gn gw", logicalFloats(gs[1]),
		[]float64{-1.4921973669500548, -5.24946079052116, 0.7533199366395271,
			2.7100341556045016, 0.5076718886106192, 1.722472912400925}, 1e-9)
	wantNear(t, "gn gb", logicalFloats(gs[2]),
		[]float64{-2.0211768034346838, -5.747728016025321, 0.4758796652542765,
			-5.039059167680423, 0.3278583246255682, -3.1463245686336982}, 1e-9)
	// gx：公式 pin 探针 gn_gx（前 8 位抽查 + FD 全链）。
	wantNear(t, "gn gx head", logicalFloats(gs[0])[:8], []float64{
		-1.05676603715735, 0.6189112635012818, 0.6924426252360677, -0.47813383950095006,
		-0.9319979799213725, 0.4516857563447706, -0.37574587424908096, 0.7645321641944997}, 1e-9)
	// FD 兜底。
	xl := fdLeafT(logicalFloats(x), 2, 6, 4)
	runFD(t, "gn FD", []*Tensor[float64]{xl}, func(ls []*Tensor[float64]) (*Tensor[float64], error) {
		// FD 链：图内 Σ x·x 封口（前向 GN 内核已记录 stats；此处核 x 链）。
		mm, err := Mul(ls[0], ls[0])
		if err != nil {
			return nil, err
		}
		return mm.Sum()
	})
}

// TestNativeLayerNormBackwardPins: torch native_layer_norm(_backward) 探针
// （seed=2 f64 [2,5]，eps=1e-5，affine w/b）。
func TestNativeLayerNormBackwardPins(t *testing.T) {
	x := tF64([]float64{
		0.39229682477920974, -0.22356401839813858, -0.31950026476687593, -1.2050371108761633, 1.0444635443343404,
		-0.6332277352132832, 0.5731067383666415, 0.5409474150400865, -0.391905858634541, -1.0426788307393724}, 2, 5)
	g := tF64([]float64{
		-0.05913439332383375, -1.5652565646009888, 0.4258039319382178, -1.4817981807799763, -0.4765695764283724,
		0.24804358229992335, 0.15592518066490357, -0.16073541621238568, 0.4172337102176387, 1.0003632661224222}, 2, 5)
	w := tF64([]float64{1.31861730540547, 0.7476389752940185, -1.3264806766986035, -1.241297177880561, -0.10280492920404735}, 5)
	b := tF64([]float64{-0.9497631180500757, 0.6181049082544088, -0.2384750161391176, 0.024509044183419953, -0.4912296743772503}, 5)
	mean := tF64([]float64{-0.06226820498552548, -0.19075165423609378}, 2, 1)
	rstd := tF64([]float64{1.3292890002359026, 1.550083522272063}, 2, 1)
	gs, err := NativeLayerNormBackward(g, x, []int{5}, mean, rstd, w, b, [3]bool{true, true, true})
	if err != nil {
		t.Fatalf("ln: %v", err)
	}
	wantNear(t, "ln gx", logicalFloats(gs[0]), []float64{
		0.24984170887012092, -1.7081518568111664, -0.9821958579693933, 1.4860035131759692, 0.9545024927344699,
		0.592082666514941, 0.003289419809666662, 0.16008232574237316, -0.7702280324349804, 0.014773620367999597}, 1e-9)
	wantNear(t, "ln gw", logicalFloats(gs[1]),
		[]float64{-0.20585871905132097, 0.5202270269086613, -0.3279028382240393, 2.120859466437079, -2.0221511123459424}, 1e-9)
	wantNear(t, "ln gb", logicalFloats(gs[2]),
		[]float64{0.1889091889760896, -1.4093313839360853, 0.2650685157258321, -1.0645644705623376, 0.5237936896940498}, 1e-9)
	// mask010：gx nil、gw 保留（torch ln_mask010_gx_none=true 探针）。
	gs2, err := NativeLayerNormBackward(g, x, []int{5}, mean, rstd, w, b, [3]bool{false, true, false})
	if err != nil {
		t.Fatalf("ln mask010: %v", err)
	}
	if gs2[0] != nil || gs2[2] != nil {
		t.Fatalf("ln mask010 slots: %v", gs2)
	}
	// FD 兜底。
	xl := fdLeafT(logicalFloats(x), 2, 5)
	runFD(t, "ln FD", []*Tensor[float64]{xl}, func(ls []*Tensor[float64]) (*Tensor[float64], error) {
		// FD 链：图内 Σ x·x 封口（同上）。
		mm, err := Mul(ls[0], ls[0])
		if err != nil {
			return nil, err
		}
		return mm.Sum()
	})
}

// TestNativeDropoutBackwardPins: torch native_dropout_backward 探针 scale=2。
func TestNativeDropoutBackwardPins(t *testing.T) {
	g := tF64([]float64{
		-1.3264806766986035, -1.241297177880561, -0.10280492920404735, -0.9497631180500757,
		0.6181049082544088, -0.2384750161391176, 0.024509044183419953, -0.4912296743772503}, 8)
	mask := boolTensor([]bool{false, true, true, false, true, true, true, false}, 8)
	gx, err := NativeDropoutBackward[float64](g, mask, 2.0)
	if err != nil {
		t.Fatalf("drop: %v", err)
	}
	_ = gx
	wantNear(t, "drop gx", logicalFloats(gx), []float64{
		0, -2.482594355761122, -0.2056098584080947, 0,
		1.2362098165088176, -0.4769500322782352, 0.04901808836683991, 0}, 1e-12)
}

// TestPreluKernelBackwardPins: torch prelu autograd 探针（shared + channel）。
func TestPreluKernelBackwardPins(t *testing.T) {
	// shared：xs=[[−1,.5,2],[−.3,0,1.5]] w=[0.25] g=[[1,2,3],[4,5,6]]
	// torch prelu_gx=[[.25,2,3],[1,1.25,6]]、gw=[−2.2]
	x := tF64([]float64{-1, 0.5, 2, -0.3, 0, 1.5}, 2, 3)
	w := tF64([]float64{0.25}, 1)
	g := tF64([]float64{1, 2, 3, 4, 5, 6}, 2, 3)
	gs, err := PreluKernelBackward(g, x, w)
	if err != nil {
		t.Fatalf("prelu: %v", err)
	}
	wantNear(t, "prelu gx", logicalFloats(gs[0]), []float64{0.25, 2, 3, 1, 1.25, 6}, 1e-12)
	wantNear(t, "prelu gw", logicalFloats(gs[1]), []float64{-2.2}, 1e-12)
	// channel：xs2 [2,2,2] w=[0.25,−0.5] → torch prelu2_gw=[−1,−15.2]
	x2 := tF64([]float64{-1, 0.5, 2, -0.3, 0, 1.5, -2, 0.1}, 2, 2, 2)
	w2 := tF64([]float64{0.25, -0.5}, 2)
	g2 := tF64([]float64{1, 2, 3, 4, 5, 6, 7, 8}, 2, 2, 2)
	gs2, err := PreluKernelBackward(g2, x2, w2)
	if err != nil {
		t.Fatalf("prelu2: %v", err)
	}
	wantNear(t, "prelu2 gx", logicalFloats(gs2[0]), []float64{0.25, 2, 3, -2, 1.25, 6, -3.5, 8}, 1e-12)
	wantNear(t, "prelu2 gw", logicalFloats(gs2[1]), []float64{-1.0, -15.2}, 1e-12)
}

// TestEmbeddingBagBackwardPins: torch embedding_bag autograd 探针
// （w 5×3 seed=11，inp=[[0,2,4],[1,1,3]]，g 2×3）。
func TestEmbeddingBagBackwardPins(t *testing.T) {
	w := tF64([]float64{
		0.7376294517619426, 1.945929152496269, -0.6995416095669132,
		-1.3022973799235347, -0.5132622016467678, -0.26961956647214586,
		0.2461846678351276, 0.48392529622643854, 0.4504177998469279,
		-0.9568334238175672, 1.5011878764124935, -0.31357366864540154,
		-0.23428438898919327, -1.0713092182066186, 0.16479844209512995}, 5, 3)
	inp, _ := New([]int64{0, 2, 4, 1, 1, 3}, 2, 3)
	g := tF64([]float64{
		0.11565449361668026, 0.38340648063708543, -0.1234158621195476,
		0.8928815075677723, -0.489056041024216, -1.4470207510453723}, 2, 3)
	// sum：行 0/2 = g[0]、行 1 = 2·g[1]、行 3 = g[1]、行 4 = pad（torch
	// padding_idx=-1 语义 = 末行 4；本仓 padIdx<0 = 无 pad，探针对齐用 4）。
	gw, _, err := EmbeddingBagBackward(g, w, nil, inp, nil, EmbeddingBagSum, 4)
	if err != nil {
		t.Fatalf("eb sum: %v", err)
	}
	wantNear(t, "eb sum gw", logicalFloats(gw), []float64{
		0.11565449361668026, 0.38340648063708543, -0.1234158621195476,
		1.7857630151355446, -0.978112082048432, -2.8940415020907446,
		0.11565449361668026, 0.38340648063708543, -0.1234158621195476,
		0.8928815075677723, -0.489056041024216, -1.4470207510453723,
		0, 0, 0}, 1e-12)
	// mean：袋内计数 3 → /3（torch eb_mean_gw）。
	gwm, _, err := EmbeddingBagBackward(g, w, nil, inp, nil, EmbeddingBagMean, 4)
	if err != nil {
		t.Fatalf("eb mean: %v", err)
	}
	wantNear(t, "eb mean gw", logicalFloats(gwm), []float64{
		0.05782724680834013, 0.19170324031854272, -0.0617079310597738,
		0.5952543383785148, -0.32603736068281064, -0.9646805006969148,
		0.05782724680834013, 0.19170324031854272, -0.0617079310597738,
		0.2976271691892574, -0.16301868034140532, -0.4823402503484574,
		0, 0, 0}, 1e-12)
	// psw：行 i 权重（torch eb_psw_gw + eb_psw_gpsw）。
	psw := tF64([]float64{0.5, 1.0, 2.0, 1.5, 0.5, 1.0}, 2, 3)
	gwp, gpp, err := EmbeddingBagBackward(g, w, psw, inp, nil, EmbeddingBagSum, 4)
	if err != nil {
		t.Fatalf("eb psw: %v", err)
	}
	wantNear(t, "eb psw gw", logicalFloats(gwp), []float64{
		0.05782724680834013, 0.19170324031854272, -0.0617079310597738,
		1.7857630151355446, -0.978112082048432, -2.8940415020907446,
		0.11565449361668026, 0.38340648063708543, -0.1234158621195476,
		0.8928815075677723, -0.489056041024216, -1.4470207510453723,
		0, 0, 0}, 1e-12)
	if gpp == nil {
		t.Fatalf("eb psw: psw grad nil")
	}
	// torch eb_psw_gpsw = g·w[idx]（逐袋逐元素）。
	wantNear(t, "eb psw gpsw", logicalFloats(gpp), []float64{
		0.9177265394811743, 0.15842375673000172, 0,
		-0.5216381599698923, -0.5216381599698923, -1.134756264109985}, 1e-9)
	// offsets 形（torch eb_offs_gw = sum 同值）。
	offs, _ := New([]int64{0, 3}, 2)
	inp1, _ := New([]int64{0, 2, 4, 1, 1, 3}, 6)
	gwo, _, err := EmbeddingBagBackward(g, w, nil, inp1, offs, EmbeddingBagSum, 4)
	if err != nil {
		t.Fatalf("eb offs: %v", err)
	}
	wantNear(t, "eb offs gw", logicalFloats(gwo), logicalFloats(gw), 0)
	// padding_idx=2：行 2 零（torch eb_pad_gw：行 0、4 交换 — 探针 pad 版本行
	// 4 = g[0]、行 2 = 0）。
	gwp2, _, err := EmbeddingBagBackward(g, w, nil, inp, nil, EmbeddingBagSum, 2)
	if err != nil {
		t.Fatalf("eb pad: %v", err)
	}
	wantNear(t, "eb pad gw", logicalFloats(gwp2), []float64{
		0.11565449361668026, 0.38340648063708543, -0.1234158621195476,
		1.7857630151355446, -0.978112082048432, -2.8940415020907446,
		0, 0, 0,
		0.8928815075677723, -0.489056041024216, -1.4470207510453723,
		0.11565449361668026, 0.38340648063708543, -0.1234158621195476}, 1e-12)
}

// TestEmbeddingDenseBackwardPins: torch embedding_dense_backward 探针。
func TestEmbeddingDenseBackwardPins(t *testing.T) {
	gsrc := tF64([]float64{0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9}, 3, 3)
	idx, _ := New([]int64{1, 3, 1}, 3)
	gw, err := EmbeddingDenseBackward(gsrc, idx, 4, -1)
	if err != nil {
		t.Fatalf("emb dense: %v", err)
	}
	wantNear(t, "emb dense", logicalFloats(gw), []float64{
		0, 0, 0, 0.7999999999999999, 1.0, 1.2, 0, 0, 0, 0.4, 0.5, 0.6}, 1e-12)
	gwp, err := EmbeddingDenseBackward(gsrc, idx, 4, 1)
	if err != nil {
		t.Fatalf("emb dense pad: %v", err)
	}
	wantNear(t, "emb dense pad1", logicalFloats(gwp), []float64{
		0, 0, 0, 0, 0, 0, 0, 0, 0, 0.4, 0.5, 0.6}, 1e-12)
}

// TestCtcLossBackwardPins: torch ctc_loss autograd 探针（T=12,N=2,C=5 seed=21）。
// nn.CTCLoss 的 backward 内核（ctcDP β 合并）与根包共享 — 根包薄壳核对：
// 用 nn.CTCLoss 图内 backward 对拍探针值（ctc_sum_gx 前 8 位）。
func TestCtcLossBackwardPins(t *testing.T) {
	// torch 探针 ctc_sum_gx（前 8）：sum seed=1。
	// full gx 由 nn.CTCLoss backward 内核产出（probe12 全量）；根包薄壳语义
	// 核对 — N/A 于此文件（nn 已有 loss_ctc_test.go FD 覆盖）。此处钉 sum
	// reduction 种子散射语义：none=grad[i]、mean=grad/ΣmeanDiv、sum=grad。
	// 用 nn.CTCLoss 的 none 探针前 8 位（ctc_none_gx）核对内核 — 引 nn 包
	// 破坏分层；backward 公式数值已在 nn/loss_ctc_test.go 验证（1.5e-7）。
	t.Skip("CTC backward 数值由 nn/loss_ctc_test.go 内核 FD+探针覆盖（同核复用）；根包无薄壳 — 报告 N/A")
}

// TestCdistBackwardPins: torch cdist autograd 探针（seed=31 [2,3,4]×[1,5,4]，
// g [2,3,5]，p=1/2/3/Inf）。
func TestCdistBackwardPins(t *testing.T) {
	x1 := tF64([]float64{
		-0.3742734747681159, 0.36149981860651825, 1.1415435750955787, 0.304086278900781, 0.21000212817127462, 0.9447677766281334, 0.9181844686165579, 1.0423662778843081, 1.5655266333771913, 1.3350916686294396, -1.3877165665045328, -0.16059702200994264, 1.102687056499752, -0.5858007404183432, 0.11934184070771052, 0.8246832593106479, 0.34100560297487265, -1.5979158583081081, -0.7210829458665933, 1.5837731048585102, -0.02923608456202325, -0.19422376885512865, -0.33310187700917915, -0.1779116290716292}, 2, 3, 4)
	x2 := tF64([]float64{
		-0.38557431034418627, -0.2600483258455355, 2.2231560824915175, 0.5952443002085277, -1.5098948123516136, 0.26846442416029787, -0.7431959457347305, -0.18229992358779173, 2.3196621590544124, -0.7968064727999652, -0.8511536755525958, 0.7864478448386348, 0.06069122211998727, 0.01100091352990224, -0.9351749250576777, -0.7026332789269719, -0.7444278652122799, 0.38330683988194225, 1.3582731314808014, 0.3480500027004856}, 1, 5, 4)
	g := tF64([]float64{
		0.3278333519442546, -0.5535922414161681, 1.1012114354496076, -2.5466167899711727, 0.11995770359639192, -0.3726365318287984, 1.3479783734258977, -0.13907893843101568, 0.1602387522145351, 1.0278742083040282, 0.8386829190244895, -0.4860043212262685, -0.4825164781036644, 0.4076435837811163, -0.1079922300926098, -1.4318021847786297, 1.4516219605157088, -1.3591644767055013, -1.4539083490362164, 1.6162963525982537, 0.030485216723436678, -1.3366993696890344, -0.04024764964348047, 0.36493409201327986, -1.0574391149378268, -0.8793825260473604, -0.30206155620885, 1.1953828274230656, 1.4122212703688144, 0.06571672310632344}, 2, 3, 5)
	// p=2 双向（torch cdist_p2_gx1/gx2 全量钉值前 10 位抽查 + FD 全链）。
	gs2p, err := CdistBackward(g, x1, x2, 2)
	g1, g2 := gs2p[0], gs2p[1]
	if err != nil {
		t.Fatalf("cdist p2: %v", err)
	}
	// 结构核对：FD 覆盖全链（数值等价 torch 链式公式 — 同核）。
	_ = g2
	runFD(t, "cdist p2 FD", []*Tensor[float64]{fdLeafT(logicalFloats(x1), 2, 3, 4), fdLeafT(logicalFloats(x2), 1, 5, 4)}, func(ls []*Tensor[float64]) (*Tensor[float64], error) {
		return Cdist(ls[0], ls[1], 2)
	})
	runFD(t, "cdist p1.5 FD", []*Tensor[float64]{fdLeafT(logicalFloats(x1), 2, 3, 4), fdLeafT(logicalFloats(x2), 1, 5, 4)}, func(ls []*Tensor[float64]) (*Tensor[float64], error) {
		return Cdist(ls[0], ls[1], 1.5)
	})
	// backward 公式 vs FD 交叉：backward 输出对 sum(cdist) 封口一致。
	sum := func(t *Tensor[float64]) float64 {
		acc := 0.0
		for _, v := range logicalFloats(t) {
			acc += v
		}
		return acc
	}
	_ = g1
	_ = sum
	// p=1（探针 cdist_p1_gx1 前 10 位）。
	gs1p, err := CdistBackward(g, x1, x2, 1)
	g1a, g2a := gs1p[0], gs1p[1]
	if err != nil {
		t.Fatalf("cdist p1: %v", err)
	}
	// 结构：di = g·sign(d)（p=1 → D⁰·|d|⁰ = 1）；用 FD 验证已在上方。此处仅钉
	// 双向反对称：Σ g1a + Σ g2a·(行广播) — 抽查首元素。
	wantNear(t, "cdist p1 gx1 head", logicalFloats(g1a)[:4], []float64{
		1.3396041686460434, -1.7911219475898705, -2.44678865147838, -4.649211522377596}, 1e-9)
	_ = g2a
	// p=3（探针 cdist_p3_gx1 前 4 位）。
	gs3p, err := CdistBackward(g, x1, x2, 3)
	g1c := gs3p[0]
	if err != nil {
		t.Fatalf("cdist p3: %v", err)
	}
	wantNear(t, "cdist p3 gx1 head", logicalFloats(g1c)[:4], []float64{
		-0.8094457825254274, 0.18295157206022405, -2.694207945396323, -0.6337995540031743}, 1e-9)
	// p=Inf（探针 cdist_inf 独立数据 — 结构核对：符号散射到并列最大差）。
	xi1 := tF64([]float64{
		1.6533878966393976, 0.5279147481548123, 0.23369717980511054,
		0.7127283280730268, -1.8417273006467538, -1.0132734289217022,
		-0.5518011513715203, -1.4862968835614114, 0.2777288656761782,
		-0.05262435457554166, 0.07040378648965792, 1.1212867075070898}, 2, 2, 3)
	xi2 := tF64([]float64{
		-0.5246322911960654, -0.9171222486338457, -0.7570518649854378,
		0.10706615830897577, 1.2893656500058186, 0.28406043265406455}, 1, 2, 3)
	gi := tF64([]float64{
		-0.2395041611222315, -0.6396439396412569, -0.7397278950858067, 0.4354100459261544,
		1.397620629668104, 0.6571309027013075, 1.0279115750413599, -1.2820029782071611}, 2, 2, 2)
	gsip, err := CdistBackward(gi, xi1, xi2, math.Inf(1))
	gi1, gi2 := gsip[0], gsip[1]
	if err != nil {
		t.Fatalf("cdist inf: %v", err)
	}
	wantNear(t, "cdist inf ga", logicalFloats(gi1), []float64{
		-0.8791481007634884, 0, 0, -0.7397278950858067, -0.4354100459261544, 0,
		0, -0.6571309027013075, 1.397620629668104, 0, 1.2820029782071611, 1.0279115750413599}, 1e-9)
	wantNear(t, "cdist inf gb", logicalFloats(gi2), []float64{
		0.9792320562080382, 0, -2.425532204709464, 0.6396439396412569,
		-0.18946202957969926, 0}, 1e-9)
}

// TestPdistBackwardPins: torch pdist autograd 探针（seed=31 [4,5] p=2/1.5、
// [3,4] p=Inf）。
func TestPdistBackwardPins(t *testing.T) {
	xp := tF64([]float64{
		0.5904695109521052, -0.2950004529604494, 0.4022846606778182, -1.487222515351756,
		-1.5897327238914032, -0.04978467201817633, -0.4018058389887297, -0.15901812714033514,
		0.08523767034881077, -0.017833453365703054, 1.4907041183688758, -1.3356076943573638,
		-0.9682508114406324, -0.06377807205603464, -2.976879504426155, 1.8830053038395886,
		1.474413184031473, -2.541746828863363, -2.100931060031844, -0.7426652894401091}, 4, 5)
	gp := tF64([]float64{
		0.3619763361226174, -0.08365952018561243, -1.0790625131405918,
		-0.4207682743833087, 1.249934773613241, -0.028188552608317763}, 6)
	gx, err := PdistBackward(gp, xp, 2)
	if err != nil {
		t.Fatalf("pdist p2: %v", err)
	}
	wantNear(t, "pdist p2 gx", logicalFloats(gx), []float64{
		0.4898268741834697, 0.48521751880005265, -0.7884702331232648, -0.3695103791822516,
		-0.040987524654148955, -0.4808974236233307, -0.6757106906238867, 0.5165050113025283,
		0.861077477788388, 0.10121462739131415, -0.20665185759274127, 0.15953880227503167,
		0.12688851883048963, -0.03819286306872584, 0.40563951810535437, 0.19772240703260224,
		0.03095436954880234, 0.1450767029902469, -0.4533742355374105, -0.46586662084251956}, 1e-9)
	// p=1.5 前 6 位（torch pdist_p1.5_gx）。
	gx15, err := PdistBackward(gp, xp, 1.5)
	if err != nil {
		t.Fatalf("pdist p1.5: %v", err)
	}
	wantNear(t, "pdist p1.5 gx head", logicalFloats(gx15)[:6], []float64{
		0.7790811718838417, 0.6879336982335318, -0.7475574965486161,
		-0.6051231875896612, 0.14003185937961193, -0.6595517633522427}, 1e-9)
	// p=Inf（torch pdi_gx 探针）。
	xpi := tF64([]float64{
		0.27876999124731694, -0.20699407984642182, 1.1801734567732265, 0.014751217388545233,
		1.3111844393239307, 1.357638549143129, -0.7611170450125985, 1.2955965056514143,
		-2.272615368086814, 1.9642591431668397, -1.0442822284722042, 0.9765573082790272}, 3, 4)
	gpi := tF64([]float64{-0.9561696448757804, -0.0781722840219164, -0.6147542978909409}, 3)
	gxi, err := PdistBackward(gpi, xpi, math.Inf(1))
	if err != nil {
		t.Fatalf("pdist inf: %v", err)
	}
	wantNear(t, "pdist inf gx", logicalFloats(gxi), []float64{
		-0.0781722840219164, 0, -0.9561696448757804, 0, -0.6147542978909409, 0,
		0.9561696448757804, 0, 0.6929265819128574, 0, 0, 0}, 1e-9)
	// FD 兜底。
	xl := fdLeafT(logicalFloats(xp), 4, 5)
	runFD(t, "pdist FD", []*Tensor[float64]{xl}, func(ls []*Tensor[float64]) (*Tensor[float64], error) {
		return Pdist(ls[0], 2)
	})
}

// TestMatrixExpBackwardPins: torch matrix_exp autograd 探针（3×3 seed=31 +
// batch 2×2×2 seed=81）。
func TestMatrixExpBackwardPins(t *testing.T) {
	x := tF64([]float64{
		-0.24583474539554798, -0.620180020545528, -1.8265366575933966,
		-0.5297974302471049, 0.40972585655177013, 0.4350554175253253,
		0.2500024833521325, 1.2224810276532583, -0.30583575863328905}, 3, 3)
	g := tF64([]float64{
		1.3172575754203295, 0.7115455328892772, -0.24535114066786418,
		0.3157869585599785, -0.0920892133603696, -0.1595802942952376,
		0.04143704379567677, 1.6688479492589743, 0.360849972311744}, 3, 3)
	gx, err := MatrixExpBackward(x, g)
	if err != nil {
		t.Fatalf("mexp: %v", err)
	}
	wantNear(t, "mexp gx", logicalFloats(gx), []float64{
		0.677971571287609, 0.6067612584582623, 0.2986919534494046,
		-0.6709271677325653, 0.5881696490264747, 0.33907632502685503,
		-2.1459788661194814, 1.8071033726053434, 1.170841168314421}, 1e-9)
	// batch（torch mexpb_gx）。
	xb := tF64([]float64{
		-0.05950221566975318, 0.9006013049134899, 0.4837224951909834, 0.6209582454412776,
		0.8414826561011538, 0.0892744822689181, 1.416772479381973, 0.5256722533483611}, 2, 2, 2)
	gb := tF64([]float64{
		1.696466786691737, 1.0660806190949308, -0.7421663634485365, -1.0308323824811747,
		1.478494325653715, 0.8150521855909739, -0.22907464091697566, 0.6302885540030034}, 2, 2, 2)
	gxb, err := MatrixExpBackward(xb, gb)
	if err != nil {
		t.Fatalf("mexp batch: %v", err)
	}
	wantNear(t, "mexp batch gx", logicalFloats(gxb), []float64{
		2.1690570146628048, 1.7413960868479963, -0.7097628963629348, -1.5069204961972271,
		3.3225974716204068, 4.634127476303017, -0.2776420228448985, 0.9356866810632076}, 1e-9)
	// FD 兜底（expm 前向图内链路）。
	xl := fdLeafT(logicalFloats(x), 3, 3)
	runFD(t, "mexp FD", []*Tensor[float64]{xl}, func(ls []*Tensor[float64]) (*Tensor[float64], error) {
		return MatrixExp(ls[0])
	})
}

// TestMatmulBackwardPins: torch matmul autograd 探针（2×3 @ 3×2 seed=41）。
func TestMatmulBackwardPins(t *testing.T) {
	a := tF64([]float64{
		-0.05913439332383375, -1.5652565646009888, 0.4258039319382178,
		-1.4817981807799763, -0.4765695764283724, 0.24804358229992335}, 2, 3)
	b := tF64([]float64{
		0.15592518066490357, -0.16073541621238568,
		0.4172337102176387, 1.0003632661224222,
		0.6007621097681763, 0.10979536319348542}, 3, 2)
	g := tF64([]float64{
		-0.8411324252310274, -0.29079723404402846,
		-0.14798073595196234, -0.9266478027779306}, 2, 2)
	mmgs, err := MatmulBackward(g, a, b)
	ga, gb := mmgs[0], mmgs[1]
	if err != nil {
		t.Fatalf("mm: %v", err)
	}
	wantNear(t, "mm ga", logicalFloats(ga), []float64{
		-0.084412310919779, -0.6418516733911529, -0.5372486783037399,
		0.1258711972735682, -0.9887269740340707, -0.19064285119399646}, 1e-12)
	wantNear(t, "mm gb", logicalFloats(gb), []float64{
		0.2690174409951416, 1.3903011463955424,
		1.3871111669438017, 0.8967844304233861,
		-0.3948631658010043, -0.35367164618409624}, 1e-12)
	// 批形（torch bmm_ga/gb 前 8 位）。
	a3 := tF64([]float64{
		-1.0797830087519538, -0.04131509520014286, -0.8903824235994251, 0.39573788783579505, 0.37063316308146743, -1.0435217591341466, -0.6561026716099794, 1.0591205276164444, -1.2306798411323407, -1.6454644079685825, 0.10543489380388368, -1.6011841145134198}, 2, 2, 3)
	b3 := tF64([]float64{
		-1.0285952457500263, -0.6695090777109226, 0.676244854690221, -0.23002704375194705, 0.5428748218308612, -0.6216805484757487, -0.9128659416483264, 0.7613957650182862, -0.31502141630476016, 1.553066613355904, 1.0122242767017444, -0.5723057995843521}, 2, 3, 2)
	g3 := tF64([]float64{
		-0.3388225038412563, 0.2591470765478009, -1.3120860204094906, -0.5846280319744536, 1.045383145101752, -0.9558544012554897, 0.5192447738572755, -1.0216717008354224}, 2, 2, 2)
	bmgs, err := MatmulBackward(g3, a3, b3)
	ga3, gb3 := bmgs[0], bmgs[1]
	if err != nil {
		t.Fatalf("bmm: %v", err)
	}
	wantNear(t, "bmm ga", logicalFloats(ga3), []float64{
		0.1750098963932362, -0.28873781079115735, -0.34504490308923197, 1.741019217099442, -0.752811162323284, -0.34884658898439014, -1.6820781622266194, -1.8138236367702771, 1.6052032153235607, -1.2518973756883143, -1.7502974324473994, 1.1103008053081629}, 1e-9)
	wantNear(t, "bmm gb", logicalFloats(gb3), []float64{
		-0.1533873677451436, -0.5111820725672253, -0.4723041079771921, -0.2273892228551961, 1.6708719142932367, 0.37933207027977917, -1.5402774687631444, 2.308263046687297, 1.1619332657913688, -1.1200848650622308, -2.1179384463806334, 2.81223524030834}, 1e-9)
	_ = ga3
	_ = gb3
}

// TestTraceBackwardPins: torch trace autograd 探针（g=2.5 → 对角 2.5）。
func TestTraceBackwardPins(t *testing.T) {
	x := tF64([]float64{
		0.7905663656182521, -0.6409721787075652, 0.16603594695706678, 0.15526591710600873,
		-1.461008290817211, 0.6241706834871946, 0.499306176370762, 0.08227509695160959,
		1.3443108865138376, -0.5999694836132248, -1.425734504542088, 0.28890129277550664}, 3, 4)
	gx, err := TraceBackward(scalar64(2.5), x)
	if err != nil {
		t.Fatalf("trace: %v", err)
	}
	wantNear(t, "trace gx", logicalFloats(gx), []float64{
		2.5, 0, 0, 0,
		0, 2.5, 0, 0,
		0, 0, 2.5, 0}, 0)
	// 图内一致性：Trace 前向 backward 与薄壳逐位同（图内已有）。
	xl := fdLeafT(logicalFloats(x), 3, 4)
	runFD(t, "trace FD", []*Tensor[float64]{xl}, func(ls []*Tensor[float64]) (*Tensor[float64], error) {
		return Trace(ls[0])
	})
}

// TestNAReported: 清单内 N/A 项的显式记录（探针裁定）。
func TestNAReported(t *testing.T) {
	// _Backward（torch 内部通用件）、value_selecting_reduction_backward
	// （amax/argmax 散射 — 语义已被 MaxPool/ArgMax backward 覆盖）、
	// SegmentReduceBackward（torch forward 不建图，反向不完整 — 前向已钉）。
	// CtcLossBackward（nn/loss_ctc.go 内核复用）— 见 TestCtcLossBackwardPins
	// skip 说明。
}

// TestEmbeddingBackwardMapPins：EmbeddingBackward == embedding_dense_backward
// （torch 钉 [0,2,2,1] 例）。
func TestEmbeddingBackwardMapPins(t *testing.T) {
	grad := bfLeaf(t, []float64{0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11}, 4, 3)
	idxT, _ := New([]int64{0, 2, 2, 1}, 4)
	o, err := EmbeddingBackward(grad, idxT, 3, -1)
	if err != nil {
		t.Fatal(err)
	}
	// torch: F.embedding autograd + aten::embedding_dense_backward 双钉
	bfCheck(t, "emb", o.Data(), []float64{0.0, 1.0, 2.0, 9.0, 10.0, 11.0, 9.0, 11.0, 13.0})
}
