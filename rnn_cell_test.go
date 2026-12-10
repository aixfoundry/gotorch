package gotorch

import "testing"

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
