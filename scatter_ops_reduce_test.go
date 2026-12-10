package gotorch

import (
	"slices"
	"testing"
)

// ScatterReduce 钉值来源：真 torch 2.12.1+cu130 探针（W38 会话，2026-12）。
// forward: inp=[5,6,7], idx=[0,1,2,0], src=[1,2,3,4] 及 2-D/untouched 变体;
// backward: 同输入 seed=ones 的 autograd 梯度，逐 reduce × includeSelf 钉死。

func TestScatterReduceForwardPins(t *testing.T) {
	x, _ := New([]float64{5, 6, 7}, 3)
	ind, _ := New([]int64{0, 1, 2, 0}, 4)
	src, _ := New([]float64{1, 2, 3, 4}, 4)
	cases := []struct {
		reduce     string
		incT, incF []float64
	}{
		// torch: sum inc T [10,8,10] F [5,2,3]
		{"sum", []float64{10, 8, 10}, []float64{5, 2, 3}},
		// torch: prod inc T [20,12,21] F [4,2,3]
		{"prod", []float64{20, 12, 21}, []float64{4, 2, 3}},
		// torch: min inc T=F [1,2,3]
		{"min", []float64{1, 2, 3}, []float64{1, 2, 3}},
		// torch: max inc T [5,6,7] F [4,2,3]
		{"max", []float64{5, 6, 7}, []float64{4, 2, 3}},
		// torch: mean inc T [10/3,4,5] F [2.5,2,3]
		{"mean", []float64{10.0 / 3, 4, 5}, []float64{2.5, 2, 3}},
	}
	for _, tt := range cases {
		o1, err := ScatterReduce(x, 0, ind, src, tt.reduce, true)
		if err != nil {
			t.Fatalf("%s: %v", tt.reduce, err)
		}
		if !approxF(o1.Data(), tt.incT, 1e-12) {
			t.Fatalf("%s incT %v", tt.reduce, o1.Data())
		}
		o2, _ := ScatterReduce(x, 0, ind, src, tt.reduce, false)
		if !approxF(o2.Data(), tt.incF, 1e-12) {
			t.Fatalf("%s incF %v", tt.reduce, o2.Data())
		}
	}
	// dup index mean: torch inp=[10] idx=[0,0,0] src=[1,2,3]:
	// inc T (10+1+2+3)/4=4.0, inc F (1+2+3)/3=2.0
	x1, _ := New([]float64{10}, 1)
	i1, _ := New([]int64{0, 0, 0}, 3)
	s1, _ := New([]float64{1, 2, 3}, 3)
	m1, _ := ScatterReduce(x1, 0, i1, s1, "mean", true)
	if !approxF(m1.Data(), []float64{4}, 1e-12) {
		t.Fatalf("mean dup incT %v", m1.Data())
	}
	m2, _ := ScatterReduce(x1, 0, i1, s1, "mean", false)
	if !approxF(m2.Data(), []float64{2}, 1e-12) {
		t.Fatalf("mean dup incF %v", m2.Data())
	}
	// untouched positions keep x (torch pin: [100,6,7], idx=[1,1], src=[2,4]):
	// sum incF [100,6,7], min incF [100,2,7], max incF [100,4,7],
	// prod incF [100,8,7], mean incF [100,3,7]
	xu, _ := New([]float64{100, 6, 7}, 3)
	iu, _ := New([]int64{1, 1}, 2)
	su, _ := New([]float64{2, 4}, 2)
	untouched := map[string][]float64{
		"sum": {100, 6, 7}, "prod": {100, 8, 7}, "min": {100, 2, 7},
		"max": {100, 4, 7}, "mean": {100, 3, 7},
	}
	for red, want := range untouched {
		o, err := ScatterReduce(xu, 0, iu, su, red, false)
		if err != nil {
			t.Fatalf("%s: %v", red, err)
		}
		if !approxF(o.Data(), want, 1e-12) {
			t.Fatalf("%s untouched %v", red, o.Data())
		}
	}
	// 2-D along dim=1 (torch pin: inp=[[5,6,7],[8,9,10]],
	// idx=[[0,1,2],[2,2,2]], src=[[1,2,3],[4,5,6]]):
	// sum incF [[1,2,3],[8,9,15]], max incF [[1,2,3],[8,9,6]],
	// mean incF [[1,2,3],[8,9,5]]
	x2, _ := New([]float64{5, 6, 7, 8, 9, 10}, 2, 3)
	i2, _ := New([]int64{0, 1, 2, 2, 2, 2}, 2, 3)
	s2, _ := New([]float64{1, 2, 3, 4, 5, 6}, 2, 3)
	twoD := map[string][]float64{
		"sum": {1, 2, 3, 8, 9, 15}, "max": {1, 2, 3, 8, 9, 6},
		"mean": {1, 2, 3, 8, 9, 5},
	}
	for red, want := range twoD {
		o, err := ScatterReduce(x2, 1, i2, s2, red, false)
		if err != nil {
			t.Fatalf("2d %s: %v", red, err)
		}
		if !approxF(o.Data(), want, 1e-12) {
			t.Fatalf("2d %s %v", red, o.Data())
		}
	}
	// method form equality
	mm, _ := x.ScatterReduce(0, ind, src, "sum", true)
	mf, _ := ScatterReduce(x, 0, ind, src, "sum", true)
	if !slices.Equal(mm.Data(), mf.Data()) {
		t.Fatal("ScatterReduce dual form mismatch")
	}
}

func TestScatterReduceBackwardPins(t *testing.T) {
	// torch autograd pins (seed ones):
	// sum incT: dinp [1,1,1] dsrc [1,1,1,1]; sum incF: dinp [0,0,0] dsrc [1,1,1,1]
	// max incT: dinp [1,1,1] dsrc [0,0,0,0]; max incF: dinp [0,0,0] dsrc [0,1,1,1]
	// min incT: dinp [0,0,0] dsrc [1,1,1,0]; min incF: dinp [0,0,0] dsrc [1,1,1,0]
	// mean incT: dinp [1/3,1/2,1/2] dsrc [1/3,1/2,1/2,1/3]
	// mean incF: dinp [0,0,0] dsrc [0.5,1,1,0.5]
	// prod incT: dinp [4,2,3] dsrc [20,6,7,5]; prod incF: dinp [0,0,0] dsrc [4,1,1,1]
	x, _ := New([]float64{5, 6, 7}, 3)
	ind, _ := New([]int64{0, 1, 2, 0}, 4)
	src, _ := New([]float64{1, 2, 3, 4}, 4)
	cases := []struct {
		reduce       string
		dinpT, dsrcT []float64
		dinpF, dsrcF []float64
	}{
		{"sum", []float64{1, 1, 1}, []float64{1, 1, 1, 1}, []float64{0, 0, 0}, []float64{1, 1, 1, 1}},
		{"max", []float64{1, 1, 1}, []float64{0, 0, 0, 0}, []float64{0, 0, 0}, []float64{0, 1, 1, 1}},
		{"min", []float64{0, 0, 0}, []float64{1, 1, 1, 0}, []float64{0, 0, 0}, []float64{1, 1, 1, 0}},
		{"mean", []float64{1.0 / 3, 0.5, 0.5}, []float64{1.0 / 3, 0.5, 0.5, 1.0 / 3}, []float64{0, 0, 0}, []float64{0.5, 1, 1, 0.5}},
		{"prod", []float64{4, 2, 3}, []float64{20, 6, 7, 5}, []float64{0, 0, 0}, []float64{4, 1, 1, 1}},
	}
	for _, tt := range cases {
		for _, inc := range []bool{true, false} {
			a, _ := New(append([]float64{}, x.Data()...), 3)
			b, _ := New(append([]float64{}, src.Data()...), 4)
			_ = a.SetRequiresGrad(true)
			_ = b.SetRequiresGrad(true)
			out, err := ScatterReduce(a, 0, ind, b, tt.reduce, inc)
			if err != nil {
				t.Fatalf("%s inc=%v: %v", tt.reduce, inc, err)
			}
			seed, _ := New([]float64{1, 1, 1}, 3)
			if err := out.Backward(seed); err != nil {
				t.Fatalf("%s inc=%v backward: %v", tt.reduce, inc, err)
			}
			wantDinp, wantDsrc := tt.dinpT, tt.dsrcT
			if !inc {
				wantDinp, wantDsrc = tt.dinpF, tt.dsrcF
			}
			if !approxF(a.Grad().Data(), wantDinp, 1e-12) {
				t.Fatalf("%s inc=%v dinp %v want %v", tt.reduce, inc, a.Grad().Data(), wantDinp)
			}
			if !approxF(b.Grad().Data(), wantDsrc, 1e-12) {
				t.Fatalf("%s inc=%v dsrc %v want %v", tt.reduce, inc, b.Grad().Data(), wantDsrc)
			}
		}
	}
	// dup sum incT: torch inp=[10] idx=[0,0,0] src=[1,2,3] -> dinp [1] dsrc [1,1,1]
	a, _ := New([]float64{10}, 1)
	b, _ := New([]float64{1, 2, 3}, 3)
	_ = a.SetRequiresGrad(true)
	_ = b.SetRequiresGrad(true)
	i0, _ := New([]int64{0, 0, 0}, 3)
	out, _ := ScatterReduce(a, 0, i0, b, "sum", true)
	seed, _ := New([]float64{1}, 1)
	_ = out.Backward(seed)
	if !approxF(b.Grad().Data(), []float64{1, 1, 1}, 1e-12) {
		t.Fatalf("dup sum dsrc %v", b.Grad().Data())
	}
}

func TestScatterReduceFD(t *testing.T) {
	// FD across sum/max/min/mean with dup + untouched positions; prod uses
	// all-nonzero inputs (quotient rule divides by src values).
	data := []float64{0.7, 1.3, 0.4, 0.9}
	ind, _ := New([]int64{0, 1, 1, 2}, 4)
	srcData := []float64{0.2, 0.5, 0.3, 0.6}
	for _, red := range []string{"sum", "mean", "prod"} {
		for _, inc := range []bool{true, false} {
			a := fdLeafT(data, 4)
			b := fdLeafT(srcData, 4)
			runFDAll(t, red+map[bool]string{true: "T", false: "F"}[inc], []*Tensor[float64]{a, b},
				func(ls []*Tensor[float64]) (*Tensor[float64], error) {
					return ScatterReduce(ls[0], 0, ind, ls[1], red, inc)
				})
		}
	}
	// max/min FD with non-degenerate gaps (winner strictly unique)
	for _, red := range []string{"max", "min"} {
		a := fdLeafT(data, 4)
		b := fdLeafT(srcData, 4)
		runFDAll(t, red, []*Tensor[float64]{a, b},
			func(ls []*Tensor[float64]) (*Tensor[float64], error) {
				return ScatterReduce(ls[0], 0, ind, ls[1], red, true)
			})
	}
}

func TestScatterReduceErrors(t *testing.T) {
	x, _ := New([]float64{1, 2, 3}, 3)
	ind, _ := New([]int64{0, 1}, 2)
	src, _ := New([]float64{1, 2}, 2)
	// torch: reduce argument must be either sum, prod, mean, amax or amin
	if _, err := ScatterReduce(x, 0, ind, src, "avg", true); err == nil {
		t.Fatal("want bad reduce error")
	}
	if _, err := ScatterReduce(x, 0, ind, src, "", true); err == nil {
		t.Fatal("want empty reduce error")
	}
	// torch: index 5 is out of bounds
	bad, _ := New([]int64{5}, 1)
	s1, _ := New([]float64{1}, 1)
	if _, err := ScatterReduce(x, 0, bad, s1, "sum", true); err == nil {
		t.Fatal("want oob index error")
	}
	// dim out of range
	if _, err := ScatterReduce(x, 3, ind, src, "sum", true); err == nil {
		t.Fatal("want dim error")
	}
	// src shape mismatch
	s2, _ := New([]float64{1, 2, 3}, 3)
	if _, err := ScatterReduce(x, 0, ind, s2, "sum", true); err == nil {
		t.Fatal("want src shape error")
	}
}

// TestScatterReduceInplace: 探针 ones(3,5) idx=[[0],[1],[2]] src=2 fill →
// sum inc_self → 对角位 3、返回 self。
func TestScatterReduceInplace(t *testing.T) {
	x := mfF(t, []float64{1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1}, 3, 5)
	idx, _ := New([]int64{0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 2, 2, 2, 2, 2}, 3, 5)
	src := mfF(t, []float64{2, 0, 0, 0, 0, 2, 0, 0, 0, 0, 2, 0, 0, 0, 0}, 3, 5)
	ret, err := x.ScatterReduceInplace(0, idx, src, "sum", true)
	if err != nil || ret != x {
		t.Fatalf("self=%v err=%v", ret == x, err)
	}
	// 探针 sum inc_self [[3,1,1,1,1],[3,...],[3,...]]。
	if !slices.Equal(x.Data(), []float64{3, 1, 1, 1, 1, 3, 1, 1, 1, 1, 3, 1, 1, 1, 1}) {
		t.Fatalf("scatter_reduce_ %v", x.Data())
	}
	// sum 精确钉值（1-D 探针）：ones(3) idx=[0,1,1] src=[5,6,7] amax inc →
	// [5,7,1]。
	y := mfF(t, []float64{1, 1, 1}, 3)
	yidx := mfIdx(t, []int64{0, 1, 1}, 3)
	ysrc := mfF(t, []float64{5, 6, 7}, 3)
	if _, err := y.ScatterReduceInplace(0, yidx, ysrc, "max", true); err != nil {
		t.Fatal(err)
	}
	if !slices.Equal(y.Data(), []float64{5, 7, 1}) {
		t.Fatalf("scatter_reduce_ amax %v", y.Data())
	}
}
