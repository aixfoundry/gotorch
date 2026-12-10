package gotorch

import (
	"errors"
	"math"
	"slices"
	"strings"
	"testing"
)

func TestMatMul(t *testing.T) {
	t.Run("2D x 2D f32", func(t *testing.T) {
		a, _ := New([]float32{1, 2, 3, 4}, 2, 2) // [[1,2],[3,4]]
		b, _ := New([]float32{5, 6, 7, 8}, 2, 2) // [[5,6],[7,8]]
		c, err := MatMul(a, b)
		if err != nil {
			t.Fatal(err)
		}
		want := []float32{19, 22, 43, 50}
		if !approxF(c.Data(), want, 1e-6) || c.Shape()[0] != 2 {
			t.Fatalf("got %v shape %v want %v", c.Data(), c.Shape(), want)
		}
	})
	t.Run("2D x 2D f64", func(t *testing.T) {
		a, _ := New([]float64{1, 2, 3, 4, 5, 6}, 2, 3)
		b, _ := New([]float64{7, 8, 9, 10, 11, 12}, 3, 2)
		c, _ := MatMul(a, b)
		want := []float64{58, 64, 139, 154}
		if !approxF(c.Data(), want, 1e-6) {
			t.Fatalf("got %v want %v", c.Data(), want)
		}
	})
	t.Run("1D x 1D dot", func(t *testing.T) {
		a, _ := New([]float64{1, 2, 3}, 3)
		b, _ := New([]float64{4, 5, 6}, 3)
		c, _ := MatMul(a, b)
		if v, _ := c.Item(); v != 32 {
			t.Fatalf("dot %v want 32", v)
		}
		if len(c.Shape()) != 0 {
			t.Fatalf("dot shape %v want 0-dim", c.Shape())
		}
	})
	t.Run("2D x 1D", func(t *testing.T) {
		a, _ := New([]float64{1, 2, 3, 4}, 2, 2)
		b, _ := New([]float64{5, 6}, 2)
		c, _ := MatMul(a, b)
		want := []float64{17, 39}
		if !approxF(c.Data(), want, 1e-6) || len(c.Shape()) != 1 {
			t.Fatalf("got %v shape %v want %v", c.Data(), c.Shape(), want)
		}
	})
	t.Run("1D x 2D", func(t *testing.T) {
		a, _ := New([]float64{5, 6}, 2)
		b, _ := New([]float64{1, 2, 3, 4}, 2, 2)
		c, _ := MatMul(a, b)
		want := []float64{23, 34}
		if !approxF(c.Data(), want, 1e-6) || len(c.Shape()) != 1 {
			t.Fatalf("got %v shape %v", c.Data(), c.Shape())
		}
	})
	t.Run("batch 3D x 3D", func(t *testing.T) {
		// 两个 2x2 批
		a, _ := New([]float64{1, 2, 3, 4, 5, 6, 7, 8}, 2, 2, 2)
		b, _ := New([]float64{1, 0, 0, 1, 0, 1, 1, 0}, 2, 2, 2)
		c, _ := MatMul(a, b)
		// 批0: A·I = A；批1: A·[[0,1],[1,0]] = 列交换
		want := []float64{1, 2, 3, 4, 6, 5, 8, 7}
		if !approxF(c.Data(), want, 1e-6) || c.Shape()[0] != 2 {
			t.Fatalf("got %v shape %v want %v", c.Data(), c.Shape(), want)
		}
	})
	t.Run("batch broadcast 3D x 2D", func(t *testing.T) {
		a, _ := New([]float64{1, 2, 3, 4, 5, 6, 7, 8}, 2, 2, 2)
		b, _ := New([]float64{1, 0, 0, 1}, 2, 2) // I
		c, _ := MatMul(a, b)
		want := []float64{1, 2, 3, 4, 5, 6, 7, 8}
		if !approxF(c.Data(), want, 1e-6) {
			t.Fatalf("got %v", c.Data())
		}
	})
	t.Run("transposed input no copy", func(t *testing.T) {
		a, _ := New([]float64{1, 2, 3, 4, 5, 6}, 2, 3) // A^T 作为左操作数
		at, _ := a.T()                                 // [3,2]
		b, _ := New([]float64{1, 0, 1, 0, 1, 0}, 2, 3) // [[1,0,1],[0,1,0]]
		c, _ := MatMul(at, b)
		// at=[[1,4],[2,5],[3,6]]；行 i · col j of b=[[1,0,1],[0,1,0]]
		want := []float64{1, 4, 1, 2, 5, 2, 3, 6, 3}
		if !approxF(c.Data(), want, 1e-6) || c.Shape()[0] != 3 {
			t.Fatalf("got %v want %v", c.Data(), want)
		}
	})
	t.Run("MM", func(t *testing.T) {
		a, _ := New([]float64{1, 2, 3, 4}, 2, 2)
		c, err := MM(a, a)
		if err != nil {
			t.Fatal(err)
		}
		want := []float64{7, 10, 15, 22}
		if !approxF(c.Data(), want, 1e-6) {
			t.Fatalf("got %v want %v", c.Data(), want)
		}
	})
	t.Run("shape mismatch errors", func(t *testing.T) {
		a, _ := New([]float64{1, 2, 3}, 1, 3)
		b, _ := New([]float64{1, 2}, 2, 1)
		if _, err := MatMul(a, b); err == nil {
			t.Fatal("3x2 must error")
		}
		one, _ := New([]float64{1, 2, 3}, 3)
		one2, _ := New([]float64{1, 2}, 2)
		if _, err := MatMul(one, one2); err == nil {
			t.Fatal("dot 3 vs 2 must error")
		}
		v, _ := New([]float64{1, 2, 3, 4}, 2, 2)
		if _, err := MM(v, one); err == nil {
			t.Fatal("mm 1D must error")
		}
	})
}

func BenchmarkMatMul(b *testing.B) {
	a, _ := Zeros[float64](256, 256)
	x, _ := Zeros[float64](256, 256)
	for b.Loop() {
		_, _ = MatMul(a, x)
	}
}

func TestDotAddMM(t *testing.T) {
	t.Run("dot", func(t *testing.T) {
		a, _ := New([]float64{1, 2, 3}, 3)
		b, _ := New([]float64{4, 5, 6}, 3)
		d, err := Dot(a, b)
		if err != nil {
			t.Fatal(err)
		}
		if v, _ := d.Item(); v != 32 || len(d.Shape()) != 0 {
			t.Fatalf("dot %v shape %v", v, d.Shape())
		}
	})
	t.Run("dot errors", func(t *testing.T) {
		a, _ := New([]float64{1, 2, 3}, 3)
		b, _ := New([]float64{4, 5}, 2)
		if _, err := Dot(a, b); err == nil {
			t.Fatal("dot length mismatch must error")
		}
		m, _ := New([]float64{1, 2, 3, 4}, 2, 2)
		if _, err := Dot(m, a); err == nil {
			t.Fatal("dot 2D must error")
		}
	})
	t.Run("addmm", func(t *testing.T) {
		m1, _ := New([]float64{1, 2, 3, 4}, 2, 2)
		m2, _ := New([]float64{5, 6, 7, 8}, 2, 2)
		in, _ := New([]float64{1, 1, 1, 1}, 2, 2)
		out, err := AddMM(2, 3, m1, m2, in)
		if err != nil {
			t.Fatal(err)
		}
		// mm = [[19,22],[43,50]]; out = 2*1 + 3*mm.
		want := []float64{59, 68, 131, 152}
		if !approxF(out.Data(), want, 1e-9) {
			t.Fatalf("addmm %v want %v", out.Data(), want)
		}
	})
	t.Run("addmm scalar input", func(t *testing.T) {
		m1, _ := New([]float64{1, 2, 3, 4}, 2, 2)
		m2, _ := New([]float64{1, 0, 0, 1}, 2, 2)
		in, _ := New([]float64{10})
		out, err := AddMM(1, 1, m1, m2, in)
		if err != nil {
			t.Fatal(err)
		}
		if !approxF(out.Data(), []float64{11, 12, 13, 14}, 1e-9) {
			t.Fatalf("addmm scalar %v", out.Data())
		}
	})
}

func TestFDMatMulExtra(t *testing.T) {
	t.Run("dot", func(t *testing.T) {
		a := fdLeafT([]float64{0.3, -1.1, 2.2}, 3)
		b := fdLeafT([]float64{0.7, 0.4, -0.9}, 3)
		runFDAll(t, "dot", []*Tensor[float64]{a, b}, func(ls []*Tensor[float64]) (*Tensor[float64], error) {
			return Dot(ls[0], ls[1])
		})
	})
	t.Run("addmm", func(t *testing.T) {
		m1 := fdLeafT([]float64{0.3, -1.1, 2.2, 0.8, 1.5, 0.6}, 2, 3)
		m2 := fdLeafT([]float64{0.7, 0.4, -0.9, 1.3, 0.2, 0.5}, 3, 2)
		in := fdLeafT([]float64{0.5, -0.2, 1.1, 0.9}, 2, 2)
		runFDAll(t, "addmm", []*Tensor[float64]{m1, m2, in}, func(ls []*Tensor[float64]) (*Tensor[float64], error) {
			return AddMM(0.5, 1.5, ls[0], ls[1], ls[2])
		})
	})
	t.Run("addmm scalar input", func(t *testing.T) {
		m1 := fdLeafT([]float64{0.3, -1.1, 2.2, 0.8, 1.5, 0.6}, 2, 3)
		m2 := fdLeafT([]float64{0.7, 0.4, -0.9, 1.3, 0.2, 0.5}, 3, 2)
		in := fdLeafT([]float64{0.5})
		runFDAll(t, "addmmScalar", []*Tensor[float64]{m1, m2, in}, func(ls []*Tensor[float64]) (*Tensor[float64], error) {
			return AddMM(0.7, 1.2, ls[0], ls[1], ls[2])
		})
	})
}

func TestAddMVForward(t *testing.T) {
	in, _ := New([]float64{1, 1}, 2)
	mat, _ := New([]float64{1, 2, 3, 4}, 2, 2)
	vec, _ := New([]float64{1, 1}, 2)
	out, err := AddMV(in, mat, vec, 1, 2)
	if err != nil {
		t.Fatal(err)
	}
	if !approxF(out.Data(), []float64{7, 15}, 0) {
		t.Fatalf("addmv %v", out.Data())
	}
}

func TestFDAddMVOuter(t *testing.T) {
	t.Run("addmv", func(t *testing.T) {
		in := fdLeafT([]float64{0.3, -1.1}, 2)
		mat := fdLeafT([]float64{0.1, 0.9, 0.3, 0.4}, 2, 2)
		vec := fdLeafT([]float64{0.7, 0.5}, 2)
		runFDAll(t, "addmv", []*Tensor[float64]{in, mat, vec}, func(ls []*Tensor[float64]) (*Tensor[float64], error) {
			return AddMV(ls[0], ls[1], ls[2], 1.5, 2.5)
		})
	})
	t.Run("addmvScalarInput", func(t *testing.T) {
		in := fdLeafT([]float64{0.7})
		mat := fdLeafT([]float64{0.1, 0.9, 0.3, 0.4}, 2, 2)
		vec := fdLeafT([]float64{0.7, 0.5}, 2)
		runFDAll(t, "addmvScalar", []*Tensor[float64]{in, mat, vec}, func(ls []*Tensor[float64]) (*Tensor[float64], error) {
			return AddMV(ls[0], ls[1], ls[2], 1, 1)
		})
	})
	t.Run("outer", func(t *testing.T) {
		a := fdLeafT([]float64{0.3, -1.1, 0.8}, 3)
		b := fdLeafT([]float64{0.7, 0.5}, 2)
		runFDAll(t, "outer", []*Tensor[float64]{a, b}, func(ls []*Tensor[float64]) (*Tensor[float64], error) {
			return Outer(ls[0], ls[1])
		})
	})
}

func TestOuterForward(t *testing.T) {
	a, _ := New([]float64{1, 2}, 2)
	b, _ := New([]float64{3, 4}, 2)
	out, err := Outer(a, b)
	if err != nil {
		t.Fatal(err)
	}
	if !approxF(out.Data(), []float64{3, 4, 6, 8}, 0) {
		t.Fatalf("outer %v", out.Data())
	}
}

func TestAddMVOuterErrors(t *testing.T) {
	in, _ := New([]float64{1, 1}, 2)
	mat, _ := New([]float64{1, 2, 3, 4}, 2, 2)
	vec, _ := New([]float64{1, 1, 1}, 3)
	if _, err := AddMV(in, mat, vec, 1, 1); err == nil {
		t.Fatal("addmv mat@vec mismatch must error")
	}
	m1, _ := New([]float64{1, 2}, 2)
	if _, err := AddMV(in, m1, vec, 1, 1); err == nil {
		t.Fatal("addmv non-2-D mat must error")
	}
	m2, _ := New([]float64{1, 2, 3, 4}, 2, 2)
	if _, err := Outer(m2, m1); err == nil {
		t.Fatal("outer non-1-D must error")
	}
}

// torch: torch.bmm([[[1,2],[3,4]]], [[[5,6],[7,8]]]) = [[[19,22],[43,50]]]；
// int64 同值。梯度 FD 对照。

// TestBmmPins torch.bmm([[[1,2],[3,4]]], [[[5,6],[7,8]]]) = [[[19,22],[43,50]]]；
// int64 同值。梯度 FD 对照。
func TestBmmPins(t *testing.T) {
	a, _ := New([]float64{1, 2, 3, 4}, 1, 2, 2)
	b, _ := New([]float64{5, 6, 7, 8}, 1, 2, 2)
	got, err := Bmm(a, b)
	if err != nil {
		t.Fatalf("Bmm: %v", err)
	}
	want := []float64{19, 22, 43, 50}
	for i, w := range want {
		if math.Abs(flatValue(got, i)-w) > 1e-12 {
			t.Errorf("Bmm[%d] = %v, want %v", i, flatValue(got, i), w)
		}
	}
	ai, _ := New([]int64{1, 2, 3, 4}, 1, 2, 2)
	bi, _ := New([]int64{5, 6, 7, 8}, 1, 2, 2)
	gi, err := Bmm(ai, bi)
	if err != nil {
		t.Fatalf("Bmm int64: %v", err)
	}
	if flatValue(gi, 0) != 19 || flatValue(gi, 3) != 50 {
		t.Errorf("Bmm int64 = %v, want [19 22 43 50] flat", gi.impl.data)
	}
	// batch=2 独立批乘：b1=[[1,2,3],[4,5,6]], b2=[[5,6],[7,8],[9,10]] → [[46,54],[118,136]]；
	// b=[[7,8,9],[1,2,3]], b2=[[11,12],[13,14],[15,16]] → [[248,284],[310,356]]。
	a2, _ := New([]float64{1, 2, 3, 4, 5, 6, 7, 8, 9, 1, 2, 3}, 2, 2, 3)
	b2, _ := New([]float64{5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16}, 2, 3, 2)
	g2, err := Bmm(a2, b2)
	if err != nil {
		t.Fatalf("Bmm b=2: %v", err)
	}
	want2 := []float64{46, 52, 109, 124, 316, 340, 82, 88}
	for i, w := range want2 {
		if math.Abs(flatValue(g2, i)-w) > 1e-12 {
			t.Errorf("Bmm2[%d] = %v, want %v", i, flatValue(g2, i), w)
		}
	}
}

func TestBmmErrors(t *testing.T) {
	m2, _ := New([]float64{1, 2, 3, 4}, 2, 2)
	if _, err := Bmm(m2, m2); err == nil {
		t.Error("Bmm 2-D: want error")
	}
	a, _ := New([]float64{1, 2, 3, 4, 5, 6}, 1, 2, 3)
	b, _ := New([]float64{1, 2, 3, 4}, 1, 2, 2)
	if _, err := Bmm(a, b); err == nil {
		t.Error("Bmm k mismatch: want error")
	}
	b3, _ := New([]float64{1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12}, 2, 2, 3)
	if _, err := Bmm(a, b3); err == nil {
		t.Error("Bmm batch mismatch: want error")
	}
}

func TestBmmGradFD(t *testing.T) {
	a := fdLeafT([]float64{0.3, -1.1, 2.2, 0.5, 1.3, -0.2, 1.1, 0.4, -0.6, 0.9, -0.3, 0.7}, 2, 2, 3)
	b := fdLeafT([]float64{0.7, 0.4, -0.9, 1.2, -0.5, 0.8, 0.1, 0.6, -1.4, 0.9, 0.3, -0.7}, 2, 3, 2)
	runFDAll(t, "Bmm", []*Tensor[float64]{a, b}, func(ls []*Tensor[float64]) (*Tensor[float64], error) {
		return Bmm(ls[0], ls[1])
	})
}

// w53PinB1 seed42 pin（addbmm/baddbmm beta=2 alpha=3）：
// b1/b2/inp 为 randn 钉值；addbmm = [[-5.883757,-5.834682],[5.165355,-2.898602]]，
// baddbmm 第一批 [[2.232322,-0.649502],[4.404968,-5.328154]]。
func w53PinB1() []float64 {
	return []float64{
		0.33669036626815796, 0.12880940735340118, 0.23446236550807953,
		0.23033303022384644, -1.1228563785552979, -0.18632829189300537,
		2.2082014083862305, -0.637997031211853, 0.46165722608566284,
		0.2673508822917938, 0.5349046587944031, 0.809357225894928}
}

func w53PinB2() []float64 {
	return []float64{
		1.110290288925171, -1.6897989511489868,
		-0.9889599084854126, 0.9579718112945557,
		1.322135090827942, 0.8171897530555725,
		-0.765838623046875, -0.7506223320960999,
		1.3525477647781372, 0.6863219141960144,
		-0.32775864005088806, 0.7949687242507935}
}

func w53PinInp() []float64 {
	return []float64{0.2815195620059967, 0.056163541972637177, 0.5227160453796387, -0.23835687339305878}
}

// torch seed42 pin（addbmm/baddbmm beta=2 alpha=3）：
// b1/b2/inp 为 randn 钉值；addbmm = [[-5.883757,-5.834682],[5.165355,-2.898602]]，
// baddbmm 第一批 [[2.232322,-0.649502],[4.404968,-5.328154]]。

func TestAddbmmBaddbmmPins(t *testing.T) {
	b1, _ := New(w53PinB1(), 2, 2, 3)
	b2, _ := New(w53PinB2(), 2, 3, 2)
	inp, _ := New(w53PinInp(), 2, 2)
	ab, err := Addbmm(inp, b1, b2, 2, 3)
	if err != nil {
		t.Fatalf("Addbmm: %v", err)
	}
	abWant := []float64{-5.883756637573242, -5.834682464599609, 5.165355205535889, -2.898601531982422}
	for i, w := range abWant {
		if math.Abs(flatValue(ab, i)-w) > 1e-5 {
			t.Errorf("Addbmm[%d] = %v, want %v", i, flatValue(ab, i), w)
		}
	}
	ba, err := Baddbmm(inp, b1, b2, 2, 3)
	if err != nil {
		t.Fatalf("Baddbmm: %v", err)
	}
	baWant := []float64{2.2323219776153564, -0.6495019793510437, 4.404967784881592, -5.32815408706665, -7.553039073944092, -5.072853088378906, 1.805820107460022, 1.9528390169143677}
	for i, w := range baWant {
		if math.Abs(flatValue(ba, i)-w) > 1e-5 {
			t.Errorf("Baddbmm[%d] = %v, want %v", i, flatValue(ba, i), w)
		}
	}
	// int64 钉值（整型 b1/b2 探针）：baddbmm zeros(2,2,2) += bmm → [[[46,52],[109,124]],[[316,340],[82,88]]]，
	// addbmm zeros(2,2) → [[362,392],[191,212]]。
	i1, _ := New([]int64{1, 2, 3, 4, 5, 6, 7, 8, 9, 1, 2, 3}, 2, 2, 3)
	i2, _ := New([]int64{5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16}, 2, 3, 2)
	zi, _ := Zeros[int64](2, 2)
	ga, err := Addbmm(zi, i1, i2, 1, 1)
	if err != nil {
		t.Fatalf("Addbmm int64: %v", err)
	}
	if flatValue(ga, 0) != 362 || flatValue(ga, 3) != 212 {
		t.Errorf("Addbmm int64 = %v", ga.impl.data)
	}
	zb, _ := Zeros[int64](2, 2, 2)
	gb, err := Baddbmm(zb, i1, i2, 1, 1)
	if err != nil {
		t.Fatalf("Baddbmm int64: %v", err)
	}
	if flatValue(gb, 0) != 46 || flatValue(gb, 4) != 316 {
		t.Errorf("Baddbmm int64 = %v", gb.impl.data)
	}
}

func TestAddbmmBaddbmmErrors(t *testing.T) {
	b1, _ := New(w53PinB1(), 2, 2, 3)
	b2, _ := New(w53PinB2(), 2, 3, 2)
	inp2, _ := New(w53PinInp(), 2, 2)
	// input 3-D to addbmm（torch expand 报错；torch expand 的 rank 约束）
	inp3, _ := Zeros[float64](2, 2, 2)
	if _, err := Addbmm(inp3, b1, b2, 1, 1); err == nil {
		t.Error("Addbmm 3-D input: want error")
	}
	// baddbmm 2-D input 可广播（torch 探针 OK，逐批广播）→ 不报错
	if _, err := Baddbmm(inp2, b1, b2, 1, 1); err != nil {
		t.Errorf("Baddbmm 2-D input broadcast: %v", err)
	}
	// input batch 维不可广播到批数
	inpBad, _ := Zeros[float64](3, 3)
	if _, err := Baddbmm(inpBad, b1, b2, 1, 1); err == nil {
		t.Error("Baddbmm broadcast mismatch: want error")
	}
	// k 不匹配
	b3, _ := Zeros[float64](2, 2, 2)
	if _, err := Addbmm(inp2, b1, b3, 1, 1); err == nil {
		t.Error("Addbmm k mismatch: want error")
	}
	// 2-D batch operands
	if _, err := Addbmm(inp2, Must2x3(t), b3, 1, 1); err == nil {
		t.Error("Addbmm 2-D batch1: want error")
	}
}

// Must2x3 is a 2x3 test helper.
func Must2x3(t *testing.T) *Tensor[float64] {
	t.Helper()
	m, err := New([]float64{1, 2, 3, 4, 5, 6}, 2, 3)
	if err != nil {
		t.Fatal(err)
	}
	return m
}

func TestAddbmmBaddbmmGradFD(t *testing.T) {
	runFDAll(t, "Addbmm", []*Tensor[float64]{fdLeafT(w53PinB1(), 2, 2, 3), fdLeafT(w53PinB2(), 2, 3, 2), fdLeafT(w53PinInp(), 2, 2)}, func(ls []*Tensor[float64]) (*Tensor[float64], error) {
		return Addbmm(ls[2], ls[0], ls[1], 2, 3)
	})
	runFDAll(t, "Baddbmm", []*Tensor[float64]{fdLeafT(w53PinB1(), 2, 2, 3), fdLeafT(w53PinB2(), 2, 3, 2), fdLeafT(w53PinInp(), 2, 2)}, func(ls []*Tensor[float64]) (*Tensor[float64], error) {
		return Baddbmm(ls[2], ls[0], ls[1], 2, 3)
	})
}

// torch: beta=0 不读 input（NaN 不传播；探针 addmm(inp=NaN, beta=0) 结果与
// alpha·mm 一致；grad input 恒零）。

// TestAddmmBetaZero beta=0 不读 input（NaN 不传播；探针 addmm(inp=NaN, beta=0) 结果与
// alpha·mm 一致；grad input 恒零）。
func TestAddmmBetaZero(t *testing.T) {
	a, _ := New([]float64{1, 2, 3, 4}, 2, 2)
	b, _ := New([]float64{1, 0, 0, 1}, 2, 2)
	nanInp, _ := Full(math.NaN(), 2, 2)
	got, err := Addmm(nanInp, a, b, 0, 1)
	if err != nil {
		t.Fatalf("Addmm beta0: %v", err)
	}
	for i, w := range []float64{1, 2, 3, 4} {
		if math.Abs(flatValue(got, i)-w) > 1e-12 {
			t.Errorf("Addmm beta0[%d] = %v, want %v", i, flatValue(got, i), w)
		}
	}
	// beta=0 时 input 无梯度（torch 探针 i2.grad 全零——恒零语义一致）
	inp := fdLeafT([]float64{1, 1, 1, 1}, 2, 2)
	out, err := Addmm(inp, a, b, 0, 1)
	if err != nil {
		t.Fatalf("Addmm: %v", err)
	}
	ones, _ := Ones[float64](2, 2)
	if err := out.Backward(ones); err != nil {
		t.Fatalf("Backward: %v", err)
	}
	if g := inp.Grad(); g != nil {
		for i := range g.impl.numel {
			if flatValue(g, i) != 0 {
				t.Errorf("beta0 input grad[%d] = %v, want 0", i, flatValue(g, i))
			}
		}
	}
}

// torch: torch.addmm(scalar 1.0, [[1,2],[3,4]], I) = [[2,3],[4,5]]（input 0-d
// 广播）。

// TestAddmmBroadcastInput torch.addmm(scalar 1.0, [[1,2],[3,4]], I) = [[2,3],[4,5]]（input 0-d
// 广播）。
func TestAddmmBroadcastInput(t *testing.T) {
	a, _ := New([]float64{1, 2, 3, 4}, 2, 2)
	b, _ := New([]float64{1, 0, 0, 1}, 2, 2)
	s, _ := New([]float64{1})
	got, err := Addmm(s, a, b, 1, 1)
	if err != nil {
		t.Fatalf("Addmm broadcast: %v", err)
	}
	want := []float64{2, 3, 4, 5}
	for i, w := range want {
		if math.Abs(flatValue(got, i)-w) > 1e-12 {
			t.Errorf("Addmm broadcast[%d] = %v, want %v", i, flatValue(got, i), w)
		}
	}
}

// torch seed0 pin（Addr 域同源）：addmm grads alpha=3 beta=2：
// ga=[[3,6],[9,12]] gb=[[30,42],[42,60]] ginp=[[2,4],[6,8]]。

// TestAddmmGradPins seed0 pin（W51 Addr 域同源）：addmm grads alpha=3 beta=2：
// ga=[[3,6],[9,12]] gb=[[30,42],[42,60]] ginp=[[2,4],[6,8]]。
func TestAddmmGradPins(t *testing.T) {
	a, err := New([]float64{1, 2, 3, 4}, 2, 2)
	if err != nil {
		t.Fatal(err)
	}
	b, _ := New([]float64{1, 0, 0, 1}, 2, 2)
	inp, _ := New([]float64{0.5, 0.5, 0.5, 0.5}, 2, 2)
	for _, x := range []*Tensor[float64]{a, b, inp} {
		if err := x.SetRequiresGrad(true); err != nil {
			t.Fatal(err)
		}
	}
	out, err := Addmm(inp, a, b, 2, 3)
	if err != nil {
		t.Fatalf("Addmm: %v", err)
	}
	g, _ := New([]float64{1, 2, 3, 4}, 2, 2)
	if err := out.Backward(g); err != nil {
		t.Fatalf("Backward: %v", err)
	}
	gaWant := []float64{3, 6, 9, 12}
	for i, w := range gaWant {
		if math.Abs(flatValue(a.Grad(), i)-w) > 1e-12 {
			t.Errorf("ga[%d]=%v want %v", i, flatValue(a.Grad(), i), w)
		}
	}
	gbWant := []float64{30, 42, 42, 60}
	for i, w := range gbWant {
		if math.Abs(flatValue(b.Grad(), i)-w) > 1e-12 {
			t.Errorf("gb[%d]=%v want %v", i, flatValue(b.Grad(), i), w)
		}
	}
	giWant := []float64{2, 4, 6, 8}
	for i, w := range giWant {
		if math.Abs(flatValue(inp.Grad(), i)-w) > 1e-12 {
			t.Errorf("ginp[%d]=%v want %v", i, flatValue(inp.Grad(), i), w)
		}
	}
}

func TestAddmmGradFD(t *testing.T) {
	m1 := fdLeafT([]float64{0.3, -1.1, 2.2, 0.5, 1.3, -0.2, 1.1, 0.4, -0.6, 0.9, -0.3, 0.7}, 2, 6)
	m2 := fdLeafT([]float64{0.7, 0.4, -0.9, 1.2, -0.5, 0.8, 0.1, 0.6, -1.4, 0.9, 0.3, -0.7}, 6, 2)
	inp := fdLeafT([]float64{0.2, -0.4, 0.6, -0.8}, 2, 2)
	runFDAll(t, "Addmm", []*Tensor[float64]{m1, m2, inp}, func(ls []*Tensor[float64]) (*Tensor[float64], error) {
		return Addmm(ls[2], ls[0], ls[1], 2, 3)
	})
}

// torch: torch.addmv(inp, [[1,2],[3,4],[5,6]], [1,2], beta=2, alpha=3) 梯度
// ga=[[3,6],[3,6],[3,6]] gv=[27,36] ginp=[2,2,2]；beta=0 NaN 不传播。

// TestAddmvPins torch.addmv(inp, [[1,2],[3,4],[5,6]], [1,2], beta=2, alpha=3) 梯度
// ga=[[3,6],[3,6],[3,6]] gv=[27,36] ginp=[2,2,2]；beta=0 NaN 不传播。
func TestAddmvPins(t *testing.T) {
	m, _ := New([]float64{1, 2, 3, 4, 5, 6}, 3, 2)
	v, _ := New([]float64{1, 2}, 2)
	inp, _ := New([]float64{1, 2, 3}, 3)
	got, err := Addmv(inp, m, v, 2, 3)
	if err != nil {
		t.Fatalf("Addmv: %v", err)
	}
	// mm = [5, 11, 17]; out = 2*[1,2,3] + 3*[5,11,17] = [17,37,57]
	want := []float64{17, 37, 57}
	for i, w := range want {
		if math.Abs(flatValue(got, i)-w) > 1e-12 {
			t.Errorf("Addmv[%d] = %v, want %v", i, flatValue(got, i), w)
		}
	}
	nanInp, _ := Full(math.NaN(), 2)
	g0, err := Addmv(nanInp, Must2x2(t), Must2Vec(t), 0, 1)
	if err != nil {
		t.Fatalf("Addmv beta0: %v", err)
	}
	if math.Abs(flatValue(g0, 0)-3) > 1e-12 || math.Abs(flatValue(g0, 1)-7) > 1e-12 {
		t.Errorf("Addmv beta0 NaN = %v, want [3,7]", g0.impl.data)
	}
	// int64: torch.addmv(zeros(2), [[1,2],[3,4]], [5,6]) = [11, 39]... 探针 [11, 29]？手动：1*5+2*6=17, 3*5+4*6=39
	zi, _ := Zeros[int64](2)
	mi, _ := New([]int64{1, 2, 3, 4}, 2, 2)
	vi, _ := New([]int64{5, 6}, 2)
	gi, err := Addmv(zi, mi, vi, 1, 1)
	if err != nil {
		t.Fatalf("Addmv int64: %v", err)
	}
	if flatValue(gi, 0) != 17 || flatValue(gi, 1) != 39 {
		t.Errorf("Addmv int64 = %v, want [17 39]", gi.impl.data)
	}
}

func Must2x2(t *testing.T) *Tensor[float64] {
	t.Helper()
	m, err := New([]float64{1, 2, 3, 4}, 2, 2)
	if err != nil {
		t.Fatal(err)
	}
	return m
}

func Must2Vec(t *testing.T) *Tensor[float64] {
	t.Helper()
	v, err := New([]float64{1, 1}, 2)
	if err != nil {
		t.Fatal(err)
	}
	return v
}

func TestAddmvErrors(t *testing.T) {
	m3, _ := Zeros[float64](3, 4)
	v5, _ := New([]float64{1, 2, 3, 4, 5}, 5)
	i2, _ := Zeros[float64](2)
	// torch: "size mismatch, got input (2), mat (3x4), vec (5)"
	_, err := Addmv(i2, m3, v5, 1, 1)
	if err == nil {
		t.Error("Addmv size mismatch: want error")
	}
	m2, _ := Zeros[float64](2, 2)
	v3, _ := Zeros[float64](3)
	if _, err := Addmv(i2, m3, v3, 1, 1); err == nil {
		t.Error("Addmv k mismatch: want error")
	}
	// 2-D mat @ 2-D vec 大小不匹配（n≠m）
	if _, err := Addmv(i2, m2, v3, 1, 1); err == nil {
		t.Error("Addmv k mismatch (2x2 @ 3): want error")
	}
	// 2x2 @ vec(2) + input(2) 是合法组合（torch 探针 OK）→ 不报错
	m2d := Must2x2(t)
	vv := Must2Vec(t)
	if _, err := Addmv(i2, m2d, vv, 1, 1); err != nil {
		t.Errorf("Addmv valid combo: %v", err)
	}
	// vec rank 2
	vv2, _ := Zeros[float64](2, 2)
	if _, err := Addmv(i2, m2d, vv2, 1, 1); err == nil {
		t.Error("Addmv 2-D vec: want error")
	}
}

func TestAddmvGradFD(t *testing.T) {
	m := fdLeafT([]float64{0.3, -1.1, 2.2, 0.5, 1.3, -0.2}, 3, 2)
	v := fdLeafT([]float64{0.7, 0.4}, 2)
	inp := fdLeafT([]float64{0.2, -0.4, 0.6}, 3)
	runFDAll(t, "Addmv", []*Tensor[float64]{m, v, inp}, func(ls []*Tensor[float64]) (*Tensor[float64], error) {
		return Addmv(ls[2], ls[0], ls[1], 2, 3)
	})
}

// torch: chain_matmul([ones(2,3), ones(3,4), ones(4,2)]) = ones(2,2)*12。

// TestChainMatmulPins chain_matmul([ones(2,3), ones(3,4), ones(4,2)]) = ones(2,2)*12。
func TestChainMatmulPins(t *testing.T) {
	m1, _ := Ones[float64](2, 3)
	m2, _ := Ones[float64](3, 4)
	m3, _ := Ones[float64](4, 2)
	got, err := ChainMatmul([]*Tensor[float64]{m1, m2, m3})
	if err != nil {
		t.Fatalf("ChainMatmul: %v", err)
	}
	for i := range 4 {
		if math.Abs(flatValue(got, i)-12) > 1e-12 {
			t.Errorf("ChainMatmul[%d] = %v, want 12", i, flatValue(got, i))
		}
	}
	// 双形态
	mc, err := m1.ChainMatmul(m2, m3)
	if err != nil {
		t.Fatalf("ChainMatmul method: %v", err)
	}
	if mc.impl.numel != got.impl.numel || flatValue(mc, 0) != 12 {
		t.Errorf("ChainMatmul method = %v", mc.impl.data)
	}
}

func TestChainMatmulErrors(t *testing.T) {
	// 空表（torch: expected Tensor ... / 本壳 "expected at least 2 matrices"）
	if _, err := ChainMatmul([]*Tensor[float64]{}); err == nil {
		t.Error("ChainMatmul empty: want error")
	}
	// 单矩阵（torch 允许返回自身，本壳按 >=2 契约报错——记录的 divergence）
	m1, _ := Ones[float64](2, 3)
	if _, err := ChainMatmul([]*Tensor[float64]{m1}); err == nil {
		t.Error("ChainMatmul single: want error")
	}
	// 1-D 混入（torch: "Tensor dimension is 1, expected 2 instead"）
	v, _ := Ones[float64](3)
	if _, err := ChainMatmul([]*Tensor[float64]{v, m1}); err == nil {
		t.Error("ChainMatmul 1-D: want error")
	}
	// 形状不匹配文案钉 torch multi_dot
	m2, _ := Ones[float64](2, 3)
	_, err := ChainMatmul([]*Tensor[float64]{m1, m2})
	if err == nil {
		t.Fatal("ChainMatmul mismatch: want error")
	}
	wantSub := "multi_dot(): tensors 0 and 1 with shapes [2, 3] and [2, 3] cannot be multiplied"
	if !containsAll(err.Error(), []string{"multi_dot(): tensors 0 and 1", "cannot be multiplied"}) {
		t.Errorf("ChainMatmul err = %q, want contains %q", err.Error(), wantSub)
	}
}

func containsAll(s string, subs []string) bool {
	for _, sub := range subs {
		if !stringContains(s, sub) {
			return false
		}
	}
	return true
}

func stringContains(s, sub string) bool {
	return len(sub) == 0 || (len(s) >= len(sub) && indexOf(s, sub) >= 0)
}

func indexOf(s, sub string) int {
	for i := 0; i+len(sub) <= len(s); i++ {
		if s[i:i+len(sub)] == sub {
			return i
		}
	}
	return -1
}

func TestChainMatmulGradFD(t *testing.T) {
	m1 := fdLeafT([]float64{0.3, -1.1, 2.2, 0.5, 1.3, -0.2}, 2, 3)
	m2 := fdLeafT([]float64{0.7, 0.4, -0.9, 1.2, -0.5, 0.8, 0.1, 0.6, -1.4, 0.9, 0.3, -0.7}, 3, 4)
	runFDAll(t, "ChainMatmul", []*Tensor[float64]{m1, m2}, func(ls []*Tensor[float64]) (*Tensor[float64], error) {
		return ChainMatmul([]*Tensor[float64]{ls[0], ls[1]})
	})
}

func TestAddmmInplacePins(t *testing.T) {
	// torch: input.addmm_(a, b, beta=2, alpha=3) 即 out = 2*input + 3*a@b
	inp, _ := New([]float64{1, 0, 0, 1}, 2, 2)
	a, _ := New([]float64{1, 2, 3, 4}, 2, 2)
	b, _ := New([]float64{1, 0, 0, 1}, 2, 2)
	got, err := AddmmInplace(inp, a, b, 2, 3)
	if err != nil {
		t.Fatalf("AddmmInplace: %v", err)
	}
	want := []float64{5, 6, 9, 14}
	for i, w := range want {
		if math.Abs(flatValue(got, i)-w) > 1e-12 {
			t.Errorf("AddmmInplace[%d] = %v, want %v", i, flatValue(got, i), w)
		}
	}
	if got != inp {
		t.Error("AddmmInplace must return self")
	}
	// shape 不匹配：torch 报 "output with shape ... doesn't match the broadcast shape"
	bad, _ := Zeros[float64](3, 3)
	if _, err := AddmmInplace(bad, a, b, 1, 1); err == nil {
		t.Error("AddmmInplace shape mismatch: want error")
	}
}

func TestAddmmInplaceGradGuard(t *testing.T) {
	leaf, _ := Ones[float64](2, 2)
	if err := leaf.SetRequiresGrad(true); err != nil {
		t.Fatal(err)
	}
	a, _ := Must2x2(t).Clone(), error(nil)
	if _, err := AddmmInplace(leaf, a, a, 1, 1); !errors.Is(err, ErrInplaceGrad) {
		t.Fatalf("AddmmInplace on leaf: want ErrInplaceGrad, got %v", err)
	}
	// 非 leaf：out-of-place 结果带 grad_fn
	x, _ := Ones[float64](2, 2)
	_ = x.SetRequiresGrad(true)
	nonLeaf, err := x.MulS(2)
	if err != nil {
		t.Fatal(err)
	}
	if _, err := AddmmInplace(nonLeaf, a, a, 1, 1); !errors.Is(err, ErrInplaceGrad) {
		t.Fatalf("AddmmInplace on nonleaf: want ErrInplaceGrad, got %v", err)
	}
}

func TestAddbmmBaddbmmAddmvInplacePins(t *testing.T) {
	b1, _ := New(w53PinB1(), 2, 2, 3)
	b2, _ := New(w53PinB2(), 2, 3, 2)
	inp, _ := New(w53PinInp(), 2, 2)
	got, err := AddbmmInplace(inp, b1, b2, 2, 3)
	if err != nil {
		t.Fatalf("AddbmmInplace: %v", err)
	}
	abWant := []float64{-5.883756637573242, -5.834682464599609, 5.165355205535889, -2.898601531982422}
	for i, w := range abWant {
		if math.Abs(flatValue(got, i)-w) > 1e-5 {
			t.Errorf("AddbmmInplace[%d] = %v, want %v", i, flatValue(got, i), w)
		}
	}
	if got != inp {
		t.Error("AddbmmInplace must return self")
	}
	// baddbmm_：input 3-D（torch 探针 inp3=0.5 → 2·0.5+3·bmm）
	inp3, _ := New([]float64{0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5}, 2, 2, 2)
	g3, err := BaddbmmInplace(inp3, b1, b2, 2, 3)
	if err != nil {
		t.Fatalf("BaddbmmInplace: %v", err)
	}
	baWant := []float64{2.669282913208008, 0.23817092180252075, 4.3595356941223145, -3.8514404296875, -7.1160783767700195, -4.185180187225342, 1.7603880167007446, 3.4295527935028076}
	for i, w := range baWant {
		if math.Abs(flatValue(g3, i)-w) > 1e-5 {
			t.Errorf("BaddbmmInplace[%d] = %v, want %v", i, flatValue(g3, i), w)
		}
	}
	// addmv_
	m, _ := New([]float64{1, 2, 3, 4, 5, 6}, 3, 2)
	v, _ := New([]float64{1, 2}, 2)
	iv, _ := New([]float64{1, 2, 3}, 3)
	gv, err := AddmvInplace(iv, m, v, 2, 3)
	if err != nil {
		t.Fatalf("AddmvInplace: %v", err)
	}
	for i, w := range []float64{17, 37, 57} {
		if math.Abs(flatValue(gv, i)-w) > 1e-12 {
			t.Errorf("AddmvInplace[%d] = %v, want %v", i, flatValue(gv, i), w)
		}
	}
	// shape 不匹配（torch: "size mismatch, got input (4), mat (3x2), vec (2)"）
	bad, _ := Zeros[float64](4)
	if _, err := AddmvInplace(bad, m, v, 1, 1); err == nil {
		t.Error("AddmvInplace shape mismatch: want error")
	}
}

func TestInplaceFamilyGradGuardW53(t *testing.T) {
	a, _ := Must2x2(t).Clone(), error(nil)
	b1, _ := New(w53PinB1(), 2, 2, 3)
	b2, _ := New(w53PinB2(), 2, 3, 2)
	leaf3, _ := Zeros[float64](2, 2, 2)
	_ = leaf3.SetRequiresGrad(true)
	m, _ := Must2x2(t).Clone(), error(nil)
	v, _ := Must2Vec(t).Clone(), error(nil)
	inpV, _ := Zeros[float64](2)
	_ = inpV.SetRequiresGrad(true)
	if _, err := AddbmmInplace(leaf3, b1, b2, 1, 1); !errors.Is(err, ErrInplaceGrad) {
		t.Errorf("AddbmmInplace guard: got %v", err)
	}
	if _, err := BaddbmmInplace(leaf3, b1, b2, 1, 1); !errors.Is(err, ErrInplaceGrad) {
		t.Errorf("BaddbmmInplace guard: got %v", err)
	}
	if _, err := AddmvInplace(inpV, m, v, 1, 1); !errors.Is(err, ErrInplaceGrad) {
		t.Errorf("AddmvInplace guard: got %v", err)
	}
	_ = a
}

// TestOutDtypeMatmulW61 W61：matmul out_dtype 变体（torch 2.12.1 探针钉语义） ---
// 探针结论：aten::mm.dtype/addmm.dtype/bmm.dtype/baddbmm.dtype 只在 CUDA 有
// kernel；meta 校验 out_dtype 必须与输入 dtype 相同、或 f16/bf16 输入配
// f32 输出（"out_dtype only supported for torch.float32 output with
// float16/bfloat16 inputs or same as input dtypes"）。f32→f64 直接报不支持
// ——无「算完 cast」路径。本仓库无 f16/bf16，故 C==T 为唯一合法组合（native
// 计算），跨 dtype 报 torch 同文案。
func TestOutDtypeMatmulW61(t *testing.T) {
	a, _ := New([]float64{1, 2, 3, 4}, 2, 2)
	b, _ := New([]float64{5, 6, 7, 8}, 2, 2)
	inp, _ := New([]float64{1, 1, 1, 1}, 2, 2)
	// C==T（探针 same-dtype out_dtype 与 default 逐位一致）。
	md, err := MmDtype[float64, float64](a, b)
	if err != nil {
		t.Fatalf("MmDtype: %v", err)
	}
	mref, _ := MM(a, b)
	assertSameF64(t, "MmDtype == MM", md, mref, nil, nil)
	bd, err := BmmDtype[float64, float64](b1x3(t), b3x2(t))
	if err != nil {
		t.Fatalf("BmmDtype: %v", err)
	}
	bref, _ := Bmm(b1x3(t), b3x2(t))
	assertSameF64(t, "BmmDtype == Bmm", bd, bref, nil, nil)
	ad, err := AddmmDtype[float64, float64](inp, a, b, 1, 1)
	if err != nil {
		t.Fatalf("AddmmDtype: %v", err)
	}
	aref, _ := Addmm(inp, a, b, 1, 1)
	assertSameF64(t, "AddmmDtype == Addmm", ad, aref, nil, nil)
	bad, err := BaddbmmDtype[float64, float64](inp3x2x2(t), b1x3(t), b3x2(t), 1, 1)
	if err != nil {
		t.Fatalf("BaddbmmDtype: %v", err)
	}
	baref, _ := Baddbmm(inp3x2x2(t), b1x3(t), b3x2(t), 1, 1)
	assertSameF64(t, "BaddbmmDtype == Baddbmm", bad, baref, nil, nil)
	// 跨 dtype（f32 输入 f64 目标）报不支持（钉 torch meta 校验文案）。
	a32, _ := New([]float32{1, 2, 3, 4}, 2, 2)
	b32, _ := New([]float32{5, 6, 7, 8}, 2, 2)
	if _, err := MmDtype[float32, float64](a32, b32); err == nil || !strings.Contains(err.Error(), "float16/bfloat16") {
		t.Errorf("MmDtype f32→f64 err = %v", err)
	}
	if _, err := BmmDtype[float32, float64](b1x3f32(t), b3x2f32(t)); err == nil {
		t.Error("BmmDtype f32→f64: want error")
	}
	i32, _ := New([]float32{1, 1, 1, 1}, 2, 2)
	if _, err := AddmmDtype[float32, float64](i32, a32, b32, 1, 1); err == nil {
		t.Error("AddmmDtype f32→f64: want error")
	}
	if _, err := BaddbmmDtype[float32, float64](inp3f32(t), b1x3f32(t), b3x2f32(t), 1, 1); err == nil {
		t.Error("BaddbmmDtype f32→f64: want error")
	}
	// 方法形态抽查。
	mdM, _ := a.MmDtype[float64](b)
	assertSameF64(t, "MmDtype method", mdM, mref, nil, nil)
}

// 方法形态补齐 + FD（out_dtype 可微者沿同核算子梯度）。

// TestOutDtypeFDW61 + FD（out_dtype 可微者沿同核算子梯度）。
func TestOutDtypeFDW61(t *testing.T) {
	a := fdLeafT([]float64{0.3, -1.1, 2.2, 0.5}, 2, 2)
	b := fdLeafT([]float64{0.7, 0.4, -0.9, 1.2}, 2, 2)
	runFDAll(t, "MmDtype", []*Tensor[float64]{a, b}, func(ls []*Tensor[float64]) (*Tensor[float64], error) {
		return MmDtype[float64, float64](ls[0], ls[1])
	})
	i := fdLeafT([]float64{0.1, 0.2, 0.3, 0.4}, 2, 2)
	ia := fdLeafT([]float64{0.3, -1.1, 2.2, 0.5}, 2, 2)
	ib := fdLeafT([]float64{0.7, 0.4, -0.9, 1.2}, 2, 2)
	runFDAll(t, "AddmmDtype", []*Tensor[float64]{i, ia, ib}, func(ls []*Tensor[float64]) (*Tensor[float64], error) {
		return AddmmDtype[float64, float64](ls[0], ls[1], ls[2], 1, 1)
	})
}

// 小 fixture（out_dtype 测试专用；独立于上方 pin fixtures）。

// b1x3 fixture（W61 测试专用；避免与 W53 pin 交叉）。
func b1x3(t *testing.T) *Tensor[float64] {
	t.Helper()
	m, err := New([]float64{1, 2, 3, 4, 5, 6}, 1, 2, 3)
	if err != nil {
		t.Fatal(err)
	}
	return m
}

func b3x2(t *testing.T) *Tensor[float64] {
	t.Helper()
	m, err := New([]float64{7, 8, 9, 10, 11, 12}, 1, 3, 2)
	if err != nil {
		t.Fatal(err)
	}
	return m
}

func inp3x2x2(t *testing.T) *Tensor[float64] {
	t.Helper()
	m, err := New([]float64{1, 2, 3, 4}, 1, 2, 2)
	if err != nil {
		t.Fatal(err)
	}
	return m
}

func b1x3f32(t *testing.T) *Tensor[float32] {
	t.Helper()
	m, err := New([]float32{1, 2, 3, 4, 5, 6}, 1, 2, 3)
	if err != nil {
		t.Fatal(err)
	}
	return m
}

func b3x2f32(t *testing.T) *Tensor[float32] {
	t.Helper()
	m, err := New([]float32{7, 8, 9, 10, 11, 12}, 1, 3, 2)
	if err != nil {
		t.Fatal(err)
	}
	return m
}

func inp3f32(t *testing.T) *Tensor[float32] {
	t.Helper()
	m, err := New([]float32{1, 2, 3, 4}, 1, 2, 2)
	if err != nil {
		t.Fatal(err)
	}
	return m
}

// moreF64 helper building a requires-grad leaf.
func moreF64(t *testing.T, data []float64, size ...int) *Tensor[float64] {
	t.Helper()
	x, err := New(append([]float64{}, data...), size...)
	if err != nil {
		t.Fatal(err)
	}
	if err := x.SetRequiresGrad(true); err != nil {
		t.Fatal(err)
	}
	return x
}

// moreCheck compares got/want elementwise.
func moreCheck(t *testing.T, name string, got, want []float64, tol float64) {
	t.Helper()
	if len(got) != len(want) {
		t.Fatalf("%s: len %d want %d", name, len(got), len(want))
	}
	for i := range want {
		if math.Abs(got[i]-want[i]) > tol {
			t.Fatalf("%s[%d]=%v want %v", name, i, got[i], want[i])
		}
	}
}

// TestBilinearOps torch 2.12.1 F.bilinear pinned values + all four
// gradients; einsum equivalence; broadcast batch dims.
func TestBilinearOps(t *testing.T) {
	x1 := []float64{1, 2, 3, 4, 5, 6}
	x2 := []float64{10, 11, 12, 13, 14, 15, 16, 17}
	w := make([]float64, 24)
	for i := range w {
		w[i] = float64(i)*0.1 - 0.5
	}
	b := []float64{0.1, -0.2}

	t.Run("torchPinnedForward", func(t *testing.T) {
		a, _ := New(x1, 2, 3)
		c, _ := New(x2, 2, 4)
		wt, _ := New(append([]float64{}, w...), 2, 3, 4)
		bt, _ := New(b, 2)
		y, err := Bilinear(a, c, wt, bt)
		if err != nil {
			t.Fatal(err)
		}
		moreCheck(t, "bilinear", y.Data(), []float64{53.7, 384.6, 103.7, 1219.4}, 1e-9)
	})

	t.Run("torchPinnedGradients", func(t *testing.T) {
		a := moreF64(t, x1, 2, 3)
		c := moreF64(t, x2, 2, 4)
		wt := moreF64(t, w, 2, 3, 4)
		bt := moreF64(t, b, 2)
		y, err := Bilinear(a, c, wt, bt)
		if err != nil {
			t.Fatal(err)
		}
		ys, err := y.Sum()
		if err != nil {
			t.Fatal(err)
		}
		if err := ys.Backward(nil); err != nil {
			t.Fatal(err)
		}
		moreCheck(t, "gx1", a.Grad().Data(), []float64{24, 60.8, 97.6, 32, 81.6, 131.2}, 1e-9)
		moreCheck(t, "gx2", c.Grad().Data(), []float64{7.6, 8.8, 10, 11.2, 16.6, 19.6, 22.6, 25.6}, 1e-9)
		// W 梯度两 batch 槽位相同（对 Σ loss）。
		moreCheck(t, "gw", wt.Grad().Data(), []float64{
			66, 71, 76, 81, 90, 97, 104, 111, 114, 123, 132, 141,
			66, 71, 76, 81, 90, 97, 104, 111, 114, 123, 132, 141}, 1e-9)
		moreCheck(t, "gb", bt.Grad().Data(), []float64{2, 2}, 1e-9)
	})

	t.Run("einsumEquivalence", func(t *testing.T) {
		a, _ := New(x1, 2, 3)
		c, _ := New(x2, 2, 4)
		wt, _ := New(append([]float64{}, w...), 2, 3, 4)
		bt, _ := New(b, 2)
		y, err := Bilinear(a, c, wt, bt)
		if err != nil {
			t.Fatal(err)
		}
		y2, err := Einsum("bi,oij,bj->bo", []*Tensor[float64]{a, wt, c})
		if err != nil {
			t.Fatal(err)
		}
		y2, err = y2.Add(bt)
		if err != nil {
			t.Fatal(err)
		}
		if !slices.Equal(y.Data(), y2.Data()) {
			t.Fatalf("einsum mismatch %v vs %v", y.Data(), y2.Data())
		}
	})

	t.Run("batchBroadcast", func(t *testing.T) {
		// x1 [2,3,3]（ones），x2 [2,3,4]：torch pin [2,3,2]。
		a, _ := New([]float64{1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1}, 2, 3, 3)
		c, _ := New([]float64{
			10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21,
			22, 23, 24, 25, 26, 27, 28, 29, 30, 31, 32, 33}, 2, 3, 4)
		wt, _ := New(append([]float64{}, w...), 2, 3, 4)
		bt, _ := New(b, 2)
		y, err := Bilinear(a, c, wt, bt)
		if err != nil {
			t.Fatal(err)
		}
		moreCheck(t, "bilinear bc", y.Data(), []float64{
			8.5, 173.8, 10.9, 233.8, 13.3, 293.8,
			15.7, 353.8, 18.1, 413.8, 20.5, 473.8}, 1e-9)
	})

	t.Run("errorPaths", func(t *testing.T) {
		a, _ := New(x1, 2, 3)
		c, _ := New(x2, 2, 4)
		wt, _ := New(make([]float64, 24), 2, 3, 4)
		badW, _ := New(make([]float64, 40), 2, 5, 4) // P1≠W 维
		if _, err := Bilinear(a, c, badW, nil); err == nil {
			t.Fatal("P1 mismatch should error")
		}
		badB, _ := New(make([]float64, 3), 3)
		if _, err := Bilinear(a, c, wt, badB); err == nil {
			t.Fatal("bias size mismatch should error")
		}
		a3, _ := New(make([]float64, 12), 2, 2, 3)
		c3, _ := New(make([]float64, 16), 4, 4)
		if _, err := Bilinear(a3, c3, wt, nil); err == nil {
			t.Fatal("batch mismatch should error")
		}
	})

	t.Run("dualForm", func(t *testing.T) {
		a, _ := New(x1, 2, 3)
		c, _ := New(x2, 2, 4)
		wt, _ := New(append([]float64{}, w...), 2, 3, 4)
		bt, _ := New(b, 2)
		yf, err := Bilinear(a, c, wt, bt)
		if err != nil {
			t.Fatal(err)
		}
		ym, err := a.Bilinear(c, wt, bt)
		if err != nil || !slices.Equal(yf.Data(), ym.Data()) {
			t.Fatalf("dual form mismatch err=%v", err)
		}
	})

	t.Run("finiteDifference", func(t *testing.T) {
		runFDAll(t, "bilinear", []*Tensor[float64]{
			moreF64(t, x1, 2, 3), moreF64(t, x2, 2, 4), moreF64(t, w, 2, 3, 4), moreF64(t, b, 2),
		}, func(ls []*Tensor[float64]) (*Tensor[float64], error) {
			return Bilinear(ls[0], ls[1], ls[2], ls[3])
		})
	})
}

// TestAddrOps: outer-product accumulation, beta=0 skips the input read
// (NaN does not propagate), torch-pinned values and FD backward.
func TestAddrOps(t *testing.T) {
	v1 := []float64{1, 2, 3}
	v2 := []float64{4, 5}

	t.Run("torchPinned", func(t *testing.T) {
		inp, _ := New([]float64{2, 2, 2, 2, 2, 2}, 3, 2)
		a, _ := New(v1, 3)
		b, _ := New(v2, 2)
		y, err := Addr(inp, a, b, 2, 0.5)
		if err != nil {
			t.Fatal(err)
		}
		moreCheck(t, "addr", y.Data(), []float64{6, 6.5, 8, 9, 10, 11.5}, 1e-12)
	})

	t.Run("betaZeroNaN", func(t *testing.T) {
		inp, _ := New([]float64{math.NaN(), math.NaN(), math.NaN(), math.NaN(), math.NaN(), math.NaN()}, 3, 2)
		a, _ := New(v1, 3)
		b, _ := New(v2, 2)
		y, err := Addr(inp, a, b, 0, 1)
		if err != nil {
			t.Fatal(err)
		}
		moreCheck(t, "addr beta0", y.Data(), []float64{4, 5, 8, 10, 12, 15}, 1e-12)
	})

	t.Run("gradientsAndFD", func(t *testing.T) {
		runFDAll(t, "addr", []*Tensor[float64]{
			moreF64(t, make([]float64, 6), 3, 2), moreF64(t, v1, 3), moreF64(t, v2, 2),
		}, func(ls []*Tensor[float64]) (*Tensor[float64], error) {
			return Addr(ls[0], ls[1], ls[2], 1, 2)
		})
	})

	t.Run("betaZeroNoInputGrad", func(t *testing.T) {
		// torch: beta=0 时 input 不参与计算（梯度为 0/无贡献）。
		inp := moreF64(t, make([]float64, 6), 3, 2)
		a := moreF64(t, v1, 3)
		b := moreF64(t, v2, 2)
		y, err := Addr(inp, a, b, 0, 2)
		if err != nil {
			t.Fatal(err)
		}
		ys, err := y.Sum()
		if err != nil {
			t.Fatal(err)
		}
		if err := ys.Backward(nil); err != nil {
			t.Fatal(err)
		}
		if inp.Grad() != nil {
			t.Fatal("beta=0 input must not join the graph (no grad)")
		}
		moreCheck(t, "addr alpha=2", y.Data(), []float64{8, 10, 16, 20, 24, 30}, 1e-12)
	})

	t.Run("errorAndDualForm", func(t *testing.T) {
		a2, _ := New(make([]float64, 4), 2, 2)
		a, _ := New(v1, 3)
		b, _ := New(v2, 2)
		if _, err := Addr(a2, a, b, 1, 1); err == nil {
			t.Fatal("non-1D input should error")
		}
		badV, _ := New(make([]float64, 4), 2, 2)
		if _, err := Addr(a, badV, b, 1, 1); err == nil {
			t.Fatal("non-1D vec1 should error")
		}
		inp2, _ := New([]float64{1, 1, 1, 1, 1, 1}, 3, 2)
		yf, err := Addr(inp2, a, b, 1, 1)
		if err != nil {
			t.Fatal(err)
		}
		ym, err := inp2.Addr(a, b, 1, 1)
		if err != nil || !slices.Equal(yf.Data(), ym.Data()) {
			t.Fatalf("dual form mismatch err=%v", err)
		}
	})
}

// TestAddMMActivation: relu/gelu fused shells over AddMM (torch pins).
func TestAddMMActivation(t *testing.T) {
	m1 := []float64{0.5, -1, 2, 0.3}
	m2 := []float64{1.5, -0.5, 0.25, 2}
	inp := []float64{0.1, -0.2, 0.3, 0.4}

	t.Run("torchPinned", func(t *testing.T) {
		a, _ := New(m1, 2, 2)
		b, _ := New(m2, 2, 2)
		i, _ := New(inp, 2, 2)
		r, err := AddMMActivation(2, 3, a, b, i, false)
		if err != nil {
			t.Fatal(err)
		}
		moreCheck(t, "relu", r.Data(), []float64{1.7, 0, 9.825, 0}, 1e-12)
		g, err := AddMMActivation(2, 3, a, b, i, true)
		if err != nil {
			t.Fatal(err)
		}
		moreCheck(t, "gelu", g.Data(), []float64{1.624238713310477, 0, 9.825, -0.1378313033558704}, 1e-9)
	})

	t.Run("gradFD", func(t *testing.T) {
		// (1,1) 位恰在 0（kink）会让 FD 跨子梯度分歧——数据微调避开。
		runFDAll(t, "addmm_act", []*Tensor[float64]{
			moreF64(t, []float64{0.5, -1, 2, 0.31}, 2, 2), moreF64(t, m2, 2, 2), moreF64(t, inp, 2, 2),
		}, func(ls []*Tensor[float64]) (*Tensor[float64], error) {
			return AddMMActivation(1, 1, ls[0], ls[1], ls[2], false)
		})
	})

	t.Run("dualForm", func(t *testing.T) {
		a, _ := New(m1, 2, 2)
		b, _ := New(m2, 2, 2)
		i, _ := New(inp, 2, 2)
		yf, err := AddMMActivation(1, 1, a, b, i, false)
		if err != nil {
			t.Fatal(err)
		}
		ym, err := i.AddMMActivation(a, b, 1, 1, false)
		if err != nil || !slices.Equal(yf.Data(), ym.Data()) {
			t.Fatalf("dual form mismatch err=%v", err)
		}
	})
}

// TestAddRelu: thin add+relu shell (torch pin + FD).
func TestAddRelu(t *testing.T) {
	a, _ := New([]float64{1, -2}, 2)
	b, _ := New([]float64{3, 4}, 2)
	y, err := AddRelu(a, b)
	if err != nil {
		t.Fatal(err)
	}
	moreCheck(t, "add_relu", y.Data(), []float64{4, 2}, 1e-12)
	runFD(t, "add_relu", []*Tensor[float64]{moreF64(t, []float64{1, -2}, 2), moreF64(t, []float64{3, 4}, 2)},
		func(ls []*Tensor[float64]) (*Tensor[float64], error) { return AddRelu(ls[0], ls[1]) })
	am, _ := New([]float64{1, -2}, 2)
	ym, err := am.AddRelu(b)
	if err != nil || !slices.Equal(y.Data(), ym.Data()) {
		t.Fatalf("dual form mismatch err=%v", err)
	}
}

// TestLinearCombination: torch _compute_linear_combination pins (forward
// values from the f32 op; gradients analytic — torch ships no derivative).
func TestLinearCombination(t *testing.T) {
	t.Run("torchPinned3D", func(t *testing.T) {
		ts, _ := New([]float64{0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11}, 2, 2, 3)
		cs, _ := New([]float64{1, 0.5, 2, -1, 0, 1, 1, 1}, 2, 2, 2)
		y, err := LinearCombination(ts, cs)
		if err != nil {
			t.Fatal(err)
		}
		moreCheck(t, "clc3", y.Data(), []float64{
			1.5, 3, 4.5, -3, -2, -1,
			9, 10, 11, 15, 17, 19}, 1e-9)
	})

	t.Run("torchPinned2D", func(t *testing.T) {
		ts, _ := New([]float64{0, 1, 2, 3, 4, 5}, 2, 3)
		cs, _ := New([]float64{1, 0.5, 2, -1}, 2, 2)
		y, err := LinearCombination(ts, cs)
		if err != nil {
			t.Fatal(err)
		}
		moreCheck(t, "clc2", y.Data(), []float64{1.5, 3, 4.5, -3, -2, -1}, 1e-9)
	})

	t.Run("gradientsAndFD", func(t *testing.T) {
		runFDAll(t, "clc", []*Tensor[float64]{
			moreF64(t, []float64{0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11}, 2, 2, 3),
			moreF64(t, []float64{1, 0.5, 2, -1, 0, 1, 1, 1}, 2, 2, 2),
		}, func(ls []*Tensor[float64]) (*Tensor[float64], error) {
			return LinearCombination(ls[0], ls[1])
		})
	})

	t.Run("errorAndDualForm", func(t *testing.T) {
		bad, _ := New(make([]float64, 6), 3, 2)
		cs, _ := New(make([]float64, 8), 2, 2, 2)
		if _, err := LinearCombination(bad, cs); err == nil {
			t.Fatal("channel mismatch should error")
		}
		ts, _ := New([]float64{0, 1, 2, 3, 4, 5}, 2, 3)
		c2, _ := New([]float64{1, 0.5, 2, -1}, 2, 2)
		yf, err := LinearCombination(ts, c2)
		if err != nil {
			t.Fatal(err)
		}
		ym, err := ts.LinearCombination(c2)
		if err != nil || !slices.Equal(yf.Data(), ym.Data()) {
			t.Fatalf("dual form mismatch err=%v", err)
		}
	})
}

// --- Kron ---

// torch 探针：kron([[1,2],[3,4]],[[5,6],[7,8]]) 4×4 钉值；grad a 全 26、
// b 全 10（sum 后探针）；1D [1,2]⊗[3,4,5] = [3,4,5,6,8,10]。
func TestKron(t *testing.T) {
	a, _ := New([]float64{1, 2, 3, 4}, 2, 2)
	b, _ := New([]float64{5, 6, 7, 8}, 2, 2)
	k, err := Kron(a, b)
	if err != nil {
		t.Fatalf("Kron: %v", err)
	}
	if !slices.Equal(k.impl.sizes, []int{4, 4}) {
		t.Fatalf("kron shape %v, want [4,4]", k.impl.sizes)
	}
	want := []float64{
		5, 6, 10, 12,
		7, 8, 14, 16,
		15, 18, 20, 24,
		21, 24, 28, 32,
	}
	for i, w := range want {
		if math.Abs(flatValue(k, i)-w) > 1e-12 {
			t.Errorf("kron[%d] = %v, want %v", i, flatValue(k, i), w)
		}
	}
	// 1D（探针 [1,2]⊗[3,4,5]）。
	a1, _ := New([]float64{1, 2}, 2)
	b1, _ := New([]float64{3, 4, 5}, 3)
	k1, err := Kron(a1, b1)
	if err != nil {
		t.Fatalf("Kron 1d: %v", err)
	}
	wantF64(t, "kron 1d", k1, []float64{3, 4, 5, 6, 8, 10}, 1e-12)
	// rank 混合（探针 [2]⊗[2,2] shape [2,4]；[2,3]⊗[3] → [2,9]）。
	c1, _ := New([]float64{1, 2}, 2)
	d2, _ := New([]float64{1, 2, 3, 4}, 2, 2)
	k2, err := Kron(c1, d2)
	if err != nil {
		t.Fatalf("Kron mixed: %v", err)
	}
	if !slices.Equal(k2.impl.sizes, []int{2, 4}) {
		t.Errorf("kron mixed shape %v, want [2,4]", k2.impl.sizes)
	}
	// 0-dim（探针 shape [2,3]，值缩放）。
	s0, _ := New([]float64{2}, 1)
	e2, _ := New([]float64{1, 2, 3, 4, 5, 6}, 2, 3)
	k3, err := Kron(s0, e2)
	if err != nil {
		t.Fatalf("Kron 0d: %v", err)
	}
	if !slices.Equal(k3.impl.sizes, []int{2, 3}) {
		t.Errorf("kron 0d shape %v, want [2,3]", k3.impl.sizes)
	}
	for i := range 6 {
		if math.Abs(flatValue(k3, i)-2*float64(i+1)) > 1e-12 {
			t.Errorf("kron 0d[%d] = %v", i, flatValue(k3, i))
		}
	}
	// 梯度（torch 探针 sum 后 a 全 26、b 全 10）。
	ag, _ := New([]float64{1, 2, 3, 4}, 2, 2)
	_ = ag.SetRequiresGrad(true)
	bg, _ := New([]float64{5, 6, 7, 8}, 2, 2)
	_ = bg.SetRequiresGrad(true)
	kg, err := Kron(ag, bg)
	if err != nil {
		t.Fatalf("Kron grad: %v", err)
	}
	sg, _ := kg.Sum()
	if err := sg.Backward(nil); err != nil {
		t.Fatalf("Backward: %v", err)
	}
	for i := range 4 {
		if flatValue(ag.Grad(), i) != 26 {
			t.Errorf("kron grad a[%d] = %v, want 26", i, flatValue(ag.Grad(), i))
		}
		if flatValue(bg.Grad(), i) != 10 {
			t.Errorf("kron grad b[%d] = %v, want 10", i, flatValue(bg.Grad(), i))
		}
	}
}

// --- Inner ---

// torch 探针：inner([[1,2],[3,4]],[1,1]) = [3,7]；inner([1,2],[3,4]) = 11
// 标量；[2,3,4]·[5,4] → [2,3,5]；grad 探针（2x2 · 2x1 case）a=[1,1,1,1]
// b=[4,6]；batch 广播 grad a 行 [3,3,3,3],[12×4]；b 行 [3,5,7]×4。
func TestInner(t *testing.T) {
	a, _ := New([]float64{1, 2, 3, 4}, 2, 2)
	b, _ := New([]float64{1, 1}, 2)
	y, err := Inner(a, b)
	if err != nil {
		t.Fatalf("Inner: %v", err)
	}
	wantF64(t, "inner", y, []float64{3, 7}, 1e-12)
	// 1D·1D 标量。
	a1, _ := New([]float64{1, 2}, 2)
	b1, _ := New([]float64{3, 4}, 2)
	s, err := Inner(a1, b1)
	if err != nil {
		t.Fatalf("Inner 1d: %v", err)
	}
	if s.impl.numel != 1 || math.Abs(flatValue(s, 0)-11) > 1e-12 {
		t.Errorf("inner 1d = %v, want 11", flatValue(s, 0))
	}
	// 批广播（探针 shape [2,3,5]）。
	x3, _ := New(make([]float64, 24), 2, 3, 4)
	y2, _ := New(make([]float64, 20), 5, 4)
	bc, err := Inner(x3, y2)
	if err != nil {
		t.Fatalf("Inner bc: %v", err)
	}
	if !slices.Equal(bc.impl.sizes, []int{2, 3, 5}) {
		t.Errorf("inner bc shape %v, want [2,3,5]", bc.impl.sizes)
	}
	// 末维不匹配报错（torch 文案）。
	bad, _ := New([]float64{1, 2, 3}, 3)
	if _, err := Inner(a, bad); !errors.Is(err, ErrShapeMismatch) {
		t.Errorf("inner mismatch: %v", err)
	}
	// int64（探针 [[1,2]]·[[3,4],[5,6]] = [11,17]）。
	ai, _ := New([]int64{1, 2}, 1, 2)
	bi, _ := New([]int64{3, 4, 5, 6}, 2, 2)
	ii, err := Inner(ai, bi)
	if err != nil {
		t.Fatalf("Inner int: %v", err)
	}
	for i, w := range []int64{11, 17} {
		if flatValue(ii, i) != w {
			t.Errorf("inner int[%d] = %v, want %v", i, flatValue(ii, i), w)
		}
	}
	// 梯度（torch 探针 2x2 · [1,1]：a 全 1、b [4,6]）。
	ag, _ := New([]float64{1, 2, 3, 4}, 2, 2)
	_ = ag.SetRequiresGrad(true)
	bg, _ := New([]float64{1, 1}, 2)
	_ = bg.SetRequiresGrad(true)
	yg, err := Inner(ag, bg)
	if err != nil {
		t.Fatalf("Inner grad: %v", err)
	}
	sg, _ := yg.Sum()
	if err := sg.Backward(nil); err != nil {
		t.Fatalf("Backward: %v", err)
	}
	for i := range 4 {
		if flatValue(ag.Grad(), i) != 1 {
			t.Errorf("inner grad a[%d] = %v, want 1", i, flatValue(ag.Grad(), i))
		}
	}
	for i, w := range []float64{4, 6} {
		if math.Abs(flatValue(bg.Grad(), i)-w) > 1e-12 {
			t.Errorf("inner grad b[%d] = %v, want %v", i, flatValue(bg.Grad(), i), w)
		}
	}
}

// --- Ger ---

// torch 探针：ger == outer 逐位一致（[[1,2]]ᵀ×[3,4,5]）；2-D 报错。
func TestGer(t *testing.T) {
	a, _ := New([]float64{1, 2}, 2)
	b, _ := New([]float64{3, 4, 5}, 3)
	g, err := Ger(a, b)
	if err != nil {
		t.Fatalf("Ger: %v", err)
	}
	o, _ := Outer(a, b)
	if !slices.Equal(g.impl.data, o.impl.data) || !slices.Equal(g.impl.sizes, o.impl.sizes) {
		t.Error("ger != outer")
	}
	want := []float64{3, 4, 5, 6, 8, 10}
	for i, w := range want {
		if math.Abs(flatValue(g, i)-w) > 1e-12 {
			t.Errorf("ger[%d] = %v, want %v", i, flatValue(g, i), w)
		}
	}
	bad, _ := New([]float64{1, 2, 3, 4}, 2, 2)
	if _, err := Ger(bad, b); !errors.Is(err, ErrShapeMismatch) {
		t.Errorf("ger 2d: %v", err)
	}
}

// TestTensordotPins: torch tensordot 探针钉值（[[19,22],[43,50]]）+ FD。

func TestTensordotPins(t *testing.T) {
	a, _ := tensorFrom([]float64{1, 2, 3, 4}, []int{1, 2, 2})
	b, _ := tensorFrom([]float64{5, 6, 7, 8}, []int{1, 2, 2})
	out, err := Tensordot(a, b, []int{0, 2}, []int{0, 1})
	if err != nil {
		t.Fatalf("tensordot: %v", err)
	}
	checkW67F64(t, "tensordot vals", out.Data(), []float64{19, 22, 43, 50}, 0)
	if !shapeEq(out.Shape(), []int{2, 2}) {
		t.Fatalf("tensordot shape %v", out.Shape())
	}
	// 形状探针：[2,3,4]·[3,4,5] dims([1,2],[0,1]) → [2,5]。
	a2, _ := tensorFrom(make([]float64, 24), []int{2, 3, 4})
	b2, _ := tensorFrom(make([]float64, 60), []int{3, 4, 5})
	out2, err := Tensordot(a2, b2, []int{1, 2}, []int{0, 1})
	if err != nil {
		t.Fatalf("tensordot shape case: %v", err)
	}
	if !shapeEq(out2.Shape(), []int{2, 5}) {
		t.Fatalf("tensordot shape %v want [2,5]", out2.Shape())
	}
	// FD（随机小输入 — 数值 vs 解析）。
	af := fdLeafT([]float64{0.3, -0.2, 0.5, 0.1, 0.7, -0.4, 0.2, 0.6}, 2, 2, 2)
	bf := fdLeafT([]float64{0.1, 0.9, -0.3, 0.4, 0.2, -0.6, 0.8, 0.5}, 2, 2, 2)
	runFDAll(t, "tensordot FD", []*Tensor[float64]{af, bf}, func(ls []*Tensor[float64]) (*Tensor[float64], error) {
		return Tensordot(ls[0], ls[1], []int{2}, []int{1})
	})
	// 错误路径：收缩维不匹配（a2 [2,3,4] dim2=4 vs b2 dim0=3）。
	if _, err := Tensordot(a2, b2, []int{2}, []int{0}); err == nil || !strings.Contains(err.Error(), "contracted") {
		t.Fatal("contracted dims mismatch should error")
	}
	// dims 长度不等。
	if _, err := Tensordot(a, b, []int{0}, []int{0, 1}); err == nil {
		t.Fatal("dims length mismatch should error")
	}
}
