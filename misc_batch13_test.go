package gotorch

import (
	"math"
	"slices"
	"testing"
)

// misc_batch13 / special_extra 测试：Erfinv FD + scipy 参考值表 + 定义域；
// LogCumSumExp FD + 手算；IndexFill/TakeAlongDim 手算 + dup 索引；
// MaskedFill 广播；CountNonzero 全量/按维。FD 容差沿用 fdEps/fdTol
// （中心差分，rel < 1e-5）。

// TestFDErfinv: d/dx erf⁻¹(x) = (√π/2)·exp(erfinv(x)²) against FD.
func TestFDErfinv(t *testing.T) {
	x := fdLeafT([]float64{-0.9, -0.4, -0.1, 0.0, 0.15, 0.5, 0.8, 0.95}, 8)
	runFD(t, "erfinv", []*Tensor[float64]{x}, func(ls []*Tensor[float64]) (*Tensor[float64], error) {
		return ls[0].Erfinv()
	})
}

// TestErfinvValues pins scipy 1.16 special.erfinv table values
// (scipy >= mpmath 30 位有效数字；erfinv(0.5)=0.4769362762044697 等，
// 由 scipy.special.erfinv 直接生成后写死，f64 一致到 1 ulp)。
func TestErfinvValues(t *testing.T) {
	cases := []struct {
		x, want float64
	}{
		{0.0, 0.0},
		{0.1, 0.08885599049425769},
		{0.25, 0.2253120550121781},
		{0.5, 0.4769362762044699},
		{0.75, 0.8134198475976185},
		{0.9, 1.1630871536766743},
		{0.999, 2.3267537655135245},
		{-0.5, -0.4769362762044699},
		{-0.9, -1.1630871536766743},
	}
	for _, tc := range cases {
		for _, mk := range []func(float64) float64{
			func(v float64) float64 { return float64(float32(v)) },
			func(v float64) float64 { return v },
		} {
			x, _ := New([]float64{mk(tc.x)}, 1)
			out, err := NoGradErr(x.Erfinv)
			if err != nil {
				t.Fatalf("Erfinv(%v): %v", tc.x, err)
			}
			gi, _ := out.Item()
			tol := 1e-12
			if float64(float32(tc.x)) != tc.x {
				tol = 1e-5 // f32 舍入主导
			}
			if math.Abs(gi-tc.want) > tol {
				t.Fatalf("Erfinv(%v) = %v, want %v (tol %v)", tc.x, gi, tc.want, tol)
			}
			// 残差校验：|erf(erfinv(x)) − x| 应到 f64 精度（f32 输入
			// 的 x 已被舍入，对照舍入后的值本身即 erfinv(gi)≈gi 的自洽，
			// 严格残差用 f64 分支检验）。
			if float64(float32(tc.x)) != tc.x {
				continue
			}
			if res := math.Abs(math.Erf(gi) - tc.x); res > 1e-12 {
				t.Fatalf("erf(erfinv(%v)) residual %v", tc.x, res)
			}
		}
	}
}

// TestErfinvDomain: ±1 → ±Inf, |x|>1 → NaN, 全实数域其余有限。
func TestErfinvDomain(t *testing.T) {
	x, _ := New([]float64{1, -1, 0.5, -0.5, math.Nextafter(1, 0)}, 5)
	out, err := NoGradErr(x.Erfinv)
	if err != nil {
		t.Fatal(err)
	}
	d := out.Data()
	if !math.IsInf(d[0], 1) || !math.IsInf(d[1], -1) {
		t.Fatalf("erfinv(±1) = %v, %v (want ±Inf)", d[0], d[1])
	}
	if math.IsNaN(d[2]) || math.IsNaN(d[3]) || math.IsInf(d[2], 0) {
		t.Fatalf("erfinv(±0.5) = %v, %v (want finite)", d[2], d[3])
	}
	if d[4] < 5 {
		t.Fatalf("erfinv(nextafter(1)) = %v (want large finite)", d[4])
	}
	big, _ := New([]float64{1.5, -2}, 2)
	ob, err := NoGradErr(big.Erfinv)
	if err != nil {
		t.Fatal(err)
	}
	for _, v := range ob.Data() {
		if !math.IsNaN(v) {
			t.Fatalf("erfinv(|x|>1) = %v (want NaN)", v)
		}
	}
}

// TestFDLogCumSumExp checks the suffix-softmax backward against FD.
func TestFDLogCumSumExp(t *testing.T) {
	x := fdLeafT([]float64{-1, 0.5, 2, -0.3, 1.1, 0.2}, 2, 3)
	runFDAll(t, "logcumsumexp", []*Tensor[float64]{x}, func(ls []*Tensor[float64]) (*Tensor[float64], error) {
		return ls[0].LogCumSumExp(1)
	})
	x2 := fdLeafT([]float64{0.3, -2, 1.5, 0.7}, 4)
	runFD(t, "logcumsumexp1d", []*Tensor[float64]{x2}, func(ls []*Tensor[float64]) (*Tensor[float64], error) {
		return ls[0].LogCumSumExp(-1)
	})
}

// TestLogCumSumExpHand: 手算对照 torch.logcumsumexp 2.12.1 表值（f64）：
// lane [1,2,3] → [1, log(e+e²), log(e+e²+e³)]；lane [3,1,2] →
// [3, log(e³+e), log(e³+e+e²)]（末位 = 3.4076059644443806）。
func TestLogCumSumExpHand(t *testing.T) {
	x := f64T(t, []float64{1, 2, 3, 3, 1, 2}, 2, 3)
	out, err := NoGradErr(func() (*Tensor[float64], error) { return x.LogCumSumExp(1) })
	if err != nil {
		t.Fatal(err)
	}
	want := []float64{1, 2.3132616875182226, 3.4076059644443806, 3, 3.1269280110429727, 3.4076059644443806}
	if !approxF(out.Data(), want, 1e-12) {
		t.Fatalf("logcumsumexp %v, want %v", out.Data(), want)
	}
	// 稳定性：大数不溢出。exp(1000) 会溢出，log 域结果应 ≈ 1000+log(k)。
	big := f64T(t, []float64{1000, 1000, 1000}, 3)
	bout, err := NoGradErr(func() (*Tensor[float64], error) { return big.LogCumSumExp(0) })
	if err != nil {
		t.Fatal(err)
	}
	bw := bout.Data()
	if !approxF(bw, []float64{1000, 1000 + math.Log(2), 1000 + math.Log(3)}, 1e-9) {
		t.Fatalf("logcumsumexp big %v", bw)
	}
}

// TestIndexFill: 手算 forward + backward（含 dup 索引：写同值无歧义，
// backward 的 index 位置恒 0，dup 不叠加）。
func TestIndexFill(t *testing.T) {
	x := f64T(t, []float64{1, 2, 3, 4, 5, 6}, 2, 3)
	idx, _ := New([]int64{0, 2}, 2)
	out, err := x.IndexFill(1, idx, 9)
	if err != nil {
		t.Fatal(err)
	}
	if !approxF(out.Data(), []float64{9, 2, 9, 9, 5, 9}, 0) {
		t.Fatalf("index_fill %v", out.Data())
	}
	// dup 索引 forward：同值重复写，结果一致。
	idxDup, _ := New([]int64{1, 1}, 2)
	outDup, err := x.IndexFill(1, idxDup, 5)
	if err != nil {
		t.Fatal(err)
	}
	if !approxF(outDup.Data(), []float64{1, 5, 3, 4, 5, 6}, 0) {
		t.Fatalf("index_fill dup %v", outDup.Data())
	}
	// backward：leaf 上建图，seed 全 1；index 位置 0，其余 1。
	a := fdLeafT([]float64{1, 2, 3, 4, 5, 6}, 2, 3)
	g, err := a.IndexFill(1, idx, 9)
	if err != nil {
		t.Fatal(err)
	}
	seed, _ := Ones[float64](2, 3)
	if err := g.Backward(seed); err != nil {
		t.Fatal(err)
	}
	if !approxF(a.Grad().Data(), []float64{0, 1, 0, 0, 1, 0}, 0) {
		t.Fatalf("index_fill grad %v", a.Grad().Data())
	}
	// dup 索引 backward：同预期（index 位置 0，无歧义叠加）。新 leaf，
	// 避免与上一个 backward 的梯度累加。
	b := fdLeafT([]float64{1, 2, 3, 4, 5, 6}, 2, 3)
	g2, err := b.IndexFill(1, idxDup, 5)
	if err != nil {
		t.Fatal(err)
	}
	if err := g2.Backward(seed); err != nil {
		t.Fatal(err)
	}
	if !approxF(b.Grad().Data(), []float64{1, 0, 1, 1, 0, 1}, 0) {
		t.Fatalf("index_fill dup grad %v", b.Grad().Data())
	}
	// dim=0 与负 dim。
	idx0, _ := New([]int64{1}, 1)
	out0, err := x.IndexFill(-2, idx0, -1)
	if err != nil {
		t.Fatal(err)
	}
	if !approxF(out0.Data(), []float64{1, 2, 3, -1, -1, -1}, 0) {
		t.Fatalf("index_fill dim0 %v", out0.Data())
	}
	// 越界报错。
	idxBad, _ := New([]int64{3}, 1)
	if _, err := x.IndexFill(1, idxBad, 0); err == nil {
		t.Fatal("out-of-range index must error")
	}
}

// TestTakeAlongDim: 对照 aten take_along_dim 手算 + dup 索引 scatter-add。
func TestTakeAlongDim(t *testing.T) {
	x := f64T(t, []float64{1, 2, 3, 4, 5, 6}, 2, 3)
	idx, _ := New([]int64{0, 2, 1, 1}, 2, 2)
	out, err := TakeAlongDim[float64](x, idx, 1)
	if err != nil {
		t.Fatal(err)
	}
	// row0: [x00,x02]=[1,3]; row1: [x11,x11]=[5,5]。
	if !approxF(out.Data(), []float64{1, 3, 5, 5}, 0) {
		t.Fatalf("take_along_dim %v", out.Data())
	}
	// dim=0，index (2,1) 形状 [2,1]（非 d 维广播为 stride-0，输出 (2,3)）。
	idx0, _ := New([]int64{1, 0}, 2, 1)
	out0, err := TakeAlongDim[float64](x, idx0, 0)
	if err != nil {
		t.Fatal(err)
	}
	if !slices.Equal(out0.Shape(), []int{2, 3}) {
		t.Fatalf("take_along_dim dim0 shape %v", out0.Shape())
	}
	if !approxF(out0.Data(), []float64{4, 5, 6, 1, 2, 3}, 0) {
		t.Fatalf("take_along_dim dim0 %v", out0.Data())
	}
	// backward + dup 索引：g 全 1，dup 位置 scatter-add 累加 2。
	a := fdLeafT([]float64{1, 2, 3, 4, 5, 6}, 2, 3)
	idxDup, _ := New([]int64{0, 0, 2, 2}, 2, 2)
	g, err := TakeAlongDim[float64](a, idxDup, 1)
	if err != nil {
		t.Fatal(err)
	}
	seed, _ := Ones[float64](2, 2)
	if err := g.Backward(seed); err != nil {
		t.Fatal(err)
	}
	if !approxF(a.Grad().Data(), []float64{2, 0, 0, 2, 0, 0}, 0) {
		t.Fatalf("take dup grad %v", a.Grad().Data())
	}
	// 越界报错。
	idxBad, _ := New([]int64{0, 3}, 2, 1)
	if _, err := TakeAlongDim[float64](x, idxBad, 1); err == nil {
		t.Fatal("out-of-range index must error")
	}
}

// TestMaskedFillBroadcast: mask (2,1) 广播到 (2,3)。
func TestMaskedFillBroadcast(t *testing.T) {
	x := f64T(t, []float64{1, 2, 3, 4, 5, 6}, 2, 3)
	mask, _ := New([]bool{true, false, false}, 1, 3)
	out, err := x.MaskedFill(mask, -7)
	if err != nil {
		t.Fatal(err)
	}
	if !approxF(out.Data(), []float64{-7, 2, 3, -7, 5, 6}, 0) {
		t.Fatalf("masked_fill bcast %v", out.Data())
	}
	// backward：mask=true 位置 0；广播位置按展开掩码。
	a := fdLeafT([]float64{1, 2, 3, 4, 5, 6}, 2, 3)
	g, err := a.MaskedFill(mask, -7)
	if err != nil {
		t.Fatal(err)
	}
	seed, _ := Ones[float64](2, 3)
	if err := g.Backward(seed); err != nil {
		t.Fatal(err)
	}
	if !approxF(a.Grad().Data(), []float64{0, 1, 1, 0, 1, 1}, 0) {
		t.Fatalf("masked_fill bcast grad %v", a.Grad().Data())
	}
	// 广播 FD（mask 沿 dim0 重复，梯度沿该维被掩码切分）。新 leaf，
	// 避免 checkGrad 读到上一个 backward 留下的旧梯度。
	mask2, _ := New([]bool{true, false}, 2, 1)
	runFDAll(t, "maskedFillBcast", []*Tensor[float64]{fdLeafT([]float64{1, 2, 3, 4, 5, 6}, 2, 3)}, func(ls []*Tensor[float64]) (*Tensor[float64], error) {
		return ls[0].MaskedFill(mask2, 5)
	})
	// 不可广播报错（(4,) 右对齐 dim1: 4≠3 且均非 1）。
	badMask, _ := New([]bool{true, false, true, false}, 4)
	if _, err := x.MaskedFill(badMask, 0); err == nil {
		t.Fatal("non-broadcastable mask must error")
	}
	// 同形旧用例仍成立（升级不回归）。
	same, _ := New([]bool{true, false, false, true}, 2, 2)
	x2 := f64T(t, []float64{1, 2, 3, 4}, 2, 2)
	out2, err := x2.MaskedFill(same, -1)
	if err != nil {
		t.Fatal(err)
	}
	if !approxF(out2.Data(), []float64{-1, 2, 3, -1}, 0) {
		t.Fatalf("masked_fill same %v", out2.Data())
	}
}

func eqInt64s(a, b []int64) bool {
	if len(a) != len(b) {
		return false
	}
	for i := range a {
		if a[i] != b[i] {
			return false
		}
	}
	return true
}

// TestCountNonzero: 全量与按维手算；int64 输出；dims 校验。
func TestCountNonzero(t *testing.T) {
	x := f64T(t, []float64{1, 0, 2, 0, 0, 3}, 2, 3)
	all, err := CountNonzero(x)
	if err != nil {
		t.Fatal(err)
	}
	if v, _ := all.Item(); v != 3 {
		t.Fatalf("count_nonzero all %v", v)
	}
	if len(all.Shape()) != 0 {
		t.Fatalf("count_nonzero shape %v", all.Shape())
	}
	d0, err := CountNonzero(x, 0)
	if err != nil {
		t.Fatal(err)
	}
	if !eqInt64s(d0.Data(), []int64{1, 0, 2}) {
		t.Fatalf("count dim0 %v", d0.Data())
	}
	d1, err := CountNonzero(x, -1)
	if err != nil {
		t.Fatal(err)
	}
	if !eqInt64s(d1.Data(), []int64{2, 1}) {
		t.Fatalf("count dim1 %v", d1.Data())
	}
	// 多维 dims。
	xyz, _ := New([]int64{0, 1, 2, 0, 3, 0, 0, 0, 0, 1, 0, 1}, 2, 2, 3)
	cnt, err := CountNonzero(xyz, 1, 2)
	if err != nil {
		t.Fatal(err)
	}
	if !eqInt64s(cnt.Data(), []int64{3, 2}) {
		t.Fatalf("count dims(1,2) %v", cnt.Data())
	}
	if _, err := CountNonzero(x, 2); err == nil {
		t.Fatal("dim out of range must error")
	}
	// 无梯度：非 leaf 不建图（count_nonzero 不可微）。
	if _, err := CountNonzero(f64T(t, []float64{0}, 1)); err != nil {
		t.Fatal(err)
	}
}
