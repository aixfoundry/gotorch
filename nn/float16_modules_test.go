package nn

import (
	"math"
	"testing"

	gotorch "github.com/aixfoundry/gotorch"
)

// float16_modules_test.go：nn 模块以 Float16 实例化跑通（Module[T]
// 约束为 gotorch.DType，含 half）+ 端到端 Linear+ReLU+
// Linear 前向/反向冒烟，与 f32 参照（同结构 f32 图）对照。

func f16t(t *testing.T, vals []float32, dims ...int) *gotorch.Tensor[gotorch.Float16] {
	t.Helper()
	x := make([]gotorch.Float16, len(vals))
	for i, v := range vals {
		x[i] = gotorch.F16(v)
	}
	tt, err := gotorch.New(x, dims...)
	if err != nil {
		t.Fatal(err)
	}
	return tt
}

// TestF16LinearModule: Linear[T=Float16] 前向 = MatMul+bias（torch F.linear
// 的 fused addmm ≤1 ulp）；反向链路可微。
func TestF16LinearModule(t *testing.T) {
	lin, err := NewLinear[gotorch.Float16](4, 3, true)
	if err != nil {
		t.Fatal(err)
	}
	wv := []float32{0.25, -0.75, 1.5, 0.125, -1, 0.5, 2, -0.375, 0.875, -1.25, 0.625, 1.75}
	bv := []float32{0.5, -0.25, 1}
	// 初始化后的 Parameter 带 grad 标记：先摘标记再写入测试权重
	_ = lin.Weight().SetRequiresGrad(false)
	_ = lin.Bias().SetRequiresGrad(false)
	if _, err := lin.Weight().CopyInplace(f16t(t, wv, 3, 4)); err != nil {
		t.Fatal(err)
	}
	if _, err := lin.Bias().CopyInplace(f16t(t, bv, 3)); err != nil {
		t.Fatal(err)
	}
	_ = lin.Weight().SetRequiresGrad(true)
	_ = lin.Bias().SetRequiresGrad(true)
	x := f16t(t, []float32{0.5, -1.25, 2, 0.125, -0.75, 1.5, -2, 0.25}, 2, 4)
	_ = x.SetRequiresGrad(true)
	out, err := lin.Forward(x)
	if err != nil {
		t.Fatalf("Linear f16 forward: %v", err)
	}
	if !gotorch.ShapeEq(out.Shape(), []int{2, 3}) {
		t.Fatalf("Linear out shape %v", out.Shape())
	}
	// fused addmm 参照 ≤1 ulp
	wt, _ := lin.Weight().T()
	ref, err := gotorch.Addmm(lin.Bias(), x, wt, gotorch.FromFloat64[gotorch.Float16](1), gotorch.FromFloat64[gotorch.Float16](1))
	if err != nil {
		t.Fatal(err)
	}
	for i := range 6 {
		wv64 := float64(ref.Impl.Data[i].Float32())
		gv64 := float64(out.Impl.Data[i].Float32())
		if math.Abs(wv64-gv64) > 2*0.001 {
			t.Errorf("Linear[%d] = %v, fused %v", i, gv64, wv64)
		}
	}
	// backward 跑通
	g := f16t(t, []float32{1, 1, 1, 1, 1, 1}, 2, 3)
	if err := out.Backward(g); err != nil {
		t.Fatalf("Linear f16 backward: %v", err)
	}
	if x.Grad() == nil || x.Grad().Numel() != 8 {
		t.Fatalf("Linear dx %v", x.Grad())
	}
}

// TestF16NormModules: LayerNorm/BatchNorm2d/Embedding/RNN cell 以 Float16
// 实例化各跑一次前向（模块内核全部落在 root half 路径上）。
func TestF16NormModules(t *testing.T) {
	ln, err := NewLayerNorm[gotorch.Float16]([]int{4}, 1e-5, true)
	if err != nil {
		t.Fatal(err)
	}
	x := f16t(t, []float32{1, -2, 0.5, 3, -0.5, 2, -1, 0.25}, 2, 4)
	out, err := ln.Forward(x)
	if err != nil {
		t.Fatalf("LayerNorm f16: %v", err)
	}
	ref, err := gotorch.LayerNorm(x, []int{4}, ln.Weight(), ln.Bias(), 1e-5)
	if err != nil {
		t.Fatal(err)
	}
	for i := range 8 {
		if out.Impl.Data[i].Float32() != ref.Impl.Data[i].Float32() {
			t.Errorf("LayerNorm[%d] = %v, want %v", i, out.Impl.Data[i].Float32(), ref.Impl.Data[i].Float32())
		}
	}
	bn, err := NewBatchNorm2d[gotorch.Float16](2, 0.1, 1e-5)
	if err != nil {
		t.Fatal(err)
	}
	xn := f16t(t, []float32{1, -2, 0.5, 3, -0.5, 2, -1, 0.25}, 1, 2, 2, 2)
	outB, err := bn.Forward(xn)
	if err != nil {
		t.Fatalf("BatchNorm2d f16: %v", err)
	}
	if !gotorch.ShapeEq(outB.Shape(), []int{1, 2, 2, 2}) {
		t.Fatalf("BatchNorm2d shape %v", outB.Shape())
	}
	emb, err := NewEmbedding[gotorch.Float16](4, 3, -1)
	if err != nil {
		t.Fatal(err)
	}
	idx, _ := gotorch.New([]int64{0, 2}, 2)
	outE, err := emb.Forward(idx)
	if err != nil {
		t.Fatalf("Embedding f16: %v", err)
	}
	if !gotorch.ShapeEq(outE.Shape(), []int{2, 3}) {
		t.Fatalf("Embedding shape %v", outE.Shape())
	}
	// LSTM cell（half 门控）
	ihv := make([]float32, 36)
	for i := range ihv {
		ihv[i] = float32(i%7-3) * 0.25
	}
	zeros3 := f16t(t, []float32{0, 0, 0}, 1, 3)
	hy, cy, err := gotorch.LstmCell(f16t(t, []float32{0.5, -1.25, 2}, 1, 3), zeros3, zeros3,
		f16t(t, ihv, 12, 3), f16t(t, ihv, 12, 3),
		f16t(t, make([]float32, 12), 12), f16t(t, make([]float32, 12), 12))
	if err != nil {
		t.Fatalf("LstmCell f16: %v", err)
	}
	if !gotorch.ShapeEq(hy.Shape(), []int{1, 3}) || !gotorch.ShapeEq(cy.Shape(), []int{1, 3}) {
		t.Fatalf("LstmCell shapes %v %v", hy.Shape(), cy.Shape())
	}
}

// TestF16E2ESmoke: Float16 Linear+ReLU+Linear 前向+反向 vs f32 参照。
// f16 链路逐级 RNE 编码（GEMM 编码 + half 加 bias + ReLU 编码），与 f32
// 全链的差为多级舍入；容差 0.06（|值|≤16 的数个 half ulp）。
func TestF16E2ESmoke(t *testing.T) {
	w1v := []float32{0.25, -0.75, 1.5, 0.125, -1, 0.5, 2, -0.375, 0.875, -1.25, 0.625, 1.75}
	b1v := []float32{0.5, -0.25, 1}
	w2v := []float32{1, -0.5, 0.25, -2, 1.5, -0.125, 0.75, 0.375, -1.5}
	b2v := []float32{-0.5, 2, 0.25}
	xv := []float32{0.5, -1.25, 2, 0.125, -0.75, 1.5, -2, 0.25}

	// f16 网络
	x := f16t(t, xv, 2, 4)
	l1, err := NewLinear[gotorch.Float16](4, 3, true)
	if err != nil {
		t.Fatal(err)
	}
	l2, err := NewLinear[gotorch.Float16](3, 3, true)
	if err != nil {
		t.Fatal(err)
	}
	for _, p := range []struct {
		w *gotorch.Tensor[gotorch.Float16]
		v []float32
		d []int
	}{{l1.Weight(), w1v, []int{3, 4}}, {l1.Bias(), b1v, []int{3}}, {l2.Weight(), w2v, []int{3, 3}}, {l2.Bias(), b2v, []int{3}}} {
		_ = p.w.SetRequiresGrad(false)
		if _, err := p.w.CopyInplace(f16t(t, p.v, p.d...)); err != nil {
			t.Fatal(err)
		}
		_ = p.w.SetRequiresGrad(true)
	}
	h, err := l1.Forward(x)
	if err != nil {
		t.Fatal(err)
	}
	hr, err := h.Relu()
	if err != nil {
		t.Fatal(err)
	}
	y, err := l2.Forward(hr)
	if err != nil {
		t.Fatal(err)
	}

	// f32 参照：同结构 f32 图（同数值输入/权重）
	x32, _ := gotorch.New(xv, 2, 4)
	w132, _ := gotorch.New(w1v, 3, 4)
	b132, _ := gotorch.New(b1v, 3)
	w232, _ := gotorch.New(w2v, 3, 3)
	b232, _ := gotorch.New(b2v, 3)
	wt132, _ := w132.T()
	hf, err := gotorch.MatMul(x32, wt132)
	if err != nil {
		t.Fatal(err)
	}
	hf, err = hf.Add(b132)
	if err != nil {
		t.Fatal(err)
	}
	hfr, err := hf.Relu()
	if err != nil {
		t.Fatal(err)
	}
	wt232, _ := w232.T()
	yf, err := gotorch.MatMul(hfr, wt232)
	if err != nil {
		t.Fatal(err)
	}
	yf, err = yf.Add(b232)
	if err != nil {
		t.Fatal(err)
	}
	var maxD float64
	for i := range 6 {
		want := float64(yf.Impl.Data[i])
		got := float64(y.Impl.Data[i].Float32())
		if d := math.Abs(got - want); d > maxD {
			maxD = d
		}
	}
	t.Logf("e2e f16 vs f32 max |diff| = %v", maxD)
	if maxD > 0.06 {
		t.Fatalf("e2e f16 vs f32 max diff %v > 0.06", maxD)
	}

	// backward：dx 形状正确、非全零
	_ = x.SetRequiresGrad(true)
	h2, err := l1.Forward(x)
	if err != nil {
		t.Fatal(err)
	}
	h2r, err := h2.Relu()
	if err != nil {
		t.Fatal(err)
	}
	y2, err := l2.Forward(h2r)
	if err != nil {
		t.Fatal(err)
	}
	g := f16t(t, []float32{1, 1, 1, 1, 1, 1}, 2, 3)
	if err := y2.Backward(g); err != nil {
		t.Fatalf("e2e backward: %v", err)
	}
	dx := x.Grad()
	if dx == nil || !gotorch.ShapeEq(dx.Shape(), []int{2, 4}) {
		t.Fatalf("e2e dx shape %v", dx.Shape())
	}
	nonzero := 0
	for _, v := range dx.Impl.Data {
		if v.Float32() != 0 {
			nonzero++
		}
	}
	if nonzero == 0 {
		t.Fatal("e2e dx all zero")
	}
}

// TestF16ConvModule: nn.Conv2d[Float16]（forward 走 root MatMul，backward
// 走 nn 自有 convGradInput/convWeightGrad 内核——generic.go 助手接
// asFloat64/fromFloat64 decode 链后与 root Conv2d 反向一致）。
func TestF16ConvModule(t *testing.T) {
	c, err := NewConv2d[gotorch.Float16](2, 3, [2]int{3, 3}, [2]int{1, 1}, [2]int{0, 0}, [2]int{1, 1}, true, 1)
	if err != nil {
		t.Fatal(err)
	}
	xv := make([]float32, 32)
	for i := range xv {
		xv[i] = float32(i%5-2) * 0.25
	}
	wv := make([]float32, 54)
	for i := range wv {
		wv[i] = float32(i%7-3) * 0.125
	}
	bv := []float32{0.5, -0.25, 1}
	_ = c.weight.SetRequiresGrad(false)
	_ = c.bias.SetRequiresGrad(false)
	if _, err := c.weight.CopyInplace(f16t(t, wv, 3, 2, 3, 3)); err != nil {
		t.Fatal(err)
	}
	if _, err := c.bias.CopyInplace(f16t(t, bv, 3)); err != nil {
		t.Fatal(err)
	}
	_ = c.weight.SetRequiresGrad(true)
	_ = c.bias.SetRequiresGrad(true)
	x := f16t(t, xv, 1, 2, 4, 4)
	_ = x.SetRequiresGrad(true)
	out, err := c.Forward(x)
	if err != nil {
		t.Fatalf("Conv2d f16 forward: %v", err)
	}
	// 前向对照 root Conv2d（同权重/bias/输入，位级）
	ref, err := gotorch.Conv2d(x, c.weight, c.bias, []int{1}, []int{0}, []int{1}, 1)
	if err != nil {
		t.Fatal(err)
	}
	for i := range out.Impl.Data {
		if out.Impl.Data[i].Float32() != ref.Impl.Data[i].Float32() {
			t.Fatalf("Conv2d fwd[%d] = %v, want %v", i, out.Impl.Data[i].Float32(), ref.Impl.Data[i].Float32())
		}
	}
	// backward：dx/dw/db 与 root conv 反向一致（root 已钉 torch 位型）
	g := f16t(t, []float32{1, -1, 0.5, 2, -0.5, 1, 0.25, -2, 1.5, 0.75, -1, 0.125}, 1, 3, 2, 2)
	if err := out.Backward(g); err != nil {
		t.Fatalf("Conv2d f16 backward: %v", err)
	}
	xg, wg, bg := x.Grad(), c.weight.Grad(), c.bias.Grad()
	xr := f16t(t, xv, 1, 2, 4, 4)
	_ = xr.SetRequiresGrad(true)
	wr := f16t(t, wv, 3, 2, 3, 3)
	_ = wr.SetRequiresGrad(true)
	br := f16t(t, bv, 3)
	_ = br.SetRequiresGrad(true)
	refOut, err := gotorch.Conv2d(xr, wr, br, []int{1}, []int{0}, []int{1}, 1)
	if err != nil {
		t.Fatal(err)
	}
	if err := refOut.Backward(g); err != nil {
		t.Fatal(err)
	}
	for i := range xg.Impl.Data {
		if xg.Impl.Data[i].Float32() != xr.Grad().Impl.Data[i].Float32() {
			t.Errorf("conv dx[%d] = %v, want %v", i, xg.Impl.Data[i].Float32(), xr.Grad().Impl.Data[i].Float32())
		}
	}
	for i := range wg.Impl.Data {
		if wg.Impl.Data[i].Float32() != wr.Grad().Impl.Data[i].Float32() {
			t.Errorf("conv dw[%d] = %v, want %v", i, wg.Impl.Data[i].Float32(), wr.Grad().Impl.Data[i].Float32())
		}
	}
	for i := range bg.Impl.Data {
		if bg.Impl.Data[i].Float32() != br.Grad().Impl.Data[i].Float32() {
			t.Errorf("conv db[%d] = %v, want %v", i, bg.Impl.Data[i].Float32(), br.Grad().Impl.Data[i].Float32())
		}
	}
}

// TestF16RNNSequencePin: 双向 nn.RNN（in=2,H=2,T=3,N=2,batch_first）整链
// Float16 前向钉值——序列模块逐时间步 cell + 双向 [fwd;bwd] 拼接 + hN 按
// [l0_fwd, l0_bwd] 行序堆叠全部走泛型 dtype，与 f32 共用 runSeq。钉值经真
// torch 2.4.0+cu121（CUDA half）探针：weight w(r,c)=s*(r*cols+c+1)
// （weight_ih s=0.01、weight_hh s=0.02），bias_ih=0.3-0.1r，bias_hh=0.2-0.1r，
// x[n,t,c]=0.1*(n*6+t*2+c+1)-0.5。torch CUDA half 累加顺序与 Go half 内核
// 不同，容差 0.02（|v|≤1 处数个 half ulp）。
func TestF16RNNSequencePin(t *testing.T) {
	rnn, err := NewRNN[gotorch.Float16](2, 2, 1, "tanh", true, true, 0, true, 0)
	if err != nil {
		t.Fatal(err)
	}
	sd := rnn.StateDict()
	for _, suf := range []string{"", "_reverse"} {
		for _, p := range []struct {
			name  string
			rows  int
			scale float64
			bias  bool
			b     float64
		}{{"weight_ih_l0" + suf, 2, 0.01, false, 0}, {"weight_hh_l0" + suf, 2, 0.02, false, 0},
			{"bias_ih_l0" + suf, 2, 0, true, 0.3}, {"bias_hh_l0" + suf, 2, 0, true, 0.2}} {
			// Direct storage write (setRows pattern); the leaf-parameter
			// in-place op Set_ would trip the grad guard.
			d := sd[p.name].Data()
			for i := range d {
				if p.bias {
					d[i] = gotorch.F16(float32(p.b - 0.1*float64(i)))
					continue
				}
				d[i] = gotorch.F16(float32(p.scale * float64(i+1)))
			}
		}
	}
	x := f16t(t, []float32{
		0.1*1 - 0.5, 0.1*2 - 0.5, 0.1*3 - 0.5, 0.1*4 - 0.5, 0.1*5 - 0.5, 0.1*6 - 0.5,
		0.1*7 - 0.5, 0.1*8 - 0.5, 0.1*9 - 0.5, 0.1*10 - 0.5, 0.1*11 - 0.5, 0.1*12 - 0.5,
	}, 2, 3, 2)
	out, hn, err := rnn.Forward(x, nil)
	if err != nil {
		t.Fatal(err)
	}
	wantOut := []float32{0.4541, 0.269, 0.4719, 0.3191, 0.4746, 0.3264, 0.4753, 0.3286,
		0.4812, 0.344, 0.4636, 0.2949, 0.4685, 0.3076, 0.4873, 0.3601,
		0.4897, 0.3667, 0.4907, 0.3689, 0.4963, 0.384, 0.4778, 0.3328}
	wantHN := []float32{0.4812, 0.344, 0.4963, 0.384, 0.4719, 0.3191, 0.4873, 0.3601}
	gotOut := out.Contiguous().Data()
	for i := range wantOut {
		if d := gotOut[i].Float32() - wantOut[i]; d > 0.02 || d < -0.02 {
			t.Errorf("out[%d] = %v, want %v (±0.02)", i, gotOut[i].Float32(), wantOut[i])
		}
	}
	gotHN := hn.Contiguous().Data()
	for i := range wantHN {
		if d := gotHN[i].Float32() - wantHN[i]; d > 0.02 || d < -0.02 {
			t.Errorf("hn[%d] = %v, want %v (±0.02)", i, gotHN[i].Float32(), wantHN[i])
		}
	}
}
