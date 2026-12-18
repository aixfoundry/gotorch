package gotorch

import (
	"bytes"
	"math"
	"testing"
)

// float16_test.go：f16/bf16 基础钉值测试。全部数值经真 torch 2.4.0+cu121
// wrapper 逐位探针（见本文件各表注释）；bit 级断言用 0x%04x 字面量。

func f16b(t *testing.T, v float32) uint16 {
	t.Helper()
	return F16(v).bits
}

func wantF16(t *testing.T, name string, got, want uint16) {
	t.Helper()
	if got != want {
		t.Fatalf("%s: bits 0x%04x, want 0x%04x", name, got, want)
	}
}

// TestF16Encode pins f32→f16 RNE boundaries against torch probes
// (torch.tensor([v], dtype=torch.float16).view(int16)).
func TestF16Encode(t *testing.T) {
	cases := []struct {
		v    float32
		want uint16
	}{
		{0.4999, 0x3800}, {0.5, 0x3800}, {0.5001, 0x3800},
		{1.0009765625, 0x3c01}, {1.000977, 0x3c01}, // 探针：>= mid 舍入
		{0.9999, 0x3c00},
		{65519, 0x7bff}, {65519.9, 0x7bff}, {65504, 0x7bff},
		{65519.499, 0x7bff},
		{65520, 0x7c00}, {65521, 0x7c00}, // 65520 中点 → Inf（RNE 探针）
		{2049.0, 0x6800}, {2048.5, 0x6800}, // tie → even mantissa
		{0.0002459541, 0x0c08},
		{6.103515625e-05, 0x0400}, {6.1e-05, 0x03ff},
		{3.0517578125e-05, 0x0200},
		{5.960464477539063e-08, 0x0001}, // min subnormal
		{2.9802322e-08, 0x0000},         // half of min subnormal → 0（RNE）
		{-0.5, 0xb800},
		{float32(math.Inf(1)), 0x7c00}, {float32(math.Inf(-1)), 0xfc00},
	}
	for _, c := range cases {
		wantF16(t, "f32→f16", f16b(t, c.v), c.want)
	}
	// NaN: canonical quiet payload 0 (probe inf*0 → 0x7e00).
	wantF16(t, "f32 NaN→f16", f16b(t, float32(math.NaN())), 0x7e00)
	// NaN payload roundtrip: decode 0x7c01 → f32 → encode keeps 0x7e01.
	rt := F16(Float16{0x7c01}.Float32()).bits
	wantF16(t, "NaN payload roundtrip", rt, 0x7e01)
}

// TestF16Decode pins f16→f32 exact widening (torch half→float32 probes).
func TestF16Decode(t *testing.T) {
	cases := []struct {
		bits uint16
		want uint32
	}{
		{0x0001, 0x33800000}, {0x0002, 0x34000000},
		{0x03ff, 0x387fc000}, {0x07ff, 0x38ffe000},
		{0x0400, 0x38800000}, // 2^-14（最小 normal）
		{0x7c00, 0x7f800000}, {0xfc00, 0xff800000},
		{0x7e00, 0x7fc00000},
	}
	for _, c := range cases {
		got := math.Float32bits(Float16{c.bits}.Float32())
		if got != c.want {
			t.Fatalf("bits 0x%04x → f32 0x%08x, want 0x%08x", c.bits, got, c.want)
		}
	}
}

// TestBF16EncodePins f32→bf16 RNE against torch probes
// (torch.tensor([v], dtype=torch.bfloat16).view(int16)).
func TestBF16EncodePins(t *testing.T) {
	cases := []struct {
		v    float32
		want uint16
	}{
		{1.0, 0x3f80}, {1.0049, 0x3f81}, {1.0044, 0x3f81}, {1.005, 0x3f81},
		{2.5, 0x4020}, {2.6, 0x4026}, {0.4999, 0x3f00}, {0.5, 0x3f00},
		{65504.0, 0x4780},
		{3.39e38, 0x7f7f}, {3.4e38, 0x7f80}, // max finite / Inf
		{1e-40, 0x0001}, {1e-45, 0x0000}, // subnormal RNE（探针 1e-40→0x0001）
		{8388609.0, 0x4b00},
		{-1.0049, 0xbf81},
	}
	for _, c := range cases {
		got := BF16(c.v).bits
		if got != c.want {
			t.Fatalf("f32→bf16 %v: bits 0x%04x, want 0x%04x", c.v, got, c.want)
		}
	}
	// Decode: bits<<16 is exact.
	if got := math.Float32bits(BFloat16{0x3f81}.Float32()); got != 0x3f810000 {
		t.Fatalf("bf16 decode 0x3f81: 0x%08x", got)
	}
}

// TestF64HalfCastPins double→half casts (torch .to(torch.float16) — both go
// through f32; probe: 65519.499 f64→0x7bff matches the f32 path).
func TestF64HalfCastPins(t *testing.T) {
	for _, c := range []struct {
		v    float64
		want uint16
	}{
		{0.49999, 0x3800}, {1.0004883, 0x3c00}, {-0.5, 0xb800},
		{65519.4999, 0x7bff}, {65520.5, 0x7c00},
	} {
		if got := f64ToF16(c.v).bits; got != c.want {
			t.Fatalf("f64→f16 %v: 0x%04x, want 0x%04x", c.v, got, c.want)
		}
	}
}

func f16T(t *testing.T, vals []float32) *Tensor[Float16] {
	t.Helper()
	x := make([]Float16, len(vals))
	for i, v := range vals {
		x[i] = F16(v)
	}
	tt, err := New(x, len(x))
	if err != nil {
		t.Fatal(err)
	}
	return tt
}

func bf16T(t *testing.T, vals []float32) *Tensor[BFloat16] {
	t.Helper()
	x := make([]BFloat16, len(vals))
	for i, v := range vals {
		x[i] = BF16(v)
	}
	tt, err := New(x, len(x))
	if err != nil {
		t.Fatal(err)
	}
	return tt
}

// TestF16ArithPins arithmetic decode→f32→RNE-encode (torch probe: 2000
// random add/sub/mul/div values match the f32-compute model bit-for-bit).
func TestF16ArithPins(t *testing.T) {
	a := f16T(t, []float32{1, 2})
	b := f16T(t, []float32{3, 4})
	s, err := a.Add(b)
	if err != nil {
		t.Fatal(err)
	}
	if v, _ := s.Index(0); v.bits != 0x4400 { // 4.0
		t.Fatalf("add: 0x%04x", v.bits)
	}
	// 1/3 → 0x3555（torch probe）。
	q, err := f16T(t, []float32{1}).Div(f16T(t, []float32{3}))
	if err != nil {
		t.Fatal(err)
	}
	if v, _ := q.Index(0); v.bits != 0x3555 {
		t.Fatalf("1/3: 0x%04x, want 0x3555", v.bits)
	}
	// NaN/Inf 传播（torch probe bytes）：NaN+1→NaN(0x7e00)、Inf*0→NaN、1/0→+Inf。
	nan := f16T(t, []float32{float32(math.NaN()), float32(math.Inf(1)), float32(math.Inf(-1)), 0})
	np, err := nan.Add(f16T(t, []float32{1, 1, 1, 1}))
	if err != nil {
		t.Fatal(err)
	}
	if v, _ := np.Index(0); v.bits != 0x7e00 {
		t.Fatalf("NaN+1: 0x%04x", v.bits)
	}
	iz, err := nan.Mul(f16T(t, []float32{0, 0, 0, 0}))
	if err != nil {
		t.Fatal(err)
	}
	if v, _ := iz.Index(1); v.bits != 0xfe00 { // +Inf·0 → -NaN（torch probe bytes）
		t.Fatalf("Inf*0: 0x%04x", v.bits)
	}
	dz, err := nan.Div(f16T(t, []float32{0, 0, 0, 0}))
	if err != nil {
		t.Fatal(err)
	}
	if v, _ := dz.Index(1); v.bits != 0x7c00 {
		t.Fatalf("1/0: 0x%04x", v.bits)
	}
	// subnormal: 2·minsubnormal → 0x0002（torch probe）。
	sm := f16T(t, []float32{5.960464477539063e-08})
	ss, err := sm.Add(sm)
	if err != nil {
		t.Fatal(err)
	}
	if v, _ := ss.Index(0); v.bits != 0x0002 {
		t.Fatalf("sub add: 0x%04x", v.bits)
	}
	// bf16 走同一模型（probe2: bf16 add/mul/div 全 2000 值 match f32+RNE）。
	bq, err := bf16T(t, []float32{1}).Div(bf16T(t, []float32{3}))
	if err != nil {
		t.Fatal(err)
	}
	if v, _ := bq.Index(0); v.bits != 0x3eab {
		t.Fatalf("bf16 1/3: 0x%04x, want 0x3eab", v.bits)
	}
	// 标量与 in-place 变体（AddS/MulS/DivS/AddSInplace 走同一 arith 内核）。
	x := f16T(t, []float32{1, 2})
	r, err := x.AddS(F16(0.5))
	if err != nil {
		t.Fatal(err)
	}
	if v, _ := r.Index(0); v.bits != 0x3e00 { // 1.5
		t.Fatalf("AddS: 0x%04x", v.bits)
	}
	if _, err := AddSInplace(x, F16(0.5)); err != nil {
		t.Fatal(err)
	}
	if v, _ := x.Index(1); v.bits != 0x4100 { // 2.5
		t.Fatalf("AddSInplace: 0x%04x", v.bits)
	}
}

// TestF16CastsPins the cast matrix (torch .to(dtype) probes).
func TestF16CastsPins(t *testing.T) {
	h := f16T(t, []float32{0, 1, -1.5, 65504, 2.5, float32(math.NaN()), 0.5})
	i64, err := CastTo[Float16, int64](h)
	if err != nil {
		t.Fatal(err)
	}
	wantI64 := []int64{0, 1, -1, 65504, 2, math.MinInt64, 0}
	for i, w := range wantI64 {
		if v, _ := i64.Index(i); v != w {
			t.Fatalf("h→i64[%d] = %d, want %d", i, v, w)
		}
	}
	b, err := CastTo[Float16, bool](h)
	if err != nil {
		t.Fatal(err)
	}
	wantB := []bool{false, true, true, true, true, true, true}
	for i, w := range wantB {
		if v, _ := b.Index(i); v != w {
			t.Fatalf("h→bool[%d] = %v", i, v)
		}
	}
	// int64→f16：65505→65504、100000/最大整数→Inf（torch probe）。
	src, _ := New([]int64{3, -3, 65505, 100000, math.MaxInt64}, 5)
	hh, err := CastTo[int64, Float16](src)
	if err != nil {
		t.Fatal(err)
	}
	want := []uint16{0x4200, 0xc200, 0x7bff, 0x7c00, 0x7c00}
	for i, w := range want {
		if v, _ := hh.Index(i); v.bits != w {
			t.Fatalf("i64→f16[%d]: 0x%04x, want 0x%04x", i, v.bits, w)
		}
	}
	// bool→f16。
	bs, _ := New([]bool{true, false}, 2)
	hb, err := CastTo[bool, Float16](bs)
	if err != nil {
		t.Fatal(err)
	}
	if v, _ := hb.Index(0); v.bits != 0x3c00 {
		t.Fatalf("bool→f16 true: 0x%04x", v.bits)
	}
	if v, _ := hb.Index(1); v.bits != 0x0000 {
		t.Fatalf("bool→f16 false: 0x%04x", v.bits)
	}
	// f16→f64/f32 精确。
	d, err := CastTo[Float16, float64](f16T(t, []float32{-1.5, 65504}))
	if err != nil {
		t.Fatal(err)
	}
	if v, _ := d.Index(1); v != 65504 {
		t.Fatalf("h→f64: %v", v)
	}
	// bf16→i64：NaN→MinInt64、1.5→1（torch probe）。
	bf := bf16T(t, []float32{1.5, float32(math.NaN()), 0})
	bi, err := CastTo[BFloat16, int64](bf)
	if err != nil {
		t.Fatal(err)
	}
	if v, _ := bi.Index(0); v != 1 {
		t.Fatalf("bf→i64[0]: %d", v)
	}
	if v, _ := bi.Index(1); v != math.MinInt64 {
		t.Fatalf("bf→i64 NaN: %d", v)
	}
	// f16→bf16 经 f32 RNE。
	hb2, err := CastTo[Float16, BFloat16](f16T(t, []float32{1.2345678}))
	if err != nil {
		t.Fatal(err)
	}
	if v, _ := hb2.Index(0); v.bits != 0x3f9e { // 1.234375 → 0x3f9e（f32 RNE）
		t.Fatalf("h→bf: 0x%04x", v.bits)
	}
}

// TestF16ComparePins comparisons run in f32 (torch probes: nan==nan false,
// nan<1 false, nan>=1 false, -0==0 true, -0<0 false).
func TestF16ComparePins(t *testing.T) {
	n := f16T(t, []float32{1, float32(math.NaN())})
	eq, err := n.Eq(n)
	if err != nil {
		t.Fatal(err)
	}
	wantEq := []bool{true, false}
	for i, w := range wantEq {
		if v, _ := eq.Index(i); v != w {
			t.Fatalf("nan eq[%d] = %v", i, v)
		}
	}
	lt, err := n.Lt(f16T(t, []float32{2, 2}))
	if err != nil {
		t.Fatal(err)
	}
	if v, _ := lt.Index(1); v {
		t.Fatal("nan<2 must be false")
	}
	ge, err := n.Ge(f16T(t, []float32{1, 1}))
	if err != nil {
		t.Fatal(err)
	}
	if v, _ := ge.Index(1); v {
		t.Fatal("nan>=1 must be false")
	}
	z := f16T(t, []float32{float32(math.Copysign(0, -1)), 0})
	eqz, err := z.Eq(z)
	if err != nil {
		t.Fatal(err)
	}
	if v, _ := eqz.Index(0); !v {
		t.Fatal("-0==0 must be true")
	}
	gtz, err := z.Gt(f16T(t, []float32{0, 0}))
	if err != nil {
		t.Fatal(err)
	}
	if v, _ := gtz.Index(0); v {
		t.Fatal("-0>0 must be false")
	}
}

// TestF16AbsNegPins bit semantics (torch probes: abs keeps NaN payload and
// maps −0→+0; neg flips sign, −0→+0).
func TestF16AbsNegPins(t *testing.T) {
	x := f16T(t, []float32{float32(math.Copysign(0, -1)), float32(math.Inf(-1)), float32(math.NaN())})
	ab, err := x.Abs()
	if err != nil {
		t.Fatal(err)
	}
	for i, w := range []uint16{0x0000, 0x7c00, 0x7e00} {
		if v, _ := ab.Index(i); v.bits != w {
			t.Fatalf("abs[%d]: 0x%04x, want 0x%04x", i, v.bits, w)
		}
	}
	y := f16T(t, []float32{float32(math.Copysign(0, -1)), float32(math.Inf(1))})
	ng, err := y.Neg()
	if err != nil {
		t.Fatal(err)
	}
	for i, w := range []uint16{0x0000, 0xfc00} {
		if v, _ := ng.Index(i); v.bits != w {
			t.Fatalf("neg[%d]: 0x%04x, want 0x%04x", i, v.bits, w)
		}
	}
}

// TestF16ReducePins reductions (torch probes: f32 accumulate, tie → first,
// mean via sum/count in f32).
func TestF16ReducePins(t *testing.T) {
	// sum([2048]*4096 + [0.0625]) → Inf（f32 累计逐位编码，torch probe）。
	big := make([]Float16, 4097)
	for i := range big {
		big[i] = F16(2048)
	}
	big[4096] = F16(0.0625)
	bt, _ := New(big, 4097)
	s, err := bt.Sum()
	if err != nil {
		t.Fatal(err)
	}
	if v, _ := s.Item(); v.bits != 0x7c00 {
		t.Fatalf("big sum: 0x%04x, want +Inf", v.bits)
	}
	// sum([1]*100 + [6e-5]) → 100.0（torch probe；6e-5 低于 100 处 spacing 一半
	// 被舍去）。注意这里必须显式填 1：Float16 零值是 0。
	small := make([]Float16, 101)
	for i := range 100 {
		small[i] = F16(1)
	}
	small[100] = F16(6e-5)
	st, _ := New(small, 101)
	s2, err := st.Sum()
	if err != nil {
		t.Fatal(err)
	}
	if v, _ := s2.Item(); v.bits != 0x5640 {
		t.Fatalf("small sum: 0x%04x, want 0x5640 (100.0)", v.bits)
	}
	// mean → 0.990234375（torch probe mean2）；f16 bits = exp −1、mant 1004。
	m, err := st.Mean()
	if err != nil {
		t.Fatal(err)
	}
	if v, _ := m.Item(); v.bits != 0x3bec {
		t.Fatalf("mean: 0x%04x, want 0x3bec (0.990234375)", v.bits)
	}
	// dim 归约：[[1,2],[3,4]] sum(0)=[4,6]（torch probe）。
	mt, _ := New([]Float16{F16(1), F16(2), F16(3), F16(4)}, 2, 2)
	d0, err := mt.Sum(0)
	if err != nil {
		t.Fatal(err)
	}
	for i, w := range []uint16{0x4400, 0x4600} {
		if v, _ := d0.Index(i); v.bits != w {
			t.Fatalf("dim sum[%d]: 0x%04x", i, v.bits)
		}
	}
	// max/min/argmax/argmin：tie 首个胜（torch probe argmax ties→1、argmin(-0,0)→3）。
	xt, _ := New([]Float16{F16(1), F16(5), F16(5), F16(float32(math.Copysign(0, -1))), F16(0)}, 5)
	am, err := xt.ArgMax()
	if err != nil {
		t.Fatal(err)
	}
	if v, _ := am.Item(); v != 1 {
		t.Fatalf("argmax ties: %d", v)
	}
	an, err := xt.ArgMin()
	if err != nil {
		t.Fatal(err)
	}
	if v, _ := an.Item(); v != 3 {
		t.Fatalf("argmin(-0,0): %d", v)
	}
	mx, err := xt.Max()
	if err != nil {
		t.Fatal(err)
	}
	if v, _ := mx.Item(); v.bits != 0x4500 {
		t.Fatalf("max: 0x%04x", v.bits)
	}
	mn, err := xt.Min()
	if err != nil {
		t.Fatal(err)
	}
	// torch 2.4.0+cu121 探针（2026-12 重钉）：min([1,5,5,-0,0]) → +0.0
	// （tie 保留后值——f16/f32/f64/bf16 一致；argmin 索引仍首现 3）。
	if v, _ := mn.Item(); v.bits != 0x0000 {
		t.Fatalf("min: 0x%04x, want +0.0", v.bits)
	}
}

// TestF16AutogradPins half autograd (torch probes: grads computed in half).
func TestF16AutogradPins(t *testing.T) {
	EnableGrad(func() error {
		runF16Autograd(t)
		return nil
	})
}

func runF16Autograd(t *testing.T) {
	a := f16T(t, []float32{2, 3})
	a.Impl.RequiresGrad = true
	b := f16T(t, []float32{4, 5})
	b.Impl.RequiresGrad = true
	p, err := a.Mul(b)
	if err != nil {
		t.Fatal(err)
	}
	l, err := p.Sum()
	if err != nil {
		t.Fatal(err)
	}
	if err = l.Backward(nil); err != nil {
		t.Fatal(err)
	}
	for i, w := range []uint16{0x4400, 0x4500} { // a.grad = [4,5]
		if v, _ := a.Impl.Grad.Index(i); v.bits != w {
			t.Fatalf("mul a.grad[%d]: 0x%04x", i, v.bits)
		}
	}
	for i, w := range []uint16{0x4000, 0x4200} { // b.grad = [2,3]
		if v, _ := b.Impl.Grad.Index(i); v.bits != w {
			t.Fatalf("mul b.grad[%d]: 0x%04x", i, v.bits)
		}
	}
	// div 标量：d/2 → grad [0.5,0.5]（torch probe）。
	d := f16T(t, []float32{2, 8})
	d.Impl.RequiresGrad = true
	q, err := d.DivS(F16(2))
	if err != nil {
		t.Fatal(err)
	}
	lq, err := q.Sum()
	if err != nil {
		t.Fatal(err)
	}
	if err = lq.Backward(nil); err != nil {
		t.Fatal(err)
	}
	for i, w := range []uint16{0x3800, 0x3800} {
		if v, _ := d.Impl.Grad.Index(i); v.bits != w {
			t.Fatalf("div grad[%d]: 0x%04x", i, v.bits)
		}
	}
	// mean：grad = 1/3 = 0x3555（torch probe mean grad 全 1/3）。
	e := f16T(t, []float32{1, 2, 3})
	e.Impl.RequiresGrad = true
	me, err := e.Mean()
	if err != nil {
		t.Fatal(err)
	}
	if err = me.Backward(nil); err != nil {
		t.Fatal(err)
	}
	if v, _ := e.Impl.Grad.Index(0); v.bits != 0x3555 {
		t.Fatalf("mean grad: 0x%04x", v.bits)
	}
	// max：梯度散射到首个最大（torch probe max grad → [0,0,0,1]）。
	h := f16T(t, []float32{1, 6, 2, 8})
	h.Impl.RequiresGrad = true
	mx, err := h.Max()
	if err != nil {
		t.Fatal(err)
	}
	if err = mx.Backward(nil); err != nil {
		t.Fatal(err)
	}
	for i, w := range []uint16{0x0000, 0x0000, 0x0000, 0x3c00} {
		if v, _ := h.Impl.Grad.Index(i); v.bits != w {
			t.Fatalf("max grad[%d]: 0x%04x", i, v.bits)
		}
	}
}

// TestF16CreationPins New/Zeros/Ones/Full on the half flavors.
func TestF16CreationPins(t *testing.T) {
	z, err := Zeros[Float16](2)
	if err != nil {
		t.Fatal(err)
	}
	if v, _ := z.Index(0); v.bits != 0x0000 {
		t.Fatalf("zeros: 0x%04x", v.bits)
	}
	o, err := Ones[BFloat16](2)
	if err != nil {
		t.Fatal(err)
	}
	if v, _ := o.Index(0); v.bits != 0x3f80 {
		t.Fatalf("ones bf16: 0x%04x", v.bits)
	}
	o2, _ := Ones[Float16](1)
	if v, _ := o2.Index(0); v.bits != 0x3c00 {
		t.Fatalf("ones f16: 0x%04x", v.bits)
	}
	f, err := Full(F16(2.5), 2)
	if err != nil {
		t.Fatal(err)
	}
	if v, _ := f.Index(0); v.bits != 0x4100 {
		t.Fatalf("full: 0x%04x", v.bits)
	}
}

// TestF16ResultTypePins the torch result_type table rows involving the half
// flavors（torch 2.4.0 probe：bf16×f16→f32、half×int→half、half×f64→f64）。
func TestF16ResultTypePins(t *testing.T) {
	names := map[string]string{
		ResultType[bool, bool]():           "bool",
		ResultType[bool, int64]():          "int64",
		ResultType[bool, BFloat16]():       "bfloat16",
		ResultType[bool, Float16]():        "float16",
		ResultType[bool, float32]():        "float32",
		ResultType[bool, float64]():        "float64",
		ResultType[bool, complex64]():      "complex64",
		ResultType[bool, complex128]():     "complex128",
		ResultType[int64, BFloat16]():      "bfloat16",
		ResultType[int64, Float16]():       "float16",
		ResultType[BFloat16, BFloat16]():   "bfloat16",
		ResultType[BFloat16, Float16]():    "float32",
		ResultType[BFloat16, float32]():    "float32",
		ResultType[BFloat16, float64]():    "float64",
		ResultType[BFloat16, complex64]():  "complex64",
		ResultType[BFloat16, complex128](): "complex128",
		ResultType[Float16, int64]():       "float16",
		ResultType[Float16, Float16]():     "float16",
		ResultType[Float16, float32]():     "float32",
		ResultType[Float16, float64]():     "float64",
		ResultType[Float16, complex64]():   "complex64",
		ResultType[Float16, complex128]():  "complex128",
		ResultType[float32, BFloat16]():    "float32",
		ResultType[float32, Float16]():     "float32",
		ResultType[float64, Float16]():     "float64",
		ResultType[complex64, BFloat16]():  "complex64",
		ResultType[complex64, Float16]():   "complex64",
		ResultType[complex128, BFloat16](): "complex128",
		ResultType[complex128, Float16]():  "complex128",
	}
	for got, want := range names {
		if got != want {
			t.Fatalf("result_type: got %q, want %q", got, want)
		}
	}
	if n, err := ResultTypeSS("float16", "bfloat16"); err != nil || n != "float32" {
		t.Fatalf("ResultTypeSS(half,bf16) = %q, %v", n, err)
	}
	if n, err := ResultTypeSS("float16", "int64"); err != nil || n != "float16" {
		t.Fatalf("ResultTypeSS(half,i64) = %q, %v", n, err)
	}
}

// TestF16Serialization GTCH 码 5/6 与 PT HalfStorage/BFloat16Storage 往返。
func TestF16Serialization(t *testing.T) {
	var buf bytes.Buffer
	h := f16T(t, []float32{1.5, -2, 65504})
	b := bf16T(t, []float32{1.5, -2})
	if err := SaveTensors(&buf, map[string]any{"h": h, "b": b}); err != nil {
		t.Fatal(err)
	}
	got, err := LoadTensors(bytes.NewReader(buf.Bytes()))
	if err != nil {
		t.Fatal(err)
	}
	hb, ok := got["h"].(*Tensor[Float16])
	if !ok {
		t.Fatalf("h type %T", got["h"])
	}
	for i, w := range []uint16{0x3e00, 0xc000, 0x7bff} {
		if v, _ := hb.Index(i); v.bits != w {
			t.Fatalf("gtch h[%d]: 0x%04x", i, v.bits)
		}
	}
	bb := got["b"].(*Tensor[BFloat16])
	if v, _ := bb.Index(0); v.bits != 0x3fc0 {
		t.Fatalf("gtch b[0]: 0x%04x", v.bits)
	}
	// PT 写出 + 读回（读侧 widen 到 f32，无损）。
	var pbuf bytes.Buffer
	if err := SavePT(&pbuf, map[string]any{"h": h, "b": b}); err != nil {
		t.Fatal(err)
	}
	pm, err := LoadPT(bytes.NewReader(pbuf.Bytes()))
	if err != nil {
		t.Fatal(err)
	}
	ph, ok := pm["h"].(*Tensor[float32])
	if !ok {
		t.Fatalf("pt h type %T", pm["h"])
	}
	if v, _ := ph.Index(2); math.Float32bits(v) != 0x477fe000 { // 65504.0
		t.Fatalf("pt h[2]: %v", v)
	}
	pb := pm["b"].(*Tensor[float32])
	if v, _ := pb.Index(0); math.Float32bits(v) != 0x3fc00000 { // 1.5
		t.Fatalf("pt b[0]: %v", v)
	}
	// 单条目容器走 ReadTensor 的 dtype 校验。
	var sbuf bytes.Buffer
	if _, err := WriteTensor(&sbuf, h); err != nil {
		t.Fatal(err)
	}
	if _, _, err := ReadTensor[Float16](bytes.NewReader(sbuf.Bytes())); err != nil {
		t.Fatalf("ReadTensor f16: %v", err)
	}
	if _, _, err := ReadTensor[float32](bytes.NewReader(sbuf.Bytes())); err == nil {
		t.Fatal("ReadTensor f32 on f16 entry must mismatch")
	}
}
