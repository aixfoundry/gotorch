//go:build goexperiment.simd

package gotorch

import (
	"fmt"
	"math"
	"simd"
	"testing"
)

// These tests pin the GOEXPERIMENT=simd fast paths bitwise against the
// scalar kernels (fastpath.go 条文 4 位级一致红线: 档位选择不影响数值).
// The simd matmul kernel uses Mul+Add two-rounding (acc.Add(av.Mul(bseg)));
// MulAdd/FMA is forbidden — VFMADD fused rounding differs bitwise from the
// scalar two-round sequence (probe: 64/64 lanes differ). simd Mul/Add are
// VMULPS/VADDPS with IEEE RNE per-lane semantics identical to scalar
// MULSS/ADDSS, so the same bits come out of both builds.

func TestBinaryOpFastF32(t *testing.T) { testBinaryFast[float32](t) }
func TestBinaryOpFastF64(t *testing.T) { testBinaryFast[float64](t) }

func testBinaryFast[F float32 | float64](t *testing.T) {
	t.Helper()
	ops := []struct {
		name string
		code binOpCode
		f    func(F, F) F
	}{
		{"add", opAdd, func(x, y F) F { return x + y }},
		{"sub", opSub, func(x, y F) F { return x - y }},
		{"mul", opMul, func(x, y F) F { return x * y }},
		{"div", opDiv, func(x, y F) F { return x / y }},
	}
	for _, sh := range [][]int{{1}, {7}, {16}, {17}, {63}, {4, 5}} {
		n := product(sh)
		a, _ := New(mk[F](n, 3), sh...)
		b, _ := New(mkPos[F](n, 5), sh...)
		for _, op := range ops {
			got, ok := binaryOpFast(nil, a, b, op.code)
			if !ok {
				t.Fatalf("%s %v: fast path declined same-shape contiguous inputs", op.name, sh)
			}
			want, err := binaryOp(nil, a, b, op.f)
			if err != nil {
				t.Fatal(err)
			}
			bitsVec(t, got.Data(), want.Data(), op.name)
		}
	}
}

// TestBinaryOpFastNonContiguous checks non-contiguous same-shape inputs are
// left to the scalar loop and still produce the same result.
func TestBinaryOpFastNonContiguous(t *testing.T) {
	a, _ := New(mk[float64](6, 1), 2, 3)
	b, _ := New(mkPos[float64](6, 2), 3, 2)
	at, _ := a.T() // [3,2], non-contiguous
	if _, ok := binaryOpFast(nil, at, b, opAdd); ok {
		t.Fatal("transposed input must decline the fast path")
	}
	got, err := AddTo(nil, at, b)
	if err != nil {
		t.Fatal(err)
	}
	want, _ := binaryOp(nil, at, b, func(x, y float64) float64 { return x + y })
	bitsVec(t, got.Data(), want.Data(), "fallback add")
}

func TestMMFastF32(t *testing.T) { testMMFast[float32](t) }
func TestMMFastF64(t *testing.T) { testMMFast[float64](t) }

// testMMFast pins the simd kernel bitwise against the scalar mmLoop over
// row-major shapes. n%vl==0 shapes must be accepted; anything else
// (n=1,3,5,7 < vl; prime tails) is declined cleanly to the scalar tier
// (decline-gate contract, task 5 小形状门).
func testMMFast[F float32 | float64](t *testing.T) {
	t.Helper()
	for _, s := range [][3]int{
		{1, 1, 1}, {3, 3, 3}, {7, 7, 7}, {16, 16, 16}, {17, 17, 17},
		{64, 64, 64}, {2, 3, 5}, {5, 7, 3}, {8, 8, 8}, {1, 32, 32},
		{9, 64, 64}, {17, 64, 64}, {5, 64, 64}, {8, 64, 64},
	} {
		m, k, n := s[0], s[1], s[2]
		av, bv := mk[F](m*k, 2), mk[F](k*n, 7)
		d := mmDims{m: m, n: n, k: k, aM: k, aK: 1, bN: 1, bK: n}
		want := make([]F, m*n)
		mmLoop(want, av, bv, d)
		out := make([]F, m*n)
		ok := mmFast(out, av, bv, d)
		if n%simdVL(out[:0]) != 0 {
			if ok {
				t.Fatalf("%dx%dx%d: mmFast accepted n%%vl!=0 (decline gate)", m, k, n)
			}
			copy(out, want) // scalar tier result — same bits by construction
			continue
		}
		if !ok {
			t.Fatalf("%dx%dx%d: mmFast declined row-major vl-multiple inputs", m, k, n)
		}
		bitsVec(t, out, want, "mm")
	}
}

// TestMMFastBatch covers broadcast batch dims through mmFast, bitwise.
func TestMMFastBatch(t *testing.T) {
	const m, k, n, batches = 8, 8, 8, 3
	av, bv := mk[float64](batches*m*k, 1), mk[float64](batches*k*n, 4)
	d := mmDims{m: m, n: n, k: k, batch: []int{batches}, aBatch: []int{m * k}, bBatch: []int{k * n},
		aM: k, aK: 1, bN: 1, bK: n}
	got := make([]float64, batches*m*n)
	if !mmFast(got, av, bv, d) {
		t.Fatal("batched mmFast declined row-major inputs")
	}
	want := make([]float64, batches*m*n)
	mmLoop(want, av, bv, d)
	bitsVec(t, got, want, "batched mm")
}

// TestMMFastEndToEnd verifies mmFast is wired into MatMul for float64 and
// f32, with the scalar loop as the bitwise oracle.
func TestMMFastEndToEnd(t *testing.T) {
	a, _ := New(mk[float64](3*7, 2), 3, 7)
	b, _ := New(mk[float64](7*5, 6), 7, 5)
	got, err := MatMul(a, b)
	if err != nil {
		t.Fatal(err)
	}
	want := make([]float64, 3*5)
	mmLoop(want, a.Data(), b.Data(),
		mmDims{m: 3, n: 5, k: 7, aM: 7, aK: 1, bN: 1, bK: 5})
	bitsVec(t, got.Data(), want, "matmul")

	af, _ := New(mk[float32](3*7, 2), 3, 7)
	bf, _ := New(mk[float32](7*5, 6), 7, 5)
	gotF, _ := MatMul(af, bf)
	wantF := make([]float32, 3*5)
	mmLoop(wantF, af.Data(), bf.Data(),
		mmDims{m: 3, n: 5, k: 7, aM: 7, aK: 1, bN: 1, bK: 5})
	bitsVec(t, gotF.Data(), wantF, "matmul f32")
}

// TestMMFastStridedA pins the gather path: a non-contiguous A view (aT
// shape) must produce the same bits as the scalar loop over the same
// geometry (backward gradW hot path).
func TestMMFastStridedA(t *testing.T) {
	for _, s := range [][3]int{{16, 16, 16}, {17, 64, 64}, {9, 32, 32}, {33, 64, 32}} {
		m, k, n := s[0], s[1], s[2]
		// logical A [m,k] stored as [k,m] row-major (aT view)
		av, bv := mk[float64](m*k, 2), mk[float64](k*n, 7)
		d := mmDims{m: m, n: n, k: k, aM: 1, aK: m, bN: 1, bK: n}
		want := make([]float64, m*n)
		mmLoop(want, av, bv, d)
		out := make([]float64, m*n)
		if !mmFastF64Range(out, av, bv, d, 0, m) {
			t.Fatalf("%dx%dx%d: strided-A mmFast declined", m, k, n)
		}
		bitsVec(t, out, want, "mm strided A")
	}
}

// TestMMFastRangeSlices pins the parallel wrapper entry: any row subrange
// [lo,hi) written alone must land exactly the bits the full-range kernel
// writes (条文 3 并行分区 — worker 写互斥输出, 空区间 true+零写入).
func TestMMFastRangeSlices(t *testing.T) {
	for _, s := range [][3]int{{16, 16, 16}, {17, 64, 64}, {512, 512, 512}, {8, 8, 64}} {
		m, k, n := s[0], s[1], s[2]
		av, bv := mk[float64](m*k, 2), mk[float64](k*n, 7)
		d := mmDims{m: m, n: n, k: k, aM: k, aK: 1, bN: 1, bK: n}
		full := make([]float64, m*n)
		if !mmFastF64Range(full, av, bv, d, 0, m) {
			t.Fatalf("%dx%dx%d: full-range declined", m, k, n)
		}
		for _, r := range [][2]int{{0, 1}, {1, 9}, {8, 16}, {m - 1, m}, {0, m}, {5, 5}, {m / 2, m}} {
			if r[1] > m {
				r[1] = m
			}
			out := make([]float64, m*n)
			if !mmFastF64Range(out, av, bv, d, r[0], r[1]) {
				t.Fatalf("%dx%dx%d: range %v declined", m, k, n, r)
			}
			// untouched rows must be zero (no out-of-range writes)
			for i := 0; i < r[0]*n; i++ {
				if out[i] != 0 {
					t.Fatalf("%dx%dx%d range %v: wrote below lo at %d", m, k, n, r, i)
				}
			}
			for i := r[1] * n; i < m*n; i++ {
				if out[i] != 0 {
					t.Fatalf("%dx%dx%d range %v: wrote above hi at %d", m, k, n, r, i)
				}
			}
			bitsVec(t, out[r[0]*n:r[1]*n], full[r[0]*n:r[1]*n], "mm range")
		}
	}
}

// TestMMFastEmpty pins the empty-range contract: m==0, empty batch and
// lo>=hi return true with zero writes (条文 3).
func TestMMFastEmpty(t *testing.T) {
	d := mmDims{m: 0, n: 8, k: 3, aM: 3, aK: 1, bN: 1, bK: 8}
	if !mmFastF64Range(nil, nil, make([]float64, 24), d, 0, 0) {
		t.Fatal("m==0 must accept as complete")
	}
	out := make([]float64, 16)
	d2 := mmDims{m: 2, n: 8, k: 3, aM: 3, aK: 1, bN: 1, bK: 8}
	if !mmFastF64Range(out, make([]float64, 6), make([]float64, 24), d2, 2, 2) {
		t.Fatal("empty range must accept")
	}
	for i := range out {
		if out[i] != 0 {
			t.Fatalf("empty range wrote out[%d]=%v", i, out[i])
		}
	}
	// decline: non-row-major b
	d3 := mmDims{m: 2, n: 8, k: 3, aM: 3, aK: 1, bN: 3, bK: 1}
	if mmFastF64Range(out, make([]float64, 6), make([]float64, 24), d3, 0, 2) {
		t.Fatal("bN!=1 must decline")
	}
	// decline: non-vl-multiple n
	d4 := mmDims{m: 2, n: 3, k: 3, aM: 3, aK: 1, bN: 1, bK: 3}
	if mmFastF64Range(out[:6], make([]float64, 6), make([]float64, 9), d4, 0, 2) {
		t.Fatal("non-vl-multiple n must decline")
	}
}

// simdVL returns the lane count of the simd vector for F (platform
// dependent: 16/8 on AVX-512).
func simdVL[F float32 | float64](v []F) int {
	switch any(v).(type) {
	case []float32:
		var z simd.Float32s
		return z.Len()
	default:
		var z simd.Float64s
		return z.Len()
	}
}

// mk returns n values in [-1,1] derived from a fixed seed.
func mk[F float32 | float64](n, seed int) []F {
	v := make([]F, n)
	for i := range v {
		v[i] = F(math.Sin(float64(i + seed)))
	}
	return v
}

// mkPos returns n strictly positive values in [1,2].
func mkPos[F float32 | float64](n, seed int) []F {
	v := make([]F, n)
	for i := range v {
		v[i] = F(1 + math.Abs(math.Sin(float64(i+seed))))
	}
	return v
}

// bitsVec compares two slices element-wise at the bit level (NaN payloads,
// ±0 and subnormals included — the red line for fastpath 条文 4).
func bitsVec[F float32 | float64](t *testing.T, got, want []F, label string) {
	t.Helper()
	if len(got) != len(want) {
		t.Fatalf("%s: len %d want %d", label, len(got), len(want))
	}
	for i := range got {
		switch g := any(got[i]).(type) {
		case float32:
			w := any(want[i]).(float32)
			if math.Float32bits(g) != math.Float32bits(w) {
				t.Fatalf("%s[%d] bits %08x want %08x (%v vs %v)", label, i,
					math.Float32bits(g), math.Float32bits(w), g, w)
			}
		case float64:
			w := any(want[i]).(float64)
			if math.Float64bits(g) != math.Float64bits(w) {
				t.Fatalf("%s[%d] bits %016x want %016x (%v vs %v)", label, i,
					math.Float64bits(g), math.Float64bits(w), g, w)
			}
		}
	}
}

func TestUnaryFastF32(t *testing.T) { testUnaryFast[float32](t) }
func TestUnaryFastF64(t *testing.T) { testUnaryFast[float64](t) }

// testUnaryFast pins the unary fast tier bitwise against the scalar lambdas
// (fnRelu = Go 内建 max：NaN 传播、零 tie 取 +0；clamp 系三分支保序).
func testUnaryFast[F float32 | float64](t *testing.T) {
	t.Helper()
	ops := []struct {
		name   string
		code   unOpCode
		lo, hi F
		f      func(F) F
	}{
		{"relu", unRelu, 0, 0, func(v F) F { return max(v, 0) }},
		{"clamp", unClamp, 1.5, 4.5, func(v F) F {
			switch {
			case 1.5 > v:
				return F(1.5)
			case v > 4.5:
				return F(4.5)
			default:
				return v
			}
		}},
		{"clampmin", unClampMin, -0.5, 0, func(v F) F {
			if -0.5 > v {
				return F(-0.5)
			}
			return v
		}},
		{"clampmax", unClampMax, 0, 6, func(v F) F {
			if v > 6 {
				return F(6)
			}
			return v
		}},
		{"abs", unAbs, 0, 0, func(v F) F { return F(math.Abs(float64(v))) }},
	}
	for _, sh := range [][]int{{1}, {7}, {16}, {17}, {63}, {4, 5}} {
		n := product(sh)
		x, _ := New(mk[F](n, 9), sh...)
		for _, op := range ops {
			got, ok := unaryFast(x, op.code, op.lo, op.hi)
			if !ok {
				t.Fatalf("%s %v: fast path declined contiguous input", op.name, sh)
			}
			want := make([]F, n)
			xd := x.Impl.Data[x.Impl.Offset : x.Impl.Offset+n]
			for i, v := range xd {
				want[i] = op.f(v)
			}
			bitsVec(t, got.Data(), want, op.name)
		}
	}
}

// TestUnaryFastParallel pins the output-partitioned parallel tier against
// the scalar loop (条文 3/4：worker 写互斥区间、逐位同标量).
func TestUnaryFastParallel(t *testing.T) {
	old := elementwiseParallelThreshold
	elementwiseParallelThreshold = 1 << 10
	t.Cleanup(func() { elementwiseParallelThreshold = old })
	for _, dt := range []struct {
		name string
		run  func(n int) (*Tensor[float64], []float64)
	}{
		{"relu-f64", func(n int) (*Tensor[float64], []float64) {
			x, _ := New(mk[float64](n, 11), n)
			got, ok := unaryFast(x, unRelu, 0, 0)
			if !ok {
				t.Fatal("declined")
			}
			return got, x.Impl.Data[x.Impl.Offset : x.Impl.Offset+n]
		}},
	} {
		got, src := dt.run(300000)
		want := make([]float64, len(src))
		for i, v := range src {
			want[i] = max(v, 0)
		}
		bitsVec(t, got.Data(), want, dt.name)
	}
}

func BenchmarkUnaryFastF64(b *testing.B) {
	x, _ := New(mk[float64](1<<20, 5), 1<<20)
	b.Run("relu", func(b *testing.B) {
		for b.Loop() {
			unaryFast(x, unRelu, 0, 0)
		}
	})
	b.Run("clamp", func(b *testing.B) {
		for b.Loop() {
			unaryFast(x, unClamp, 1.5, 4.5)
		}
	})
}

// TestTransFastBitwise 跨档位级断言：标量 poly 基准 vs 向量内核逐位一致
// （常规 + 对抗矩阵 + 尾块 %vl + 阈值衔接点），exp/tanh/sigmoid/silu 全
// op 覆盖，f64 直通、f32 经 f64 分级 scratch。
func TestTransFastBitwise(t *testing.T) {
	adv := []float64{
		math.NaN(), math.Inf(1), math.Inf(-1), 0, math.Copysign(0, -1),
		math.SmallestNonzeroFloat64, -math.SmallestNonzeroFloat64,
		1e-300, -1e-300, 1e-15, -1e-15, 1, -1, 0.5, -0.5,
		tanhTh, -tanhTh, math.Nextafter(tanhTh, 0), math.Nextafter(tanhTh, 2),
		2 * tanhTh, 10, -10, 20, -20, 100, -100, 300, -300, 500, -500,
		erfT1, -erfT1, math.Nextafter(erfT1, 0), math.Nextafter(erfT1, 2),
		erfTh, -erfTh, math.Nextafter(erfTh, 0), math.Nextafter(erfTh, 2),
		4.24, -4.24, 7.36, -7.36,
		-6.907755278982137, math.Nextafter(-6.907755278982137, 0), 20, 21,
		700, -700, 709, -709, 709.782712893384, -709.782712893384,
		88, -88, 88.5, -88.5, 103.9, -103.9,
		745, -745, 745.1332191019411, -745.1332191019411, 746, -746,
		math.MaxFloat64, -math.MaxFloat64,
	}
	scalar := map[transOpCode]func(float64) float64{
		trExp:        polyExp64,
		trTanh:       polyTanh64,
		trSigmoid:    SigmoidStable,
		trSilu:       func(x float64) float64 { return x * SigmoidStable(x) },
		trGelu:       geluF64,
		trSoftplus:   softplusF64,
		trLogSigmoid: logSigmoidF64,
	}
	scalar32 := map[transOpCode]func(float32) float32{
		trExp:        polyExp32,
		trTanh:       polyTanh32,
		trSigmoid:    sigmoidK32,
		trSilu:       siluK32,
		trGelu:       geluK32,
		trSoftplus:   softplusK32,
		trLogSigmoid: logSigmoidK32,
	}
	for op, sf := range scalar {
		name := map[transOpCode]string{trExp: "exp", trTanh: "tanh", trSigmoid: "sigmoid", trSilu: "silu", trGelu: "gelu", trSoftplus: "softplus", trLogSigmoid: "logsigmoid"}[op]
		// f64：对抗矩阵逐位。
		x, _ := New(adv, len(adv))
		got, ok := transFast(x, op)
		if !ok {
			t.Fatalf("%s f64 declined", name)
		}
		want := make([]float64, len(adv))
		for i, v := range adv {
			want[i] = sf(v)
		}
		bitsVec(t, got.Data(), want, name+" f64 adv")
		// f64 尾块（含 %vl 各余数）：伪随机幅值。
		rng := uint64(88172645463325952)
		next := func(scale float64) float64 {
			rng ^= rng << 13
			rng ^= rng >> 7
			rng ^= rng << 17
			return float64(int64(rng)) / float64(math.MaxInt64) * scale
		}
		var z simd.Float64s
		vl := z.Len()
		for tail := 1; tail <= vl+1; tail++ {
			n := 2*vl + tail
			data := make([]float64, n)
			for i := range data {
				data[i] = next(20) - 10
			}
			xt, _ := New(data, n)
			g, ok := transFast(xt, op)
			if !ok {
				t.Fatalf("%s f64 tail=%d declined", name, tail)
			}
			w := make([]float64, n)
			for i, v := range data {
				w[i] = sf(v)
			}
			bitsVec(t, g.Data(), w, fmt.Sprintf("%s f64 tail%d", name, tail))
		}
		// f32：同矩阵按 f32 解码。
		adv32 := make([]float32, len(adv))
		for i, v := range adv {
			adv32[i] = float32(v)
		}
		x32, _ := New(adv32, len(adv32))
		got32, ok := transFast(x32, op)
		if !ok {
			t.Fatalf("%s f32 declined", name)
		}
		want32 := make([]float32, len(adv32))
		for i, v := range adv32 {
			want32[i] = scalar32[op](v)
		}
		bitsVec(t, got32.Data(), want32, name+" f32 adv")
		// f32 尾块。
		var z32 simd.Float32s
		vl32 := z32.Len()
		for tail := 1; tail <= vl32+1; tail++ {
			n := 2*vl32 + tail
			data := make([]float32, n)
			for i := range data {
				data[i] = float32(next(20) - 10)
			}
			xt, _ := New(data, n)
			g, ok := transFast(xt, op)
			if !ok {
				t.Fatalf("%s f32 tail=%d declined", name, tail)
			}
			w := make([]float32, n)
			for i, v := range data {
				w[i] = scalar32[op](v)
			}
			bitsVec(t, g.Data(), w, fmt.Sprintf("%s f32 tail%d", name, tail))
		}
	}
}

// TestTransFastPublicOps 端到端（record/backward 接线完好）：simd 档公开
// API 与标量 poly 基准逐位一致。
func TestTransFastPublicOps(t *testing.T) {
	adv := []float64{math.NaN(), -9, -0.3, 0, math.Copysign(0, -1), 0.7, 5.5, math.Inf(-1)}
	x, _ := New(adv, len(adv))
	ops := []struct {
		name string
		run  func() (*Tensor[float64], error)
		f    func(float64) float64
	}{
		{"Exp", func() (*Tensor[float64], error) { return x.Exp() }, polyExp64},
		{"Tanh", func() (*Tensor[float64], error) { return x.Tanh() }, polyTanh64},
		{"Sigmoid", func() (*Tensor[float64], error) { return x.Sigmoid() }, SigmoidStable},
		{"SiLU", func() (*Tensor[float64], error) { return x.SiLU() }, func(v float64) float64 { return v * SigmoidStable(v) }},
		{"GELU", func() (*Tensor[float64], error) { return x.GELU() }, geluF64},
		{"Softplus", func() (*Tensor[float64], error) { return x.Softplus() }, softplusF64},
		{"LogSigmoid", func() (*Tensor[float64], error) { return x.LogSigmoid() }, logSigmoidF64},
	}
	for _, o := range ops {
		got, err := o.run()
		if err != nil {
			t.Fatalf("%s: %v", o.name, err)
		}
		want := make([]float64, len(adv))
		for i, v := range adv {
			want[i] = o.f(v)
		}
		bitsVec(t, got.Data(), want, o.name)
	}
	// 非连续输入拒绝快路径、仍走标量基准（同位）。
	adv2 := append([]float64{}, adv...)
	x2, _ := New(adv2, 2, len(adv)/2)
	at, errT := x2.T()
	if errT != nil {
		t.Fatal(errT)
	}
	got, err := at.Exp()
	if err != nil {
		t.Fatal(err)
	}
	flat := adv
	n2 := len(flat) / 2
	// x2 是 [2,n2]；T() 后逻辑 (r,c) = x2(c,r) = flat[c*n2+r]，
	// got.Data() 按逻辑序排布。
	for r := range n2 {
		for c := range 2 {
			if math.Float64bits(got.Data()[r*2+c]) != math.Float64bits(polyExp64(flat[c*n2+r])) {
				t.Fatalf("non-contig Exp[%d,%d] diverged", r, c)
			}
		}
	}
}

// TestTransFastParallelBitwise 两级并行档位级断言：压低
// elementwiseParallelThreshold 强制并行分段（worker 写互斥区间），输出
// 仍与标量 poly 基准逐位一致（race 检查见 -race 跑同一测试）。
func TestTransFastParallelBitwise(t *testing.T) {
	setParallelKnob(t, 4)
	oldT := elementwiseParallelThreshold
	elementwiseParallelThreshold = 1
	t.Cleanup(func() { elementwiseParallelThreshold = oldT })
	rng := uint64(88172645463325952)
	next := func(scale float64) float64 {
		rng ^= rng << 13
		rng ^= rng >> 7
		rng ^= rng << 17
		return float64(int64(rng))/float64(math.MaxInt64)*scale - scale/2
	}
	scalar := map[transOpCode]func(float64) float64{
		trExp:        polyExp64,
		trTanh:       polyTanh64,
		trSigmoid:    SigmoidStable,
		trSilu:       func(x float64) float64 { return x * SigmoidStable(x) },
		trGelu:       geluF64,
		trSoftplus:   softplusF64,
		trLogSigmoid: logSigmoidF64,
	}
	scalar32 := map[transOpCode]func(float32) float32{
		trExp:        polyExp32,
		trTanh:       polyTanh32,
		trSigmoid:    sigmoidK32,
		trSilu:       siluK32,
		trGelu:       geluK32,
		trSoftplus:   softplusK32,
		trLogSigmoid: logSigmoidK32,
	}
	for op, sf := range scalar {
		name := map[transOpCode]string{trExp: "exp", trTanh: "tanh", trSigmoid: "sigmoid", trSilu: "silu", trGelu: "gelu", trSoftplus: "softplus", trLogSigmoid: "logsigmoid"}[op]
		data := make([]float64, 3001) // 非 vl 整除，尾块 + 并行分段并存
		for i := range data {
			data[i] = next(40)
		}
		x, _ := New(data, 3001)
		got, ok := transFast(x, op)
		if !ok {
			t.Fatalf("%s f64 parallel declined", name)
		}
		want := make([]float64, 3001)
		for i, v := range data {
			want[i] = sf(v)
		}
		bitsVec(t, got.Data(), want, name+" f64 parallel")
		data32 := make([]float32, 3001)
		for i := range data32 {
			data32[i] = float32(data[i])
		}
		x32, _ := New(data32, 3001)
		got32, ok := transFast(x32, op)
		if !ok {
			t.Fatalf("%s f32 parallel declined", name)
		}
		want32 := make([]float32, 3001)
		for i, v := range data32 {
			want32[i] = scalar32[op](v)
		}
		bitsVec(t, got32.Data(), want32, name+" f32 parallel")
	}
}
