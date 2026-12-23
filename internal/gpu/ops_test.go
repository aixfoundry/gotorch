package gpu

import (
	"fmt"
	"math"
	"math/rand"
	"testing"
)

// ---------- 通用执行辅助 ----------

// runVM 以 n 个元素执行 prog：inputs 为各输入槽的主机字节（dtype 定长），
// 返回输出槽 0 的主机字节。
func runVM(t *testing.T, prog *Program, inputs [][]byte, n int) []byte {
	t.Helper()
	inBs := make([]*Buffer, len(inputs))
	var ptrs Ptrs
	for i, data := range inputs {
		b, err := NewBuffer(uint64(len(data)))
		if err != nil {
			t.Fatal(err)
		}
		if err := b.Write(data); err != nil {
			t.Fatal(err)
		}
		inBs[i] = b
		ptrs.InPtrs[i] = uint64(b.Ptr())
	}
	out := make([]byte, n*elemBytes(prog.OutDTypes[0]))
	ob, err := NewBuffer(uint64(len(out)))
	if err != nil {
		t.Fatal(err)
	}
	ptrs.OutPtrs[0] = uint64(ob.Ptr())
	if err := LaunchElemVM(prog, &ptrs, uint64(n)); err != nil {
		t.Fatal(err)
	}
	if err := ob.Read(out); err != nil {
		t.Fatal(err)
	}
	for _, b := range inBs {
		b.Free()
	}
	ob.Free()
	return out
}

func elemBytes(dt uint8) int {
	switch dt {
	case DTF64, DTI64, DTU64:
		return 8
	case DTF16, DTBF16, DTI16, DTU16:
		return 2
	default:
		return 4
	}
}

// prog1 构造单输出程序：insts 追加 STORE_OUTPUT(out=0, reg)。
func prog1(domain uint8, inDt uint8, nInputs int, insts []uint32, retReg uint8) *Program {
	p := &Program{Domain: domain, NumInsts: uint8(len(insts) + 1)}
	for i := 0; i < nInputs; i++ {
		p.SetInputSlot(uint8(i), inDt, ModeFull, 0, 0)
	}
	p.OutDTypes[0] = inDt
	copy(p.Insts[:], insts)
	p.Insts[len(insts)] = EncodeInst(OpStoreOutput, 0, retReg, 0)
	return p
}

// ---------- 表驱动：f32 域全 opcode 覆盖 ----------

func nearlyEq(a, b, tol float64) bool {
	if math.IsNaN(a) || math.IsNaN(b) {
		return math.IsNaN(a) && math.IsNaN(b)
	}
	if a == b {
		return true
	}
	// 相对 OR 绝对：小值处累加阶差异用绝对阈兜底。
	return math.Abs(a-b) <= tol*math.Max(math.Abs(a), math.Abs(b)) || math.Abs(a-b) <= 1e-5
}

type opCase struct {
	name string
	op   uint8
	refs []func(...float32) float32 // CPU 参考实现（f32 语义）
	tol  float64                    // 相对容差（快数学近似算子放宽）
	// posInputs=true 时用正值输入（sqrt/log/pow 域）
	posInputs bool
}

var unaryCases = []opCase{
	{"neg", OpNeg, []func(...float32) float32{func(v ...float32) float32 { return -v[0] }}, 0, false},
	{"abs", OpAbs, []func(...float32) float32{func(v ...float32) float32 {
		x := v[0]
		if x < 0 {
			x = -x
		}
		return x
	}}, 0, false},
	{"sign", OpSign, []func(...float32) float32{func(v ...float32) float32 {
		if v[0] > 0 {
			return 1
		}
		if v[0] < 0 {
			return -1
		}
		return 0
	}}, 0, false},
	{"sqrt", OpSqrt, []func(...float32) float32{func(v ...float32) float32 { return float32(math.Sqrt(float64(v[0]))) }}, 0, true},
	{"rsqrt", OpRsqrt, []func(...float32) float32{func(v ...float32) float32 { return float32(1 / math.Sqrt(float64(v[0]))) }}, 1e-3, true},
	{"exp", OpExp, []func(...float32) float32{func(v ...float32) float32 { return float32(math.Exp(float64(v[0]))) }}, 2e-4, false},
	{"expm1", OpExpm1, []func(...float32) float32{func(v ...float32) float32 { return float32(math.Expm1(float64(v[0]))) }}, 2e-4, false},
	{"log", OpLog, []func(...float32) float32{func(v ...float32) float32 { return float32(math.Log(float64(v[0]))) }}, 2e-4, true},
	{"log1p", OpLog1p, []func(...float32) float32{func(v ...float32) float32 { return float32(math.Log1p(float64(v[0]))) }}, 2e-4, true},
	{"sin", OpSin, []func(...float32) float32{func(v ...float32) float32 { return float32(math.Sin(float64(v[0]))) }}, 2e-4, false},
	{"cos", OpCos, []func(...float32) float32{func(v ...float32) float32 { return float32(math.Cos(float64(v[0]))) }}, 2e-4, false},
	{"tanh", OpTanh, []func(...float32) float32{func(v ...float32) float32 { return float32(math.Tanh(float64(v[0]))) }}, 2e-4, false},
	{"sigmoid", OpSigmoid, []func(...float32) float32{func(v ...float32) float32 { return 1 / (1 + float32(math.Exp(float64(-v[0])))) }}, 2e-4, false},
	{"relu", OpRelu, []func(...float32) float32{func(v ...float32) float32 {
		if v[0] > 0 {
			return v[0]
		}
		return 0
	}}, 0, false},
	{"silu", OpSilu, []func(...float32) float32{func(v ...float32) float32 { return v[0] / (1 + float32(math.Exp(float64(-v[0])))) }}, 2e-4, false},
	{"floor", OpFloor, []func(...float32) float32{func(v ...float32) float32 { return float32(math.Floor(float64(v[0]))) }}, 0, false},
	{"ceil", OpCeil, []func(...float32) float32{func(v ...float32) float32 { return float32(math.Ceil(float64(v[0]))) }}, 0, false},
	{"round", OpRound, []func(...float32) float32{func(v ...float32) float32 { return float32(math.Round(float64(v[0]))) }}, 0, false},
	{"erf", OpErf, []func(...float32) float32{func(v ...float32) float32 { return float32(math.Erf(float64(v[0]))) }}, 2e-4, false},
	{"lognot", OpLogNot, []func(...float32) float32{func(v ...float32) float32 {
		if v[0] == 0 {
			return 1
		}
		return 0
	}}, 0, false},
	{"tobool", OpToBool, []func(...float32) float32{func(v ...float32) float32 {
		if v[0] != 0 {
			return 1
		}
		return 0
	}}, 0, false},
	{"isfinite", OpIsFinite, []func(...float32) float32{func(v ...float32) float32 {
		if !math.IsInf(float64(v[0]), 0) && !math.IsNaN(float64(v[0])) {
			return 1
		}
		return 0
	}}, 0, false},
	{"isnan", OpIsNaN, []func(...float32) float32{func(v ...float32) float32 {
		if math.IsNaN(float64(v[0])) {
			return 1
		}
		return 0
	}}, 0, false},
	{"softplus", OpSoftplus, []func(...float32) float32{func(v ...float32) float32 { return float32(math.Log(1 + math.Exp(float64(v[0])))) }}, 2e-4, false},
}

var binaryCases = []opCase{
	{"add", OpAdd, []func(...float32) float32{func(v ...float32) float32 { return v[0] + v[1] }}, 0, false},
	{"sub", OpSub, []func(...float32) float32{func(v ...float32) float32 { return v[0] - v[1] }}, 0, false},
	{"mul", OpMul, []func(...float32) float32{func(v ...float32) float32 { return v[0] * v[1] }}, 0, false},
	{"div", OpDiv, []func(...float32) float32{func(v ...float32) float32 { return v[0] / v[1] }}, 0, false},
	{"max", OpMax, []func(...float32) float32{func(v ...float32) float32 { return max(v[0], v[1]) }}, 0, false},
	{"min", OpMin, []func(...float32) float32{func(v ...float32) float32 { return min(v[0], v[1]) }}, 0, false},
	{"pow", OpPow, []func(...float32) float32{func(v ...float32) float32 { return float32(math.Pow(float64(v[0]), float64(v[1]))) }}, 2e-4, true},
	{"rem", OpRem, []func(...float32) float32{func(v ...float32) float32 { return float32(math.Mod(float64(v[0]), float64(v[1]))) }}, 0, false},
	{"atan2", OpAtan2, []func(...float32) float32{func(v ...float32) float32 { return float32(math.Atan2(float64(v[0]), float64(v[1]))) }}, 2e-4, false},
	{"eq", OpEq, []func(...float32) float32{func(v ...float32) float32 {
		if v[0] == v[1] {
			return 1
		}
		return 0
	}}, 0, false},
	{"ne", OpNe, []func(...float32) float32{func(v ...float32) float32 {
		if v[0] != v[1] {
			return 1
		}
		return 0
	}}, 0, false},
	{"gt", OpGt, []func(...float32) float32{func(v ...float32) float32 {
		if v[0] > v[1] {
			return 1
		}
		return 0
	}}, 0, false},
	{"ge", OpGe, []func(...float32) float32{func(v ...float32) float32 {
		if v[0] >= v[1] {
			return 1
		}
		return 0
	}}, 0, false},
	{"lt", OpLt, []func(...float32) float32{func(v ...float32) float32 {
		if v[0] < v[1] {
			return 1
		}
		return 0
	}}, 0, false},
	{"le", OpLe, []func(...float32) float32{func(v ...float32) float32 {
		if v[0] <= v[1] {
			return 1
		}
		return 0
	}}, 0, false},
	{"logand", OpLogAnd, []func(...float32) float32{func(v ...float32) float32 {
		if v[0] != 0 && v[1] != 0 {
			return 1
		}
		return 0
	}}, 0, false},
	{"logor", OpLogOr, []func(...float32) float32{func(v ...float32) float32 {
		if v[0] != 0 || v[1] != 0 {
			return 1
		}
		return 0
	}}, 0, false},
	{"logxor", OpLogXor, []func(...float32) float32{func(v ...float32) float32 {
		if (v[0] != 0) != (v[1] != 0) {
			return 1
		}
		return 0
	}}, 0, false},
}

func testInputs(n int, positive bool) [][]float32 {
	rng := rand.New(rand.NewSource(3))
	a := make([]float32, n)
	b := make([]float32, n)
	for i := range n {
		a[i] = rng.Float32()*8 - 4
		b[i] = rng.Float32()*6 - 3
		if positive {
			a[i] = rng.Float32()*4 + 0.5
			b[i] = rng.Float32()*2 + 0.5
		}
	}
	return [][]float32{a, b}
}

func TestAllUnaryOpcodesF32(t *testing.T) {
	requireGPU(t)
	const n = 512
	for _, c := range unaryCases {
		t.Run(c.name, func(t *testing.T) {
			in := testInputs(n, c.posInputs)[0]
			prog := prog1(DomainF32, DTF32, 1, []uint32{
				EncodeInst(OpLoadInput, 0, 0, 0),
				EncodeInst(c.op, 1, 0, 0),
			}, 1)
			gotB := runVM(t, prog, [][]byte{f32ToBytes(in)}, n)
			got := bytesToF32(gotB)
			for i := range n {
				want := c.refs[0](in[i])
				if !nearlyEq(float64(got[i]), float64(want), c.tol) {
					t.Fatalf("%s[%d]: got %v, want %v (in=%v)", c.name, i, got[i], want, in[i])
				}
			}
		})
	}
}

func TestAllBinaryOpcodesF32(t *testing.T) {
	requireGPU(t)
	const n = 512
	for _, c := range binaryCases {
		t.Run(c.name, func(t *testing.T) {
			ins := testInputs(n, c.posInputs)
			prog := prog1(DomainF32, DTF32, 2, []uint32{
				EncodeInst(OpLoadInput, 0, 0, 0),
				EncodeInst(OpLoadInput, 1, 1, 0),
				EncodeInst(c.op, 2, 0, 1),
			}, 2)
			got := bytesToF32(runVM(t, prog, [][]byte{f32ToBytes(ins[0]), f32ToBytes(ins[1])}, n))
			for i := range n {
				want := c.refs[0](ins[0][i], ins[1][i])
				if !nearlyEq(float64(got[i]), float64(want), c.tol) {
					t.Fatalf("%s[%d]: got %v, want %v (in=%v,%v)", c.name, i, got[i], want, ins[0][i], ins[1][i])
				}
			}
		})
	}
}

func TestTernaryOpcodesF32(t *testing.T) {
	requireGPU(t)
	const n = 256
	ins := testInputs(n, false)
	cond := make([]float32, n)
	for i := range cond {
		cond[i] = float32(i % 2) // 0/1 条件
	}
	lo := make([]float32, n)
	for i := range lo {
		lo[i] = -1.5
	}
	// Where: cond ? a : b
	prog := &Program{Domain: DomainF32}
	prog.SetInputSlot(0, DTF32, ModeFull, 0, 0) // cond
	prog.SetInputSlot(1, DTF32, ModeFull, 0, 0) // a
	prog.SetInputSlot(2, DTF32, ModeFull, 0, 0) // b
	prog.OutDTypes[0] = DTF32
	insts := []uint32{
		EncodeInst(OpLoadInput, 0, 0, 0),
		EncodeInst(OpLoadInput, 1, 1, 0),
		EncodeInst(OpLoadInput, 2, 2, 0),
		EncodeInst(OpWhere, 3, 0, (1&0xF)|(2&0xF)<<4),
	}
	prog.Insts[0], prog.Insts[1], prog.Insts[2], prog.Insts[3] = insts[0], insts[1], insts[2], insts[3]
	prog.Insts[4] = EncodeInst(OpStoreOutput, 0, 3, 0)
	prog.NumInsts = 5
	got := bytesToF32(runVM(t, prog, [][]byte{f32ToBytes(cond), f32ToBytes(ins[0]), f32ToBytes(ins[1])}, n))
	for i := range n {
		want := ins[0][i]
		if cond[i] == 0 {
			want = ins[1][i]
		}
		if got[i] != want {
			t.Fatalf("where[%d]: got %v, want %v", i, got[i], want)
		}
	}

	// Clamp(lo=x0, x=x1, hi=const 2.0)
	prog2 := &Program{Domain: DomainF32}
	prog2.SetInputSlot(0, DTF32, ModeFull, 0, 0)
	prog2.SetInputSlot(1, DTF32, ModeFull, 0, 0)
	prog2.OutDTypes[0] = DTF32
	prog2.Consts[0] = uint64(math.Float32bits(2.0))
	prog2.Insts[0] = EncodeInst(OpLoadInput, 0, 0, 0)
	prog2.Insts[1] = EncodeInst(OpLoadInput, 1, 1, 0)
	prog2.Insts[2] = EncodeInst(OpLoadConst, 2, 0, 0)
	prog2.Insts[3] = EncodeInst(OpClamp, 3, 0, (1&0xF)|(2&0xF)<<4)
	prog2.Insts[4] = EncodeInst(OpStoreOutput, 0, 3, 0)
	prog2.NumInsts = 5
	got2 := bytesToF32(runVM(t, prog2, [][]byte{f32ToBytes(lo), f32ToBytes(ins[0])}, n))
	for i := range n {
		x := ins[0][i]
		want := min(max(x, -1.5), 2.0)
		if got2[i] != want {
			t.Fatalf("clamp[%d]: got %v, want %v", i, got2[i], want)
		}
	}
}

func TestIntDomainOpcodes(t *testing.T) {
	requireGPU(t)
	const n = 256
	rng := rand.New(rand.NewSource(4))
	a := make([]int32, n)
	b := make([]int32, n)
	for i := range n {
		a[i] = rng.Int31n(1000) - 500
		b[i] = rng.Int31n(16) + 1
	}
	ab := i32ToBytes(a)
	bb := i32ToBytes(b)

	// i32 域：add/sub/mul/bitand/bitor/bitxor/shl/shrarith/shrlog/bitnot
	cases := []struct {
		name string
		op   uint8
		refs []func(int32, int32) int32
	}{
		{"add", OpAdd, []func(int32, int32) int32{func(x, y int32) int32 { return x + y }}},
		{"sub", OpSub, []func(int32, int32) int32{func(x, y int32) int32 { return x - y }}},
		{"mul", OpMul, []func(int32, int32) int32{func(x, y int32) int32 { return x * y }}},
		{"bitand", OpBitAnd, []func(int32, int32) int32{func(x, y int32) int32 { return x & y }}},
		{"bitor", OpBitOr, []func(int32, int32) int32{func(x, y int32) int32 { return x | y }}},
		{"bitxor", OpBitXor, []func(int32, int32) int32{func(x, y int32) int32 { return x ^ y }}},
		{"shl", OpShl, []func(int32, int32) int32{func(x, y int32) int32 { return x << y }}},
		{"shrarith", OpShrArith, []func(int32, int32) int32{func(x, y int32) int32 { return x >> y }}},
		{"shrlog", OpShrLog, []func(int32, int32) int32{func(x, y int32) int32 { return int32(uint32(x) >> uint32(y)) }}},
		{"bitnot", OpBitNot, []func(int32, int32) int32{func(x, _ int32) int32 { return ^x }}},
	}
	for _, c := range cases {
		t.Run(c.name, func(t *testing.T) {
			insts := []uint32{EncodeInst(OpLoadInput, 0, 0, 0)}
			op := c.op
			if op != OpBitNot {
				insts = append(insts, EncodeInst(OpLoadInput, 1, 1, 0))
				insts = append(insts, EncodeInst(op, 2, 0, 1))
			} else {
				insts = append(insts, EncodeInst(op, 2, 0, 0))
			}
			prog := prog1(DomainI32, DTI32, 2, insts, 2)
			gotB := runVM(t, prog, [][]byte{ab, bb}, n)
			got := bytesToI32(gotB)
			for i := range n {
				var want int32
				if op == OpBitNot {
					want = c.refs[0](a[i], 0)
				} else {
					want = c.refs[0](a[i], b[i])
				}
				if got[i] != want {
					t.Fatalf("%s[%d]: got %v, want %v", c.name, i, got[i], want)
				}
			}
		})
	}
}

// ---------- 归约 ----------

func TestReduceF32(t *testing.T) {
	requireGPU(t)
	rng := rand.New(rand.NewSource(5))

	t.Run("full", func(t *testing.T) {
		n := 4096
		x := make([]float32, n)
		for i := range x {
			x[i] = rng.Float32()*10 - 5
		}
		in := f32Buffer(t, x)
		out := f32Buffer(t, make([]float32, 1))
		if err := FullReduceF32(in.Ptr(), out.Ptr(), uint64(n), ReduceSum); err != nil {
			t.Fatal(err)
		}
		got := bytesToF32(readBuf(t, out, 4))[0]
		var sum float64
		for _, v := range x {
			sum += float64(v)
		}
		if !nearlyEq(float64(got), sum, 1e-4) {
			t.Fatalf("full sum: got %v, want %v", got, sum)
		}

		// max
		out2 := f32Buffer(t, make([]float32, 1))
		if err := FullReduceF32(in.Ptr(), out2.Ptr(), uint64(n), ReduceMax); err != nil {
			t.Fatal(err)
		}
		gotMax := bytesToF32(readBuf(t, out2, 4))[0]
		wantMax := x[0]
		for _, v := range x[1:] {
			wantMax = max(wantMax, v)
		}
		if gotMax != wantMax {
			t.Fatalf("full max: got %v, want %v", gotMax, wantMax)
		}
	})

	for _, shape := range [][2]int{{100, 4}, {100, 16}, {64, 33}, {8, 128}} {
		rows, cols := shape[0], shape[1]
		t.Run(fmt.Sprintf("row_%dx%d", rows, cols), func(t *testing.T) {
			x := make([]float32, rows*cols)
			for i := range x {
				x[i] = rng.Float32()*8 - 4
			}
			in := f32Buffer(t, x)
			out := f32Buffer(t, make([]float32, rows))
			if err := RowReduceF32(in.Ptr(), out.Ptr(), uint64(rows), uint64(cols), ReduceSum); err != nil {
				t.Fatal(err)
			}
			got := bytesToF32(readBuf(t, out, rows*4))
			for r := 0; r < rows; r++ {
				var sum float64
				for c := 0; c < cols; c++ {
					sum += float64(x[r*cols+c])
				}
				if !nearlyEq(float64(got[r]), sum, 1e-4) {
					t.Fatalf("row[%d] sum: got %v, want %v", r, got[r], sum)
				}
			}
		})
	}
}

// ---------- GEMM ----------

func TestGemmF32(t *testing.T) {
	requireGPU(t)
	for _, tc := range []struct{ m, k, n int }{
		{1, 1, 1}, {8, 16, 4}, {128, 64, 96}, {256, 256, 256},
	} {
		t.Run(fmt.Sprintf("%dx%dx%d", tc.m, tc.k, tc.n), func(t *testing.T) {
			gemmCase(t, 1.5, 0.25, tc.m, tc.k, tc.n, false, false)
		})
	}
	t.Run("transA", func(t *testing.T) { gemmCase(t, 1, 0, 64, 48, 32, true, false) })
	t.Run("transA_mLTk", func(t *testing.T) { gemmCase(t, 1, 0, 8, 48, 32, true, false) }) // 物理转置兜底路径
	t.Run("dW2shape", func(t *testing.T) { gemmCase(t, 1, 0, 2, 64, 8, true, false) })
	t.Run("dW1shape", func(t *testing.T) { gemmCase(t, 1, 0, 4, 64, 8, true, false) })
	t.Run("transB", func(t *testing.T) { gemmCase(t, 1, 0, 64, 48, 32, false, true) })
	t.Run("transAB", func(t *testing.T) { gemmCase(t, 1, 0, 64, 48, 32, true, true) })
}

func gemmCase(t *testing.T, alpha, beta float64, m, k, n int, transA, transB bool) {
	t.Helper()
	rng := rand.New(rand.NewSource(6))
	ra, ca := m, k
	if transA {
		ra, ca = k, m
	}
	rb, cb := k, n
	if transB {
		rb, cb = n, k
	}
	a := make([]float32, ra*ca)
	b := make([]float32, rb*cb)
	c := make([]float32, m*n)
	for i := range a {
		a[i] = rng.Float32()*2 - 1
	}
	for i := range b {
		b[i] = rng.Float32()*2 - 1
	}
	for i := range c {
		c[i] = float32(rng.Float64())
	}

	ab, bb, cbB := f32Buffer(t, a), f32Buffer(t, b), f32Buffer(t, c)
	if err := GemmF32(ab.Ptr(), bb.Ptr(), cbB.Ptr(), int32(m), int32(n), int32(k), transA, transB, float32(alpha), float32(beta)); err != nil {
		t.Fatal(err)
	}
	got := bytesToF32(readBuf(t, cbB, m*n*4))

	// CPU 参考：C = α·opA(A)·opB(B) + β·C
	get := func(mat []float32, r, cIdx, rows, cols int) float32 {
		_ = rows
		return mat[r*cols+cIdx]
	}
	xAt := func(i, j int) float32 { // opA(i,j), i<m, j<k
		if !transA {
			return get(a, i, j, ra, ca)
		}
		return get(a, j, i, ra, ca) // A^T
	}
	yAt := func(p, j int) float32 { // opB(p,j): p<k, j<n
		if !transB {
			return get(b, p, j, rb, cb) // B[p,j]
		}
		return get(b, j, p, rb, cb) // B^T[p,j]=B[j,p]，b 存储 (n,k)
	}
	for i := range m {
		for j := range n {
			var sum float64
			for p := range k {
				sum += float64(xAt(i, p)) * float64(yAt(p, j))
			}
			want := alpha*sum + beta*float64(c[i*n+j])
			if !nearlyEq(float64(got[i*n+j]), want, 2e-4) {
				t.Fatalf("C[%d,%d]: got %v, want %v", i, j, got[i*n+j], want)
			}
		}
	}
}

func TestGemmF64(t *testing.T) {
	requireGPU(t)
	const m, k, n = 64, 32, 48
	rng := rand.New(rand.NewSource(7))
	a := make([]float64, m*k)
	b := make([]float64, k*n)
	c := make([]float64, m*n)
	for i := range a {
		a[i] = rng.NormFloat64()
	}
	for i := range b {
		b[i] = rng.NormFloat64()
	}
	ab, _ := NewBuffer(uint64(len(a)) * 8)
	bb, _ := NewBuffer(uint64(len(b)) * 8)
	cbB, _ := NewBuffer(uint64(len(c)) * 8)
	ab.Write(f64ToBytes(a))
	bb.Write(f64ToBytes(b))
	cbB.Write(f64ToBytes(c))
	if err := GemmF64(ab.Ptr(), bb.Ptr(), cbB.Ptr(), m, n, k, false, false, 1.0, 0.0); err != nil {
		t.Fatal(err)
	}
	gotB := make([]byte, m*n*8)
	cbB.Read(gotB)
	got := bytesToF64(gotB)
	for i := range m {
		for j := range n {
			var sum float64
			for p := range k {
				sum += a[i*k+p] * b[p*n+j]
			}
			if math.Abs(got[i*n+j]-sum) > 1e-9*math.Max(1, math.Abs(sum)) {
				t.Fatalf("C[%d,%d]: got %v, want %v", i, j, got[i*n+j], sum)
			}
		}
	}
}

// ---------- 字节辅助 ----------

func f32ToBytes(v []float32) []byte { return unsafeSlice[float32, byte](v) }
func bytesToF32(b []byte) []float32 { return unsafeSlice[byte, float32](b) }
func i32ToBytes(v []int32) []byte   { return unsafeSlice[int32, byte](v) }
func bytesToI32(b []byte) []int32   { return unsafeSlice[byte, int32](b) }
func f64ToBytes(v []float64) []byte { return unsafeSlice[float64, byte](v) }
func bytesToF64(b []byte) []float64 { return unsafeSlice[byte, float64](b) }

func readBuf(t *testing.T, b *Buffer, n int) []byte {
	t.Helper()
	out := make([]byte, n)
	if err := b.Read(out); err != nil {
		t.Fatal(err)
	}
	return out
}

// f32↔f16/bf16 位型互转（本地实现：root 包反向依赖 internal/gpu，测试
// 不能经 gotorch 根包转换；测试输入为小整数，截断舍入即可精确表示）。
func f32ToF16Bits(f float32) uint16 {
	x := math.Float32bits(f)
	sign := uint16((x >> 16) & 0x8000)
	exp := int32((x>>23)&0xFF) - 127 + 15
	man := x & 0x7FFFFF
	if exp <= 0 {
		return sign // 测试值不落在 f16 denormal 区
	}
	if exp >= 31 {
		return sign | 0x7C00
	}
	return sign | uint16(exp)<<10 | uint16(man>>13)
}

func f16BitsToF32(b uint16) float32 {
	sign := uint32(b&0x8000) << 16
	exp := uint32(b>>10) & 0x1F
	man := uint32(b & 0x3FF)
	switch {
	case exp == 0:
		return math.Float32frombits(sign | man<<13)
	case exp == 31:
		return math.Float32frombits(sign | 0x7F800000 | man<<13)
	default:
		return math.Float32frombits(sign | (exp-15+127)<<23 | man<<13)
	}
}

func f16Bits(v []float32) []uint16 {
	out := make([]uint16, len(v))
	for i, x := range v {
		out[i] = f32ToF16Bits(x)
	}
	return out
}

func bf16Bits(v []float32) []uint16 {
	out := make([]uint16, len(v))
	for i, x := range v {
		out[i] = uint16(math.Float32bits(x) >> 16)
	}
	return out
}

func u16Buffer(t *testing.T, v []uint16) *Buffer {
	t.Helper()
	b, err := NewBuffer(uint64(len(v)) * 2)
	if err != nil {
		t.Fatal(err)
	}
	if err := b.Write(unsafeSlice[uint16, byte](v)); err != nil {
		t.Fatal(err)
	}
	return b
}

// TestGemmHalf 验证 cublasGemmEx：f16/bf16 存储、COMPUTE_32F 累加，
// 覆盖非转置/转置（含 transA m<k 物理转置兜底）。
func TestGemmHalf(t *testing.T) {
	requireGPU(t)
	enc := map[string]func([]float32) []uint16{"f16": f16Bits, "bf16": bf16Bits}
	for dn, encode := range enc {
		t.Run(dn, func(t *testing.T) {
			gemmFn := GemmF16
			if dn == "bf16" {
				gemmFn = GemmBF16
			}
			for _, tc := range []struct {
				name           string
				m, k, n        int
				transA, transB bool
			}{
				{"tiny", 1, 1, 1, false, false},
				{"small", 8, 16, 4, false, false},
				{"square", 64, 64, 64, false, false},
				{"transA", 32, 48, 16, true, false},
				{"transA_mLTk", 8, 48, 32, true, false},
				{"transB", 32, 48, 16, false, true},
			} {
				t.Run(tc.name, func(t *testing.T) {
					m, k, n := tc.m, tc.k, tc.n
					rng := rand.New(rand.NewSource(7))
					ra, ca := m, k
					if tc.transA {
						ra, ca = k, m
					}
					rb, cb := k, n
					if tc.transB {
						rb, cb = n, k
					}
					a := make([]float32, ra*ca)
					b := make([]float32, rb*cb)
					for i := range a {
						a[i] = float32(rng.Intn(9)) - 4 // 小整数：f16 可精确表示
					}
					for i := range b {
						b[i] = float32(rng.Intn(9)) - 4
					}
					ab := u16Buffer(t, encode(a))
					defer ab.Free()
					bb := u16Buffer(t, encode(b))
					defer bb.Free()
					cbB := u16Buffer(t, make([]uint16, m*n))
					defer cbB.Free()
					if err := gemmFn(ab.Ptr(), bb.Ptr(), cbB.Ptr(), int32(m), int32(n), int32(k), tc.transA, tc.transB); err != nil {
						t.Fatal(err)
					}
					raw := readBuf(t, cbB, m*n*2)
					dec := func(x uint16) float64 {
						if dn == "f16" {
							return float64(f16BitsToF32(x))
						}
						return float64(math.Float32frombits(uint32(x) << 16))
					}
					// CPU 参考：输入取 f16 舍入后的值，f32 累加
					xAt := func(i, j int) float64 {
						if tc.transA {
							return float64(f16BitsToF32(f32ToF16Bits(a[j*ca+i])))
						}
						return float64(f16BitsToF32(f32ToF16Bits(a[i*ca+j])))
					}
					yAt := func(p, j int) float64 {
						if tc.transB {
							return float64(f16BitsToF32(f32ToF16Bits(b[j*cb+p])))
						}
						return float64(f16BitsToF32(f32ToF16Bits(b[p*cb+j])))
					}
					for i := range m {
						for j := range n {
							var sum float64
							for p := range k {
								sum += xAt(i, p) * yAt(p, j)
							}
							want := float32(sum)
							if got := dec(unsafeSlice[byte, uint16](raw)[i*n+j]); math.Abs(float64(got)-float64(want)) > 1e-2*math.Max(math.Abs(float64(want)), 1) {
								t.Fatalf("C[%d,%d]: got %v want %v", i, j, got, want)
							}
						}
					}
				})
			}
		})
	}
}
