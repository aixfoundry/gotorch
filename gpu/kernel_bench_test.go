package gpu

import (
	"strconv"
	"testing"

	"github.com/aixfoundry/gotorch"
	igpu "github.com/aixfoundry/gotorch/internal/gpu"
)

// GPU 内核基准（AGENTS：性能代码须有基准佐证；覆盖 GEMM/逐元素/归约/
// 优化器形状族）。RTX 3090 实测：
//   每 op 同步基线 → 异步（stream 0 排队，同步点=H2D/D2H）后：
//   GemmF32 n256 21.9µs→11.9µs、Relu 1M 25.5µs→14.8µs、
//   SGD 24x1M 逐参数 924µs→680µs（带宽为主）、fused 691µs→613µs。
// 无 GPU 环境 skip。

func benchGPU(b *testing.B) {
	b.Helper()
	if !Available() {
		b.Skip("GPU unavailable")
	}
}

func benchGemm(b *testing.B, n int, gemmFn func(a, b, c igpu.DevicePtr, m, n, k int32, transA, transB bool) error, inBytes, outBytes []byte) {
	b.Helper()
	ab, err := igpu.NewBuffer(uint64(len(inBytes)))
	if err != nil {
		b.Fatal(err)
	}
	defer ab.Free()
	if err := ab.Write(inBytes); err != nil {
		b.Fatal(err)
	}
	cb, err := igpu.NewBuffer(uint64(len(outBytes)))
	if err != nil {
		b.Fatal(err)
	}
	defer cb.Free()
	b.ResetTimer()
	for b.Loop() {
		if err := gemmFn(ab.Ptr(), ab.Ptr(), cb.Ptr(), int32(n), int32(n), int32(n), false, false); err != nil {
			b.Fatal(err)
		}
	}
}

func f32BytesFor(n int) []byte {
	v := make([]float32, n*n)
	for i := range v {
		v[i] = float32(i%13) * 0.25
	}
	return igpu.F32Bytes(v)
}

func f16BytesFor(n int) []byte {
	v := make([]uint16, n*n)
	for i := range v {
		v[i] = gotorch.F16(float32(i%13) * 0.25).Bits()
	}
	return igpu.U16Bytes(v)
}

func BenchmarkGemmF32(b *testing.B) {
	benchGPU(b)
	for _, n := range []int{256, 1024} {
		b.Run("n"+strconv.Itoa(n), func(b *testing.B) {
			benchGemm(b, n, func(a, bb, c igpu.DevicePtr, m, nn, k int32, ta, tb bool) error {
				return igemm(a, bb, c, int(m), int(nn), int(k), ta, tb)
			}, f32BytesFor(n), make([]byte, n*n*4))
		})
	}
}

func BenchmarkGemmF16(b *testing.B) {
	benchGPU(b)
	for _, n := range []int{256, 1024} {
		b.Run("n"+strconv.Itoa(n), func(b *testing.B) {
			benchGemm(b, n, igpu.GemmF16, f16BytesFor(n), make([]byte, n*n*2))
		})
	}
}

// benchmarkElem 以给定程序对 n 个 f32 元素执行逐元素/归约内核。
func benchmarkElem(b *testing.B, n int, run func(in, out *igpu.Buffer, cnt int) error) {
	b.Helper()
	x := make([]float32, n)
	for i := range x {
		x[i] = float32(i%17) - 8
	}
	ib, err := igpu.NewBuffer(uint64(n) * 4)
	if err != nil {
		b.Fatal(err)
	}
	defer ib.Free()
	if err := ib.Write(igpu.F32Bytes(x)); err != nil {
		b.Fatal(err)
	}
	ob, err := igpu.NewBuffer(uint64(n) * 4)
	if err != nil {
		b.Fatal(err)
	}
	defer ob.Free()
	b.ResetTimer()
	for b.Loop() {
		if err := run(ib, ob, n); err != nil {
			b.Fatal(err)
		}
	}
}

func BenchmarkReluF32(b *testing.B) {
	benchGPU(b)
	for _, n := range []int{1 << 20, 1 << 24} {
		b.Run("n"+strconv.Itoa(n), func(b *testing.B) {
			prog := unaryProgram(igpu.OpRelu)
			benchmarkElem(b, n, func(in, out *igpu.Buffer, cnt int) error {
				return launchUnary(prog, in, out, cnt)
			})
		})
	}
}

func BenchmarkSumF32(b *testing.B) {
	benchGPU(b)
	for _, n := range []int{1 << 20, 1 << 24} {
		b.Run("n"+strconv.Itoa(n), func(b *testing.B) {
			ob, err := igpu.NewBuffer(4)
			if err != nil {
				b.Fatal(err)
			}
			defer ob.Free()
			benchmarkElem(b, n, func(in, _ *igpu.Buffer, cnt int) error {
				return igpu.FullReduceF32(in.Ptr(), ob.Ptr(), uint64(cnt), igpu.ReduceSum)
			})
		})
	}
}

// BenchmarkSGD24x1M 对比逐参数 vs fused_multi_tensor 单 launch：24 组
// 1M 元素参数更新。fused 的收益就是本优化器的存在理由。
func benchSGDSetup(b *testing.B) ([][2]*igpu.Buffer, *igpu.Program) {
	b.Helper()
	const cnt = 1 << 20
	g := make([]float32, cnt)
	for i := range g {
		g[i] = 0.5
	}
	prog := sgdProgram(0.1, 0, 1)
	pairs := make([][2]*igpu.Buffer, 0, 24)
	for range 24 {
		wb, err := igpu.NewBuffer(uint64(cnt) * 4)
		if err != nil {
			b.Fatal(err)
		}
		gb, err := igpu.NewBuffer(uint64(cnt) * 4)
		if err != nil {
			b.Fatal(err)
		}
		if err := gb.Write(igpu.F32Bytes(g)); err != nil {
			b.Fatal(err)
		}
		pairs = append(pairs, [2]*igpu.Buffer{wb, gb})
	}
	return pairs, prog
}

func BenchmarkSGDPerParam24x1M(b *testing.B) {
	benchGPU(b)
	pairs, prog := benchSGDSetup(b)
	defer func() {
		for _, p := range pairs {
			p[0].Free()
			p[1].Free()
		}
	}()
	b.ResetTimer()
	for b.Loop() {
		for _, p := range pairs {
			if err := launchSGD(prog, p[0], p[1]); err != nil {
				b.Fatal(err)
			}
		}
	}
}

func BenchmarkSGDFused24x1M(b *testing.B) {
	benchGPU(b)
	pairs, prog := benchSGDSetup(b)
	defer func() {
		for _, p := range pairs {
			p[0].Free()
			p[1].Free()
		}
	}()
	b.ResetTimer()
	for b.Loop() {
		if err := launchSGDMulti(prog, pairs...); err != nil {
			b.Fatal(err)
		}
	}
}
