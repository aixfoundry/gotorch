package gpu

import (
	"math"
	"testing"

	igpu "github.com/aixfoundry/gotorch/internal/gpu"
)

// TestAdamProgram 单参数 Adam 融合程序 vs 宿主逐步参考（含两步迭代）。
func TestAdamProgram(t *testing.T) {
	requireGPU(t)
	const n = 5
	lr, b1, b2, eps := 0.1, 0.9, 0.999, 1e-8
	p := []float32{0.5, -1, 2, 0.25, -0.75}
	g := []float32{1, -2, 0.5, 3, -1}
	m := make([]float32, n)
	v := make([]float32, n)
	pb, _ := igpu.NewBuffer(uint64(n) * 4)
	gb, _ := igpu.NewBuffer(uint64(n) * 4)
	mb, _ := igpu.NewBuffer(uint64(n) * 4)
	vb, _ := igpu.NewBuffer(uint64(n) * 4)
	pb.Write(igpu.F32Bytes(p))
	mb.Write(igpu.F32Bytes(m))
	vb.Write(igpu.F32Bytes(v))
	for step := int64(1); step <= 2; step++ {
		gb.Write(igpu.F32Bytes(g)) // 同梯度两步（宿主参考同步用新 g 值）
		prog, err := adamProgram(lr, b1, b2, eps, 0, step)
		if err != nil {
			t.Fatal(err)
		}
		var ptrs igpu.Ptrs
		ptrs.InPtrs[0] = uint64(pb.Ptr())
		ptrs.InPtrs[1] = uint64(gb.Ptr())
		ptrs.InPtrs[2] = uint64(mb.Ptr())
		ptrs.InPtrs[3] = uint64(vb.Ptr())
		ptrs.OutPtrs[0] = uint64(pb.Ptr())
		ptrs.OutPtrs[1] = uint64(mb.Ptr())
		ptrs.OutPtrs[2] = uint64(vb.Ptr())
		if err := igpu.LaunchElemVM(prog, &ptrs, n); err != nil {
			t.Fatal(err)
		}
		// 宿主参考
		bc1 := 1 - math.Pow(b1, float64(step))
		bc2 := 1 - math.Pow(b2, float64(step))
		stepSize := float32(lr / bc1)
		isb2 := float32(1 / math.Sqrt(bc2))
		for i := range n {
			gi := g[i]
			m[i] = float32(b1)*m[i] + float32(1-b1)*gi
			v[i] = float32(b2)*v[i] + float32(1-b2)*gi*gi
			den := float32(math.Sqrt(float64(v[i])))*isb2 + float32(eps)
			p[i] -= stepSize * (m[i] / den)
		}
		gp := igpu.BytesF32(readBuf(t, pb, n*4))
		gm := igpu.BytesF32(readBuf(t, mb, n*4))
		gv := igpu.BytesF32(readBuf(t, vb, n*4))
		for i := range n {
			// GPU 与宿主 √/除的 ULP 差：1e-5 相对容差
			for _, pair := range [][2]float64{{float64(gp[i]), float64(p[i])}, {float64(gm[i]), float64(m[i])}, {float64(gv[i]), float64(v[i])}} {
				if math.Abs(pair[0]-pair[1]) > 1e-5*math.Max(math.Abs(pair[0]), math.Abs(pair[1])) {
					t.Fatalf("step %d [%d]: got %v want %v", step, i, pair[0], pair[1])
				}
			}
		}
		t.Logf("step %d ok: p=%v", step, gp)
	}
}
