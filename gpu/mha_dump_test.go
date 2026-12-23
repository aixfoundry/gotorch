package gpu

import (
	"math"
	"math/rand"
	"testing"

	"github.com/aixfoundry/gotorch"
	"github.com/aixfoundry/gotorch/nn"
)

// TestMHAStageDump 逐段复刻 MHA 前向，GPU vs CPU 每段对拍定位第一个错值段。
func TestMHAStageDump(t *testing.T) {
	requireGPU(t)
	S, N, E, H := 5, 2, 8, 2
	Hd := E / H
	rng := rand.New(rand.NewSource(99))
	norm := func(n int) []float32 {
		d := make([]float32, n)
		for i := range d {
			d[i] = float32(rng.NormFloat64())
		}
		return d
	}
	wq := norm(E * E)
	wk := norm(E * E)
	wv := norm(E * E)
	bq := norm(E)
	bk := norm(E)
	bv := norm(E)
	ow := norm(E * E)
	ob := norm(E)
	xs := norm(N * S * E)
	scale := float32(1 / math.Sqrt(float64(Hd)))

	stages := func(device bool) map[string][]float32 {
		// 与 nn.MHA 一致：packed 权重 narrow 段视图
		packed := append(append(append([]float32{}, wq...), wk...), wv...)
		pbias := append(append(append([]float32{}, bq...), bk...), bv...)
		out := map[string][]float32{}
		mk := func(d []float32, shape ...int) *gotorch.Tensor[float32] {
			t, err := gotorch.New(d, shape...)
			if err != nil {
				t2 := t
				_ = t2
				panic(err)
			}
			if device {
				tr, err := Resident(t)
				if err != nil {
					panic(err)
				}
				t = tr
			}
			return t
		}
		fetch := func(name string, t *gotorch.Tensor[float32]) {
			f, err := Fetch(t.Contiguous())
			if err != nil {
				panic(name + ":" + err.Error())
			}
			out[name] = f.Impl.Data[f.Impl.Offset : f.Impl.Offset+f.Impl.Numel]
		}
		xR := mk(xs, N, S, E)
		qt, _ := xR.Transpose(0, 1)
		pw := mk(packed, 3*E, E)
		pb := mk(pbias, 3*E)
		wi0, _ := pw.Narrow(0, 0, E)
		wi1, _ := pw.Narrow(0, E, E)
		wi2, _ := pw.Narrow(0, 2*E, E)
		wqT, _ := wi0.T()
		wkT, _ := wi1.T()
		wvT, _ := wi2.T()
		owT, _ := mk(ow, E, E).T()
		q, err := gotorch.MatMul(qt, wqT)
		if err != nil {
			panic(err)
		}
		bi0, _ := pb.Narrow(0, 0, E)
		q, err = q.Add(bi0)
		if err != nil {
			panic(err)
		}
		fetch("q", q)
		k, _ := gotorch.MatMul(qt, wkT)
		bi1, _ := pb.Narrow(0, E, E)
		k, _ = k.Add(bi1)
		fetch("k", k)
		v, _ := gotorch.MatMul(qt, wvT)
		bi2, _ := pb.Narrow(0, 2*E, E)
		v, _ = v.Add(bi2)
		fetch("v", v)
		qh, _ := q.Reshape(S, N*H, Hd)
		qh, _ = qh.Transpose(0, 1)
		kh, _ := k.Reshape(S, N*H, Hd)
		kh, _ = kh.Transpose(0, 1)
		vh, _ := v.Reshape(S, N*H, Hd)
		vh, _ = vh.Transpose(0, 1)
		scaleT, _ := gotorch.Full(scale, N*H, 1, 1)
		if device {
			// nn.MHA 的 scaleT 是宿主张量（不复刻 ToDevice）
			scaleT, _ = gotorch.Full(scale, N*H, 1, 1)
		}
		qs2, err := qh.Mul(scaleT)
		if err != nil {
			panic(err)
		}
		fetch("qh", qh)
		fetch("scaleT", scaleT)
		fetch("qs2", qs2)
		kht, _ := kh.Transpose(1, 2)
		scores, err := gotorch.MatMul(qs2, kht)
		if err != nil {
			panic(err)
		}
		fetch("scores", scores)
		w, err := scores.Softmax(-1)
		if err != nil {
			panic(err)
		}
		fetch("w", w)
		ah, err := gotorch.MatMul(w, vh)
		if err != nil {
			panic(err)
		}
		fetch("ah", ah)
		amt, _ := ah.Transpose(0, 1)
		merged, err := amt.Reshape(S, N, E)
		if err != nil {
			panic(err)
		}
		fetch("merged", merged)
		op, err := gotorch.MatMul(merged, owT)
		if err != nil {
			panic(err)
		}
		op, _ = op.Add(mk(ob, E))
		fetch("out", op)
		ot, _ := op.Transpose(0, 1) // (N,S,E) 转置视图（nn.MHA 返回路径）
		oc := ot.Contiguous()
		fetch("outT", oc)
		return out
	}
	cpu := stages(false)
	gpu := stages(true)
	// nn.MHA CPU vs 手工链 CPU：语义等价性检查
	{
		mha, err := nn.NewMultiheadAttentionBatchFirst[float32](E, H, 0, true)
		if err != nil {
			t.Fatal(err)
		}
		packed := append(append(append([]float32{}, wq...), wk...), wv...)
		copy(mha.InProjWeight().Impl.Data, packed)
		copy(mha.InProjBias().Impl.Data, append(append(append([]float32{}, bq...), bk...), bv...))
		copy(mha.OutProj().Weight().Impl.Data, ow)
		copy(mha.OutProj().Bias().Impl.Data, ob)
		x, _ := gotorch.New(xs, N, S, E)
		o, _, ferr := mha.Forward(x, x, x, nil, false, nil, false, false, nil)
		if ferr != nil {
			t.Fatal(ferr)
		}
		f, _ := Fetch(o)
		h := f.Impl.Data[f.Impl.Offset : f.Impl.Offset+f.Impl.Numel]
		for i := range cpu["out"] {
			if math.Abs(float64(cpu["out"][i]-h[i])) > 1e-4 {
				t.Fatalf("nn.MHA vs hand chain [%d]: nn %v vs hand %v", i, h[i], cpu["out"][i])
			}
		}
		t.Logf("nn.MHA CPU == hand chain CPU")
	}
	names := []string{"q", "k", "v", "qh", "scaleT", "qs2", "scores", "w", "ah", "merged", "out"}
	for _, name := range names {
		c, g := cpu[name], gpu[name]
		for i := range c {
			if math.Abs(float64(c[i]-g[i])) > 1e-3 {
				t.Fatalf("STAGE %s [%d]: gpu %v vs cpu %v", name, i, g[i], c[i])
			}
		}
	}
	t.Logf("all stages match")
}
