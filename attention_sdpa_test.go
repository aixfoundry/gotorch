package gotorch

import (
	"testing"
)

func TestSDPAPins(t *testing.T) {
	q := f32T([]float64{1, 2, 3, 4}, 1, 2, 2)
	k := f32T([]float64{0.5, 1, 1.5, 2.5}, 1, 2, 2)
	v := f32T([]float64{2, 0, 1, 3}, 1, 2, 2)
	cases := []struct {
		name       string
		mask       *Tensor[float32]
		isCausal   bool
		scale      float64
		want       []float64
		allowSlice bool // 全行屏蔽列输出依 softmax 分母的有限填充差异放宽
	}{
		{"default", nil, false, 0, []float64{1.0558072, 2.8325782, 1.0017196, 2.9948411}, false},
		{"scale0.5", nil, false, 0.5, []float64{1.1192029, 2.6423912, 1.0109869, 2.9670391}, false},
		{"floatMask", f32T([]float64{0, -1e9, 0, 0}, 1, 2, 2), false, 0, []float64{2, 0, 1.0017196, 2.9948411}, false},
		{"causal", nil, true, 0, []float64{2, 0, 1.0017196, 2.9948411}, false},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			out, err := ScaledDotProductAttention(q, k, v, tc.mask, false, 0, tc.isCausal, tc.scale, false)
			if err != nil {
				t.Fatalf("forward: %v", err)
			}
			checkF32(t, tc.name, out.Data(), tc.want, 2e-4)
		})
	}
	// bool mask True=blocked（−1e9 有界填充；torch masked_fill −Inf 同排名）。
	bmD := make([]bool, 4)
	bmD[0], bmD[2], bmD[3] = true, true, true
	bmF := make([]float32, 4)
	bmF[0], bmF[2], bmF[3] = 1, 1, 1
	bm, bmerr := tensorFrom(bmF, []int{1, 2, 2})
	if bmerr != nil {
		t.Fatalf("bool mask build: %v", bmerr)
	}
	out, err := ScaledDotProductAttention(q, k, v, bm, true, 0, false, 0, false)
	if err != nil {
		t.Fatalf("bool mask: %v", err)
	}
	checkF32(t, "boolMask", out.Data(), []float64{2, 0, 1.0017196, 2.9948411}, 2e-4)
	// L=2 S=3 causal：torch 探针 plain triu(1)（首行只看 col 0）。
	q2 := f32T([]float64{1, 2, 3, 4}, 1, 2, 2)
	k2 := f32T([]float64{0.5, 1, 1.5, 2.5, 0, 1}, 1, 3, 2)
	v2 := f32T([]float64{2, 0, 1, 3, 0.5, 0.5}, 1, 3, 2)
	out2, err := ScaledDotProductAttention(q2, k2, v2, nil, false, 0, true, 0, false)
	if err != nil {
		t.Fatalf("causal L2S3: %v", err)
	}
	checkF32(t, "causalL2S3", out2.Data(), []float64{2, 0, 1.0017196, 2.9948411}, 2e-4)
	// batch 广播：q [2,L,E]、k/v [1,L,E]（MatMul 语义广播）。
	qb := f32T([]float64{1, 2, 3, 4, 0, 1, 1, 0}, 2, 2, 2)
	ob, err := ScaledDotProductAttention(qb, k, v, nil, false, 0, false, 0, false)
	if err != nil {
		t.Fatalf("broadcast: %v", err)
	}
	checkF32(t, "bcast", ob.Data(), []float64{
		1.0558072, 2.8325782, 1.0017196, 2.9948411,
		1.2571833, 2.2284501, 1.3302383, 2.0092845}, 2e-4)
	// eval + dropoutP → 恒等（torch no_grad dropout 变体仅 train 态出现）。
	od, err := ScaledDotProductAttention(q, k, v, nil, false, 0.5, false, 0, false)
	if err != nil {
		t.Fatalf("eval dropout: %v", err)
	}
	checkF32(t, "evalDropout", od.Data(), []float64{1.0558072, 2.8325782, 1.0017196, 2.9948411}, 2e-4)
	// 错误路径：k/v 键维不匹配。
	bad := f32T([]float64{1, 2, 3}, 1, 3, 1)
	if _, err := ScaledDotProductAttention(q, bad, v, nil, false, 0, false, 0, false); err == nil {
		t.Fatal("k/v mismatch should error")
	}
	// 错误路径：mask 末两维与 scores 不匹配（torch 尺寸不匹配报错）。
	if _, err := ScaledDotProductAttention(q, k, v, f32T([]float64{0, 0, 0, 0, 0}, 1, 5, 1), false, 0, false, 0, false); err == nil {
		t.Fatal("bad mask shape should error")
	}
}
func TestSDPAFD(t *testing.T) {
	q := fdLeafT([]float64{0.3, -0.4, 0.7, 1.1}, 1, 2, 2)
	k := fdLeafT([]float64{0.5, 1, 1.5, 2.5}, 1, 2, 2)
	v := fdLeafT([]float64{2, 0, 1, 3}, 1, 2, 2)
	runFDAll(t, "sdpa FD", []*Tensor[float64]{q, k, v}, func(ls []*Tensor[float64]) (*Tensor[float64], error) {
		return ScaledDotProductAttention(ls[0], ls[1], ls[2], nil, false, 0, false, 0.5, false)
	})
	// causal 链 FD（新叶 — 免 grad 累积串扰）。
	qc := fdLeafT([]float64{0.3, -0.4, 0.7, 1.1}, 1, 2, 2)
	kc := fdLeafT([]float64{0.5, 1, 1.5, 2.5}, 1, 2, 2)
	vc := fdLeafT([]float64{2, 0, 1, 3}, 1, 2, 2)
	runFDAll(t, "sdpa causal FD", []*Tensor[float64]{qc, kc, vc}, func(ls []*Tensor[float64]) (*Tensor[float64], error) {
		return ScaledDotProductAttention(ls[0], ls[1], ls[2], nil, false, 0, true, 0, false)
	})
}
func TestSDPADropoutTrain(t *testing.T) {
	Seed(42)
	q := f32T([]float64{1, 2, 3, 4}, 1, 2, 2)
	k := f32T([]float64{0.5, 1, 1.5, 2.5}, 1, 2, 2)
	v := f32T([]float64{2, 0, 1, 3}, 1, 2, 2)
	sawDrop := false
	sawScale := false
	for range 20 {
		out, err := ScaledDotProductAttention(q, k, v, nil, false, 0.5, false, 0, true)
		if err != nil {
			t.Fatalf("forward: %v", err)
		}
		for _, x := range out.Data() {
			if x == 0 {
				sawDrop = true
			}
			if x > 2.2 { // 幸存位被 2× 放大后过 v 上界
				sawScale = true
			}
		}
	}
	if !sawDrop || !sawScale {
		t.Fatalf("train dropout should zero/scale some outputs (drop=%v scale=%v)", sawDrop, sawScale)
	}
}
