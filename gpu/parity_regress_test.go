package gpu

// parity_regress_test.go：parity sweep 拦下的 GPU 驻留缺陷回归钉。
// TestReluOffsetView：驻留 offset 视图（narrow batch 段，Contig=true 但
// Offset>0）进 Relu——gpu.Relu 曾裸读 Dev.Ptr() 物理区拿错整段（640²
// fetchHostImpl 同族缺陷，parity sweep unary narrow_b 拦下），修为 forward
// 与 backward 掩码统一走 stage 物化。

import (
	"math"
	"testing"

	"github.com/aixfoundry/gotorch"
)

func TestReluOffsetView(t *testing.T) {
	requireGPU(t)
	base, err := gotorch.Randn[float32](5, 8, 64, 64)
	if err != nil {
		t.Fatal(err)
	}
	host := base.Data()
	br, err := Resident(base)
	if err != nil {
		t.Fatal(err)
	}
	sub, err := br.Narrow(0, 1, 4)
	if err != nil {
		t.Fatal(err)
	}
	if sub.Impl.Offset == 0 || !sub.Impl.Contig {
		t.Fatalf("narrow(0,1,4) should be an offset contig view, off=%d contig=%v", sub.Impl.Offset, sub.Impl.Contig)
	}
	out, err := sub.Relu()
	if err != nil {
		t.Fatal(err)
	}
	h, err := Fetch(out)
	if err != nil {
		t.Fatal(err)
	}
	want := host[8*64*64 : 12*64*64]
	bad := 0
	for i := range want {
		var r float32
		if want[i] > 0 {
			r = want[i]
		}
		if h.Impl.Data[i] != r {
			bad++
		}
	}
	if bad != 0 {
		t.Fatalf("relu on resident offset view: %d/%d mismatches (first got=%v want=%v)",
			bad, len(want), h.Impl.Data[0], func() float32 {
				if want[0] > 0 {
					return want[0]
				}
				return 0
			}())
	}
}

// TestResidentGradCPUFold：驻留算子梯度回传 CPU 广播反向（Expand）——
// sumToShape 曾对驻留 g 裸 IterSeq 读空 Data panic（混合图 parity sweep
// unary expand 钉）；修为 round-trip D2H 后走宿主折算。
func TestResidentGradCPUFold(t *testing.T) {
	requireGPU(t)
	base, err := gotorch.Randn[float32](4, 1, 8, 8)
	if err != nil {
		t.Fatal(err)
	}
	br, err := Resident(base)
	if err != nil {
		t.Fatal(err)
	}
	if err := br.SetRequiresGrad(true); err != nil {
		t.Fatal(err)
	}
	exp, err := br.Expand(4, 3, 8, 8)
	if err != nil {
		t.Fatal(err)
	}
	// 驻留激活链产驻留梯度 → Expand（CPU 节点）消费
	act, err := Relu(exp)
	if err != nil {
		t.Fatal(err)
	}
	seed, err := gotorch.Ones[float32](act.Shape()...)
	if err != nil {
		t.Fatal(err)
	}
	sr, err := Resident(seed)
	if err != nil {
		t.Fatal(err)
	}
	if err := act.Backward(sr); err != nil {
		t.Fatal(err)
	}
	g := br.Grad()
	if g == nil {
		t.Fatal("expand grad missing")
	}
	gh, err := Fetch(g)
	if err != nil {
		t.Fatal(err)
	}
	// 梯度 = 每广播份 relu 掩码之和 = 3·(x>0)
	nbad := 0
	for i, v := range gh.Impl.Data {
		var want float32
		if base.Impl.Data[i] > 0 {
			want = 3
		}
		if v != want {
			nbad++
		}
	}
	if nbad != 0 {
		t.Fatalf("expand grad through resident chain: %d/%d mismatches", nbad, gh.Impl.Numel)
	}
}

// TestSoftmaxMidDimResidentGrad：驻留中间维 softmax/log_softmax 可微往返
// ——裸 FetchToHost 往返丢图（parity sweep softmax dim0 断链钉），修为
// Custom 节点 forward/backward 双向宿主往返。
func TestSoftmaxMidDimResidentGrad(t *testing.T) {
	requireGPU(t)
	for _, logMode := range []bool{false, true} {
		base, err := gotorch.Randn[float32](2, 8, 16, 16)
		if err != nil {
			t.Fatal(err)
		}
		br, err := Resident(base)
		if err != nil {
			t.Fatal(err)
		}
		if err := br.SetRequiresGrad(true); err != nil {
			t.Fatal(err)
		}
		var out *gotorch.Tensor[float32]
		if logMode {
			out, err = br.LogSoftmax(0)
		} else {
			out, err = br.Softmax(0)
		}
		if err != nil {
			t.Fatal(err)
		}
		if out.Impl.GradFn == nil {
			t.Fatalf("logMode=%v: round-trip lost the graph", logMode)
		}
		seed, _ := gotorch.Ones[float32](out.Shape()...)
		sr, err := Resident(seed)
		if err != nil {
			t.Fatal(err)
		}
		if err := out.Backward(sr); err != nil {
			t.Fatal(err)
		}
		gh, err := Fetch(br.Grad())
		if err != nil {
			t.Fatal(err)
		}
		if !logMode {
			// softmax dΣout/dx 每列 = 0（Σp=1）；seed=ones 时 dx_i =
			// p_i(1−Σp_k)，解析 0、数值 ~1e-8 噪声（Σp 舍入）。
			nbad := 0
			for _, v := range gh.Impl.Data {
				abs := v
				if abs < 0 {
					abs = -abs
				}
				if abs > 1e-5 {
					nbad++
				}
			}
			if nbad != 0 {
				t.Fatalf("logMode=%v: %d/%d grads beyond 1e-5 noise floor", logMode, nbad, gh.Impl.Numel)
			}
			continue
		}
		// log_softmax 语义下 dx 解析非零：dx_j = g_j − p_j·Σg（torch
		// _log_softmax_backward_data），seed=ones 时 = 1 − dn·p_j（曾误套
		// softmax 的解析零断言）。对拍宿主 f64 重算的解析期望（容差显式
		// 1e-4：out 为 f32，exp 放大 ~2 ulp；非噪声阈）。
		bh := base.Data()
		const dn, inner = 2, 8 * 16 * 16
		const tol = 1e-4
		nbad := 0
		for i := range inner {
			mx := bh[i]
			for j := 1; j < dn; j++ {
				mx = max(mx, bh[j*inner+i])
			}
			var sum float64
			for j := range dn {
				sum += math.Exp(float64(bh[j*inner+i]) - float64(mx))
			}
			logZ := float64(mx) + math.Log(sum)
			for j := range dn {
				want := 1 - dn*math.Exp(float64(bh[j*inner+i])-logZ)
				if d := float64(gh.Impl.Data[j*inner+i]) - want; d < -tol || d > tol {
					nbad++
				}
			}
		}
		if nbad != 0 {
			t.Fatalf("logMode=%v: %d/%d grads beyond %g of analytic 1−dn·p", logMode, nbad, gh.Impl.Numel, tol)
		}
	}
}
