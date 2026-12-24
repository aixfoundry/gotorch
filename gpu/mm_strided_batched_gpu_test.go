package gpu

import (
	"math"
	"math/rand"
	"testing"

	"github.com/aixfoundry/gotorch"
)

// TestMMStridedBatchedGPUVsCPU cublasGemmStridedBatched 快路径回归：
// 双侧批量的同秩批量 MM（[B,m,k]·[B,k,n] 三形态），strided 单 launch，
// 数值与宿主一致 + 含转置视图与反向链。
func TestMMStridedBatchedGPUVsCPU(t *testing.T) {
	requireGPU(t)
	rng := rand.New(rand.NewSource(131))
	cases := []struct {
		name           string
		b, m, k, n     int
		transA, transB bool
	}{
		// 注意力 batch=16 形态（QKᵀ 类）：[B,N,h]·[B,h,N]
		{"qk16", 16, 20, 16, 20, false, true},
		// AV 类：[B,N,N]·[B,N,h]
		{"av16", 16, 20, 20, 16, false, false},
		{"plain8", 8, 6, 10, 7, false, false},
		{"transA", 4, 6, 10, 7, true, false},
		{"transB", 4, 6, 10, 7, false, true},
		{"bothT", 4, 6, 10, 7, true, true},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			// transA：物理 [b,k,m] 转置视图 → 逻辑 [b,m,k]；transB 同理 [b,n,k]。
			ah := randnF32(rng, tc.b*tc.k*tc.m)
			bh := randnF32(rng, tc.b*tc.n*tc.k)
			run := func(device bool) []float32 {
				var a, b *gotorch.Tensor[float32]
				var err error
				if tc.transA {
					if a, err = gotorch.New(append([]float32(nil), ah...), tc.b, tc.k, tc.m); err != nil {
						t.Fatal(err)
					}
				} else {
					if a, err = gotorch.New(append([]float32(nil), ah...), tc.b, tc.m, tc.k); err != nil {
						t.Fatal(err)
					}
				}
				if tc.transB {
					if b, err = gotorch.New(append([]float32(nil), bh...), tc.b, tc.n, tc.k); err != nil {
						t.Fatal(err)
					}
				} else {
					if b, err = gotorch.New(append([]float32(nil), bh...), tc.b, tc.k, tc.n); err != nil {
						t.Fatal(err)
					}
				}
				if device {
					if a, err = Resident(a); err != nil {
						t.Fatal(err)
					}
					if b, err = Resident(b); err != nil {
						t.Fatal(err)
					}
				}
				if tc.transA {
					if a, err = a.Transpose(1, 2); err != nil {
						t.Fatal(err)
					}
				}
				if tc.transB {
					if b, err = b.Transpose(1, 2); err != nil {
						t.Fatal(err)
					}
				}
				o, err := gotorch.MatMul(a, b)
				if err != nil {
					t.Fatal(err)
				}
				f, err := Fetch(o.Contiguous())
				if err != nil {
					t.Fatalf("ASYNC: %v", err)
				}
				return f.Impl.Data
			}
			want, got := run(false), run(true)
			for i := range want {
				if math.Abs(float64(want[i]-got[i])) > 1e-4*math.Max(1, math.Abs(float64(want[i]))) {
					t.Fatalf("out[%d]: gpu %v vs cpu %v", i, got[i], want[i])
				}
			}
		})
	}
}

// TestMMStridedBatchedGradChain strided-batch 前向 + 驻留梯度反向链
// （ga/gb 与宿主对拍——gb 仍走逐批/累加路径，语义保持）。
func TestMMStridedBatchedGradChain(t *testing.T) {
	requireGPU(t)
	rng := rand.New(rand.NewSource(137))
	const b, m, k, n = 8, 5, 6, 4
	ah := randnF32(rng, b*m*k)
	bh := randnF32(rng, b*k*n)
	run := func(device bool) (ga, gb []float32) {
		a, _ := gotorch.New(append([]float32(nil), ah...), b, m, k)
		bb, _ := gotorch.New(append([]float32(nil), bh...), b, k, n)
		if device {
			ar, err := Resident(a)
			if err != nil {
				t.Fatal(err)
			}
			a = ar
			br, err := Resident(bb)
			if err != nil {
				t.Fatal(err)
			}
			bb = br
		}
		if err := a.SetRequiresGrad(true); err != nil {
			t.Fatal(err)
		}
		if err := bb.SetRequiresGrad(true); err != nil {
			t.Fatal(err)
		}
		o, err := gotorch.MatMul(a, bb)
		if err != nil {
			t.Fatal(err)
		}
		var seed *gotorch.Tensor[float32]
		if device {
			s, err := gotorch.Ones[float32](o.Shape()...)
			if err != nil {
				t.Fatal(err)
			}
			seed, err = Resident(s)
			if err != nil {
				t.Fatal(err)
			}
		} else {
			seed, _ = gotorch.Ones[float32](o.Shape()...)
		}
		if err := o.Backward(seed); err != nil {
			t.Fatal(err)
		}
		gaT, gbT := a.Grad(), bb.Grad()
		if gaT == nil || gbT == nil {
			t.Fatal("missing grads")
		}
		return fetchLocal(t, gaT), fetchLocal(t, gbT)
	}
	ca, cb := run(false)
	ga, gb := run(true)
	t.Logf("len cpu ga=%d gb=%d gpu ga=%d gb=%d", len(ca), len(cb), len(ga), len(gb))
	if len(ca) != len(ga) || len(cb) != len(gb) {
		t.Fatalf("grad length mismatch: ga %d/%d gb %d/%d", len(ca), len(ga), len(cb), len(gb))
	}
	for i := range ca {
		if math.Abs(float64(ca[i]-ga[i])) > 1e-4 {
			t.Fatalf("ga[%d]: gpu %v vs cpu %v", i, ga[i], ca[i])
		}
	}
	for i := range cb {
		if math.Abs(float64(cb[i]-gb[i])) > 1e-4 {
			t.Fatalf("gb[%d]: gpu %v vs cpu %v", i, gb[i], cb[i])
		}
	}
}
