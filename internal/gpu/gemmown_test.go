package gpu

import (
	"math"
	"math/rand"
	"testing"

	"github.com/aixfoundry/gotorch/internal/gpu/ptx"
)

// TestGemmOwnPTXPresent 自有 GEMM PTX 资产在场（TestPTXAssetsPresent 同口径）。
func TestGemmOwnPTXPresent(t *testing.T) {
	b, err := ptx.Get(ptx.ModuleGemmOwn)
	if err != nil || len(b) == 0 {
		t.Fatalf("ptx module %q: %v", ptx.ModuleGemmOwn, err)
	}
}

// gemmRefHost 宿主参考：C(m,n) = α·opA(A)·opB(B) + β·C（row-major，
// op=trans 时 A 物理 (k,m)、B 物理 (n,k)，与 gemm() 归一化布局一致）。
func gemmRefHost(a, b, c []float32, m, n, k int32, transA, transB bool, alpha, beta float32) {
	for r := range m {
		for col := range n {
			var acc float32
			for t := range k {
				var av, bv float32
				if transA {
					av = a[int32(t)*m+r]
				} else {
					av = a[int32(r)*k+t]
				}
				if transB {
					bv = b[int32(col)*k+t]
				} else {
					bv = b[int32(t)*n+col]
				}
				acc += av * bv
			}
			c[int(r*n+col)] = alpha*acc + beta*c[int(r*n+col)]
		}
	}
}

// runGemmPair 同形状、同输入跑 cublas（Lt/legacy 归一化链）与自有内核
// 各一遍（独立缓冲），返回两侧 C。
func runGemmPair(t *testing.T, m, n, k int32, transA, transB bool, alpha, beta float32) (ltC, ownC []float32) {
	t.Helper()
	requireGPU(t)
	nC := int(m * n)
	rng := rand.New(rand.NewSource(7))
	// 物理布局长度：A (m,k)/!tA 或 (k,m)/tA；B (k,n)/!tB 或 (n,k)/tB
	ah := make([]float32, int(m*k))
	bh := make([]float32, int(n*k))
	ch := make([]float32, nC)
	for i := range ah {
		ah[i] = float32(rng.NormFloat64())
	}
	for i := range bh {
		bh[i] = float32(rng.NormFloat64())
	}
	for i := range ch {
		ch[i] = float32(rng.NormFloat64()) * 0.1
	}
	run := func(fn func(a, b, c DevicePtr) error) []float32 {
		ab, bb, cb := f32Buffer(t, ah), f32Buffer(t, bh), f32Buffer(t, ch)
		t.Cleanup(func() { _, _, _ = ab.Free(), bb.Free(), cb.Free() })
		if err := fn(ab.Ptr(), bb.Ptr(), cb.Ptr()); err != nil {
			t.Fatal(err)
		}
		if err := Sync(); err != nil {
			t.Fatal(err)
		}
		return readF32Buf(t, cb, nC)
	}
	ownC = run(func(a, b, c DevicePtr) error {
		return GemmOwnF32(a, b, c, m, n, k, transA, transB, ldaFor(transA, m, k), ldbFor(transB, n, k), alpha, beta)
	})
	ltC = run(func(a, b, c DevicePtr) error {
		// gemm() 公共入口（绑定 cublas handle + Lt 分派链一致性）
		if err := ensureCublas(); err != nil {
			return err
		}
		return gemm(cbSgemm, 4, a, b, c, m, n, k, transA, transB, float64(alpha), float64(beta))
	})
	return ltC, ownC
}

// ldaFor/ldbFor cublas 归一化物理行长（!trans=逻辑行长、trans=内维）。
func ldaFor(transA bool, m, k int32) int32 {
	if transA {
		return m
	}
	return k
}

func ldbFor(transB bool, n, k int32) int32 {
	if transB {
		return k
	}
	return n
}

func readF32Buf(t *testing.T, b *Buffer, n int) []float32 {
	t.Helper()
	return bytesF32(readBuf(t, b, n*4))
}

// TestGemmOwnParity 自有 f32 GEMM vs cublas（Lt/legacy 归一化同链）：
// 容差契约 rtol 2e-5·atol 1e-5（AGENTS 数值契约 CPU/跨后端对拍档）。
// 形状族覆盖：方阵 / 立项非法形状族（16,25600,144 tB、32,25600,48 tB）
// 及其镜像 / 转置双态 / β≠0 累加 / α 缩放。
func TestGemmOwnParity(t *testing.T) {
	requireGPU(t)
	cases := []struct {
		name           string
		m, n, k        int32
		transA, transB bool
		alpha, beta    float32
		tol            float64 // maxRel 契约（atol 并入分母下限 1e-6）
	}{
		{"square", 128, 128, 128, false, false, 1, 0, 2e-5},
		{"illegal-1", 16, 25600, 144, false, true, 1, 0, 2e-5}, // 立项非法形状族①
		{"illegal-2", 32, 25600, 48, false, true, 1, 0, 2e-5},  // 立项非法形状族②
		{"mirror-1", 64, 144, 25600, false, false, 1, 0, 2e-5}, // 族①镜像（k 大归约维）
		{"mirror-2", 64, 48, 25600, false, false, 1, 0, 2e-5},  // 族②镜像
		{"tA", 48, 64, 96, true, false, 1, 0, 2e-5},
		{"tA-tB", 48, 64, 96, true, true, 1, 0, 2e-5},
		{"beta-accum", 64, 96, 48, false, false, 1, 1, 2e-5},
		{"alpha-2", 64, 96, 48, false, false, 2, 0, 2e-5},
		{"tiny", 1, 1, 8, false, false, 1, 0, 2e-5},
	}
	for _, c := range cases {
		t.Run(c.name, func(t *testing.T) {
			ltC, ownC := runGemmPair(t, c.m, c.n, c.k, c.transA, c.transB, c.alpha, c.beta)
			// 契约：|d| ≤ rtol·|ref| + atol（rtol 2e-5·atol 1e-5，
			// AGENTS 数值契约 CPU/跨后端档；FMA 树 vs 顺序累加差异落在
			// atol 1e-5 内——相对口径对小值会虚高）
			worstD := 0.0
			for i := range ownC {
				d := math.Abs(float64(ownC[i]) - float64(ltC[i]))
				tol := c.tol*math.Abs(float64(ltC[i])) + 1e-5
				if v := d / tol; v > worstD {
					worstD = v
				}
				if d > tol {
					t.Fatalf("parity fail: |d|=%.3e @[%d] own=%v lt=%v (tol %.3e)",
						d, i, ownC[i], ltC[i], tol)
				}
			}
			t.Logf("worst |d|/tol %.3f", worstD)
		})
	}
}

// TestGemmOwnVsHostRef 自有内核 vs 宿主参照（rtol 2e-5·atol 1e-5 契约
// 显式写入；小形状验证 op/ld 语义，无 k 长累加噪声）。
func TestGemmOwnVsHostRef(t *testing.T) {
	requireGPU(t)
	m, n, k := int32(7), int32(5), int32(11)
	rng := rand.New(rand.NewSource(3))
	ah := make([]float32, m*k)
	bh := make([]float32, k*n)
	for i := range ah {
		ah[i] = float32(rng.NormFloat64())
	}
	for i := range bh {
		bh[i] = float32(rng.NormFloat64())
	}
	ref := make([]float32, m*n)
	gemmRefHost(ah, bh, ref, m, n, k, false, false, 1, 0)
	ab, bb, cb := f32Buffer(t, ah), f32Buffer(t, bh), f32Buffer(t, make([]float32, m*n))
	t.Cleanup(func() { _, _, _ = ab.Free(), bb.Free(), cb.Free() })
	if err := GemmOwnF32(ab.Ptr(), bb.Ptr(), cb.Ptr(), m, n, k, false, false, k, n, 1, 0); err != nil {
		t.Fatal(err)
	}
	if err := Sync(); err != nil {
		t.Fatal(err)
	}
	got := readF32Buf(t, cb, int(m*n))
	for i := range got {
		d := math.Abs(float64(got[i]) - float64(ref[i]))
		tol := 2e-5*math.Abs(float64(ref[i])) + 1e-5
		if d > tol {
			t.Fatalf("[%d]: got %v want %v (|d|=%v tol %v)", i, got[i], ref[i], d, tol)
		}
	}
}

// TestGemmOwnVsHostRefTransposed 转置双态语义（tA/tB 物理布局 + lda/ldb）。
func TestGemmOwnVsHostRefTransposed(t *testing.T) {
	requireGPU(t)
	m, n, k := int32(6), int32(9), int32(8)
	rng := rand.New(rand.NewSource(11))
	ah := make([]float32, k*m) // transA 物理 (k,m)
	bh := make([]float32, n*k) // transB 物理 (n,k)
	for i := range ah {
		ah[i] = float32(rng.NormFloat64())
	}
	for i := range bh {
		bh[i] = float32(rng.NormFloat64())
	}
	ref := make([]float32, m*n)
	gemmRefHost(ah, bh, ref, m, n, k, true, true, 1, 0)
	ab, bb, cb := f32Buffer(t, ah), f32Buffer(t, bh), f32Buffer(t, make([]float32, m*n))
	t.Cleanup(func() { _, _, _ = ab.Free(), bb.Free(), cb.Free() })
	if err := GemmOwnF32(ab.Ptr(), bb.Ptr(), cb.Ptr(), m, n, k, true, true, m, k, 1, 0); err != nil {
		t.Fatal(err)
	}
	if err := Sync(); err != nil {
		t.Fatal(err)
	}
	got := readF32Buf(t, cb, int(m*n))
	for i := range got {
		d := math.Abs(float64(got[i]) - float64(ref[i]))
		tol := 2e-5*math.Abs(float64(ref[i])) + 1e-5
		if d > tol {
			t.Fatalf("[%d]: got %v want %v (|d|=%v tol %v)", i, got[i], ref[i], d, tol)
		}
	}
}

// TestGemmOwnDispatchHook gemm() 分派：白名单形状 + 全量自有模式
// （SetOwnGemmAllForTest）均被自有内核接管；普通形状留在 Lt 路径。
func TestGemmOwnDispatchHook(t *testing.T) {
	if !gemmOwnDispatch(16, 25600, 144, false, true) {
		t.Fatal("whitelist shape (16,25600,144,false,true) not dispatched to own kernel")
	}
	if gemmOwnDispatch(64, 64, 64, false, false) {
		t.Fatal("plain square wrongly dispatched (must stay on Lt)")
	}
	SetOwnGemmAllForTest(true)
	defer SetOwnGemmAllForTest(false)
	if !gemmOwnDispatch(64, 64, 64, false, false) {
		t.Fatal("own-all mode must dispatch all shapes to own kernel")
	}
}

// TestGemmOwnLtFallback Lt 无解形状（启发式无 plan，负缓存）→ ownGemmRun
// 兜底钉：捕获窗内 legacy Sgemm 对此类形状 EXECUTION_FAILED
// （GraphCaptureParity Linear (2,6,512,tB) 实证）；自有 PTX launch 无
// cublas 内部行为，为窗内唯一可靠后备。gemm() 公共入口端到端对拍。
func TestGemmOwnLtFallback(t *testing.T) {
	requireGPU(t)
	if cublasLtAvailable() {
		// 形状先直探 Lt：确认无 plan（启发式无解）才构成本钉前提。
		// plan 有解则本钉退化为普通 parity（仍然有效）。
		_ = ensureCublasLt()
	}
	m, n, k := int32(2), int32(6), int32(512)
	rng := rand.New(rand.NewSource(13))
	ah := make([]float32, m*k)
	bh := make([]float32, n*k) // tB 物理 (n,k)
	ch := make([]float32, m*n)
	for i := range ah {
		ah[i] = float32(rng.NormFloat64())
	}
	for i := range bh {
		bh[i] = float32(rng.NormFloat64())
	}
	run := func(fn func(a, b, c DevicePtr) error) []float32 {
		ab, bb, cb := f32Buffer(t, ah), f32Buffer(t, bh), f32Buffer(t, ch)
		t.Cleanup(func() { _, _, _ = ab.Free(), bb.Free(), cb.Free() })
		if err := fn(ab.Ptr(), bb.Ptr(), cb.Ptr()); err != nil {
			t.Fatal(err)
		}
		if err := Sync(); err != nil {
			t.Fatal(err)
		}
		return readF32Buf(t, cb, int(m*n))
	}
	ref := run(func(a, b, c DevicePtr) error {
		return GemmOwnF32(a, b, c, m, n, k, false, true, k, k, 1, 0)
	})
	got := run(func(a, b, c DevicePtr) error {
		if err := ensureCublas(); err != nil {
			return err
		}
		return gemm(cbSgemm, 4, a, b, c, m, n, k, false, true, 1, 0)
	})
	for i := range ref {
		d := math.Abs(float64(got[i]) - float64(ref[i]))
		tol := 2e-5*math.Abs(float64(ref[i])) + 1e-5
		if d > tol {
			t.Fatalf("[%d]: %v vs own %v (tol %g)", i, got[i], ref[i], tol)
		}
	}
}
