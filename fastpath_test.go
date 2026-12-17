package gotorch

import (
	"math"
	"testing"
)

// fastpath_test.go: fused AddRelu 协商试点的位级对拍与拒绝条件钉值
// （fastpath.go 契约条文 4/2 的测试面）。

// TestAddReluTiersBitwise 对拍 fused 档（addReluTry，simd 构建走内核 /
// nosimd 构建恒拒绝）与复合回退档（Add+Relu）：同输入逐位相同，含
// -0/+0 规范化、NaN 直通、±inf 的特殊通道（条文 4 位级一致红线）。
func TestAddReluTiersBitwise(t *testing.T) {
	// 覆盖向量宽度的倍数与尾部：8/16/32/40（512-bit 宽 vl=16），含跨 lane
	// 边界的 inf/NaN/-0 摆放。
	special := []float64{
		math.Float64frombits(0x8000000000000000), // -0 → +0
		0,                                        // +0
		-3.5,                                     // 负数 → +0
		2.25,                                     // 正数原样
		math.Float64frombits(0x7ff2222222222222), // quiet NaN 直通
		math.Inf(1),                              // +inf + inf = +inf
		math.Inf(-1),                             // -inf + inf = NaN 直通
		math.Float64frombits(1),                  // 最小 denormal
	}
	for _, n := range []int{1, 7, 16, 32, 40} {
		a, b := make([]float64, n), make([]float64, n)
		for i := range n {
			a[i] = special[i%len(special)]
			b[i] = special[(i*3+1)%len(special)]
		}
		at, _ := New(a, n)
		bt, _ := New(b, n)

		// 复合回退档（先行计算：fused 档若行为不当会直接暴露差异）。
		comp, err := AddRelu(at, bt)
		if err != nil {
			t.Fatal(err)
		}
		compData := comp.Data()

		// fused 档直接内核级对拍：dst[i] = max(a[i]+b[i], 0)。simd 构建
		// 恒接受并逐位对拍；nosimd 构建无 fused 内核（恒拒绝），对拍退化为
		// 契约条文 2 的「拒绝不写 dst」检查。
		dst := make([]float64, n)
		for i := range n {
			dst[i] = math.NaN() // 哨兵：拒绝/漏写立即暴露
		}
		if ok := addReluFastRange(dst, a, b, 0, n); ok {
			for i := range n {
				if math.Float64bits(dst[i]) != math.Float64bits(compData[i]) {
					t.Fatalf("n=%d [%d]: fused %016x vs composite %016x (a=%016x b=%016x)",
						n, i, math.Float64bits(dst[i]), math.Float64bits(compData[i]),
						math.Float64bits(a[i]), math.Float64bits(b[i]))
				}
			}
		} else {
			for i := range n {
				if !math.IsNaN(dst[i]) {
					t.Fatalf("n=%d: declined call wrote dst[%d] (契约条文 2)", n, i)
				}
			}
			t.Log("nosimd build: fused tier declined, composite-only")
		}

		// -0 规范化钉值：simd 构建上 relu(-0 + 0) 必须是 +0（fnRelu 语义；
		// nosimd 构建内核拒绝，哨兵仍是 NaN）。
		if ok := addReluFastRange([]float64{math.NaN()}, a[:1], b[:1], 0, 1); ok {
			if a[0] == math.Float64frombits(0x8000000000000000) && b[0] == 0 {
				if got := dst[0]; got != 0 || math.Float64bits(got) != 0 {
					t.Fatalf("n=%d: relu(-0) must canonicalize to +0, got %016x", n, math.Float64bits(got))
				}
			}
		}
	}
}

// TestAddReluFused32Bitwise 同上但 float32（独立内核通道）.
func TestAddReluFused32Bitwise(t *testing.T) {
	n := 40
	a, b := make([]float32, n), make([]float32, n)
	for i := range n {
		a[i] = float32(i%7) - 3
		b[i] = float32(i%5) - 2
	}
	a[3] = math.Float32frombits(0x80000000) // -0
	a[17] = math.Float32frombits(0x7fc11111)
	dst := make([]float32, n)
	for i := range dst {
		dst[i] = float32(math.NaN()) // 哨兵：拒绝/漏写立即暴露
	}
	if ok := addReluFastRange(dst, a, b, 0, n); !ok {
		t.Log("nosimd build: fused tier declined, composite-only")
	} else {
		at, _ := New(a, n)
		bt, _ := New(b, n)
		comp, err := AddRelu(at, bt)
		if err != nil {
			t.Fatal(err)
		}
		for i, want := range comp.Data() {
			if math.Float32bits(dst[i]) != math.Float32bits(want) {
				t.Fatalf("[%d]: fused %08x vs composite %08x", i, math.Float32bits(dst[i]), math.Float32bits(want))
			}
		}
	}
}

// TestAddReluDeclinePins 拒绝条件钉值（条文 2：拒绝必须零副作用——dst 不被
// 部分写入；条文 5：拒绝后复合档接管）。simd 构建：广播形状、非连续输入
// 走复合档；nosimd 构建：一切输入都拒绝。
func TestAddReluDeclinePins(t *testing.T) {
	// 广播形状：fused 档拒（binPrepare 拒广播），复合档接管且结果正确。
	a, _ := New([]float64{1, -2, 3, -4}, 2, 2)
	b, _ := New([]float64{10}, 1)
	y, err := AddRelu(a, b)
	if err != nil {
		t.Fatal(err)
	}
	moreCheck(t, "addrelu_bcast", y.Data(), []float64{11, 8, 13, 6}, 0)

	// 非连续输入：拒（Contig=false）。
	at, _ := a.T()
	if _, ok := addReluTry(at, a); ok {
		t.Fatal("transposed input must decline the fused tier")
	}

	// 内核级区间拒绝与零副作用：nosimd 构建下任何区间调用都不得写 dst。
	got := []float64{42, 42, 42, 42}
	if ok := addReluFastRange(got, []float64{1, 1, 1, 1}, []float64{2, 2, 2, 2}, 0, 4); ok {
		t.Log("simd build: full kernel accepted (expected there)")
	} else if got[0] != 42 {
		t.Fatal("declined call must not write dst (契约条文 2)")
	}

	// 空区间：完整空写（true）或整体拒绝，但绝不写。
	empty := []float64{}
	_ = addReluFastRange(empty, empty, empty, 0, 0)
}

// TestAddReluAutogradSurfaces 可观察面钉值（条文 7）：requires-grad 输入必
// 落复合档（出 "Add"/"Relu" 图节点），反向数值与 FD 由既有 TestAddRelu 覆
// 盖；plain 门内 fused 档无图。此处钉：门判定本身。
func TestAddReluAutogradSurfaces(t *testing.T) {
	x, _ := Ones[float64](2)
	if err := x.SetRequiresGrad(true); err != nil {
		t.Fatal(err)
	}
	b, _ := Ones[float64](2)
	y, err := AddRelu(x, b)
	if err != nil {
		t.Fatal(err)
	}
	if y.Impl.GradFn == nil || y.Impl.GradFn.Name != "Relu" {
		t.Fatalf("tracked input must take the composite tier, got gradFn %v", y.Impl.GradFn)
	}
	g, err := Ones[float64](2)
	if err != nil {
		t.Fatal(err)
	}
	if err := y.Backward(g); err != nil {
		t.Fatal(err)
	}
	if x.Impl.Grad == nil {
		t.Fatal("composite tier must propagate gradient")
	}
	for i, gv := range x.Impl.Grad.Data() {
		if gv != 1 {
			t.Errorf("grad[%d] = %v, want 1 (relu' = 1 above 0)", i, gv)
		}
	}

	// plain 门：无 requires-grad 时 fused 档接管（无图）。
	p, _ := Ones[float64](4)
	q, _ := Ones[float64](4)
	yp, err := AddRelu(p, q)
	if err != nil {
		t.Fatal(err)
	}
	if yp.Impl.GradFn != nil {
		t.Fatalf("plain tier must be graph-free, got %v", yp.Impl.GradFn.Name)
	}
	for i, v := range yp.Data() {
		if v != 2 {
			t.Errorf("plain[%d] = %v, want 2", i, v)
		}
	}
}
