package gotorch

import (
	"fmt"
	"math"
	"math/big"
	"runtime"
	"sync"
	"sync/atomic"
	"testing"
)

// expRefHighPrec 用 big.Float 220 位精度计算 exp(x)（arg-reduce + Taylor），
// 返回最近邻 float64——实现无关的真值 oracle。
const expRefPrec = 220

var expLn2, expInvLn2 = func() (*big.Float, *big.Float) {
	ln2, _, _ := big.ParseFloat("0.693147180559945309417232121458176568075500134360255254120680", 10, expRefPrec, big.ToNearestEven)
	invLn2, _, _ := big.ParseFloat("1.442695040888963407359924681001892137426645954152985934135449", 10, expRefPrec, big.ToNearestEven)
	return ln2, invLn2
}()

// expScratch 一次 oracle 调用的 big.Float 工作区（Pool 复用；原实现每次
// 调用解析两遍 60 位常量并逐项分配，49 万点对拍下解析/分配即主开销）。
type expScratch struct {
	bx, kf, kBig, r, term, sum, den *big.Float
}

var expScratchPool = sync.Pool{New: func() any {
	mk := func() *big.Float { return new(big.Float).SetPrec(expRefPrec) }
	return &expScratch{mk(), mk(), mk(), mk(), mk(), mk(), mk()}
}}

func expRefHighPrec(x float64) float64 {
	const prec = expRefPrec
	sc := expScratchPool.Get().(*expScratch)
	defer expScratchPool.Put(sc)
	bx := sc.bx.SetFloat64(x)
	// k = round(x/ln2)
	kf := sc.kf.Mul(bx, expInvLn2)
	ki, _ := kf.Int64()
	k := int(ki)
	if kf.Sign() < 0 && sc.kBig.SetInt64(int64(k)).Cmp(kf) > 0 {
		k--
	}
	// r = x − k·ln2（|r| ≤ ln2/2）
	r := sc.r.Sub(bx, sc.den.Mul(sc.kBig.SetInt64(int64(k)), expLn2))
	// exp(r) = Σ rⁿ/n!，项指数跌破 -prec-2 即可终止
	term := sc.term.SetInt64(1)
	sum := sc.sum.SetInt64(1)
	for i := 1; i < 400; i++ {
		term.Mul(term, r)
		term.Quo(term, sc.den.SetInt64(int64(i)))
		sum.Add(sum, term)
		if term.MantExp(nil) < -prec-2 {
			break
		}
	}
	// sum ∈ [0.5,1.7)：先舍入到 f64 再精确 2^k 缩放（与 fdlibm 的
	// poly→Ldexp 结构一致）
	f64sum, _ := sum.Float64()
	return math.Ldexp(f64sum, k)
}

func TestExpF64Within1ULP(t *testing.T) {
	ulp := func(a, b float64) int {
		ia, ib := math.Float64bits(a), math.Float64bits(b)
		if ia > ib {
			ia, ib = ib, ia
		}
		return int(ib - ia)
	}
	check := func(x float64) error {
		got := expF64(x)
		if x < -745.2 { // 下溢区：fdlibm 直接回 0，真值对比语义退化
			return nil
		}
		if ref := expRefHighPrec(x); got != ref && ulp(got, ref) > 1 {
			return fmt.Errorf("expF64(%v) = %b, 真值 = %b（>1 ULP）", x, got, ref)
		}
		return nil
	}
	// 采样点先收集（循环序与原实现逐位一致），再多核并行对拍
	//（big.Float oracle 每点 ~50µs，单线程 22s → 32 核 ~1s）。
	var xs []float64
	// softmax 实际域：(−80,0] 稠密网格
	for x := -80.0; x <= 0.0; x += 1e-3 {
		xs = append(xs, x)
	}
	// 极端负域（下溢过渡带边界内）
	for x := -745.0; x < -80.0; x += 3.7 {
		xs = append(xs, x)
	}
	// 上溢过渡带
	for x := 700.0; x < 710.0; x += 1e-1 {
		xs = append(xs, x)
	}
	// 全指数域随机尾数采样（2047=Inf/NaN 类跳过）
	rng := uint64(12345)
	for e := range uint64(2046) {
		for range 200 {
			rng = rng*6364136223846793005 + 1442695040888963407
			x := math.Float64frombits(e<<52 | rng&(1<<52-1))
			if math.IsNaN(x) {
				continue
			}
			xs = append(xs, x)
		}
	}
	var idx atomic.Int64
	var wg sync.WaitGroup
	var mu sync.Mutex
	var firstErr error
	for range runtime.GOMAXPROCS(0) {
		wg.Add(1)
		go func() {
			defer wg.Done()
			for {
				i := int(idx.Add(1)) - 1
				if i >= len(xs) {
					return
				}
				if err := check(xs[i]); err != nil {
					mu.Lock()
					if firstErr == nil {
						firstErr = err
					}
					mu.Unlock()
					return
				}
			}
		}()
	}
	wg.Wait()
	if firstErr != nil {
		t.Fatal(firstErr)
	}
	// 特殊值：精确语义类必须逐位一致（±Overflow 边界的有限/Inf 差异归
	// ≤1 ULP oracle 管——实测 archExp 在边界误报 +Inf，expF64 正确）
	for _, x := range []float64{0, math.Inf(1), math.Inf(-1), math.NaN()} {
		if got, want := expF64(x), math.Exp(x); math.Float64bits(got) != math.Float64bits(want) {
			t.Fatalf("expF64(%v) 特殊值位型不一致: %b vs %b", x, got, want)
		}
	}
	if ulp(expF64(-1), expRefHighPrec(-1)) > 1 {
		t.Fatal("expF64(-1) 越界")
	}
}
