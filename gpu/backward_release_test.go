package gpu

import (
	"math/rand"
	"testing"

	"github.com/aixfoundry/gotorch"
)

// 显式梯度缓冲归还（引擎池化）的回归钉：
// ①同图二次 Backward（retain_graph 语义）数值一致；
// ②多分支汇聚（同一缓冲被两个分支共享别名）不双重释放；
// ③驻留链 loss→算子→Backward 数值对拍宿主路径。
func TestBackwardResidentBufferRelease(t *testing.T) {
	requireGPU(t)
	rng := rand.New(rand.NewSource(31))
	xs := randnF32(rng, 2*4*8*8)

	// ①同图二次 Backward：两次 loss 一致（引擎显式归还后图可重跑）
	xt, err := gotorch.New(append([]float32(nil), xs...), 2, 4, 8, 8)
	if err != nil {
		t.Fatal(err)
	}
	xr, err := Resident(xt)
	if err != nil {
		t.Fatal(err)
	}
	if err := xr.SetRequiresGrad(true); err != nil {
		t.Fatal(err)
	}
	y1, err := xr.Mul(xr)
	if err != nil {
		t.Fatal(err)
	}
	l1, err := y1.Sum()
	if err != nil {
		t.Fatal(err)
	}
	if err := l1.Backward(nil); err != nil {
		t.Fatal(err)
	}
	g1, err := Fetch(xr.Grad())
	if err != nil {
		t.Fatal(err)
	}
	// 二次 Backward（retain_graph：图未被销毁）
	if err := l1.Backward(nil); err != nil {
		t.Fatalf("second backward: %v", err)
	}
	g2, err := Fetch(xr.Grad())
	if err != nil {
		t.Fatal(err)
	}
	for i := range g1.Impl.Data {
		// leaf .Grad 跨 Backward 累积（torch 累加语义）：第二次 = 第一次×2
		want := g1.Impl.Data[i] * 2
		d := g2.Impl.Data[i] - want
		if d < -2e-5 || d > 2e-5 {
			t.Fatalf("retain_graph accumulation at %d: %v want %v", i, g2.Impl.Data[i], want)
		}
	}

	// ②多分支汇聚：y = a+a（同一张量两次入 Add）——别名缓冲去重
	xt2, err := gotorch.New([]float32{1, 2, 3, 4}, 2, 2)
	if err != nil {
		t.Fatal(err)
	}
	x2r, err := Resident(xt2)
	if err != nil {
		t.Fatal(err)
	}
	if err := x2r.SetRequiresGrad(true); err != nil {
		t.Fatal(err)
	}
	a, err := x2r.Mul(x2r)
	if err != nil {
		t.Fatal(err)
	}
	y2, err := a.Add(a) // a 两次入 Add：inGrads 两个槽共享同一 grad 缓冲
	if err != nil {
		t.Fatal(err)
	}
	l2, err := y2.Sum()
	if err != nil {
		t.Fatal(err)
	}
	if err := l2.Backward(nil); err != nil {
		t.Fatalf("multi-branch backward: %v", err)
	}
	g3, err := Fetch(x2r.Grad())
	if err != nil {
		t.Fatal(err)
	}
	// d/da = 2，dx = 2·2·x = 4x
	want := []float32{4, 8, 12, 16}
	for i := range want {
		if g3.Impl.Data[i] != want[i] {
			t.Fatalf("multi-branch dx[%d]=%v want %v", i, g3.Impl.Data[i], want[i])
		}
	}

	// ③驻留 vs 宿主对拍（2e-5）
	xt3, err := gotorch.New(append([]float32(nil), xs...), 2, 4, 8, 8)
	if err != nil {
		t.Fatal(err)
	}
	if err := xt3.SetRequiresGrad(true); err != nil {
		t.Fatal(err)
	}
	y3, err := xt3.Mul(xt3)
	if err != nil {
		t.Fatal(err)
	}
	sum3, err := y3.Sum()
	if err != nil {
		t.Fatal(err)
	}
	if err := sum3.Backward(nil); err != nil {
		t.Fatal(err)
	}
	host := xt3.Grad()
	d := host.Impl.Data[0] - g1.Impl.Data[0]
	if d < -2e-5 || d > 2e-5 {
		t.Fatalf("host-vs-dev [0] %v vs %v", host.Impl.Data[0], g1.Impl.Data[0])
	}
}
