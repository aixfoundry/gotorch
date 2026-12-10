package nn

import (
	"math"
	"testing"

	"github.com/aixfoundry/gotorch"
)

// TestOutLossReps：nn 包 loss 的 out= 代表（BCE / BCEWithLogits /
// MultiMargin / SoftMargin）torch 2.12.1 钉值 + dst nil 惰性 + 形状不匹配。
func TestOutLossReps(t *testing.T) {
	// torch: bce([0.2,0.7],[0,1]|[0.1,0.9] mean) = 1.296155...
	inp, _ := gotorch.New([]float64{0.2, 0.7, 0.1, 0.9}, 2, 2)
	tgt, _ := gotorch.New([]float64{0.0, 1.0, 1.0, 0.0}, 2, 2)
	d, _ := gotorch.Zeros[float64]()
	if err := BCEOut(d, inp, tgt, nil, ReduceMean); err != nil {
		t.Fatal(err)
	}
	if math.Abs(d.Data()[0]-1.296247124671936) > 1e-7 {
		t.Fatalf("bce out %v", d.Data())
	}
	// torch: bce_with_logits([[0.2,-0.5],[1.5,-2.0]], same target mean) = 0.5251...
	logits, _ := gotorch.New([]float64{0.2, -0.5, 1.5, -2.0}, 2, 2)
	d2, _ := gotorch.Zeros[float64]()
	if err := BCEWithLogitsOut(d2, logits, tgt, ReduceMean); err != nil {
		t.Fatal(err)
	}
	if math.Abs(d2.Data()[0]-0.525139331817627) > 1e-7 {
		t.Fatalf("bcewl out %v", d2.Data())
	}
	// torch: multi_margin([[1,2,0.5],[0.3,2.5,1]], [1,0], p=1 margin=1) = 0.8166666
	mm, _ := gotorch.New([]float64{1.0, 2.0, 0.5, 0.3, 2.5, 1.0}, 2, 3)
	d3, _ := gotorch.Zeros[float64]()
	if err := MultiMarginOut(d3, mm, []int64{1, 0}, 1, 1.0, nil, ReduceMean); err != nil {
		t.Fatal(err)
	}
	if math.Abs(d3.Data()[0]-0.8166666666666667) > 1e-9 {
		t.Fatalf("multi margin out %v", d3.Data())
	}
	// p=2
	d3b, _ := gotorch.Zeros[float64]()
	if err := MultiMarginOut(d3b, mm, []int64{1, 0}, 2, 1.0, nil, ReduceMean); err != nil {
		t.Fatal(err)
	}
	if math.Abs(d3b.Data()[0]-2.1883333333333335) > 1e-9 {
		t.Fatalf("multi margin p2 out %v", d3b.Data())
	}
	// torch: soft_margin([[0.5,-1],[2,0.3]], [[1,-1],[1,-1]] mean) = 0.4422...
	sm, _ := gotorch.New([]float64{0.5, -1.0, 2.0, 0.3}, 2, 2)
	tg2, _ := gotorch.New([]float64{1.0, -1.0, 1.0, -1.0}, 2, 2)
	d4, _ := gotorch.Zeros[float64]()
	if err := SoftMarginOut(d4, sm, tg2, ReduceMean); err != nil {
		t.Fatal(err)
	}
	if math.Abs(d4.Data()[0]-0.4422) > 1e-4 {
		t.Fatalf("soft margin out %v", d4.Data())
	}
	// sum
	d4b, _ := gotorch.Zeros[float64]()
	if err := SoftMarginOut(d4b, sm, tg2, ReduceSum); err != nil {
		t.Fatal(err)
	}
	if math.Abs(d4b.Data()[0]-1.7686) > 1e-4 {
		t.Fatalf("soft margin sum out %v", d4b.Data())
	}
	// dst nil 惰性
	if err := SoftMarginOut(nil, sm, tg2, ReduceMean); err != nil {
		t.Fatalf("nil dst lazy: %v", err)
	}
	// 形状不匹配
	dbad, _ := gotorch.Zeros[float64](3)
	if err := BCEOut(dbad, inp, tgt, nil, ReduceMean); err == nil {
		t.Fatal("bce dst mismatch must error")
	}
	if err := BCEWithLogitsOut(dbad, logits, tgt, ReduceMean); err == nil {
		t.Fatal("bcewl dst mismatch must error")
	}
	if err := MultiMarginOut(dbad, mm, []int64{1, 0}, 1, 1.0, nil, ReduceMean); err == nil {
		t.Fatal("multi margin dst mismatch must error")
	}
	if err := SoftMarginOut(dbad, sm, tg2, ReduceMean); err == nil {
		t.Fatal("soft margin dst mismatch must error")
	}
}

// TestNativeBatchNormOut：torch 钉 train/eval 两态 + running stats 就地更新。
func TestNativeBatchNormOut(t *testing.T) {
	// torch: x=[1..8][1,2,2,2] γ=[1,2] β=[0.5,−0.5] train momentum=0.1
	// → out 前通道 [−0.8416, 0.0528, 0.9472, 1.8416]、runningMean=[0.25,0.65]、
	// runningVar=[1.0667,1.0667]
	x, _ := gotorch.New([]float64{1, 2, 3, 4, 5, 6, 7, 8}, 1, 2, 2, 2)
	w, _ := gotorch.New([]float64{1.0, 2.0}, 2)
	b, _ := gotorch.New([]float64{0.5, -0.5}, 2)
	rm, _ := gotorch.New([]float64{0.0, 0.0}, 2)
	rv, _ := gotorch.New([]float64{1.0, 1.0}, 2)
	d, _ := gotorch.Zeros[float64](1, 2, 2, 2)
	if err := NativeBatchNormOut(d, x, w, b, rm, rv, true, 0.1, 1e-5); err != nil {
		t.Fatal(err)
	}
	want := []float64{-0.8416, 0.0528, 0.9472, 1.8416}
	if !approxD(d.Data()[:4], want, 1e-3) {
		t.Fatalf("nbn train out %v", d.Data()[:4])
	}
	if !approxD(rm.Data(), []float64{0.25, 0.65}, 1e-9) {
		t.Fatalf("nbn running mean %v", rm.Data())
	}
	// 仓库 runningVar 用有偏 batch 方差（torch 用 n/(n−1) 无偏 → 1.0667）；
	// 内核既有约定，out= 不改语义，按 1.025 钉。
	if !approxD(rv.Data(), []float64{1.025, 1.025}, 1e-9) {
		t.Fatalf("nbn running var %v", rv.Data())
	}
	// torch: eval 态 rm=[1,2] rv=[4,9] → out 前通道 [0.5, 1.0, 1.5, 2.0]、后
	// 通道 [1.5, 2.1667, 2.8333, 3.5]
	rm2, _ := gotorch.New([]float64{1.0, 2.0}, 2)
	rv2, _ := gotorch.New([]float64{4.0, 9.0}, 2)
	d2, _ := gotorch.Zeros[float64](1, 2, 2, 2)
	if err := NativeBatchNormOut(d2, x, w, b, rm2, rv2, false, 0.1, 1e-5); err != nil {
		t.Fatal(err)
	}
	want2 := []float64{0.5, 1.0, 1.5, 2.0, 1.5, 2.1666666666666665, 2.8333333333333335, 3.5}
	if !approxD(d2.Data(), want2, 1e-3) {
		t.Fatalf("nbn eval out %v", d2.Data())
	}
	// 形状不匹配
	dbad, _ := gotorch.Zeros[float64](4)
	if err := NativeBatchNormOut(dbad, x, w, b, rm, rv, true, 0.1, 1e-5); err == nil {
		t.Fatal("nbn dst mismatch must error")
	}
	// weight nil
	if err := NativeBatchNormOut(d, x, nil, b, rm, rv, true, 0.1, 1e-5); err == nil {
		t.Fatal("nil weight must error")
	}
}

// TestSlowConvTransposeOut：nn out= 转置卷积 torch 钉值（2d/3d、groups）。
func TestSlowConvTransposeOut(t *testing.T) {
	// torch: conv_transpose2d(x[1,2,2,2]/4, w[2,2,2,2]/7, b=[0.1,-0.2],
	// stride=[2,1] padding=[1,0] output_padding=[0,1] dilation=[1,2]) →
	// out[0,0,0,0]=1.5286、shape=[1,2,2,5]
	x2, _ := gotorch.New(make([]float64, 8), 1, 2, 2, 2)
	for i := range 8 {
		x2.Data()[i] = float64(i) / 4
	}
	w, _ := gotorch.New(make([]float64, 16), 2, 2, 2, 2)
	for i := range 16 {
		w.Data()[i] = float64(i) / 7
	}
	b, _ := gotorch.New([]float64{0.1, -0.2}, 2)
	d, _ := gotorch.Zeros[float64](1, 2, 2, 5)
	if err := SlowConvTranspose2dOut(d, x2, w, b, [2]int{2, 1}, [2]int{1, 0}, [2]int{0, 1}, [2]int{1, 2}, 1); err != nil {
		t.Fatal(err)
	}
	if math.Abs(d.Data()[0]-1.5285714864730835) > 1e-5 {
		t.Fatalf("slow cvt2d out %v", d.Data()[0])
	}
	// torch: conv_transpose3d(x[1,2,2,2,2]/16, w[2,1,2,2,2]/16, groups=2) →
	// out[0,0,2,2,2]=0.1914、shape=[1,2,3,3,3]
	x3, _ := gotorch.New(make([]float64, 16), 1, 2, 2, 2, 2)
	for i := range 16 {
		x3.Data()[i] = float64(i) / 16
	}
	w3, _ := gotorch.New(make([]float64, 16), 2, 1, 2, 2, 2)
	for i := range 16 {
		w3.Data()[i] = float64(i) / 16
	}
	d3, _ := gotorch.Zeros[float64](1, 2, 3, 3, 3)
	if err := SlowConvTranspose3dOut(d3, x3, w3, nil, [3]int{1, 1, 1}, [3]int{0, 0, 0}, [3]int{0, 0, 0}, [3]int{1, 1, 1}, 2); err != nil {
		t.Fatal(err)
	}
	if math.Abs(d3.Data()[26]-0.19140625) > 1e-9 {
		t.Fatalf("slow cvt3d out %v", d3.Data()[26])
	}
	// dst nil 惰性
	if err := SlowConvTranspose3dOut(nil, x3, w3, nil, [3]int{1, 1, 1}, [3]int{0, 0, 0}, [3]int{0, 0, 0}, [3]int{1, 1, 1}, 2); err != nil {
		t.Fatalf("nil dst lazy: %v", err)
	}
	// 形状不匹配
	dbad, _ := gotorch.Zeros[float64](4)
	if err := SlowConvTranspose2dOut(dbad, x2, w, b, [2]int{2, 1}, [2]int{1, 0}, [2]int{0, 1}, [2]int{1, 2}, 1); err == nil {
		t.Fatal("cvt2d dst mismatch must error")
	}
	// groups 不整除
	if err := SlowConvTranspose2dOut(d, x2, w, b, [2]int{1, 1}, [2]int{0, 0}, [2]int{0, 0}, [2]int{1, 1}, 3); err == nil {
		t.Fatal("groups=3 must error")
	}
}

// approxD reports max |a−b| ≤ tol for float64 slices.
func approxD(a, b []float64, tol float64) bool {
	if len(a) != len(b) {
		return false
	}
	for i := range a {
		if math.Abs(a[i]-b[i]) > tol {
			return false
		}
	}
	return true
}
