package gotorch

import (
	"errors"
	"math"
	"strings"
	"testing"
)

// TestInplaceAlphaDropout：alpha_dropout_ 统计断言（torch 常数钉：
// p=0.25 → α′=−1.7580993408473766, scale=0.8672579238579332,
// shift=0.3811813960698242, drop 值=−1.1435441882094726；kept 值 =
// scale·x+shift）。eval 态恒等；p 出界报错；叶子 guard。
func TestInplaceAlphaDropout(t *testing.T) {
	// eval 恒等（torch F.alpha_dropout(training=False) 原样返回）。
	x := ipNew(t, []float64{-1, 0.5, 2, -3}, 4)
	orig := append([]float64(nil), x.Data()...)
	if r, err := x.AlphaDropoutInplace(0.25, false); err != nil || r != x {
		t.Fatalf("eval: %v", err)
	}
	ipWant(t, x.Data(), orig, 0, "eval identity")
	// train：值域 = {scale·x+shift} ∪ {drop}，且一次 draw 一元素。
	Seed(11)
	y := ipNew(t, []float64{-1, 0.5, 2, -3, 4, 0}, 6)
	if _, err := y.AlphaDropoutInplace(0.25, true); err != nil {
		t.Fatalf("train: %v", err)
	}
	scale, shift, drop := 0.8672579238579332, 0.3811813960698242, -1.1435441882094726
	wantKeep := map[float64]bool{}
	for _, v := range []float64{-1, 0.5, 2, -3, 4, 0} {
		wantKeep[scale*v+shift] = true
	}
	nDrop := 0
	for _, v := range y.Data() {
		if wantKeep[v] {
			continue
		}
		d := v - drop
		if d < -1e-12 || d > 1e-12 {
			t.Fatalf("alpha_dropout_ value %v not in kept/drop set", v)
		}
		nDrop++
	}
	if nDrop == 0 {
		t.Fatal("alpha_dropout_: no drops in 6 draws (p=0.25, seed 11)")
	}
	// p 校验。
	if _, err := x.AlphaDropoutInplace(1.5, true); err == nil {
		t.Fatal("p=1.5: want error")
	}
	if _, err := x.AlphaDropoutInplace(-0.1, true); err == nil {
		t.Fatal("p<0: want error")
	}
	// guard。
	leaf, _ := Ones[float64](2)
	if err := leaf.SetRequiresGrad(true); err != nil {
		t.Fatalf("SetRequiresGrad: %v", err)
	}
	if _, err := leaf.AlphaDropoutInplace(0.5, true); !errors.Is(err, ErrInplaceGrad) {
		t.Fatalf("guard: want ErrInplaceGrad, got %v", err)
	}
}

// TestW58DropoutInplace：dropout_ 语义（eval 恒等返回 self；train p=1 全零、
// p=0 恒等；train 值域 ⊆ {0, scale·x}；p 越界报错 torch 文案）。
func TestW58DropoutInplace(t *testing.T) {
	in := []float64{1, 2, 3, 4}
	x := ipNew(t, in, 4)
	if r, err := x.DropoutInplace(0.5, false); err != nil || r != x {
		t.Fatalf("eval: %v", err)
	}
	ipWant(t, x.Data(), in, 0, "eval identity")
	Seed(5)
	y := ipNew(t, in, 4)
	if _, err := y.DropoutInplace(0, true); err != nil {
		t.Fatalf("p=0: %v", err)
	}
	ipWant(t, y.Data(), in, 0, "p=0 identity")
	z := ipNew(t, in, 4)
	if _, err := z.DropoutInplace(1, true); err != nil {
		t.Fatalf("p=1: %v", err)
	}
	ipWant(t, z.Data(), make([]float64, 4), 0, "p=1 zeros")
	Seed(5)
	w2, _ := Zeros[float64](1024)
	if _, err := w2.DropoutInplace(0.4, true); err != nil {
		t.Fatalf("train: %v", err)
	}
	for _, v := range w2.Data() {
		if v != 0 && math.Abs(v-1/(1-0.4)) > 1e-12 {
			t.Fatalf("dropout_ value %v not in {0, %.6f}", v, 1/0.6)
		}
	}
	// p 越界（torch 文案钉）。
	if _, err := ipNew(t, in, 4).DropoutInplace(1.5, true); err == nil {
		t.Fatal("p>1: want error")
	}
	if _, err := ipNew(t, in, 4).DropoutInplace(-0.1, true); err == nil {
		t.Fatal("p<0: want error")
	}
}

// TestW58FeatureDropoutInplace：feature_dropout_ 通道语义（整 (n,c) 平面
// 一致置零/放大；eval 恒等；rank<2 报错 torch 文案；p 越界报错）。
func TestW58FeatureDropoutInplace(t *testing.T) {
	x, _ := Ones[float64](2, 3, 2, 2)
	orig := append([]float64(nil), x.Data()...)
	if r, err := x.FeatureDropoutInplace(0.5, false); err != nil || r != x {
		t.Fatalf("eval: %v", err)
	}
	ipWant(t, x.Data(), orig, 0, "eval identity")
	Seed(9)
	y, _ := Ones[float64](2, 3, 2, 2)
	if _, err := y.FeatureDropoutInplace(0.5, true); err != nil {
		t.Fatalf("train: %v", err)
	}
	// 每个平面 (n,c) 内部值必须一致，且 ∈ {0, 2}（scale=1/(1−0.5)）。
	plane := 4
	for pi := 0; pi < 6; pi++ {
		v0 := y.Data()[pi*plane]
		if v0 != 0 && v0 != 2 {
			t.Fatalf("plane %d head value %v invalid", pi, v0)
		}
		for j := 1; j < plane; j++ {
			if y.Data()[pi*plane+j] != v0 {
				t.Fatalf("plane %d not uniform: %v vs %v", pi, y.Data()[pi*plane+j], v0)
			}
		}
	}
	if _, err := ipNew(t, []float64{1, 2}, 2).FeatureDropoutInplace(0.5, true); err == nil || !strings.Contains(err.Error(), "2 dimensions") {
		t.Fatalf("rank1: want rank error, got %v", err)
	}
	yy, _ := Ones[float64](2, 2)
	if _, err := yy.FeatureDropoutInplace(1.5, true); err == nil {
		t.Fatal("p>1: want error")
	}
}

// TestW58FeatureAlphaDropoutInplace：feature_alpha_dropout_ 通道语义（整
// 平面置换为 scale·α′+shift 饱和值或过仿射；eval 恒等；rank<2 / p 越界报错）。
func TestW58FeatureAlphaDropoutInplace(t *testing.T) {
	in := []float64{1, -1, 2, 0, -2, 3, 0.5, 4}
	x, _ := New(append([]float64(nil), in...), 2, 2, 2)
	orig := append([]float64(nil), x.Data()...)
	if r, err := x.FeatureAlphaDropoutInplace(0.25, false); err != nil || r != x {
		t.Fatalf("eval: %v", err)
	}
	ipWant(t, x.Data(), orig, 0, "eval identity")
	Seed(13)
	y, _ := New(append([]float64(nil), in...), 2, 2, 2)
	if _, err := y.FeatureAlphaDropoutInplace(0.25, true); err != nil {
		t.Fatalf("train: %v", err)
	}
	ap := -1.7580993408473766 // α′ = −λ·α（alphaDropoutTransform 的返回值已是乘积）
	scale, shift := 0.8672579238579332, 0.3811813960698242
	dropVal := scale*ap + shift
	plane := 2
	for pi := 0; pi < 4; pi++ {
		v0 := y.Data()[pi*plane]
		isDrop := math.Abs(v0-dropVal) < 1e-12
		isKeep := math.Abs(v0-scale*in[pi*plane]-shift) < 1e-12
		if !isDrop && !isKeep {
			t.Fatalf("plane %d value %v neither kept nor dropped", pi, v0)
		}
		for j := 0; j < plane; j++ {
			v := y.Data()[pi*plane+j]
			if isDrop && math.Abs(v-dropVal) > 1e-12 {
				t.Fatalf("drop plane %d mixed: %v", pi, v)
			}
			if isKeep && math.Abs(v-scale*in[pi*plane+j]-shift) > 1e-12 {
				t.Fatalf("keep plane %d mixed: %v", pi, v)
			}
		}
	}
	if _, err := ipNew(t, []float64{1, 2}, 2).FeatureAlphaDropoutInplace(0.5, true); err == nil || !strings.Contains(err.Error(), "2 dimensions") {
		t.Fatalf("rank1: want rank error, got %v", err)
	}
	zz, _ := Ones[float64](2, 2)
	if _, err := zz.FeatureAlphaDropoutInplace(1.0, true); err == nil {
		t.Fatal("p>=1: want error")
	}
}

// --- activations_misc.go：Dropout/FeatureDropout 函数态 + SmoothL1Loss base ---

// TestW58FunctionalDropout：Dropout 函数态（train 值域 ⊆ {0, scale·x}、掩码
// 进图 backward 幸存位 ×1/(1−p)（torch dropout grad 探针）；eval 恒等返回
// self；p 越界报错）；FeatureDropout 平面一致性 + rank≥2。
func TestW58FunctionalDropout(t *testing.T) {
	in := []float64{1, 2, 3, 4}
	// eval 恒等（torch F.dropout(training=False) 原样返回）。
	x, _ := New(append([]float64(nil), in...), 4)
	ev, err := x.Dropout(0.5, false)
	if err != nil || ev != x {
		t.Fatalf("eval: %v", err)
	}
	ipWant(t, x.Data(), in, 0, "eval identity")
	// train p=0 恒等、p=1 全零。
	z0, _ := New(append([]float64(nil), in...), 4)
	if r, err := z0.Dropout(0, true); err != nil || r != z0 {
		t.Fatalf("p=0: %v self=%v", err, r == z0)
	}
	ipWant(t, z0.Data(), in, 0, "p=0 identity")
	z1, _ := New(append([]float64(nil), in...), 4)
	z1o, err := z1.Dropout(1, true)
	if err != nil {
		t.Fatalf("p=1: %v", err)
	}
	ipWant(t, z1o.Data(), make([]float64, 4), 0, "p=1 zeros")
	// train 值域。
	Seed(21)
	y, _ := New(make([]float64, 256), 256)
	for i := range 256 {
		y.WriteFlat(i, 1)
	}
	yo, err := y.Dropout(0.4, true)
	if err != nil {
		t.Fatalf("train: %v", err)
	}
	for _, v := range yo.Data() {
		if v != 0 && math.Abs(v-1/0.6) > 1e-12 {
			t.Fatalf("dropout value %v invalid", v)
		}
	}
	// 掩码进图：幸存位置梯度 ×1/(1−p)（torch dropout backward 探针）。
	Seed(21)
	g := fdLeafT([]float64{1, 2, 3, 4}, 4)
	out, err := g.Dropout(0.5, true)
	if err != nil {
		t.Fatalf("graph fwd: %v", err)
	}
	if out.Impl.GradFn == nil {
		t.Fatal("dropout train must build graph")
	}
	seed, _ := Ones[float64](4)
	if err := out.Backward(seed); err != nil {
		t.Fatalf("backward: %v", err)
	}
	want := map[float64]bool{0: true, 2: true} // 幸存位 grad=2
	for _, gv := range g.Grad().Data() {
		if !want[gv] {
			t.Fatalf("dropout grad %v not in {0,2}", gv)
		}
	}
	// p 越界。
	if _, err := x.Dropout(1.5, true); err == nil {
		t.Fatal("p>1: want error")
	}
	if _, err := x.Dropout(-0.1, true); err == nil {
		t.Fatal("p<0: want error")
	}
	// FeatureDropout：平面一致 + rank≥2。
	fx, _ := New([]float64{1, 2}, 2)
	if _, err := fx.FeatureDropout(0.5, true); err == nil || !strings.Contains(err.Error(), "2 dimensions") {
		t.Fatalf("rank1: want rank error, got %v", err)
	}
	Seed(31)
	fy, _ := New([]float64{1, 1, 1, 1, 1, 1, 1, 1}, 2, 2, 2)
	fyo, err := fy.FeatureDropout(0.5, true)
	if err != nil {
		t.Fatalf("fd train: %v", err)
	}
	for pi := 0; pi < 4; pi++ {
		v0 := fyo.Data()[pi*2]
		if v0 != 0 && v0 != 2 {
			t.Fatalf("fd plane %d value %v", pi, v0)
		}
		if fyo.Data()[pi*2+1] != v0 {
			t.Fatalf("fd plane %d not uniform", pi)
		}
	}
	// 函数形态 FeatureDropout（eval，out-of-place 原样返回）。
	fr, err := FeatureDropout(fy, 0, true)
	if err != nil {
		t.Fatalf("FeatureDropout func: %v", err)
	}
	ipWant(t, fr.Data(), []float64{1, 1, 1, 1, 1, 1, 1, 1}, 0, "fd p=0")
	// 函数形态 Dropout（p=0 eval 恒等原样返回）。
	dr, err := z1.Dropout(0, false)
	if err != nil {
		t.Fatalf("Dropout func: %v", err)
	}
	ipWant(t, dr.Data(), []float64{1, 2, 3, 4}, 0, "Dropout func p=0 identity")
}
