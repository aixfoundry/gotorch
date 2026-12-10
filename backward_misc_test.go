package gotorch

import (
	"math"
	"testing"
)

// backward_misc_test.go：glu jvp 双件的探针钉值 + torch autograd/fwad 双向
// 对照。期望值来源：real PyTorch 2.12.1 wrapper
// （/home/pana/.local/share/gotorch-pylibs/gotorch-py3）：
//   - glu_jvp         = torch.ops.aten.glu_jvp（与 fwad dual_level 对照 err 1e-16）
//   - glu_backward_jvp = fwad tangent of aten glu_backward（数学规则；aten
//     裸核与该规则不一致，见 backward_misc.go 注释）

// bjvpPins returns the shared probe tensors (dim=1 row split).
func bjvpPins(t *testing.T) (primal, tangent, gradP, gradT, gluOut *Tensor[float64]) {
	t.Helper()
	primal = f64T(t, []float64{0.1, -0.2, 0.3, -0.4, 0.5, 0.6, -0.7, 0.8}, 2, 4)
	tangent = f64T(t, []float64{1, 2, 3, 4, -1, -2, -3, -4}, 2, 4)
	gradP = f64T(t, []float64{0.5, 0.25, -0.5, 2.0}, 2, 2)
	gradT = f64T(t, []float64{1, -1, 2, 0.25}, 2, 2)
	gluOut = f64T(t, []float64{
		0.0574442516811659, -0.0802624679775096,
		0.16590611391591695, 0.4139846886765675,
	}, 2, 2) // torch.nn.functional.glu(x, 1)
	return
}

func TestGluJvp(t *testing.T) {
	primal, tangent, _, _, gluOut := bjvpPins(t)
	got, err := GluJvp(gluOut, primal, tangent, 1)
	if err != nil {
		t.Fatal(err)
	}
	// torch.ops.aten.glu_jvp(glu, x, dx, 1)
	want := []float64{
		0.6477800103188828, 0.6104160831818727,
		-0.6643815377714974, -1.8933322339039316,
	}
	if !approxF(got.Data(), want, 1e-12) {
		t.Fatalf("glu_jvp %v want %v", got.Data(), want)
	}
	if !slicesEq(got.Shape(), []int{2, 2}) {
		t.Fatalf("glu_jvp shape %v", got.Shape())
	}

	// fwad 双向对照：jvp 应等于对 glu 前向做切向传播的解析式
	// da·σ(b) + glu·(1−σ(b))·db，逐点核对（同公式，独立装配；
	// (a,b) 配对 = (x[k], x[k+2])）
	b := []float64{0.3, -0.4, -0.7, 0.8}
	da := []float64{1, 2, -1, -2}
	db := []float64{3, 4, -3, -4}
	for k := range 4 {
		s := sigmoidStable(b[k])
		ref := da[k]*s + gluOut.Data()[k]*(1-s)*db[k]
		if math.Abs(got.Data()[k]-ref) > 1e-12 {
			t.Fatalf("glu_jvp formula mismatch at %d: %v vs %v", k, got.Data()[k], ref)
		}
	}

	// dim=0 行切分钉值（torch.ops.aten.glu_jvp(glu, x, dx, 0)）
	glu0 := f64T(t, []float64{
		0.06224593312018546, -0.12913126124515908,
		0.09954366834955017, -0.275989792451045,
	}, 1, 4) // glu(x, 0)
	g0, err := GluJvp(glu0, primal, tangent, 0)
	if err != nil {
		t.Fatal(err)
	}
	want0 := []float64{
		0.5989589599816951, 1.3828263086342538,
		0.7958950975317035, 3.102153438942921,
	}
	if !approxF(g0.Data(), want0, 1e-12) {
		t.Fatalf("glu_jvp dim0 %v want %v", g0.Data(), want0)
	}
}

func TestGluJvpErrors(t *testing.T) {
	primal, tangent, _, _, gluOut := bjvpPins(t)
	if _, err := GluJvp(gluOut, primal, gluOut, 1); err == nil { // tangent 形状错
		t.Fatal("glu_jvp accepted glu-shaped tangent")
	}
	if _, err := GluJvp(gluOut, primal, tangent, 7); err == nil {
		t.Fatal("glu_jvp accepted invalid dim")
	}
	odd := f64T(t, []float64{1, 2, 3}, 3, 1)
	if _, err := GluJvp(f64T(t, []float64{1}, 1, 1), odd, odd, 1); err == nil {
		t.Fatal("glu_jvp accepted odd dim size")
	}
	if _, err := GluJvp(f64T(t, []float64{1, 2, 3, 4}, 4), primal, tangent, 1); err == nil {
		t.Fatal("glu_jvp accepted wrong gradPrimal shape")
	}
}

func TestGluBackwardJvp(t *testing.T) {
	primal, tangent, gradP, gradT, _ := bjvpPins(t)
	got, err := GluBackwardJvp(gradP, gradT, primal, tangent, 1)
	if err != nil {
		t.Fatal(err)
	}
	// fwad tangent of aten glu_backward（dual_level 双向对照 err 1e-16）
	want := []float64{
		0.9411299843477778, -0.16105159414601886,
		0.14121555942111105, 0.1586982136934287,
		0.9961937656033314, -1.538783951880452,
		0.38850340126991995, -0.4334334489988968,
	}
	if !approxF(got.Data(), want, 1e-12) {
		t.Fatalf("glu_backward_jvp %v want %v", got.Data(), want)
	}
	if !slicesEq(got.Shape(), []int{2, 4}) {
		t.Fatalf("glu_backward_jvp shape %v", got.Shape())
	}

	// torch autograd/fwad 双向对照：切向 = 对反向公式
	// [go·σ(b), go·a·σ(b)(1−σ(b))] 做切向传播，逐点核对（fwad 源，
	// torch dual_level 对照 err 1e-16）。布局：每行 plane 先 a-half 后 b-half；
	// (a,b) 配对 = (x[i], x[i+half])，dim=1 half=2 时 k↔(x[k], x[k+2])。
	dgot := gradT.Data()
	gotd := gradP.Data()
	a := []float64{0.1, -0.2, 0.5, 0.6}
	b := []float64{0.3, -0.4, -0.7, 0.8}
	da := []float64{1, 2, -1, -2}
	db := []float64{3, 4, -3, -4}
	for k := range 4 {
		s := sigmoidStable(b[k])
		ss := s * (1 - s)
		refA := dgot[k]*s + gotd[k]*ss*db[k]
		refB := dgot[k]*a[k]*ss + gotd[k]*(ss*(da[k]+a[k]*(1-2*s)*db[k]))
		// 布局：每行 plane [a-half | b-half]，行内偏移 k%2，行距 2*half
		r, c := 4*(k/2), k%2
		if math.Abs(got.Data()[r+c]-refA) > 1e-12 || math.Abs(got.Data()[r+2+c]-refB) > 1e-12 {
			t.Fatalf("glu_backward_jvp formula mismatch at %d", k)
		}
	}

	// 零切向退化：tangent=0 且 gradTangent=0 → 结果全零
	z := f64T(t, make([]float64, 8), 2, 4)
	zt := f64T(t, make([]float64, 4), 2, 2)
	gz, err := GluBackwardJvp(gradP, zt, primal, z, 1)
	if err != nil {
		t.Fatal(err)
	}
	for _, v := range gz.Data() {
		if v != 0 {
			t.Fatalf("glu_backward_jvp zero tangent nonzero: %v", gz.Data())
		}
	}
}

func TestGluBackwardJvpErrors(t *testing.T) {
	primal, tangent, gradP, _, _ := bjvpPins(t)
	if _, err := GluBackwardJvp(gradP, f64T(t, []float64{1, 2}, 1, 2), primal, tangent, 1); err == nil {
		t.Fatal("glu_backward_jvp accepted mismatched gradTangent")
	}
	if _, err := GluBackwardJvp(gradP, gradP, primal, gradP, 1); err == nil {
		t.Fatal("glu_backward_jvp accepted glu-shaped tangent")
	}
	if _, err := GluBackwardJvp(gradP, gradP, primal, tangent, -9); err == nil {
		t.Fatal("glu_backward_jvp accepted invalid dim")
	}
}
