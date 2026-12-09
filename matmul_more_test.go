package gotorch

// matmul_more_test.go：Mv/ConjPhysical 钉值 + FD + 错误路径。
// 钉值来源：torch 2.12.1（wrapper gotorch-py3）探针（probe 脚本输出写死）。
import (
	"math"
	"testing"
)

func TestMvPinValues(t *testing.T) {
	// torch: torch.mv([[1,2,3],[4,5,6]], [7,8,9]) = [50, 122]
	m, err := New([]float64{1, 2, 3, 4, 5, 6}, 2, 3)
	if err != nil {
		t.Fatalf("New m: %v", err)
	}
	v, err := New([]float64{7, 8, 9}, 3)
	if err != nil {
		t.Fatalf("New v: %v", err)
	}
	got, err := Mv(m, v)
	if err != nil {
		t.Fatalf("Mv: %v", err)
	}
	want := []float64{50, 122}
	if got.impl.sizes == nil || len(got.impl.sizes) != 1 || got.impl.sizes[0] != 2 {
		t.Fatalf("Mv shape = %v, want [2]", got.impl.sizes)
	}
	for i, w := range want {
		if math.Abs(flatValue(got, i)-w) > 1e-12 {
			t.Errorf("Mv[%d] = %v, want %v", i, flatValue(got, i), w)
		}
	}
	// int64 探针：torch.mv(int mat, int vec) = [50, 110]
	mi, err := New([]int64{1, 2, 3, 4, 5, 6}, 2, 3)
	if err != nil {
		t.Fatalf("New mi: %v", err)
	}
	vi, err := New([]int64{7, 8, 9}, 3)
	if err != nil {
		t.Fatalf("New vi: %v", err)
	}
	gi, err := Mv(mi, vi)
	if err != nil {
		t.Fatalf("Mv int64: %v", err)
	}
	if flatValue(gi, 0) != 50 || flatValue(gi, 1) != 122 {
		t.Errorf("Mv int64 = [%v, %v], want [50 122]", flatValue(gi, 0), flatValue(gi, 1))
	}
}

func TestMvErrors(t *testing.T) {
	m, _ := New([]float64{1, 2, 3, 4}, 2, 2)
	v3, _ := New([]float64{1, 2, 3}, 3)
	m3, _ := New([]float64{1, 2, 3, 4, 5, 6}, 2, 3)
	v2, _ := New([]float64{1, 2}, 2)
	if _, err := Mv(m, v3); err == nil {
		t.Error("Mv len mismatch: want error")
	}
	if _, err := Mv(m3, v2); err == nil {
		t.Error("Mv size mismatch: want error")
	}
	// 3-D mat 报错（torch mv 只收 2-D）
	m3d, _ := New([]float64{1, 2, 3, 4, 5, 6, 7, 8}, 2, 2, 2)
	if _, err := Mv(m3d, v2); err == nil {
		t.Error("Mv 3-D mat: want error")
	}
}

func TestMvGrad(t *testing.T) {
	// torch 探针：mv.backward 沿 matmul 语义。与 runFD 全微分对照。
	m := fdLeafT([]float64{1, 2, 3, 4, 5, 6}, 2, 3)
	v := fdLeafT([]float64{7, 8, 9}, 3)
	runFD(t, "Mv", []*Tensor[float64]{m, v}, func(ls []*Tensor[float64]) (*Tensor[float64], error) {
		return Mv(ls[0], ls[1])
	})
}

func TestConjPhysicalPin(t *testing.T) {
	// torch: torch.conj_physical([1+2j, 3-4j, 0.5+0j]) = [1-2j, 3+4j, 0.5-0j]
	z, _ := New([]complex128{1 + 2i, 3 - 4i, 0.5}, 3)
	got, err := ConjPhysical(z)
	if err != nil {
		t.Fatalf("ConjPhysical: %v", err)
	}
	want := []complex128{1 - 2i, 3 + 4i, 0.5 - 0i}
	for i, w := range want {
		if got.impl.data[i] != w {
			t.Errorf("ConjPhysical[%d] = %v, want %v", i, got.impl.data[i], w)
		}
	}
	// 物理版物化新张量：即使 real 恒等也返回拷贝（torch 探针 data_ptr 不同）。
	// gotorch 的 Conj 对 real 返回 z 本身；ConjPhysical 必须不同。
	r, _ := New([]float64{1, 2}, 2)
	rp, err := ConjPhysical(r)
	if err != nil {
		t.Fatalf("ConjPhysical real: %v", err)
	}
	if rp == r || len(rp.impl.data) != 2 {
		t.Error("ConjPhysical real input must materialize a new tensor")
	}
}

func TestConjPhysicalGradMatchesConjView(t *testing.T) {
	// derivatives.yaml: _conj_physical self: grad.conj_physical()；conj 视图
	// backward 也是 grad.conj()（值等价）。torch 探针两侧 grad 均 [1-1j, 2-2j]。
	z, _ := New([]complex128{1 + 2i, 3 - 4i}, 2)
	if err := z.SetRequiresGrad(true); err != nil {
		t.Fatalf("SetRequiresGrad: %v", err)
	}
	out, err := ConjPhysical(z)
	if err != nil {
		t.Fatalf("ConjPhysical: %v", err)
	}
	g, _ := New([]complex128{1 + 1i, 2 + 2i}, 2)
	if err := out.Backward(g); err != nil {
		t.Fatalf("Backward: %v", err)
	}
	if z.impl.grad == nil {
		t.Fatal("grad is nil")
	}
	want := []complex128{1 - 1i, 2 - 2i}
	for i, w := range want {
		if z.impl.grad.impl.data[i] != w {
			t.Errorf("grad[%d] = %v, want %v (torch pin)", i, z.impl.grad.impl.data[i], w)
		}
	}
}

func TestConjPhysicalInplace(t *testing.T) {
	// torch: z.conj_physical_() 原地翻转虚部。
	z, err := New([]complex128{1 + 2i, 3 - 4i}, 2)
	if err != nil {
		t.Fatalf("New z: %v", err)
	}
	if err := z.ConjPhysicalInplace(); err != nil {
		t.Fatalf("ConjPhysicalInplace: %v", err)
	}
	want := []complex128{1 - 2i, 3 + 4i}
	for i, w := range want {
		if z.impl.data[i] != w {
			t.Errorf("inplace[%d] = %v, want %v", i, z.impl.data[i], w)
		}
	}
}
