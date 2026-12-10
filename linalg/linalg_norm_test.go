// linalg_norm_test.go：torch.linalg 范数族测试（root 拆分迁入；Cdist/Pdist/Dist
// 测留守符号留 root）。
package linalg

import (
	"math"
	"testing"

	"github.com/aixfoundry/gotorch"
)

// TestLinalgNormsPinned: matrix_norm/vector_norm/norm/cond（torch 钉值）。
func TestLinalgNormsPinned(t *testing.T) {
	m43 := linMat(t, pinM43)
	cases := []struct {
		name string
		ord  string
		num  float64
		useN bool
		want float64
	}{
		{"fro", "fro", 0, false, 1.943787932395935},
		{"1", "", 1, true, 2.3300890922546387},
		{"inf", "inf", 0, false, 1.8976147174835205},
		{"nuc", "nuc", 0, false, 3.253349781036377},
		{"2", "", 2, true, 1.4002615213394165},
		{"-1", "1", -1, true, 1.3309316635131836},
		{"-inf", "inf", math.Inf(-1), true, 1.1723560094833374},
		{"-2", "2", -2, true, 0.7022556662559509},
	}
	for _, tc := range cases {
		mn, err := m43.MatrixNorm(tc.ord, tc.num, tc.useN, false)
		if err != nil {
			t.Fatalf("%s: %v", tc.name, err)
		}
		got, _ := mn.Item()
		if math.Abs(got-tc.want) > tolCompose {
			t.Fatalf("%s = %v want %v", tc.name, got, tc.want)
		}
	}
	// fro 梯度（组合闭式；FD 复核）。
	mg := linMat(t, pinM43)
	if err := mg.SetRequiresGrad(true); err != nil {
		t.Fatal(err)
	}
	fn, err := mg.FrobeniusNorm(false)
	if err != nil {
		t.Fatal(err)
	}
	if err := fn.Backward(nil); err != nil {
		t.Fatal(err)
	}
	fdCheckRealLeaf(t, "fro norm FD", mg, func() float64 {
		f2, _ := mg.FrobeniusNorm(false)
		s, _ := f2.Sum()
		v, _ := s.Item()
		return v
	})
	// vector_norm（torch 钉值）。
	vn, err := m43.LinalgVectorNorm(2, nil, false)
	if err != nil {
		t.Fatal(err)
	}
	vnv, _ := vn.Item()
	if math.Abs(vnv-1.943787932395935) > tolCompose {
		t.Fatalf("vector_norm %v", vnv)
	}
	vn1, err := m43.LinalgVectorNorm(1, nil, false)
	if err != nil {
		t.Fatal(err)
	}
	vn1v, _ := vn1.Item()
	if math.Abs(vn1v-5.882678508758545) > tolCompose {
		t.Fatalf("vector_norm_1 %v", vn1v)
	}
	// linalg.norm 分发（1-D → 向量；2-D → fro；3-D → 全元素 fro）。
	v5, err := gotorch.New([]float64{-0.520385742188, -0.910863995552, -0.396149516106, -0.722995281219, 0.582601666451}, 5)
	if err != nil {
		t.Fatal(err)
	}
	n1, err := LinalgNorm(v5, "", 2, true, nil, false)
	if err != nil {
		t.Fatal(err)
	}
	n1v, _ := n1.Item()
	if math.Abs(n1v-1.455869436264038) > tolCompose {
		t.Fatalf("norm 1d %v want 1.455869436264038", n1v)
	}
	n2, err := LinalgNorm(m43, "", 0, false, nil, false)
	if err != nil {
		t.Fatal(err)
	}
	n2v, _ := n2.Item()
	if math.Abs(n2v-1.943787932395935) > tolCompose {
		t.Fatalf("norm 2d %v", n2v)
	}
	// cond（p=2/1/inf/nuc/-1；torch 钉值）。
	m33 := linMat(t, pinM33)
	c2, err := m33.Cond("", 0, false)
	if err != nil {
		t.Fatal(err)
	}
	c2v, _ := c2.Item()
	if math.Abs(c2v-13.277129173278809) > 1e-4 {
		t.Fatalf("cond2 %v want 13.277129173278809", c2v)
	}
	cn, err := m33.Cond("nuc", 0, false)
	if err != nil {
		t.Fatal(err)
	}
	cnv, _ := cn.Item()
	if math.Abs(cnv-26.214632034301758) > 1e-4 {
		t.Fatalf("cond nuc %v want 26.214632034301758", cnv)
	}
	c1, err := m33.Cond("", 1, true)
	if err != nil {
		t.Fatal(err)
	}
	c1v, _ := c1.Item()
	if math.Abs(c1v-25.467626571655273) > 1e-4 {
		t.Fatalf("cond 1 %v want 25.467626571655273", c1v)
	}
	ci, err := m33.Cond("", math.Inf(1), true)
	if err != nil {
		t.Fatal(err)
	}
	civ, _ := ci.Item()
	if math.Abs(civ-20.752229690551758) > 1e-4 {
		t.Fatalf("cond inf %v want 20.752229690551758", civ)
	}
	cm1, err := m33.Cond("", -1, true)
	if err != nil {
		t.Fatal(err)
	}
	cm1v, _ := cm1.Item()
	if math.Abs(cm1v-1.0451635122299194) > 1e-4 {
		t.Fatalf("cond -1 %v want 1.0451635122299194", cm1v)
	}
	// cond 梯度（p=1 组合闭式；FD 复核）。
	if err := m33.SetRequiresGrad(true); err != nil {
		t.Fatal(err)
	}
	cg, err := m33.Cond("", 1, true)
	if err != nil {
		t.Fatal(err)
	}
	if err := cg.Backward(nil); err != nil {
		t.Fatal(err)
	}
	fdCheckRealLeaf(t, "cond-1 FD", m33, func() float64 {
		c, err := m33.Cond("", 1, true)
		if err != nil {
			t.Fatal(err)
		}
		s, _ := c.Sum()
		v, _ := s.Item()
		return v
	})
	// 非法 p。
	if _, err := m33.Cond("xyz", 0, false); err == nil {
		t.Fatal("cond invalid p should error")
	}
}
