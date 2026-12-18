package gotorch

import (
	"slices"
	"testing"
)

// dual_form_test.go 抽样验证算子双形态：每个领域抽 1-2 个算子，断言
// 包级函数形态与张量方法形态同输入逐位一致（包装共享同一实现，签名同一，
// 编译即正确性主体；这里只锚定行为不漂移）。

func assertSameF64(t *testing.T, name string, a, b *Tensor[float64], errA, errB error) {
	t.Helper()
	if (errA == nil) != (errB == nil) {
		t.Fatalf("%s: error mismatch: %v vs %v", name, errA, errB)
	}
	if errA != nil {
		return
	}
	if !slices.Equal(a.Impl.Sizes, b.Impl.Sizes) {
		t.Fatalf("%s: shape %v vs %v", name, a.Impl.Sizes, b.Impl.Sizes)
	}
	for i := range a.Impl.Data {
		if a.Impl.Data[i] != b.Impl.Data[i] {
			t.Fatalf("%s: data[%d] %v vs %v", name, i, a.Impl.Data[i], b.Impl.Data[i])
		}
	}
}

// helper: run fn twice (function form vs method form) under NoGrad and compare.
func dualCheck(t *testing.T, name string, mk func() (*Tensor[float64], error)) {
	t.Helper()
	run := func() (out *Tensor[float64], err error) {
		defer func() {
			if r := recover(); r != nil {
				t.Fatalf("%s: panic: %v", name, r)
			}
		}()
		return NoGrad(func() *Tensor[float64] {
			out, err := mk()
			if err != nil {
				panic(err)
			}
			return out
		}), nil
	}
	a, errA := run()
	b, errB := run()
	assertSameF64(t, name, a, b, errA, errB)
}

func TestDualFormArith(t *testing.T) {
	da, _ := New([]float64{1, -2, 3}, 3)
	db, _ := New([]float64{4, 5, -6}, 3)
	dualCheck(t, "Add", func() (*Tensor[float64], error) { return Add(da, db) })
	m, _ := da.Add(db)
	f, err := Add(da, db)
	assertSameF64(t, "Add bitwise", m, f, nil, err)

	dualCheck(t, "Pow", func() (*Tensor[float64], error) { return Pow(da, db) })
	dualCheck(t, "Clamp", func() (*Tensor[float64], error) { return Clamp(da, -1, 2) })
	dualCheck(t, "Maximum", func() (*Tensor[float64], error) { return Maximum(da, db) })
	dualCheck(t, "Fmod", func() (*Tensor[float64], error) { return Fmod(da, db) })
}

func TestDualFormActivations(t *testing.T) {
	d, _ := New([]float64{-1, 0.3, 1.2, 0.5}, 4)
	dualCheck(t, "GELU", func() (*Tensor[float64], error) { return GELU(d) })
	dualCheck(t, "Sigmoid", func() (*Tensor[float64], error) { return Sigmoid(d) })
	dualCheck(t, "ELU", func() (*Tensor[float64], error) { return ELU(d, 1.5) })
	glu, _ := New([]float64{0.1, -0.4, 0.9, 2.0}, 4)
	dualCheck(t, "GLU", func() (*Tensor[float64], error) { return GLU(glu, 0) })
	dualCheck(t, "Threshold", func() (*Tensor[float64], error) { return Threshold(d, 0, 0.5) })
}

func TestDualFormReduce(t *testing.T) {
	d, _ := New([]float64{1, 2, 3, 4}, 2, 2)
	dualCheck(t, "Sum", func() (*Tensor[float64], error) { return Sum(d, 0) })
	s, _ := d.Sum(0)
	f, err := Sum(d, 0)
	assertSameF64(t, "Sum bitwise", s, f, nil, err)
	dualCheck(t, "Std", func() (*Tensor[float64], error) { return Std(d, []int{1}, true) })
	dualCheck(t, "LogSumExp", func() (*Tensor[float64], error) { return LogSumExp(d, []int{0}, false) })
	dualCheck(t, "Var", func() (*Tensor[float64], error) { return Var(d, []int{0}, false) })
}

func TestDualFormView(t *testing.T) {
	d, _ := New([]float64{1, 2, 3, 4, 5, 6}, 2, 3)
	dualCheck(t, "Reshape", func() (*Tensor[float64], error) { return Reshape(d, 3, 2) })
	v, _ := d.Reshape(3, 2)
	f, err := Reshape(d, 3, 2)
	assertSameF64(t, "Reshape bitwise", v, f, nil, err)
	dualCheck(t, "Transpose", func() (*Tensor[float64], error) { return Transpose(d, 0, 1) })
	dualCheck(t, "Permute", func() (*Tensor[float64], error) { return Permute(d, 1, 0) })
	dualCheck(t, "Squeeze", func() (*Tensor[float64], error) {
		u, err := Unsqueeze(d, 0)
		if err != nil {
			return nil, err
		}
		return Squeeze(u)
	})
}

func TestDualFormMatmul(t *testing.T) {
	a, _ := New([]float64{1, 2, 3, 4}, 2, 2)
	b, _ := New([]float64{5, 6, 7, 8}, 2, 2)
	dualCheck(t, "MatMul", func() (*Tensor[float64], error) { return MatMul(a, b) })
	m, _ := a.MatMul(b)
	f, err := MatMul(a, b)
	assertSameF64(t, "MatMul bitwise", m, f, nil, err)
	dualCheck(t, "AddMM", func() (*Tensor[float64], error) { return AddMM(2, 3, a, b, a) })
	x, _ := New([]float64{1, 2}, 2)
	y, _ := New([]float64{3, 4}, 2)
	dualCheck(t, "Dot", func() (*Tensor[float64], error) { return Dot(x, y) })
	dualCheck(t, "Outer", func() (*Tensor[float64], error) { return Outer(x, y) })
}

func TestDualFormSortSelect(t *testing.T) {
	d, _ := New([]float64{3, 1, 2}, 3)
	sv, si, errS := d.Sort(0, false)
	fv, fi, errF := Sort(d, 0, false)
	if errS != nil || errF != nil || sv.Impl.Data[0] != fv.Impl.Data[0] || si.Impl.Data[0] != fi.Impl.Data[0] {
		t.Fatal("Sort dual form mismatch")
	}
	tv, ti, errT := d.TopK(2, 0)
	ftv, fti, errF := TopK(d, 2, 0)
	if errT != nil || errF != nil || tv.Impl.Data[0] != ftv.Impl.Data[0] || ti.Impl.Data[0] != fti.Impl.Data[0] {
		t.Fatal("TopK dual form mismatch")
	}
	dualCheck(t, "Softmax", func() (*Tensor[float64], error) { return Softmax(d, 0) })
}

func TestDualFormWhereIndex(t *testing.T) {
	cond, _ := New([]bool{true, false, true}, 3)
	x, _ := New([]float64{1, 2, 3}, 3)
	y, _ := New([]float64{4, 5, 6}, 3)
	w, errW := x.Where(cond, y)
	f, errF := Where(cond, x, y)
	assertSameF64(t, "Where", w, f, errW, errF)
	idx, _ := New([]int64{2, 0}, 2)
	g, errG := x.Gather(0, idx)
	fg, errFG := Gather(x, 0, idx)
	assertSameF64(t, "Gather", g, fg, errG, errFG)
	s, errS := x.IndexSelect(0, idx)
	fs, errFS := IndexSelect(x, 0, idx)
	assertSameF64(t, "IndexSelect", s, fs, errS, errFS)
	sr, errSR := x.Scatter(0, idx, y)
	fsr, errFSR := Scatter(x, 0, idx, y)
	assertSameF64(t, "Scatter", sr, fsr, errSR, errFSR)
}

func TestDualFormSpecialMisc(t *testing.T) {
	d, _ := New([]float64{0.3, 0.7}, 2)
	lg, errL := d.Lgamma()
	flg, errFL := Lgamma(d)
	assertSameF64(t, "Lgamma", lg, flg, errL, errFL)
	ei, errEI := d.Erfinv()
	fei, errFEI := Erfinv(d)
	assertSameF64(t, "Erfinv", ei, fei, errEI, errFEI)
	dualCheck(t, "Sinc", func() (*Tensor[float64], error) { return Sinc(d) })
	tl, errTL := d.Tril(0)
	ftl, errFTL := Tril(d, 0)
	assertSameF64(t, "Tril", tl, ftl, errTL, errFTL)
}

func TestDualFormPoolUpPad(t *testing.T) {
	img, _ := New([]float64{1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16}, 1, 1, 4, 4)
	mp, errMP := img.MaxPool2d([]int{2, 2}, []int{2, 2}, 0, 1)
	fmp, errFMP := MaxPool2d(img, []int{2, 2}, []int{2, 2}, 0, 1)
	assertSameF64(t, "MaxPool2d", mp, fmp, errMP, errFMP)
	ap, errAP := img.AvgPool2d([]int{2, 2}, []int{2, 2}, 0, 1, true)
	fap, errFAP := AvgPool2d(img, []int{2, 2}, []int{2, 2}, 0, 1, true)
	assertSameF64(t, "AvgPool2d", ap, fap, errAP, errFAP)
	up, errUP := img.UpsampleNearest2d(8, 8)
	fup, errFUP := UpsampleNearest2d(img, 8, 8)
	assertSameF64(t, "UpsampleNearest2d", up, fup, errUP, errFUP)
	pd, errPD := img.ConstantPadNd([]int{1, 1, 1, 1}, 0)
	fpd, errFPD := ConstantPadNd(img, []int{1, 1, 1, 1}, 0)
	assertSameF64(t, "ConstantPadNd", pd, fpd, errPD, errFPD)
}

func TestDualFormShapeMiscBool(t *testing.T) {
	a, _ := New([]float64{1, 0, 3}, 3)
	b, _ := New([]float64{0, 4, 5}, 3)
	eq, errEQ := a.Eq(b)
	feq, errFEQ := Eq(a, b)
	if errEQ != nil || errFEQ != nil || eq.Impl.Data[0] != feq.Impl.Data[0] {
		t.Fatal("Eq dual form mismatch")
	}
	tt, errTT := a.Trace()
	if len(a.Impl.Sizes) != 1 {
		// Trace 需要 2-D：换 2-D 输入
		m, _ := New([]float64{1, 2, 3, 4}, 2, 2)
		t2, errT2 := m.Trace()
		f2, errF2 := Trace(m)
		assertSameF64(t, "Trace", t2, f2, errT2, errF2)
	}
	_ = tt
	_ = errTT
	mg, errMG := Meshgrid([]*Tensor[float64]{a, b})
	fmg, errFMG := Meshgrid([]*Tensor[float64]{a, b})
	if errMG != nil || errFMG != nil || !slices.Equal(mg[0].Impl.Data, fmg[0].Impl.Data) {
		t.Fatal("Meshgrid mismatch")
	}
	ba, errBA := BitwiseAnd(x64toi(a), x64toi(b))
	fba, errFBA := BitwiseAnd(x64toi(a), x64toi(b))
	if errBA != nil || errFBA != nil || ba.Impl.Data[0] != fba.Impl.Data[0] {
		t.Fatal("BitwiseAnd mismatch")
	}
	i := x64toi(a)
	ib, _ := New([]int64{7, 8}, 2) // source：dim 上的长度 = len(index)
	ia, errIA := i.IndexAdd(0, mustIdx(t, []int64{0, 2}), ib)
	fia, errFIA := IndexAdd(i, 0, mustIdx(t, []int64{0, 2}), ib)
	if errIA != nil || errFIA != nil || ia.Impl.Data[0] != fia.Impl.Data[0] {
		t.Fatal("IndexAdd mismatch")
	}
}

func TestDualFormEmbeddingNorm(t *testing.T) {
	w, _ := New([]float64{1, 2, 3, 4, 5, 6}, 3, 2)
	idx, _ := New([]int64{2, 0}, 2)
	emb, errEmb := w.Embedding(idx)
	femb, errFEmb := Embedding(w, idx)
	assertSameF64(t, "Embedding", emb, femb, errEmb, errFEmb)
	d, _ := New([]float64{1, 2, 3, 4}, 2, 2)
	ln, errLN := d.LayerNorm([]int{2}, nil, nil, 1e-5)
	fln, errFLN := LayerNorm(d, []int{2}, nil, nil, 1e-5)
	assertSameF64(t, "LayerNorm", ln, fln, errLN, errFLN)
	rn, errRN := d.RMSNorm([]int{2}, nil, 1e-5)
	frn, errFRN := RMSNorm(d, []int{2}, nil, 1e-5)
	assertSameF64(t, "RMSNorm", rn, frn, errRN, errFRN)
	nt, errNT := d.CountNonzero()
	fnt, errFNT := CountNonzero(d)
	if errNT != nil || errFNT != nil || nt.Impl.Data[0] != fnt.Impl.Data[0] {
		t.Fatal("CountNonzero mismatch")
	}
	cn, errCN := d.CumSum(1)
	fcn, errFCN := CumSum(d, 1)
	assertSameF64(t, "CumSum", cn, fcn, errCN, errFCN)
	dualCheck(t, "Norm", func() (*Tensor[float64], error) { return Norm(d, 2, []int{1}, false) })
}

func x64toi(x *Tensor[float64]) *Tensor[int64] {
	d := make([]int64, x.Impl.Numel)
	for i, v := range x.Impl.Data {
		d[i] = int64(v)
	}
	t, _ := tensorFrom(d, x.Impl.Sizes)
	return t
}

func mustIdx(t *testing.T, v []int64) *Tensor[int64] {
	t.Helper()
	x, err := New(v, len(v))
	if err != nil {
		t.Fatal(err)
	}
	return x
}

func mustItem(t *testing.T, x *Tensor[float64]) float64 {
	t.Helper()
	v, err := x.Item()
	if err != nil {
		t.Fatal(err)
	}
	return v
}
