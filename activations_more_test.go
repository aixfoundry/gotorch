package gotorch

import (
	"testing"
)

// Selu / Celu / Softmin root ops: torch 2.12.1 pinned values (F.selu,
// F.celu, F.softmin) + FD backward + error paths. 来源：
// /home/pana/.local/share/gotorch-pylibs/gotorch-py3。

func TestSeluCeluSoftminForward(t *testing.T) {
	t.Run("seluPinned", func(t *testing.T) {
		// torch: F.selu([-2,-1,-0.5,0,0.5,1,2]) =
		// [-1.5201664685956948, -1.1113307378125625, -0.6917581878028713, 0,
		//  0.5253504936777402, 1.0507009873554805, 2.101401974710961]
		x, _ := New([]float64{-2.0, -1.0, -0.5, 0.0, 0.5, 1.0, 2.0}, 7)
		o, err := Selu(x)
		if err != nil {
			t.Fatal(err)
		}
		want := []float64{-1.5201664685956948, -1.1113307378125625, -0.6917581878028713, 0.0,
			0.5253504936777402, 1.0507009873554805, 2.101401974710961}
		if !approxF64(o.Data(), want, 1e-12) {
			t.Fatalf("selu %v want %v", o.Data(), want)
		}
	})
	t.Run("celuPinnedAlpha1", func(t *testing.T) {
		// torch: F.celu(x, alpha=1) = [-0.8646647167633873, -0.6321205588285577,
		// -0.3934693402873666, 0, 0.5, 1, 2]
		x, _ := New([]float64{-2.0, -1.0, -0.5, 0.0, 0.5, 1.0, 2.0}, 7)
		o, err := CELU(x, 1.0)
		if err != nil {
			t.Fatal(err)
		}
		want := []float64{-0.8646647167633873, -0.6321205588285577, -0.3934693402873666, 0.0, 0.5, 1.0, 2.0}
		if !approxF64(o.Data(), want, 1e-12) {
			t.Fatalf("celu %v want %v", o.Data(), want)
		}
	})
	t.Run("celuPinnedAlpha1_5", func(t *testing.T) {
		// torch: F.celu(x, alpha=1.5) = [-1.10460429282641, -0.729874321451112,
		// -0.4252030341393161, 0, 0.5, 1, 2]
		x, _ := New([]float64{-2.0, -1.0, -0.5, 0.0, 0.5, 1.0, 2.0}, 7)
		o, err := CELU(x, 1.5)
		if err != nil {
			t.Fatal(err)
		}
		want := []float64{-1.10460429282641, -0.729874321451112, -0.4252030341393161, 0.0, 0.5, 1.0, 2.0}
		if !approxF64(o.Data(), want, 1e-12) {
			t.Fatalf("celu %v want %v", o.Data(), want)
		}
	})
	t.Run("softminPinned", func(t *testing.T) {
		// torch: F.softmin([-2..2 step .5], dim=-1) = softmax(-x) =
		// [0.5328977525336415, 0.19604212740359359, 0.11890556086556975,
		//  0.07211986827529471, 0.04374291128340272, 0.02653141683847345,
		//  0.009760362800024206]
		x, _ := New([]float64{-2.0, -1.0, -0.5, 0.0, 0.5, 1.0, 2.0}, 7)
		o, err := Softmin(x, -1)
		if err != nil {
			t.Fatal(err)
		}
		want := []float64{0.5328977525336415, 0.19604212740359359, 0.11890556086556975,
			0.07211986827529471, 0.04374291128340272, 0.02653141683847345, 0.009760362800024206}
		if !approxF64(o.Data(), want, 1e-9) {
			t.Fatalf("softmin %v want %v", o.Data(), want)
		}
	})
	t.Run("softmin2dDim1", func(t *testing.T) {
		// torch: F.softmin([[1,-2,3],[0.5,-0.5,2]], dim=1)
		x, _ := New([]float64{1, -2, 3, 0.5, -0.5, 2.0}, 2, 3)
		o, err := Softmin(x, 1)
		if err != nil {
			t.Fatal(err)
		}
		want := []float64{0.047123416524664154, 0.9464991225528937, 0.006377460922442298,
			0.25371618163502524, 0.6896720861245036, 0.05661173224047129}
		if !approxF64(o.Data(), want, 1e-9) {
			t.Fatalf("softmin %v want %v", o.Data(), want)
		}
	})
	t.Run("celuAlphaZeroError", func(t *testing.T) {
		x, _ := New([]float64{1, -1}, 2)
		if _, err := CELU(x, 0); err == nil {
			t.Fatal("celu alpha=0 must error")
		}
	})
}

func TestSeluCeluSoftminFD(t *testing.T) {
	t.Run("seluFD", func(t *testing.T) {
		// x=0 is a kink (central difference straddles both branches), so the
		// FD input keeps away from 0; the exact kink value is pinned below.
		runFD(t, "seluFD", []*Tensor[float64]{fdLeaf64([]float64{-1.2, -0.3, 0.4, 1.1}, 4)},
			func(ls []*Tensor[float64]) (*Tensor[float64], error) { return Selu(ls[0]) })
	})
	t.Run("celuFD", func(t *testing.T) {
		runFD(t, "celuFD", []*Tensor[float64]{fdLeaf64([]float64{-1.2, -0.3, 0.4, 1.1}, 4)},
			func(ls []*Tensor[float64]) (*Tensor[float64], error) { return CELU(ls[0], 1.5) })
	})
	t.Run("softminFD", func(t *testing.T) {
		runFD(t, "softminFD", []*Tensor[float64]{fdLeaf64([]float64{0.3, -1.1, 2.2, -0.4, 0.9}, 5)},
			func(ls []*Tensor[float64]) (*Tensor[float64], error) { return Softmin(ls[0], -1) })
	})
	t.Run("seluKinkGrad", func(t *testing.T) {
		// torch 实测（wrapper 钉值）：x=0 处 selu grad = λα = 1.7580993408473768，
		// x=-1 处 = λαe⁻¹ = 0.6467686030348141，x=1 处 = λ。
		x, _ := New([]float64{0.0, 1.0, -1.0}, 3)
		_ = x.SetRequiresGrad(true)
		o, err := Selu(x)
		if err != nil {
			t.Fatal(err)
		}
		ones, oerr := Ones[float64](o.Shape()...)
		if oerr != nil {
			t.Fatal(oerr)
		}
		if err := o.Backward(ones); err != nil {
			t.Fatal(err)
		}
		want := []float64{1.7580993408473768, 1.0507009873554805, 0.6467686030348141}
		if !approxF64(x.Grad().Data(), want, 1e-12) {
			t.Fatalf("grad %v want %v", x.Grad().Data(), want)
		}
	})
	t.Run("dualForm", func(t *testing.T) {
		x, _ := New([]float64{1, -1, 0.5}, 3)
		dualCheck(t, "Selu", func() (*Tensor[float64], error) { return Selu(x) })
		m, errM := x.Selu()
		f, errF := Selu(x)
		assertSameF64(t, "Selu bitwise", m, f, errM, errF)
		sm, errM := x.Softmin(0)
		sf, errF := Softmin(x, 0)
		assertSameF64(t, "Softmin bitwise", sm, sf, errM, errF)
	})
	t.Run("softminDimError", func(t *testing.T) {
		x, _ := New([]float64{1, -1}, 2)
		if _, err := Softmin(x, 5); err == nil {
			t.Fatal("softmin dim out of range must error")
		}
	})
}
