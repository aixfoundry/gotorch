package nn

import (
	"math"
	"slices"
	"testing"

	"github.com/aixfoundry/gotorch"
)

// Activation-more modules (torch 2.12.1 pinned forwards): Sequential wiring,
// RMSNorm parameter registration + gradient arrival, train/eval branches and
// module-level error paths.

func TestActivationMoreForward(t *testing.T) {
	x := []float32{-2, -0.5, 0, 0.7, 1.5, 3}
	runs := []struct {
		name string
		run  func() ([]float32, error)
		want []float32
	}{
		{"elu", func() ([]float32, error) {
			y, err := NewELU[float32]().Forward(mustF32(t, x, 6))
			return y.Data(), err
		}, []float32{-0.864665, -0.393469, 0, 0.7, 1.5, 3}},
		{"eluAlpha2", func() ([]float32, error) {
			e := NewELU[float32]()
			e.Alpha = 2
			y, err := e.Forward(mustF32(t, x, 6))
			return y.Data(), err
		}, []float32{-1.729329, -0.786939, 0, 0.7, 1.5, 3}},
		{"leakyReLU", func() ([]float32, error) {
			y, err := NewLeakyReLU[float32]().Forward(mustF32(t, x, 6))
			return y.Data(), err
		}, []float32{-0.02, -0.005, 0, 0.7, 1.5, 3}},
		{"leakyReLU02", func() ([]float32, error) {
			l := NewLeakyReLU[float32]()
			l.NegativeSlope = 0.2
			y, err := l.Forward(mustF32(t, x, 6))
			return y.Data(), err
		}, []float32{-0.4, -0.1, 0, 0.7, 1.5, 3}},
		{"hardtanh", func() ([]float32, error) {
			y, err := NewHardtanh[float32]().Forward(mustF32(t, x, 6))
			return y.Data(), err
		}, []float32{-1, -0.5, 0, 0.7, 1, 1}},
		{"hardsigmoid", func() ([]float32, error) {
			y, err := NewHardsigmoid[float32]().Forward(mustF32(t, x, 6))
			return y.Data(), err
		}, []float32{0.166667, 0.416667, 0.5, 0.616667, 0.75, 1}},
		{"hardswish", func() ([]float32, error) {
			y, err := NewHardswish[float32]().Forward(mustF32(t, x, 6))
			return y.Data(), err
		}, []float32{-0.333333, -0.208333, 0, 0.431667, 1.125, 3}},
		{"softplus", func() ([]float32, error) {
			y, err := NewSoftplus[float32]().Forward(mustF32(t, x, 6))
			return y.Data(), err
		}, []float32{0.126928, 0.474077, 0.693147, 1.103186, 1.701413, 3.048587}},
		{"softplusBeta2", func() ([]float32, error) {
			s := NewSoftplus[float32]()
			s.Beta, s.Threshold = 2, 3
			y, err := s.Forward(mustF32(t, x, 6))
			return y.Data(), err
		}, []float32{0.009075, 0.156631, 0.346574, 0.810209, 1.524294, 3}},
		{"softsign", func() ([]float32, error) {
			y, err := NewSoftsign[float32]().Forward(mustF32(t, x, 6))
			return y.Data(), err
		}, []float32{-0.666667, -0.333333, 0, 0.411765, 0.6, 0.75}},
		{"tanhshrink", func() ([]float32, error) {
			y, err := NewTanhshrink[float32]().Forward(mustF32(t, x, 6))
			return y.Data(), err
		}, []float32{-1.035972, -0.037883, 0, 0.095632, 0.594852, 2.004945}},
		{"mish", func() ([]float32, error) {
			y, err := NewMish[float32]().Forward(mustF32(t, x, 6))
			return y.Data(), err
		}, []float32{-0.252501, -0.220744, 0, 0.561148, 1.403378, 2.986535}},
		{"logSigmoid", func() ([]float32, error) {
			y, err := NewLogSigmoid[float32]().Forward(mustF32(t, x, 6))
			return y.Data(), err
		}, []float32{-2.126928, -0.974077, -0.693147, -0.403186, -0.201413, -0.048587}},
		{"identity", func() ([]float32, error) {
			y, err := NewIdentity[float32]().Forward(mustF32(t, x, 6))
			return y.Data(), err
		}, x},
		{"rreluEval", func() ([]float32, error) {
			r := NewRReLU[float32]()
			r.Train(false)
			y, err := r.Forward(mustF32(t, x, 6))
			return y.Data(), err
		}, []float32{-0.458333, -0.114583, 0, 0.7, 1.5, 3}},
	}
	for _, tc := range runs {
		t.Run(tc.name, func(t *testing.T) {
			got, err := tc.run()
			if err != nil {
				t.Fatal(err)
			}
			if !closeF32(got, tc.want, 2e-5) {
				t.Fatalf("%v want %v (torch 2.12.1)", got, tc.want)
			}
		})
	}
	t.Run("softmax2d", func(t *testing.T) {
		m := NewSoftmax2d[float32]()
		// torch: [1,3,2,2] 沿 C softmax（探针钉 2.12.1）。
		y, err := m.Forward(mustF32(t, []float32{1, 2, 3, 4, 0, 1, 2, 0, 5, -1, 0.5, 2}, 1, 3, 2, 2))
		if err != nil {
			t.Fatal(err)
		}
		want := []float32{0.017868, 0.705385, 0.689672, 0.866813, 0.006573, 0.259496, 0.253716, 0.015876, 0.975559, 0.035119, 0.056612, 0.11731}
		if !slices.Equal(y.Shape(), []int{1, 3, 2, 2}) || !closeF32(y.Contiguous().Data(), want, 2e-5) {
			t.Fatalf("softmax2d %v %v want %v", y.Shape(), y.Contiguous().Data(), want)
		}
	})
	t.Run("rmsnorm", func(t *testing.T) {
		r, err := NewRMSNorm[float32]([]int{4}, nil, true)
		if err != nil {
			t.Fatal(err)
		}
		y, err := r.Forward(mustF32(t, []float32{1, 2, -1, 0.5, 0, -2, 3, 1.5}, 2, 4))
		if err != nil {
			t.Fatal(err)
		}
		want := []float32{0.8, 1.6, -0.8, 0.4, 0, -1.024295, 1.536443, 0.768221}
		if !closeF32(y.Data(), want, 2e-5) {
			t.Fatalf("rmsnorm %v want %v (torch 2.12.1)", y.Data(), want)
		}
	})
	t.Run("rmsnormNoAffine", func(t *testing.T) {
		r, err := NewRMSNorm[float32]([]int{4}, nil, false)
		if err != nil {
			t.Fatal(err)
		}
		if r.ElementwiseAffine {
			t.Fatal("affine=false must have no parameters")
		}
		n := 0
		for range r.Parameters() {
			n++
		}
		if n != 0 {
			t.Fatalf("affine=false must have no parameters, got %d", n)
		}
		y, err := r.Forward(mustF32(t, []float32{1, 2, -1, 0.5, 0, -2, 3, 1.5}, 2, 4))
		if err != nil {
			t.Fatal(err)
		}
		if !closeF32(y.Data(), []float32{0.8, 1.6, -0.8, 0.4, 0, -1.024295, 1.536443, 0.768221}, 2e-5) {
			t.Fatalf("rmsnorm no-affine %v", y.Data())
		}
	})
	t.Run("rmsnormEps", func(t *testing.T) {
		eps := 1e-2
		r, err := NewRMSNorm[float32]([]int{4}, &eps, true)
		if err != nil {
			t.Fatal(err)
		}
		y, err := r.Forward(mustF32(t, []float32{1, 2, -1, 0.5, 0, -2, 3, 1.5}, 2, 4))
		if err != nil {
			t.Fatal(err)
		}
		want := []float32{0.797452, 1.594904, -0.797452, 0.398726, 0, -1.022954, 1.534431, 0.767216}
		if !closeF32(y.Data(), want, 2e-5) {
			t.Fatalf("rmsnorm eps %v want %v", y.Data(), want)
		}
	})
}

func TestActivationMoreInplace(t *testing.T) {
	t.Run("eluInplace", func(t *testing.T) {
		e := NewELU[float32]()
		e.Inplace = true
		e.Alpha = 2
		x := mustF32(t, []float32{-2, 0.7}, 2)
		y, err := e.Forward(x)
		if err != nil {
			t.Fatal(err)
		}
		want := []float32{-1.729329, 0.7}
		if y != x || !closeF32(x.Data(), want, 2e-5) {
			t.Fatalf("elu_ %v (same tensor: %v) want %v", x.Data(), y == x, want)
		}
	})
	t.Run("leakyReLUInplace", func(t *testing.T) {
		l := NewLeakyReLU[float32]()
		l.Inplace, l.NegativeSlope = true, 0.1
		x := mustF32(t, []float32{-2, 0.7}, 2)
		if _, err := l.Forward(x); err != nil {
			t.Fatal(err)
		}
		if !closeF32(x.Data(), []float32{-0.2, 0.7}, 2e-5) {
			t.Fatalf("leaky_relu_ %v want [-0.2 0.7]", x.Data())
		}
	})
	t.Run("hardtanhInplace", func(t *testing.T) {
		h := NewHardtanh[float32]()
		h.Inplace = true
		x := mustF32(t, []float32{-2, 0.7, 3}, 3)
		if _, err := h.Forward(x); err != nil {
			t.Fatal(err)
		}
		if !closeF32(x.Data(), []float32{-1, 0.7, 1}, 2e-5) {
			t.Fatalf("hardtanh_ %v", x.Data())
		}
	})
	t.Run("hardsigmoidHardswishMishInplace", func(t *testing.T) {
		x := mustF32(t, []float32{-2, 0.7}, 2)
		hs := NewHardsigmoid[float32]()
		hs.Inplace = true
		if _, err := hs.Forward(x); err != nil {
			t.Fatal(err)
		}
		if !closeF32(x.Data(), []float32{0.166667, 0.616667}, 2e-5) {
			t.Fatalf("hardsigmoid_ %v", x.Data())
		}
		x2 := mustF32(t, []float32{-4, 4}, 2)
		hw := NewHardswish[float32]()
		hw.Inplace = true
		if _, err := hw.Forward(x2); err != nil {
			t.Fatal(err)
		}
		if !closeF32(x2.Data(), []float32{0, 4}, 2e-5) {
			t.Fatalf("hardswish_ %v", x2.Data())
		}
		x3 := mustF32(t, []float32{-2, 0.7}, 2)
		mi := NewMish[float32]()
		mi.Inplace = true
		if _, err := mi.Forward(x3); err != nil {
			t.Fatal(err)
		}
		if !closeF32(x3.Data(), []float32{-0.252501, 0.561148}, 2e-5) {
			t.Fatalf("mish_ %v", x3.Data())
		}
	})
}

// TestActivationMoreGrad: RMSNorm weight registration + gradient arrival on
// both leaves (torch 2.12.1 pins), Tanhshrink/Softsign grad on the input.
func TestActivationMoreGrad(t *testing.T) {
	t.Run("rmsnormGrad", func(t *testing.T) {
		r, err := NewRMSNorm[float32]([]int{4}, nil, true)
		if err != nil {
			t.Fatal(err)
		}
		names := []string{}
		for name := range r.Parameters() {
			names = append(names, name)
		}
		if len(names) != 1 || names[0] != "weight" {
			t.Fatalf("parameters %v want [weight]", names)
		}
		w := r.Weight()
		if w == nil || !slices.Equal(w.Data(), []float32{1, 1, 1, 1}) {
			t.Fatalf("torch RMSNorm init weight ones, got %v", w)
		}
		x := mustF32(t, []float32{1, 2, -1, 0.5, 0, -2, 3, 1.5}, 2, 4)
		if err := x.SetRequiresGrad(true); err != nil {
			t.Fatal(err)
		}
		y, err := r.Forward(x)
		if err != nil {
			t.Fatal(err)
		}
		s, err := y.Sum()
		if err != nil {
			t.Fatal(err)
		}
		if err := s.Backward(nil); err != nil {
			t.Fatal(err)
		}
		// torch pins: gw=[0.8,0.575705,0.736443,1.168221]；
		// gx=[[0.48,0.16,1.12,0.64],[0.512147,0.680065,0.260272,0.38621]]。
		wantW := []float32{0.8, 0.575705, 0.736443, 1.168221}
		if gw := w.Grad(); gw == nil || !closeF32(gw.Data(), wantW, 2e-5) {
			t.Fatalf("rmsnorm gw %v want %v", gw, wantW)
		}
		wantX := []float32{0.48, 0.16, 1.12, 0.64, 0.512147, 0.680065, 0.260272, 0.38621}
		if !closeF32(x.Grad().Data(), wantX, 2e-5) {
			t.Fatalf("rmsnorm gx %v want %v", x.Grad().Data(), wantX)
		}
	})
	t.Run("tanhshrinkSoftsignGrad", func(t *testing.T) {
		x := mustF32(t, []float32{-2, -0.5, 0, 0.7, 1.5, 3}, 6)
		if err := x.SetRequiresGrad(true); err != nil {
			t.Fatal(err)
		}
		y, err := NewTanhshrink[float32]().Forward(x)
		if err != nil {
			t.Fatal(err)
		}
		s, err := y.Sum()
		if err != nil {
			t.Fatal(err)
		}
		if err := s.Backward(nil); err != nil {
			t.Fatal(err)
		}
		// d(x−tanh x)/dx = tanh²x（torch 2.12.1 探针）。
		want := make([]float32, 6)
		for i, v := range []float64{-2, -0.5, 0, 0.7, 1.5, 3} {
			th := math.Tanh(v)
			want[i] = float32(th * th)
		}
		if !closeF32(x.Grad().Data(), want, 2e-5) {
			t.Fatalf("tanhshrink gx %v want %v", x.Grad().Data(), want)
		}
		x2 := mustF32(t, []float32{-2, -0.5, 0, 0.7, 1.5, 3}, 6)
		if err := x2.SetRequiresGrad(true); err != nil {
			t.Fatal(err)
		}
		y2, err := NewSoftsign[float32]().Forward(x2)
		if err != nil {
			t.Fatal(err)
		}
		s2, err := y2.Sum()
		if err != nil {
			t.Fatal(err)
		}
		if err := s2.Backward(nil); err != nil {
			t.Fatal(err)
		}
		// d x/(1+|x|) /dx = 1/(1+|x|)²。
		want2 := make([]float32, 6)
		for i, v := range []float64{-2, -0.5, 0, 0.7, 1.5, 3} {
			d := 1 + math.Abs(v)
			want2[i] = float32(1 / (d * d))
		}
		if !closeF32(x2.Grad().Data(), want2, 2e-5) {
			t.Fatalf("softsign gx %v want %v", x2.Grad().Data(), want2)
		}
	})
}

func TestActivationMoreSequential(t *testing.T) {
	// torch pin: Identity→LeakyReLU(0.2)→Softplus→Softsign on
	// [-2,-0.5,0,0.7,1.5,3] = [0.339068,0.391874,0.409384,0.524531,0.629823,0.753].
	seq, err := NewSequential[float32](NewIdentity[float32](), func() Forwarder[float32] {
		l := NewLeakyReLU[float32]()
		l.NegativeSlope = 0.2
		return l
	}(), NewSoftplus[float32](), NewSoftsign[float32]())
	if err != nil {
		t.Fatal(err)
	}
	y, err := seq.Forward(mustF32(t, []float32{-2, -0.5, 0, 0.7, 1.5, 3}, 6))
	if err != nil {
		t.Fatal(err)
	}
	want := []float32{0.339068, 0.391874, 0.409384, 0.524531, 0.629823, 0.753}
	if !closeF32(y.Data(), want, 2e-5) {
		t.Fatalf("sequential %v want %v (torch 2.12.1)", y.Data(), want)
	}
	// Container alias shares Sequential's registry contract.
	c, err := NewContainer[float32](NewIdentity[float32](), NewSoftsign[float32]())
	if err != nil {
		t.Fatal(err)
	}
	var _ *Sequential[float32] = c
	yc, err := c.Forward(mustF32(t, []float32{-2, 3}, 2))
	if err != nil {
		t.Fatal(err)
	}
	if !closeF32(yc.Data(), []float32{-0.666667, 0.75}, 2e-5) {
		t.Fatalf("container %v", yc.Data())
	}
}

func TestActivationMoreTrainEval(t *testing.T) {
	r := NewRReLU[float32]()
	r.Train(true)
	x := mustF32(t, []float32{-2, -0.5, 0.7}, 3)
	y1, err := r.Forward(x)
	if err != nil {
		t.Fatal(err)
	}
	y2, err := r.Forward(x)
	if err != nil {
		t.Fatal(err)
	}
	// train 态逐元素采样：两次前向几乎必然不同；负半值落在 [lower,upper]·x。
	for _, y := range []*gotorch.Tensor[float32]{y1, y2} {
		d := y.Data()
		if d[0] > 0 || d[0] < -2.0/3 || d[0] > -0.25 {
			t.Fatalf("rrelu train slope out of range: %v", d[0])
		}
		if d[2] != 0.7 {
			t.Fatalf("rrelu positive passthrough: %v", d)
		}
	}
	if y1.Data()[0] == y2.Data()[0] {
		t.Fatalf("rrelu train samples identical: %v vs %v", y1.Data(), y2.Data())
	}
	// eval 态 slope=(lower+upper)/2：直接钉 0.458333。
	r.Train(false)
	ye, err := r.Forward(x)
	if err != nil {
		t.Fatal(err)
	}
	if !closeF32(ye.Data(), []float32{-0.458333, -0.114583, 0.7}, 2e-5) {
		t.Fatalf("rrelu eval %v", ye.Data())
	}
}

func TestActivationMoreErrors(t *testing.T) {
	if _, err := NewRMSNorm[float32](nil, nil, true); err == nil {
		t.Fatal("rmsnorm empty normalizedShape must error")
	}
	r, err := NewRMSNorm[float32]([]int{4}, nil, true)
	if err != nil {
		t.Fatal(err)
	}
	if _, err := r.Forward(mustF32(t, make([]float32, 6), 2, 3)); err == nil {
		t.Fatal("rmsnorm shape mismatch must error")
	}
	if _, err := NewSoftmax2d[float32]().Forward(mustF32(t, make([]float32, 6), 2, 3)); err == nil {
		t.Fatal("softmax2d non-4D must error")
	}
	if _, err := gotorch.New([]float32{}, 0); err == nil {
		t.Log("empty tensor construction rejected upstream")
	}
	// inplace 激活打图上张量必须报 ErrInplaceGrad（inplaceGuard）。
	l := NewLeakyReLU[float32]()
	l.Inplace = true
	x := mustF32(t, []float32{-2, 0.7}, 2)
	if err := x.SetRequiresGrad(true); err != nil {
		t.Fatal(err)
	}
	if _, err := l.Forward(x); err == nil {
		t.Fatal("inplace activation on grad tensor must error")
	}
	// RReLU train+inplace 无反向价值，拒绝。
	rr := NewRReLU[float32]()
	rr.Inplace = true
	rr.Train(true)
	if _, err := rr.Forward(mustF32(t, []float32{-2}, 1)); err == nil {
		t.Fatal("RReLU train inplace must error")
	}
	// Softplus β≤0 拒绝。
	sp := NewSoftplus[float32]()
	sp.Beta = 0
	if _, err := sp.Forward(mustF32(t, []float32{1}, 1)); err == nil {
		t.Fatal("softplus beta 0 must error")
	}
}
