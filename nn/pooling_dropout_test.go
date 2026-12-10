package nn

import (
	"math"
	"slices"
	"testing"

	"github.com/aixfoundry/gotorch"
	"github.com/aixfoundry/gotorch/nn/initx"
)

// Pool1d family + dropout family modules: forward hand-checks (torch 2.12.1
// pinned), train/eval branches, gradient arrival and module error paths.

func TestPool1dModules(t *testing.T) {
	t.Run("maxPool1dPinned", func(t *testing.T) {
		// torch: nn.MaxPool1d(3, 2)([[[1.5,-0.7,2.2,0.8,3.3,-2.4,1.1,0.5]]])
		// = [2.2, 3.3, 3.3]
		m, err := NewMaxPool1d[float32](3, 2, 0)
		if err != nil {
			t.Fatal(err)
		}
		o, err := m.Forward(mustF32(t, []float32{1.5, -0.7, 2.2, 0.8, 3.3, -2.4, 1.1, 0.5}, 1, 1, 8))
		if err != nil {
			t.Fatal(err)
		}
		if !closeF32(o.Data(), []float32{2.2, 3.3, 3.3}, 1e-6) {
			t.Fatalf("maxpool1d %v", o.Data())
		}
	})
	t.Run("maxPool1dWithIndicesPinned", func(t *testing.T) {
		// torch: F.max_pool1d_with_indices(x, 3, 2) → idx [2, 4, 4]
		m, err := NewMaxPool1dWithIndices[float32](3, 2, 0)
		if err != nil {
			t.Fatal(err)
		}
		o, idx, err := m.Forward(mustF32(t, []float32{1.5, -0.7, 2.2, 0.8, 3.3, -2.4, 1.1, 0.5}, 1, 1, 8))
		if err != nil {
			t.Fatal(err)
		}
		if !closeF32(o.Data(), []float32{2.2, 3.3, 3.3}, 1e-6) {
			t.Fatalf("out %v", o.Data())
		}
		if !slices.Equal(idx.Data(), []int64{2, 4, 4}) {
			t.Fatalf("idx %v want [2 4 4]", idx.Data())
		}
	})
	t.Run("avgPool1dPinned", func(t *testing.T) {
		// torch: nn.AvgPool1d(3, 2, 0, count_include_pad=True) = [1.0, 2.1, 2/3]
		m, err := NewAvgPool1d[float64](3, 2, 0, true, false)
		if err != nil {
			t.Fatal(err)
		}
		x, _ := gotorch.New([]float64{1.5, -0.7, 2.2, 0.8, 3.3, -2.4, 1.1, 0.5}, 1, 1, 8)
		o, err := m.Forward(x)
		if err != nil {
			t.Fatal(err)
		}
		want := []float64{1.0, 2.1, 2.0 / 3.0}
		for i := range want {
			if math.Abs(float64(o.Data()[i])-want[i]) > 1e-12 {
				t.Fatalf("avgpool1d[%d] %v want %v", i, o.Data()[i], want[i])
			}
		}
	})
	t.Run("avgPool1dCeilModePinned", func(t *testing.T) {
		// torch: nn.AvgPool1d(2, 2, 0, ceil_mode=True) on arange(1..7)
		// = [1.5, 3.5, 5.5, 7.0]（末窗按实际大小 1 位计）
		m, err := NewAvgPool1d[float64](2, 2, 0, true, true)
		if err != nil {
			t.Fatal(err)
		}
		x, _ := gotorch.New([]float64{1, 2, 3, 4, 5, 6, 7}, 1, 1, 7)
		o, err := m.Forward(x)
		if err != nil {
			t.Fatal(err)
		}
		want := []float64{1.5, 3.5, 5.5, 7.0}
		for i := range want {
			if math.Abs(float64(o.Data()[i])-want[i]) > 1e-12 {
				t.Fatalf("ceil avgpool1d[%d] %v want %v", i, o.Data()[i], want[i])
			}
		}
	})
	t.Run("adaptiveAvgPinned", func(t *testing.T) {
		// torch: nn.AdaptiveAvgPool1d(5) on arange(12) = [1, 3, 5.5, 8, 10]
		m, err := NewAdaptiveAvgPool1d[float64](5)
		if err != nil {
			t.Fatal(err)
		}
		x, _ := gotorch.New([]float64{0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11}, 1, 1, 12)
		o, err := m.Forward(x)
		if err != nil {
			t.Fatal(err)
		}
		want := []float64{1, 3, 5.5, 8, 10}
		for i := range want {
			if math.Abs(float64(o.Data()[i])-want[i]) > 1e-12 {
				t.Fatalf("adapavg1d[%d] %v want %v", i, o.Data()[i], want[i])
			}
		}
	})
	t.Run("adaptiveMaxPinned", func(t *testing.T) {
		// torch: nn.AdaptiveMaxPool1d(5) on arange(12) = [2, 4, 7, 9, 11]
		m, err := NewAdaptiveMaxPool1d[float64](5)
		if err != nil {
			t.Fatal(err)
		}
		x, _ := gotorch.New([]float64{0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11}, 1, 1, 12)
		o, err := m.Forward(x)
		if err != nil {
			t.Fatal(err)
		}
		want := []float64{2, 4, 7, 9, 11}
		for i := range want {
			if math.Abs(float64(o.Data()[i])-want[i]) > 1e-12 {
				t.Fatalf("adapmax1d[%d] %v want %v", i, o.Data()[i], want[i])
			}
		}
	})
	t.Run("errors", func(t *testing.T) {
		if _, err := NewMaxPool1d[float32](0, 2, 0); err == nil {
			t.Fatal("maxpool1d kernel 0 must error")
		}
		if _, err := NewAvgPool1d[float32](0, 2, 0, true, false); err == nil {
			t.Fatal("avgpool1d kernel 0 must error")
		}
		if _, err := NewAdaptiveAvgPool1d[float32](0); err == nil {
			t.Fatal("adaptive output 0 must error")
		}
		if _, err := NewAdaptiveMaxPool1d[float32](0); err == nil {
			t.Fatal("adaptive max output 0 must error")
		}
	})
	t.Run("gradArrival", func(t *testing.T) {
		// 梯度经模块图回传：adaptive avg 12→3（每窗 4 位，grad = 1/4·g）
		m, err := NewAdaptiveAvgPool1d[float64](3)
		if err != nil {
			t.Fatal(err)
		}
		x, _ := gotorch.Ones[float64](1, 1, 12)
		if err := x.SetRequiresGrad(true); err != nil {
			t.Fatal(err)
		}
		o, err := m.Forward(x)
		if err != nil {
			t.Fatal(err)
		}
		ones, err := gotorch.Ones[float64](o.Shape()...)
		if err != nil {
			t.Fatal(err)
		}
		if err := o.Backward(ones); err != nil {
			t.Fatal(err)
		}
		g := x.Grad()
		if g == nil {
			t.Fatal("no grad")
		}
		if math.Abs(float64(g.Data()[0])-0.25) > 1e-12 {
			t.Fatalf("adaptive avg grad %v want 0.25", g.Data())
		}
	})
}

func TestDropoutFamilyModules(t *testing.T) {
	t.Run("dropout1dChannelWise", func(t *testing.T) {
		// train：整通道置零或缩放 2（[N,C,L] 和 = 10 或 0）
		initx.SetSeed(11)
		d, err := NewDropout1d[float32](0.5)
		if err != nil {
			t.Fatal(err)
		}
		d.Train(true)
		x, _ := gotorch.Ones[float32](2, 4, 5)
		o, err := d.Forward(x)
		if err != nil {
			t.Fatal(err)
		}
		sums := make([]float32, 8)
		for i, v := range o.Data() {
			sums[i/5] += v
		}
		for _, s := range sums {
			if s != 0 && s != 10 {
				t.Fatalf("plane sum %v neither 0 nor 10", s)
			}
		}
	})
	t.Run("evalIdentity", func(t *testing.T) {
		check := func(name string, m interface {
			Forward(*gotorch.Tensor[float32]) (*gotorch.Tensor[float32], error)
			Train(bool)
		}, x *gotorch.Tensor[float32]) {
			t.Helper()
			m.Train(false)
			o, err := m.Forward(x)
			if err != nil {
				t.Fatalf("%s eval: %v", name, err)
			}
			if !slices.Equal(o.Data(), x.Data()) {
				t.Fatalf("%s eval must be identity, got %v", name, o.Data())
			}
		}
		x3, _ := gotorch.New([]float32{1, -2, 3, -4, 5, -6}, 1, 2, 3)
		d1, _ := NewDropout1d[float32](0.5)
		check("dropout1d", d1, x3)
		d2, _ := NewDropout2d[float32](0.5)
		check("dropout2d", d2, x3)
		x4, _ := gotorch.New([]float32{1, -2, 3, -4, 5, -6, 7, -8}, 1, 2, 2, 2)
		d3, _ := NewDropout3d[float32](0.5)
		check("dropout3d", d3, x4)
		ad, _ := NewAlphaDropout[float32](0.5)
		check("alphaDropout", ad, x3)
		fad, _ := NewFeatureAlphaDropout[float32](0.5)
		check("featureAlphaDropout", fad, x3)
	})
	t.Run("alphaDropoutPinned", func(t *testing.T) {
		// torch alpha_dropout p=0.5 常数：α′=-1.7580993408473768（f64 op 顺序），
		// scale=0.8864048946659319, shift=0.7791939305180315（f32 量化）。
		// 输出只落在 {scale·x+shift, scale·α′+shift} 两值上。
		initx.SetSeed(3)
		d, _ := NewAlphaDropout[float32](0.5)
		d.Train(true)
		x, _ := gotorch.New([]float32{1, -2, 3, -4, 0.5, -0.5}, 2, 3)
		o, err := d.Forward(x)
		if err != nil {
			t.Fatal(err)
		}
		kept := float32(float64(1)*0.8864048946659319 + 0.7791939305180315)
		dropped := float32(-1.7580993408473766*0.8864048946659319 + 0.7791939305180315)
		for i, v := range o.Data() {
			xv := []float32{1, -2, 3, -4, 0.5, -0.5}[i]
			wantK := float32(float64(xv)*0.8864048946659319 + 0.7791939305180315)
			if v != wantK && v != dropped {
				t.Fatalf("out[%d]=%v neither kept %v nor dropped %v", i, v, wantK, kept)
			}
		}
	})
	t.Run("alphaDropoutMeanVar", func(t *testing.T) {
		// selu 自归一化：标准化输入 train 后均值≈0 方差≈1（统计容差）
		initx.SetSeed(5)
		d, _ := NewAlphaDropout[float64](0.25)
		d.Train(true)
		x, _ := gotorch.Randn[float64](20000)
		o, err := d.Forward(x)
		if err != nil {
			t.Fatal(err)
		}
		var m, m2 float64
		for _, v := range o.Data() {
			m += float64(v)
			m2 += float64(v) * float64(v)
		}
		m /= 20000
		variance := m2/20000 - m*m
		if math.Abs(m) > 0.05 || variance < 0.85 || variance > 1.15 {
			t.Fatalf("train stats mean %v var %v (want ≈0/≈1)", m, variance)
		}
	})
	t.Run("featureAlphaDropoutChannelWise", func(t *testing.T) {
		// 通道级：每个 (n,c) 平面整体保留（=scale·1+shift）或整体 α′ 饱和
		initx.SetSeed(5)
		d, _ := NewFeatureAlphaDropout[float64](0.5)
		d.Train(true)
		x, _ := gotorch.Ones[float64](1, 2, 3, 4)
		o, err := d.Forward(x)
		if err != nil {
			t.Fatal(err)
		}
		for c := range 2 {
			first := float64(o.Data()[c*12])
			var keptV float64 = 0.8864048946659319
			var droppedV float64 = -1.7580993408473766
			var shiftV float64 = 0.7791939305180315
			kept := keptV + shiftV
			dropped := droppedV*0.8864048946659319 + shiftV
			if first != kept && first != dropped {
				t.Fatalf("channel value %v", first)
			}
			for i := c * 12; i < (c+1)*12; i++ {
				if float64(o.Data()[i]) != first {
					t.Fatalf("channel %d not uniform at %d", c, i)
				}
			}
		}
	})
	t.Run("gradArrival", func(t *testing.T) {
		initx.SetSeed(4)
		d, _ := NewDropout2d[float32](0.5)
		d.Train(true)
		x, _ := gotorch.Ones[float32](1, 2, 2, 2)
		if err := x.SetRequiresGrad(true); err != nil {
			t.Fatal(err)
		}
		o, err := d.Forward(x)
		if err != nil {
			t.Fatal(err)
		}
		ones, err := gotorch.Ones[float32](o.Shape()...)
		if err != nil {
			t.Fatal(err)
		}
		if err := o.Backward(ones); err != nil {
			t.Fatal(err)
		}
		g := x.Grad()
		if g == nil {
			t.Fatal("no grad")
		}
		for i := range o.Data() {
			ov, gv := o.Data()[i], g.Data()[i]
			if ov == 0 && gv != 0 {
				t.Fatalf("dropped channel received grad at %d", i)
			}
			if ov != 0 && gv != 2 {
				t.Fatalf("survivor grad %v at %d want 2", gv, i)
			}
		}
	})
	t.Run("errors", func(t *testing.T) {
		if _, err := NewDropout1d[float32](1.0); err == nil {
			t.Fatal("p=1 must error")
		}
		if _, err := NewDropout2d[float32](-0.1); err == nil {
			t.Fatal("p<0 must error")
		}
		if _, err := NewAlphaDropout[float32](1.0); err == nil {
			t.Fatal("alpha dropout p=1 must error")
		}
		if _, err := NewFeatureAlphaDropout[float32](1.0); err == nil {
			t.Fatal("feature alpha dropout p=1 must error")
		}
		d2, _ := NewDropout2d[float32](0.5)
		d2.Train(true)
		if _, err := d2.Forward(mustF32(t, []float32{1, 2}, 2)); err == nil {
			t.Fatal("dropout2d rank-2 must error")
		}
		d3, _ := NewDropout3d[float32](0.5)
		d3.Train(true)
		if _, err := d3.Forward(mustF32(t, []float32{1, 2, 3, 4}, 2, 2)); err == nil {
			t.Fatal("dropout3d rank-2 must error")
		}
		d1, _ := NewDropout1d[float32](0.5)
		d1.Train(true)
		if _, err := d1.Forward(mustF32(t, []float32{1, 2, 3, 4}, 2, 2)); err == nil {
			t.Fatal("dropout1d rank-2 must error")
		}
		fad, _ := NewFeatureAlphaDropout[float32](0.5)
		fad.Train(true)
		if _, err := fad.Forward(mustF32(t, []float32{1, 2, 3, 4}, 4)); err == nil {
			t.Fatal("feature alpha dropout rank-1 must error")
		}
	})
	t.Run("seluSoftminModules", func(t *testing.T) {
		// torch: nn.SELU()([-2,-1,-0.5,0,0.5,1,2]) 钉值同根算子
		s := NewSelu[float64]()
		x, _ := gotorch.New([]float64{-2.0, -1.0, -0.5, 0.0, 0.5, 1.0, 2.0}, 7)
		o, err := s.Forward(x)
		if err != nil {
			t.Fatal(err)
		}
		want := []float64{-1.5201664685956948, -1.1113307378125625, -0.6917581878028713, 0.0,
			0.5253504936777402, 1.0507009873554805, 2.101401974710961}
		for i := range want {
			if math.Abs(float64(o.Data()[i])-want[i]) > 1e-12 {
				t.Fatalf("selu[%d] %v want %v", i, o.Data()[i], want[i])
			}
		}
		// torch: nn.Softmin(dim=-1) 钉值同根算子
		sm := NewSoftmin[float64](-1)
		o, err = sm.Forward(x)
		if err != nil {
			t.Fatal(err)
		}
		wantSm := []float64{0.5328977525336415, 0.19604212740359359, 0.11890556086556975,
			0.07211986827529471, 0.04374291128340272, 0.02653141683847345, 0.009760362800024206}
		for i := range wantSm {
			if math.Abs(float64(o.Data()[i])-wantSm[i]) > 1e-9 {
				t.Fatalf("softmin[%d] %v want %v", i, o.Data()[i], wantSm[i])
			}
		}
	})
}
