package nn

import (
	"math"
	"testing"

	"github.com/aixfoundry/gotorch"
)

// Loss hand-checks (P3 spec: fixed expectations, float32 tol 1e-5) plus
// reduction variants and one backward sanity per fused loss.
func TestLosses(t *testing.T) {
	t.Run("mse", func(t *testing.T) {
		x, _ := gotorch.New([]float32{1, 2, 3, 4}, 2, 2)
		y, _ := gotorch.New([]float32{0, 2, 3, 2}, 2, 2)
		// element diffs: 1,0,0,2 → squares 1,0,0,4
		m, err := MSELoss(x, y, ReduceMean)
		if err != nil {
			t.Fatal(err)
		}
		if v, _ := m.Item(); absF32(v, 1.25) > 1e-5 {
			t.Fatalf("mean %v want 1.25", v)
		}
		s, _ := MSELoss(x, y, ReduceSum)
		if v, _ := s.Item(); absF32(v, 5) > 1e-5 {
			t.Fatalf("sum %v want 5", v)
		}
		nv, _ := MSELoss(x, y, ReduceNone)
		want := []float32{1, 0, 0, 4}
		for i := range want {
			if absF32(nv.Data()[i], want[i]) > 1e-5 {
				t.Fatalf("none[%d]=%v want %v", i, nv.Data()[i], want[i])
			}
		}
		// backward: d mean/dx = 2(x−y)/4 = [0.5, 0, 0, 1]
		x2, _ := gotorch.New([]float32{1, 2, 3, 4}, 2, 2)
		_ = x2.SetRequiresGrad(true)
		y2, _ := gotorch.New([]float32{0, 2, 3, 2}, 2, 2)
		l, _ := MSELoss(x2, y2, ReduceMean)
		if err := l.Backward(nil); err != nil {
			t.Fatal(err)
		}
		wantG := []float32{0.5, 0, 0, 1}
		for i := range wantG {
			if absF32(x2.Grad().Data()[i], wantG[i]) > 1e-5 {
				t.Fatalf("grad[%d]=%v want %v", i, x2.Grad().Data()[i], wantG[i])
			}
		}
	})

	t.Run("l1", func(t *testing.T) {
		x, _ := gotorch.New([]float32{1, -2}, 2)
		y, _ := gotorch.New([]float32{3, -3}, 2)
		m, err := L1Loss(x, y, ReduceMean)
		if err != nil {
			t.Fatal(err)
		}
		if v, _ := m.Item(); absF32(v, 1.5) > 1e-5 { // (2+1)/2
			t.Fatalf("l1 mean %v want 1.5", v)
		}
	})

	t.Run("bceWithLogits", func(t *testing.T) {
		// x=[1, -1], y=[1, 0]: loss = log(1+e^-1) + log(1+e^-1) = 2·0.31326169
		x, _ := gotorch.New([]float32{1, -1}, 2)
		y, _ := gotorch.New([]float32{1, 0}, 2)
		l, err := BCEWithLogitsLoss(x, y, ReduceMean)
		if err != nil {
			t.Fatal(err)
		}
		want := float32(math.Log(1 + math.Exp(-1)))
		if v, _ := l.Item(); absF32(v, want) > 1e-5 {
			t.Fatalf("bce %v want %v", v, want)
		}
		// huge logit must not overflow (numerical stability)
		xh, _ := gotorch.New([]float32{1000, -1000}, 2)
		yh, _ := gotorch.New([]float32{1, 0}, 2)
		lh, err := BCEWithLogitsLoss(xh, yh, ReduceMean)
		if err != nil {
			t.Fatal(err)
		}
		if v, _ := lh.Item(); v != 0 {
			t.Fatalf("stable bce %v want 0", v)
		}
		// backward = (σ(x) − y)/2 = [(σ(1)−1)/2, σ(−1)/2]
		xg, _ := gotorch.New([]float32{1, -1}, 2)
		_ = xg.SetRequiresGrad(true)
		yg, _ := gotorch.New([]float32{1, 0}, 2)
		lg, _ := BCEWithLogitsLoss(xg, yg, ReduceMean)
		if err := lg.Backward(nil); err != nil {
			t.Fatal(err)
		}
		s1 := float32(1 / (1 + math.Exp(-1)))
		wantG := []float32{(s1 - 1) / 2, (1 - s1) / 2} // σ(−1) = 1−σ(1)
		for i := range wantG {
			if absF32(xg.Grad().Data()[i], wantG[i]) > 1e-6 {
				t.Fatalf("bce grad[%d]=%v want %v", i, xg.Grad().Data()[i], wantG[i])
			}
		}
	})

	t.Run("crossEntropy", func(t *testing.T) {
		// logits [[1,2,3],[1,0,0]], targets [2,0]
		x, _ := gotorch.New([]float32{1, 2, 3, 1, 0, 0}, 2, 3)
		// row0: logZ = 3 + log(1+e^-1+e^-2); loss = logZ − 3 = 0.4076060
		// row1: logZ = 1 + log(1+2e^-1) = 1.5514447; loss = 0.5514447
		row1 := math.Log(1 + 2*math.Exp(-1))
		wantMean := (math.Log(1+math.Exp(-1)+math.Exp(-2)) + row1) / 2
		l, err := CrossEntropyLoss(x, []int64{2, 0}, ReduceMean)
		if err != nil {
			t.Fatal(err)
		}
		if v, _ := l.Item(); absF32(v, float32(wantMean)) > 1e-5 {
			t.Fatalf("ce mean %v want %v", v, wantMean)
		}
		ls, _ := CrossEntropyLoss(x, []int64{2, 0}, ReduceSum)
		if v, _ := ls.Item(); absF32(v, float32(wantMean*2)) > 1e-5 {
			t.Fatalf("ce sum %v want %v", v, wantMean*2)
		}
		ln, _ := CrossEntropyLoss(x, []int64{2, 0}, ReduceNone)
		wants := []float64{math.Log(1 + math.Exp(-1) + math.Exp(-2)), row1}
		for i := range wants {
			if absF32(ln.Data()[i], float32(wants[i])) > 1e-5 {
				t.Fatalf("ce none[%d]=%v want %v", i, ln.Data()[i], wants[i])
			}
		}
		// large logits stay finite: loss = log(e^-1+1+e^1) ≈ 1.4076
		xl, _ := gotorch.New([]float32{1000, 1001, 1002}, 1, 3)
		ll, err := CrossEntropyLoss(xl, []int64{1}, ReduceMean)
		if err != nil {
			t.Fatal(err)
		}
		if v, _ := ll.Item(); math.IsNaN(float64(v)) || absF32(v, 1.407606) > 1e-3 {
			t.Fatalf("stable ce %v, want ≈ 1.4076", v)
		}
		// backward: softmax(x) − onehot(y) over batch, /N for mean.
		xg, _ := gotorch.New([]float32{1, 2, 3, 1, 0, 0}, 2, 3)
		_ = xg.SetRequiresGrad(true)
		lg, _ := CrossEntropyLoss(xg, []int64{2, 0}, ReduceMean)
		if err := lg.Backward(nil); err != nil {
			t.Fatal(err)
		}
		g := xg.Grad().Data()
		// row0 softmax: [0.09003, 0.24473, 0.66524]; minus onehot at 2
		// row1 softmax: [0.57612, 0.21194, 0.21194]; minus onehot at 0
		// all divided by 2
		softmax := func(row []float64) []float64 {
			mx := row[0]
			for _, v := range row {
				mx = math.Max(mx, v)
			}
			var sum float64
			for i := range row {
				row[i] = math.Exp(row[i] - mx)
				sum += row[i]
			}
			for i := range row {
				row[i] /= sum
			}
			return row
		}
		r0 := softmax([]float64{1, 2, 3})
		r1 := softmax([]float64{1, 0, 0})
		wantGs := []float64{r0[0] / 2, r0[1] / 2, (r0[2] - 1) / 2, (r1[0] - 1) / 2, r1[1] / 2, r1[2] / 2}
		for i, w := range wantGs {
			if absF32(g[i], float32(w)) > 1e-6 {
				t.Fatalf("ce grad[%d]=%v want %v", i, g[i], w)
			}
		}
	})

	t.Run("ceTargetValidation", func(t *testing.T) {
		x, _ := gotorch.New([]float32{1, 2}, 1, 2)
		if _, err := CrossEntropyLoss(x, []int64{5}, ReduceMean); err == nil {
			t.Fatal("out-of-range target must error")
		}
		if _, err := CrossEntropyLoss(x, []int64{}, ReduceMean); err == nil {
			t.Fatal("wrong target count must error")
		}
	})
}
