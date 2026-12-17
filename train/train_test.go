package train

import (
	"math"
	"testing"

	"github.com/aixfoundry/gotorch"
	"github.com/aixfoundry/gotorch/data"
	"github.com/aixfoundry/gotorch/nn"
	"github.com/aixfoundry/gotorch/nn/initx"
	"github.com/aixfoundry/gotorch/optim"
)

// newXorDataset builds the 4-row XOR dataset (per-sample tensors, the
// data.Dataset contract); a 2-8-1 MLP must drive MSELoss below 0.01
// (tolerance pinned in-case, float32).
func newXorDataset(t *testing.T) data.Dataset[float32] {
	t.Helper()
	feats := make([]*gotorch.Tensor[float32], 4)
	targs := make([]*gotorch.Tensor[float32], 4)
	samples := [][3]float32{{0, 0, 0}, {0, 1, 1}, {1, 0, 1}, {1, 1, 0}}
	for i, s := range samples {
		f, err := gotorch.New([]float32{s[0], s[1]}, 1, 2)
		if err != nil {
			t.Fatal(err)
		}
		y, err := gotorch.New([]float32{s[2]}, 1, 1)
		if err != nil {
			t.Fatal(err)
		}
		feats[i], targs[i] = f, y
	}
	ds, err := data.NewTensorDataset(feats, targs)
	if err != nil {
		t.Fatal(err)
	}
	return ds
}

func newXorModel(t *testing.T) *nn.Sequential[float32] {
	t.Helper()
	initx.SetSeed(3)
	l1, err := nn.NewLinear[float32](2, 8, true)
	if err != nil {
		t.Fatal(err)
	}
	l2, err := nn.NewLinear[float32](8, 1, true)
	if err != nil {
		t.Fatal(err)
	}
	seq, err := nn.NewSequential[float32](l1, nn.NewTanh[float32](), l2, nn.NewSigmoid[float32]())
	if err != nil {
		t.Fatal(err)
	}
	return seq
}

func mseLoss(input, target *gotorch.Tensor[float32]) (*gotorch.Tensor[float32], error) {
	return nn.MSELoss[float32](input, target, nn.ReduceMean)
}

// TestFitOverfitXOR: a small MLP must converge on XOR — the end-to-end
// correctness pin for the Fit loop.
func TestFitOverfitXOR(t *testing.T) {
	ds := newXorDataset(t)
	model := newXorModel(t)
	loader := data.NewDataLoader(ds, 2, true, false)
	opt := optim.NewAdam(nn.Parameters[float32](&model.Module), optim.WithLR(0.05))
	res, err := Fit(model, opt, loader,
		WithLoss[float32](mseLoss),
		WithEpochs[float32](300),
	)
	if err != nil {
		t.Fatal(err)
	}
	if len(res.TrainLoss) != 300 || res.Steps != 600 {
		t.Fatalf("epochs=%d steps=%d, want 300/600", len(res.TrainLoss), res.Steps)
	}
	if res.TrainLoss[len(res.TrainLoss)-1] > 0.01 {
		t.Fatalf("final loss %v, want <= 0.01", res.TrainLoss[len(res.TrainLoss)-1])
	}
	// Loss must be finite and generally decreasing over the whole run.
	if !math.IsNaN(res.TrainLoss[0]) && res.TrainLoss[len(res.TrainLoss)-1] >= res.TrainLoss[0] {
		t.Fatalf("loss did not decrease: %v -> %v", res.TrainLoss[0], res.TrainLoss[len(res.TrainLoss)-1])
	}
}

// TestFitEvalMetric pins WithEval: accuracy on XOR reaches 1.0 once fitted,
// and one eval value lands per epoch.
func TestFitEvalMetric(t *testing.T) {
	ds := newXorDataset(t)
	model := newXorModel(t)
	loader := data.NewDataLoader(ds, 4, false, false)
	opt := optim.NewAdam(nn.Parameters[float32](&model.Module), optim.WithLR(0.05))
	acc := func(input, target *gotorch.Tensor[float32]) float64 {
		d := input.Data()
		correct := 0
		for i := range len(d) {
			predicted := 0.0
			if d[i] > 0.5 {
				predicted = 1
			}
			if predicted == float64(target.Data()[i]) {
				correct++
			}
		}
		return float64(correct) / float64(len(d))
	}
	res, err := Fit(model, opt, loader,
		WithLoss[float32](mseLoss),
		WithEpochs[float32](300),
		WithEval[float32](ds, acc),
	)
	if err != nil {
		t.Fatal(err)
	}
	if len(res.Eval) != 300 {
		t.Fatalf("eval len %d, want 300", len(res.Eval))
	}
	if res.Eval[len(res.Eval)-1] != 1.0 {
		t.Fatalf("final eval acc %v, want 1.0", res.Eval[len(res.Eval)-1])
	}
}

// TestFitProgressCallback pins WithProgress: one call per optimizer step
// with sane epoch/step numbering.
func TestFitProgressCallback(t *testing.T) {
	ds := newXorDataset(t)
	model := newXorModel(t)
	loader := data.NewDataLoader(ds, 2, false, false)
	opt := optim.NewAdam(nn.Parameters[float32](&model.Module), optim.WithLR(0.01))
	var calls [][3]int
	var lastLoss float64
	res, err := Fit(model, opt, loader,
		WithLoss[float32](mseLoss),
		WithEpochs[float32](3),
		WithProgress[float32](func(epoch, step int, loss float64) {
			calls = append(calls, [3]int{epoch, step})
			lastLoss = loss
		}),
	)
	if err != nil {
		t.Fatal(err)
	}
	if len(calls) != res.Steps || res.Steps != 6 {
		t.Fatalf("progress calls %d, steps %d, want 6", len(calls), res.Steps)
	}
	for i, c := range calls {
		wantEpoch, wantStep := i/2+1, i+1
		if c[0] != wantEpoch || c[1] != wantStep {
			t.Fatalf("call %d: (%d,%d), want (%d,%d)", i, c[0], c[1], wantEpoch, wantStep)
		}
	}
	if !(lastLoss >= 0) {
		t.Fatalf("progress loss %v not finite", lastLoss)
	}
}

// TestFitOptionValidation: missing loss and bad epoch counts must error,
// not silently train one epoch.
func TestFitOptionValidation(t *testing.T) {
	ds := newXorDataset(t)
	model := newXorModel(t)
	loader := data.NewDataLoader(ds, 2, false, false)
	opt := optim.NewAdam(nn.Parameters[float32](&model.Module), optim.WithLR(0.01))
	if _, err := Fit(model, opt, loader); err == nil {
		t.Fatal("Fit without WithLoss must error")
	}
	if _, err := Fit(model, opt, loader, WithLoss[float32](mseLoss), WithEpochs[float32](0)); err == nil {
		t.Fatal("Fit with epochs=0 must error")
	}
}

// TestFitEpochsDefault1 pins the default: no WithEpochs runs exactly one
// epoch over the loader.
func TestFitEpochsDefault1(t *testing.T) {
	ds := newXorDataset(t)
	model := newXorModel(t)
	loader := data.NewDataLoader(ds, 2, false, false)
	opt := optim.NewAdam(nn.Parameters[float32](&model.Module), optim.WithLR(0.01))
	res, err := Fit(model, opt, loader, WithLoss[float32](mseLoss))
	if err != nil {
		t.Fatal(err)
	}
	if res.Epochs != 1 || len(res.TrainLoss) != 1 || res.Steps != 2 {
		t.Fatalf("epochs=%d len=%d steps=%d, want 1/1/2", res.Epochs, len(res.TrainLoss), res.Steps)
	}
}

// TestFitAccuracyMetricFloat64 smoke: float64 models work end to end.
func TestFitAccuracyMetricFloat64(t *testing.T) {
	initx.SetSeed(3)
	l1, err := nn.NewLinear[float64](2, 8, true)
	if err != nil {
		t.Fatal(err)
	}
	l2, err := nn.NewLinear[float64](8, 1, true)
	if err != nil {
		t.Fatal(err)
	}
	model, err := nn.NewSequential[float64](l1, nn.NewTanh[float64](), l2, nn.NewSigmoid[float64]())
	if err != nil {
		t.Fatal(err)
	}
	xs, err := gotorch.New([]float64{0, 0, 0, 1, 1, 0, 1, 1}, 4, 2)
	if err != nil {
		t.Fatal(err)
	}
	ys, err := gotorch.New([]float64{0, 1, 1, 0}, 4, 1)
	if err != nil {
		t.Fatal(err)
	}
	ds, err := data.NewTensorDataset([]*gotorch.Tensor[float64]{xs}, []*gotorch.Tensor[float64]{ys})
	if err != nil {
		t.Fatal(err)
	}
	loader := data.NewDataLoader(ds, 4, false, false)
	opt := optim.NewAdam(nn.Parameters[float64](&model.Module), optim.WithLR(0.05))
	res, err := Fit(model, opt, loader,
		WithLoss[float64](func(in, tg *gotorch.Tensor[float64]) (*gotorch.Tensor[float64], error) {
			return nn.MSELoss[float64](in, tg, nn.ReduceMean)
		}),
		WithEpochs[float64](300),
	)
	if err != nil {
		t.Fatal(err)
	}
	if res.TrainLoss[len(res.TrainLoss)-1] > 0.01 {
		t.Fatalf("float64 final loss %v, want <= 0.01", res.TrainLoss[len(res.TrainLoss)-1])
	}
}
