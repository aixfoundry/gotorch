// Command train_mlp is the end-to-end MLP smoke example: synthetic 2-D
// Gaussian clusters (pure stdlib, deterministic seed) → Linear(2,32) → GELU
// → Linear(32,3) → CrossEntropyLoss → Adam, driven by train.Fit (the
// packaged ZeroGrad → forward → loss → Backward → Step loop; the raw
// handwritten version lives in git history of this file).
//
// Usage:
//
//	go run ./examples/train_mlp
package main

import (
	"fmt"
	"math/rand/v2"
	"os"

	"github.com/aixfoundry/gotorch"
	"github.com/aixfoundry/gotorch/data"
	"github.com/aixfoundry/gotorch/nn"
	"github.com/aixfoundry/gotorch/nn/initx"
	"github.com/aixfoundry/gotorch/onnx"
	"github.com/aixfoundry/gotorch/optim"
	"github.com/aixfoundry/gotorch/train"
)

const samplesPerClass = 100

func main() {
	acc, err := runTraining(200)
	if err != nil {
		fmt.Fprintln(os.Stderr, "train_mlp:", err)
		os.Exit(1)
	}
	fmt.Printf("final train acc=%.4f\n", acc)
}

// makeClusters builds three well-separated Gaussian clusters; the local PCG
// rng keeps the dataset identical on every run.
func makeClusters() ([]*gotorch.Tensor[float32], []*gotorch.Tensor[float32], error) {
	centers := [][2]float64{{0, 4}, {3.5, -2}, {-3.5, -2}}
	rng := rand.New(rand.NewPCG(11, 7))
	n := len(centers) * samplesPerClass
	feats := make([]*gotorch.Tensor[float32], n)
	targs := make([]*gotorch.Tensor[float32], n)
	for c, ctr := range centers {
		for i := range samplesPerClass {
			k := c*samplesPerClass + i
			f, err := gotorch.New([]float32{
				float32(ctr[0] + rng.NormFloat64()*0.8),
				float32(ctr[1] + rng.NormFloat64()*0.8),
			}, 1, 2)
			if err != nil {
				return nil, nil, err
			}
			y, err := gotorch.New([]float32{float32(c)}, 1, 1)
			if err != nil {
				return nil, nil, err
			}
			feats[k], targs[k] = f, y
		}
	}
	return feats, targs, nil
}

// runTraining trains the MLP full-batch through train.Fit and returns the
// final evaluation accuracy.
func runTraining(epochs int) (float64, error) {
	initx.SetSeed(0)
	feats, targs, err := makeClusters()
	if err != nil {
		return 0, fmt.Errorf("make data: %w", err)
	}
	ds, err := data.NewTensorDataset(feats, targs)
	if err != nil {
		return 0, err
	}
	l1, err := nn.NewLinear[float32](2, 32, true)
	if err != nil {
		return 0, err
	}
	l2, err := nn.NewLinear[float32](32, 3, true)
	if err != nil {
		return 0, err
	}
	model, err := nn.NewSequential[float32](l1, nn.NewGELU[float32](), l2)
	if err != nil {
		return 0, err
	}
	opt := optim.NewAdam(nn.Parameters[float32](&model.Module), optim.WithLR(0.01))
	loader := data.NewDataLoader(ds, samplesPerClass*3, false, false) // one full batch per epoch
	acc := func(input, target *gotorch.Tensor[float32]) float64 {
		d := input.Data()
		n := len(d) / 3
		correct := 0
		for i := range n {
			best, bi := d[i*3], 0
			for j := 1; j < 3; j++ {
				if d[i*3+j] > best {
					best, bi = d[i*3+j], j
				}
			}
			if int64(bi) == int64(target.Data()[i]) {
				correct++
			}
		}
		return float64(correct) / float64(n)
	}
	var lastAcc float64
	eval := train.WithEval[float32](ds, func(in, tg *gotorch.Tensor[float32]) float64 {
		lastAcc = acc(in, tg)
		return lastAcc
	})
	res, err := train.Fit(model, opt, loader,
		train.WithLoss[float32](func(logits, target *gotorch.Tensor[float32]) (*gotorch.Tensor[float32], error) {
			// Loader batches to [batch,1,C]; squeeze the sample dim for
			// CrossEntropyLoss's [N,C] contract, targets to class ids.
			logits, err := logits.Reshape(-1, 3)
			if err != nil {
				return nil, err
			}
			ids := make([]int64, target.Numel())
			for i, v := range target.Data() {
				ids[i] = int64(v)
			}
			return nn.CrossEntropyLoss[float32](logits, ids, nn.ReduceMean)
		}),
		train.WithEpochs[float32](epochs),
		eval,
		train.WithProgress[float32](func(epoch, step int, loss float64) {
			if epoch%20 == 0 || epoch == epochs {
				fmt.Printf("epoch=%d loss=%.4f acc=%.4f\n", epoch, loss, lastAcc)
			}
		}),
	)
	if err != nil {
		return 0, err
	}
	// D7.1 ONNX export acceptance: dump the trained graph (structure
	// equivalence — checker + onnxruntime parity are verified in onnx tests).
	sample, err := gotorch.New([]float32{0.5, -1.25}, 1, 2)
	if err != nil {
		return 0, err
	}
	if err := onnx.Export[float32](model, "mlp.onnx", sample); err != nil {
		return 0, fmt.Errorf("onnx export: %w", err)
	}
	fmt.Println("exported mlp.onnx")
	return res.Eval[len(res.Eval)-1], nil
}
