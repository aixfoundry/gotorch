// Command train_mlp is the end-to-end MLP smoke example: synthetic 2-D
// Gaussian clusters (pure stdlib, deterministic seed) → Linear(2,32) → GELU
// → Linear(32,3) → CrossEntropyLoss → Adam, then the final train accuracy.
//
// Usage:
//
//	go run ./examples/train_mlp
package main

import (
	"fmt"
	"math"
	"math/rand/v2"
	"os"

	"github.com/aixfoundry/gotorch"
	"github.com/aixfoundry/gotorch/nn"
	"github.com/aixfoundry/gotorch/nn/initx"
	"github.com/aixfoundry/gotorch/optim"
)

const (
	samplesPerClass = 100
	printEvery      = 20
)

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
func makeClusters() (*gotorch.Tensor[float32], []int64, error) {
	centers := [][2]float64{{0, 4}, {3.5, -2}, {-3.5, -2}}
	rng := rand.New(rand.NewPCG(11, 7))
	n := len(centers) * samplesPerClass
	data := make([]float32, 2*n)
	targets := make([]int64, n)
	for c, ctr := range centers {
		for i := range samplesPerClass {
			k := c*samplesPerClass + i
			data[2*k] = float32(ctr[0] + rng.NormFloat64()*0.8)
			data[2*k+1] = float32(ctr[1] + rng.NormFloat64()*0.8)
			targets[k] = int64(c)
		}
	}
	x, err := gotorch.New(data, n, 2)
	if err != nil {
		return nil, nil, err
	}
	return x, targets, nil
}

// runTraining trains the MLP full-batch with the standard loop
// ZeroGrad → forward → loss → Backward → Step and returns the final train
// accuracy. A non-finite loss aborts with an error.
func runTraining(epochs int) (float64, error) {
	initx.SetSeed(0)
	x, targets, err := makeClusters()
	if err != nil {
		return 0, fmt.Errorf("make data: %w", err)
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
	var params []*gotorch.Tensor[float32]
	for _, p := range model.Parameters() {
		params = append(params, p)
	}
	opt := optim.NewAdam(params, optim.WithLR(0.01))

	var acc float64
	for epoch := 1; epoch <= epochs; epoch++ {
		opt.ZeroGrad()
		logits, err := model.Forward(x)
		if err != nil {
			return 0, err
		}
		loss, err := nn.CrossEntropyLoss[float32](logits, targets, nn.ReduceMean)
		if err != nil {
			return 0, err
		}
		if err := loss.Backward(nil); err != nil {
			return 0, err
		}
		opt.Step(nil)

		lv, err := loss.Item()
		if err != nil {
			return 0, err
		}
		if math.IsNaN(float64(lv)) || math.IsInf(float64(lv), 0) {
			return 0, fmt.Errorf("epoch %d: non-finite loss %v", epoch, lv)
		}
		acc = accuracy(logits, targets)
		if epoch%printEvery == 0 || epoch == epochs {
			fmt.Printf("epoch=%d loss=%.4f acc=%.4f\n", epoch, lv, acc)
		}
	}
	return acc, nil
}

// accuracy counts argmax-per-row matches against targets.
func accuracy(logits *gotorch.Tensor[float32], targets []int64) float64 {
	d := logits.Data()
	n, c := logits.Shape()[0], logits.Shape()[1]
	correct := 0
	for i := range n {
		best, bi := d[i*c], 0
		for j := 1; j < c; j++ {
			if d[i*c+j] > best {
				best, bi = d[i*c+j], j
			}
		}
		if int64(bi) == targets[i] {
			correct++
		}
	}
	return float64(correct) / float64(n)
}
