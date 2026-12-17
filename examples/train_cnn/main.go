// Command train_cnn is the end-to-end CNN smoke example: synthetic 1×8×8
// images (vertical vs horizontal stripes plus noise, pure stdlib, fixed
// seed) → Conv2d(1,4,3,pad1) → ReLU → MaxPool2d(2) → Flatten → Linear(64,2)
// → CrossEntropyLoss → Adam, then accuracy and a Save → LoadStateDict
// checkpoint round-trip verified bitwise against the original predictions.
//
// Usage:
//
//	go run ./examples/train_cnn
package main

import (
	"bytes"
	"fmt"
	"math"
	"math/rand/v2"
	"os"
	"slices"

	"github.com/aixfoundry/gotorch"
	"github.com/aixfoundry/gotorch/nn"
	"github.com/aixfoundry/gotorch/nn/initx"
	"github.com/aixfoundry/gotorch/onnx"
	"github.com/aixfoundry/gotorch/optim"
)

const (
	nPerClass    = 60
	printEvery   = 10
	checkpointEV = "train_cnn.checkpoint.gtch"
)

func main() {
	acc, err := runTraining(50)
	if err != nil {
		fmt.Fprintln(os.Stderr, "train_cnn:", err)
		os.Exit(1)
	}
	fmt.Printf("final train acc=%.4f\n", acc)
	if err := runCheckpointRoundTrip(50); err != nil {
		fmt.Fprintln(os.Stderr, "train_cnn:", err)
		os.Exit(1)
	}
	if err := runExport(); err != nil {
		fmt.Fprintln(os.Stderr, "train_cnn:", err)
		os.Exit(1)
	}
}

// runExport dumps the trained-model-shaped graph to cnn.onnx (structure
// acceptance — checker+onnxruntime parity live in onnx tests).
func runExport() error {
	initx.SetSeed(0)
	model, err := newModel()
	if err != nil {
		return err
	}
	x, err := gotorch.New(make([]float32, 2*1*8*8), 2, 1, 8, 8)
	if err != nil {
		return err
	}
	if err := onnx.Export[float32](model, "cnn.onnx", x); err != nil {
		return fmt.Errorf("onnx export: %w", err)
	}
	fmt.Println("exported cnn.onnx")
	return nil
}

// makeStripes builds 1×8×8 images: class 0 has vertical stripes (columns 1,3
// bright), class 1 horizontal ones (rows 1,3), both with small pixel noise.
func makeStripes() (*gotorch.Tensor[float32], []int64, error) {
	rng := rand.New(rand.NewPCG(23, 5))
	n := 2 * nPerClass
	data := make([]float32, n*8*8)
	targets := make([]int64, n)
	for k := range n {
		vertical := k < nPerClass
		targets[k] = map[bool]int64{true: 0, false: 1}[vertical]
		for r := range 8 {
			for c := range 8 {
				bright := (vertical && c%2 == 1) || (!vertical && r%2 == 1)
				v := rng.NormFloat64() * 0.1
				if bright {
					v += 1
				}
				data[(k*8+r)*8+c] = float32(v)
			}
		}
	}
	x, err := gotorch.New(data, n, 1, 8, 8)
	if err != nil {
		return nil, nil, err
	}
	return x, targets, nil
}

// newModel builds the CNN; called twice so the checkpoint round-trip loads
// into a freshly initialised module of the same structure.
func newModel() (*nn.Sequential[float32], error) {
	conv, err := nn.NewConv2d[float32](1, 4, [2]int{3, 3}, [2]int{1, 1}, [2]int{1, 1}, [2]int{1, 1}, true, 1)
	if err != nil {
		return nil, err
	}
	pool, err := nn.NewMaxPool2d[float32]([2]int{2, 2}, [2]int{0, 0}, 0)
	if err != nil {
		return nil, err
	}
	flat, err := nn.NewFlatten[float32](1, -1)
	if err != nil {
		return nil, err
	}
	fc, err := nn.NewLinear[float32](4*4*4, 2, true)
	if err != nil {
		return nil, err
	}
	return nn.NewSequential[float32](conv, nn.NewReLU[float32](), pool, flat, fc)
}

// runTraining trains the CNN full-batch with the standard loop
// ZeroGrad → forward → loss → Backward → Step and returns the final train
// accuracy. A non-finite loss aborts with an error.
func runTraining(epochs int) (float64, error) {
	initx.SetSeed(0)
	x, targets, err := makeStripes()
	if err != nil {
		return 0, fmt.Errorf("make data: %w", err)
	}
	model, err := newModel()
	if err != nil {
		return 0, err
	}
	var params []*gotorch.Tensor[float32]
	for _, p := range model.Parameters() {
		params = append(params, p)
	}
	opt := optim.NewAdam(params, optim.WithLR(0.003))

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

// runCheckpointRoundTrip saves the trained model to disk, loads the state
// dict into a fresh same-structure model and requires bitwise-identical
// predictions.
func runCheckpointRoundTrip(epochs int) error {
	initx.SetSeed(0)
	x, targets, err := makeStripes()
	if err != nil {
		return fmt.Errorf("make data: %w", err)
	}
	model, err := newModel()
	if err != nil {
		return err
	}
	var params []*gotorch.Tensor[float32]
	for _, p := range model.Parameters() {
		params = append(params, p)
	}
	opt := optim.NewAdam(params, optim.WithLR(0.003))
	for range epochs { // same recipe as runTraining, no printing
		opt.ZeroGrad()
		logits, err := model.Forward(x)
		if err != nil {
			return err
		}
		loss, err := nn.CrossEntropyLoss[float32](logits, targets, nn.ReduceMean)
		if err != nil {
			return err
		}
		if err := loss.Backward(nil); err != nil {
			return err
		}
		opt.Step(nil)
	}

	var buf bytes.Buffer
	if err := model.Save(&buf); err != nil {
		return fmt.Errorf("Save: %w", err)
	}
	if err := os.WriteFile(checkpointEV, buf.Bytes(), 0o644); err != nil {
		return fmt.Errorf("write checkpoint: %w", err)
	}

	loaded, err := newModel()
	if err != nil {
		return err
	}
	file, err := os.Open(checkpointEV)
	if err != nil {
		return err
	}
	defer file.Close()
	if err := nn.LoadModule[float32](&loaded.Module, file); err != nil {
		return fmt.Errorf("LoadModule: %w", err)
	}

	before, err := model.Forward(x)
	if err != nil {
		return err
	}
	after, err := loaded.Forward(x)
	if err != nil {
		return err
	}
	if !slices.Equal(before.Data(), after.Data()) {
		return fmt.Errorf("checkpoint round-trip: predictions differ")
	}
	fmt.Printf("checkpoint round-trip OK (%d bytes, %d samples bitwise identical)\n",
		buf.Len(), x.Shape()[0])
	return os.Remove(checkpointEV)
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
