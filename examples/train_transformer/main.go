// Command train_transformer is the end-to-end seq2seq Transformer smoke
// example: synthetic "sequence reversal" (pure stdlib, fixed seed) →
// Embedding(16,32) → Transformer(dModel=32, nhead=4, 1 encoder + 1 decoder
// layer, dimFF=64, batch_first=false) → Linear(32,16) → CrossEntropyLoss →
// Adam, then token-level accuracy.
//
// Task: vocab 16 (token 0 is <bos>, data tokens 1..15), sequences of length 8.
// src = the token sequence, target = the reversed sequence, tgt input =
// target shifted right by one with <bos> at position 0 (teacher forcing).
// A causal attn mask on the decoder self-attention keeps the task honest:
// position i must read the answer from the encoder memory via cross-attn,
// not from tgt[i+1].
//
// Shape flow (batch_first=false → seq-first everywhere):
//
//	tokens      [S,N] int64
//	Embedding   [S,N] → [S,N,E]   (out = indices.shape + [E], so storing
//	                               tokens as [S,N] lands directly in MHA's
//	                               [L,N,E] layout — no Permute needed)
//	Transformer [S,N,E] → [T,N,E]
//	head        [T,N,E] → [T,N,V] → Reshape [T*N,V] for CrossEntropyLoss
//
// Dropout note: Module.Training defaults to false, so the Transformer's
// built-in dropout(p=0.1) is an identity — training runs deterministic even
// before the fixed seed; the example never flips the flag.
//
// Usage:
//
//	go run ./examples/train_transformer
package main

import (
	"fmt"
	"math"
	"math/rand/v2"
	"os"

	"github.com/aixfoundry/gotorch"
	"github.com/aixfoundry/gotorch/nn"
	"github.com/aixfoundry/gotorch/nn/initx"
	"github.com/aixfoundry/gotorch/onnx"
	"github.com/aixfoundry/gotorch/optim"
)

const (
	vocabSize  = 16
	seqLen     = 8
	dModel     = 32
	nhead      = 4
	dimFF      = 64
	nSeqs      = 64
	epochs     = 300
	printEvery = 50
)

func main() {
	acc, loss, err := runTraining(epochs)
	if err != nil {
		fmt.Fprintln(os.Stderr, "train_transformer:", err)
		os.Exit(1)
	}
	fmt.Printf("final token acc=%.4f loss=%.4f\n", acc, loss)
	if err := runExport(); err != nil {
		fmt.Fprintln(os.Stderr, "train_transformer:", err)
		os.Exit(1)
	}
}

// runExport dumps the teacher-forcing graph (token inputs int64 + causal
// mask) to transformer.onnx via the multi-input export; parity acceptance
// lives in onnx tests.
func runExport() error {
	initx.SetSeed(0)
	model, err := newModel()
	if err != nil {
		return err
	}
	src, tgtIn, _, err := makeData()
	if err != nil {
		return err
	}
	tgtMask, err := causalMask()
	if err != nil {
		return err
	}
	if err := onnx.ExportN("transformer.onnx", nil, func() (*gotorch.Tensor[float32], error) {
		srcEmb, err := model.embed.Forward(src)
		if err != nil {
			return nil, err
		}
		tgtEmb, err := model.embed.Forward(tgtIn)
		if err != nil {
			return nil, err
		}
		out, err := model.tf.Forward(srcEmb, tgtEmb, nil, tgtMask, nil, nil, nil, nil)
		if err != nil {
			return nil, err
		}
		return model.head.Forward(out)
	}, src, tgtIn, tgtMask); err != nil {
		return fmt.Errorf("onnx export: %w", err)
	}
	fmt.Println("exported transformer.onnx")
	return nil
}

// seqModel groups the three stages (Embedding → Transformer → head) under one
// Module so Parameters/ZeroGrad cover everything, like Sequential in
// train_cnn. Forward signatures differ, so Sequential itself does not fit.
type seqModel struct {
	nn.Module[float32]
	embed *nn.Embedding[float32]
	tf    *nn.Transformer[float32]
	head  *nn.Linear[float32]
}

// newModel builds the model; a fresh init is reproducible via initx.SetSeed.
func newModel() (*seqModel, error) {
	m := &seqModel{}
	var err error
	if m.embed, err = nn.NewEmbedding[float32](vocabSize, dModel, 0); err != nil { // 0 = <bos>
		return nil, err
	}
	if m.tf, err = nn.NewTransformer[float32](dModel, nhead, 1, 1, dimFF, false, false); err != nil {
		return nil, err
	}
	if m.head, err = nn.NewLinear[float32](dModel, vocabSize, true); err != nil {
		return nil, err
	}
	for name, child := range map[string]*nn.Module[float32]{
		"embed": &m.embed.Module, "transformer": &m.tf.Module, "head": &m.head.Module,
	} {
		if err := m.RegisterModule(name, child); err != nil {
			return nil, err
		}
	}
	return m, nil
}

// makeData generates nSeqs random token sequences laid out [S,N] (so the
// Embedding output is already seq-first [S,N,E]) plus the reversed targets.
// Token 0 is <bos> and never appears in data; targets reuse input tokens.
func makeData() (src, tgtIn, flatTarget *gotorch.Tensor[int64], err error) {
	rng := rand.New(rand.NewPCG(23, 5))
	srcTok := make([]int64, seqLen*nSeqs)
	tgtTok := make([]int64, seqLen*nSeqs) // teacher-forcing input: <bos> + target[:-1]
	for b := range nSeqs {
		for s := range seqLen {
			srcTok[s*nSeqs+b] = int64(1 + rng.IntN(vocabSize-1)) // 1..15
		}
		for s := range seqLen {
			if s == 0 {
				tgtTok[s*nSeqs+b] = 0 // <bos>
			} else {
				tgtTok[s*nSeqs+b] = srcTok[(seqLen-s)*nSeqs+b] // target[s-1]
			}
		}
	}
	if src, err = gotorch.New(srcTok, seqLen, nSeqs); err != nil {
		return nil, nil, nil, err
	}
	if tgtIn, err = gotorch.New(tgtTok, seqLen, nSeqs); err != nil {
		return nil, nil, nil, err
	}
	// CE targets: target = reverse(src), all T*N positions.
	target := make([]int64, seqLen*nSeqs)
	for b := range nSeqs {
		for s := range seqLen {
			target[s*nSeqs+b] = srcTok[(seqLen-1-s)*nSeqs+b]
		}
	}
	if flatTarget, err = gotorch.New(target, seqLen*nSeqs); err != nil {
		return nil, nil, nil, err
	}
	return src, tgtIn, flatTarget, nil
}

// causalMask builds the decoder self-attention mask [T,T]: additive 0 where
// position j is allowed (j ≤ i) and -1e9 where forbidden, so softmax weight
// on future target tokens is exactly zero.
func causalMask() (*gotorch.Tensor[float32], error) {
	m := make([]float32, seqLen*seqLen)
	for i := range seqLen {
		for j := range seqLen {
			if j > i {
				m[i*seqLen+j] = -1e9
			}
		}
	}
	return gotorch.New(m, seqLen, seqLen)
}

// runTraining trains full-batch (one Adam step per epoch) with the standard
// loop ZeroGrad → forward → loss → Backward → Step and returns the final
// token-level accuracy and loss. A non-finite loss aborts with an error.
func runTraining(epochCount int) (float64, float32, error) {
	initx.SetSeed(0)
	src, tgtIn, target, err := makeData()
	if err != nil {
		return 0, 0, fmt.Errorf("make data: %w", err)
	}
	tgtMask, err := causalMask()
	if err != nil {
		return 0, 0, err
	}
	model, err := newModel()
	if err != nil {
		return 0, 0, err
	}
	var params []*gotorch.Tensor[float32]
	for _, p := range model.Parameters() {
		params = append(params, p)
	}
	opt := optim.NewAdam(params, optim.WithLR(1e-3))

	var acc float64
	var lv float32
	for epoch := 1; epoch <= epochCount; epoch++ {
		opt.ZeroGrad()
		// [S,N] → Embedding → [S,N,E] (= [L,N,E] seq-first) → Transformer
		// → [T,N,E] → head → [T,N,V] → Reshape [T*N,V] → CE.
		srcEmb, err := model.embed.Forward(src)
		if err != nil {
			return 0, 0, err
		}
		tgtEmb, err := model.embed.Forward(tgtIn)
		if err != nil {
			return 0, 0, err
		}
		out, err := model.tf.Forward(srcEmb, tgtEmb, nil, tgtMask, nil, nil, nil, nil)
		if err != nil {
			return 0, 0, err
		}
		logits, err := model.head.Forward(out)
		if err != nil {
			return 0, 0, err
		}
		logits2d, err := logits.Reshape(seqLen*nSeqs, vocabSize)
		if err != nil {
			return 0, 0, err
		}
		loss, err := nn.CrossEntropyLoss[float32](logits2d, target.Data(), nn.ReduceMean)
		if err != nil {
			return 0, 0, err
		}
		if err := loss.Backward(nil); err != nil {
			return 0, 0, err
		}
		opt.Step(nil)

		lv, err = loss.Item()
		if err != nil {
			return 0, 0, err
		}
		if math.IsNaN(float64(lv)) || math.IsInf(float64(lv), 0) {
			return 0, 0, fmt.Errorf("epoch %d: non-finite loss %v", epoch, lv)
		}
		acc = tokenAccuracy(logits2d, target.Data())
		if epoch%printEvery == 0 || epoch == epochCount {
			fmt.Printf("epoch=%d loss=%.4f token acc=%.4f\n", epoch, lv, acc)
		}
	}
	return acc, lv, nil
}

// tokenAccuracy counts argmax-per-row matches against flat targets over all
// T*N positions.
func tokenAccuracy(logits *gotorch.Tensor[float32], targets []int64) float64 {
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
