package gotorch_test

import (
	"path/filepath"
	"testing"

	"github.com/aixfoundry/gotorch"
	"github.com/aixfoundry/gotorch/internal/goldentest"
)

// golden_loss_test.go：loss 族（CrossEntropy/MSE/L1）golden 对拍——
// forward + 对微分叶子的 d(sum out) 梯度（oracle torch 2.4.0+cu121）。
// 外部测试包：goldentest import gotorch，root 内部测试包（package
// gotorch）引用会成环，故本文件走 gotorch_test。
func TestGoldenLoss(t *testing.T) {
	cases, err := goldentest.LoadGolden(filepath.Join("testdata", "golden", "loss.json"))
	if err != nil {
		t.Fatal(err)
	}
	for _, c := range cases {
		c := c
		t.Run(c.Meta.Op, func(t *testing.T) {
			switch c.Meta.Op {
			case "mse-l1-ce.CrossEntropyLoss":
				goldentest.RunGoldenCase(t, c, []string{"logits"}, func(ls []*gotorch.Tensor[float64]) (*gotorch.Tensor[float64], error) {
					return gotorch.CrossEntropyLoss(ls[0], goldentest.TargetInts(c, "target"), gotorch.ReduceMean)
				})
			case "mse-l1-ce.MseLoss":
				goldentest.RunGoldenCase(t, c, []string{"input", "target"}, func(ls []*gotorch.Tensor[float64]) (*gotorch.Tensor[float64], error) {
					return gotorch.MseLoss(ls[0], ls[1], gotorch.ReduceSum)
				})
			case "mse-l1-ce.L1Loss":
				goldentest.RunGoldenCase(t, c, []string{"input", "target"}, func(ls []*gotorch.Tensor[float32]) (*gotorch.Tensor[float32], error) {
					return gotorch.L1Loss(ls[0], ls[1], gotorch.ReduceMean)
				})
			default:
				t.Fatalf("unhandled golden op %s", c.Meta.Op)
			}
		})
	}
}
