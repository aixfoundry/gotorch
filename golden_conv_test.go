package gotorch_test

import (
	"path/filepath"
	"testing"

	"github.com/aixfoundry/gotorch"
	"github.com/aixfoundry/gotorch/internal/goldentest"
)

// golden_conv_test.go：conv2d 族 golden 对拍——forward + x/weight(/bias)
// 梯度（oracle torch 2.4.0+cu121；gen_args 记 stride/padding/dilation/
// groups/bias）。外部测试包（goldentest import gotorch，内部包会成环）。
func TestGoldenConv(t *testing.T) {
	cases, err := goldentest.LoadGolden(filepath.Join("testdata", "golden", "conv.json"))
	if err != nil {
		t.Fatal(err)
	}
	for _, c := range cases {
		c := c
		t.Run(c.Meta.Op, func(t *testing.T) {
			withBias, _ := c.Meta.GenArgs["bias"].(bool)
			leafNames := []string{"x", "weight"}
			if withBias {
				leafNames = append(leafNames, "bias")
			}
			goldentest.RunGoldenCase(t, c, leafNames, func(ls []*gotorch.Tensor[float64]) (*gotorch.Tensor[float64], error) {
				var b *gotorch.Tensor[float64]
				if len(ls) > 2 {
					b = ls[2]
				}
				// gen_args 标量/列表并存（convNormalize 接受单值或 [h,w]）
				return gotorch.Conv2d(ls[0], ls[1], b,
					goldentest.ArgIntList(c, "stride"),
					goldentest.ArgIntList(c, "padding"),
					goldentest.ArgIntList(c, "dilation", 1, 1),
					goldentest.ArgInt(c, "groups"))
			})
		})
	}
}
