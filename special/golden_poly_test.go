package special

import (
	"path/filepath"
	"testing"

	"github.com/aixfoundry/gotorch"
	"github.com/aixfoundry/gotorch/internal/goldentest"
)

// golden_poly_test.go：special 多项式域 golden 对拍（tools/golden/gen.py
// 生成，oracle torch 2.4.0+cu121）。poly 全族 torch 2.4 前向无 grad_fn，
// golden gradients=null（仅 forward 对拍）；梯度 leg 由同域可微 expit
// case 覆盖。
func TestGoldenPoly(t *testing.T) {
	cases, err := goldentest.LoadGolden(filepath.Join("..", "testdata", "golden", "poly.json"))
	if err != nil {
		t.Fatal(err)
	}
	for _, c := range cases {
		c := c
		n := int64(goldentest.ArgInt(c, "n"))
		t.Run(c.Meta.Op, func(t *testing.T) {
			if c.Gradients == nil {
				x, err := goldentest.InputTensor[float64](c, "x")
				if err != nil {
					t.Fatal(err)
				}
				var out *gotorch.Tensor[float64]
				var ferr error
				switch c.Meta.Op {
				case "special.chebyshev_polynomial_t":
					out, ferr = x.ChebyshevPolynomialT(n)
				case "special.chebyshev_polynomial_u":
					out, ferr = x.ChebyshevPolynomialU(n)
				case "special.shifted_chebyshev_polynomial_u":
					out, ferr = x.ShiftedChebyshevPolynomialU(n)
				default:
					t.Fatalf("unhandled golden op %s", c.Meta.Op)
				}
				if ferr != nil {
					t.Fatalf("forward: %v", ferr)
				}
				goldentest.RunGoldenCase(t, c, nil, func([]*gotorch.Tensor[float64]) (*gotorch.Tensor[float64], error) {
					return out, nil
				})
				return
			}
			goldentest.RunGoldenCase(t, c, []string{"x"}, func(ls []*gotorch.Tensor[float64]) (*gotorch.Tensor[float64], error) {
				return ls[0].Expit()
			})
		})
	}
}
