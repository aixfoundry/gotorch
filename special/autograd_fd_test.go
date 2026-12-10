package special

import (
	"fmt"
	"math"
	"testing"

	"github.com/aixfoundry/gotorch"
)

// autograd_fd_test.go：FD 验证 helper，与 root autograd_fd_test.go 双份
// （迁入测试引用；root 版未导出，需同步）。

const (
	fdEps    = 1e-6 // perturbation for central differences
	fdTol    = 1e-5 // max allowed relative error (spec, hardcoded)
	fdDenomE = 1e-8 // jitter added to division operands to avoid Inf
)

// checkGrad numerically verifies d(loss)/dx for one leaf.
func checkGrad(t *testing.T, name string, loss func() (float64, error), x *gotorch.Tensor[float64]) {
	t.Helper()
	ana := x.Grad()
	if ana == nil {
		t.Fatalf("%s: no analytic grad", name)
	}
	for i := range x.Impl.Numel {
		saved := x.Impl.Data[x.Impl.Offset+i]
		x.Impl.Data[x.Impl.Offset+i] = saved + fdEps
		lp, err := loss()
		if err != nil {
			t.Fatalf("%s: loss(+eps) at %d: %v", name, i, err)
		}
		x.Impl.Data[x.Impl.Offset+i] = saved - fdEps
		lm, err := loss()
		if err != nil {
			t.Fatalf("%s: loss(-eps) at %d: %v", name, i, err)
		}
		x.Impl.Data[x.Impl.Offset+i] = saved
		num := (lp - lm) / (2 * fdEps)
		want := ana.Impl.Data[ana.Impl.Offset+i]
		if denom := math.Max(math.Abs(num), math.Abs(want)); denom > 1e-8 {
			if rel := math.Abs(num-want) / denom; rel > fdTol {
				t.Fatalf("%s: d/dx[%d] analytic %v vs numeric %v (rel %v)", name, i, want, num, rel)
			}
		} else if math.Abs(num-want) > fdTol {
			t.Fatalf("%s: d/dx[%d] analytic %v vs numeric %v (abs)", name, i, want, num)
		}
	}
}

// leaf builds a requires-grad leaf from a case entry.
func fdLeafT(data []float64, size ...int) *gotorch.Tensor[float64] {
	x, _ := gotorch.New(append([]float64{}, data...), size...)
	_ = x.SetRequiresGrad(true)
	return x
}

func runFD(t *testing.T, name string, leaves []*gotorch.Tensor[float64], expr func([]*gotorch.Tensor[float64]) (*gotorch.Tensor[float64], error)) {
	t.Helper()
	loss, err := expr(leaves)
	if err != nil {
		t.Fatalf("%s: forward: %v", name, err)
	}
	// 求和封口：保证标量 loss，用 ones 扩展等价于对每个输出位求导。
	loss, err = loss.Sum()
	if err != nil {
		t.Fatalf("%s: sum wrap: %v", name, err)
	}
	if err := loss.Backward(nil); err != nil {
		t.Fatalf("%s: backward: %v", name, err)
	}
	checkGrad(t, name, func() (float64, error) {
		l, err := expr(leaves)
		if err != nil {
			return 0, err
		}
		s, err := l.Sum()
		if err != nil {
			return 0, err
		}
		return s.Item()
	}, leaves[0])
	if len(leaves) > 1 {
		checkGrad(t, name+"[1]", func() (float64, error) {
			l, err := expr(leaves)
			if err != nil {
				return 0, err
			}
			s, err := l.Sum()
			if err != nil {
				return 0, err
			}
			return s.Item()
		}, leaves[1])
	}
}

// runFDAll is runFD generalized to every leaf (multi-input ops such as AddMM
// and Dot need more than the first two checked).
func runFDAll(t *testing.T, name string, leaves []*gotorch.Tensor[float64], expr func([]*gotorch.Tensor[float64]) (*gotorch.Tensor[float64], error)) {
	t.Helper()
	loss, err := expr(leaves)
	if err != nil {
		t.Fatalf("%s: forward: %v", name, err)
	}
	loss, err = loss.Sum()
	if err != nil {
		t.Fatalf("%s: sum wrap: %v", name, err)
	}
	if err := loss.Backward(nil); err != nil {
		t.Fatalf("%s: backward: %v", name, err)
	}
	for i := range leaves {
		checkGrad(t, fmt.Sprintf("%s[%d]", name, i), func() (float64, error) {
			l, err := expr(leaves)
			if err != nil {
				return 0, err
			}
			s, err := l.Sum()
			if err != nil {
				return 0, err
			}
			return s.Item()
		}, leaves[i])
	}
}
