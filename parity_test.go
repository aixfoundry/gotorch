package gotorch_test

// parity_test.go：差分对拍 golden sweep 的 CPU 路径入口。runner 本体在
// internal/parityrun（gotorch 根与 gpu 包共享；gpu 不可被根包 import，
// 驻留路径由 gpu 包测试接线，见 gpu/parity_gpu_test.go）。
//
// 门禁：默认 probe 快档；PARITY_FULL=1 全量（含 640² real 档）；
// golden 缺失即 skip。条款见 AGENTS.md 测试与验证节。

import (
	"testing"

	"github.com/aixfoundry/gotorch/internal/parityrun"
)

func TestParityGolden(t *testing.T) {
	parityrun.Sweep(t, false)
}
