package gpu

// parity_gpu_test.go：差分对拍 golden sweep 的 GPU 驻留路径入口——与本包
// 其余驻留测试同一接线（gpu init 注册 hook；runner 经 parityrun 的
// publicGPUHooks 取 H2D/D2H 通道）。CPU 路径入口在 gotorch 根
// parity_test.go。门禁档位一致：默认 probe，PARITY_FULL=1 全量。

import (
	"testing"

	"github.com/aixfoundry/gotorch/internal/parityrun"
)

func TestParityGoldenGPU(t *testing.T) {
	requireGPU(t)
	parityrun.Sweep(t, true)
}
