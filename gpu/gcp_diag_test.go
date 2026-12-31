package gpu

import (
	"testing"

	"github.com/aixfoundry/gotorch"
)

// 诊断：TestGraphCaptureParity 失败现场（LT plan 命中 + capture 阶段轨迹）。
func TestGraphCaptureParityDiag(t *testing.T) {
	gotorch.SetTrace(gotorch.AreaLT | gotorch.AreaCapture)
	t.Cleanup(func() { gotorch.SetTrace(0) })
	TestGraphCaptureParity(t)
}
