package gpu

import (
	"testing"

	igpu "github.com/aixfoundry/gotorch/internal/gpu"
)

func TestArenaAllocDiag(t *testing.T) {
	requireGPU(t)
	a, err := igpu.NewArenaForCapture(3 << 30)
	if err != nil {
		t.Fatalf("arena 3GB: %v", err)
	}
	_ = a.Release()
	t.Log("arena 3GB ok")
}
