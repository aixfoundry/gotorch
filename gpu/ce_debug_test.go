package gpu

import (
	"testing"

	"github.com/aixfoundry/gotorch"
	igpu "github.com/aixfoundry/gotorch/internal/gpu"
)

func TestCEDebug(t *testing.T) {
	requireGPU(t)
	const bN, c = 2, 3
	logits := []float32{1, 2, 3, -1, 0, 0.5}
	lt, _ := gotorch.New(logits, bN, c)
	x, err := Resident(lt)
	if err != nil {
		t.Fatal(err)
	}
	maxbuf, _ := newResident(bN, bN)
	if err := igpu.RowReduceF32(x.Impl.Dev.Ptr(), maxbuf.Impl.Dev.Ptr(), bN, c, igpu.ReduceMax); err != nil {
		t.Fatal(err)
	}
	t.Logf("rowmax=%v (want [3 0.5])", igpu.BytesF32(readBuf(t, maxbuf.Impl.Dev, bN*4)))
	sumbuf, _ := newResident(bN, bN)
	if err := igpu.RowReduceF32(x.Impl.Dev.Ptr(), sumbuf.Impl.Dev.Ptr(), bN, c, igpu.ReduceSum); err != nil {
		t.Fatal(err)
	}
	t.Logf("rowsum=%v (want [6 -0.5])", igpu.BytesF32(readBuf(t, sumbuf.Impl.Dev, bN*4)))
}
