package gpu

import (
	"math"
	"testing"

	"github.com/aixfoundry/gotorch"
)

// TestCEForward 单测 CE 前向：B=2,C=3 已知 logits，宿主手推对拍。
func TestCEForward(t *testing.T) {
	requireGPU(t)
	logits := []float32{1, 2, 3, -1, 0, 0.5}
	target := []int64{2, 0}
	lt, _ := gotorch.New(logits, 2, 3)
	lr, err := Resident(lt)
	if err != nil {
		t.Fatal(err)
	}
	loss, lsm, _, err := ceF32(lr, target, 2, 3)
	if err != nil {
		t.Fatal(err)
	}
	lf := fetchLocal(t, lsm)
	t.Logf("lsm=%v (want [-0.4076 0 1 -2.104 -1.104 -0.604])", lf)
	lv, err := loss.Item()
	if err != nil {
		t.Fatal(err)
	}
	// 宿主：lsm[y] 均值
	row0, row1 := logits[0:3], logits[3:6]
	ce := func(row []float32, y int) float64 {
		mx := math.Max(float64(row[0]), math.Max(float64(row[1]), float64(row[2])))
		var s float64
		for _, v := range row {
			s += math.Exp(float64(v) - mx)
		}
		return mx + math.Log(s) - float64(row[y])
	}
	want := (ce(row0, 2) + ce(row1, 0)) / 2
	if math.Abs(float64(lv)-want) > 1e-5 {
		t.Fatalf("ce got %v want %v", lv, want)
	}
	t.Logf("ce ok: %v", lv)
}
