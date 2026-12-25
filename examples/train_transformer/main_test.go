package main

import (
	"math"
	"testing"
)

// tfAccThreshold sits under the deterministic final accuracy (1.0000 actual)
// with the required ≥5% margin. Loss threshold likewise under the actual
// final loss (~0.014).
const (
	tfAccThreshold  = 0.90
	tfLossThreshold = 0.30
)

func TestTransformerConverges(t *testing.T) {
	acc, loss, err := runTraining(epochs)
	if err != nil {
		t.Fatalf("runTraining: %v", err)
	}
	if math.IsNaN(acc) || math.IsInf(acc, 0) {
		t.Fatalf("accuracy not finite: %v", acc)
	}
	if math.IsNaN(float64(loss)) || math.IsInf(float64(loss), 0) {
		t.Fatalf("loss not finite: %v", loss)
	}
	if acc < tfAccThreshold {
		t.Fatalf("accuracy %.4f below threshold %.2f", acc, tfAccThreshold)
	}
	if loss >= tfLossThreshold {
		t.Fatalf("loss %.4f above threshold %.2f", loss, tfLossThreshold)
	}
}

// Determinism guard: two identical runs must land on the exact same accuracy.
// 确定性是逐算子的逐位属性：首几个 epoch 即覆盖全部算子/链路，重复 300
// epoch 对检测力无增益（收敛阈值由 TestTransformerConverges 全量覆盖）。
func TestTransformerDeterministic(t *testing.T) {
	const detEpochs = 8
	a1, l1, err := runTraining(detEpochs)
	if err != nil {
		t.Fatalf("runTraining 1: %v", err)
	}
	a2, l2, err := runTraining(detEpochs)
	if err != nil {
		t.Fatalf("runTraining 2: %v", err)
	}
	if a1 != a2 || l1 != l2 {
		t.Fatalf("not deterministic: acc %v vs %v, loss %v vs %v", a1, a2, l1, l2)
	}
}
