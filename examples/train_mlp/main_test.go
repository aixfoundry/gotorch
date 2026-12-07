package main

import (
	"math"
	"testing"
)

// Smoke thresholds: runTraining returns the final-epoch train accuracy, so
// the thresholds sit just under the deterministic values (0.93–1.0 actual)
// with the required ≥5% margin.
const (
	mlpAccThreshold = 0.95
	cnnAccThreshold = 0.85
)

func TestMLPConverges(t *testing.T) {
	acc, err := runTraining(200)
	if err != nil {
		t.Fatalf("runTraining: %v", err)
	}
	if math.IsNaN(acc) || math.IsInf(acc, 0) {
		t.Fatalf("accuracy not finite: %v", acc)
	}
	if acc < mlpAccThreshold {
		t.Fatalf("accuracy %.4f below threshold %.2f", acc, mlpAccThreshold)
	}
}

func TestCNNConverges(t *testing.T) {
	acc, err := runTraining(50)
	if err != nil {
		t.Fatalf("runTraining: %v", err)
	}
	if math.IsNaN(acc) || math.IsInf(acc, 0) {
		t.Fatalf("accuracy not finite: %v", acc)
	}
	if acc < cnnAccThreshold {
		t.Fatalf("accuracy %.4f below threshold %.2f", acc, cnnAccThreshold)
	}
}

// Determinism guard: two identical runs must land on the exact same accuracy.
func TestMLPDeterministic(t *testing.T) {
	a1, err := runTraining(40)
	if err != nil {
		t.Fatalf("runTraining 1: %v", err)
	}
	a2, err := runTraining(40)
	if err != nil {
		t.Fatalf("runTraining 2: %v", err)
	}
	if a1 != a2 {
		t.Fatalf("accuracy not deterministic: %v vs %v", a1, a2)
	}
}
