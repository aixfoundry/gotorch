package main

import (
	"math"
	"testing"
)

// cnnAccThreshold sits under the deterministic final accuracy (0.9333 actual)
// with the required ≥5% margin.
const cnnAccThreshold = 0.85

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

func TestCNNCheckpointRoundTrip(t *testing.T) {
	if err := runCheckpointRoundTrip(50); err != nil {
		t.Fatalf("runCheckpointRoundTrip: %v", err)
	}
}

// Determinism guard: two identical runs must land on the exact same accuracy.
func TestCNNDeterministic(t *testing.T) {
	a1, err := runTraining(20)
	if err != nil {
		t.Fatalf("runTraining 1: %v", err)
	}
	a2, err := runTraining(20)
	if err != nil {
		t.Fatalf("runTraining 2: %v", err)
	}
	if a1 != a2 {
		t.Fatalf("accuracy not deterministic: %v vs %v", a1, a2)
	}
}
