package gpu

import (
	"bytes"
	"os"
	"strings"
	"testing"
)

// TestAllocSummaryRow pins the aggregation mode: allocTrace folds events
// instead of printing per-event lines; AllocStepBoundary emits the one
// summary row and resets (no CUDA required — the aggregate path is
// device-independent).
func TestAllocSummaryRow(t *testing.T) {
	var buf bytes.Buffer
	r, w, _ := os.Pipe()
	old := os.Stderr
	os.Stderr = w
	SetAllocSummary(true)
	defer func() { SetAllocSummary(false); os.Stderr = old }()
	allocTrace("alloc", 0x1000, 10<<20)
	allocTrace("alloc", 0x2000, 20<<20)
	allocTrace("free", 0x1000, 10<<20)
	AllocStepBoundary(12)
	w.Close()
	os.Stderr = old
	AllocStepBoundary(13) // second boundary: reset emitted nothing
	buf.ReadFrom(r)
	out := buf.String()
	if strings.Count(out, "alloc_summary") != 1 {
		t.Fatalf("want exactly one summary row:\n%s", out)
	}
	want := "INFO alloc_summary area=alloc step=12 allocs=2 bytes=31457280 frees=1 live_delta=+20971520 top="
	if !strings.HasPrefix(strings.TrimSpace(out), want) {
		t.Errorf("row %q missing prefix %q", strings.TrimSpace(out), want)
	}
}
