package gpu

import (
	"bytes"
	"io"
	"os"
	"strings"
	"testing"
	"time"
)

// TestLaunchJournal pins the ring buffer: capacity n keeps the newest n
// records (oldest overwritten), journalDump emits the LAUNCH-JOURNAL block
// with the last entry marked as suspect.
func TestLaunchJournal(t *testing.T) {
	r, w, _ := os.Pipe()
	old := os.Stderr
	os.Stderr = w
	oldGetter := sinkGetter
	sinkGetter = func() io.Writer { return w }
	t.Cleanup(func() { os.Stderr = old; sinkGetter = oldGetter })

	SetLaunchJournal(2)
	defer SetLaunchJournal(0)
	journalNote(0xAA, [3]uint32{1, 1, 1}, [3]uint32{2, 1, 1}, 0, 0x10)
	journalNote(0xBB, [3]uint32{4, 1, 1}, [3]uint32{2, 1, 1}, 0, 0x10)
	journalNote(0xCC, [3]uint32{9, 1, 1}, [3]uint32{2, 1, 1}, 0, 0x10) // 0xAA overwritten
	journalDump()
	w.Close()
	var buf bytes.Buffer
	buf.ReadFrom(r)
	out := buf.String()
	if strings.Contains(out, "0xaa") {
		t.Errorf("oldest entry not overwritten:\n%s", out)
	}
	if !strings.Contains(out, "==> LAUNCH-JOURNAL area=launch fn=0xcc") {
		t.Errorf("suspect marker missing:\n%s", out)
	}
	if !strings.Contains(out, "fn=0xbb") {
		t.Errorf("mid entry missing:\n%s", out)
	}
}

// TestWatchdogFires pins the watchdog: a window that never ends inside d
// produces one WATCHDOG dump (all-stack) and does not re-fire.
func TestWatchdogFires(t *testing.T) {
	r, w, _ := os.Pipe()
	oldGetter := sinkGetter
	sinkGetter = func() io.Writer { return w }
	t.Cleanup(func() { sinkGetter = oldGetter })

	SetWatchdog(30 * time.Millisecond)
	defer SetWatchdog(0)
	armWatchdog("test window")
	time.Sleep(80 * time.Millisecond) // 超时触发 + 覆盖不重复窗口
	disarmWatchdog()
	w.Close()
	var buf bytes.Buffer
	buf.ReadFrom(r)
	out := buf.String()
	if !strings.Contains(out, "ERROR watchdog area=watchdog expired what=test window") {
		t.Errorf("watchdog dump missing:\n%s", out)
	}
	if !strings.Contains(out, "WATCHDOG all goroutine stacks:") {
		t.Errorf("stack header missing:\n%s", out)
	}
	if strings.Count(out, "expired") != 1 {
		t.Errorf("watchdog re-fired:\n%s", out)
	}
}

// TestWatchdogDisarm pins the normal path: window ends inside d → no dump.
func TestWatchdogDisarm(t *testing.T) {
	r, w, _ := os.Pipe()
	oldGetter := sinkGetter
	sinkGetter = func() io.Writer { return w }
	t.Cleanup(func() { sinkGetter = oldGetter })

	SetWatchdog(200 * time.Millisecond)
	defer SetWatchdog(0)
	armWatchdog("ok window")
	disarmWatchdog()
	time.Sleep(60 * time.Millisecond)
	w.Close()
	var buf bytes.Buffer
	buf.ReadFrom(r)
	if out := buf.String(); strings.Contains(out, "watchdog") {
		t.Errorf("disarmed watchdog dumped:\n%s", out)
	}
}
