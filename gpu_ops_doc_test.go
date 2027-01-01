package gotorch

import (
	"os"
	"reflect"
	"strings"
	"testing"
)

// TestGPUDispatchDocSync：GPUDispatch 的每个 hook 字段必须出现在
// docs/reference/gpu_ops.md 的字段对照表中（文档与 GPU 面同步钉）。
func TestGPUDispatchDocSync(t *testing.T) {
	const docPath = "docs/reference/gpu_ops.md"
	raw, err := os.ReadFile(docPath)
	if err != nil {
		t.Fatalf("read %s: %v", docPath, err)
	}
	doc := string(raw)
	v := reflect.ValueOf(GPUDispatch{})
	typ := v.Type()
	for i := 0; i < typ.NumField(); i++ {
		name := typ.Field(i).Name
		if !strings.Contains(doc, "`"+name+"`") {
			t.Errorf("GPUDispatch field %q missing from %s — hook 面变更须同步支持矩阵文档", name, docPath)
		}
	}
}
