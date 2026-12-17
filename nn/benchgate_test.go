package nn

import (
	"testing"

	"github.com/aixfoundry/gotorch"
)

// BenchmarkGateConv2d 是 E1 性能门禁的 nn 包代表项（im2col+matmul 快路径，
// 对齐 nn/conv_bench_test.go 的 BenchmarkConv2d），与 root 包 benchgate_test.go
// 同属门禁基准集；噪声控制与 runner 规格说明见该文件头注释。
func BenchmarkGateConv2d(b *testing.B) {
	c, err := NewConv2d[float32](3, 16, [2]int{3, 3}, [2]int{1, 1}, [2]int{1, 1}, [2]int{1, 1}, true, 1)
	if err != nil {
		b.Fatal(err)
	}
	x, err := gotorch.New(make([]float32, 8*3*16*16), 8, 3, 16, 16)
	if err != nil {
		b.Fatal(err)
	}
	for b.Loop() {
		if _, err := c.Forward(x); err != nil {
			b.Fatal(err)
		}
	}
}
