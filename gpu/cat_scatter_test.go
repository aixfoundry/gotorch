package gpu

import (
	"math/rand"
	"testing"

	"github.com/aixfoundry/gotorch"
	igpu "github.com/aixfoundry/gotorch/internal/gpu"
)

// TestCatResidentScatter 驻留 Cat 段拷的 scatter 内核路径回归：dim 内段
// 拼接（v8 head catList 形状族）+ dim1 通道拼接，驻留结果与宿主逐位对拍
// （纯内存搬运，bitexact）。背景：旧路径非双连续段走宿主中转整缓冲往返
// （346ms/次 @b16 640²）；scatter 内核单 launch 完成（µs 级）。
func TestCatResidentScatter(t *testing.T) {
	requireGPU(t)
	cases := []struct {
		name   string
		shapes [][]int // 每个 part 的形状
		dim    int
	}{
		{"catDim2Head", [][]int{{2, 8, 300}, {2, 8, 400}, {2, 8, 500}}, 2},
		{"catDim1Chan", [][]int{{2, 16, 40}, {2, 32, 40}}, 1},
		{"catDim0Batch", [][]int{{4, 8, 10}, {2, 8, 10}}, 0},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			rng := rand.New(rand.NewSource(7))
			rand2 := func(n int) []float32 {
				v := make([]float32, n)
				for i := range v {
					v[i] = float32(rng.NormFloat64())
				}
				return v
			}
			parts := make([]*gotorch.Tensor[float32], len(tc.shapes))
			for i, sh := range tc.shapes {
				n := 1
				for _, d := range sh {
					n *= d
				}
				h, err := gotorch.New(rand2(n), sh...)
				if err != nil {
					t.Fatal(err)
				}
				parts[i] = h
			}
			want, err := gotorch.Cat(parts, tc.dim)
			if err != nil {
				t.Fatal(err)
			}
			// 驻留：每段独立 H2D（b>1 段内连续）
			dparts := make([]*gotorch.Tensor[float32], len(parts))
			for i, p := range parts {
				r, err := Resident(p)
				if err != nil {
					t.Fatal(err)
				}
				dparts[i] = r
			}
			got, err := gotorch.Cat(dparts, tc.dim)
			if err != nil {
				t.Fatal(err)
			}
			f, err := Fetch(got)
			if err != nil {
				t.Fatal(err)
			}
			w := want.Data()
			g := f.Data()
			if len(w) != len(g) {
				t.Fatalf("len %d != %d", len(g), len(w))
			}
			for i := range w {
				if w[i] != g[i] {
					t.Fatalf("bit mismatch @%d: want %v got %v", i, w[i], g[i])
				}
			}
		})
	}
}

// TestStridedScatterKernel scatter 内核直钉：连续 → strided 散布与宿主
// 循环逐位一致（gather 镜像语义）。
func TestStridedScatterKernel(t *testing.T) {
	requireGPU(t)
	// dst [3,4,5] strided 视图基址偏移写入 [2,4,5] 段
	srcH := make([]float32, 2*4*5)
	for i := range srcH {
		srcH[i] = float32(i) + 0.5
	}
	src, err := igpu.NewBuffer(uint64(len(srcH)) * 4)
	if err != nil {
		t.Fatal(err)
	}
	defer src.Free()
	if err := src.Write(igpu.F32Bytes(srcH)); err != nil {
		t.Fatal(err)
	}
	dstBuf, err := igpu.NewBuffer(4 * 4 * 5 * 4)
	if err != nil {
		t.Fatal(err)
	}
	defer dstBuf.Free()
	// cuMemAlloc 不清零：显式 memset 才能钉「段外零触碰」断言
	//（复用脏显存会伪失败）。
	if err := igpu.Memset8(dstBuf.Ptr(), 0, 4*4*5*4); err != nil {
		t.Fatal(err)
	}
	sizes := []int64{2, 4, 5}
	// dst 逻辑序：段基 = 1×4×5（dim0 段 1），连续 strides
	strides := []int64{20, 5, 1}
	offset := uint64(1 * 4 * 5)
	if err := igpu.StridedScatterF32(dstBuf.Ptr(), src.Ptr(), offset, sizes, strides, int64(len(srcH))); err != nil {
		t.Fatal(err)
	}
	if err := igpu.Sync(); err != nil {
		t.Fatal(err)
	}
	out := make([]float32, 4*4*5)
	if err := dstBuf.Read(igpu.F32Bytes(out)); err != nil {
		t.Fatal(err)
	}
	for i := 0; i < 2*4*5; i++ {
		if got, want := out[20+i], srcH[i]; got != want {
			t.Fatalf("scatter mismatch @%d: got %v want %v", i, got, want)
		}
	}
	// 段外须未被触碰（零初始化）
	for i := 0; i < 20; i++ {
		if out[i] != 0 {
			t.Fatalf("outside segment touched @%d: %v", i, out[i])
		}
	}
}
