package gpu

import (
	"math/rand"
	"testing"
)

// strided gather / nearest upsample 内核对拍（GPU-only）：与宿主参考
// 逐位一致（整数索引映射，无浮点容差）。

func TestStridedGatherParity(t *testing.T) {
	requireGPU(t)
	rng := rand.New(rand.NewSource(5))
	// 源：[2,6,5,4] 连续缓冲；视图 [2,3,5,4]（dim1 narrow offset 2）
	// 与 [2,6,5,3]（dim3 narrow offset 1，真 strided）。
	srcN := 2 * 6 * 5 * 4
	srcH := make([]float32, srcN)
	for i := range srcH {
		srcH[i] = rng.Float32()*10 - 5
	}
	sb, err := NewBuffer(uint64(srcN) * 4)
	if err != nil {
		t.Fatal(err)
	}
	if err := sb.Write(F32Bytes(srcH)); err != nil {
		t.Fatal(err)
	}
	// 逐 case 用宿主 walk 生成参考并对比
	type tc struct {
		name           string
		sizes, strides []int64
		offset         int64
	}
	for _, c := range []tc{
		{"contig", []int64{2, 6, 5, 4}, []int64{120, 20, 4, 1}, 0},
		{"dim1-narrow", []int64{2, 3, 5, 4}, []int64{120, 20, 4, 1}, 40},
		{"dim3-narrow", []int64{2, 6, 5, 3}, []int64{120, 20, 4, 1}, 1},
		{"rank2", []int64{3, 7}, []int64{9, 2}, 5},
	} {
		total := int64(1)
		for _, d := range c.sizes {
			total *= d
		}
		want := make([]float32, total)
		idx := make([]int64, len(c.sizes))
		for i := range want {
			off := c.offset
			for d := range idx {
				off += idx[d] * c.strides[d]
			}
			want[i] = srcH[off]
			for d := len(idx) - 1; d >= 0; d-- {
				idx[d]++
				if idx[d] < c.sizes[d] {
					break
				}
				idx[d] = 0
			}
		}
		db, err := NewBuffer(uint64(total) * 4)
		if err != nil {
			t.Fatal(err)
		}
		if err := StridedGatherF32(sb.Ptr(), db.Ptr(), uint64(c.offset), c.sizes, c.strides, total); err != nil {
			t.Fatalf("%s: %v", c.name, err)
		}
		got := BytesF32(readBuf(t, db, int(total)*4))
		for i := range want {
			if got[i] != want[i] {
				t.Fatalf("%s: [%d] got %v want %v", c.name, i, got[i], want[i])
			}
		}
		db.Free()
	}
	sb.Free()
}

func TestUpsampleNearestKernelParity(t *testing.T) {
	requireGPU(t)
	// 2× 上采样 + 非整数比（3→5），与宿主 nearestMaps 参考逐位一致。
	for _, cs := range [][2]int{{3, 6}, {3, 5}, {20, 40}} {
		ih, oh := cs[0], cs[1]
		iw, ow := ih, oh
		n, c := 2, 3
		xh := make([]float32, n*c*ih*iw)
		rng := rand.New(rand.NewSource(int64(ih*100 + oh)))
		for i := range xh {
			xh[i] = rng.Float32()
		}
		xb, _ := NewBuffer(uint64(len(xh)) * 4)
		if err := xb.Write(F32Bytes(xh)); err != nil {
			t.Fatal(err)
		}
		ob, _ := NewBuffer(uint64(n*c*oh*ow) * 4)
		if err := UpsampleNearest2DF32(xb.Ptr(), ob.Ptr(), int32(n), int32(c), int32(ih), int32(iw), int32(oh), int32(ow)); err != nil {
			t.Fatal(err)
		}
		got := BytesF32(readBuf(t, ob, n*c*oh*ow*4))
		yMap, xMap := make([]int, oh), make([]int, ow)
		for d := range oh {
			yMap[d] = d * ih / oh
		}
		for d := range ow {
			xMap[d] = d * iw / ow
		}
		on := 0
		for ni := range n {
			for ci := range c {
				for ohi := range oh {
					for owi := range ow {
						want := xh[(ni*c+ci)*ih*iw+yMap[ohi]*iw+xMap[owi]]
						if got[on] != want {
							t.Fatalf("oh/ow=%v: [%d] got %v want %v", cs, on, got[on], want)
						}
						on++
					}
				}
			}
		}
		xb.Free()
		ob.Free()
	}
}
