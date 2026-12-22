package gpu

import (
	"math"
	"math/rand"
	"testing"

	igpu "github.com/aixfoundry/gotorch/internal/gpu"
)

func upBuf(t *testing.T, v []float32) *igpu.Buffer {
	t.Helper()
	b, err := igpu.NewBuffer(uint64(len(v)) * 4)
	if err != nil {
		t.Fatal(err)
	}
	if err := b.Write(igpu.F32Bytes(v)); err != nil {
		t.Fatal(err)
	}
	return b
}

func rdF32(t *testing.T, b *igpu.Buffer, n int) []float32 {
	t.Helper()
	out := make([]float32, n)
	if err := b.Read(igpu.F32Bytes(out)); err != nil {
		t.Fatal(err)
	}
	return out
}

func maxDiff(name string, t *testing.T, g, h []float32) {
	md, at := float32(0), 0
	for i := range g {
		d := g[i] - h[i]
		if d < 0 {
			d = -d
		}
		if d > md {
			md, at = d, i
		}
	}
	t.Logf("  %s: max diff %v at [%d] (gpu %v ref %v)", name, md, at, g[at], h[at])
}

// mlpFixture 构造与 TrainMLP32 相同的初始化与数据。
type mlpFixture struct {
	x, y, w1, b1, w2, b2     []float32
	m, inDim, hidden, outDim int
}

func newMLPFixture(t *testing.T, m, inDim, hidden, outDim int) *mlpFixture {
	t.Helper()
	rng := rand.New(rand.NewSource(42))
	he := func(fanIn int) float32 { return float32(math.Sqrt(2 / float64(fanIn))) }
	f := &mlpFixture{m: m, inDim: inDim, hidden: hidden, outDim: outDim}
	f.w1 = drawN(rng, inDim*hidden, he(inDim))
	f.w2 = drawN(rng, hidden*outDim, he(hidden))
	f.b1 = make([]float32, hidden)
	f.b2 = make([]float32, outDim)
	f.x = drawN(rng, m*inDim, 1)
	f.y = drawN(rng, m*outDim, 1)
	return f
}

func drawN(rng *rand.Rand, n int, std float32) []float32 {
	s := make([]float32, n)
	for i := range s {
		s[i] = float32(rng.NormFloat64()) * std
	}
	return s
}

// runFwdBwd 用 GPU 内核跑一步前向+反向（不更新），返回各中间量的设备读回值。
var dhbOut, dz1Out []float32

func runFwdBwd(t *testing.T, f *mlpFixture) (H, dY, dW2, db2, dW1, db1 []float32) {
	t.Helper()
	const lr = 0.1 // 未用
	_ = lr
	xb, yb := upBuf(t, f.x), upBuf(t, f.y)
	w1b, b1b, w2b, b2b := upBuf(t, f.w1), upBuf(t, f.b1), upBuf(t, f.w2), upBuf(t, f.b2)
	hb, z1b := upBuf(t, make([]float32, f.m*f.hidden)), upBuf(t, make([]float32, f.m*f.hidden))
	yhatb, dyb := upBuf(t, make([]float32, f.m*f.outDim)), upBuf(t, make([]float32, f.m*f.outDim))
	dhb, dz1b := upBuf(t, make([]float32, f.m*f.hidden)), upBuf(t, make([]float32, f.m*f.hidden))
	dsq, lossb := upBuf(t, make([]float32, f.m*f.outDim)), upBuf(t, make([]float32, 4))
	gw2, gb2 := upBuf(t, make([]float32, len(f.w2))), upBuf(t, make([]float32, f.outDim))
	gw1, gb1 := upBuf(t, make([]float32, len(f.w1))), upBuf(t, make([]float32, f.hidden))

	igemm(xb.Ptr(), w1b.Ptr(), z1b.Ptr(), f.m, f.hidden, f.inDim, false, false)
	launchBinary(biasAddProgram(f.hidden), z1b, b1b, z1b, f.m*f.hidden)
	launchUnary(unaryProgram(igpu.OpRelu), z1b, hb, f.m*f.hidden)
	igemm(hb.Ptr(), w2b.Ptr(), yhatb.Ptr(), f.m, f.outDim, f.hidden, false, false)
	launchBinary(biasAddProgram(f.outDim), yhatb, b2b, yhatb, f.m*f.outDim)
	launchMSE(mseGradProgram(2/float32(f.m*f.outDim)), yhatb, yb, dyb, dsq, f.m*f.outDim)
	igemm(dyb.Ptr(), hb.Ptr(), gw2.Ptr(), f.outDim, f.hidden, f.m, true, false)
	igpu.ColReduceF32(dyb.Ptr(), gb2.Ptr(), uint64(f.m), uint64(f.outDim), igpu.ReduceSum)
	igemm(dyb.Ptr(), w2b.Ptr(), dhb.Ptr(), f.m, f.hidden, f.outDim, false, true)
	launchReluBwd(reluBwdProgram(), dhb, z1b, dz1b, f.m*f.hidden)
	igemm(xb.Ptr(), dz1b.Ptr(), gw1.Ptr(), f.inDim, f.hidden, f.m, true, false)
	igpu.ColReduceF32(dz1b.Ptr(), gb1.Ptr(), uint64(f.m), uint64(f.hidden), igpu.ReduceSum)

	H = rdF32(t, hb, f.m*f.hidden)
	dY = rdF32(t, dyb, f.m*f.outDim)
	dW2 = rdF32(t, gw2, len(f.w2))
	db2 = rdF32(t, gb2, f.outDim)
	dW1 = rdF32(t, gw1, len(f.w1))
	db1 = rdF32(t, gb1, f.hidden)
	dhbOutLocal := rdF32(t, dhb, f.m*f.hidden)
	dhbOut = dhbOutLocal
	dz1Out = rdF32(t, dz1b, f.m*f.hidden)

	for _, b := range []*igpu.Buffer{xb, yb, w1b, b1b, w2b, b2b, hb, z1b, yhatb, dyb, dhb, dz1b, dsq, lossb, gw2, gb2, gw1, gb1} {
		b.Free()
	}
	return
}

func TestDebugOneStepInternals2(t *testing.T) {
	requireGPU(t)
	f := newMLPFixture(t, 64, 4, 8, 2)
	H, dY, dW2, db2, dW1, db1 := runFwdBwd(t, f)

	// 设备端数据参考
	refYhat := make([]float32, f.m*f.outDim)
	for i := range f.m {
		for o := range f.outDim {
			v := f.b2[o]
			for h := range f.hidden {
				v += H[i*f.hidden+h] * f.w2[h*f.outDim+o]
			}
			refYhat[i*f.outDim+o] = v
		}
	}
	refDY := make([]float32, f.m*f.outDim)
	for i := range refDY {
		refDY[i] = float32(2.0/float64(f.m*f.outDim)) * (refYhat[i] - f.y[i])
	}
	maxDiff("dY vs host-yhat ref", t, dY, refDY)
	t.Logf("refYhat[0..7]=%v", refYhat[:8])
	t.Logf("refH[0..7]=%v", H[:8])

	refDW2 := make([]float32, len(f.w2))
	for o := range f.outDim {
		for h := range f.hidden {
			var s float32
			for i := range f.m {
				s += dY[i*f.outDim+o] * H[i*f.hidden+h]
			}
			refDW2[o*f.hidden+h] = s
		}
	}
	maxDiff("dW2 vs device-data ref", t, dW2, refDW2)

	refDB2 := make([]float32, f.outDim)
	for o := range f.outDim {
		var s float32
		for i := range f.m {
			s += dY[i*f.outDim+o]
		}
		refDB2[o] = s
	}
	maxDiff("db2 vs device-data ref", t, db2, refDB2)

	// 宿主独立前向 H 参考
	hostH := make([]float32, f.m*f.hidden)
	for i := range f.m {
		for h := range f.hidden {
			var z float32
			for p := range f.inDim {
				z += f.x[i*f.inDim+p] * f.w1[p*f.hidden+h]
			}
			z += f.b1[h]
			if z < 0 {
				z = 0
			}
			hostH[i*f.hidden+h] = z
		}
	}
	maxDiff("H vs host ref", t, H, hostH)

	// 反向第二段参考（基于设备 dY + 宿主 w2/H）
	refDH := make([]float32, f.m*f.hidden)
	for i := range f.m {
		for h := range f.hidden {
			var s float32
			for o := range f.outDim {
				s += dY[i*f.outDim+o] * f.w2[h*f.outDim+o]
			}
			refDH[i*f.hidden+h] = s
		}
	}
	maxDiff("dH vs ref", t, dhbOut, refDH)

	refDZ1 := make([]float32, f.m*f.hidden)
	for i := range refDZ1 {
		if H[i] > 0 {
			refDZ1[i] = refDH[i]
		}
	}
	hostDW1 := make([]float32, len(f.w1))
	for p := range f.inDim {
		for h := range f.hidden {
			var s float32
			for i := range f.m {
				s += f.x[i*f.inDim+p] * refDZ1[i*f.hidden+h]
			}
			hostDW1[p*f.hidden+h] = s
		}
	}
	maxDiff("dW1 vs ref", t, dW1, hostDW1)

	hostDB1 := make([]float32, f.hidden)
	for h := range f.hidden {
		var s float32
		for i := range f.m {
			s += refDZ1[i*f.hidden+h]
		}
		hostDB1[h] = s
	}
	maxDiff("db1 vs ref", t, db1, hostDB1)

	// SGD 更新（设备）后重新前向，loss 应等于宿主 loss1
	refDW1 := hostDW1
	refDB1 := hostDB1
	refDW2v := refDW2 // 即 device-data ref（== 真梯度）
	refDB2v := refDB2
	w1b2, b1b2, w2b2, b2b2 := upBuf(t, f.w1), upBuf(t, f.b1), upBuf(t, f.w2), upBuf(t, f.b2)
	gw1b, gb1b := upBuf(t, refDW1), upBuf(t, refDB1)
	gw2b, gb2b := upBuf(t, refDW2v), upBuf(t, refDB2v)
	sgd := sgdProgram(0.1)
	launchSGD(sgd, w1b2, gw1b)
	launchSGD(sgd, b1b2, gb1b)
	launchSGD(sgd, w2b2, gw2b)
	launchSGD(sgd, b2b2, gb2b)
	z1b2 := upBuf(t, make([]float32, f.m*f.hidden))
	h2 := upBuf(t, make([]float32, f.m*f.hidden))
	yh2 := upBuf(t, make([]float32, f.m*f.outDim))
	nw1 := rdF32(t, w1b2, len(f.w1))
	_ = nw1
	xb2 := upBuf(t, f.x)
	igemm(xb2.Ptr(), w1b2.Ptr(), z1b2.Ptr(), f.m, f.hidden, f.inDim, false, false)
	launchBinary(biasAddProgram(f.hidden), z1b2, b1b2, z1b2, f.m*f.hidden)
	launchUnary(unaryProgram(igpu.OpRelu), z1b2, h2, f.m*f.hidden)
	igemm(h2.Ptr(), w2b2.Ptr(), yh2.Ptr(), f.m, f.outDim, f.hidden, false, false)
	launchBinary(biasAddProgram(f.outDim), yh2, b2b2, yh2, f.m*f.outDim)
	var loss1 float64
	gy := igpu.BytesF32(readBuf(t, yh2, f.m*f.outDim*4))
	for i := range gy {
		d := float64(gy[i] - f.y[i])
		loss1 += d * d
	}
	loss1 /= float64(f.m * f.outDim)

	// 鉴别：上传宿主更新后的参数，GPU 前向应得到宿主 loss1
	hostW1 := make([]float32, len(f.w1))
	for i := range hostW1 {
		hostW1[i] = f.w1[i] - 0.1*refDW1[i]
	}
	hostW2 := make([]float32, len(f.w2))
	for i := range hostW2 {
		hostW2[i] = f.w2[i] - 0.1*refDW2v[i]
	}
	hw1b, hw2b := upBuf(t, hostW1), upBuf(t, hostW2)
	igemm(xb2.Ptr(), hw1b.Ptr(), z1b2.Ptr(), f.m, f.hidden, f.inDim, false, false)
	launchBinary(biasAddProgram(f.hidden), z1b2, b1b2, z1b2, f.m*f.hidden)
	launchUnary(unaryProgram(igpu.OpRelu), z1b2, h2, f.m*f.hidden)
	igemm(h2.Ptr(), hw2b.Ptr(), yh2.Ptr(), f.m, f.outDim, f.hidden, false, false)
	launchBinary(biasAddProgram(f.outDim), yh2, b2b2, yh2, f.m*f.outDim)
	var loss1b float64
	gy2 := igpu.BytesF32(readBuf(t, yh2, f.m*f.outDim*4))
	for i := range gy2 {
		d := float64(gy2[i] - f.y[i])
		loss1b += d * d
	}
	loss1b /= float64(f.m * f.outDim)

	gw1v := rdF32(t, w1b2, len(f.w1))
	maxDiff("device-SGD W1 vs host-updated W1", t, gw1v, hostW1)
	t.Logf("fixture 1-step loss: %v (SGD-applied) | host-uploaded-params GPU loss: %v | hostLoss1Ref %v | TrainMLP32 %v",
		loss1, loss1b, hostLoss1Ref(t, f, refDW1, refDB1, refDW2v, refDB2v), 1.5200)
}

func hostLoss1Ref(t *testing.T, f *mlpFixture, dw1, db1, dw2, db2 []float32) float64 {
	t.Helper()
	w1 := make([]float32, len(f.w1))
	for i := range w1 {
		w1[i] = f.w1[i] - 0.1*dw1[i]
	}
	b1 := make([]float32, f.hidden)
	for i := range b1 {
		b1[i] = f.b1[i] - 0.1*db1[i]
	}
	w2 := make([]float32, len(f.w2))
	for i := range w2 {
		w2[i] = f.w2[i] - 0.1*dw2[i]
	}
	b2 := make([]float32, f.outDim)
	for i := range b2 {
		b2[i] = f.b2[i] - 0.1*db2[i]
	}
	var loss float64
	for i := range f.m {
		for o := range f.outDim {
			var v float32
			for h := range f.hidden {
				z := f.b1[h]
				for p := range f.inDim {
					z += f.x[i*f.inDim+p] * w1[p*f.hidden+h]
				}
				if z > 0 {
					v += z * w2[h*f.outDim+o]
				}
			}
			v += b2[o]
			d := float64(v - f.y[i*f.outDim+o])
			loss += d * d
		}
	}
	return loss / float64(f.m*f.outDim)
}
