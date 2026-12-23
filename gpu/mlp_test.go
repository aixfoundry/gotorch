package gpu

import (
	"math"
	"math/rand"
	"testing"
)

// TestTrainMLP32 收敛 + 边界一致性：GPU 训练后的权重在 CPU 前向下的损失
// 应与 GPU 报告的 FinalLoss 一致，且相对初始损失显著下降。
func TestTrainMLP32(t *testing.T) {
	requireGPU(t)
	const (
		m, inDim, hidden, outDim = 256, 8, 32, 4
		steps                    = 2000
		lr                       = 0.3
	)
	rng := rand.New(rand.NewSource(11))
	// 可精确表示的目标：线性真值（2 层 MLP 能拟合到近零损失）
	wTrue := make([]float32, inDim*outDim)
	for i := range wTrue {
		wTrue[i] = float32(rng.NormFloat64())
	}
	x := make([]float32, m*inDim)
	y := make([]float32, m*outDim)
	for i := range m {
		for j := range inDim {
			x[i*inDim+j] = float32(rng.NormFloat64())
		}
		for o := range outDim {
			for j := range inDim {
				y[i*outDim+o] += x[i*inDim+j] * wTrue[j*outDim+o]
			}
		}
	}

	res, err := TrainMLP32(x, y, m, inDim, hidden, outDim, steps, lr, 42)
	if err != nil {
		t.Fatal(err)
	}
	t.Logf("loss: initial=%v final=%v", res.InitialLoss, res.FinalLoss)
	if !(res.FinalLoss < res.InitialLoss*0.05) {
		t.Fatalf("insufficient convergence: initial=%v final=%v", res.InitialLoss, res.FinalLoss)
	}

	// 纯 Go 前向：验证返回的权重
	var mse float64
	for i := range m {
		for o := range outDim {
			var v float32
			for h := range hidden {
				z := res.B1[h]
				for p := range inDim {
					z += x[i*inDim+p] * res.W1[p*hidden+h]
				}
				if z > 0 {
					v += z * res.W2[h*outDim+o]
				}
			}
			v += res.B2[o]
			d := float64(v - y[i*outDim+o])
			mse += d * d
		}
	}
	mse /= float64(m * outDim)
	t.Logf("CPU forward loss with GPU weights: %v (GPU final %v)", mse, res.FinalLoss)
	if math.Abs(mse-float64(res.FinalLoss)) > 1e-3*math.Max(1, float64(res.FinalLoss)) {
		t.Fatalf("CPU forward loss %v diverges from GPU final %v", mse, res.FinalLoss)
	}
	if res.FinalLoss > 1.0 {
		t.Fatalf("final loss too high for linear target: %v", res.FinalLoss)
	}
}

// TestTrainMLP32OneStepReference: 宿主参考实现（同初始化、1 步）与 GPU 单步
// 后的 loss 对比——把梯度正确性与收敛速度解耦。
func TestTrainMLP32OneStepReference(t *testing.T) {
	requireGPU(t)
	const (
		m, inDim, hidden, outDim = 64, 4, 8, 2
		lr                       = 0.1
	)
	rng := rand.New(rand.NewSource(42))
	he := func(fanIn int) float32 { return float32(math.Sqrt(2 / float64(fanIn))) }
	draw := func(n int, std float32) []float32 {
		s := make([]float32, n)
		for i := range s {
			s[i] = float32(rng.NormFloat64()) * std
		}
		return s
	}
	w1 := draw(inDim*hidden, he(inDim))
	w2 := draw(hidden*outDim, he(hidden))
	x := draw(m*inDim, 1)
	y := draw(m*outDim, 1)

	// 与 TrainMLP32 相同的参数获取：seed 42 下 GPU 内部也按 w1,w2 顺序抽取。
	res, err := TrainMLP32(x, y, m, inDim, hidden, outDim, 1, lr, 42)
	if err != nil {
		t.Fatal(err)
	}

	// 宿主参考 1 步
	fwdLoss := func(W1, B1, W2, B2 []float32) float64 {
		var loss float64
		for i := range m {
			z1 := make([]float32, hidden)
			for h := range hidden {
				v := B1[h]
				for p := range inDim {
					v += x[i*inDim+p] * W1[p*hidden+h]
				}
				if v < 0 {
					v = 0
				}
				z1[h] = v
			}
			for o := range outDim {
				v := B2[o]
				for h := range hidden {
					v += z1[h] * W2[h*outDim+o]
				}
				d := float64(v - y[i*outDim+o])
				loss += d * d
			}
		}
		return loss / float64(m*outDim)
	}
	hostLoss0 := fwdLoss(w1, make([]float32, hidden), w2, make([]float32, outDim))

	// 手推 1 步
	b1 := make([]float32, hidden)
	b2 := make([]float32, outDim)
	for it := 0; it < 1; it++ {
		dw1 := make([]float32, len(w1))
		db1 := make([]float32, hidden)
		dw2 := make([]float32, len(w2))
		db2 := make([]float32, outDim)
		for i := range m {
			z1 := make([]float32, hidden)
			mask := make([]bool, hidden)
			for h := range hidden {
				v := b1[h]
				for p := range inDim {
					v += x[i*inDim+p] * w1[p*hidden+h]
				}
				z1[h], mask[h] = float32(math.Max(float64(v), 0)), v > 0
			}
			for o := range outDim {
				v := b2[o]
				for h := range hidden {
					v += z1[h] * w2[h*outDim+o]
				}
				d := float32(2.0 / float64(m*outDim) * float64(v-y[i*outDim+o]))
				for h := range hidden {
					dw2[h*outDim+o] += z1[h] * d
					if mask[h] {
						dz := d * w2[h*outDim+o]
						db1[h] += dz
						for p := range inDim {
							dw1[p*hidden+h] += x[i*inDim+p] * dz
						}
					}
				}
				db2[o] += d
			}
		}
		for i := range w1 {
			w1[i] -= lr * dw1[i]
		}
		for i := range b1 {
			b1[i] -= lr * db1[i]
		}
		for i := range w2 {
			w2[i] -= lr * dw2[i]
		}
		for i := range b2 {
			b2[i] -= lr * db2[i]
		}
	}
	hostLoss1 := fwdLoss(w1, b1, w2, b2)
	t.Logf("GPU: initial=%v final(1step)=%v | host: loss0=%v loss1=%v",
		res.InitialLoss, res.FinalLoss, hostLoss0, hostLoss1)

	maxDiff := func(name string, g, h []float32) {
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
		t.Logf("  %s: max diff %v at [%d] (gpu %v host %v)", name, md, at, g[at], h[at])
	}
	maxDiff("W1", res.W1, w1)
	maxDiff("B1", res.B1, b1)
	maxDiff("W2", res.W2, w2)
	maxDiff("B2", res.B2, b2)
	if !almostEq([]float32{res.InitialLoss}, []float32{float32(hostLoss0)}, 1e-3) {
		t.Fatalf("initial loss mismatch: GPU %v vs host %v", res.InitialLoss, hostLoss0)
	}
	if !almostEq([]float32{res.FinalLoss}, []float32{float32(hostLoss1)}, 1e-3) {
		t.Fatalf("1-step loss mismatch: GPU %v vs host %v", res.FinalLoss, hostLoss1)
	}
}

// TestTrainMLPAutoConverges 验证 autograd 引擎驱动的设备驻留训练：
// 与 TrainMLP32 同 fixture/初始化/超参，收敛水平一致。
func TestTrainMLPAutoConverges(t *testing.T) {
	requireGPU(t)
	rng := rand.New(rand.NewSource(100))
	const m, inDim, hidden, outDim, steps = 64, 4, 8, 2, 300
	x := randnF32(rng, m*inDim)
	y := make([]float32, m*outDim)
	for i := range m {
		y[i*outDim] = 2*x[i*inDim] - 0.5*x[i*inDim+1] + 0.1
		y[i*outDim+1] = x[i*inDim+2] + 3*x[i*inDim+3]
	}
	got, err := TrainMLPAuto(x, y, m, inDim, hidden, outDim, steps, 0.1, 42)
	if err != nil {
		t.Fatal(err)
	}
	ref, err := TrainMLP32(x, y, m, inDim, hidden, outDim, steps, 0.1, 42)
	if err != nil {
		t.Fatal(err)
	}
	t.Logf("autograd loss: initial=%v final=%v | kernel trainer final=%v",
		got.InitialLoss, got.FinalLoss, ref.FinalLoss)
	if got.FinalLoss > 1.0 {
		t.Fatalf("autograd training did not converge: %v", got.FinalLoss)
	}
	// 两路径算子顺序一致但融合程序不同，允许小容差
	if math.Abs(float64(got.FinalLoss)-float64(ref.FinalLoss)) > 1e-3*math.Max(1, float64(ref.FinalLoss)) {
		t.Fatalf("autograd final %v vs kernel trainer %v", got.FinalLoss, ref.FinalLoss)
	}
}

func randnF32(rng *rand.Rand, n int) []float32 {
	s := make([]float32, n)
	for i := range s {
		s[i] = float32(rng.NormFloat64())
	}
	return s
}
