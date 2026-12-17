package gotorch

import (
	"math"
	"slices"
	"testing"
)

// autocast_test.go：torch.amp.autocast("cpu") 语义逐项钉 PyTorch CPU 探针
// （torch 2.4.0+cu121，wrapper gotorch-py3；数值 pin 的输入与探针一致，
// f32 容差显式写为 1e-4，位型 pin 精确逐位）。Autocast 闭包取 V=error
// 形态（Go 推断无法从 (tensor, error) 元组闭包推 V，沿 NoGradV 先例）。

// bf16Bits 以 uint16 位型读出（探针按 .view(torch.uint16) 钉值）。
func bf16Bits(t *Tensor[BFloat16]) []uint16 {
	out := make([]uint16, t.Impl.Numel)
	for i := range out {
		out[i] = t.Impl.Data[i].bits
	}
	return out
}

func f16Bits(t *Tensor[Float16]) []uint16 {
	out := make([]uint16, t.Impl.Numel)
	for i := range out {
		out[i] = t.Impl.Data[i].bits
	}
	return out
}

func nearF32(t *testing.T, name string, got, want []float32) {
	t.Helper()
	if len(got) != len(want) {
		t.Fatalf("%s: len %d != %d", name, len(got), len(want))
	}
	for i := range want {
		if math.Abs(float64(got[i]-want[i])) > 1e-4 {
			t.Fatalf("%s: got %v, want %v (tol 1e-4)", name, got, want)
		}
	}
}

// probeMats: a=[[1.5,-2.25],[0.125,3.0]], b=[[2.0,0.5],[-1.0,4.0]]。
func probeMats() (*Tensor[float32], *Tensor[float32], error) {
	a, err := New([]float32{1.5, -2.25, 0.125, 3.0}, 2, 2)
	if err != nil {
		return nil, nil, err
	}
	b, err := New([]float32{2.0, 0.5, -1.0, 4.0}, 2, 2)
	if err != nil {
		return nil, nil, err
	}
	return a, b, nil
}

// inBF16 在 bf16 区域内跑 op（V=error 形态闭包）。
func inBF16[T DType](op func() (*Tensor[T], error)) (*Tensor[T], error) {
	var out *Tensor[T]
	err := Autocast(func() error {
		var e error
		out, e = op()
		return e
	}, AutocastBFloat16)
	return out, err
}

func inF16[T DType](op func() (*Tensor[T], error)) (*Tensor[T], error) {
	var out *Tensor[T]
	err := Autocast(func() error {
		var e error
		out, e = op()
		return e
	}, AutocastFloat16)
	return out, err
}

// 探针：bf16 区内 a@b → bits [16552,49412,49200,16705]，且逐位等于显式
// cast+mm（torch.equal=True）。
func TestAutocastMmBF16Region(t *testing.T) {
	a, b, err := probeMats()
	if err != nil {
		t.Fatal(err)
	}
	y, err := inBF16(func() (*Tensor[BFloat16], error) { return AutocastMm[BFloat16](a, b) })
	if err != nil {
		t.Fatal(err)
	}
	if got := bf16Bits(y); !slices.Equal(got, []uint16{16552, 49412, 49200, 16705}) {
		t.Fatalf("probe pin: bf16 bits = %v, want [16552 49412 49200 16705]", got)
	}
	a16, err := CastTo[float32, BFloat16](a)
	if err != nil {
		t.Fatal(err)
	}
	b16, err := CastTo[float32, BFloat16](b)
	if err != nil {
		t.Fatal(err)
	}
	ref, err := MM(a16, b16)
	if err != nil {
		t.Fatal(err)
	}
	if !slices.Equal(bf16Bits(y), bf16Bits(ref)) {
		t.Fatal("region mm is not bitwise equal to explicit cast+mm")
	}
}

// 探针：f16 区内同输入 → f16 bits [17728,51232,49536,18952]。
func TestAutocastMmF16Region(t *testing.T) {
	a, b, err := probeMats()
	if err != nil {
		t.Fatal(err)
	}
	y, err := inF16(func() (*Tensor[Float16], error) { return AutocastMm[Float16](a, b) })
	if err != nil {
		t.Fatal(err)
	}
	if got := f16Bits(y); !slices.Equal(got, []uint16{17728, 51232, 49536, 18952}) {
		t.Fatalf("probe pin: f16 bits = %v, want [17728 51232 49536 18952]", got)
	}
}

// 探针：嵌套区域内外两层赢、退出逐层恢复。
func TestAutocastNestingInnerWins(t *testing.T) {
	a, b, err := probeMats()
	if err != nil {
		t.Fatal(err)
	}
	outer, err := inBF16(func() (*Tensor[BFloat16], error) {
		inner, err := inF16(func() (*Tensor[Float16], error) { return AutocastMm[Float16](a, b) })
		if err != nil {
			return nil, err
		}
		if len(f16Bits(inner)) != 4 {
			t.Fatal("inner f16 output missing")
		}
		return AutocastMm[BFloat16](a, b)
	})
	if err != nil {
		t.Fatal(err)
	}
	if got := bf16Bits(outer); !slices.Equal(got, []uint16{16552, 49412, 49200, 16705}) {
		t.Fatalf("outer bf16 region corrupted by nested f16 region: %v", got)
	}
	if IsAutocastEnabled() {
		t.Fatal("region leaked after exit")
	}
}

// 探针：退出恢复（区外 mm=f32 [5.25,-8.25,-2.75,12.0625]）；区外 inert
// 直通逐位等于原 op；区外 C≠T 报错。
func TestAutocastExitRestoresAndInertPath(t *testing.T) {
	a, b, err := probeMats()
	if err != nil {
		t.Fatal(err)
	}
	y, err := AutocastMm[float32](a, b)
	if err != nil {
		t.Fatal(err)
	}
	ref, err := MM(a, b)
	if err != nil {
		t.Fatal(err)
	}
	if !slices.Equal(y.Impl.Data, ref.Impl.Data) {
		t.Fatal("inert path differs from plain MM")
	}
	want := []float32{5.25, -8.25, -2.75, 12.0625}
	if !slices.Equal(y.Impl.Data, want) {
		t.Fatalf("probe pin: %v, want %v", y.Impl.Data, want)
	}
	if _, err := AutocastMm[BFloat16](a, b); err == nil {
		t.Fatal("inactive region with C!=T must error")
	}
}

// 探针：f64 输入永不 cast（区内 linear_f64→float64）。
func TestAutocastF64NeverCast(t *testing.T) {
	a, err := New([]float64{1.5, -2.25, 0.125, 3.0}, 2, 2)
	if err != nil {
		t.Fatal(err)
	}
	b, err := New([]float64{2.0, 0.5, -1.0, 4.0}, 2, 2)
	if err != nil {
		t.Fatal(err)
	}
	y, err := inBF16(func() (*Tensor[float64], error) { return AutocastMm[float64](a, b) })
	if err != nil {
		t.Fatal(err)
	}
	ref, err := MM(a, b)
	if err != nil {
		t.Fatal(err)
	}
	if !slices.Equal(y.Impl.Data, ref.Impl.Data) {
		t.Fatal("f64 must not be cast inside the region")
	}
	if _, err := inBF16(func() (*Tensor[BFloat16], error) { return AutocastMm[BFloat16](a, b) }); err == nil {
		t.Fatal("f64 input with lower C must error")
	}
}

// 探针：addmm(beta=2, alpha=0.5) 区内 → bits [16488,49316,16160,16672]，
// 逐位等于 2·input + 0.5·(a@b)（全 bf16）。
func TestAutocastAddmmScalars(t *testing.T) {
	a, b, err := probeMats()
	if err != nil {
		t.Fatal(err)
	}
	in, err := New([]float32{0.5, -0.5, 1.0, 2.0}, 2, 2)
	if err != nil {
		t.Fatal(err)
	}
	y, err := inBF16(func() (*Tensor[BFloat16], error) {
		return AutocastAddmm[BFloat16](in, a, b, 2.0, 0.5)
	})
	if err != nil {
		t.Fatal(err)
	}
	if got := bf16Bits(y); !slices.Equal(got, []uint16{16488, 49316, 16160, 16672}) {
		t.Fatalf("probe pin: addmm bits = %v, want [16488 49316 16160 16672]", got)
	}
}

// 探针：F.linear(x,w,b) 区内 → bits [48909,16282,16013,48826]（Addmm 通路）。
func TestAutocastLinearBf16(t *testing.T) {
	w, err := New([]float32{0.1, -0.2, 0.3, 0.0, 0.5, -0.25}, 2, 3)
	if err != nil {
		t.Fatal(err)
	}
	bias, err := New([]float32{0.05, -0.05}, 2)
	if err != nil {
		t.Fatal(err)
	}
	x, err := New([]float32{1.0, 2.0, -1.0, 0.5, -0.5, 0.25}, 2, 3)
	if err != nil {
		t.Fatal(err)
	}
	y, err := inBF16(func() (*Tensor[BFloat16], error) { return AutocastLinear[BFloat16](x, w, bias) })
	if err != nil {
		t.Fatal(err)
	}
	if got := bf16Bits(y); !slices.Equal(got, []uint16{48909, 16282, 16013, 48826}) {
		t.Fatalf("probe pin: linear bits = %v, want [48909 16282 16013 48826]", got)
	}
	y2, err := inBF16(func() (*Tensor[BFloat16], error) { return AutocastLinear[BFloat16](x, w, nil) })
	if err != nil {
		t.Fatal(err)
	}
	if y2.Impl.Numel != 4 {
		t.Fatalf("bias-nil path numel = %d", y2.Impl.Numel)
	}
}

// 探针：conv2d 区内 → bit 49216（=10.0），逐位等于 cast 后 conv2d；conv 族
// 其余形态区内输出 = lower dtype 冒烟。探针还钉：mv/bilinear/embedding 不
// 在 CPU cast 清单（区内保持 f32），不设 autocast 入口。
func TestAutocastConvFamily(t *testing.T) {
	x, err := New([]float32{1, 2, 3, 4}, 1, 1, 2, 2)
	if err != nil {
		t.Fatal(err)
	}
	w, err := New([]float32{1, 0, 0, -1}, 1, 1, 2, 2)
	if err != nil {
		t.Fatal(err)
	}
	y, err := inBF16(func() (*Tensor[BFloat16], error) {
		return AutocastConv2d[BFloat16](x, w, nil, []int{1}, []int{0}, []int{1}, 1)
	})
	if err != nil {
		t.Fatal(err)
	}
	if got := bf16Bits(y); !slices.Equal(got, []uint16{49216}) {
		t.Fatalf("probe pin: conv2d bits = %v, want [49216]", got)
	}
	x1, err := New([]float32{0.25, -1.5, 2.0, 0.5, 1.25, -0.75, 0.5, -2.0, 1.0, 0.5, 1.5, -0.5}, 1, 1, 12)
	if err != nil {
		t.Fatal(err)
	}
	xt, err := x1.Reshape(1, 1, 3, 4)
	if err != nil {
		t.Fatal(err)
	}
	x5, err := xt.Reshape(1, 1, 1, 3, 4)
	if err != nil {
		t.Fatal(err)
	}
	w1, err := New([]float32{0.1, 0.2, -0.3, 0.4, -0.5, 0.25}, 2, 1, 3)
	if err != nil {
		t.Fatal(err)
	}
	b1, err := New([]float32{1, 2, 3, 4}, 1, 2, 2)
	if err != nil {
		t.Fatal(err)
	}
	b2, err := New([]float32{1, 0, 0, 1}, 1, 2, 2)
	if err != nil {
		t.Fatal(err)
	}
	in2, err := New([]float32{1, 2, 3, 4}, 2, 2)
	if err != nil {
		t.Fatal(err)
	}
	inb, err := New([]float32{1, 2, 3, 4}, 1, 2, 2)
	if err != nil {
		t.Fatal(err)
	}
	ops := []struct {
		name string
		run  func() (*Tensor[BFloat16], error)
	}{
		{"conv1d", func() (*Tensor[BFloat16], error) { return AutocastConv1d[BFloat16](x1, w1, nil, 1, 0, 1, 1) }},
		{"conv3d", func() (*Tensor[BFloat16], error) {
			w5, err := w1.Reshape(2, 1, 1, 1, 3)
			if err != nil {
				return nil, err
			}
			return AutocastConv3d[BFloat16](x5, w5, nil, []int{1}, []int{0}, []int{1}, 1)
		}},
		{"convtranspose1d", func() (*Tensor[BFloat16], error) {
			wt1, err := w1.Reshape(1, 2, 3)
			if err != nil {
				return nil, err
			}
			return AutocastConvTranspose1d[BFloat16](x1, wt1, nil, 1, 0, 1, 0, 1)
		}},
		{"convtranspose2d", func() (*Tensor[BFloat16], error) {
			wtt, err := w1.Reshape(1, 2, 1, 3)
			if err != nil {
				return nil, err
			}
			return AutocastConvTranspose2d[BFloat16](xt, wtt, nil, []int{1, 1}, []int{0, 0}, []int{0, 0}, []int{1, 1}, 1)
		}},
		{"convtranspose3d", func() (*Tensor[BFloat16], error) {
			// 形状沿 f16_r4 钉值用例（x [1,3,2,4,4]，w [3,2,2,2,2]，stride 2）。
			x3d, err := New(make([]float32, 96), 1, 3, 2, 4, 4)
			if err != nil {
				return nil, err
			}
			for i := range x3d.Impl.Data {
				x3d.Impl.Data[i] = float32(i%7) - 1.5
			}
			w3d, err := New(make([]float32, 48), 3, 2, 2, 2, 2)
			if err != nil {
				return nil, err
			}
			for i := range w3d.Impl.Data {
				w3d.Impl.Data[i] = float32(i%5) - 1
			}
			return AutocastConvTranspose3d[BFloat16](x3d, w3d, nil, []int{2, 2, 2}, []int{0, 0, 0}, []int{0, 0, 0}, []int{1, 1, 1}, 1)
		}},
		{"bmm", func() (*Tensor[BFloat16], error) { return AutocastBmm[BFloat16](b1, b2) }},
		{"addbmm", func() (*Tensor[BFloat16], error) { return AutocastAddbmm[BFloat16](in2, b1, b2, 1, 1) }},
		{"baddbmm", func() (*Tensor[BFloat16], error) { return AutocastBaddbmm[BFloat16](inb, b1, b2, 1, 1) }},
		{"matmul-1d", func() (*Tensor[BFloat16], error) {
			v, err := New([]float32{1, -1}, 2)
			if err != nil {
				return nil, err
			}
			m, err := New([]float32{1, 2, 3, 4}, 2, 2)
			if err != nil {
				return nil, err
			}
			return AutocastMatMul[BFloat16](v, m)
		}},
	}
	for _, op := range ops {
		out, err := inBF16(op.run)
		if err != nil {
			t.Fatalf("%s: %v", op.name, err)
		}
		if len(bf16Bits(out)) == 0 {
			t.Fatalf("%s: empty output", op.name)
		}
	}
}

// 探针：fp32 清单（softmax）与非清单算子在区内保持 f32 —— gotorch 由
// 「清单外入口不读模式」构造性保证；逐位等于区外调用。
func TestAutocastFP32ListUntouched(t *testing.T) {
	x, err := New([]float32{0.5, -1.5, 2.0, -0.25}, 2, 2)
	if err != nil {
		t.Fatal(err)
	}
	sm, err := inBF16(func() (*Tensor[float32], error) { return Softmax(x, 1) })
	if err != nil {
		t.Fatal(err)
	}
	ref, err := Softmax(x, 1)
	if err != nil {
		t.Fatal(err)
	}
	if !slices.Equal(sm.Impl.Data, ref.Impl.Data) {
		t.Fatal("softmax must stay fp32 inside the region")
	}
	ab, err := inBF16(func() (*Tensor[float32], error) { return Abs(x) })
	if err != nil {
		t.Fatal(err)
	}
	wantAbs := []float32{0.5, 1.5, 2.0, 0.25}
	if !slices.Equal(ab.Impl.Data, wantAbs) {
		t.Fatalf("abs probe pin: %v, want %v", ab.Impl.Data, wantAbs)
	}
}

// 探针：区内 y=a@b，loss=(y*y).sum()，区外 backward → 梯度经 cast 节点回
// 到 f32 叶子：grad_a=[12.75,-76.5,1.0625,102]、grad_b=[15.0625,-21.75,
// -40,109.5]（f32 精确值，容差 1e-4）。
func TestAutocastBackwardCastGrad(t *testing.T) {
	a, b, err := probeMats()
	if err != nil {
		t.Fatal(err)
	}
	if err := a.SetRequiresGrad(true); err != nil {
		t.Fatal(err)
	}
	if err := b.SetRequiresGrad(true); err != nil {
		t.Fatal(err)
	}
	y, err := inBF16(func() (*Tensor[BFloat16], error) { return AutocastMm[BFloat16](a, b) })
	if err != nil {
		t.Fatal(err)
	}
	sq, err := Mul(y, y)
	if err != nil {
		t.Fatal(err)
	}
	loss, err := Sum(sq)
	if err != nil {
		t.Fatal(err)
	}
	if err := loss.Backward(nil); err != nil {
		t.Fatal(err)
	}
	if a.Grad() == nil {
		t.Fatal("no grad on leaf a")
	}
	nearF32(t, "grad_a", a.Grad().Impl.Data, []float32{12.75, -76.5, 1.0625, 102.0})
	nearF32(t, "grad_b", b.Grad().Impl.Data, []float32{15.0625, -21.75, -40.0, 109.5})
}

// 探针：bf16 区内两步 SGD(lr=0.1) 训练冒烟（CPU bf16 无 GradScaler：bf16
// 指数域与 f32 同宽，无 overflow→inf 风险）；区内嵌 NoGrad 推理（probe:
// 输出 bf16 且无 grad_fn）。losses=[5.7868…,1.6952…]，step1 梯度钉值
// （f32 容差 1e-4）。
func TestAutocastTrainingSmokeWithNoGrad(t *testing.T) {
	w, err := New([]float32{0.1, -0.2, 0.3, 0.0, 0.5, -0.25}, 2, 3)
	if err != nil {
		t.Fatal(err)
	}
	bias, err := New([]float32{0.05, -0.05}, 2)
	if err != nil {
		t.Fatal(err)
	}
	if err := w.SetRequiresGrad(true); err != nil {
		t.Fatal(err)
	}
	if err := bias.SetRequiresGrad(true); err != nil {
		t.Fatal(err)
	}
	xs := [][]float32{{1.0, 2.0, -1.0, 0.5, -0.5, 0.25}, {-1.0, 0.5, 2.0, 1.5, 1.0, -0.5}}
	ts := [][]float32{{1.0, 0.0, 0.0, 1.0}, {0.5, -0.5, 1.0, 0.0}}
	// 标量 SGD（lr=0.1）直写叶子数据，等价 optim.SGD 无动量路径（root 测试
	// 不能 import optim：环）。
	sgdStep := func(ps ...*Tensor[float32]) {
		for _, p := range ps {
			g := p.Grad()
			for i := range p.Impl.Data {
				p.Impl.Data[i] -= 0.1 * g.Impl.Data[i]
			}
		}
	}
	losses := make([]float32, 0, 2)
	var step1WGrad, step1BGrad, step2WGrad, step2BGrad []float32
	// 每 step 一个区域（torch 推荐形态；probe5b 钉：连续区域生命周期内
	// torch 缓存输入 cast，区域内更新权重会复用旧 cast。gotorch 无 cast
	// 缓存、逐调用重 cast，与 per-step 区域语义一致）。
	for step := range 2 {
		trainErr := Autocast(func() error {
			x, err := New(xs[step], 2, 3)
			if err != nil {
				return err
			}
			tgt, err := New(ts[step], 2, 2)
			if err != nil {
				return err
			}
			y, err := AutocastLinear[BFloat16](x, w, bias)
			if err != nil {
				return err
			}
			// 区内嵌 NoGrad（probe: 输出 bf16 且无 grad_fn）。
			var ng *Tensor[BFloat16]
			xt, err := x.T()
			if err != nil {
				return err
			}
			if ngErr := NoGrad(func() error {
				var e error
				ng, e = AutocastMm[BFloat16](x, xt)
				return e
			}); ngErr != nil {
				return ngErr
			}
			if ng.Impl.GradFn != nil {
				t.Fatal("NoGrad inside autocast must not record graph")
			}
			// loss 保持 bf16 域（gotorch CastTo backward 是到源张量的恒等
			// 直通并就地终止，不在非叶子 cast 处续传——probe5e 按此形态钉值）。
			tgt16, err := CastTo[float32, BFloat16](tgt)
			if err != nil {
				return err
			}
			diff, err := Sub(y, tgt16)
			if err != nil {
				return err
			}
			sq, err := Mul(diff, diff)
			if err != nil {
				return err
			}
			loss, err := Sum(sq)
			if err != nil {
				return err
			}
			if err := loss.Backward(nil); err != nil {
				return err
			}
			losses = append(losses, float32(asFloat64(loss.Impl.Data[0])))
			if step == 0 {
				step1WGrad = append([]float32{}, w.Grad().Impl.Data...)
				step1BGrad = append([]float32{}, bias.Grad().Impl.Data...)
			} else {
				step2WGrad = append([]float32{}, w.Grad().Impl.Data...)
				step2BGrad = append([]float32{}, bias.Grad().Impl.Data...)
			}
			return nil
		}, AutocastBFloat16)
		if trainErr != nil {
			t.Fatal(trainErr)
		}
		sgdStep(w, bias)
		w.ZeroGrad()
		bias.ZeroGrad()
	}
	if IsAutocastEnabled() {
		t.Fatal("region must be off after exit")
	}
	// probe5e pin（per-step 区域）。loss0 相差一个 bf16 ulp：gotorch Sum 的
	// bf16 顺序折叠加 vs torch f32 累加一次 RNE（既有 reduce 内核语义），
	// 显式容差 0.05；loss1 逐位同值；两步梯度精确同值（tol 1e-4）。
	if math.Abs(float64(losses[0]-5.75)) > 0.05 {
		t.Fatalf("probe5e pin: loss0 = %v, want 5.75 (tol one bf16 ulp)", losses[0])
	}
	nearF32(t, "loss1", []float32{losses[1]}, []float32{0.79296875})
	nearF32(t, "step1 wgrad", step1WGrad, []float32{-2.8125, -6.46875, 3.234375, 1.046875, 6.1875, -3.09375})
	nearF32(t, "step1 bgrad", step1BGrad, []float32{-2.546875, -0.3125})
	nearF32(t, "step2 wgrad", step2WGrad, []float32{1.8046875, 0.2734375, -1.9296875, -2.265625, -0.00390625, 2.90625})
	nearF32(t, "step2 bgrad", step2BGrad, []float32{-0.125, 0.640625})
	if len(w.Impl.Data) != 6 {
		t.Fatal("weight corrupted")
	}
}

// 方法形态与函数形态一致性抽样（dual-form 约定）。
func TestAutocastMethodForms(t *testing.T) {
	a, b, err := probeMats()
	if err != nil {
		t.Fatal(err)
	}
	ym, err := inBF16(func() (*Tensor[BFloat16], error) { return a.AutocastMm[BFloat16](b) })
	if err != nil {
		t.Fatal(err)
	}
	yf, err := inBF16(func() (*Tensor[BFloat16], error) { return AutocastMm[BFloat16](a, b) })
	if err != nil {
		t.Fatal(err)
	}
	if !slices.Equal(bf16Bits(ym), bf16Bits(yf)) {
		t.Fatal("AutocastMm method/function mismatch")
	}
	w, err := New([]float32{0.1, -0.2, 0.3, 0.0, 0.5, -0.25}, 2, 3)
	if err != nil {
		t.Fatal(err)
	}
	x, err := New([]float32{1.0, 2.0, -1.0, 0.5, -0.5, 0.25}, 2, 3)
	if err != nil {
		t.Fatal(err)
	}
	lm, err := inBF16(func() (*Tensor[BFloat16], error) { return x.AutocastLinear[BFloat16](w, nil) })
	if err != nil {
		t.Fatal(err)
	}
	lf, err := inBF16(func() (*Tensor[BFloat16], error) { return AutocastLinear[BFloat16](x, w, nil) })
	if err != nil {
		t.Fatal(err)
	}
	if !slices.Equal(bf16Bits(lm), bf16Bits(lf)) {
		t.Fatal("AutocastLinear method/function mismatch")
	}
}

// 模式 API：SetAutocastEnabled/SetAutocastDtype（默认目标 bf16）/退出恢复。
func TestAutocastModeAPI(t *testing.T) {
	if IsAutocastEnabled() {
		t.Fatal("default must be off")
	}
	SetAutocastEnabled(true)
	if !IsAutocastEnabled() {
		t.Fatal("SetAutocastEnabled(true) had no effect")
	}
	SetAutocastDtype(AutocastFloat16)
	a, b, err := probeMats()
	if err != nil {
		t.Fatal(err)
	}
	if _, err := AutocastMm[Float16](a, b); err != nil {
		t.Fatalf("f16 target imperative region: %v", err)
	}
	SetAutocastDtype(AutocastBFloat16)
	y, err := AutocastMm[BFloat16](a, b)
	if err != nil {
		t.Fatal(err)
	}
	if got := bf16Bits(y); !slices.Equal(got, []uint16{16552, 49412, 49200, 16705}) {
		t.Fatalf("default target must be bf16: %v", got)
	}
	SetAutocastEnabled(false)
	if IsAutocastEnabled() {
		t.Fatal("exit restore failed")
	}
}

// TestAutocastMethodFormsAll 11 个 0% 覆盖的方法形式全量对拍：区内方法
// 形式逐位等于同区函数形式（AutocastMm/Linear 抽查已在既有测试，此处补
// MatMul/Bmm/Addmm/Addbmm/Baddbmm/Conv1-3d/ConvTranspose1-3d 八个）。
func TestAutocastMethodFormsAll(t *testing.T) {
	a, b, err := probeMats()
	if err != nil {
		t.Fatal(err)
	}
	// mm 族方法 vs 函数。
	cases := []struct {
		name string
		fn   func() (*Tensor[BFloat16], error)
		mth  func() (*Tensor[BFloat16], error)
	}{
		{"MatMul", func() (*Tensor[BFloat16], error) { return AutocastMatMul[BFloat16](a, b) },
			func() (*Tensor[BFloat16], error) { return a.AutocastMatMul[BFloat16](b) }},
		{"Bmm", func() (*Tensor[BFloat16], error) {
			a3, e := a.Reshape(1, 2, 2)
			if e != nil {
				return nil, e
			}
			b3, e := b.Reshape(1, 2, 2)
			if e != nil {
				return nil, e
			}
			return AutocastBmm[BFloat16](a3, b3)
		}, func() (*Tensor[BFloat16], error) {
			a3, e := a.Reshape(1, 2, 2)
			if e != nil {
				return nil, e
			}
			b3, e := b.Reshape(1, 2, 2)
			if e != nil {
				return nil, e
			}
			return a3.AutocastBmm[BFloat16](b3)
		}},
		{"Addmm", func() (*Tensor[BFloat16], error) { return AutocastAddmm[BFloat16](a, a, b, 1, 1) },
			func() (*Tensor[BFloat16], error) { return a.AutocastAddmm[BFloat16](a, b, 1, 1) }},
		{"Addbmm", func() (*Tensor[BFloat16], error) {
			a3, e := a.Reshape(1, 2, 2)
			if e != nil {
				return nil, e
			}
			b3, e := b.Reshape(1, 2, 2)
			if e != nil {
				return nil, e
			}
			return AutocastAddbmm[BFloat16](a, a3, b3, 1, 1)
		}, func() (*Tensor[BFloat16], error) {
			a3, e := a.Reshape(1, 2, 2)
			if e != nil {
				return nil, e
			}
			b3, e := b.Reshape(1, 2, 2)
			if e != nil {
				return nil, e
			}
			return a.AutocastAddbmm[BFloat16](a3, b3, 1, 1)
		}},
		{"Baddbmm", func() (*Tensor[BFloat16], error) {
			a3, e := a.Reshape(1, 2, 2)
			if e != nil {
				return nil, e
			}
			b3, e := b.Reshape(1, 2, 2)
			if e != nil {
				return nil, e
			}
			return AutocastBaddbmm[BFloat16](a3, a3, b3, 1, 1)
		}, func() (*Tensor[BFloat16], error) {
			a3, e := a.Reshape(1, 2, 2)
			if e != nil {
				return nil, e
			}
			b3, e := b.Reshape(1, 2, 2)
			if e != nil {
				return nil, e
			}
			return a3.AutocastBaddbmm[BFloat16](a3, b3, 1, 1)
		}},
		{"Conv1d", func() (*Tensor[BFloat16], error) {
			x, w, e := conv1Probe()
			if e != nil {
				return nil, e
			}
			return AutocastConv1d[BFloat16](x, w, nil, 1, 0, 1, 1)
		}, func() (*Tensor[BFloat16], error) {
			x, w, e := conv1Probe()
			if e != nil {
				return nil, e
			}
			return x.AutocastConv1d[BFloat16](w, nil, 1, 0, 1, 1)
		}},
		{"Conv2d", func() (*Tensor[BFloat16], error) {
			x, w, e := conv2Probe()
			if e != nil {
				return nil, e
			}
			return AutocastConv2d[BFloat16](x, w, nil, []int{1, 1}, []int{0, 0}, []int{1, 1}, 1)
		}, func() (*Tensor[BFloat16], error) {
			x, w, e := conv2Probe()
			if e != nil {
				return nil, e
			}
			return x.AutocastConv2d[BFloat16](w, nil, []int{1, 1}, []int{0, 0}, []int{1, 1}, 1)
		}},
		{"Conv3d", func() (*Tensor[BFloat16], error) {
			x, w, e := conv3Probe()
			if e != nil {
				return nil, e
			}
			return AutocastConv3d[BFloat16](x, w, nil, []int{1, 1, 1}, []int{0, 0, 0}, []int{1, 1, 1}, 1)
		}, func() (*Tensor[BFloat16], error) {
			x, w, e := conv3Probe()
			if e != nil {
				return nil, e
			}
			return x.AutocastConv3d[BFloat16](w, nil, []int{1, 1, 1}, []int{0, 0, 0}, []int{1, 1, 1}, 1)
		}},
		{"ConvTranspose1d", func() (*Tensor[BFloat16], error) {
			x, w, e := convT1Probe()
			if e != nil {
				return nil, e
			}
			return AutocastConvTranspose1d[BFloat16](x, w, nil, 1, 0, 1, 0, 1)
		}, func() (*Tensor[BFloat16], error) {
			x, w, e := convT1Probe()
			if e != nil {
				return nil, e
			}
			return x.AutocastConvTranspose1d[BFloat16](w, nil, 1, 0, 1, 0, 1)
		}},
		{"ConvTranspose2d", func() (*Tensor[BFloat16], error) {
			x, w, e := convT2Probe()
			if e != nil {
				return nil, e
			}
			return AutocastConvTranspose2d[BFloat16](x, w, nil, []int{1, 1}, []int{0, 0}, []int{0, 0}, []int{1, 1}, 1)
		}, func() (*Tensor[BFloat16], error) {
			x, w, e := convT2Probe()
			if e != nil {
				return nil, e
			}
			return x.AutocastConvTranspose2d[BFloat16](w, nil, []int{1, 1}, []int{0, 0}, []int{0, 0}, []int{1, 1}, 1)
		}},
		{"ConvTranspose3d", func() (*Tensor[BFloat16], error) {
			x, w, e := convT3Probe()
			if e != nil {
				return nil, e
			}
			return AutocastConvTranspose3d[BFloat16](x, w, nil, []int{1, 1, 1}, []int{0, 0, 0}, []int{0, 0, 0}, []int{1, 1, 1}, 1)
		}, func() (*Tensor[BFloat16], error) {
			x, w, e := convT3Probe()
			if e != nil {
				return nil, e
			}
			return x.AutocastConvTranspose3d[BFloat16](w, nil, []int{1, 1, 1}, []int{0, 0, 0}, []int{0, 0, 0}, []int{1, 1, 1}, 1)
		}},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			yf, err := inBF16(tc.fn)
			if err != nil {
				t.Fatalf("func form: %v", err)
			}
			ym, err := inBF16(tc.mth)
			if err != nil {
				t.Fatalf("method form: %v", err)
			}
			if !slices.Equal(bf16Bits(yf), bf16Bits(ym)) {
				t.Fatalf("method form differs from func form (%d vs %d bits)", len(bf16Bits(yf)), len(bf16Bits(ym)))
			}
		})
	}
}

// conv 探针小输入（f32 → 区内按语义 cast bf16）。
func conv1Probe() (*Tensor[float32], *Tensor[float32], error) {
	x, err := New([]float32{0.25, -1.5, 2, 0.5, 1.25, -0.75, 0.5, -2, 1, 0.5, 1.5, -0.5}, 1, 1, 12)
	if err != nil {
		return nil, nil, err
	}
	w, err := New([]float32{0.1, 0.2, -0.3}, 1, 1, 3)
	if err != nil {
		return nil, nil, err
	}
	return x, w, nil
}

func conv2Probe() (*Tensor[float32], *Tensor[float32], error) {
	x, err := New([]float32{1, 2, 3, 4}, 1, 1, 2, 2)
	if err != nil {
		return nil, nil, err
	}
	w, err := New([]float32{1, 0, 0, -1}, 1, 1, 2, 2)
	if err != nil {
		return nil, nil, err
	}
	return x, w, nil
}

func conv3Probe() (*Tensor[float32], *Tensor[float32], error) {
	x, err := New([]float32{1, 2, 3, 4, 5, 6, 7, 8}, 1, 1, 2, 2, 2)
	if err != nil {
		return nil, nil, err
	}
	w, err := New([]float32{1, -1, 0.5, -0.5, 2, -2, 1, -1}, 1, 1, 2, 2, 2)
	if err != nil {
		return nil, nil, err
	}
	return x, w, nil
}

func convT1Probe() (*Tensor[float32], *Tensor[float32], error) {
	x, err := New([]float32{0.25, -1.5, 2, 0.5}, 1, 1, 4)
	if err != nil {
		return nil, nil, err
	}
	w, err := New([]float32{0.1, 0.2, -0.3}, 1, 1, 3)
	if err != nil {
		return nil, nil, err
	}
	return x, w, nil
}

func convT2Probe() (*Tensor[float32], *Tensor[float32], error) {
	x, err := New([]float32{1, 2, 3, 4}, 1, 1, 2, 2)
	if err != nil {
		return nil, nil, err
	}
	w, err := New([]float32{1, 0, 0, -1}, 1, 1, 2, 2)
	if err != nil {
		return nil, nil, err
	}
	return x, w, nil
}

func convT3Probe() (*Tensor[float32], *Tensor[float32], error) {
	x, err := New([]float32{1, 2, 3, 4, 5, 6, 7, 8}, 1, 1, 2, 2, 2)
	if err != nil {
		return nil, nil, err
	}
	w, err := New([]float32{1, -1, 0.5, -0.5, 2, -2, 1, -1}, 1, 1, 2, 2, 2)
	if err != nil {
		return nil, nil, err
	}
	return x, w, nil
}

// TestAutocastMMTorchF16 torch autocast("cpu", float16) 对拍：torch 探针
// （wrapper gotorch-py3，torch 2.4.0+cu121）mm bits [17728,51232,49536,
// 18952]、conv2d bits [49664]；gotorch 区内 f16 目标逐位一致（torch 与
// gotorch 同为「输入 cast half 后跑 op」语义）。
func TestAutocastMMTorchF16(t *testing.T) {
	a, b, err := probeMats()
	if err != nil {
		t.Fatal(err)
	}
	y, err := inF16(func() (*Tensor[Float16], error) { return AutocastMm[Float16](a, b) })
	if err != nil {
		t.Fatal(err)
	}
	if got := f16Bits(y); !slices.Equal(got, []uint16{17728, 51232, 49536, 18952}) {
		t.Fatalf("torch f16 autocast mm pin: %v, want [17728 51232 49536 18952]", got)
	}
	x, w, err := conv2Probe()
	if err != nil {
		t.Fatal(err)
	}
	yc, err := inF16(func() (*Tensor[Float16], error) {
		return AutocastConv2d[Float16](x, w, nil, []int{1, 1}, []int{0, 0}, []int{1, 1}, 1)
	})
	if err != nil {
		t.Fatal(err)
	}
	if got := f16Bits(yc); !slices.Equal(got, []uint16{49664}) {
		t.Fatalf("torch f16 autocast conv2d pin: %v, want [49664]", got)
	}
	// 手动 cast 版对拍（autocast 语义 = 显式 cast 后调 op）。
	a16, _ := CastTo[float32, Float16](a)
	b16, _ := CastTo[float32, Float16](b)
	ref, err := MM(a16, b16)
	if err != nil {
		t.Fatal(err)
	}
	if !slices.Equal(f16Bits(y), f16Bits(ref)) {
		t.Fatal("autocast region result differs from explicit cast+mm")
	}
}
