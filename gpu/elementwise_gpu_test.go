package gpu

import (
	"math"
	"math/rand"
	"testing"

	"github.com/aixfoundry/gotorch"
	"github.com/aixfoundry/gotorch/nn"
)

// gradHost 返回叶子的宿主梯度（驻留梯度 D2H）。
func gradHost(t *testing.T, x *gotorch.Tensor[float32]) []float32 {
	t.Helper()
	g := x.Impl.Grad
	if g == nil {
		t.Fatal("leaf grad is nil")
	}
	if g.Impl.Dev == nil {
		return g.Impl.Data[g.Impl.Offset : g.Impl.Offset+g.Impl.Numel]
	}
	gf, err := Fetch(g)
	if err != nil {
		t.Fatal(err)
	}
	return gf.Impl.Data[gf.Impl.Offset : gf.Impl.Offset+gf.Impl.Numel]
}

// TestElementwiseGPUVsCPU 逐元素激活族（root 方法接线）GPU vs CPU：
// 前向+反向（seed 锚点反向）逐元素对拍。gelu/silu 无 root 方法，
// 由 TestUnaryProgReference 直接对解析公式验证融合程序。
func TestElementwiseGPUVsCPU(t *testing.T) {
	requireGPU(t)
	rng := rand.New(rand.NewSource(7))
	xs := randnF32(rng, 64)
	rs := randnF32(rng, 64)
	tol := 2e-5
	cases := []struct {
		name string
		op   func(x *gotorch.Tensor[float32]) (*gotorch.Tensor[float32], error)
	}{
		{"sigmoid", func(x *gotorch.Tensor[float32]) (*gotorch.Tensor[float32], error) { return x.Sigmoid() }},
		{"tanh", func(x *gotorch.Tensor[float32]) (*gotorch.Tensor[float32], error) { return x.Tanh() }},
		{"silu", func(x *gotorch.Tensor[float32]) (*gotorch.Tensor[float32], error) { return x.SiLU() }},
		{"softplus", func(x *gotorch.Tensor[float32]) (*gotorch.Tensor[float32], error) { return x.Softplus() }},
		{"leakyrelu", func(x *gotorch.Tensor[float32]) (*gotorch.Tensor[float32], error) { return x.LeakyRelu(0.1) }},
		{"mish", func(x *gotorch.Tensor[float32]) (*gotorch.Tensor[float32], error) { return x.Mish() }},
		{"leakyrelu_upper", func(x *gotorch.Tensor[float32]) (*gotorch.Tensor[float32], error) { return x.LeakyReLU(0.1) }},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			run := func(device bool) (out, gx []float32) {
				x, err := gotorch.New(xs, 8, 8)
				if err != nil {
					t.Fatal(err)
				}
				if device {
					r, err := Resident(x)
					if err != nil {
						t.Fatal(err)
					}
					x = r
				}
				if err := x.SetRequiresGrad(true); err != nil {
					t.Fatal(err)
				}
				o, err := tc.op(x)
				if err != nil {
					t.Fatal(err)
				}
				r, err := gotorch.New(rs, 8, 8)
				if err != nil {
					t.Fatal(err)
				}
				if err := o.Backward(r); err != nil {
					t.Fatal(err)
				}
				gx = gradHost(t, x)
				if device {
					of, err := Fetch(o)
					if err != nil {
						t.Fatal(err)
					}
					out = of.Impl.Data[of.Impl.Offset : of.Impl.Offset+of.Impl.Numel]
				} else {
					out = o.Impl.Data[o.Impl.Offset : o.Impl.Offset+o.Impl.Numel]
				}
				return
			}
			co, cg := run(false)
			gof, gg := run(true)
			for i := range co {
				if math.Abs(float64(co[i]-gof[i])) > tol {
					t.Fatalf("out[%d]: gpu %v vs cpu %v", i, gof[i], co[i])
				}
				if math.Abs(float64(cg[i]-gg[i])) > tol {
					t.Fatalf("gx[%d]: gpu %v vs cpu %v", i, gg[i], cg[i])
				}
			}
		})
	}
}

// TestBinaryGPUVsCPU 同形 mul/sub/div GPU vs CPU。
func TestBinaryGPUVsCPU(t *testing.T) {
	requireGPU(t)
	rng := rand.New(rand.NewSource(11))
	xs := randnF32(rng, 48)
	ys := randnF32(rng, 48)
	rs := randnF32(rng, 48)
	binaries := map[string]func(a, b *gotorch.Tensor[float32]) (*gotorch.Tensor[float32], error){
		"mul": (*gotorch.Tensor[float32]).Mul,
		"sub": (*gotorch.Tensor[float32]).Sub,
		"div": (*gotorch.Tensor[float32]).Div,
	}
	for name, fn := range binaries {
		t.Run(name, func(t *testing.T) {
			run := func(device bool) (out, gx, gy []float32) {
				x, _ := gotorch.New(xs, 6, 8)
				y, _ := gotorch.New(ys, 6, 8)
				if device {
					xr, err := Resident(x)
					if err != nil {
						t.Fatal(err)
					}
					yr, err := Resident(y)
					if err != nil {
						t.Fatal(err)
					}
					x, y = xr, yr
				}
				_ = x.SetRequiresGrad(true)
				_ = y.SetRequiresGrad(true)
				o, err := fn(x, y)
				if err != nil {
					t.Fatal(err)
				}
				r, _ := gotorch.New(rs, 6, 8)
				if err := o.Backward(r); err != nil {
					t.Fatal(err)
				}
				gx = gradHost(t, x)
				gy = gradHost(t, y)
				if device {
					of, _ := Fetch(o)
					out = of.Impl.Data[of.Impl.Offset : of.Impl.Offset+of.Impl.Numel]
				} else {
					out = o.Impl.Data[o.Impl.Offset : o.Impl.Offset+o.Impl.Numel]
				}
				return
			}
			co, cgx, cgy := run(false)
			gof, ggx, ggy := run(true)
			for i := range co {
				if math.Abs(float64(co[i]-gof[i])) > 2e-5 {
					t.Fatalf("out[%d]: gpu %v vs cpu %v", i, gof[i], co[i])
				}
				for _, pair := range [][2]float64{{float64(cgx[i]), float64(ggx[i])}, {float64(cgy[i]), float64(ggy[i])}} {
					d := math.Abs(pair[0] - pair[1])
					if d > 2e-5*math.Max(1, math.Abs(pair[0])) {
						t.Fatalf("grad[%d]: gpu %v vs cpu %v", i, pair[1], pair[0])
					}
				}
			}
		})
	}
}

// TestBcast0GradGPUVsCPU 首维广播 backward：广播侧梯度 = 跨块求和
// （此前 shortcut 返回 nil 是静默错梯度）。
func TestBcast0GradGPUVsCPU(t *testing.T) {
	requireGPU(t)
	rng := rand.New(rand.NewSource(23))
	full := randnF32(rng, 2*6*8)
	bcast := randnF32(rng, 6*8)
	rs := randnF32(rng, 2*6*8)
	run := func(swap, device bool) (out, gSmall []float32) {
		x, _ := gotorch.New(full, 2, 6, 8) // 全形侧
		y, _ := gotorch.New(bcast, 1, 6, 8)
		if swap { // 广播侧换到 x：验证梯度定向
			x, y = y, x
		}
		if device {
			xr, err := Resident(x)
			if err != nil {
				t.Fatal(err)
			}
			yr, err := Resident(y)
			if err != nil {
				t.Fatal(err)
			}
			x, y = xr, yr
		}
		_ = x.SetRequiresGrad(true)
		_ = y.SetRequiresGrad(true)
		o, err := x.Mul(y)
		if err != nil {
			t.Fatal(err)
		}
		r, _ := gotorch.New(rs, 2, 6, 8)
		if err := o.Backward(r); err != nil {
			t.Fatal(err)
		}
		gSmall = gradHost(t, y)
		if device {
			of, _ := Fetch(o)
			out = of.Impl.Data[of.Impl.Offset : of.Impl.Offset+of.Impl.Numel]
		} else {
			out = o.Impl.Data[o.Impl.Offset : o.Impl.Offset+o.Impl.Numel]
		}
		return
	}
	for _, swap := range []bool{false, true} {
		co, cg := run(swap, false)
		go_, gg := run(swap, true)
		for i := range co {
			if math.Abs(float64(co[i]-go_[i])) > 2e-5 {
				t.Fatalf("swap=%v out[%d]: gpu %v vs cpu %v", swap, i, go_[i], co[i])
			}
		}
		if len(gg) != len(cg) || len(cg) == 0 {
			t.Fatalf("swap=%v bcast-side grad: gpu len %d vs cpu len %d（nil/缺位=静默错梯度）", swap, len(gg), len(cg))
		}
		for i := range cg {
			if math.Abs(float64(cg[i]-gg[i])) > 2e-5*math.Max(1, math.Abs(float64(cg[i]))) {
				t.Fatalf("swap=%v bcast grad[%d]: gpu %v vs cpu %v", swap, i, gg[i], cg[i])
			}
		}
	}
}

// TestSoftmaxGPUVsCPU softmax/log_softmax 最后一维 GPU vs CPU。
func TestSoftmaxGPUVsCPU(t *testing.T) {
	requireGPU(t)
	rng := rand.New(rand.NewSource(3))
	xs := randnF32(rng, 40)
	rs := randnF32(rng, 40)
	for _, logMode := range []bool{false, true} {
		name := "softmax"
		if logMode {
			name = "log_softmax"
		}
		t.Run(name, func(t *testing.T) {
			run := func(device bool) (out, gx []float32) {
				x, _ := gotorch.New(xs, 8, 5)
				if device {
					r, err := Resident(x)
					if err != nil {
						t.Fatal(err)
					}
					x = r
				}
				_ = x.SetRequiresGrad(true)
				var o *gotorch.Tensor[float32]
				var err error
				if logMode {
					o, err = x.LogSoftmax(1)
				} else {
					o, err = x.Softmax(1)
				}
				if err != nil {
					t.Fatal(err)
				}
				r, _ := gotorch.New(rs, 8, 5)
				if err := o.Backward(r); err != nil {
					t.Fatal(err)
				}
				gx = gradHost(t, x)
				if device {
					of, _ := Fetch(o)
					out = of.Impl.Data[of.Impl.Offset : of.Impl.Offset+of.Impl.Numel]
				} else {
					out = o.Impl.Data[o.Impl.Offset : o.Impl.Offset+o.Impl.Numel]
				}
				return
			}
			co, cg := run(false)
			gof, gg := run(true)
			tol := 2e-5
			for i := range co {
				if math.Abs(float64(co[i]-gof[i])) > tol {
					t.Fatalf("out[%d]: gpu %v vs cpu %v", i, gof[i], co[i])
				}
				if math.Abs(float64(cg[i]-gg[i])) > tol {
					t.Fatalf("gx[%d]: gpu %v vs cpu %v", i, gg[i], cg[i])
				}
			}
		})
	}
}

// TestDropoutGPU 训练态 dropout GPU：零比例 ≈ p、存活 = x·scale、
// 反向存活位 scale passthrough。统计性校验（掩码随机）。
func TestDropoutGPU(t *testing.T) {
	requireGPU(t)
	rng := rand.New(rand.NewSource(5))
	xs := randnF32(rng, 1000)
	p := 0.3
	scale := float32(1 / (1 - p))
	x, _ := gotorch.New(xs, 1000)
	xr, err := Resident(x)
	if err != nil {
		t.Fatal(err)
	}
	if err := xr.SetRequiresGrad(true); err != nil {
		t.Fatal(err)
	}
	d, err := nn.NewDropout[float32](p)
	if err != nil {
		t.Fatal(err)
	}
	d.Training = true
	o, err := d.Forward(xr)
	if err != nil {
		t.Fatal(err)
	}
	od, err := Fetch(o)
	if err != nil {
		t.Fatal(err)
	}
	out := od.Impl.Data[od.Impl.Offset : od.Impl.Offset+od.Impl.Numel]
	zeros, bad := 0, 0
	for i := range out {
		if out[i] == 0 {
			zeros++
		} else if math.Abs(float64(out[i]-xs[i]*scale)) > 1e-6 {
			bad++
		}
	}
	if zr := float64(zeros) / 1000; math.Abs(zr-p) > 0.05 {
		t.Fatalf("zero ratio %v, want ≈ %v", zr, p)
	}
	if bad > 0 {
		t.Fatalf("%d survivors not scaled correctly", bad)
	}
	ones := make([]float32, 1000)
	for i := range ones {
		ones[i] = 1
	}
	seed, err := gotorch.New(ones, 1000)
	if err != nil {
		t.Fatal(err)
	}
	if err := o.Backward(seed); err != nil {
		t.Fatal(err)
	}
	gx := gradHost(t, xr)
	for i := range gx {
		want := float32(0)
		if out[i] != 0 {
			want = scale
		}
		if math.Abs(float64(gx[i]-want)) > 1e-6 {
			t.Fatalf("gx[%d]=%v want %v", i, gx[i], want)
		}
	}
}

// TestScalarBcastYGradGPUVsCPU 标量/广播 y 的二元 backward：dy 在广播维
// 归约回 y 原形（标量=全量求和）。驻留 MSE loss 链产驻留梯度，GPU vs CPU
// 逐槽对拍——此前标量 y 槽梯度被静默丢弃（引擎按位映射，缺位即丢）。
func TestScalarBcastYGradGPUVsCPU(t *testing.T) {
	requireGPU(t)
	rng := rand.New(rand.NewSource(31))
	cases := []struct {
		name string
		xs   []int
		ys   []int
		fn   func(a, b *gotorch.Tensor[float32]) (*gotorch.Tensor[float32], error)
	}{
		{"add-scalar-y", []int{2, 3, 4}, []int{1}, (*gotorch.Tensor[float32]).Add},
		{"sub-scalar-y", []int{2, 3, 4}, []int{1}, (*gotorch.Tensor[float32]).Sub},
		{"mul-scalar-y", []int{2, 3, 4}, []int{1}, (*gotorch.Tensor[float32]).Mul},
		{"div-scalar-y", []int{2, 3, 4}, []int{1}, (*gotorch.Tensor[float32]).Div},
		{"add-trailing-bcast", []int{2, 3, 4}, []int{1, 1, 4}, (*gotorch.Tensor[float32]).Add},
		{"mul-trailing-bcast", []int{2, 3, 4}, []int{1, 1, 4}, (*gotorch.Tensor[float32]).Mul},
		{"add-bias", []int{4, 7}, []int{7}, (*gotorch.Tensor[float32]).Add},
		{"add-suffix", []int{2, 6, 8}, []int{6, 8}, (*gotorch.Tensor[float32]).Add},
		{"sub-scalar-x", []int{1}, []int{2, 3, 4}, (*gotorch.Tensor[float32]).Sub},
	}
	for _, c := range cases {
		t.Run(c.name, func(t *testing.T) {
			nx, ny := 1, 1
			for _, d := range c.xs {
				nx *= d
			}
			for _, d := range c.ys {
				ny *= d
			}
			xd := randnF32(rng, nx)
			yd := randnF32(rng, ny)
			// 输出形状 = 广播结果（用例集里即 numel 大的一侧）
			outShape, on := c.xs, nx
			if ny > nx {
				outShape, on = c.ys, ny
			}
			td := randnF32(rng, on)
			run := func(device bool) (gx, gy []float32) {
				x, _ := gotorch.New(xd, c.xs...)
				y, _ := gotorch.New(yd, c.ys...)
				tg, _ := gotorch.New(td, outShape...)
				if device {
					var err error
					if x, err = Resident(x); err != nil {
						t.Fatal(err)
					}
					if y, err = Resident(y); err != nil {
						t.Fatal(err)
					}
				}
				_ = x.SetRequiresGrad(true)
				_ = y.SetRequiresGrad(true)
				o, err := c.fn(x, y)
				if err != nil {
					t.Fatal(err)
				}
				loss, err := gotorch.MseLoss(o, tg, gotorch.ReduceMean)
				if err != nil {
					t.Fatal(err)
				}
				if err := loss.Backward(nil); err != nil {
					t.Fatal(err)
				}
				gx = gradHost(t, x)
				gy = gradHost(t, y)
				return
			}
			cgx, cgy := run(false)
			ggx, ggy := run(true)
			if len(ggy) != len(cgy) {
				t.Fatalf("y grad len: gpu %d vs cpu %d（nil/缺位=标量/广播侧梯度被静默丢弃）", len(ggy), len(cgy))
			}
			for i := range cgx {
				if math.Abs(float64(cgx[i]-ggx[i])) > 2e-5*math.Max(1, math.Abs(float64(cgx[i]))) {
					t.Fatalf("x grad[%d]: gpu %v vs cpu %v", i, ggx[i], cgx[i])
				}
			}
			for i := range cgy {
				if math.Abs(float64(cgy[i]-ggy[i])) > 2e-5*math.Max(1, math.Abs(float64(cgy[i]))) {
					t.Fatalf("y grad[%d]: gpu %v vs cpu %v", i, ggy[i], cgy[i])
				}
			}
		})
	}
}

// TestBinaryRankMismatchGPUVsCPU rank-mismatch 首维广播二元（低秩侧与高秩
// 侧 rank 差 1）：GPU 驻留前向+梯度 vs CPU 同输入对拍。v10/v26 训练链
// e2e 验收（goyolo probe -mode train，父提交 1bb978c 已复现）发现 GPU
// dispatchAdd/dispatchBinary 不支持该形态而宿主路径支持。
func TestBinaryRankMismatchGPUVsCPU(t *testing.T) {
	requireGPU(t)
	cases := []struct {
		name string
		xfn  func(a, b *gotorch.Tensor[float32]) (*gotorch.Tensor[float32], error)
		xs   []int
		ys   []int
	}{
		{"add_x_low", (*gotorch.Tensor[float32]).Add, []int{2, 64, 4}, []int{1, 2, 64, 4}},
		{"add_y_low", (*gotorch.Tensor[float32]).Add, []int{1, 2, 64, 4}, []int{2, 64, 4}},
		{"add_pad_lead", (*gotorch.Tensor[float32]).Add, []int{3, 4, 5, 6}, []int{4, 5, 6}},
		{"mul_x_low", (*gotorch.Tensor[float32]).Mul, []int{2, 3, 5}, []int{1, 2, 3, 5}},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			rng := rand.New(rand.NewSource(21))
			xd, yd := randnF32(rng, numelOf(tc.xs)), randnF32(rng, numelOf(tc.ys))
			run := func(device bool) (out, gx, gy []float32) {
				x, _ := gotorch.New(xd, tc.xs...)
				y, _ := gotorch.New(yd, tc.ys...)
				if device {
					xr, err := Resident(x)
					if err != nil {
						t.Fatal(err)
					}
					yr, err := Resident(y)
					if err != nil {
						t.Fatal(err)
					}
					x, y = xr, yr
				}
				_ = x.SetRequiresGrad(true)
				_ = y.SetRequiresGrad(true)
				o, err := tc.xfn(x, y)
				if err != nil {
					t.Fatalf("forward: %v", err)
				}
				seed := make([]float32, numelOf(o.Shape()))
				for i := range seed {
					seed[i] = float32(i%7) - 3
				}
				r, _ := gotorch.New(seed, o.Shape()...)
				if err := o.Backward(r); err != nil {
					t.Fatalf("backward: %v", err)
				}
				gx, gy = gradHost(t, x), gradHost(t, y)
				if device {
					of, _ := Fetch(o)
					out = of.Impl.Data[of.Impl.Offset : of.Impl.Offset+of.Impl.Numel]
				} else {
					out = o.Impl.Data[o.Impl.Offset : o.Impl.Offset+o.Impl.Numel]
				}
				return
			}
			co, cgx, cgy := run(false)
			gof, ggx, ggy := run(true)
			if len(gof) != len(co) {
				t.Fatalf("out len: gpu %d vs cpu %d", len(gof), len(co))
			}
			for i := range co {
				if math.Abs(float64(co[i]-gof[i])) > 2e-5*math.Max(1, math.Abs(float64(co[i]))) {
					t.Fatalf("out[%d]: gpu %v vs cpu %v", i, gof[i], co[i])
				}
			}
			for i := range cgx {
				if math.Abs(float64(cgx[i]-ggx[i])) > 2e-5*math.Max(1, math.Abs(float64(cgx[i]))) {
					t.Fatalf("x grad[%d]: gpu %v vs cpu %v", i, ggx[i], cgx[i])
				}
			}
			for i := range cgy {
				if math.Abs(float64(cgy[i]-ggy[i])) > 2e-5*math.Max(1, math.Abs(float64(cgy[i]))) {
					t.Fatalf("y grad[%d]: gpu %v vs cpu %v", i, ggy[i], cgy[i])
				}
			}
		})
	}
}

func numelOf(shape []int) int {
	n := 1
	for _, d := range shape {
		n *= d
	}
	return n
}

// TestBcast0NonCommutative x 广播侧 sub/div 前向+梯度钉：旧 bcast0 实现
// 交换操作数后仍喂 In0-op-In1 程序，sub/div 语义翻转（x−y 算成 y−x，
// v8 640² b>1 解码 anchors−lt 全错的根因；b=1 走同形路径，小探针不覆
// 盖）。对拍 CPU 双向（swap 两向）前向与两侧梯度。
func TestBcast0NonCommutative(t *testing.T) {
	requireGPU(t)
	rng := rand.New(rand.NewSource(31))
	full := randnF32(rng, 2*6*8)
	bcast := randnF32(rng, 6*8)
	rs := randnF32(rng, 2*6*8)
	run := func(name string, swap, device bool) (out, gx, gy []float32) {
		x, _ := gotorch.New(full, 2, 6, 8)
		y, _ := gotorch.New(bcast, 1, 6, 8)
		if swap {
			x, y = y, x
		}
		if device {
			xr, err := Resident(x)
			if err != nil {
				t.Fatal(err)
			}
			yr, err := Resident(y)
			if err != nil {
				t.Fatal(err)
			}
			x, y = xr, yr
		}
		_ = x.SetRequiresGrad(true)
		_ = y.SetRequiresGrad(true)
		var o *gotorch.Tensor[float32]
		var err error
		if name == "sub" {
			o, err = x.Sub(y)
		} else {
			o, err = x.Div(y)
		}
		if err != nil {
			t.Fatal(err)
		}
		r, _ := gotorch.New(rs, 2, 6, 8)
		if err := o.Backward(r); err != nil {
			t.Fatal(err)
		}
		of, ferr := Fetch(o)
		if ferr != nil {
			t.Fatal(ferr)
		}
		out = of.Impl.Data[of.Impl.Offset : of.Impl.Offset+of.Impl.Numel]
		gx = gradHost(t, x)
		gy = gradHost(t, y)
		return
	}
	for _, name := range []string{"sub", "div"} {
		for _, swap := range []bool{false, true} {
			co, cgx, cgy := run(name, swap, false)
			go_, ggx, ggy := run(name, swap, true)
			for i := range co {
				if math.Abs(float64(co[i]-go_[i])) > 2e-5*maxf(1, math.Abs(float64(co[i]))) {
					t.Fatalf("%s swap=%v out[%d]: gpu %v vs cpu %v", name, swap, i, go_[i], co[i])
				}
			}
			for i := range cgx {
				if math.Abs(float64(cgx[i]-ggx[i])) > 2e-5*maxf(1, math.Abs(float64(cgx[i]))) {
					t.Fatalf("%s swap=%v dx[%d]: gpu %v vs cpu %v", name, swap, i, ggx[i], cgx[i])
				}
			}
			for i := range cgy {
				if math.Abs(float64(cgy[i]-ggy[i])) > 2e-5*maxf(1, math.Abs(float64(cgy[i]))) {
					t.Fatalf("%s swap=%v dy[%d]: gpu %v vs cpu %v", name, swap, i, ggy[i], cgy[i])
				}
			}
		}
	}
}

func maxf(a, b float64) float64 {
	if a > b {
		return a
	}
	return b
}
