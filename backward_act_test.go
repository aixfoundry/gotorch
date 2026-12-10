package gotorch

import (
	"math"
	"slices"
	"testing"
)

// backward_act_test.go：激活/pad 显式 backward 公式算子——每个公式 2-3 组
// torch 2.12.1 钉值（wrapper /home/pana/.local/share/gotorch-pylibs/
// gotorch-py3），对照基准为 torch.autograd.grad(正向, self, grad_output)，
// 全部逐位（1e-12 容差内的确定性对照，非统计）。来源探针命令见任务报告。

func actCheck(t *testing.T, name string, got, want []float64) {
	t.Helper()
	if !approxF64(got, want, 1e-12) {
		t.Fatalf("%s\n got %v\nwant %v", name, got, want)
	}
}

func f64leaf(t *testing.T, data []float64, size ...int) *Tensor[float64] {
	t.Helper()
	if len(size) == 0 {
		size = []int{len(data)}
	}
	x, err := New(append([]float64{}, data...), size...)
	if err != nil {
		t.Fatal(err)
	}
	return x
}

// TestEluBackward：公式 x>0 → g·scale，否则 g·α·is·exp(is·x)；is_result=true
// 时负支 g·is·(out+α·scale)。x=0 落负支（torch 钉 1.5）。
func TestEluBackward(t *testing.T) {
	g := []float64{1.0, -2.0, 3.0}
	x := []float64{-1.5, 0.5, 2.0}
	grad := f64leaf(t, g)
	self := f64leaf(t, x)
	o, err := EluBackward(grad, 1.5, 1.0, 1.0, false, self)
	if err != nil {
		t.Fatal(err)
	}
	// torch: F.elu(x, alpha=1.5) autograd.grad(·, x, g) 与 aten.elu_backward
	// 双钉一致（α=1.5, scale=is=1, is_result=False）。
	actCheck(t, "elu a1.5", o.Data(), []float64{0.33469524022264474, -2.0, 3.0})

	// scale=2（正支 ×2）；inputScale=2（负支 α·2·exp(2x)）——aten 钉。
	o, _ = EluBackward(grad, 1.5, 2.0, 1.0, false, self)
	actCheck(t, "elu s2", o.Data(), []float64{0.6693904804452895, -4.0, 6.0})
	o, _ = EluBackward(grad, 1.5, 1.0, 2.0, false, self)
	actCheck(t, "elu i2", o.Data(), []float64{0.14936120510359183, -2.0, 3.0})

	// is_result=True：self 是 ELU 输出 out=scale·α·(exp(is·x)−1)（aten 钉）。
	res := f64leaf(t, []float64{-2.8506387948964083, 4.0, 8.0})
	o, _ = EluBackward(grad, 1.5, 2.0, 2.0, true, res)
	actCheck(t, "elu isResult", o.Data(), []float64{0.2987224102071835, -4.0, 6.0})

	// x=0 边界落负支（torch 钉 α）。
	z, _ := EluBackward(f64leaf(t, []float64{1.0}), 1.5, 1.0, 1.0, false, f64leaf(t, []float64{0.0}))
	actCheck(t, "elu x=0", z.Data(), []float64{1.5})
}

// TestHardswishBackward：x<−3 → 0，x≤3 → g·(x/3+½)，else g。
func TestHardswishBackward(t *testing.T) {
	grad := f64leaf(t, []float64{1.0, 2.0, -1.0, 0.5, 2.0, -1.0})
	self := f64leaf(t, []float64{-4.0, -3.0, -2.0, 0.5, 3.0, 4.0})
	o, err := HardswishBackward(grad, self)
	if err != nil {
		t.Fatal(err)
	}
	// torch: F.hardswish autograd（x=−3→−0.5, x=3→1.5 边界钉）。
	actCheck(t, "hsw", o.Data(), []float64{0.0, -1.0, 0.16666666666666663, 0.3333333333333333, 3.0, -1.0})
}

// TestHardtanhBackward：闭区间 [min,max] 内传 grad，界外 0（x=±1 → grad 钉）。
func TestHardtanhBackward(t *testing.T) {
	grad := f64leaf(t, []float64{1.0, 2.0, 3.0, -1.0, 4.0, 8.0})
	self := f64leaf(t, []float64{-2.0, -1.0, -0.5, 0.5, 1.0, 2.0})
	o, err := HardtanhBackward(grad, self, -1.0, 1.0)
	if err != nil {
		t.Fatal(err)
	}
	// torch: F.hardtanh(−1,1) autograd。
	actCheck(t, "htanh", o.Data(), []float64{0.0, 0.0, 3.0, -1.0, 0.0, 0.0})
}

// TestTanhBackward：第二参数是正向 OUTPUT（探针钉），grad·(1−out²)。
func TestTanhBackward(t *testing.T) {
	grad := f64leaf(t, []float64{1.0, -2.0, 3.0})
	out := f64leaf(t, []float64{0.46211715726000974, -0.7615941559557649, 0.9640275800758169})
	o, err := TanhBackward(grad, out)
	if err != nil {
		t.Fatal(err)
	}
	// torch: tanh(x) autograd.grad(x)（x=[0.5,−1,2]）。
	actCheck(t, "tanh", o.Data(), []float64{0.7864477329659274, -0.8399486832280523, 0.2119524745594933})
}

// TestLogSigmoidBackward：grad·σ(−x)（x≤0 用 1/(1+eˣ)，x>0 用 e^(−x)/(1+e^(−x))
// —— torch 钉逐位一致）。buffer 只参与形状校验（探针钉：内容参与时结果
// 随 buffer 变；本实现按 self 重推，函数态传 nil 或任意同形张量）。
func TestLogSigmoidBackward(t *testing.T) {
	grad := f64leaf(t, []float64{1.0, -2.0, 3.0, 0.25})
	self := f64leaf(t, []float64{0.5, 2.0, -1.0, -0.3})
	buf := f64leaf(t, make([]float64, 4))
	o, err := LogSigmoidBackward(grad, self, buf)
	if err != nil {
		t.Fatal(err)
	}
	// torch: F.logsigmoid autograd。
	actCheck(t, "logsig", o.Data(), []float64{0.37754066879814546, -0.2384058440442351, 2.193175735890015, 0.14361062920291473})
	// buffer 形状不匹配报错。
	if _, err := LogSigmoidBackward(grad, self, f64leaf(t, []float64{1.0})); err == nil {
		t.Fatal("buffer shape mismatch should error")
	}
	// buffer=nil 也接受（torch 无 buffer 的组合场景）。
	if _, err := LogSigmoidBackward(grad, self, nil); err != nil {
		t.Fatal(err)
	}
}

// TestLogitBackward：g/(x(1−x))；eps=nil → 域外饱和（NaN/Inf 钉）；
// eps>0 → 钳出带 0；eps>0.5 全 0（退化分支钉）。
func TestLogitBackward(t *testing.T) {
	grad := f64leaf(t, []float64{1.0, 1.0, 1.0, 1.0, 1.0})
	self := f64leaf(t, []float64{0.01, 0.05, 0.5, 0.95, 0.99})
	o, err := LogitBackward(grad, self, nil)
	if err != nil {
		t.Fatal(err)
	}
	// torch: logit_backward(eps=None) 钉。
	actCheck(t, "logit none", o.Data(), []float64{101.010101010101, 21.05263157894737, 4.0, 21.05263157894735, 101.01010101010091})
	e := 0.05
	o, _ = LogitBackward(grad, self, &e)
	// torch: torch.logit(p, eps=0.05) autograd（端点 0 钉）。
	actCheck(t, "logit e.05", o.Data(), []float64{0.0, 21.05263157894737, 4.0, 21.05263157894735, 0.0})
	e = 0.75
	o, _ = LogitBackward(grad, self, &e)
	// torch: eps>0.5 全 0 钉。
	actCheck(t, "logit e.75", o.Data(), []float64{0.0, 0.0, 0.0, 0.0, 0.0})
	// 域外饱和：x<0 → NaN，x=0 → +Inf（torch 钉）。
	nan1 := math.NaN()
	o, _ = LogitBackward(f64leaf(t, []float64{1.0, 1.0, 1.0}), f64leaf(t, []float64{-0.5, 0.0, 1.5}), nil)
	if !math.IsNaN(o.Data()[0]) || !math.IsInf(o.Data()[1], 1) || !math.IsNaN(o.Data()[2]) {
		t.Fatalf("logit saturation %v", o.Data())
	}
	_ = nan1
}

// TestThresholdBackward：x>threshold 传 grad，x==threshold → 0（负阈值钉）。
func TestThresholdBackward(t *testing.T) {
	grad := f64leaf(t, []float64{1.0, 2.0, 3.0, 4.0, 5.0, 6.0})
	self := f64leaf(t, []float64{-1.0, 0.0, 0.5, 1.0, -0.5, -0.49999})
	o, err := ThresholdBackward(grad, self, 0.0)
	if err != nil {
		t.Fatal(err)
	}
	// torch: F.threshold(x, 0, 5) autograd。
	actCheck(t, "thr0", o.Data(), []float64{0.0, 0.0, 3.0, 4.0, 0.0, 0.0})
	o, _ = ThresholdBackward(grad, self, -0.5)
	// torch: aten.threshold(x, −0.5, 5) autograd（x=−0.5 → 0，x=−0.49999 → grad）。
	actCheck(t, "thr-.5", o.Data(), []float64{0.0, 2.0, 3.0, 4.0, 0.0, 6.0})
}

// TestGluBackward：a 半 grad·σ(b)，b 半 grad·a·σ(b)·(1−σ(b))；dim=-1/0 钉。
func TestGluBackward(t *testing.T) {
	grad := f64leaf(t, []float64{1.0, 2.0, 3.0, -1.0}, 2, 2)
	self := f64leaf(t, []float64{1, 2, 3, 4, 5, 6, 7, 8}, 2, 4)
	o, err := GluBackward(grad, self, -1)
	if err != nil {
		t.Fatal(err)
	}
	// torch: F.glu(x, dim=-1) autograd。
	actCheck(t, "glu d-1", o.Data(), []float64{
		0.9525741268224334, 1.964027580075817, 0.045176659730912, 0.07065082485316443,
		2.997266846416798, -0.9996646498695336, 0.013653317701826762, -0.002011426024538209})
	// dim=0。
	self0 := f64leaf(t, []float64{1.0, 2.0, -1.0, 3.0})
	o, _ = GluBackward(f64leaf(t, []float64{1.0, 2.0}), self0, 0)
	// torch: F.glu(x, dim=0) autograd。
	actCheck(t, "glu d0", o.Data(), []float64{0.2689414213699951, 1.9051482536448667, 0.19661193324148185, 0.180706638923648})
	// 奇数维报错。
	if _, err := GluBackward(grad, f64leaf(t, []float64{1, 2, 3}), 0); err == nil {
		t.Fatal("odd glu dim should error")
	}
	// 与 GLU autograd 闭包同核抽查（同输入逐位一致）。
	leaf := moreF64(t, []float64{1, 2, 3, 4, 5, 6, 7, 8}, 2, 4)
	glu, err := leaf.GLU(-1)
	if err != nil {
		t.Fatal(err)
	}
	ones := f64leaf(t, []float64{1, 1, 1, 1}, 2, 2)
	if err := glu.Backward(ones); err != nil {
		t.Fatal(err)
	}
	selfPlain := f64leaf(t, []float64{1, 2, 3, 4, 5, 6, 7, 8}, 2, 4)
	ref, _ := GluBackward(ones, selfPlain, -1)
	if !slices.Equal(leaf.Grad().Data(), ref.Data()) {
		t.Fatalf("glu closure vs standalone mismatch %v vs %v", leaf.Grad().Data(), ref.Data())
	}
}

// TestRReluWithNoiseBackward：train 读 noise 采样斜率，eval 用中点；x==0 落
// 正支（探针钉）。
func TestRReluWithNoiseBackward(t *testing.T) {
	grad := f64leaf(t, []float64{1.0, 1.0, 1.0, 1.0})
	self := f64leaf(t, []float64{-1.0, 0.5, -2.0, 3.0})
	noise := f64leaf(t, []float64{0.25, 1.0, 0.75, 1.0})
	o, err := RReluWithNoiseBackward(grad, self, noise, 0.1, 0.4, true, false)
	if err != nil {
		t.Fatal(err)
	}
	// torch: aten.rrelu_with_noise_backward(train=True) 钉（noise=[0.25,1,0.75,1]）。
	actCheck(t, "rrelu train", o.Data(), []float64{0.25, 1.0, 0.75, 1.0})
	o, _ = RReluWithNoiseBackward(grad, self, noise, 0.1, 0.4, false, false)
	// torch: train=False → 中点 (0.1+0.4)/2=0.25 钉。
	actCheck(t, "rrelu eval", o.Data(), []float64{0.25, 1.0, 0.25, 1.0})
	// x=0 落正支（torch 钉：train 时 noise 位读出 0.9 仍传 1）。
	o, _ = RReluWithNoiseBackward(f64leaf(t, []float64{1.0, 1.0}), f64leaf(t, []float64{0.0, -1.0}),
		f64leaf(t, []float64{0.9, 0.3}), 0.1, 0.4, true, false)
	actCheck(t, "rrelu x=0", o.Data(), []float64{1.0, 0.3})
	// 形状不匹配报错。
	if _, err := RReluWithNoiseBackward(grad, self, f64leaf(t, []float64{1.0}), 0.1, 0.4, true, false); err == nil {
		t.Fatal("noise shape mismatch should error")
	}
}

// TestReflectionPadBackward：grad_input = 反射散射（与 F.pad backward 逐位
// 一致；深折叠 pad<size 上限钉；pad≥size 报错与 torch 信息同源）。
func TestReflectionPadBackward(t *testing.T) {
	// 1d：[1,5] pad (2,1)，梯度 1..8（torch autograd 钉）。
	grad := f64leaf(t, []float64{1, 2, 3, 4, 5, 6, 7, 8}, 1, 8)
	self := f64leaf(t, []float64{1, 2, 3, 4, 5}, 1, 5)
	o, err := ReflectionPad1dBackward(grad, self, 2, 1)
	if err != nil {
		t.Fatal(err)
	}
	actCheck(t, "rpad1d", o.Data(), []float64{3.0, 6.0, 6.0, 14.0, 7.0})
	// 深折叠：[1,6] pad (3,2)（torch autograd 钉）。
	o, _ = ReflectionPad1dBackward(f64leaf(t, []float64{1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11}, 1, 11),
		f64leaf(t, []float64{1, 2, 3, 4, 5, 6}, 1, 6), 3, 2)
	actCheck(t, "rpad1d deep", o.Data(), []float64{4.0, 8.0, 8.0, 19.0, 18.0, 9.0})

	// 3d：[1,2,3,4] pad (1,0,1,1,0,1)（torch autograd 钉，轴交叉散射）。
	self3 := f64leaf(t, iota64(24), 1, 2, 3, 4)
	o, err = ReflectionPad3dBackward(f64leaf(t, iota64(75), 1, 3, 5, 5), self3, []int{1, 0, 1, 1, 0, 1})
	if err != nil {
		t.Fatal(err)
	}
	actCheck(t, "rpad3d", o.Data(), []float64{
		64, 128, 68, 70, 222, 444, 234, 240, 84, 168, 88, 90,
		32, 64, 34, 35, 111, 222, 117, 120, 42, 84, 44, 45})

	// 2d 深折叠：[1,3,6] pad (3,2,1,1)（torch autograd 钉）。
	o, err = ReflectionPad2dBackward(f64leaf(t, iota64(55), 1, 5, 11),
		f64leaf(t, iota64(18), 1, 3, 6), []int{3, 2, 1, 1})
	if err != nil {
		t.Fatal(err)
	}
	actCheck(t, "rpad2d deep", o.Data(), []float64{
		15, 30, 30, 52, 40, 20, 78, 156, 156, 255, 186, 93,
		37, 74, 74, 118, 84, 42})

	// pad ≥ size 报错（torch: "must be less than the corresponding input
	// dimension"）。
	if _, err := ReflectionPad1dBackward(f64leaf(t, iota64(9), 1, 9), f64leaf(t, []float64{1, 2, 3, 4}, 1, 4), 4, 1); err == nil {
		t.Fatal("reflect pad>=size should error")
	}
	// 与 ReflectionPad1d 的 autograd 闭包同核抽查。
	leaf := moreF64(t, []float64{1, 2, 3, 4, 5}, 1, 5)
	fw, err := leaf.ReflectionPad1d(2, 1)
	if err != nil {
		t.Fatal(err)
	}
	if err := fw.Backward(grad); err != nil {
		t.Fatal(err)
	}
	ref, _ := ReflectionPad1dBackward(grad, f64leaf(t, []float64{1, 2, 3, 4, 5}, 1, 5), 2, 1)
	if !slices.Equal(leaf.Grad().Data(), ref.Data()) {
		t.Fatalf("reflect closure vs standalone mismatch %v vs %v", leaf.Grad().Data(), ref.Data())
	}
}

// TestReplicationPadBackward：clamp 散射（含裁剪负 pad 钉）。
func TestReplicationPadBackward(t *testing.T) {
	// 2d：[1,3,4] pad (1,1,2,0)（torch autograd 钉）。
	grad := f64leaf(t, iota64(30), 1, 5, 6)
	self := f64leaf(t, iota64(12), 1, 3, 4)
	o, err := ReplicationPad2dBackward(grad, self, []int{1, 1, 2, 0})
	if err != nil {
		t.Fatal(err)
	}
	actCheck(t, "rep2d", o.Data(), []float64{
		45, 27, 30, 69, 39, 21, 22, 47, 51, 27, 28, 59})

	// 3d：[1,2,3,4] pad (1,2,2,1,1,0)（torch autograd 钉）。
	o, err = ReplicationPad3dBackward(f64leaf(t, iota64(126), 1, 3, 6, 7),
		f64leaf(t, iota64(24), 1, 2, 3, 4), []int{1, 2, 2, 1, 1, 0})
	if err != nil {
		t.Fatal(err)
	}
	actCheck(t, "rep3d", o.Data(), []float64{
		354, 186, 192, 612, 174, 90, 92, 288, 432, 222, 226, 702,
		555, 282, 285, 873, 213, 108, 109, 333, 468, 237, 239, 729})

	// 裁剪：[1,3,4] pad (-1,0,0,-1)（torch autograd 钉：裁掉带贡献 0）。
	o, err = ReplicationPad2dBackward(f64leaf(t, iota64(6), 1, 2, 3),
		f64leaf(t, iota64(12), 1, 3, 4), []int{-1, 0, 0, -1})
	if err != nil {
		t.Fatal(err)
	}
	actCheck(t, "rep2d crop", o.Data(), []float64{
		0, 1, 2, 3, 0, 4, 5, 6, 0, 0, 0, 0})

	// 深钳制：[1,4] pad (5,2)（torch autograd 钉）。
	o, err = ReplicationPad1dBackward(f64leaf(t, iota64(11), 1, 11),
		f64leaf(t, iota64(4), 1, 4), 5, 2)
	if err != nil {
		t.Fatal(err)
	}
	actCheck(t, "rep1d deep", o.Data(), []float64{21, 7, 8, 30})
}

// TestAffineGridGeneratorBackward：θ 梯度（4D/5D、两 alignCorners 态钉）。
func TestAffineGridGeneratorBackward(t *testing.T) {
	grad := f64leaf(t, iota64(80), 2, 4, 5, 2)
	o, err := AffineGridGeneratorBackward(grad, []int{2, 3, 4, 5}, true)
	if err != nil {
		t.Fatal(err)
	}
	// torch: F.affine_grid(theta, (2,3,4,5), align_corners=True) autograd 钉。
	actCheck(t, "aff4d acT", o.Data(), []float64{
		40.0, 166.66666666666669, 400.0, 40.0, 166.66666666666666, 420.0,
		40.0, 166.66666666666663, 1200.0, 40.0, 166.66666666666663, 1220.0})
	o, _ = AffineGridGeneratorBackward(grad, []int{2, 3, 4, 5}, false)
	// torch: align_corners=False autograd 钉。
	actCheck(t, "aff4d acF", o.Data(), []float64{
		32.0, 125.0, 400.0, 31.999999999999993, 125.0, 420.0,
		32.0, 125.0, 1200.0, 32.0, 125.0, 1220.0})

	// 5D：θ [1,3,4]，size [1,2,2,2,2]（torch autograd 钉）。
	g5 := []float64{
		1.417536747076676, 0.9852275300724078, 0.33893592696338753,
		0.35727651449295583, 0.8035157004758826, 0.3739858166762804,
		0.5739008402091161, 1.5697184649359581, -2.067962430690414,
		-0.1941494909295202, 0.3637087362110191, -0.3647873365742472,
		-0.42282970424578, -0.22406458625794728, -0.4792468385297813,
		-0.0351735904805693, 1.370093892857187, 0.8451349076347527,
		-1.038963834549605, 0.7534002479421004, 0.4863251510734631,
		0.7122218621390902, -0.7935516731558401, 1.0830498906376167}
	o, err = AffineGridGeneratorBackward(f64leaf(t, g5, 1, 2, 2, 2, 3), []int{1, 2, 2, 2, 2}, true)
	if err != nil {
		t.Fatal(err)
	}
	actCheck(t, "aff5d acT", o.Data(), []float64{
		0.3105312467315494, -1.2638005899742013, -2.9393098779860916,
		1.3698193437123636, -1.3405150003042703, -1.0414967612142925,
		-2.616292550309768, 4.828048313080767, 3.659331469557748,
		-1.9421845382982215, 3.6550911344410446, 0.21543508719105786})

	// size 秩错误报错。
	if _, err := AffineGridGeneratorBackward(grad, []int{2, 3}, true); err == nil {
		t.Fatal("bad size rank should error")
	}
	// 与 AffineGrid 的 autograd 闭包同核抽查（4D ac=true）。
	th2 := moreF64(t, []float64{0.5, 0, -0.2, 0, 0.5, 0.1}, 1, 2, 3)
	ag, err := th2.AffineGrid([]int{3, 4}, true)
	if err != nil {
		t.Fatal(err)
	}
	gu := f64leaf(t, iota64(24), 1, 3, 4, 2)
	if err := ag.Backward(gu); err != nil {
		t.Fatal(err)
	}
	ref, _ := AffineGridGeneratorBackward(gu, []int{1, 3, 3, 4}, true)
	if !slices.Equal(th2.Grad().Data(), ref.Data()) {
		t.Fatalf("affine closure vs standalone mismatch %v vs %v", th2.Grad().Data(), ref.Data())
	}
}

// iota64 生成 1..n。
func iota64(n int) []float64 {
	out := make([]float64, n)
	for i := range out {
		out[i] = float64(i + 1)
	}
	return out
}
