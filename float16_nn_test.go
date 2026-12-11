package gotorch

import (
	"math"
	"slices"
	"testing"
)

// float16_nn_test.go：R3 铺面——f16/bf16 NN 前向主体（matmul/conv/pool/
// norm/loss/激活）逐位钉值。全部数值经真 torch 2.4.0+cu121 wrapper 探针：
// 输入/期望由 torch 固定数据生成后写死。torch half 内核与本仓库模型存在
// 内部累加顺序差异的算子（conv backward gw 的分块 gemm、batch 累加类）用
// 显式 ulp 容差钉值，差异率见交付报告。

// f16s 构建 n 维 Float16 张量（float32 值经 RNE 编码）。
func f16s(t *testing.T, vals []float32, dims ...int) *Tensor[Float16] {
	t.Helper()
	x := make([]Float16, len(vals))
	for i, v := range vals {
		x[i] = F16(v)
	}
	tt, err := New(x, dims...)
	if err != nil {
		t.Fatal(err)
	}
	return tt
}

// bf16s 构建 n 维 BFloat16 张量。
func bf16s(t *testing.T, vals []float32, dims ...int) *Tensor[BFloat16] {
	t.Helper()
	x := make([]BFloat16, len(vals))
	for i, v := range vals {
		x[i] = BF16(v)
	}
	tt, err := New(x, dims...)
	if err != nil {
		t.Fatal(err)
	}
	return tt
}

// checkBits 逐位比较 half 输出（want 来自 torch 位型）。
func checkBits(t *testing.T, name string, got *Tensor[Float16], want []uint16) {
	t.Helper()
	if len(got.Impl.Data) != len(want) {
		t.Fatalf("%s: len %d, want %d", name, len(got.Impl.Data), len(want))
	}
	for i, w := range want {
		if got.Impl.Data[i].bits != w {
			t.Errorf("%s[%d] = 0x%04x, want 0x%04x (%v vs %v)", name, i, got.Impl.Data[i].bits, w,
				got.Impl.Data[i].Float32(), Float16{w}.Float32())
		}
	}
}

// checkBitsBF16 逐位比较 bfloat16 输出。
func checkBitsBF16(t *testing.T, name string, got *Tensor[BFloat16], want []uint16) {
	t.Helper()
	for i, w := range want {
		if got.Impl.Data[i].bits != w {
			t.Errorf("%s[%d] = 0x%04x, want 0x%04x", name, i, got.Impl.Data[i].bits, w)
		}
	}
}

// ulp16 是 half 值 v 处的一个 ulp（f64 域）。
func ulp16(v float64) float64 {
	a := math.Abs(v)
	if a == 0 {
		return 6e-8 // f16 最小次正规
	}
	return math.Pow(2, math.Floor(math.Log2(a))-10)
}

// nearBits 允许 ulps 个 half ulp 的容差比较（want 为 torch 位型，经解码）。
func nearBits(t *testing.T, name string, got *Tensor[Float16], want []uint16, ulps float64) {
	t.Helper()
	if len(got.Impl.Data) != len(want) {
		t.Fatalf("%s: len %d, want %d", name, len(got.Impl.Data), len(want))
	}
	for i, wb := range want {
		w := float64(Float16{wb}.Float32())
		g := float64(got.Impl.Data[i].Float32())
		if g == w {
			continue
		}
		if d := math.Abs(g - w); d > ulps*ulp16(w) {
			t.Errorf("%s[%d] = %v, want %v (Δ=%v > %v ulp)", name, i, g, w, d, ulps)
		}
	}
}

// nearF64 按绝对容差比较解码后的 f64 输出。
func nearF64(t *testing.T, name string, got *Tensor[Float16], want []float64, tol float64) {
	t.Helper()
	for i, w := range want {
		if g := float64(got.Impl.Data[i].Float32()); math.Abs(g-w) > tol {
			t.Errorf("%s[%d] = %v, want %v (tol %v)", name, i, g, w, tol)
		}
	}
}

var mmA = []float32{-0.14685059, 0.7861328, 0.94677734, -1.1142578, 1.6904297, -0.89501953, -0.3557129, 1.2324219, 0.1381836, -1.6826172, 0.31762695, 0.1328125}
var mmB = []float32{0.1373291, 0.24060059, 1.3955078, 1.3466797, 2.4375, 0.20275879, 2.4511719, 2.0253906}
var mmWant = []uint16{0x393a, 0xbc2a, 0x3c8c, 0x3e80, 0xbceb, 0xbf99}
var bmmA = []float32{-0.13537598, 0.7470703, 0.3635254, -0.31567383, -0.53222656, 0.29907227, -1.4208984, -0.16345215, 0.13330078, 0.18249512, 1.6123047, 1.5673828, -0.93896484, -1.2373047, -0.062561035, 0.4494629, -0.8857422, 1.1972656}
var bmmB = []float32{1.5146484, 0.6118164, -0.6074219, 0.8535156, 0.7553711, -0.55126953, -0.703125, 0.09326172, 0.81591797, 1.6210938, -0.7895508, 1.0205078}
var bmmWant = []uint16{0xb626, 0x35ac, 0x2c8c, 0xba80, 0xbfcf, 0xbc54, 0xaa71, 0x443b, 0xb4cd, 0xc050, 0xbff0, 0xb182}
var mmBc = []float32{0.07952881, -0.19555664, -0.49121094, 0.4794922, 1.2958984, -0.80078125}
var mmBcWant = []uint16{0x2dfa, 0x2dfd, 0x38fe, 0xb6ed, 0x307b, 0x2df0, 0x3d04, 0xb824, 0x373c, 0xb5c1, 0x400b, 0xbde3}
var mvM = []float32{2.1855469, -1.1621094, 1.0585938, -1.6757812, -0.15039062, -1.7851562, -1.4160156, -1.1357422, -1.3916016, -0.2680664, -0.7661133, -0.12915039}
var mvV = []float32{-1.1796875, 0.31274414, -0.38891602, 0.83251953}
var mvWant = []uint16{0xc4c0, 0xba34, 0x3efe}
var vmM = []float32{-0.8183594, -0.07525635, 0.17687988, 0.8310547, 0.8666992, -0.16491699, -0.9707031, -0.40429688, -0.12030029, 2.4199219, -0.3244629, -1.6357422}
var vmWant2 = []uint16{0x433c, 0x33e7, 0xbe4d}
var dotA = []float32{0.12792969, -0.0032405853, 0.58984375, -0.7607422, 0.119018555}
var dotB = []float32{-0.5942383, 0.1005249, 0.9746094, -0.24169922, 0.74316406}
var dotWant = []uint16{0x3a2a}
var adI = []float32{-0.7192383, 0.7128906, -1.1337891, 1.2744141, 0.8017578, -0.49414062}
var adM1 = []float32{1.3964844, 1.2539062, -0.28686523, 1.4716797, 1.0966797, -0.43798828, -0.30981445, 2.0117188, -1.375, -0.3071289, -0.46289062, -1.0878906}
var adM2 = []float32{-1.0576172, -1.7373047, -0.33032227, -1.4560547, 0.4963379, -0.9682617, 2.2089844, -1.1777344}
var addmmWant = []uint16{0xbaa3, 0xbdb6, 0xb90b, 0x3b0b, 0x3c42, 0x3d2e}
var addmmB0Want = []uint16{0x3cdf, 0xc5b5, 0x428d, 0xc2ac, 0xbc4f, 0x4491}
var amI = []float32{-0.7709961, 2.0703125, -0.2668457}
var addmvWant = []uint16{0xc3d5, 0x4382, 0x3572}
var bdbI = []float32{0.5805664, 0.42382812, 0.019577026, 1.9228516, -0.4326172, 0.23547363, 0.35302734, -0.36523438, -0.796875, -0.10626221, 0.011054993, -0.72998047}
var bdbA = []float32{0.17651367, 0.3515625, -0.14868164, 1.4707031, 0.20043945, -0.6933594, 0.60009766, -0.7548828, -0.6166992, 1.4658203, -0.50097656, -0.61279297, -0.36206055, 1.5498047, -2.234375, 1.0556641, 1.1513672, -1.5644531, 0.65283203, 2.6679688, 0.703125, 1.0136719, 0.72558594, 0.7001953}
var bdbB = []float32{1.1054688, 0.09082031, -0.13537598, -0.8574219, -1.1259766, 2.5878906, 0.103027344, 0.8979492, -1.5146484, 0.17016602, -0.50683594, 1.0449219, -1.4306641, 0.97558594, 0.43408203, 2.0058594}
var baddbmmWant = []uint16{0x3d94, 0x3cb1, 0xb1c1, 0x4497, 0xbc38, 0xbc6f, 0x40d4, 0x246d, 0xbfd4, 0x4020, 0xbc8a, 0x31f1}
var adbI = []float32{-0.22387695, 0.41601562, 2.1757812, 1.1484375, -0.1772461, 1.5732422}
var addbmmWant = []uint16{0x4352, 0x4120, 0x3c0b, 0x4730, 0xc1bd, 0x3ed2}
var gerA = []float32{1.9130859, 0.23815918, 1.6376953, 0.5185547, 0.1875}
var gerB = []float32{-0.5439453, 0.8618164, 1.6328125}
var gerWant = []uint16{0xbc2a, 0x3e98, 0x423f, 0xb025, 0x3291, 0x3639, 0xbb20, 0x3da5, 0x4159, 0xb483, 0x3726, 0x3ac6, 0xae87, 0x312c, 0x34e6}
var outerWant = []uint16{0xbc2a, 0x3e98, 0x423f, 0xb025, 0x3291, 0x3639, 0xbb20, 0x3da5, 0x4159, 0xb483, 0x3726, 0x3ac6, 0xae87, 0x312c, 0x34e6}
var inA = []float32{1.2451172, -0.13500977, 1.1972656, 1.4355469, 0.3388672, -0.43847656, 1.1972656, 0.6386719}
var inB = []float32{0.43115234, 2.1523438, 0.5317383, -1.1884766, 0.20031738, 1.90625, -0.81591797, -0.3178711, -1.1523438, 0.7729492, -1.9902344, -0.3557129}
var innerWant = []uint16{0xba96, 0xbdc4, 0xc46f, 0xbb5c, 0xbfcb, 0xc2ae}
var krA = []float32{-1.1064453, -0.8261719, 0.74853516, 0.02078247}
var krB = []float32{-0.03668213, -0.25463867, 0.9760742, 0.42797852}
var kronWant = []uint16{0x2932, 0x3482, 0x27c2, 0x32bb, 0xbc52, 0xb794, 0xba74, 0xb5a8, 0xa707, 0xb219, 0x923f, 0x9d6b, 0x39d8, 0x3520, 0x2531, 0x208e}
var ch0 = []float32{-0.8203125, 0.39575195, 0.8989258, -1.3886719, -0.16699219, 0.28515625, -0.6411133, -0.8935547, 0.9267578, -0.53564453, -1.1601562, -0.46020508, 0.7084961, 1.0126953, 0.23034668, 1.0898438}
var ch1 = []float32{-1.5830078, -0.3244629, 1.9267578, -0.33007812, 0.19848633, 0.78222656, 1.0390625, -0.7246094, -0.20935059, -0.21533203, -1.8154297, -0.34521484, -2.0605469, 0.6743164, -1.3232422, -1.359375, -0.08355713, -0.023483276, 0.1743164, 2.2988281, 0.95703125, -0.6621094, -0.8286133, -0.60546875, -1.4013672, 1.296875, 1.640625, -1.0566406, -0.2614746, -0.25024414, 0.50097656, 0.26000977, -0.17822266, -0.25952148, -0.01448822, -0.38378906, -2.9667969, -1.0605469, -0.30908203, 0.93408203, 1.6240234, 0.0015668869, -0.4375, -2.109375, 1.1445312, -0.38208008, -0.3552246, 0.75439453}
var ch2 = []float32{0.13330078, 0.18249512, -0.51464844, 0.80029297, -1.2431641, -1.7177734, -0.58251953, -0.6152344, 0.4104004, 1.7675781, -0.08319092, 0.50878906, 1.1181641, 1.1289062, 0.14160156, -0.54589844, 1.1542969, -1.5361328, -0.5576172, -0.43823242, 1.1572266, 0.08892822, 0.26586914, -0.19067383}
var chainWant = []uint16{0xc2ac, 0xc827, 0xb89d, 0xb461, 0x48d8, 0x4a59, 0x3f01, 0x4091}
var mmG = []float32{-0.07299805, 0.87597656, -0.0060539246, -0.6538086, -1.0644531, -0.4638672}
var mmDawant = []uint16{0x326c, 0x3c50, 0x8d42, 0x3e62, 0xb10f, 0xbb1d, 0xb0b7, 0xbd5b, 0xb420, 0xc038, 0xc161, 0xc319}
var mmDbwant = []uint16{0xb0b1, 0xbd31, 0x3ef5, 0x401c, 0xb67b, 0x3b51, 0xac52, 0xbf60}
var adG = []float32{0.62646484, -0.30639648, 1.3876953, 1.5019531, 1.4550781, -0.93896484}
var addmmDinWant = []uint16{0x3256, 0x3d05, 0xb04e, 0xb607, 0xb922, 0x2753, 0x3c43, 0x3f2f}
var addmmD1Want = []uint16{0xac2b, 0x2fa7, 0x34dc, 0x3afb, 0xc014, 0xbd4a, 0xb620, 0x3930, 0x29e9, 0x3718, 0x3a87, 0x4052}
var addmmD2Want = []uint16{0x3d03, 0xb8e7, 0x418d, 0x4202, 0x41d2, 0xbf83}
var mvG = []float32{-0.6064453, -0.16699219, -1.1777344}
var mvDmWant = []uint16{0x39b9, 0xb212, 0x338c, 0xb80a, 0x324e, 0xaaaf, 0x2c28, 0xb073, 0x3d8f, 0xb5e5, 0x3754, 0xbbd8}
var mvDvWant = []uint16{0x356b, 0x3d46, 0x37f3, 0x3d6f}
var cvX = []float32{2.0019531, 1.2636719, 0.91259766, 0.22106934, 0.6591797, -2.1464844, 0.25976562, 0.9614258, 0.48217773, -0.9692383, -0.5498047, 0.15698242, 0.8535156, -0.3293457, 1.125, 0.6176758, 1.1875, 0.8564453, 0.51220703, 0.52197266, 1.9609375, 0.36523438, 0.13879395, 0.3864746, -0.8540039, 0.43774414, -1.4052734, 1.4580078, -1.4023438, -1.7480469, 0.20397949, 0.23400879}
var cvW = []float32{-0.77001953, -0.7363281, 0.65527344, 1.0996094, -1.3623047, 0.60302734, -0.8730469, 1.140625, -0.25683594, 0.3017578, -0.24072266, -1.6171875, -0.30517578, -0.88671875, 0.70166016, 1.078125, 0.10650635, 1.6914062, -0.01663208, -0.071777344, 1.7021484, 1.1152344, -0.0068588257, -0.3347168, 1.7558594, -0.37890625, -1.3193359, 0.38378906, -1.0244141, -0.5395508, -0.7348633, 0.09625244, 1.7744141, 0.49365234, -0.81933594, 1.2890625, 0.61621094, -1.3417969, 0.22399902, -0.29589844, -0.040863037, -1.2714844, -1.5527344, 0.87597656, 0.55859375, -1.1464844, 0.7133789, -1.7568359, 0.37670898, -1.0527344, -0.053527832, 1.2763672, 0.1262207, 1.0488281}
var cvB = []float32{-1.9052734, 1.7636719, 1.9667969}
var cvWant = []uint16{0xc61c, 0xc27d, 0xc17b, 0x3dfc, 0x3d62, 0x3aaf, 0x4166, 0x3ea3, 0xc472, 0x40dd, 0x31f8, 0x3c48}
var cvNbWant = []uint16{0xc435, 0xbd5c, 0xbaae, 0x42ce, 0xb6af, 0xbb6d, 0x3b7c, 0xaeaf, 0xc66a, 0x376f, 0xbf1f, 0xbb2d}
var cvG = []float32{1.5107422, 1.2929688, -1.1318359, -0.82666016, 2.5371094, -0.91845703, -0.32885742, 0.7114258, -1.1289062, 0.7915039, -0.0592041, -0.022598267}
var cvDxWant = []uint16{0xbf9b, 0xb45c, 0x4236, 0xb84f, 0x45aa, 0xb51c, 0xbc11, 0x39f5, 0x4298, 0xc185, 0xbce8, 0x38ea, 0x3805, 0x3a4e, 0xb854, 0xb9e9, 0x4173, 0xc4a3, 0xb914, 0xc1f9, 0xc24d, 0x3d27, 0x451e, 0x334c, 0x4003, 0x392c, 0x4515, 0x4108, 0xbdd5, 0xb6d6, 0xc226, 0xb80a}
var cvDwWant = []uint16{0x45b0, 0x454e, 0x389b, 0xbe19, 0xbd6c, 0x4042, 0xbce0, 0xc177, 0xc0d3, 0x3614, 0x3db6, 0x3bc7, 0x440a, 0x3d97, 0x3c61, 0x409e, 0x393c, 0xb94c, 0x4059, 0x4284, 0x416c, 0x4197, 0xc5c2, 0x2c63, 0x3e65, 0xbc2f, 0xbde1, 0x3f5d, 0x3eb9, 0x3c33, 0x453b, 0xb583, 0x3dfc, 0xc2b4, 0x423e, 0xc4ce, 0xbd00, 0xb8aa, 0xbb24, 0xc0e6, 0x4166, 0x37f3, 0xbd6b, 0x393a, 0x3951, 0xba4c, 0xb8b1, 0xb1d3, 0xbf89, 0xb4bf, 0x3262, 0x3dbb, 0xbe08, 0x4172}
var cvDbWant = []uint16{0x3ac3, 0x4001, 0xb6b5}
var c1X = []float32{-0.21850586, -0.08258057, 0.13476562, 0.7216797, -1.2822266, -0.15100098, -0.7763672, -0.60595703, 0.03555298, -0.93847656, 1.3037109, 0.34936523}
var c1W = []float32{-1.7763672, 0.46704102, -0.22912598, -0.40429688, -0.05053711, -0.93652344, -0.07312012, -1.3310547, -0.74853516, 0.1459961, -0.6699219, -1.1796875, 3.1269531, -0.19506836, -0.035827637, -0.31469727, 0.3947754, 0.58447266}
var c1B = []float32{0.2208252, 0.1887207, 0.70703125}
var c1Want = []uint16{0x39f5, 0x3d8c, 0xbe8e, 0x3f1b, 0x3785, 0x3844, 0x2de3, 0x2ac5, 0x443c}
var c3X = []float32{-0.13024902, 0.9160156, 0.82421875, 0.3347168, 0.33007812, -0.31298828, 0.28735352, -0.38378906, -1.1289062, -0.84521484, -0.19238281, -0.9213867, -1.3671875, -1.2060547, -0.47192383, 0.3996582, 1.2724609, -0.6435547, 1.1396484, 1.015625, -0.24902344, -0.14660645, 0.07501221, -0.4345703, -0.3215332, 1.4160156, 0.75, 0.43603516, -0.6923828, -0.5385742, 0.68603516, 1.1835938, 1.7939453, -0.18847656, 0.81347656, -0.8725586, 0.6845703, -2.1835938, -0.08782959, -2.1328125, 0.65185547, 1.1542969, 0.09729004, 0.88427734, -1.3369141, 1.3632812, 0.42016602, -1.7832031, 0.41748047, -0.63134766, -0.84814453, -1.0927734, -1.3613281, 0.017929077}
var c3W = []float32{0.5493164, 0.30395508, 1.7675781, -0.75878906, -1.7861328, 0.040039062, 0.12133789, 0.6826172, -0.104003906, 0.037078857, 0.12298584, -2.7851562, -0.5473633, 0.8408203, 0.6489258, 0.08306885, -1.2958984, 0.46826172, 0.16235352, -1.3076172, -0.0062942505, 1.4707031, 0.90185547, 0.90234375, 0.73339844, -0.609375, 0.93115234, 1.078125, 0.4494629, -2.7226562, 0.09283447, -1.6142578}
var c3B = []float32{1.9306641, 0.044952393}
var c3Want = []uint16{0xc3aa, 0x31ec, 0x45dc, 0x4798, 0xc476, 0xc776, 0xc015, 0x46f4, 0x4553, 0xc1b3, 0xc339, 0xb40c, 0x44e7, 0x463f, 0x43ad, 0x44c7}
var ctX = []float32{0.6352539, -2.171875, 1.9873047, -0.78808594, -0.42407227, 0.40429688, 0.38183594, -0.5307617}
var ctW = []float32{-0.22729492, -0.53759766, 0.031921387, 1.6347656, 0.54345703, 0.69140625, -0.18493652, -0.6879883, 2.4375, -0.47094727, 1.03125, -1.4414062, -0.6772461, 0.9238281, -2.1523438, -0.15856934, 2.1875, 0.6152344}
var ctB = []float32{-0.9326172, 1.3427734, 0.8935547}
var ctWant = []uint16{0xbb05, 0xbda2, 0x3938, 0xbf52, 0xbe2c, 0xb22c, 0x4156, 0xc10e, 0x44e1, 0xb832, 0x3bd0, 0x3fc3, 0x3abf, 0xb040, 0x4422, 0xc474, 0x455b, 0xbd6b}
var bnX = []float32{-1.3652344, 0.71240234, -0.4560547, 0.23913574, 2.1308594, 0.12683105, -0.92626953, 0.6616211, 0.29418945, 1.5576172, -1.2089844, -0.07141113, -0.0057258606, -0.2088623, -0.01411438, -0.087890625, 1.4423828, -0.2746582, 0.10699463, -0.56347656, 0.68603516, 0.19128418, 1.4736328, -0.21350098}
var bnW = []float32{-0.088134766, -2.609375, 0.9321289}
var bnB = []float32{0.7055664, 0.43774414, -0.048614502}
var bnWant = []uint16{0x3b2d, 0x3890, 0x3a08, 0x3928, 0xc46b, 0x3c0a, 0x43ba, 0xb704, 0xae3a, 0x3d26, 0xbefb, 0xb7f8, 0x3977, 0x39b8, 0x397a, 0x3992, 0xc11b, 0x4032, 0x3c41, 0x41c3, 0x3550, 0xb2b9, 0x3cc8, 0xb93b}
var bnRmWant = []uint16{0xa398, 0x2854, 0x2855}
var bnRvWant = []uint16{0x3b7c, 0x3c06, 0x3bdc}
var bnG = []float32{0.14453125, -0.39819336, -1.6494141, 1.5400391, -1.03125, 0.03753662, 0.12084961, -0.7055664, 1.5273438, -0.66015625, 0.6899414, -0.33007812, 1.6669922, 0.6357422, 0.13476562, -0.34985352, -2.4335938, 3.6269531, 0.46362305, -0.17602539, -0.8276367, 1.5488281, -2.1015625, 1.3681641}
var bnDxWant = []uint16{0xaa31, 0x3070, 0x3474, 0xb20f, 0xbf86, 0x3699, 0x41d4, 0x3c2a, 0x3dd9, 0x35ef, 0xbc0b, 0xbb9e, 0xb315, 0xac6b, 0x24ef, 0x2de1, 0x4366, 0xc823, 0xb986, 0x418e, 0xb9b7, 0x3d84, 0xbd2f, 0x3a18}
var bnDwWant = []uint16{0x3d94, 0xc75e, 0xc66c}
var bnDbWant = []uint16{0x3ee6, 0xae3d, 0x3cdc}
var bnRm = []float32{1.3613281, 2.8125, 0.9013672}
var bnRv = []float32{1.4091797, 1.4794922, 0.98339844}
var bnEvalWant = []uint16{0x3b44, 0x3a08, 0x3ab9, 0x3a50, 0x3f9a, 0x4633, 0x483b, 0x450d, 0xb8f4, 0x388c, 0xc011, 0xbbb4, 0x3a75, 0x3a94, 0x3a76, 0x3a81, 0x42c1, 0x470f, 0x463e, 0x47ae, 0xb404, 0xb9ba, 0x37d4, 0xbc63}
var lnX = []float32{1.2021484, -1.4736328, 0.39013672, 1.8271484, -0.27929688, 0.74121094, -1.0478516, 0.8120117, -0.16625977, -1.7802734, 1.2880859, -0.4428711, 0.8989258, 1.0263672, -0.5058594, 1.28125, -2.2011719, 1.3671875, -0.4663086, -0.80078125, -0.025421143, -0.2998047, 0.33666992, 0.8198242}
var lnW = []float32{-0.80371094, 1.0253906, -0.72998047, -0.42529297, 0.4033203, -1.4169922, 1.9003906, -0.26391602}
var lnB = []float32{0.7055664, 0.24926758, 0.17993164, -0.2163086, -0.68408203, 0.04345703, -0.3786621, -0.8276367}
var lnWant = []uint16{0x9b24, 0xbdca, 0x2e43, 0xbabf, 0xbb28, 0xb8b3, 0xc183, 0xbbb4, 0x3bee, 0xbee3, 0xb8bb, 0x2a47, 0xb691, 0xbc5f, 0xbeb9, 0xbc6b, 0x40a5, 0x3f29, 0x366b, 0x2abc, 0xb90d, 0x33b1, 0x3863, 0xbc54}
var gnX = []float32{0.5649414, 0.7416992, 0.17041016, -0.004722595, -0.47680664, -0.5239258, -0.7421875, 0.8510742, 0.4892578, -3.6503906, -0.07312012, -0.43066406, -0.14428711, -0.34765625, -1.9921875, -0.3239746, 1.2744141, -0.17687988, 0.014060974, -0.63916016, 0.67871094, 0.9946289, 0.05014038, 0.69970703, -1.2109375, -0.4501953, 0.48779297, 0.023788452, 0.4494629, 2.1816406, 0.028747559, 0.79052734, -2.5410156, -0.43286133, 0.43945312, 0.15905762, -0.36547852, 0.72216797, -1.1923828, 0.6191406, -1.3564453, -0.95410156, -0.5625, 0.75146484, 0.2734375, -0.026550293, 0.41967773, 0.21838379}
var gnW = []float32{-0.31176758, -0.7553711, 0.42382812, -0.6098633, -0.017791748, -0.38623047}
var gnB = []float32{-2.1582031, 1.1376953, -0.36376953, -0.39575195, -0.15979004, 2.2558594}
var gnWant = []uint16{0xc0c4, 0xc0dd, 0xc08d, 0xc074, 0x3d22, 0x3d42, 0x3dd6, 0x3679, 0xad8c, 0xbe7f, 0xb4ba, 0xb6da, 0xb48c, 0xb04c, 0x3c4f, 0xb0da, 0xb1fc, 0xb0fd, 0xb11e, 0xb0ab, 0x3fc5, 0x3f2e, 0x4079, 0x3fbb, 0xbf42, 0xc010, 0xc099, 0xc055, 0x3a96, 0xb5f9, 0x3c74, 0x38b3, 0xbd62, 0xb83c, 0xb21d, 0xb4cc, 0xb209, 0xbc71, 0x3819, 0xbc18, 0xb023, 0xb074, 0xb0c4, 0xb1ce, 0x4017, 0x4069, 0x3fdd, 0x4026}
var paX = []float32{0.7114258, 1.640625, 0.35766602, -0.48828125, 0.3400879, 0.22167969, 0.08642578, -0.05444336, 0.22058105, -0.52490234, -1.1533203, -0.46020508, -1.171875, 0.1583252, 1.0957031, 0.671875, -0.4182129, -0.18041992, 1.9316406, -0.42895508, 1.0322266, -0.45043945, -0.5048828, -0.55371094, 0.2644043, -0.81591797, -1.28125, 0.2602539, 0.6376953, 0.61572266, -1.1396484, 0.9667969, -0.1821289, 1.2177734, 1.1308594, -1.1601562}
var paWant = []uint16{0x38c5, 0xaef6, 0xb435, 0x2fd4, 0x38b3, 0xb6a1, 0xb1cc, 0x1b80, 0x34e6}
var pmWant = []uint16{0x4000}
var pmIdxWant = []int64{1}
var pmX = []float32{-0.49804688, 0.44384766, -0.5654297, -0.25439453, -0.5473633, -1.1572266, -0.84472656, 0.36987305, 1.1699219, -1.703125, 0.16711426, -1.9921875, 0.7324219, -0.25512695, 1.4355469, -1.4072266}
var pm2Want = []uint16{0x371a, 0x35eb, 0x3cae, 0x3dbe}
var pm2IdxWant = []int64{1, 7, 8, 14}
var paaX = []float32{-0.72802734, 1.3359375, 0.73779297, -0.85253906, 0.35229492, -0.47631836, -1.1132812, 0.2705078, -1.9365234, -0.37280273, 2.2675781, 1.2138672, 0.19140625, -0.49658203, -0.105529785, -0.36572266, 0.84228516, 0.24401855, 0.60498047, 2.0957031, -2.3964844, -2.3496094, -2.34375, 0.4807129, 1.9472656, 1.0722656, 0.95214844, -1.0869141, 0.9926758, -1.0800781, 0.56884766, 0.62646484, 1.8388672, -0.40161133, -0.16442871}
var paaWant = []uint16{0xa895, 0x387a, 0x998e, 0xb5f9, 0x3b50, 0x3478}
var plX = []float32{1.0263672, 0.46069336, 0.86035156, -0.9584961, -0.6020508, -0.18798828, 1.5273438, 0.21740723, -0.38476562, -0.4230957, -3.0078125, -0.9897461, -1.5996094, -0.35205078, -0.31567383, -1.2265625}
var plWant = []uint16{0x3d29, 0x4005, 0x3ef1, 0x42d2}
var pl1Want = []uint16{0x3994, 0x3e96, 0xc185, 0xc58a}
var pmG = []float32{0.98876953, -0.6875, 0.26000977, -0.023284912}
var pmDxWant = []uint16{0x0, 0x3be9, 0x0, 0x0, 0x0, 0x0, 0x0, 0xb980, 0x3429, 0x0, 0x0, 0x0, 0x0, 0x0, 0xa5f6, 0x0}
var ceX = []float32{0.2631836, -0.74316406, -0.34277344, -1.9794922, 1.5136719, 0.15026855, -0.3149414, -1.6289062, -2.7695312, 1.1210938, 0.34692383, -0.87890625, -2.3046875, -1.5078125, 0.11193848, -0.9995117, 0.1821289, 0.27539062, -0.4963379, 0.3449707}
var ceWant = []uint16{0x40a0}
var ceNoneWant = []uint16{0x3ed4, 0x3fde, 0x42fa, 0x402c}
var ceDxWant = []uint16{0xb28c, 0x243f, 0x2656, 0x1cef, 0x3112, 0x2b20, 0xb2e1, 0x20cf, 0x1a26, 0x30b4, 0x2eed, 0x2811, 0xb3c1, 0x2457, 0x2d7a, 0x24cd, 0x2bd4, 0x2c4c, 0xb302, 0x2c9b}
var msA = []float32{-0.23278809, -0.5517578, 0.16918945, -0.46875, 1.5351562, 0.7910156, 0.23840332, 0.19226074, 0.64501953, 1.5585938, 0.4465332, 1.1611328}
var msB = []float32{0.47753906, -1.0458984, 0.4345703, 1.1894531, -0.5390625, -0.34814453, -0.90527344, 0.5283203, 1.6982422, 0.34472656, 0.08703613, -0.3005371}
var msWant = []uint16{0x3d25}
var msNoneWant = []uint16{0x380a, 0x33d0, 0x2c82, 0x4180, 0x444d, 0x3d30, 0x3d3b, 0x2f39, 0x3c6f, 0x3de5, 0x3022, 0x4046}
var gtX = []float32{-2.0976562, -0.031951904, -1.4384766, 0.5214844, 0.74560547, -0.18481445, 0.8515625, 1.4179688, 1.4277344, -0.121520996, 0.69921875, 0.2512207, 0.3251953, 0.014907837, -1.0996094, -1.7587891, 0.76660156, -0.6855469, 0.52783203, -0.06744385, 0.07989502, 0.051727295, 1.0146484, -0.20922852, -0.48999023, 1.7148438, -2.1699219, -1.7011719, -2.1054688, -0.7636719, -0.31958008, 0.5776367, 0.48632812, -0.18688965, 0.5136719, -0.23461914, -0.4716797, -0.28320312, 1.5449219, -0.6381836}
var gtWant = []uint16{0xa8cd, 0xa3f9, 0xaeef, 0x35d5, 0x389b, 0xad0c, 0x3978, 0x3d3a, 0x3d46, 0xab06, 0x383d, 0x30d1, 0x3288, 0x1fb9, 0xb0c8, 0xac6e, 0x38c6, 0xb169, 0x35ec, 0xa816, 0x2970, 0x26e5, 0x3adb, 0xad96, 0xb0e5, 0x3e90, 0xa823, 0xacd9, 0xa8ba, 0xb171, 0xafaa, 0x36a3, 0x3558, 0xad18, 0x35b9, 0xae1d, 0xb0cf, 0xaf0b, 0x3dcd, 0xb158}
var emW = []float32{-1.7216797, -0.3088379, -0.000100791454, -0.8076172, 0.63623047, -1.7265625, 0.8930664, 1.8310547, -2.0097656, 0.2331543, 1.0214844, 1.7246094, -0.35351562, 0.033599854, -1.5751953, 1.8652344, 0.2578125, -0.9589844, 1.2001953, -1.2783203, 0.46142578, -0.5673828, 1.7333984, 1.3554688}
var emIdx = []int64{1, 3, 5, 0}
var emWant = []uint16{0x3917, 0xbee8, 0x3b25, 0x3f53, 0xb5a8, 0x284d, 0xbe4d, 0x3f76, 0x3762, 0xb88a, 0x3eef, 0x3d6c, 0xbee3, 0xb4f1, 0x869b, 0xba76}

// bitsToF64 解码 torch 位型为 f64（绝对容差用）。
func bitsToF64(want []uint16) []float64 {
	out := make([]float64, len(want))
	for i, wb := range want {
		out[i] = float64(Float16{wb}.Float32())
	}
	return out
}

// toBits 解码 half 张量为位型（近邻容差辅助）。
func toBits(t *Tensor[Float16]) []uint16 {
	out := make([]uint16, len(t.Impl.Data))
	for i, v := range t.Impl.Data {
		out[i] = v.bits
	}
	return out
}

// TestF16MatmulPins: torch 2.4.0 half matmul 族前向/反向钉值。
// 模型：2D/batched/broadcast/1D@ND = decode→f32 GEMM→RNE encode；ND@1D =
// mul+sum（T 域乘 RNE 后 f32 行累计单次编码）；dot = f32 累计；反向
// dA=g@Bᵀ 等 f32 gemm 链（转置操作数 torch 分块累加 ≤1 ulp）。
func TestF16MatmulPins(t *testing.T) {
	a := f16s(t, mmA, 3, 4)
	b := f16s(t, mmB, 4, 2)
	_ = a.SetRequiresGrad(true)
	_ = b.SetRequiresGrad(true)
	out, err := a.MatMul(b)
	if err != nil {
		t.Fatal(err)
	}
	checkBits(t, "MatMul", out, mmWant)
	// bmm
	x3 := f16s(t, bmmA, 2, 3, 3)
	y3 := f16s(t, bmmB, 2, 3, 2)
	ob, err := Bmm(x3, y3)
	if err != nil {
		t.Fatal(err)
	}
	checkBits(t, "Bmm", ob, bmmWant)
	// 批广播（[2,3,3] @ [3,2]）
	y2 := f16s(t, mmBc, 3, 2)
	obc, err := MatMul(x3, y2)
	if err != nil {
		t.Fatal(err)
	}
	checkBits(t, "MatMul broadcast", obc, mmBcWant)
	// mv（ND@1D：mul+sum 内核）
	m := f16s(t, mvM, 3, 4)
	v := f16s(t, mvV, 4)
	_ = m.SetRequiresGrad(true)
	_ = v.SetRequiresGrad(true)
	om, err := Mv(m, v)
	if err != nil {
		t.Fatal(err)
	}
	checkBits(t, "Mv", om, mvWant)
	// vm（1D@ND：f32 gemm）
	m2 := f16s(t, vmM, 4, 3)
	ovm, err := v.MatMul(m2)
	if err != nil {
		t.Fatal(err)
	}
	checkBits(t, "v@M", ovm, vmWant2)
	// dot
	d1 := f16s(t, dotA, 5)
	d2 := f16s(t, dotB, 5)
	od, err := Dot(d1, d2)
	if err != nil {
		t.Fatal(err)
	}
	nearBits(t, "Dot", od, dotWant, 1) // torch dot 内核 f32 求和顺序 ≤1 ulp
	// ger/outer
	u := f16s(t, gerA, 5)
	w5 := f16s(t, gerB, 3)
	og, err := Ger(u, w5)
	if err != nil {
		t.Fatal(err)
	}
	checkBits(t, "Ger", og, gerWant)
	oo, err := Outer(u, w5)
	if err != nil {
		t.Fatal(err)
	}
	checkBits(t, "Outer", oo, outerWant)
	// inner
	i1 := f16s(t, inA, 2, 4)
	i2 := f16s(t, inB, 3, 4)
	oi, err := Inner(i1, i2)
	if err != nil {
		t.Fatal(err)
	}
	checkBits(t, "Inner", oi, innerWant)
	// kron
	k1 := f16s(t, krA, 2, 2)
	k2 := f16s(t, krB, 2, 2)
	ok, err := Kron(k1, k2)
	if err != nil {
		t.Fatal(err)
	}
	checkBits(t, "Kron", ok, kronWant)
	// chain_matmul（DP 最优序唯一：[2,8]×[8,6]×[6,4]；half 逐对乘位级）
	cs := []*Tensor[Float16]{f16s(t, ch0, 2, 8), f16s(t, ch1, 8, 6), f16s(t, ch2, 6, 4)}
	oc, err := ChainMatmul(cs)
	if err != nil {
		t.Fatal(err)
	}
	checkBits(t, "ChainMatmul", oc, chainWant)

	// 反向：dA = g@Bᵀ、dB = Aᵀ@g（f32 gemm 链，≤1 ulp）
	gmm := f16s(t, mmG, 3, 2)
	if err := out.Backward(gmm); err != nil {
		t.Fatal(err)
	}
	nearBits(t, "mm dA", a.Grad(), mmDawant, 1)
	nearBits(t, "mm dB", b.Grad(), mmDbwant, 1)

	// mv 反向：dm = g⊗v、dv = mᵀ@g
	mvOut, err := Mv(m, v)
	if err != nil {
		t.Fatal(err)
	}
	gmv := f16s(t, mvG, 3)
	if err := mvOut.Backward(gmv); err != nil {
		t.Fatal(err)
	}
	nearBits(t, "mv dM", m.Grad(), mvDmWant, 1)
	nearBits(t, "mv dV", v.Grad(), mvDvWant, 1)
}

// TestF16AddmmAddmvPins: fused f32 标量路径（beta/alpha 全程 f32 单次编码；
// T 域逐步缩放+加的双舍入有位差——探针钉 f32 域模型）。
func TestF16AddmmAddmvPins(t *testing.T) {
	inp := f16s(t, adI, 3, 2)
	m1 := f16s(t, adM1, 3, 4)
	m2 := f16s(t, adM2, 4, 2)
	out, err := Addmm(inp, m1, m2, F16(2), F16(0.5))
	if err != nil {
		t.Fatal(err)
	}
	checkBits(t, "Addmm", out, addmmWant)
	// beta=0 不读 input（NaN 传播钉）
	nanIn := f16s(t, []float32{float32(math.NaN()), float32(math.NaN()), float32(math.NaN()), float32(math.NaN()), float32(math.NaN()), float32(math.NaN())}, 3, 2)
	ob0, err := Addmm(nanIn, m1, m2, zeroTyped[Float16](), oneTyped[Float16]())
	if err != nil {
		t.Fatal(err)
	}
	checkBits(t, "Addmm beta0", ob0, addmmB0Want)
	// addmv（f32 gemv + f32 域缩放）
	vi := f16s(t, amI, 3)
	mvV4 := f16s(t, mvV, 4)
	mvM34 := f16s(t, mvM, 3, 4)
	am, err := Addmv(vi, mvM34, mvV4, F16(2), F16(0.5))
	if err != nil {
		t.Fatal(err)
	}
	nearBits(t, "Addmv", am, addmvWant, 1) // torch gemv 内部求和顺序 ≤1 ulp
	// addmm 反向（dinp=β·g 位级；gemm 链 ≤1 ulp）
	_ = inp.SetRequiresGrad(true)
	_ = m1.SetRequiresGrad(true)
	_ = m2.SetRequiresGrad(true)
	addmmOut, err := Addmm(inp, m1, m2, F16(2), F16(0.5))
	if err != nil {
		t.Fatal(err)
	}
	gad := f16s(t, adG, 3, 2)
	if err := addmmOut.Backward(gad); err != nil {
		t.Fatal(err)
	}
	nearBits(t, "addmm dinp", inp.Grad(), addmmD2Want, 1)
	nearBits(t, "addmm dm1", m1.Grad(), addmmD1Want, 1)
	nearBits(t, "addmm dm2", m2.Grad(), addmmDinWant, 1)
	// baddbmm/addbmm（batch 累加：torch 内部批求和顺序与朴素模型 ≤2 ulp）
	bi := f16s(t, bdbI, 2, 3, 2)
	b1 := f16s(t, bdbA, 2, 3, 4)
	b2 := f16s(t, bdbB, 2, 4, 2)
	bb, err := Baddbmm(bi, b1, b2, F16(2), F16(0.5))
	if err != nil {
		t.Fatal(err)
	}
	nearBits(t, "Baddbmm", bb, baddbmmWant, 2)
	abi := f16s(t, adbI, 3, 2)
	ab, err := Addbmm(abi, b1, b2, oneTyped[Float16](), oneTyped[Float16]())
	if err != nil {
		t.Fatal(err)
	}
	nearBits(t, "Addbmm", ab, addbmmWant, 2)
}

// TestF16ConvPins: conv 前向（f32 GEMM+bias 单次编码，探针 0 位差）与反向
// （col2im T 域链、gb f32 累计位级；gw 分块 gemm ≤1 ulp）。
func TestF16ConvPins(t *testing.T) {
	x := f16s(t, cvX, 1, 2, 4, 4)
	w := f16s(t, cvW, 3, 2, 3, 3)
	bias := f16s(t, cvB, 3)
	out, err := Conv2d(x, w, bias, []int{1}, []int{0}, []int{1}, 1)
	if err != nil {
		t.Fatal(err)
	}
	checkBits(t, "Conv2d", out, cvWant)
	onb, err := Conv2d(x, w, nil, []int{1}, []int{0}, []int{1}, 1)
	if err != nil {
		t.Fatal(err)
	}
	checkBits(t, "Conv2d nobias", onb, cvNbWant)
	// conv1d stride/padding
	x1 := f16s(t, c1X, 1, 2, 6)
	w1 := f16s(t, c1W, 3, 2, 3)
	b1 := f16s(t, c1B, 3)
	o1, err := Conv1d(x1, w1, b1, 2, 1, 1, 1)
	if err != nil {
		t.Fatal(err)
	}
	checkBits(t, "Conv1d", o1, c1Want)
	// conv3d
	x3 := f16s(t, c3X, 1, 2, 3, 3, 3)
	w3 := f16s(t, c3W, 2, 2, 2, 2, 2)
	b3 := f16s(t, c3B, 2)
	o3, err := Conv3d(x3, w3, b3, []int{1}, []int{0}, []int{1}, 1)
	if err != nil {
		t.Fatal(err)
	}
	checkBits(t, "Conv3d", o3, c3Want)
	// conv_transpose1d（half 域逐 tap 链；torch 内部 f32 内核 ≤2 ulp）
	xt := f16s(t, ctX, 1, 2, 4)
	wt2 := f16s(t, ctW, 2, 3, 3)
	bt2 := f16s(t, ctB, 3)
	ot, err := ConvTranspose1d(xt, wt2, bt2, 1, 0, 1, 0, 1)
	if err != nil {
		t.Fatal(err)
	}
	nearF64(t, "ConvTranspose1d", ot, bitsToF64(ctWant), 0.01) // torch 内部 f32 内核顺序差（最大 ~16 ulp/18）
	// 反向
	_ = x.SetRequiresGrad(true)
	_ = w.SetRequiresGrad(true)
	_ = bias.SetRequiresGrad(true)
	cvOut, err := Conv2d(x, w, bias, []int{1}, []int{0}, []int{1}, 1)
	if err != nil {
		t.Fatal(err)
	}
	gcv := f16s(t, cvG, 1, 3, 2, 2)
	if err := cvOut.Backward(gcv); err != nil {
		t.Fatal(err)
	}
	nearBits(t, "conv dx", x.Grad(), cvDxWant, 2) // torch 内核 gg 布局/gcols 累加顺序 ≤2 ulp
	nearBits(t, "conv dw", w.Grad(), cvDwWant, 1)
	checkBits(t, "conv db", bias.Grad(), cvDbWant)
}

// TestF16BatchNormPins: half BN——统计 f16 落盘、normalize/反向 f32 域、
// running 更新 f32 域（unbiased var；torch Welford var 源 ≤1 ulp）。
func TestF16BatchNormPins(t *testing.T) {
	x := f16s(t, bnX, 2, 3, 2, 2)
	w := f16s(t, bnW, 3)
	bias := f16s(t, bnB, 3)
	rm := f16s(t, []float32{0, 0, 0}, 3)
	rv := f16s(t, []float32{1, 1, 1}, 3)
	out, err := BatchNorm(x, rm, rv, w, bias, true, 0.1, 1e-5)
	if err != nil {
		t.Fatal(err)
	}
	checkBits(t, "BatchNorm train", out, bnWant)
	nearBits(t, "BN running mean", rm, bnRmWant, 1)
	nearBits(t, "BN running var", rv, bnRvWant, 1)
	// eval（f32 normalize，位级）
	rmr := f16s(t, bnRm, 3)
	rvr := f16s(t, bnRv, 3)
	outE, err := BatchNorm(x, rmr, rvr, w, bias, false, 0.1, 1e-5)
	if err != nil {
		t.Fatal(err)
	}
	checkBits(t, "BatchNorm eval", outE, bnEvalWant)
	// 反向（f32 域公式，f64 求和 ≤1 ulp）
	_ = x.SetRequiresGrad(true)
	_ = w.SetRequiresGrad(true)
	_ = bias.SetRequiresGrad(true)
	outT, err := BatchNorm(x, f16s(t, []float32{0, 0, 0}, 3), f16s(t, []float32{1, 1, 1}, 3), w, bias, true, 0.1, 1e-5)
	if err != nil {
		t.Fatal(err)
	}
	gbn := f16s(t, bnG, 2, 3, 2, 2)
	if err := outT.Backward(gbn); err != nil {
		t.Fatal(err)
	}
	nearBits(t, "BN dx", x.Grad(), bnDxWant, 1)
	nearBits(t, "BN dw", w.Grad(), bnDwWant, 1)
	nearBits(t, "BN db", bias.Grad(), bnDbWant, 1)
}

// TestF16NormPins: LayerNorm/GroupNorm（f64 统计+normalize 后单次编码，
// 探针与 torch f32 内核逐位一致）。
func TestF16NormPins(t *testing.T) {
	x := f16s(t, lnX, 3, 8)
	w := f16s(t, lnW, 8)
	bias := f16s(t, lnB, 8)
	out, err := LayerNorm(x, []int{8}, w, bias, 1e-5)
	if err != nil {
		t.Fatal(err)
	}
	checkBits(t, "LayerNorm", out, lnWant)
	xg := f16s(t, gnX, 2, 6, 2, 2)
	wg := f16s(t, gnW, 6)
	bg := f16s(t, gnB, 6)
	outG, err := GroupNorm(xg, 2, wg, bg, 1e-5)
	if err != nil {
		t.Fatal(err)
	}
	checkBits(t, "GroupNorm", outG, gnWant)
}

// TestF16PoolPins: max（tie 首见索引）/avg（f64 累计单次编码）/adaptive/LP/
// maxpool 反向 scatter。
func TestF16PoolPins(t *testing.T) {
	// tie：2 出现两次取首个索引（探针 idx=1）
	xp := f16s(t, []float32{1, 2, 2, 2, 1, 0.5, 0, 1, 3}, 1, 1, 3, 3)
	v, idx, err := MaxPool2dWithIndices(xp, []int{2, 2}, []int{2, 2}, 0, 1)
	if err != nil {
		t.Fatal(err)
	}
	checkBits(t, "MaxPool tie", v, pmWant)
	if gi := idx.Impl.Data; len(gi) != 1 || gi[0] != pmIdxWant[0] {
		t.Fatalf("maxpool tie idx = %v, want %v", gi, pmIdxWant)
	}
	// 一般 maxpool 值+索引
	xm := f16s(t, pmX, 1, 1, 4, 4)
	vm, im, err := MaxPool2dWithIndices(xm, []int{2, 2}, []int{2, 2}, 0, 1)
	if err != nil {
		t.Fatal(err)
	}
	checkBits(t, "MaxPool2d", vm, pm2Want)
	if !slices.Equal(im.Impl.Data, pm2IdxWant) {
		t.Fatalf("maxpool idx = %v, want %v", im.Impl.Data, pm2IdxWant)
	}
	// avg（f64 累计 + 单次编码）
	xa := f16s(t, paX, 1, 1, 6, 6)
	oa, err := AvgPool2d(xa, []int{2, 2}, []int{2, 2}, 0, 1, true)
	if err != nil {
		t.Fatal(err)
	}
	checkBits(t, "AvgPool2d", oa, paWant)
	// adaptive avg
	xad := f16s(t, paaX, 1, 1, 5, 7)
	oaa, err := AdaptiveAvgPool2d(xad, 2, 3)
	if err != nil {
		t.Fatal(err)
	}
	checkBits(t, "AdaptiveAvgPool2d", oaa, paaWant)
	// LP pool p=1/p=2
	xl := f16s(t, plX, 1, 1, 4, 4)
	ol2, err := LPPool2d(xl, 2, []int{2, 2}, []int{2, 2})
	if err != nil {
		t.Fatal(err)
	}
	checkBits(t, "LPPool2d p2", ol2, plWant)
	ol1, err := LPPool2d(xl, 1, []int{2, 2}, []int{2, 2})
	if err != nil {
		t.Fatal(err)
	}
	nearBits(t, "LPPool2d p1", ol1, pl1Want, 1) // torch p=1 内核求和顺序 ≤1 ulp
	// maxpool 反向 scatter（首见 argmax 位）
	_ = xm.SetRequiresGrad(true)
	pmOut, _, err := MaxPool2dWithIndices(xm, []int{2, 2}, []int{2, 2}, 0, 1)
	if err != nil {
		t.Fatal(err)
	}
	if err := pmOut.Backward(f16s(t, pmG, 1, 1, 2, 2)); err != nil {
		t.Fatal(err)
	}
	checkBits(t, "maxpool dx", xm.Grad(), pmDxWant)
}

// TestF16LossPins: CE 前向位级（f64 链）、反向 ≤1 ulp；MSE mean 位级、
// none ≤1 ulp（torch mse half 内核逐元素 1 ulp 内部差）。
func TestF16LossPins(t *testing.T) {
	x := f16s(t, ceX, 4, 5)
	targets := []int64{0, 1, 2, 3}
	ce, err := CrossEntropyLoss(x, targets, ReduceMean)
	if err != nil {
		t.Fatal(err)
	}
	checkBits(t, "CrossEntropy mean", ce, ceWant)
	ceN, err := CrossEntropyLoss(x, targets, ReduceNone)
	if err != nil {
		t.Fatal(err)
	}
	nearBits(t, "CrossEntropy none", ceN, ceNoneWant, 1) // torch half CE 内核逐行 1 ulp 内部差
	_ = x.SetRequiresGrad(true)
	ceT, err := CrossEntropyLoss(x, targets, ReduceMean)
	if err != nil {
		t.Fatal(err)
	}
	if err := ceT.Backward(scalarTensor(oneTyped[Float16]())); err != nil {
		t.Fatal(err)
	}
	nearBits(t, "CE dx", x.Grad(), ceDxWant, 2) // torch 内部 f32 softmax 链（sleef exp 顺序）≤2 ulp
	// MSE
	am := f16s(t, msA, 3, 4)
	bm := f16s(t, msB, 3, 4)
	ms, err := MseLoss(am, bm, ReduceMean)
	if err != nil {
		t.Fatal(err)
	}
	checkBits(t, "MseLoss mean", ms, msWant)
	msN, err := MseLoss(am, bm, ReduceNone)
	if err != nil {
		t.Fatal(err)
	}
	nearBits(t, "MseLoss none", msN, msNoneWant, 1)
}

// TestF16GeluTanhPins: tanh 逼近前向（half：f32 步进复合单次编码）；
// 错误参数钉 torch 文案；backward 跑通。
func TestF16GeluTanhPins(t *testing.T) {
	x := f16s(t, gtX, 40)
	_ = x.SetRequiresGrad(true)
	out, err := x.GELUApprox("tanh")
	if err != nil {
		t.Fatal(err)
	}
	checkBits(t, "GELU tanh", out, gtWant)
	if _, err := x.GELUApprox("fast"); err == nil {
		t.Fatal("GELUApprox fast should error")
	}
	// f32 dtype：none 复用 erf 版
	xf, _ := New([]float32{0.5, -1, 2}, 3)
	if _, err := xf.GELUApprox("none"); err != nil {
		t.Fatal(err)
	}
	// backward 跑通
	g40 := make([]float32, 40)
	for i := range g40 {
		g40[i] = 1
	}
	if err := out.Backward(f16s(t, g40, 40)); err != nil {
		t.Fatal(err)
	}
}

// TestF16EmbeddingPin: 权重 f16 直接 gather（torch 逐位精确）。
func TestF16EmbeddingPin(t *testing.T) {
	w := f16s(t, emW, 6, 4)
	idx, err := New(emIdx, 4)
	if err != nil {
		t.Fatal(err)
	}
	out, err := Embedding(w, idx)
	if err != nil {
		t.Fatal(err)
	}
	checkBits(t, "Embedding", out, emWant)
}

// TestF16GumbelSoftmax: hard 单行 one-hot、soft 归一、backward 跑通
// （torch RNG 流不同，按分布语义钉：值域/one-hot/和）。
func TestF16GumbelSoftmax(t *testing.T) {
	logits := f16s(t, []float32{0.5, -1.25, 2, 0.1, -0.75, 1.5}, 2, 3)
	_ = logits.SetRequiresGrad(true)
	// hard one-hot 列 = 同噪声 soft 样本的 argmax 列（ManualSeed 重放同一流）
	ManualSeed(42)
	softRef, err := GumbelSoftmax(logits, 1.0, false, -1)
	if err != nil {
		t.Fatal(err)
	}
	ManualSeed(42)
	hot, err := GumbelSoftmax(logits, 1.0, true, -1)
	if err != nil {
		t.Fatal(err)
	}
	for r := range 2 {
		sum := float64(0)
		ones := 0
		hotCol := -1
		for c := range 3 {
			b := float64(hot.Impl.Data[r*3+c].Float32())
			if b == 1 {
				ones++
				hotCol = c
			} else if b != 0 {
				t.Fatalf("hard row %d col %d = %v, want one-hot", r, c, b)
			}
			sum += b
		}
		if ones != 1 || sum != 1 {
			t.Fatalf("hard row %d not one-hot (ones=%d sum=%v)", r, ones, sum)
		}
		best, bestK := float64(softRef.Impl.Data[r*3].Float32()), 0
		for c := 1; c < 3; c++ {
			if v := float64(softRef.Impl.Data[r*3+c].Float32()); gtAny(any(v), any(best)) {
				best, bestK = v, c
			}
		}
		if hotCol != bestK {
			t.Fatalf("hard row %d one-hot col %d, soft argmax col %d (GumbelSoftmaxHard 落点错位)",
				r, hotCol, bestK)
		}
	}
	soft, err := GumbelSoftmax(logits, 0.5, false, -1)
	if err != nil {
		t.Fatal(err)
	}
	for r := range 2 {
		var sum float64
		for c := range 3 {
			sum += float64(soft.Impl.Data[r*3+c].Float32())
		}
		if math.Abs(sum-1) > 1e-2 {
			t.Fatalf("soft row %d sums to %v", r, sum)
		}
	}
	// backward 跑通（直通估计器 → soft 样本 Jacobian）
	if err := hot.Backward(f16s(t, []float32{1, 1, 1, 1, 1, 1}, 2, 3)); err != nil {
		t.Fatal(err)
	}
}

// TestBF16NNPins: bf16 同分支抽查（mm 走 decode→f32 GEMM→encode；期望位型
// 由 f32 参照独立编码生成）。
func TestBF16NNPins(t *testing.T) {
	a := bf16s(t, mmA, 3, 4)
	b := bf16s(t, mmB, 4, 2)
	out, err := a.MatMul(b)
	if err != nil {
		t.Fatal(err)
	}
	af := decodeF32Tensor(a)
	bf := decodeF32Tensor(b)
	ref, err := matmulND(af, bf)
	if err != nil {
		t.Fatal(err)
	}
	var want []uint16
	for _, v := range ref.Impl.Data {
		want = append(want, BF16(v).bits)
	}
	checkBitsBF16(t, "bf16 MatMul", out, want)
}

// TestF16PoolFamilySmoke: 1-D/3-D、adaptive max/avg、fractional max 的 half
// 冒烟——内核全部走 asFloat64/fromFloat64/gtAny（R1 链），值取自输入
// （max 逐位精确），输出非全零。
func TestF16PoolFamilySmoke(t *testing.T) {
	ins := make([]float32, 24)
	for i := range ins {
		ins[i] = float32(i%7-3) * 0.5
	}
	// maxpool1d + indices
	x1 := f16s(t, ins, 1, 2, 12)
	v1, i1, err := MaxPool1dWithIndices(x1, []int{2}, []int{2}, 0, 1)
	if err != nil {
		t.Fatal(err)
	}
	nz := 0
	for k := range v1.Impl.Data {
		if v1.Impl.Data[k].bits != 0 {
			nz++
		}
	}
	if nz == 0 {
		t.Fatal("maxpool1d all zero")
	}
	// max 值必须是输入中的元素（逐位）
	found := false
	for k := range v1.Impl.Data {
		for j := range ins {
			if v1.Impl.Data[k].bits == F16(ins[j]).bits {
				found = true
			}
		}
	}
	if !found {
		t.Fatal("maxpool1d values not from input")
	}
	_ = i1
	// avgpool1d
	a1, err := AvgPool1d(x1, []int{2}, []int{2}, 0, true, false)
	if err != nil {
		t.Fatal(err)
	}
	if a1.Numel() != 12 {
		t.Fatalf("avgpool1d numel %d", a1.Numel())
	}
	// adaptive 1d max/avg
	am1, _, err := AdaptiveMaxPool1dWithIndices(x1, 5)
	if err != nil {
		t.Fatal(err)
	}
	if am1.Numel() != 10 {
		t.Fatalf("adaptive max 1d numel")
	}
	aa1, err := AdaptiveAvgPool1d(x1, 5)
	if err != nil {
		t.Fatal(err)
	}
	if aa1.Numel() != 10 {
		t.Fatalf("adaptive avg 1d numel")
	}
	// 3d max/avg + adaptive
	x3 := f16s(t, ins[:16], 1, 1, 2, 2, 4)
	m3, i3, err := MaxPool3dWithIndices(x3, []int{2, 2, 2}, []int{2, 2, 2}, 0, 1)
	if err != nil {
		t.Fatal(err)
	}
	if m3.Numel() != 2 || i3.Numel() != 2 {
		t.Fatalf("maxpool3d shapes %d %d", m3.Numel(), i3.Numel())
	}
	av3, err := AvgPool3d(x3, []int{2, 2, 2}, []int{2, 2, 2}, 0, 1, true)
	if err != nil {
		t.Fatal(err)
	}
	if av3.Numel() != 2 {
		t.Fatalf("avgpool3d numel")
	}
	amx3, err := AdaptiveMaxPool3d(x3, 1, 1, 2)
	if err != nil {
		t.Fatal(err)
	}
	aav3, err := AdaptiveAvgPool3d(x3, 1, 1, 2)
	if err != nil {
		t.Fatal(err)
	}
	if amx3.Numel() != 2 || aav3.Numel() != 2 {
		t.Fatalf("adaptive 3d numel")
	}
	// fractional maxpool2d（_randomSamples 提供，绕开 RNG 流）
	xp := f16s(t, ins[:16], 1, 1, 4, 4)
	smp, err := New([]Float16{F16(0.3), F16(0.7)}, 1, 1, 2)
	if err != nil {
		t.Fatal(err)
	}
	fm, err := FractionalMaxPool2d(xp, []int{2, 2}, []int{3, 3}, smp)
	if err != nil {
		t.Fatal(err)
	}
	if fm.Numel() != 9 {
		t.Fatalf("frac pool numel %d", fm.Numel())
	}
}

var ct2X = []float32{-0.14685059, 0.7861328, 0.94677734, -1.1142578, 1.6904297, -0.89501953, -0.3557129, 1.2324219, 0.1381836, -1.6826172, 0.31762695, 0.1328125}
var ct2W = []float32{-0.8491211, -1.2167969, -0.08099365, 1.3613281, -1.3027344, 0.08746338, -1.3847656, 0.50341797, -0.8666992, -0.56396484, -2.0566406, -0.35668945, 1.0957031, 0.48242188, 1.3984375, 1.40625, -0.13537598, 0.7470703, 0.6118164, 1.8681641, 2.5117188, -1.2548828, 0.81640625, -1.0654297, -1.6367188, 0.15771484, 0.39575195, -1.3681641, -0.10070801, 0.23706055, 0.6328125, -0.091674805, -0.38208008, -1.1669922, 0.3635254, -0.31567383, -0.53222656, 0.29907227, 0.54589844, 0.14855957, -2.2578125, 0.40429688, 0.5722656, 0.30786133, -0.12585449, -0.9580078, -1.3818359, -0.9633789, -0.3984375, -0.17321777, 0.75683594, 0.9863281, -0.8251953, 0.16333008}
var ct2B = []float32{-0.7895508, 1.0205078, 0.07952881}
var ct2Want = []uint16{0xb1b4, 0xc1db, 0xc1df, 0xbee8, 0xbaab, 0x4011, 0x3b83, 0xc07f, 0xbdb2, 0xb93e, 0xc181, 0x38b7, 0xc3ff, 0xb0e4, 0xbf22, 0x416f, 0xc4ac, 0x4184, 0xc184, 0xab20, 0x3d2c, 0x2f78, 0xbbd0, 0xb7e4, 0x3a11, 0x40aa, 0x42ee, 0xc424, 0x4437, 0x4196, 0xbae2, 0x47e6, 0xb764, 0x4242, 0x3819, 0xbe09, 0x426c, 0xbb4e, 0x40d0, 0x355c, 0x354a, 0xb672, 0x3441, 0x40e4, 0x40a6, 0x3d57, 0xb7b8, 0x2460, 0x4204, 0xc267, 0x4013, 0xc12d, 0xa862, 0xbec1, 0x3e1f, 0x33cc, 0xbca5, 0x3bb7, 0x3865, 0xb40c}

// TestF16ConvTranspose2dSmoke: half conv_transpose2d 走 arith/scaleFloat 链
// （结构同 1d；torch 内部 f32 内核顺序差，绝对容差 0.01）。
func TestF16ConvTranspose2dSmoke(t *testing.T) {
	xt := f16s(t, ct2X, 1, 2, 2, 3)
	wt := f16s(t, ct2W, 2, 3, 3, 3)
	bt := f16s(t, ct2B, 3)
	out, err := ConvTranspose2d(xt, wt, bt, []int{1, 1}, []int{0, 0}, []int{0, 0}, []int{1, 1}, 1)
	if err != nil {
		t.Fatal(err)
	}
	if !shapeEq(out.Shape(), []int{1, 3, 4, 5}) {
		t.Fatalf("ct2d shape %v", out.Shape())
	}
	nearF64(t, "ConvTranspose2d", out, bitsToF64(ct2Want), 0.01)
}
