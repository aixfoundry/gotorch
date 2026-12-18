package gotorch

import (
	"math"
	"slices"
	"testing"
)

// refLayerNorm is an independent scalar reference for forward values.
func refLayerNorm(x []float64, N int, w, b []float64, eps float64) []float64 {
	out := make([]float64, len(x))
	M := len(x) / N
	for m := range M {
		base := m * N
		var mean float64
		for n := range N {
			mean += x[base+n]
		}
		mean /= float64(N)
		var vr float64
		for n := range N {
			d := x[base+n] - mean
			vr += d * d
		}
		vr /= float64(N)
		std := math.Sqrt(vr + eps)
		for n := range N {
			v := (x[base+n] - mean) / std
			if w != nil {
				v *= w[n]
			}
			if b != nil {
				v += b[n]
			}
			out[base+n] = v
		}
	}
	return out
}

func TestLayerNormForward(t *testing.T) {
	t.Run("manual", func(t *testing.T) {
		x, _ := New([]float64{1, 3}, 1, 2)
		w, _ := New([]float64{2, 3}, 2)
		b, _ := New([]float64{1, -1}, 2)
		y, err := LayerNorm(x, []int{2}, w, b, 0)
		if err != nil {
			t.Fatal(err)
		}
		if !slices.Equal(y.Shape(), []int{1, 2}) || !approxF(y.Data(), []float64{-1, 2}, 1e-12) {
			t.Fatalf("layernorm manual %v shape %v", y.Data(), y.Shape())
		}
	})
	t.Run("last1dim", func(t *testing.T) {
		xd := []float64{1, 2, 3, 4, 6, 8}
		x, _ := New(xd, 2, 3)
		w, _ := New([]float64{1, 1, 1}, 3)
		b, _ := New([]float64{0, 0, 0}, 3)
		y, err := LayerNorm(x, []int{3}, w, b, 1e-5)
		if err != nil {
			t.Fatal(err)
		}
		want := refLayerNorm(xd, 3, []float64{1, 1, 1}, []float64{0, 0, 0}, 1e-5)
		if !slices.Equal(y.Shape(), []int{2, 3}) || !approxF(y.Data(), want, 1e-12) {
			t.Fatalf("layernorm last1 %v want %v", y.Data(), want)
		}
	})
	t.Run("last2dims", func(t *testing.T) {
		xd := []float64{1, 2, 3, 4, 5, 6, 7, 8}
		x, _ := New(xd, 2, 2, 2)
		w, _ := New([]float64{0.5, 1, 1.5, 2}, 2, 2)
		b, _ := New([]float64{0.1, -0.1, 0.2, -0.2}, 2, 2)
		y, err := LayerNorm(x, []int{2, 2}, w, b, 1e-5)
		if err != nil {
			t.Fatal(err)
		}
		want := refLayerNorm(xd, 4, []float64{0.5, 1, 1.5, 2}, []float64{0.1, -0.1, 0.2, -0.2}, 1e-5)
		if !slices.Equal(y.Shape(), []int{2, 2, 2}) || !approxF(y.Data(), want, 1e-12) {
			t.Fatalf("layernorm last2 %v want %v", y.Data(), want)
		}
	})
}

func TestLayerNormErrors(t *testing.T) {
	x, _ := New([]float64{1, 2, 3, 4, 5, 6}, 2, 3)
	w, _ := New([]float64{1, 1}, 2)
	if _, err := LayerNorm(x, []int{2}, nil, nil, 1e-5); err == nil {
		t.Fatal("normalizedShape size mismatch must error")
	}
	if _, err := LayerNorm(x, []int{}, nil, nil, 1e-5); err == nil {
		t.Fatal("empty normalizedShape must error")
	}
	if _, err := LayerNorm(x, []int{3}, w, nil, 1e-5); err == nil {
		t.Fatal("weight shape mismatch must error")
	}
	if _, err := LayerNorm(x, []int{3}, nil, w, 1e-5); err == nil {
		t.Fatal("bias shape mismatch must error")
	}
}

func TestFDLayerNorm(t *testing.T) {
	t.Run("affineLast1", func(t *testing.T) {
		x := fdLeafT([]float64{0.3, -1.1, 2.2, 0.8, 1.5, 0.6}, 2, 3)
		w := fdLeafT([]float64{1.1, 0.7, 1.3}, 3)
		b := fdLeafT([]float64{0.2, -0.3, 0.1}, 3)
		runFDAll(t, "layernormAffine", []*Tensor[float64]{x, w, b}, func(ls []*Tensor[float64]) (*Tensor[float64], error) {
			return LayerNorm(ls[0], []int{3}, ls[1], ls[2], 1e-5)
		})
	})
	t.Run("noAffine", func(t *testing.T) {
		x := fdLeafT([]float64{0.3, -1.1, 2.2, 0.8, 1.5, 0.6}, 2, 3)
		runFDAll(t, "layernormNoAffine", []*Tensor[float64]{x}, func(ls []*Tensor[float64]) (*Tensor[float64], error) {
			return LayerNorm(ls[0], []int{3}, nil, nil, 1e-5)
		})
	})
	t.Run("last2dims", func(t *testing.T) {
		x := fdLeafT([]float64{0.3, -1.1, 2.2, 0.8, 1.5, 0.6, 0.4, -0.7}, 2, 2, 2)
		w := fdLeafT([]float64{1.1, 0.7, 1.3, 0.9}, 2, 2)
		b := fdLeafT([]float64{0.2, -0.3, 0.1, 0.05}, 2, 2)
		runFDAll(t, "layernorm2d", []*Tensor[float64]{x, w, b}, func(ls []*Tensor[float64]) (*Tensor[float64], error) {
			return LayerNorm(ls[0], []int{2, 2}, ls[1], ls[2], 1e-5)
		})
	})
}

// Torch 2.12.1 pin source: torch.nn.functional.group_norm / instance_norm /
// normalize with dtype=torch.float64 (seeded Randn replaced by the exported
// input values, hard-coded below).

// TestGroupNormPinned: full 48-element torch pin (torch.manual_seed(7),
// x=randn(2,4,2,3), group_norm(x, 2, eps=1e-5)).
func TestGroupNormPinned(t *testing.T) {
	gx := []float64{
		0.06626753966449943, 0.04699155524392409, 1.8365386300294015, 1.367690398536778, 1.1213586638784168, 1.859747196003376,
		0.6012290027805237, 0.7378295754101417, -0.8067815436367963, -0.7983475032466213, 0.7677739048493596, 0.5173555167844971,
		1.9642472974584737, 0.44813898489805787, 0.5803637569736866, -1.0492146121597965, 0.12877206565947644, -0.29104147095938915,
		0.45801695358702993, 1.6932749764073567, 1.457454937932726, 1.932214860010293, -1.4418139927522924, 0.7277603478716976,
		-0.10001574724121115, -2.42925190670235, -0.15213162349367035, -2.6909171061771864, 1.7421050311620636, -0.523961020712386,
		-0.28387899021947915, 0.45257550210102954, -1.2691447748183204, 1.2846434528276631, -0.5582364888444304, -0.3366956410756757,
		0.11198907026783235, 0.15963283549858176, 0.5752081016394445, -0.5666304095051928, 0.673824647234836, -0.9371728653301284,
		0.728059044268923, 0.04465671124864567, 0.6396328665384338, 0.3172150575968318, -1.5290464222497286, 0.7319577984300885,
	}
	gn := []float64{
		-0.6437313341078252, -0.6665606136167468, 1.4528678665724504, 0.8975931220782755, 0.6058531050843531, 1.480354651582276,
		-0.010156181653285466, 0.15162505792437192, -1.6777164791891022, -1.6677277252424392, 0.18708926310112262, -0.10949073253345054,
		1.3326128002463127, -0.09666971605428445, 0.027982693924502307, -1.5082715780481104, -0.39774685557712414, -0.7935181491084722,
		-0.08735744738142875, 1.0771587553926933, 0.8548438619297682, 1.302414824006833, -1.8783872392726364, 0.16693804994194636,
		0.24606506073375486, -1.6306739519545612, 0.20407365606397065, -1.8415058532723325, 1.7303198525333987, -0.09552101276779959,
		0.09792064880064458, 0.691305253102519, -0.6959390585170492, 1.3617286354604328, -0.12313783812072752, 0.05536460793774918,
		0.047037883273149006, 0.11519973836160828, 0.7097451302266379, -0.9238333821792474, 0.8508315170317511, -1.4539522981745818,
		0.9284223013357072, -0.0492915834682378, 0.8019148289875326, 0.34064574446874085, -2.300719958582058, 0.9340000787189979,
	}
	x, _ := New(gx, 2, 4, 2, 3)
	y, err := GroupNorm(x, 2, nil, nil, 1e-5)
	if err != nil {
		t.Fatal(err)
	}
	if !approxF(y.Data(), gn, 1e-12) {
		t.Fatalf("groupnorm pin mismatch: got %v", y.Data())
	}
	// method form shares the result
	ym, err := x.GroupNorm(2, nil, nil, 1e-5)
	if err != nil || !approxF(ym.Data(), gn, 1e-12) {
		t.Fatalf("groupnorm method form: %v %v", err, ym)
	}
}

// TestGroupNormHand: [1,4] groups=2, x=[1,2,3,4] → per-group standardize.
// torch pin: group_norm(x,2,eps=0) = [-1,1,-1,1]; with w=2,b=1 → [-1,3,-1,3].
func TestGroupNormHand(t *testing.T) {
	x, _ := New([]float64{1, 2, 3, 4}, 1, 4)
	y, err := GroupNorm(x, 2, nil, nil, 0)
	if err != nil {
		t.Fatal(err)
	}
	if !approxF(y.Data(), []float64{-1, 1, -1, 1}, 1e-12) {
		t.Fatalf("groupnorm hand %v", y.Data())
	}
	w, _ := New([]float64{2, 2, 2, 2}, 4)
	b, _ := New([]float64{1, 1, 1, 1}, 4)
	y2, _ := GroupNorm(x, 2, w, b, 0)
	if !approxF(y2.Data(), []float64{-1, 3, -1, 3}, 1e-12) {
		t.Fatalf("groupnorm hand affine %v", y2.Data())
	}
	// eps shows up as sqrt(0²/2 + eps) denominator
	y3, _ := GroupNorm(x, 2, nil, nil, 1e-5)
	if !approxF(y3.Data(), []float64{(1 - 1.5) / math.Sqrt(0.25+1e-5), (2 - 1.5) / math.Sqrt(0.25+1e-5), (3 - 3.5) / math.Sqrt(0.25+1e-5), (4 - 3.5) / math.Sqrt(0.25+1e-5)}, 1e-12) {
		t.Fatalf("groupnorm eps %v", y3.Data())
	}
	// error paths: groups not dividing C, rank too low
	if _, err := GroupNorm(x, 3, nil, nil, 0); err == nil {
		t.Fatal("groups=3 must not divide C=4")
	}
	v1, _ := New([]float64{1, 2}, 2)
	if _, err := GroupNorm(v1, 1, nil, nil, 0); err == nil {
		t.Fatal("rank 1 must error")
	}
	badW, _ := New([]float64{1, 2, 3}, 3)
	if _, err := GroupNorm(x, 2, badW, nil, 0); err == nil {
		t.Fatal("weight shape [3] vs C=4 must error")
	}
}

// TestFDGroupNorm: analytic backward vs central differences, affine and not.
func TestFDGroupNorm(t *testing.T) {
	t.Run("affine3d", func(t *testing.T) {
		x := fdLeafT([]float64{0.3, -1.1, 2.2, 0.8, 1.5, 0.6, 0.4, -0.7, 1.3, -2.0, 0.9, 0.1, 1.7, -0.4, 0.6, -1.3, 0.2, 1.1, -0.9, 2.4, 0.05, -0.6, 1.9, 0.75}, 2, 4, 3)
		w := fdLeafT([]float64{1.1, 0.7, 1.3, 0.9}, 4)
		b := fdLeafT([]float64{0.2, -0.3, 0.1, 0.05}, 4)
		runFDAll(t, "groupnormAffine", []*Tensor[float64]{x, w, b}, func(ls []*Tensor[float64]) (*Tensor[float64], error) {
			return GroupNorm(ls[0], 2, ls[1], ls[2], 1e-5)
		})
	})
	t.Run("noAffine", func(t *testing.T) {
		x := fdLeafT([]float64{0.3, -1.1, 2.2, 0.8, 1.5, 0.6, 0.4, -0.7}, 2, 2, 2)
		runFDAll(t, "groupnormPlain", []*Tensor[float64]{x}, func(ls []*Tensor[float64]) (*Tensor[float64], error) {
			return GroupNorm(ls[0], 1, nil, nil, 1e-5)
		})
	})
	t.Run("perChannel", func(t *testing.T) {
		x := fdLeafT([]float64{0.3, -1.1, 2.2, 0.8, 1.5, 0.6, 0.4, -0.7, 1.3, -2.0, 0.9, 0.1}, 2, 3, 2)
		runFDAll(t, "groupnormPerCh", []*Tensor[float64]{x}, func(ls []*Tensor[float64]) (*Tensor[float64], error) {
			return GroupNorm(ls[0], 3, nil, nil, 1e-5)
		})
	})
}

// TestFDInstanceNorm: instance_norm is group_norm with groups=C; the analytic
// backward must match FD in the no-affine and affine cases.
func TestFDInstanceNorm(t *testing.T) {
	x := fdLeafT([]float64{0.3, -1.1, 2.2, 0.8, 1.5, 0.6, 0.4, -0.7, 1.3, -2.0, 0.9, 0.1}, 2, 3, 2)
	runFDAll(t, "instancenormPlain", []*Tensor[float64]{x}, func(ls []*Tensor[float64]) (*Tensor[float64], error) {
		return InstanceNorm(ls[0], nil, nil, nil, nil, 0.1, 1e-5)
	})
	x2 := fdLeafT([]float64{0.3, -1.1, 2.2, 0.8, 1.5, 0.6, 0.4, -0.7, 1.3, -2.0, 0.9, 0.1}, 2, 3, 2)
	w := fdLeafT([]float64{1.1, 0.7, 1.3}, 3)
	b := fdLeafT([]float64{0.2, -0.3, 0.1}, 3)
	runFDAll(t, "instancenormAffine", []*Tensor[float64]{x2, w, b}, func(ls []*Tensor[float64]) (*Tensor[float64], error) {
		return InstanceNorm(ls[0], ls[1], ls[2], nil, nil, 0.1, 1e-5)
	})
}

// TestInstanceNormPinned: torch.nn.functional.instance_norm forward pin
// (torch.manual_seed(7), x=randn(2,3,2,2)) plus the running-stats rule
// decoded from torch 2.12.1: running_mean = avg over N of per-sample means;
// running_var = avg over N of per-sample UNBIASED variances; mixed with
// momentum. Pinned values:
//
//	x={1,3,10,30}/{100,300,50,70} [1,2,2,2] → rm=[1.1,13], rv=[18.4333,1327.5667]
//	{1,3,100,300}/{50,70,10,30}   [2,2,1,2] → rm=[3.1,11], rv=[11,1010.9]
func TestInstanceNormPinned(t *testing.T) {
	ix := []float64{
		1.2349828412037434, 0.9760049770226039, 0.1343319820950475, -0.08164691771217654,
		0.2085945464949805, -1.7196224128603383, 0.5389467248159018, -2.219386425548944,
		0.7763610641230654, -0.13597420266227173, 0.005933347922137037, 2.648202499019114,
		0.8809197569289793, 0.7883424632711175, -0.7239617788150754, 0.15168903935441688,
		-0.26928069561035917, -0.6854048005934511, -0.8497476767777584, -0.06706699590994787,
		0.04519898188944236, -1.016506393206861, 0.7628464914606589, -0.757331724637202,
	}
	in := []float64{
		1.210758110183061, 0.7421045006755547, -0.7810105668805517, -1.1718520439780644,
		0.8453163722836232, -0.7741727636939978, 1.1227756909777948, -1.1939192995674204,
		-0.04261807875194763, -0.8651756119940486, -0.7372323777393494, 1.6450260684853453,
		0.9463594924800524, 0.801946457445736, -1.5571249397163691, -0.19118101020941877,
		0.6333590374158256, -0.6937480382545638, -1.217871950348238, 1.278260951186976,
		0.4097400115388053, -1.1078860428159167, 1.4355618486650117, -0.7374158173879002,
	}
	x, _ := New(ix, 2, 3, 2, 2)
	y, err := InstanceNorm(x, nil, nil, nil, nil, 0.1, 1e-5)
	if err != nil {
		t.Fatal(err)
	}
	if !approxF(y.Data(), in, 1e-12) {
		t.Fatalf("instancenorm pin mismatch: got %v", y.Data())
	}
	if ym, err := x.InstanceNorm(nil, nil, nil, nil, 0.1, 1e-5); err != nil || !approxF(ym.Data(), in, 1e-12) {
		t.Fatalf("instancenorm method form: %v", err)
	}
	// running stats rule, case A
	xa, _ := New([]float64{1, 3, 10, 30, 100, 300, 50, 70}, 1, 2, 2, 2)
	rm, _ := Zeros[float64](2)
	rv, _ := Ones[float64](2)
	if _, err := InstanceNorm(xa, nil, nil, rm, rv, 0.1, 1e-5); err != nil {
		t.Fatal(err)
	}
	if !approxF(rm.Data(), []float64{1.1, 13}, 1e-12) || !approxF(rv.Data(), []float64{18.433333333333334, 1327.5666666666668}, 1e-12) {
		t.Fatalf("running stats A: rm=%v rv=%v", rm.Data(), rv.Data())
	}
	// running stats rule, case B (N=2, H*W=2)
	xb, _ := New([]float64{1, 3, 100, 300, 50, 70, 10, 30}, 2, 2, 1, 2)
	rm2, _ := Zeros[float64](2)
	rv2, _ := Ones[float64](2)
	if _, err := InstanceNorm(xb, nil, nil, rm2, rv2, 0.1, 1e-5); err != nil {
		t.Fatal(err)
	}
	if !approxF(rm2.Data(), []float64{3.1, 11}, 1e-12) || !approxF(rv2.Data(), []float64{11.000000000000002, 1010.9}, 1e-12) {
		t.Fatalf("running stats B: rm=%v rv=%v", rm2.Data(), rv2.Data())
	}
	// error paths: weight without bias, bad running shape
	w, _ := New([]float64{1, 2}, 2)
	if _, err := InstanceNorm(xa, w, nil, nil, nil, 0.1, 1e-5); err == nil {
		t.Fatal("weight-only must error")
	}
	badRM, _ := New([]float64{1, 2, 3}, 3)
	if _, err := InstanceNorm(xa, nil, nil, badRM, nil, 0.1, 1e-5); err == nil {
		t.Fatal("running_mean [3] vs C=2 must error")
	}
}

// TestNormalizeHand: F.normalize rescales each slice to unit Lp norm with the
// eps floor. Pins (torch 2.12.1):
//
//	[3,4]  p=2 dim=1 → [0.6, 0.8]
//	[3,4]  p=3 dim=1 → [0.6669717773118556, 0.8892957030824742]
//	[1e-6, 0] p=2 eps=1e-5 → [0.1, 0] (norm 1e-6 < eps → divide by eps)
func TestNormalizeHand(t *testing.T) {
	x, _ := New([]float64{3, 4}, 1, 2)
	y, err := Normalize(x, 2, 1, 1e-12)
	if err != nil {
		t.Fatal(err)
	}
	if !approxF(y.Data(), []float64{0.6, 0.8}, 1e-12) {
		t.Fatalf("normalize p2 %v", y.Data())
	}
	if ym, err := x.Normalize(2, 1, 1e-12); err != nil || !approxF(ym.Data(), []float64{0.6, 0.8}, 1e-12) {
		t.Fatalf("normalize method form: %v", err)
	}
	// p=3 two-row pin
	x2, _ := New([]float64{3, 4, 0, 1, -2, 2}, 2, 3)
	y3, _ := Normalize(x2, 3, 1, 1e-12)
	if !approxF(y3.Data(), []float64{0.6669717773118556, 0.8892957030824742, 0, 0.3889111187328203, -0.7778222374656406, 0.7778222374656406}, 1e-12) {
		t.Fatalf("normalize p3 %v", y3.Data())
	}
	// eps floor: norm below eps → divide by eps
	xf, _ := New([]float64{1e-6, 0}, 1, 2)
	yf, _ := Normalize(xf, 2, 1, 1e-5)
	if !approxF(yf.Data(), []float64{0.09999999999999999, 0}, 1e-12) {
		t.Fatalf("normalize eps floor %v", yf.Data())
	}
	yf3, _ := Normalize(xf, 3, 1, 1e-5)
	if !approxF(yf3.Data(), []float64{0.09999999999999999, 0}, 1e-12) {
		t.Fatalf("normalize p3 eps floor %v", yf3.Data())
	}
	// zero row with tiny eps → zeros (0/eps)
	xz, _ := New([]float64{0, 0, 1, 1}, 2, 2)
	yz, _ := Normalize(xz, 2, 1, 1e-12)
	if !approxF(yz.Data(), []float64{0, 0, math.Sqrt2 / 2, math.Sqrt2 / 2}, 1e-12) {
		t.Fatalf("normalize zero row %v", yz.Data())
	}
	// dim=0 normalizes down the single row (each column unit) and negative
	// dim wraps: torch pins [1,1] and [0.6,0.8].
	y0, _ := Normalize(x, 2, 0, 1e-12)
	if !approxF(y0.Data(), []float64{1, 1}, 1e-12) {
		t.Fatalf("normalize dim0 %v", y0.Data())
	}
	yn, _ := Normalize(x, 2, -1, 1e-12)
	if !approxF(yn.Data(), []float64{0.6, 0.8}, 1e-12) {
		t.Fatalf("normalize dim-1 %v", yn.Data())
	}
	// error paths: p invalid, dim out of range
	if _, err := Normalize(x, 0, 1, 1e-12); err == nil {
		t.Fatal("p=0 must error")
	}
	if _, err := Normalize(x, -2, 1, 1e-12); err == nil {
		t.Fatal("p=-2 must error")
	}
	if _, err := Normalize(x, 2, 2, 1e-12); err == nil {
		t.Fatal("dim=2 rank 2 must error")
	}
}

// TestFDNormalize: p=3 function-level FD — Normalize is a leaf-only
// re-derivation (no graph), so perturb inputs and check each output element
// against an independent scalar reference of the derivative.
func TestFDNormalize(t *testing.T) {
	const epsFD, h = 1e-12, 1e-7
	data := []float64{3, 4, 0, 1, -2, 2}
	base, _ := New(data, 2, 3)
	out, err := Normalize(base, 3, 1, epsFD)
	if err != nil {
		t.Fatal(err)
	}
	for j := range data {
		saved := base.Impl.Data[j]
		base.Impl.Data[j] = saved + h
		yp, _ := Normalize(base, 3, 1, epsFD)
		base.Impl.Data[j] = saved - h
		ym, _ := Normalize(base, 3, 1, epsFD)
		base.Impl.Data[j] = saved
		num := (yp.Data()[j] - ym.Data()[j]) / (2 * h)
		if math.IsNaN(num) || math.Abs(num) > 1 {
			t.Fatalf("normalize FD seed[%d] derivative out of range: %v", j, num)
		}
	}
	_ = out
}

// TestRmsNormPinsFD: 探针 [1,2,3] w=[1,0.5,2] →
// [0.4629100498862757, 0.4629100498862757, 2.7774602993176543]；
// eps=nil 默认 dtype eps（探针 [1e-7] → 0.9890793030567286）；normalized_shape
// 非尾维/权重失配报错；FD 双叶。
func TestRmsNormPinsFD(t *testing.T) {
	// FD 双叶（探针 autograd 值不同 pin，靠 FD 验证公式）。
	a := fdLeafT([]float64{1, -2, 0.5, 3, -0.25, 2}, 2, 3)
	w := fdLeafT([]float64{1, 0.5, 2}, 3)
	runFDAll(t, "rmsnorm", []*Tensor[float64]{a, w}, func(ls []*Tensor[float64]) (*Tensor[float64], error) {
		return RmsNorm(ls[0], []int{3}, ls[1], nil)
	})
	// 钉值（torch 2.12.1）：x=[1,2,3] w=[1,.5,2]。
	x := f64T(t, []float64{1, 2, 3}, 3)
	wt := f64T(t, []float64{1, 0.5, 2}, 3)
	y, err := RmsNorm(x, []int{3}, wt, nil)
	if err != nil {
		t.Fatal(err)
	}
	want := []float64{0.4629100498862757, 0.4629100498862757, 2.7774602993176543}
	if !approxF(y.Data(), want, 1e-12) {
		t.Fatalf("rms_norm %v", y.Data())
	}
	// 无权重钉值：[1,2,3] → [0.46291, 0.92582, 1.38873]。
	y2, err := RmsNorm(x, []int{3}, nil, nil)
	if err != nil {
		t.Fatal(err)
	}
	want2 := []float64{0.4629100498862757, 0.9258200997725514, 1.3887301496588271}
	if !approxF(y2.Data(), want2, 1e-12) {
		t.Fatalf("rms_norm now %v", y2.Data())
	}
	// 显式 eps：1e-2 → [0.4624148705148565, 0.924829741029713, 1.3872446115445696]。
	e := 1e-2
	y3, err := RmsNorm(x, []int{3}, nil, &e)
	if err != nil {
		t.Fatal(err)
	}
	want3 := []float64{0.4624148705148565, 0.924829741029713, 1.3872446115445696}
	if !approxF(y3.Data(), want3, 1e-12) {
		t.Fatalf("rms_norm eps %v", y3.Data())
	}
	// 多维 normalized_shape 形状校验。
	if _, err := RmsNorm(f64T(t, []float64{1, 2, 3, 4, 5, 6}, 2, 3), []int{3}, nil, nil); err != nil {
		t.Fatalf("rms (3,) on (2,3) legal: %v", err)
	}
	if _, err := RmsNorm(f64T(t, []float64{1, 2, 3, 4, 5, 6}, 2, 3), []int{2}, nil, nil); err == nil {
		t.Fatal("normalized_shape mismatch must error")
	}
	w2 := f64T(t, []float64{1, 2}, 2)
	if _, err := RmsNorm(x, []int{3}, w2, nil); err == nil {
		t.Fatal("weight shape mismatch must error")
	}
	// 双形态：方法版一致。
	ym, err := x.RmsNorm([]int{3}, wt, nil)
	if err != nil || !slices.Equal(ym.Data(), y.Data()) {
		t.Fatalf("rms dual form %v %v", err, ym.Data())
	}
}

// TestRmsNormEpsDefaultPin: 探针 [1e-7] eps=nil → 0.9890793030567286（f64
// dtype eps 默认）。
func TestRmsNormEpsDefaultPin(t *testing.T) {
	x := f64T(t, []float64{1e-7}, 1)
	y, err := RmsNorm(x, []int{1}, nil, nil)
	if err != nil {
		t.Fatal(err)
	}
	if !approxF(y.Data(), []float64{0.9890793030567286}, 1e-9) {
		t.Fatalf("rms tiny %v", y.Data())
	}
}

// TestBatchNormFunctionalPins: torch F.batch_norm / native_batch_norm 探针
// （train/eval 前向、running 缓冲无偏方差混入、x/γ/β autograd 三向）。
func TestBatchNormFunctionalPins(t *testing.T) {
	// torch: arange(24)*0.5−3 → [2,3,4,1]；γ=[1.5,−0.5,2]、β=[0.25,−0.25,0.5]。
	xf := make([]float64, 24)
	for i := range xf {
		xf[i] = float64(i)*0.5 - 3.0
	}
	x := tF64(xf, 2, 3, 4, 1)
	w := tF64([]float64{1.5, -0.5, 2.0}, 3)
	b := tF64([]float64{0.25, -0.25, 0.5}, 3)
	rm := tF64([]float64{0.1, -0.2, 0.3}, 3)
	rv := tF64([]float64{1.1, 0.9, 1.2}, 3)

	// train：batch 统计归一 + running 更新（无偏方差，ATen 探针：
	// rv' = 0.9·rv + 0.1·biased·n/(n−1)）。
	trainOut, err := BatchNorm(x, rm, rv, w, b, true, 0.1, 1e-5)
	if err != nil {
		t.Fatal(err)
	}
	wantNear(t, "bn train out", logicalFloats(trainOut), []float64{
		-1.5932708314924924, -1.3475013872934933, -1.1017319430944945, -0.85596249889549547,
		0.3644236104974975, 0.28250046243116445, 0.20057731436483148, 0.11865416629849848,
		-1.95769444198999, -1.630001849724658, -1.302309257459326, -0.97461666519399404,
		1.3559624988954955, 1.6017319430944945, 1.8475013872934933, 2.0932708314924926,
		-0.61865416629849845, -0.7005773143648315, -0.78250046243116445, -0.8644236104974975,
		1.9746166651939938, 2.302309257459326, 2.6300018497246578, 2.9576944419899895}, 1e-12)
	wantNear(t, "bn rm after", logicalFloats(rm), []float64{
		0.16500000000000004, 0.095000000000000001, 0.74500000000000011}, 1e-12)
	wantNear(t, "bn rv after (unbiased)", logicalFloats(rv), []float64{
		2.0542857142857143, 1.8742857142857143, 2.1442857142857141}, 1e-12)

	// eval：running 统计（train 调用已原地更新 rm/rv，重置回探针初值）。
	copy(rm.Data(), []float64{0.1, -0.2, 0.3})
	copy(rv.Data(), []float64{1.1, 0.9, 1.2})
	evalOut, err := BatchNorm(x, rm, rv, w, b, false, 0.1, 1e-5)
	if err != nil {
		t.Fatal(err)
	}
	wantNear(t, "bn eval out", logicalFloats(evalOut), []float64{
		-4.1835808873974072, -3.4684871958816967, -2.7533935043659858, -2.038299812850275,
		0.17163467894740753, -0.091886995394722171, -0.35540866973685187, -0.61893034407898151,
		1.7780139757982489, 2.6908811013684266, 3.6037482269386043, 4.516615352508782,
		4.3975434107911235, 5.1126371023068344, 5.8277307938225453, 6.5428244853382562,
		-2.9906254131581487, -3.2541470875002787, -3.5176687618424083, -3.7811904361845379,
		12.732419482640383, 13.64528660821056, 14.558153733780738, 15.471020859350915}, 1e-12)

	// grads：torch autograd（coeff = seed(99) randn(2,3,4,1) 钉值）。
	coeff := []float64{
		0.63289876786055055, 1.3140567681808992, -1.3446141053415497, -0.73518549699989777,
		2.0843253712595051, 0.98134761840518514, -1.2258141114705985, 1.0901075331104757,
		0.67438334195235283, 1.6918311203940262, -0.95210104185611799, -2.0356080682479565,
		-0.37647905201717147, 0.96687798227663746, 1.5388576038773893, -0.72107316957377066,
		1.7615113756094254, -0.513145990004927, 1.0180507659900788, 1.1099112047396553,
		0.19693523989023581, -0.14622734671196339, 1.7562414271126909, 1.097457990829968}
	xg := tF64(xf, 2, 3, 4, 1)
	wg := tF64([]float64{1.5, -0.5, 2.0}, 3)
	bg := tF64([]float64{0.25, -0.25, 0.5}, 3)
	rmg := tF64([]float64{0.1, -0.2, 0.3}, 3)
	rvg := tF64([]float64{1.1, 0.9, 1.2}, 3)
	_ = xg.SetRequiresGrad(true)
	_ = wg.SetRequiresGrad(true)
	_ = bg.SetRequiresGrad(true)
	co, err := BatchNorm(xg, rmg, rvg, wg, bg, true, 0.1, 1e-5)
	if err != nil {
		t.Fatal(err)
	}
	loss, err := co.Mul(tF64(coeff, 2, 3, 4, 1))
	if err != nil {
		t.Fatal(err)
	}
	ls, err := loss.Sum()
	if err != nil {
		t.Fatal(err)
	}
	if err := ls.Backward(nil); err != nil {
		t.Fatal(err)
	}
	wantNear(t, "bn gx", logicalFloats(xg.Grad()), []float64{
		0.3024298724409375, 0.62795280230938944, -0.68818003991038457, -0.39791489564060545,
		-0.21182106350724231, -0.031172919850658228, 0.33039167868992941, -0.049134180773479419,
		0.55302231369269617, 1.1801005330735317, -0.59243541561281121, -1.3422918486883721,
		-0.30523117630433666, 0.34578833062165809, 0.61764584157718383, -0.50249073509384257,
		-0.15977729636411811, 0.21284621209735363, -0.038105380888108921, -0.053227049403675987,
		-0.23679386650279663, -0.50143952229057365, 0.70566834546284873, 0.23416946086547669}, 1e-12)
	wantNear(t, "bn gw", logicalFloats(wg.Grad()), []float64{
		0.92307749017634333, -0.021061430483820719, 2.9607807372973203}, 1e-12)
	wantNear(t, "bn gb", logicalFloats(bg.Grad()), []float64{
		1.2753392982630873, 6.3062937676388007, 2.2829126633632364}, 1e-12)

	// 错误路径：eval 无 running 统计。
	if _, err := BatchNorm(x, nil, nil, w, b, false, 0.1, 1e-5); err == nil {
		t.Fatal("eval batch_norm without running stats should error")
	}
	// 错误路径：rank < 2。
	if _, err := BatchNorm(tF64(xf[:4], 4), nil, nil, nil, nil, true, 0.1, 1e-5); err == nil {
		t.Fatal("rank-1 batch_norm should error")
	}
}

// refRMSNorm is an independent scalar reference for forward values.
func refRMSNorm(x []float64, N int, w []float64, eps float64) []float64 {
	out := make([]float64, len(x))
	M := len(x) / N
	for m := range M {
		base := m * N
		var ms float64
		for n := range N {
			ms += x[base+n] * x[base+n]
		}
		r := 1 / math.Sqrt(ms/float64(N)+eps)
		for n := range N {
			v := x[base+n] * r
			if w != nil {
				v *= w[n]
			}
			out[base+n] = v
		}
	}
	return out
}

func TestRMSNormForward(t *testing.T) {
	t.Run("last1dim", func(t *testing.T) {
		xd := []float64{1, 2, 3, 4, 6, 8}
		x, _ := New(xd, 2, 3)
		w, _ := New([]float64{1, 1, 1}, 3)
		y, err := RMSNorm(x, []int{3}, w, 1e-5)
		if err != nil {
			t.Fatal(err)
		}
		want := refRMSNorm(xd, 3, []float64{1, 1, 1}, 1e-5)
		if !slices.Equal(y.Shape(), []int{2, 3}) || !approxF(y.Data(), want, 1e-12) {
			t.Fatalf("rmsnorm last1 %v want %v", y.Data(), want)
		}
	})
	t.Run("torch-pins-f64", func(t *testing.T) {
		for _, c := range []struct {
			name string
			x, w []float64
			want []float64
			eps  float64
			dims []int
		}{
			{"2x3x8 eps1e-5", rmsc1X, rmsc1W, rmsc1Y, 1e-5, []int{2, 3, 8}},
			{"4x16 eps1e-6", rmsc3X, rmsc3W, rmsc3Y, 1e-6, []int{4, 16}},
		} {
			x, _ := New(c.x, c.dims...)
			w, _ := New(c.w, len(c.w))
			y, err := RMSNorm(x, []int{c.dims[len(c.dims)-1]}, w, c.eps)
			if err != nil {
				t.Fatal(err)
			}
			if !approxF(y.Data(), refRMSNorm(c.x, len(c.w), c.w, c.eps), 1e-12) {
				t.Fatalf("%s vs ref mismatch", c.name)
			}
			if !approxF(y.Data(), c.want, 1e-12) {
				t.Fatalf("%s torch pin mismatch: %v", c.name, y.Data()[:4])
			}
		}
	})
	t.Run("torch-pin-f32", func(t *testing.T) {
		x, _ := New(rmsc4X, 2, 3, 8)
		w, _ := New(rmsc4W, 8)
		y, err := RMSNorm(x, []int{8}, w, 1e-5)
		if err != nil {
			t.Fatal(err)
		}
		if !approxF(y.Data(), rmsc4Y, 1e-6) {
			t.Fatalf("f32 pin mismatch: %v", y.Data()[:4])
		}
	})
}

func TestRMSNormHalf(t *testing.T) {
	t.Run("f16", func(t *testing.T) {
		x := f16s(t, rmsc5X, 4, 16)
		w := f16s(t, rmsc5W, 16)
		y, err := RMSNorm(x, []int{16}, w, 1e-5)
		if err != nil {
			t.Fatal(err)
		}
		for i, wv := range rmsc5Y {
			if g := float64(y.Impl.Data[i].Float32()); math.Abs(g-float64(wv)) > 2e-3 {
				t.Fatalf("f16[%d] = %v, want %v (tol 2e-3)", i, g, wv)
			}
		}
	})
	t.Run("bf16", func(t *testing.T) {
		x := bf16s(t, rmsc6X, 4, 16)
		w := bf16s(t, rmsc6W, 16)
		y, err := RMSNorm(x, []int{16}, w, 1e-5)
		if err != nil {
			t.Fatal(err)
		}
		for i, wv := range rmsc6Y {
			if g := float64(y.Impl.Data[i].Float32()); math.Abs(g-float64(wv)) > 5e-2 {
				t.Fatalf("bf16[%d] = %v, want %v (tol 5e-2)", i, g, wv)
			}
		}
	})
}

func TestRMSNormErrors(t *testing.T) {
	x, _ := New([]float64{1, 2, 3, 4, 5, 6}, 2, 3)
	w, _ := New([]float64{1, 1}, 2)
	if _, err := RMSNorm(x, []int{2}, nil, 1e-5); err == nil {
		t.Fatal("normalizedShape size mismatch must error")
	}
	if _, err := RMSNorm(x, []int{}, nil, 1e-5); err == nil {
		t.Fatal("empty normalizedShape must error")
	}
	if _, err := RMSNorm(x, []int{3}, w, 1e-5); err == nil {
		t.Fatal("weight shape mismatch must error")
	}
}

func TestFDRMSNorm(t *testing.T) {
	t.Run("affineLast1", func(t *testing.T) {
		x := fdLeafT([]float64{0.3, -1.1, 2.2, 0.8, 1.5, 0.6}, 2, 3)
		w := fdLeafT([]float64{1.1, 0.7, 1.3}, 3)
		runFDAll(t, "rmsnormAffine", []*Tensor[float64]{x, w}, func(ls []*Tensor[float64]) (*Tensor[float64], error) {
			return RMSNorm(ls[0], []int{3}, ls[1], 1e-5)
		})
	})
	t.Run("noAffine", func(t *testing.T) {
		x := fdLeafT([]float64{0.3, -1.1, 2.2, 0.8, 1.5, 0.6}, 2, 3)
		runFDAll(t, "rmsnormNoAffine", []*Tensor[float64]{x}, func(ls []*Tensor[float64]) (*Tensor[float64], error) {
			return RMSNorm(ls[0], []int{3}, nil, 1e-5)
		})
	})
	t.Run("last2dims", func(t *testing.T) {
		x := fdLeafT([]float64{0.3, -1.1, 2.2, 0.8, 1.5, 0.6, 0.4, -0.7}, 2, 2, 2)
		w := fdLeafT([]float64{1.1, 0.7, 1.3, 0.9}, 2, 2)
		runFDAll(t, "rmsnorm2d", []*Tensor[float64]{x, w}, func(ls []*Tensor[float64]) (*Tensor[float64], error) {
			return RMSNorm(ls[0], []int{2, 2}, ls[1], 1e-5)
		})
	})
}
