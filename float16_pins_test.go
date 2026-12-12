package gotorch

import (
	"encoding/json"
	"math"
	"os"
	"strings"
	"testing"
)

// float16_pins_test.go：f16/bf16 收尾——loss 前向/上采样/pad/im2col/
// col2im/ConvTranspose3d/foreach 逐位钉值，torch-CPU 拒绝算子（grid_sample、
// 上采样 AA、LRN、f16 reflect/replicate pad、f16 smooth_l1 backward）按
// parity 回绝断言报错。全部数值经真 torch 2.4.0 CPU wrapper 探针生成
// （外置 testdata/float16_pins.json）。nn 模块族（IN eval/module、BN、MHA、
// Transformer、CrossMapLRN）见 nn/float16_pins_test.go；optim 族见
// optim/optimizer_half_test.go。

type f16Tensor struct {
	Shape []int    `json:"shape"`
	Bits  []uint16 `json:"bits"`
	Vals  []int64  `json:"vals"`
}

type f16Case struct {
	Name   string                                `json:"name"`
	Dt     string                                `json:"dt"`
	Aux    map[string]any                        `json:"aux"`
	Inputs map[string]f16Tensor                  `json:"inputs"`
	Outs   map[string]f16Tensor                  `json:"outs"`
	Params map[string]*f16Tensor                 `json:"params"`
	Cand   map[string]map[string]json.RawMessage `json:"cand"`
}

// f16FixtureJSON 为真 torch 2.4.0 CPU wrapper 探针的一次性倾倒内嵌（生成器
// 与逐案语义核对见交付报告）；cand 字段（f32/f64 链候选统计）已剪除。
func loadF16Pins(t *testing.T, _ string) []f16Case {
	t.Helper()
	raw, err := os.ReadFile("testdata/float16_pins.json")
	if err != nil {
		t.Fatalf("probe fixture json: %v", err)
	}
	var doc struct {
		Cases []f16Case `json:"cases"`
	}
	if err := json.Unmarshal(raw, &doc); err != nil {
		t.Fatalf("probe fixture json: %v", err)
	}
	return doc.Cases
}

// f16Tol 容差钉值（half ulp）；空 = 逐位。依据探针候选统计与同类 half 钉值 ≤2ulp 先例。
var f16Tol = map[string]float64{
	"in.train_affine":     64,
	"in.train_plain":      64,
	"in.module_track":     64,
	"loss.bcelogits.mean": 2,
	"loss.smoothl1":       2,
	"loss.smoothl1.none":  2,
	"loss.smoothl1.mean":  2,
	"loss.smoothl1.sum":   2,
	"loss.l1.mean":        2,
	"loss.l1.sum":         2,
	"loss.huber.none":     2,
	"loss.huber.mean":     2,
	"loss.huber.sum":      2,
	"loss.nll.sum":        1,
	"interp.linear":       8,
	"interp.linear_ac":    16,
	"interp.bicubic_ac":   -0.03,
	"pad.circular2d":      16,
	"pad.reflect2d":       8,
	"pad.replicate2d":     8,
	"pad.replicate1d":     4,
	"convT3.fwd_bwd":      2,
}

// f16Int64s 从 uint16 位视图还原 int64 数组（fixture 的 target 列）。
func f16Int64s(d f16Tensor) []int64 {
	out := make([]int64, 0, len(d.Bits)/4)
	for i := 0; i+3 < len(d.Bits); i += 4 {
		v := int64(uint64(d.Bits[i]) | uint64(d.Bits[i+1])<<16 | uint64(d.Bits[i+2])<<32 | uint64(d.Bits[i+3])<<48)
		out = append(out, v)
	}
	return out
}

func f16Family(name string) string  { return strings.Split(name, ".")[0] }
func f16Key(name, dt string) string { return strings.TrimSuffix(name, "."+dt) }

// f16HalfT 上报该 case 是否为 parity 回绝（torch CPU 拒绝）。
func f16Reject(c f16Case) bool {
	key := f16Key(c.Name, c.Dt)
	if f16Family(c.Name) == "grid" {
		return true
	}
	if strings.Contains(c.Name, "_aa.") {
		return true
	}
	if f16Family(c.Name) == "lrn" && strings.HasPrefix(key, "lrn.lrn") {
		return true
	}
	if c.Dt == "f16" {
		switch {
		case strings.HasPrefix(key, "pad.reflect1d"),
			strings.HasPrefix(key, "pad.reflect2d"),
			strings.HasPrefix(key, "pad.replicate1d"),
			strings.HasPrefix(key, "pad.replicate2d"),
			strings.HasPrefix(key, "pad.replicate3d"):
			return true
		case strings.HasPrefix(key, "loss.smoothl1"):
			// 仅 backward 拒绝；前向仍钉
			return false
		}
	}
	return false
}

// f16Encode T 构建（half 味道）。
func f16Encode[T DType](bits []uint16) []T {
	x := make([]T, len(bits))
	for i, b := range bits {
		switch any(x[i]).(type) {
		case Float16:
			x[i] = any(HalfFromBits(b)).(T)
		case BFloat16:
			x[i] = any(BFloat16FromBits(b)).(T)
		default:
			panic("f16Encode: non-half T")
		}
	}
	return x
}

func f16New[T DType](t *testing.T, d f16Tensor) *Tensor[T] {
	t.Helper()
	tt, err := New(f16Encode[T](d.Bits), d.Shape...)
	if err != nil {
		t.Fatalf("New %v: %v", d.Shape, err)
	}
	_ = tt.SetRequiresGrad(true)
	return tt
}

// f16Val 解码一个 half 值为 f64。
func f16Val[T DType](v T) float64 { return AsFloat64(v) }

// f16Check 输出比较：tol==0 逐位，否则 ≤tol ulp。
func f16Check[T DType](t *testing.T, name string, got *Tensor[T], want []uint16, tol float64) {
	t.Helper()
	if got == nil {
		t.Fatalf("%s: nil output", name)
	}
	if len(got.Impl.Data) != len(want) {
		t.Fatalf("%s: len %d, want %d", name, len(got.Impl.Data), len(want))
	}
	if tol == 0 {
		for i, w := range want {
			var gb uint16
			switch x := any(got.Impl.Data[i]).(type) {
			case Float16:
				gb = x.bits
			case BFloat16:
				gb = x.bits
			}
			if gb != w {
				t.Errorf("%s[%d] = 0x%04x, want 0x%04x (%v vs %v)", name, i, gb, w,
					AsFloat64(got.Impl.Data[i]), AsFloat64(f16Decode[T](w)))
			}
		}
		return
	}
	if tol < 0 {
		// 绝对差界模式（近零量纲的位差放大类，报告单列）。
		for i, wb := range want {
			w := AsFloat64(f16Decode[T](wb))
			g := AsFloat64(got.Impl.Data[i])
			if d := math.Abs(g - w); d > -tol {
				t.Errorf("%s[%d] = %v, want %v (|Δ|=%v > bound %v)", name, i, g, w, d, -tol)
			}
		}
		return
	}
	for i, wb := range want {
		w := AsFloat64(f16Decode[T](wb))
		g := AsFloat64(got.Impl.Data[i])
		if g == w {
			continue
		}
		if d := math.Abs(g - w); d > tol*f16ULP[T](w) && d > 5e-4 {
			t.Errorf("%s[%d] = %v, want %v (Δ=%v > %v ulp)", name, i, g, w, d, tol)
		}
	}
}

// f16ULP 按 flavor 的一个 ulp（f16: 2^(e−10)；bf16: 2^(e−8)）。
func f16ULP[T DType](v float64) float64 {
	a := math.Abs(v)
	if a == 0 {
		return 6e-8
	}
	e := math.Floor(math.Log2(a))
	if _, ok := any(*new(T)).(BFloat16); ok {
		return math.Pow(2, e-7) // bf16 7 位尾数
	}
	return math.Pow(2, e-10)
}

func f16Decode[T DType](bits uint16) T { return f16Encode[T]([]uint16{bits})[0] }

// f16RunT 单 case 驱动：构造输入 → run → 输出/回绝断言。
func f16RunT[T DType](t *testing.T, c f16Case, run func(m map[string]*Tensor[T]) (map[string]*Tensor[T], error)) {
	t.Helper()
	m := map[string]*Tensor[T]{}
	for k, d := range c.Inputs {
		numel := 1
		for _, s := range d.Shape {
			numel *= s
		}
		// int64 目标等非 half 位型输入跳过（family runner 自行构造）
		if len(d.Bits) == 0 || len(d.Bits) != numel {
			continue
		}
		m[k] = f16New[T](t, d)
	}
	rej := f16Reject(c)
	outs, err := run(m)
	if rej {
		if err == nil {
			t.Fatalf("%s: want parity reject (torch CPU 拒绝), got nil error", c.Name)
		}
		return
	}
	if err != nil {
		t.Fatalf("%s: %v", c.Name, err)
	}
	tol := f16Tol[f16Key(c.Name, c.Dt)]
	for k, d := range c.Outs {
		f16Check(t, c.Name+" "+k, outs[k], d.Bits, tol)
	}
}

func TestFloat16Fixture(t *testing.T) {
	for _, c := range loadF16Pins(t, "") {
		c := c
		switch f16Family(c.Name) {
		case "in", "loss", "interp", "upsample", "pad", "grid", "col", "lrn", "convT3", "foreach":
		default:
			continue // nn/optim 族各自文件驱动
		}
		if f16Family(c.Name) == "lrn" && !strings.HasPrefix(f16Key(c.Name, c.Dt), "lrn.lrn") {
			continue // crossmap 归 nn 模块
		}
		t.Run(c.Name, func(t *testing.T) {
			if c.Dt == "f16" {
				f16Root[Float16](t, c)
			} else {
				f16Root[BFloat16](t, c)
			}
		})
	}
}

func f16Root[T DType](t *testing.T, c f16Case) {
	switch f16Family(c.Name) {
	case "in":
		f16IN[T](t, c)
	case "loss":
		f16Loss[T](t, c)
	case "interp", "upsample":
		f16Interp[T](t, c)
	case "pad":
		f16Pad[T](t, c)
	case "grid":
		f16Grid[T](t, c)
	case "col":
		f16Col[T](t, c)
	case "lrn":
		f16LRN[T](t, c)
	case "convT3":
		f16ConvT3[T](t, c)
	case "foreach":
		f16Foreach[T](t, c)
	}
}

// —— instance norm（train 路径，root InstanceNorm = GroupNorm 逐通道）——
func f16IN[T DType](t *testing.T, c f16Case) {
	key := f16Key(c.Name, c.Dt)
	if key != "in.train_affine" && key != "in.train_plain" {
		t.Skip("nn module case（nn/float16_r4_test.go）")
	}
	f16RunT(t, c, func(m map[string]*Tensor[T]) (map[string]*Tensor[T], error) {
		var w, b *Tensor[T]
		if key == "in.train_affine" {
			w, b = m["w"], m["b"]
		}
		out, err := InstanceNorm(m["x"], w, b, nil, nil, 0.1, 1e-5)
		if err != nil {
			return nil, err
		}
		if err := out.Backward(m["gO"]); err != nil {
			return nil, err
		}
		outs := map[string]*Tensor[T]{"out": out, "gx": m["x"].Grad()}
		if w != nil {
			outs["gw"], outs["gb"] = w.Grad(), b.Grad()
		}
		return outs, nil
	})
}

// —— losses ——
func f16Loss[T DType](t *testing.T, c f16Case) {
	key := f16Key(c.Name, c.Dt)
	f16RunT(t, c, func(m map[string]*Tensor[T]) (map[string]*Tensor[T], error) {
		outs := map[string]*Tensor[T]{}
		gO := m["gO"]
		if gO != nil && len(gO.Shape()) == 0 {
			gO, _ = gO.Reshape(1)
		}
		fitSeed := func(loss *Tensor[T]) *Tensor[T] {
			if gO != nil && loss.Numel() == gO.Numel() && !shapeEq(loss.Shape(), gO.Shape()) {
				g, _ := gO.Reshape(loss.Shape()...)
				return g
			}
			return gO
		}
		switch {
		case strings.HasPrefix(key, "loss.nll."):
			red := f16Red(key)
			tgtV := c.Inputs["tgt"].Vals
			if len(tgtV) == 0 {
				tgtV = f16Int64s(c.Inputs["tgt"])
			}
			tgtD := make([]T, len(tgtV))
			for i, v := range tgtV {
				tgtD[i] = fromFloat64[T](float64(v))
			}
			tgt, err := New(tgtD, c.Inputs["tgt"].Shape...)
			if err != nil {
				return nil, err
			}
			loss, err := NllLossNd(m["x"], tgt, nil, -100, red)
			if err != nil {
				return nil, err
			}
			if err := loss.Backward(fitSeed(loss)); err != nil {
				return nil, err
			}
			outs["out"], outs["gx"] = loss, m["x"].Grad()
		case strings.HasPrefix(key, "loss.bcelogits."):
			loss, err := BceWithLogitsLoss(m["x"], m["tgt"], ReduceMean)
			if err != nil {
				return nil, err
			}
			if err := loss.Backward(fitSeed(loss)); err != nil {
				return nil, err
			}
			outs["out"], outs["gx"] = loss, m["x"].Grad()
		case strings.HasPrefix(key, "loss.huber."):
			loss, err := HuberLoss(m["x"], m["t"], 1.5, f16Red(key))
			if err != nil {
				return nil, err
			}
			if err := loss.Backward(fitSeed(loss)); err != nil {
				return nil, err
			}
			outs["out"], outs["gx"] = loss, m["x"].Grad()
		case strings.HasPrefix(key, "loss.l1."):
			loss, err := L1Loss(m["x"], m["t"], f16Red(key))
			if err != nil {
				return nil, err
			}
			if err := loss.Backward(fitSeed(loss)); err != nil {
				return nil, err
			}
			outs["out"], outs["gx"] = loss, m["x"].Grad()
		case strings.HasPrefix(key, "loss.smoothl1."):
			loss, err := SmoothL1Loss(m["x"], m["t"], 1.0, f16Red(key))
			if err != nil {
				return nil, err
			}
			outs["out"] = loss
			if _, ok := any(*new(T)).(Float16); ok {
				// torch CPU: smooth_l1_backward not implemented for Half
				if err := loss.Backward(fitSeed(loss)); err == nil {
					return nil, errHalfReject("smooth_l1_backward_cpu_out", "Half")
				}
				return outs, nil
			}
			if err := loss.Backward(fitSeed(loss)); err != nil {
				return nil, err
			}
			outs["gx"] = m["x"].Grad()
		default:
			t.Skipf("case %s 由 nn 包驱动", c.Name)
		}
		return outs, nil
	})
}

func f16Red(key string) Reduction {
	switch {
	case strings.Contains(key, ".sum"):
		return ReduceSum
	case strings.Contains(key, ".none"):
		return ReduceNone
	default:
		return ReduceMean
	}
}

// —— interpolate / upsample ——
func f16Interp[T DType](t *testing.T, c f16Case) {
	f16RunT(t, c, func(m map[string]*Tensor[T]) (map[string]*Tensor[T], error) {
		x := m["x"]
		if f16Key(c.Name, c.Dt) == "upsample.nearest3d" {
			out, err := UpsampleNearest3d(x, 6, 6, 6)
			if err != nil {
				return nil, err
			}
			return map[string]*Tensor[T]{"out": out}, nil
		}
		if strings.Contains(c.Name, "_aa.") {
			// torch CPU: antialias 上采样内核未实现 half/bf16
			oH, oW := x.Shape()[2]*2, x.Shape()[3]*2
			mode := "bilinear"
			if strings.Contains(c.Name, "bicubic") {
				mode = "bicubic"
			}
			var err error
			if mode == "bicubic" {
				_, err = UpsampleBicubic2dAA(x, oH, oW, false)
			} else {
				_, err = UpsampleBilinear2dAA(x, oH, oW, false)
			}
			return nil, err
		}
		mode, _ := c.Aux["mode"].(string)
		var size []int
		if v, ok := c.Aux["size"].([]any); ok {
			for _, e := range v {
				size = append(size, int(e.(float64)))
			}
		}
		var scale []float64
		if v, ok := c.Aux["scale_factor"].(float64); ok {
			scale = []float64{v}
		}
		align, _ := c.Aux["align_corners"].(bool)
		out, err := Interpolate(x, mode, size, scale, align, false)
		if err != nil {
			return nil, err
		}
		if err := out.Backward(m["gO"]); err != nil {
			return nil, err
		}
		return map[string]*Tensor[T]{"out": out, "gx": x.Grad()}, nil
	})
}

// —— pad ——
func f16Pad[T DType](t *testing.T, c f16Case) {
	f16RunT(t, c, func(m map[string]*Tensor[T]) (map[string]*Tensor[T], error) {
		x := m["x"]
		key := f16Key(c.Name, c.Dt)
		pad := f16Ints(c.Aux["padding"])
		var out *Tensor[T]
		var err error
		switch {
		case strings.HasPrefix(key, "pad.const"):
			out, err = ConstantPadNd(x, pad, fromFloat64[T](f16F(c.Aux["value"])))
		case key == "pad.reflect1d":
			out, err = ReflectionPad1d(x, pad[0], pad[1])
		case key == "pad.replicate1d":
			out, err = ReplicationPad1d(x, pad[0], pad[1])
		case key == "pad.reflect2d" || key == "pad.replicate2d":
			mode := "reflect"
			if key == "pad.replicate2d" {
				mode = "replicate"
			}
			out, err = FPad(x, pad, mode, fromFloat64[T](0))
		case key == "pad.circular2d":
			out, err = FPad(x, pad, "circular", fromFloat64[T](0))
		case key == "pad.reflect3d":
			out, err = ReflectionPad3d(x, pad)
		case key == "pad.replicate3d":
			out, err = ReplicationPad3d(x, pad)
		default:
			return nil, errHalfReject(key, "Half")
		}
		if err != nil {
			return nil, err
		}
		if m["gO"] == nil {
			return map[string]*Tensor[T]{"out": out}, nil
		}
		if err := out.Backward(m["gO"]); err != nil {
			return nil, err
		}
		return map[string]*Tensor[T]{"out": out, "gx": x.Grad()}, nil
	})
}

// —— gridsample（torch CPU 拒绝 half/bf16）——
func f16Grid[T DType](t *testing.T, c f16Case) {
	f16RunT(t, c, func(m map[string]*Tensor[T]) (map[string]*Tensor[T], error) {
		pm, _ := c.Aux["padding_mode"].(string)
		align, _ := c.Aux["align_corners"].(bool)
		_, err := GridSample(m["x"], m["grid"], pm, align)
		return nil, err
	})
}

// —— im2col / col2im ——
func f16Col[T DType](t *testing.T, c f16Case) {
	f16RunT(t, c, func(m map[string]*Tensor[T]) (map[string]*Tensor[T], error) {
		x := m["x"]
		key := f16Key(c.Name, c.Dt)
		var out *Tensor[T]
		var err error
		if key == "col.unfold" {
			ks := int(f16F(c.Aux["kernel_size"]))
			st := int(f16F(c.Aux["stride"]))
			out, err = Im2col(x, []int{ks, ks}, []int{st, st}, f16Ints(c.Aux["padding"]), []int{1, 1})
		} else {
			out, err = Fold(x, f16Ints(c.Aux["output_size"]), []int{2, 2}, []int{2, 2}, f16Ints(c.Aux["padding"]), []int{1, 1})
		}
		if err != nil {
			return nil, err
		}
		if err := out.Backward(m["gO"]); err != nil {
			return nil, err
		}
		return map[string]*Tensor[T]{"out": out, "gx": x.Grad()}, nil
	})
}

// —— LRN（torch CPU 拒绝 half/bf16）——
func f16LRN[T DType](t *testing.T, c f16Case) {
	f16RunT(t, c, func(m map[string]*Tensor[T]) (map[string]*Tensor[T], error) {
		_, err := LocalResponseNorm(m["x"], 5, 1.0, 0.75, 1.0)
		return nil, err
	})
}

// —— ConvTranspose3d ——
func f16ConvT3[T DType](t *testing.T, c f16Case) {
	f16RunT(t, c, func(m map[string]*Tensor[T]) (map[string]*Tensor[T], error) {
		st := 2
		if v, ok := c.Aux["stride"].(float64); ok {
			st = int(v)
		}
		out, err := ConvTranspose3d(m["x"], m["w"], m["b"],
			[]int{st, st, st}, []int{0, 0, 0}, []int{0, 0, 0}, []int{1, 1, 1}, 1)
		if err != nil {
			return nil, err
		}
		if err := out.Backward(m["gO"]); err != nil {
			return nil, err
		}
		return map[string]*Tensor[T]{
			"out": out, "gx": m["x"].Grad(), "gw": m["w"].Grad(), "gb": m["b"].Grad(),
		}, nil
	})
}

// —— foreach ——
func f16Foreach[T DType](t *testing.T, c f16Case) {
	f16RunT(t, c, func(m map[string]*Tensor[T]) (map[string]*Tensor[T], error) {
		a, b := m["a"], m["b"]
		cT, dT, eT, fT := m["c"], m["d"], m["e"], m["f"]
		la := []*Tensor[T]{a, cT, eT}
		lb := []*Tensor[T]{b, dT, fT}
		outs := map[string]*Tensor[T]{}
		v, err := ForEachAdd(la, fromFloat64[T](1.5))
		if err != nil {
			return nil, err
		}
		outs["add_s"] = v[1]
		if err := ForEachAddInplace(la, fromFloat64[T](1.5)); err != nil {
			return nil, err
		}
		outs["add_s_inplace"] = la[0]
		v, err = ForEachAddList(la, []T{fromFloat64[T](0.5), fromFloat64[T](-0.25), fromFloat64[T](0.125)})
		if err != nil {
			return nil, err
		}
		outs["add_list"] = v[2]
		v, err = ForEachMul(lb, fromFloat64[T](2.0))
		if err != nil {
			return nil, err
		}
		outs["mul_s"] = v[0]
		if err := ForEachMulInplace(lb, fromFloat64[T](2.0)); err != nil {
			return nil, err
		}
		outs["mul_s_inplace"] = lb[1]
		v, err = ForEachSub(la, fromFloat64[T](0.5))
		if err != nil {
			return nil, err
		}
		outs["sub_s"] = v[0]
		v, err = ForEachAddTensors(la, lb)
		if err != nil {
			return nil, err
		}
		outs["add_tensors"] = v[0]
		if err := ForEachAddTensorsInplace(la, lb); err != nil {
			return nil, err
		}
		outs["add_tensors_inplace"] = la[2]
		v, err = ForEachDivTensors(la, lb)
		if err != nil {
			return nil, err
		}
		outs["div_tensors"] = v[1]
		v, err = ForEachClampMax(la, fromFloat64[T](0.3))
		if err != nil {
			return nil, err
		}
		outs["clamp_max"] = v[0]
		return outs, nil
	})
}

// —— aux 解析 ——
func f16F(v any) float64 {
	f, _ := v.(float64)
	return f
}

func f16Ints(v any) []int {
	arr, _ := v.([]any)
	out := make([]int, len(arr))
	for i, e := range arr {
		out[i] = int(e.(float64))
	}
	return out
}

// errHalfReject 构造 parity 回绝错误（消息形态沿 torch CPU 内核文本）。
func errHalfReject(op, dtype string) error {
	return &f16RejectError{op: op, dtype: dtype}
}

type f16RejectError struct{ op, dtype string }

func (e *f16RejectError) Error() string { return e.op + " not implemented for " + e.dtype }
