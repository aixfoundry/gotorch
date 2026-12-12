package gotorch

import (
	"errors"
	"math"
	"strings"
	"testing"
)

// 前向 AD（JVP）验收：torch.func.jvp 真探针钉值（autograd_jvp_pins_test.go，
// torch 2.12.1，f64/f32/f16 三列）、HVP 两条实现路径交叉验证（jvp-of-grad
// vs createGraph 双反向）、嵌套 jvp、错误路径、切线可微性、模式卫生。

// jvpFrom builds a tensor from float64 source values (uniform across dtypes;
// half flavors RNE via fromFloat64, matching the probe's dtype construction).
func jvpFrom[T DType](vals []float64, sizes ...int) *Tensor[T] {
	data := make([]T, len(vals))
	for i, x := range vals {
		data[i] = fromFloat64[T](x)
	}
	tt, err := tensorFrom(data, sizes)
	if err != nil {
		panic(err)
	}
	return tt
}

func jvpMust[T DType](tt *Tensor[T], err error) *Tensor[T] {
	if err != nil {
		panic(err)
	}
	return tt
}

// flatFloats flattens t in logical order.
func flatFloats[T DType](t *Tensor[T]) []float64 {
	out := make([]float64, 0, t.Impl.Numel)
	for v := range t.IterSeq() {
		out = append(out, asFloat64(v))
	}
	return out
}

// 探针输入表（与 pins 生成脚本逐值一致）。
var (
	jvpU    = []float64{0.3, -1.2, 2.0, -0.5}
	jvpV    = []float64{1.5, 0.7, -0.3, 2.2}
	jvpP1   = []float64{0.8, 1.6, 0.4, 2.4}
	jvpA    = []float64{0.4, -0.9, 1.7, -2.1, 0.6, -0.2}
	jvpB    = []float64{1.1, -0.4, 0.8, 2.3, -1.6, 0.5}
	jvpM    = []float64{0.9, -1.3, 0.2, 1.8}
	jvpT3   = []float64{0.5, -1.1, 2.2, 0.3, -0.7, 1.9, 0.4, -2.3}
	jvpTU   = []float64{0.6, -1.4, 0.9, -0.2}
	jvpTV   = []float64{-0.8, 1.1, 0.5, -1.9}
	jvpTP   = []float64{0.5, -1.1, 0.7, 1.3}
	jvpTA   = []float64{0.3, -0.7, 1.2, -1.5, 0.4, 0.9}
	jvpTB   = []float64{0.6, 1.3, -0.9, 0.2, 1.7, -0.5}
	jvpTM   = []float64{1.2, -0.3, 0.8, -1.1}
	jvpTT3  = []float64{0.4, -1.2, 0.9, 0.1, 1.5, -0.6, 0.3, 1.1}
	jvpU3   = jvpU[:3]
	jvpTU3  = jvpTU[:3]
	jvpTV3  = []float64{0.7, -0.4, 1.9}
	jvpTAv  = []float64{0.5, -1.3}
	jvpOnes = []float64{1, 1, 1, 1}
	// R-next 扩展输入（与 /tmp/opencode/jvp_pins_ext.py 逐值一致）。
	jvpS4 = []float64{0.3, -0.6, 0.8, -0.2}               // asin/acos 定义域
	jvpC4 = []float64{0.4, -1.1, 2.3, -0.7}               // cbrt 变号
	jvpN4 = []float64{0.3, nanF64(), infF64(), -infF64()} // nan_to_num
	jvpX2 = []float64{0.5, 1.2, -0.7, 2.0, -1.1, 0.4}
	jtX2  = []float64{0.2, 0.2, 0.2, -0.1, -0.1, -0.1}
	jvpW3 = []float64{0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9,
		-0.1, -0.2, -0.3, -0.4, -0.5, -0.6, -0.7, -0.8, -0.9}
	jvpBB  = []float64{0.5, -0.5}
	jtBB   = []float64{0.3, -0.7}
	jvpMT  = []float64{0.9, -1.3, 0.9, 0.2} // amax 平局输入
	jvpMT2 = []float64{0.9, 0.9, 2.0, -0.5} // maximum 平局 a
	jvpVT  = []float64{0.9, 0.7, -0.3, 2.2} // maximum 平局 b
	jvpPZ  = []float64{0.8, 0.0, 0.4, 2.4}  // prod 零元素
	// R-next 大宗扩展输入（与 /tmp/opencode/jvp_pins_r3*.py 逐值一致）。
	jvpPowB  = []float64{1.3, -0.5, 2.0, 0.7}
	jvpTPowB = []float64{0.2, 0.4, -0.3, 0.1}
	jvpLW    = []float64{0.5, 0.25, 0.75, 0.4}
	jvpTLW   = []float64{0.1, -0.2, 0.3, -0.1}
	jvpXY    = []float64{1.5, 0.7, 2.5, 1.1}
	jvpTXY   = []float64{0.3, -0.6, 0.8, -0.2}
	jvpX1Y   = []float64{0.5, 0.7, -0.3, 1.2}
	jvpTX1Y  = []float64{0.4, -0.2, 0.6, -0.1}
	jvpTINP  = []float64{0.4, -0.4, 0.2, 0.6} // addcmul/addcdiv input 切线
	jvpFMA   = []float64{3.5, -2.5, 1.2, -0.7}
	jvpTFA   = []float64{0.3, -0.6, 0.8, -0.2}
	jvpFMB   = []float64{1.5, 1.1, 0.8, 2.0}
	jvpTFB   = []float64{0.5, -0.5, 0.3, 0.1}
	jvpEW    = []float64{0.1, 0.2, 0.3, 0.4, -0.1, 0.5, 0.6, 0.7, -0.2, 0.8, 0.9, 0.3}
	jvpTEW   = []float64{0.01, -0.02, 0.03, 0.04, 0.05, -0.06, 0.07, 0.08, 0.09, -0.1, 0.11, 0.12}
	jvpEIDX  = []int64{2, 1, 0, 2}
	jvpIIDX  = []int64{0, 2, 0}
	jvpIFIDX = []int64{1}
	jvpSRC9  = []float64{0.1, -0.2, 0.3, 0.4, 0.5, -0.6, 0.7, -0.8, 0.9}
	jvpTSRC9 = []float64{0.05, 0.05, -0.05, -0.05, 0.1, 0.1, -0.1, 0.02, 0.02}
	jvpSAIDX = []int64{1, 0, 1}
	// JVP 第三批小件输入（与 /tmp/opencode/jvp_s3_*.py 逐值一致）。
	jvpNanX   = []float64{1, nanF64(), 2, nanF64()}        // maximum/minimum NaN 对
	jvpNanY   = []float64{3, 5, nanF64(), nanF64()}        // maximum/minimum NaN 对
	jvpZLane  = []float64{0.4, 0.0, 1.7, -2.1, 0.6, -0.2}  // cumprod 含零道
	jvpZL2    = []float64{0.0, 0.0, 1.7}                   // cumprod 双零道
	jvpKLX    = []float64{-0.2, 0.7, -1.1, 0.4}            // kl_div input
	jvpKLY    = []float64{0.9, -0.6, 0.3, 1.2}             // kl_div target
	jvpKLTX   = []float64{0.5, -0.3, 0.8, -1.0}            // kl_div input 切线
	jvpMRT    = []float64{1, -1, 1, -1}                    // margin ranking target
	jvpCT     = []float64{1, -1}                           // cosine embedding target
	jvpNEG6   = []float64{0.2, 1.5, -0.3, -0.7, 0.8, 1.1}  // triplet negative
	jvpTNEG6  = []float64{-0.4, 0.5, 1.1, 0.9, -1.2, 0.3}  // triplet negative 切线
	jvpC01    = []float64{0.3, 0.7, 0.45, 0.9}             // ndtri (0,1) 定义域
	jvpTX23   = []float64{0.1, -0.2, 0.3, -0.4, 0.5, -0.6} // 2x3 通用切线
	jvpGIDX   = []int64{0, 2, 1, 0}                        // gather 2x2
	jvpMF     = []bool{true, false, true, false, true, false}
	jvpMODEX  = []float64{0.5, 0.9, 0.5, -1.1}
	jvpTMODEX = []float64{1.0, 2.0, 3.0, 4.0}
	jvpFIN    = func() []float64 {
		v := make([]float64, 32)
		for i := range v {
			v[i] = float64(i + 1)
		}
		return v
	}()
	jvpTFIN = func() []float64 {
		v := make([]float64, 32)
		for i := range v {
			v[i] = 0.1 * float64(i+1)
		}
		return v
	}()
	jvpP16 = []float64{0.1, 0.4, 0.7, 1.0, 0.2, 0.5, 0.8, 1.1, 0.3, 0.6, 0.9, 1.2, 1.3, 1.4, 1.5, 1.6}
	// conv/pad 家族输入（与 /tmp/opencode/probe_conv_jvp2.py 逐值一致）。
	jvpC1X = []float64{ // X1 n=12
		0.1, 0.4, 0.7, 1.0, 0.2, 0.5, 0.8, 1.1,
		0.3, 0.6, 0.9, 1.2,
	}
	jvpC1W = []float64{ // W1 n=18
		0.1, -0.2, 0.3, 0.4, -0.5, 0.6, -0.7, 0.8,
		0.9, -0.1, 0.2, -0.3, 0.4, -0.5, 0.6, 0.7,
		-0.8, 0.9,
	}
	jvpC1TX = []float64{ // TX1 n=12
		0.3, -0.6, 0.8, -0.2, 0.5, -1.1, 0.7, 1.3,
		-0.4, 0.2, 0.9, -0.8,
	}
	jvpC1TW = []float64{ // TW1 n=18
		0.2, 0.4, -0.3, 0.1, -0.5, 0.6, 0.1, -0.2,
		0.3, -0.4, 0.5, -0.6, 0.7, 0.2, -0.1, 0.3,
		0.4, -0.2,
	}
	jvpC1B = []float64{ // B1 n=3
		0.1, -0.2, 0.3,
	}
	jvpC1TB = []float64{ // TB1 n=3
		0.3, -0.7, 0.5,
	}
	jvpC1GX = []float64{ // XG1 n=24
		0.1, 0.4, 0.7, 1.0, 0.2, 0.5, 0.8, 1.1,
		0.3, 0.6, 0.9, 1.2, 1.3, 1.4, 1.5, 1.6,
		-0.1, -0.4, -0.7, -1.0, -0.2, -0.5, -0.8, -1.1,
	}
	jvpC1GW = []float64{ // WG1 n=24
		0.1, -0.2, 0.3, 0.4, -0.5, 0.6, -0.7, 0.8,
		0.9, -0.1, 0.2, -0.3, 0.4, -0.5, 0.6, 0.7,
		-0.8, 0.9, -0.4, 0.5, -0.6, 0.1, -0.2, 0.3,
	}
	jvpC1GTX = []float64{ // TXG1 n=24
		0.3, -0.6, 0.8, -0.2, 0.5, -1.1, 0.7, 1.3,
		-0.4, 0.2, 0.9, -0.8, 1.1, -0.3, 0.2, -0.7,
		0.6, 0.1, -0.9, 0.4, -0.2, 0.8, -0.5, 0.3,
	}
	jvpC1GTW = []float64{ // TWG1 n=24
		0.2, 0.4, -0.3, 0.1, -0.5, 0.6, 0.1, -0.2,
		0.3, -0.4, 0.5, -0.6, 0.7, 0.2, -0.1, 0.3,
		0.4, -0.2, -0.3, 0.5, 0.1, -0.4, 0.2, 0.3,
	}
	jvpC2X = []float64{ // X2 n=40
		0.1, 0.4, 0.7, 1.0, 0.2, 0.5, 0.8, 1.1,
		0.3, 0.6, 0.9, 1.2, 1.3, 1.4, 1.5, 1.6,
		-0.1, -0.4, -0.7, -1.0, -0.2, -0.5, -0.8, -1.1,
		0.2, -0.3, 0.4, -0.5, 0.6, -0.7, 0.8, -0.9,
		0.9, -0.8, 0.7, -0.6, 0.5, -0.4, 0.3, -0.2,
	}
	jvpC2W = []float64{ // W2 n=54
		0.1, -0.2, 0.3, 0.4, -0.5, 0.6, -0.7, 0.8,
		0.9, -0.1, 0.2, -0.3, 0.4, -0.5, 0.6, 0.7,
		-0.8, 0.9, 0.2, 0.1, -0.3, -0.4, 0.5, -0.6,
		0.7, 0.8, -0.9, -0.2, 0.3, 0.4, -0.5, 0.6,
		0.7, -0.8, -0.9, 0.3, 0.3, -0.1, 0.2, 0.4,
		-0.3, 0.5, -0.4, 0.6, 0.2, 0.1, 0.3, -0.2,
		0.5, -0.4, 0.2, 0.6, -0.5, 0.4,
	}
	jvpC2TX = []float64{ // TX2 n=40
		0.3, -0.6, 0.8, -0.2, 0.5, -1.1, 0.7, 1.3,
		-0.4, 0.2, 0.9, -0.8, 1.1, -0.3, 0.2, -0.7,
		0.6, 0.1, -0.9, 0.4, -0.2, 0.8, -0.5, 0.3,
		-0.1, 0.7, -0.4, 0.2, -0.6, 0.5, 0.1, -0.3,
		0.2, -0.2, 0.4, -0.4, 0.1, -0.1, 0.3, -0.3,
	}
	jvpC2TW = []float64{ // TW2 n=54
		0.2, 0.4, -0.3, 0.1, -0.5, 0.6, 0.1, -0.2,
		0.3, -0.4, 0.5, -0.6, 0.7, 0.2, -0.1, 0.3,
		0.4, -0.2, 0.1, -0.3, 0.2, 0.4, -0.1, 0.3,
		-0.4, 0.2, 0.5, -0.2, 0.3, -0.5, 0.1, 0.4,
		-0.3, 0.2, -0.1, 0.3, 0.3, 0.1, -0.2, 0.4,
		0.5, -0.3, 0.2, -0.4, 0.1, -0.1, 0.2, 0.3,
		-0.5, 0.1, 0.4, -0.3, 0.2, 0.5,
	}
	jvpC2GX = []float64{ // XG2 n=16
		0.1, 0.4, 0.7, 1.0, 0.2, 0.5, 0.8, 1.1,
		0.3, 0.6, 0.9, 1.2, 1.3, 1.4, 1.5, 1.6,
	}
	jvpC2GW = []float64{ // WG2 n=32
		0.1, -0.2, 0.3, 0.4, -0.5, 0.6, -0.7, 0.8,
		0.9, -0.1, 0.2, -0.3, 0.4, -0.5, 0.6, 0.7,
		0.2, 0.1, -0.3, -0.4, 0.5, -0.6, 0.7, 0.8,
		-0.2, 0.3, 0.4, -0.5, 0.6, 0.7, -0.8, -0.9,
	}
	jvpC2GTX = []float64{ // TXG2 n=16
		0.3, -0.6, 0.8, -0.2, 0.5, -1.1, 0.7, 1.3,
		-0.4, 0.2, 0.9, -0.8, 1.1, -0.3, 0.2, -0.7,
	}
	jvpC2GTW = []float64{ // TWG2 n=32
		0.2, 0.4, -0.3, 0.1, -0.5, 0.6, 0.1, -0.2,
		0.3, -0.4, 0.5, -0.6, 0.7, 0.2, -0.1, 0.3,
		0.1, -0.3, 0.2, 0.4, -0.1, 0.3, -0.4, 0.2,
		-0.2, 0.3, -0.5, 0.1, 0.4, -0.3, 0.2, -0.1,
	}
	jvpC3X = []float64{ // X3 n=16
		0.1, 0.4, 0.7, 1.0, 0.2, 0.5, 0.8, 1.1,
		0.3, 0.6, 0.9, 1.2, 1.3, 1.4, 1.5, 1.6,
	}
	jvpC3W = []float64{ // W3 n=48
		0.1, -0.2, 0.3, 0.4, -0.5, 0.6, -0.7, 0.8,
		0.9, -0.1, 0.2, -0.3, 0.4, -0.5, 0.6, 0.7,
		0.2, 0.1, -0.3, -0.4, 0.5, -0.6, 0.7, 0.8,
		-0.2, 0.3, 0.4, -0.5, 0.6, 0.7, -0.8, -0.9,
		0.3, -0.1, 0.2, 0.4, -0.3, 0.5, -0.4, 0.6,
		0.1, 0.3, -0.2, 0.5, -0.4, 0.2, 0.6, -0.5,
	}
	jvpC3TX = []float64{ // TX3 n=16
		0.3, -0.6, 0.8, -0.2, 0.5, -1.1, 0.7, 1.3,
		-0.4, 0.2, 0.9, -0.8, 1.1, -0.3, 0.2, -0.7,
	}
	jvpC3TW = []float64{ // TW3 n=48
		0.2, 0.4, -0.3, 0.1, -0.5, 0.6, 0.1, -0.2,
		0.3, -0.4, 0.5, -0.6, 0.7, 0.2, -0.1, 0.3,
		0.4, 0.1, -0.3, 0.2, 0.5, -0.1, 0.3, -0.4,
		-0.2, 0.3, -0.5, 0.1, 0.4, -0.3, 0.2, -0.1,
		0.3, 0.1, -0.2, 0.4, 0.5, -0.3, 0.2, -0.4,
		-0.1, 0.2, 0.3, -0.5, 0.1, 0.4, -0.3, 0.2,
	}
	jvpCT1X = []float64{ // XT1 n=15
		0.1, 0.4, 0.7, 1.0, 0.2, 0.5, 0.8, 1.1,
		0.3, 0.6, 0.9, 1.2, 1.3, 1.4, 1.5,
	}
	jvpCT1W = []float64{ // WT1 n=36
		0.1, -0.2, 0.3, 0.4, -0.5, 0.6, -0.7, 0.8,
		0.9, -0.1, 0.2, -0.3, 0.4, -0.5, 0.6, 0.7,
		-0.8, 0.9, 0.2, 0.1, -0.3, -0.4, 0.5, -0.6,
		0.7, 0.8, -0.9, -0.2, 0.3, 0.4, -0.5, 0.6,
		0.7, -0.8, -0.9, 0.3,
	}
	jvpCT1TX = []float64{ // TXT1 n=15
		0.3, -0.6, 0.8, -0.2, 0.5, -1.1, 0.7, 1.3,
		-0.4, 0.2, 0.9, -0.8, 1.1, -0.3, 0.2,
	}
	jvpCT1TW = []float64{ // TWT1 n=36
		0.2, 0.4, -0.3, 0.1, -0.5, 0.6, 0.1, -0.2,
		0.3, -0.4, 0.5, -0.6, 0.7, 0.2, -0.1, 0.3,
		0.4, -0.2, 0.1, -0.3, 0.2, 0.4, -0.1, 0.3,
		-0.4, 0.2, 0.5, -0.2, 0.3, -0.5, 0.1, 0.4,
		-0.3, 0.2, -0.1, 0.3,
	}
	jvpCT1GX = []float64{ // XGT1 n=12
		0.1, 0.4, 0.7, 1.0, 0.2, 0.5, 0.8, 1.1,
		0.3, 0.6, 0.9, 1.2,
	}
	jvpCT1GW = []float64{ // WGT1 n=24
		0.1, -0.2, 0.3, 0.4, -0.5, 0.6, -0.7, 0.8,
		0.9, -0.1, 0.2, -0.3, 0.4, -0.5, 0.6, 0.7,
		-0.8, 0.9, -0.4, 0.5, -0.6, 0.1, -0.2, 0.3,
	}
	jvpCT1GTX = []float64{ // TXGT1 n=12
		0.3, -0.6, 0.8, -0.2, 0.5, -1.1, 0.7, 1.3,
		-0.4, 0.2, 0.9, -0.8,
	}
	jvpCT1GTW = []float64{ // TWGT1 n=24
		0.2, 0.4, -0.3, 0.1, -0.5, 0.6, 0.1, -0.2,
		0.3, -0.4, 0.5, -0.6, 0.7, 0.2, -0.1, 0.3,
		0.4, -0.2, -0.3, 0.5, 0.1, -0.4, 0.2, 0.3,
	}
	jvpCT2X = []float64{ // XT2 n=48
		0.1, 0.4, 0.7, 1.0, 0.2, 0.5, 0.8, 1.1,
		0.3, 0.6, 0.9, 1.2, 1.3, 1.4, 1.5, 1.6,
		-0.1, -0.4, -0.7, -1.0, -0.2, -0.5, -0.8, -1.1,
		0.2, -0.3, 0.4, -0.5, 0.6, -0.7, 0.8, -0.9,
		0.9, -0.8, 0.7, -0.6, 0.5, -0.4, 0.3, -0.2,
		-0.9, 0.8, -0.7, 0.6, -0.5, 0.4, -0.3, 0.2,
	}
	jvpCT2W = []float64{ // WT2 n=48
		0.1, -0.2, 0.3, 0.4, -0.5, 0.6, -0.7, 0.8,
		0.9, -0.1, 0.2, -0.3, 0.4, -0.5, 0.6, 0.7,
		0.2, 0.1, -0.3, -0.4, 0.5, -0.6, 0.7, 0.8,
		-0.2, 0.3, 0.4, -0.5, 0.6, 0.7, -0.8, -0.9,
		0.3, -0.1, 0.2, 0.4, -0.3, 0.5, -0.4, 0.6,
		0.1, 0.3, -0.2, 0.5, -0.4, 0.2, 0.6, -0.5,
	}
	jvpCT2TX = []float64{ // TXT2 n=48
		0.3, -0.6, 0.8, -0.2, 0.5, -1.1, 0.7, 1.3,
		-0.4, 0.2, 0.9, -0.8, 1.1, -0.3, 0.2, -0.7,
		0.6, 0.1, -0.9, 0.4, -0.2, 0.8, -0.5, 0.3,
		-0.1, 0.7, -0.4, 0.2, -0.6, 0.5, 0.1, -0.3,
		0.2, -0.2, 0.4, -0.4, 0.1, -0.1, 0.3, -0.3,
		-0.5, 0.5, -0.6, 0.6, -0.7, 0.7, -0.8, 0.8,
	}
	jvpCT2TW = []float64{ // TWT2 n=48
		0.2, 0.4, -0.3, 0.1, -0.5, 0.6, 0.1, -0.2,
		0.3, -0.4, 0.5, -0.6, 0.7, 0.2, -0.1, 0.3,
		0.1, -0.3, 0.2, 0.4, -0.1, 0.3, -0.4, 0.2,
		-0.2, 0.3, -0.5, 0.1, 0.4, -0.3, 0.2, -0.1,
		0.3, 0.1, -0.2, 0.4, 0.5, -0.3, 0.2, -0.4,
		-0.1, 0.2, 0.3, -0.5, 0.1, 0.4, -0.3, 0.2,
	}
	jvpCT2GW = []float64{ // WG2T n=48
		0.1, -0.2, 0.3, 0.4, -0.5, 0.6, -0.7, 0.8,
		0.9, -0.1, 0.2, -0.3, 0.4, -0.5, 0.6, 0.7,
		0.2, 0.1, -0.3, -0.4, 0.5, -0.6, 0.7, 0.8,
		-0.2, 0.3, 0.4, -0.5, 0.6, 0.7, -0.8, -0.9,
		0.3, -0.1, 0.2, 0.4, -0.3, 0.5, -0.4, 0.6,
		0.1, 0.3, -0.2, 0.5, -0.4, 0.2, 0.6, -0.5,
	}
	jvpCT2GTW = []float64{ // TWG2T n=48
		0.2, 0.4, -0.3, 0.1, -0.5, 0.6, 0.1, -0.2,
		0.3, -0.4, 0.5, -0.6, 0.7, 0.2, -0.1, 0.3,
		0.1, -0.3, 0.2, 0.4, -0.1, 0.3, -0.4, 0.2,
		-0.2, 0.3, -0.5, 0.1, 0.4, -0.3, 0.2, -0.1,
		0.3, 0.1, -0.2, 0.4, 0.5, -0.3, 0.2, -0.4,
		-0.1, 0.2, 0.3, -0.5, 0.1, 0.4, -0.3, 0.2,
	}
	jvpCT3X = []float64{ // XT3 n=16
		0.1, 0.4, 0.7, 1.0, 0.2, 0.5, 0.8, 1.1,
		0.3, 0.6, 0.9, 1.2, 1.3, 1.4, 1.5, 1.6,
	}
	jvpCT3W = []float64{ // WT3 n=48
		0.1, -0.2, 0.3, 0.4, -0.5, 0.6, -0.7, 0.8,
		0.9, -0.1, 0.2, -0.3, 0.4, -0.5, 0.6, 0.7,
		0.2, 0.1, -0.3, -0.4, 0.5, -0.6, 0.7, 0.8,
		-0.2, 0.3, 0.4, -0.5, 0.6, 0.7, -0.8, -0.9,
		0.3, -0.1, 0.2, 0.4, -0.3, 0.5, -0.4, 0.6,
		0.1, 0.3, -0.2, 0.5, -0.4, 0.2, 0.6, -0.5,
	}
	jvpCT3TX = []float64{ // TXT3 n=16
		0.3, -0.6, 0.8, -0.2, 0.5, -1.1, 0.7, 1.3,
		-0.4, 0.2, 0.9, -0.8, 1.1, -0.3, 0.2, -0.7,
	}
	jvpCT3TW = []float64{ // TWT3 n=48
		0.2, 0.4, -0.3, 0.1, -0.5, 0.6, 0.1, -0.2,
		0.3, -0.4, 0.5, -0.6, 0.7, 0.2, -0.1, 0.3,
		0.1, -0.3, 0.2, 0.4, -0.1, 0.3, -0.4, 0.2,
		-0.2, 0.3, -0.5, 0.1, 0.4, -0.3, 0.2, -0.1,
		0.3, 0.1, -0.2, 0.4, 0.5, -0.3, 0.2, -0.4,
		-0.1, 0.2, 0.3, -0.5, 0.1, 0.4, -0.3, 0.2,
	}
	jvpPX16 = []float64{ // XP n=16
		0.1, 0.4, 0.7, 1.0, 0.2, 0.5, 0.8, 1.1,
		0.3, 0.6, 0.9, 1.2, 1.3, 1.4, 1.5, 1.6,
	}
	jvpTPX16 = []float64{ // TXP n=16
		0.3, -0.6, 0.8, -0.2, 0.5, -1.1, 0.7, 1.3,
		-0.4, 0.2, 0.9, -0.8, 1.1, -0.3, 0.2, -0.7,
	}

	jvpTP16 = []float64{0.1, -0.2, 0.3, -0.4, 0.5, -0.6, 0.7, -0.8, 0.9, -1.0, 1.1, -1.2, 1.3, -1.4, 1.5, -1.6}
	jvpP6   = []float64{0.1, 0.5, 0.9, 0.2, 0.6, 1.0}
	jvpTP6  = []float64{0.1, -0.2, 0.3, -0.4, 0.5, -0.6}
	jvpP8   = []float64{0.1, 0.4, 0.7, 1.0, 0.2, 0.5, 0.8, 1.1} // 3d 池/上采样 [1,1,2,2,2]
	jvpTP8  = []float64{0.3, -0.3, 0.2, -0.2, 0.1, -0.1, 0.4, -0.4}
	jvpP20  = []float64{0.1, 0.5, 0.9, 1.3, 0.2, 0.6, 1.0, 1.4, 0.3, 0.7, 1.1, 1.5, 0.4, 0.8, 1.2, 1.6, 0.25, 0.65, 1.05, 1.45}
	jvpTP20 = []float64{0.1, -0.2, 0.3, -0.4, 0.5, -0.6, 0.7, -0.8, 0.9, -1.0, 1.1, -1.2, 1.3, -1.4, 1.5, -1.6, 0.05, -0.05, 0.15, -0.15}
	jvpP64  = func() []float64 {
		v := make([]float64, 64)
		for i := range v {
			v[i] = 0.05 * float64(i+1)
		}
		return v
	}()
	jvpTP64 = func() []float64 {
		v := make([]float64, 64)
		for i := range v {
			s := 1.0
			if i%2 != 0 {
				s = -1.0
			}
			v[i] = 0.01 * float64(i+1) * s
		}
		return v
	}()
	jvpU4   = []float64{0.1, 0.5, 0.9, 0.2} // upsample 1d [1,1,4]
	jvpTU4  = []float64{0.1, -0.2, 0.3, -0.4}
	jvpU23v = []float64{0.1, 0.4, 0.7, 0.2, 0.5, 0.8} // upsample 2d [1,1,2,3]
)

func nanF64() float64 { return math.NaN() }
func infF64() float64 { return math.Inf(1) }

type jvpCase[T DType] struct {
	name  string
	build func() ([]*Tensor[T], []*Tensor[T], func() *Tensor[T])
}

// jvpCases mirrors the probe script case-for-case.
func jvpCases[T DType]() []jvpCase[T] {
	mk := jvpFrom[T]
	return []jvpCase[T]{
		{"add", func() ([]*Tensor[T], []*Tensor[T], func() *Tensor[T]) {
			u, v, tu, tv := mk(jvpU, 4), mk(jvpV, 4), mk(jvpTU, 4), mk(jvpTV, 4)
			return []*Tensor[T]{u, v}, []*Tensor[T]{tu, tv}, func() *Tensor[T] { return jvpMust(u.Add(v)) }
		}},
		{"sub", func() ([]*Tensor[T], []*Tensor[T], func() *Tensor[T]) {
			u, v, tu, tv := mk(jvpU, 4), mk(jvpV, 4), mk(jvpTU, 4), mk(jvpTV, 4)
			return []*Tensor[T]{u, v}, []*Tensor[T]{tu, tv}, func() *Tensor[T] { return jvpMust(u.Sub(v)) }
		}},
		{"mul", func() ([]*Tensor[T], []*Tensor[T], func() *Tensor[T]) {
			u, v, tu, tv := mk(jvpU, 4), mk(jvpV, 4), mk(jvpTU, 4), mk(jvpTV, 4)
			return []*Tensor[T]{u, v}, []*Tensor[T]{tu, tv}, func() *Tensor[T] { return jvpMust(u.Mul(v)) }
		}},
		{"div", func() ([]*Tensor[T], []*Tensor[T], func() *Tensor[T]) {
			u, v, tu, tv := mk(jvpU, 4), mk(jvpV, 4), mk(jvpTU, 4), mk(jvpTV, 4)
			return []*Tensor[T]{u, v}, []*Tensor[T]{tu, tv}, func() *Tensor[T] { return jvpMust(u.Div(v)) }
		}},
		{"adds", func() ([]*Tensor[T], []*Tensor[T], func() *Tensor[T]) {
			u, tu := mk(jvpU, 4), mk(jvpTU, 4)
			return []*Tensor[T]{u}, []*Tensor[T]{tu}, func() *Tensor[T] { return jvpMust(u.AddS(fromFloat64[T](1.7))) }
		}},
		{"muls", func() ([]*Tensor[T], []*Tensor[T], func() *Tensor[T]) {
			u, tu := mk(jvpU, 4), mk(jvpTU, 4)
			return []*Tensor[T]{u}, []*Tensor[T]{tu}, func() *Tensor[T] { return jvpMust(u.MulS(fromFloat64[T](-2.5))) }
		}},
		{"divs", func() ([]*Tensor[T], []*Tensor[T], func() *Tensor[T]) {
			u, tu := mk(jvpU, 4), mk(jvpTU, 4)
			return []*Tensor[T]{u}, []*Tensor[T]{tu}, func() *Tensor[T] { return jvpMust(u.DivS(fromFloat64[T](3.2))) }
		}},
		{"rsubs", func() ([]*Tensor[T], []*Tensor[T], func() *Tensor[T]) {
			u, tu := mk(jvpU, 4), mk(jvpTU, 4)
			return []*Tensor[T]{u}, []*Tensor[T]{tu}, func() *Tensor[T] { return jvpMust(u.RsubS(fromFloat64[T](2.5))) }
		}},
		{"exp", func() ([]*Tensor[T], []*Tensor[T], func() *Tensor[T]) {
			u, tu := mk(jvpU, 4), mk(jvpTU, 4)
			return []*Tensor[T]{u}, []*Tensor[T]{tu}, func() *Tensor[T] { return jvpMust(u.Exp()) }
		}},
		{"log", func() ([]*Tensor[T], []*Tensor[T], func() *Tensor[T]) {
			x, tx := mk(jvpP1, 4), mk(jvpTP, 4)
			return []*Tensor[T]{x}, []*Tensor[T]{tx}, func() *Tensor[T] { return jvpMust(x.Log()) }
		}},
		{"sqrt", func() ([]*Tensor[T], []*Tensor[T], func() *Tensor[T]) {
			x, tx := mk(jvpP1, 4), mk(jvpTP, 4)
			return []*Tensor[T]{x}, []*Tensor[T]{tx}, func() *Tensor[T] { return jvpMust(x.Sqrt()) }
		}},
		{"sin", func() ([]*Tensor[T], []*Tensor[T], func() *Tensor[T]) {
			u, tu := mk(jvpU, 4), mk(jvpTU, 4)
			return []*Tensor[T]{u}, []*Tensor[T]{tu}, func() *Tensor[T] { return jvpMust(u.Sin()) }
		}},
		{"cos", func() ([]*Tensor[T], []*Tensor[T], func() *Tensor[T]) {
			u, tu := mk(jvpU, 4), mk(jvpTU, 4)
			return []*Tensor[T]{u}, []*Tensor[T]{tu}, func() *Tensor[T] { return jvpMust(u.Cos()) }
		}},
		{"sigmoid", func() ([]*Tensor[T], []*Tensor[T], func() *Tensor[T]) {
			u, tu := mk(jvpU, 4), mk(jvpTU, 4)
			return []*Tensor[T]{u}, []*Tensor[T]{tu}, func() *Tensor[T] { return jvpMust(u.Sigmoid()) }
		}},
		{"tanh", func() ([]*Tensor[T], []*Tensor[T], func() *Tensor[T]) {
			u, tu := mk(jvpU, 4), mk(jvpTU, 4)
			return []*Tensor[T]{u}, []*Tensor[T]{tu}, func() *Tensor[T] { return jvpMust(u.Tanh()) }
		}},
		{"abs", func() ([]*Tensor[T], []*Tensor[T], func() *Tensor[T]) {
			u, tu := mk(jvpU, 4), mk(jvpTU, 4)
			return []*Tensor[T]{u}, []*Tensor[T]{tu}, func() *Tensor[T] { return jvpMust(u.Abs()) }
		}},
		{"square", func() ([]*Tensor[T], []*Tensor[T], func() *Tensor[T]) {
			u, tu := mk(jvpU, 4), mk(jvpTU, 4)
			return []*Tensor[T]{u}, []*Tensor[T]{tu}, func() *Tensor[T] { return jvpMust(u.Square()) }
		}},
		{"reciprocal", func() ([]*Tensor[T], []*Tensor[T], func() *Tensor[T]) {
			x, tx := mk(jvpP1, 4), mk(jvpTP, 4)
			return []*Tensor[T]{x}, []*Tensor[T]{tx}, func() *Tensor[T] { return jvpMust(x.Reciprocal()) }
		}},
		{"silu", func() ([]*Tensor[T], []*Tensor[T], func() *Tensor[T]) {
			u, tu := mk(jvpU, 4), mk(jvpTU, 4)
			return []*Tensor[T]{u}, []*Tensor[T]{tu}, func() *Tensor[T] { return jvpMust(u.SiLU()) }
		}},
		{"softplus", func() ([]*Tensor[T], []*Tensor[T], func() *Tensor[T]) {
			u, tu := mk(jvpU, 4), mk(jvpTU, 4)
			return []*Tensor[T]{u}, []*Tensor[T]{tu}, func() *Tensor[T] { return jvpMust(u.Softplus()) }
		}},
		{"gelu", func() ([]*Tensor[T], []*Tensor[T], func() *Tensor[T]) {
			u, tu := mk(jvpU, 4), mk(jvpTU, 4)
			return []*Tensor[T]{u}, []*Tensor[T]{tu}, func() *Tensor[T] { return jvpMust(u.GELU()) }
		}},
		{"relu", func() ([]*Tensor[T], []*Tensor[T], func() *Tensor[T]) {
			u, tu := mk(jvpU, 4), mk(jvpTU, 4)
			return []*Tensor[T]{u}, []*Tensor[T]{tu}, func() *Tensor[T] { return jvpMust(u.Relu()) }
		}},
		{"leakyrelu", func() ([]*Tensor[T], []*Tensor[T], func() *Tensor[T]) {
			u, tu := mk(jvpU, 4), mk(jvpTU, 4)
			return []*Tensor[T]{u}, []*Tensor[T]{tu}, func() *Tensor[T] { return jvpMust(u.LeakyRelu(0.25)) }
		}},
		{"matmul_2d", func() ([]*Tensor[T], []*Tensor[T], func() *Tensor[T]) {
			a, b := mk(jvpA, 2, 3), mk(jvpB, 3, 2)
			ta, tb := mk(jvpTA, 2, 3), mk(jvpTB, 3, 2)
			return []*Tensor[T]{a, b}, []*Tensor[T]{ta, tb}, func() *Tensor[T] { return jvpMust(MatMul(a, b)) }
		}},
		{"matmul_dot", func() ([]*Tensor[T], []*Tensor[T], func() *Tensor[T]) {
			u, v, tu, tv := mk(jvpU, 4), mk(jvpV, 4), mk(jvpTU, 4), mk(jvpTV, 4)
			return []*Tensor[T]{u, v}, []*Tensor[T]{tu, tv}, func() *Tensor[T] { return jvpMust(MatMul(u, v)) }
		}},
		{"matmul_nd1d", func() ([]*Tensor[T], []*Tensor[T], func() *Tensor[T]) {
			a, w, ta, tw := mk(jvpA, 2, 3), mk(jvpV[:3], 3), mk(jvpTA, 2, 3), mk(jvpTV3, 3)
			return []*Tensor[T]{a, w}, []*Tensor[T]{ta, tw}, func() *Tensor[T] { return jvpMust(MatMul(a, w)) }
		}},
		{"matmul_1dnd", func() ([]*Tensor[T], []*Tensor[T], func() *Tensor[T]) {
			u, b, tu, tb := mk(jvpU3, 3), mk(jvpB, 3, 2), mk(jvpTU3, 3), mk(jvpTB, 3, 2)
			return []*Tensor[T]{u, b}, []*Tensor[T]{tu, tb}, func() *Tensor[T] { return jvpMust(MatMul(u, b)) }
		}},
		{"matmul_bcast", func() ([]*Tensor[T], []*Tensor[T], func() *Tensor[T]) {
			ab := jvpMust(mk(jvpA, 2, 3).Reshape(1, 2, 3))
			b3 := jvpMust(Stack([]*Tensor[T]{mk(jvpB, 3, 2), mk(jvpB, 3, 2)}, 0))
			ta := jvpMust(mk(jvpTA, 2, 3).Reshape(1, 2, 3))
			tb3 := jvpMust(Stack([]*Tensor[T]{mk(jvpTB, 3, 2), mk(jvpTB, 3, 2)}, 0))
			return []*Tensor[T]{ab, b3}, []*Tensor[T]{ta, tb3},
				func() *Tensor[T] { return jvpMust(MatMul(ab, b3)) }
		}},
		{"mm", func() ([]*Tensor[T], []*Tensor[T], func() *Tensor[T]) {
			a, b := mk(jvpA, 2, 3), mk(jvpB, 3, 2)
			ta, tb := mk(jvpTA, 2, 3), mk(jvpTB, 3, 2)
			return []*Tensor[T]{a, b}, []*Tensor[T]{ta, tb}, func() *Tensor[T] { return jvpMust(MM(a, b)) }
		}},
		{"bmm", func() ([]*Tensor[T], []*Tensor[T], func() *Tensor[T]) {
			x, tx := mk(jvpT3, 2, 2, 2), mk(jvpTT3, 2, 2, 2)
			return []*Tensor[T]{x, x}, []*Tensor[T]{tx, tx}, func() *Tensor[T] { return jvpMust(Bmm(x, x)) }
		}},
		{"addmm", func() ([]*Tensor[T], []*Tensor[T], func() *Tensor[T]) {
			m, a, b := mk(jvpM, 2, 2), mk(jvpA, 2, 3), mk(jvpB, 3, 2)
			tm, ta, tb := mk(jvpTM, 2, 2), mk(jvpTA, 2, 3), mk(jvpTB, 3, 2)
			return []*Tensor[T]{m, a, b}, []*Tensor[T]{tm, ta, tb},
				func() *Tensor[T] { return jvpMust(Addmm(m, a, b, fromFloat64[T](0.5), fromFloat64[T](2.0))) }
		}},
		{"addbmm", func() ([]*Tensor[T], []*Tensor[T], func() *Tensor[T]) {
			m, x := mk(jvpM, 2, 2), mk(jvpT3, 2, 2, 2)
			tm, tx := mk(jvpTM, 2, 2), mk(jvpTT3, 2, 2, 2)
			return []*Tensor[T]{m, x, x}, []*Tensor[T]{tm, tx, tx},
				func() *Tensor[T] { return jvpMust(Addbmm(m, x, x, fromFloat64[T](0.5), fromFloat64[T](2.0))) }
		}},
		{"baddbmm", func() ([]*Tensor[T], []*Tensor[T], func() *Tensor[T]) {
			x, tx := mk(jvpT3, 2, 2, 2), mk(jvpTT3, 2, 2, 2)
			return []*Tensor[T]{x, x, x}, []*Tensor[T]{tx, tx, tx},
				func() *Tensor[T] { return jvpMust(Baddbmm(x, x, x, fromFloat64[T](0.5), fromFloat64[T](2.0))) }
		}},
		{"sum", func() ([]*Tensor[T], []*Tensor[T], func() *Tensor[T]) {
			u, tu := mk(jvpU, 4), mk(jvpTU, 4)
			return []*Tensor[T]{u}, []*Tensor[T]{tu}, func() *Tensor[T] { return jvpMust(u.Sum()) }
		}},
		{"sumdims", func() ([]*Tensor[T], []*Tensor[T], func() *Tensor[T]) {
			a, ta := mk(jvpA, 2, 3), mk(jvpTA, 2, 3)
			return []*Tensor[T]{a}, []*Tensor[T]{ta}, func() *Tensor[T] { return jvpMust(a.Sum(1)) }
		}},
		{"sumdims3", func() ([]*Tensor[T], []*Tensor[T], func() *Tensor[T]) {
			x, tx := mk(jvpT3, 2, 2, 2), mk(jvpTT3, 2, 2, 2)
			return []*Tensor[T]{x}, []*Tensor[T]{tx}, func() *Tensor[T] { return jvpMust(x.Sum(2)) }
		}},
		{"mean", func() ([]*Tensor[T], []*Tensor[T], func() *Tensor[T]) {
			u, tu := mk(jvpU, 4), mk(jvpTU, 4)
			return []*Tensor[T]{u}, []*Tensor[T]{tu}, func() *Tensor[T] { return jvpMust(u.Mean()) }
		}},
		{"meandims", func() ([]*Tensor[T], []*Tensor[T], func() *Tensor[T]) {
			a, ta := mk(jvpA, 2, 3), mk(jvpTA, 2, 3)
			return []*Tensor[T]{a}, []*Tensor[T]{ta}, func() *Tensor[T] { return jvpMust(a.Mean(0)) }
		}},
		{"max", func() ([]*Tensor[T], []*Tensor[T], func() *Tensor[T]) {
			u, tu := mk(jvpU, 4), mk(jvpTU, 4)
			return []*Tensor[T]{u}, []*Tensor[T]{tu}, func() *Tensor[T] { return jvpMust(u.Max()) }
		}},
		{"min", func() ([]*Tensor[T], []*Tensor[T], func() *Tensor[T]) {
			u, tu := mk(jvpU, 4), mk(jvpTU, 4)
			return []*Tensor[T]{u}, []*Tensor[T]{tu}, func() *Tensor[T] { return jvpMust(u.Min()) }
		}},
		{"softmax", func() ([]*Tensor[T], []*Tensor[T], func() *Tensor[T]) {
			a, ta := mk(jvpA, 2, 3), mk(jvpTA, 2, 3)
			return []*Tensor[T]{a}, []*Tensor[T]{ta}, func() *Tensor[T] { return jvpMust(a.Softmax(1)) }
		}},
		{"logsoftmax", func() ([]*Tensor[T], []*Tensor[T], func() *Tensor[T]) {
			a, ta := mk(jvpA, 2, 3), mk(jvpTA, 2, 3)
			return []*Tensor[T]{a}, []*Tensor[T]{ta}, func() *Tensor[T] { return jvpMust(a.LogSoftmax(1)) }
		}},
		{"view", func() ([]*Tensor[T], []*Tensor[T], func() *Tensor[T]) {
			a, ta := mk(jvpA, 2, 3), mk(jvpTA, 2, 3)
			return []*Tensor[T]{a}, []*Tensor[T]{ta}, func() *Tensor[T] { return jvpMust(a.View(3, 2)) }
		}},
		{"reshape", func() ([]*Tensor[T], []*Tensor[T], func() *Tensor[T]) {
			a, ta := mk(jvpA, 2, 3), mk(jvpTA, 2, 3)
			return []*Tensor[T]{a}, []*Tensor[T]{ta}, func() *Tensor[T] { return jvpMust(a.Reshape(6)) }
		}},
		{"transpose", func() ([]*Tensor[T], []*Tensor[T], func() *Tensor[T]) {
			a, ta := mk(jvpA, 2, 3), mk(jvpTA, 2, 3)
			return []*Tensor[T]{a}, []*Tensor[T]{ta}, func() *Tensor[T] { return jvpMust(a.Transpose(0, 1)) }
		}},
		{"t", func() ([]*Tensor[T], []*Tensor[T], func() *Tensor[T]) {
			a, ta := mk(jvpA, 2, 3), mk(jvpTA, 2, 3)
			return []*Tensor[T]{a}, []*Tensor[T]{ta}, func() *Tensor[T] { return jvpMust(a.T()) }
		}},
		{"squeeze", func() ([]*Tensor[T], []*Tensor[T], func() *Tensor[T]) {
			a, ta := mk(jvpA, 2, 3), mk(jvpTA, 2, 3)
			return []*Tensor[T]{a}, []*Tensor[T]{ta}, func() *Tensor[T] {
				return jvpMust(jvpMust(a.Reshape(2, 1, 3)).Squeeze(1))
			}
		}},
		{"unsqueeze", func() ([]*Tensor[T], []*Tensor[T], func() *Tensor[T]) {
			a, ta := mk(jvpA, 2, 3), mk(jvpTA, 2, 3)
			return []*Tensor[T]{a}, []*Tensor[T]{ta}, func() *Tensor[T] { return jvpMust(a.Unsqueeze(0)) }
		}},
		{"expand", func() ([]*Tensor[T], []*Tensor[T], func() *Tensor[T]) {
			a, ta := mk(jvpA, 2, 3), mk(jvpTA, 2, 3)
			return []*Tensor[T]{a}, []*Tensor[T]{ta}, func() *Tensor[T] {
				return jvpMust(jvpMust(a.Reshape(2, 1, 3)).Expand(2, 4, 3))
			}
		}},
		{"contiguous", func() ([]*Tensor[T], []*Tensor[T], func() *Tensor[T]) {
			a, ta := mk(jvpA, 2, 3), mk(jvpTA, 2, 3)
			return []*Tensor[T]{a}, []*Tensor[T]{ta}, func() *Tensor[T] {
				return jvpMust(a.T()).Contiguous()
			}
		}},
		{"clone", func() ([]*Tensor[T], []*Tensor[T], func() *Tensor[T]) {
			a, ta := mk(jvpA, 2, 3), mk(jvpTA, 2, 3)
			return []*Tensor[T]{a}, []*Tensor[T]{ta}, func() *Tensor[T] { return a.Clone() }
		}},
		// --- R-next 扩展（与 /tmp/opencode/jvp_pins_ext.py 逐 case 一致）---
		{"neg", func() ([]*Tensor[T], []*Tensor[T], func() *Tensor[T]) {
			u, tu := mk(jvpU, 4), mk(jvpTU, 4)
			return []*Tensor[T]{u}, []*Tensor[T]{tu}, func() *Tensor[T] { return jvpMust(u.Neg()) }
		}},
		{"sign", func() ([]*Tensor[T], []*Tensor[T], func() *Tensor[T]) {
			u, tu := mk(jvpU, 4), mk(jvpTU, 4)
			return []*Tensor[T]{u}, []*Tensor[T]{tu}, func() *Tensor[T] { return jvpMust(u.Sign()) }
		}},
		{"rsqrt", func() ([]*Tensor[T], []*Tensor[T], func() *Tensor[T]) {
			x, tx := mk(jvpP1, 4), mk(jvpTP, 4)
			return []*Tensor[T]{x}, []*Tensor[T]{tx}, func() *Tensor[T] { return jvpMust(x.Rsqrt()) }
		}},
		{"tan", func() ([]*Tensor[T], []*Tensor[T], func() *Tensor[T]) {
			u, tu := mk(jvpU, 4), mk(jvpTU, 4)
			return []*Tensor[T]{u}, []*Tensor[T]{tu}, func() *Tensor[T] { return jvpMust(u.Tan()) }
		}},
		{"asin", func() ([]*Tensor[T], []*Tensor[T], func() *Tensor[T]) {
			x, tx := mk(jvpS4, 4), mk(jvpTU, 4)
			return []*Tensor[T]{x}, []*Tensor[T]{tx}, func() *Tensor[T] { return jvpMust(x.Asin()) }
		}},
		{"acos", func() ([]*Tensor[T], []*Tensor[T], func() *Tensor[T]) {
			x, tx := mk(jvpS4, 4), mk(jvpTU, 4)
			return []*Tensor[T]{x}, []*Tensor[T]{tx}, func() *Tensor[T] { return jvpMust(x.Acos()) }
		}},
		{"atan", func() ([]*Tensor[T], []*Tensor[T], func() *Tensor[T]) {
			u, tu := mk(jvpU, 4), mk(jvpTU, 4)
			return []*Tensor[T]{u}, []*Tensor[T]{tu}, func() *Tensor[T] { return jvpMust(u.Atan()) }
		}},
		{"sinh", func() ([]*Tensor[T], []*Tensor[T], func() *Tensor[T]) {
			u, tu := mk(jvpU, 4), mk(jvpTU, 4)
			return []*Tensor[T]{u}, []*Tensor[T]{tu}, func() *Tensor[T] { return jvpMust(u.Sinh()) }
		}},
		{"cosh", func() ([]*Tensor[T], []*Tensor[T], func() *Tensor[T]) {
			u, tu := mk(jvpU, 4), mk(jvpTU, 4)
			return []*Tensor[T]{u}, []*Tensor[T]{tu}, func() *Tensor[T] { return jvpMust(u.Cosh()) }
		}},
		{"cbrt", func() ([]*Tensor[T], []*Tensor[T], func() *Tensor[T]) {
			x, tx := mk(jvpC4, 4), mk(jvpTU, 4)
			return []*Tensor[T]{x}, []*Tensor[T]{tx}, func() *Tensor[T] { return jvpMust(x.Cbrt()) }
		}},
		{"frac", func() ([]*Tensor[T], []*Tensor[T], func() *Tensor[T]) {
			u, tu := mk(jvpU, 4), mk(jvpTU, 4)
			return []*Tensor[T]{u}, []*Tensor[T]{tu}, func() *Tensor[T] { return jvpMust(u.Frac()) }
		}},
		{"trunc", func() ([]*Tensor[T], []*Tensor[T], func() *Tensor[T]) {
			u, tu := mk(jvpU, 4), mk(jvpTU, 4)
			return []*Tensor[T]{u}, []*Tensor[T]{tu}, func() *Tensor[T] { return jvpMust(u.Trunc()) }
		}},
		{"floor", func() ([]*Tensor[T], []*Tensor[T], func() *Tensor[T]) {
			u, tu := mk(jvpU, 4), mk(jvpTU, 4)
			return []*Tensor[T]{u}, []*Tensor[T]{tu}, func() *Tensor[T] { return jvpMust(u.Floor()) }
		}},
		{"ceil", func() ([]*Tensor[T], []*Tensor[T], func() *Tensor[T]) {
			u, tu := mk(jvpU, 4), mk(jvpTU, 4)
			return []*Tensor[T]{u}, []*Tensor[T]{tu}, func() *Tensor[T] { return jvpMust(u.Ceil()) }
		}},
		{"round", func() ([]*Tensor[T], []*Tensor[T], func() *Tensor[T]) {
			u, tu := mk(jvpU, 4), mk(jvpTU, 4)
			return []*Tensor[T]{u}, []*Tensor[T]{tu}, func() *Tensor[T] { return jvpMust(u.Round()) }
		}},
		{"clamp", func() ([]*Tensor[T], []*Tensor[T], func() *Tensor[T]) {
			u, tu := mk(jvpU, 4), mk(jvpTU, 4)
			return []*Tensor[T]{u}, []*Tensor[T]{tu},
				func() *Tensor[T] { return jvpMust(u.Clamp(fromFloat64[T](-1.0), fromFloat64[T](1.5))) }
		}},
		{"clamp_in", func() ([]*Tensor[T], []*Tensor[T], func() *Tensor[T]) {
			u, tu := mk(jvpU, 4), mk(jvpTU, 4)
			return []*Tensor[T]{u}, []*Tensor[T]{tu},
				func() *Tensor[T] { return jvpMust(u.Clamp(fromFloat64[T](-3.0), fromFloat64[T](3.0))) }
		}},
		{"nan_to_num", func() ([]*Tensor[T], []*Tensor[T], func() *Tensor[T]) {
			x, tx := mk(jvpN4, 4), mk(jvpTU, 4)
			return []*Tensor[T]{x}, []*Tensor[T]{tx}, func() *Tensor[T] { return jvpMust(x.NanToNum(nil, nil, nil)) }
		}},
		{"atan2", func() ([]*Tensor[T], []*Tensor[T], func() *Tensor[T]) {
			a, b := mk(jvpU, 4), mk(jvpV, 4)
			ta, tb := mk(jvpTU, 4), mk(jvpTV, 4)
			return []*Tensor[T]{a, b}, []*Tensor[T]{ta, tb}, func() *Tensor[T] { return jvpMust(Atan2(a, b)) }
		}},
		{"atan2_tb", func() ([]*Tensor[T], []*Tensor[T], func() *Tensor[T]) {
			a, ta := mk(jvpU, 4), mk(jvpTU, 4)
			b := mk(jvpV, 4)
			return []*Tensor[T]{a}, []*Tensor[T]{ta}, func() *Tensor[T] { return jvpMust(Atan2(a, b)) }
		}},
		{"atan2_ta", func() ([]*Tensor[T], []*Tensor[T], func() *Tensor[T]) {
			b, tb := mk(jvpV, 4), mk(jvpTV, 4)
			a := mk(jvpU, 4)
			return []*Tensor[T]{b}, []*Tensor[T]{tb}, func() *Tensor[T] { return jvpMust(Atan2(a, b)) }
		}},
		{"maximum_tb", func() ([]*Tensor[T], []*Tensor[T], func() *Tensor[T]) {
			a, ta := mk(jvpU, 4), mk(jvpTU, 4)
			b := mk(jvpV, 4)
			return []*Tensor[T]{a}, []*Tensor[T]{ta}, func() *Tensor[T] { return jvpMust(Maximum(a, b)) }
		}},
		{"copysign_tb", func() ([]*Tensor[T], []*Tensor[T], func() *Tensor[T]) {
			a, ta := mk(jvpU, 4), mk(jvpTU, 4)
			b := mk(jvpV, 4)
			return []*Tensor[T]{a}, []*Tensor[T]{ta}, func() *Tensor[T] { return jvpMust(a.Copysign(b)) }
		}},
		{"maximum", func() ([]*Tensor[T], []*Tensor[T], func() *Tensor[T]) {
			a, b := mk(jvpU, 4), mk(jvpV, 4)
			ta, tb := mk(jvpTU, 4), mk(jvpTV, 4)
			return []*Tensor[T]{a, b}, []*Tensor[T]{ta, tb}, func() *Tensor[T] { return jvpMust(Maximum(a, b)) }
		}},
		{"minimum", func() ([]*Tensor[T], []*Tensor[T], func() *Tensor[T]) {
			a, b := mk(jvpU, 4), mk(jvpV, 4)
			ta, tb := mk(jvpTU, 4), mk(jvpTV, 4)
			return []*Tensor[T]{a, b}, []*Tensor[T]{ta, tb}, func() *Tensor[T] { return jvpMust(Minimum(a, b)) }
		}},
		{"maximum_tie", func() ([]*Tensor[T], []*Tensor[T], func() *Tensor[T]) {
			a, b := mk(jvpMT2, 4), mk(jvpVT, 4)
			ta, tb := mk(jvpTU, 4), mk(jvpTV, 4)
			return []*Tensor[T]{a, b}, []*Tensor[T]{ta, tb}, func() *Tensor[T] { return jvpMust(Maximum(a, b)) }
		}},
		{"copysign", func() ([]*Tensor[T], []*Tensor[T], func() *Tensor[T]) {
			a, b := mk(jvpU, 4), mk(jvpV, 4)
			ta, tb := mk(jvpTU, 4), mk(jvpTV, 4)
			return []*Tensor[T]{a, b}, []*Tensor[T]{ta, tb}, func() *Tensor[T] { return jvpMust(a.Copysign(b)) }
		}},
		{"ldexp", func() ([]*Tensor[T], []*Tensor[T], func() *Tensor[T]) {
			u, tu := mk(jvpU, 4), mk(jvpTU, 4)
			e := jvpMust(tensorFrom([]int64{1, 2, 0, 3}, []int{4}))
			return []*Tensor[T]{u}, []*Tensor[T]{tu}, func() *Tensor[T] { return jvpMust(Ldexp(u, e)) }
		}},
		{"mv", func() ([]*Tensor[T], []*Tensor[T], func() *Tensor[T]) {
			m, x := mk(jvpA, 2, 3), mk(jvpV[:3], 3)
			tm, tx := mk(jvpTA, 2, 3), mk(jvpTV3, 3)
			return []*Tensor[T]{m, x}, []*Tensor[T]{tm, tx}, func() *Tensor[T] { return jvpMust(Mv(m, x)) }
		}},
		{"dot", func() ([]*Tensor[T], []*Tensor[T], func() *Tensor[T]) {
			u, v := mk(jvpU, 4), mk(jvpV, 4)
			tu, tv := mk(jvpTU, 4), mk(jvpTV, 4)
			return []*Tensor[T]{u, v}, []*Tensor[T]{tu, tv}, func() *Tensor[T] { return jvpMust(Dot(u, v)) }
		}},
		{"addmv", func() ([]*Tensor[T], []*Tensor[T], func() *Tensor[T]) {
			i, m, x := mk(jvpM[:2], 2), mk(jvpA, 2, 3), mk(jvpV[:3], 3)
			ti, tm, tx := mk(jvpTM[:2], 2), mk(jvpTA, 2, 3), mk(jvpTV3, 3)
			return []*Tensor[T]{i, m, x}, []*Tensor[T]{ti, tm, tx},
				func() *Tensor[T] { return jvpMust(AddMV(i, m, x, fromFloat64[T](0.5), fromFloat64[T](2.0))) }
		}},
		{"outer", func() ([]*Tensor[T], []*Tensor[T], func() *Tensor[T]) {
			u, v := mk(jvpU, 4), mk(jvpV, 4)
			tu, tv := mk(jvpTU, 4), mk(jvpTV, 4)
			return []*Tensor[T]{u, v}, []*Tensor[T]{tu, tv}, func() *Tensor[T] { return jvpMust(Outer(u, v)) }
		}},
		{"inner1d", func() ([]*Tensor[T], []*Tensor[T], func() *Tensor[T]) {
			u, v := mk(jvpU, 4), mk(jvpV, 4)
			tu, tv := mk(jvpTU, 4), mk(jvpTV, 4)
			return []*Tensor[T]{u, v}, []*Tensor[T]{tu, tv}, func() *Tensor[T] { return jvpMust(Inner(u, v)) }
		}},
		{"inner2d", func() ([]*Tensor[T], []*Tensor[T], func() *Tensor[T]) {
			a, b := mk(jvpA, 2, 3), mk(jvpB, 2, 3)
			ta, tb := mk(jvpTA, 2, 3), mk(jvpTB, 2, 3)
			return []*Tensor[T]{a, b}, []*Tensor[T]{ta, tb}, func() *Tensor[T] { return jvpMust(Inner(a, b)) }
		}},
		{"kron", func() ([]*Tensor[T], []*Tensor[T], func() *Tensor[T]) {
			a, b := mk(jvpA, 2, 3), mk(jvpV[:3], 3)
			ta, tb := mk(jvpTA, 2, 3), mk(jvpTV3, 3)
			return []*Tensor[T]{a, b}, []*Tensor[T]{ta, tb}, func() *Tensor[T] { return jvpMust(Kron(a, b)) }
		}},
		{"bilinear", func() ([]*Tensor[T], []*Tensor[T], func() *Tensor[T]) {
			x1, x2 := mk(jvpA, 2, 3), mk(jvpX2, 2, 3)
			w := mk(jvpW3, 2, 3, 3)
			bb := mk(jvpBB, 2)
			tx1, tx2, tw, tbb := mk(jvpTA, 2, 3), mk(jtX2, 2, 3), mk(jvpOnes3x3x3(), 2, 3, 3), mk(jtBB, 2)
			return []*Tensor[T]{x1, x2, w, bb}, []*Tensor[T]{tx1, tx2, tw, tbb},
				func() *Tensor[T] { return jvpMust(Bilinear(x1, x2, w, bb)) }
		}},
		{"cat", func() ([]*Tensor[T], []*Tensor[T], func() *Tensor[T]) {
			a, b := mk(jvpA, 2, 3), mk(jvpB, 2, 3)
			ta, tb := mk(jvpTA, 2, 3), mk(jvpTB, 2, 3)
			return []*Tensor[T]{a, b}, []*Tensor[T]{ta, tb},
				func() *Tensor[T] { return jvpMust(Cat([]*Tensor[T]{a, b}, 0)) }
		}},
		{"cat_const", func() ([]*Tensor[T], []*Tensor[T], func() *Tensor[T]) {
			a, ta := mk(jvpA, 2, 3), mk(jvpTA, 2, 3)
			c := mk(jvpB, 2, 3)
			return []*Tensor[T]{a}, []*Tensor[T]{ta},
				func() *Tensor[T] { return jvpMust(Cat([]*Tensor[T]{a, c}, 0)) }
		}},
		{"stack", func() ([]*Tensor[T], []*Tensor[T], func() *Tensor[T]) {
			a, b := mk(jvpA, 2, 3), mk(jvpB, 2, 3)
			ta, tb := mk(jvpTA, 2, 3), mk(jvpTB, 2, 3)
			return []*Tensor[T]{a, b}, []*Tensor[T]{ta, tb},
				func() *Tensor[T] { return jvpMust(Stack([]*Tensor[T]{a, b}, 0)) }
		}},
		{"repeat", func() ([]*Tensor[T], []*Tensor[T], func() *Tensor[T]) {
			a, ta := mk(jvpA, 2, 3), mk(jvpTA, 2, 3)
			return []*Tensor[T]{a}, []*Tensor[T]{ta}, func() *Tensor[T] { return jvpMust(a.Repeat(2, 1)) }
		}},
		{"flip", func() ([]*Tensor[T], []*Tensor[T], func() *Tensor[T]) {
			a, ta := mk(jvpA, 2, 3), mk(jvpTA, 2, 3)
			return []*Tensor[T]{a}, []*Tensor[T]{ta}, func() *Tensor[T] { return jvpMust(a.Flip(1)) }
		}},
		{"roll", func() ([]*Tensor[T], []*Tensor[T], func() *Tensor[T]) {
			a, ta := mk(jvpA, 2, 3), mk(jvpTA, 2, 3)
			return []*Tensor[T]{a}, []*Tensor[T]{ta}, func() *Tensor[T] { return jvpMust(a.Roll([]int{1}, []int{0})) }
		}},
		{"narrow", func() ([]*Tensor[T], []*Tensor[T], func() *Tensor[T]) {
			a, ta := mk(jvpA, 2, 3), mk(jvpTA, 2, 3)
			return []*Tensor[T]{a}, []*Tensor[T]{ta}, func() *Tensor[T] { return jvpMust(a.Narrow(1, 1, 2)) }
		}},
		{"permute", func() ([]*Tensor[T], []*Tensor[T], func() *Tensor[T]) {
			a, ta := mk(jvpA, 2, 3), mk(jvpTA, 2, 3)
			return []*Tensor[T]{a}, []*Tensor[T]{ta}, func() *Tensor[T] { return jvpMust(a.Permute(1, 0)) }
		}},
		{"chunk0", func() ([]*Tensor[T], []*Tensor[T], func() *Tensor[T]) {
			a, ta := mk(jvpA, 2, 3), mk(jvpTA, 2, 3)
			return []*Tensor[T]{a}, []*Tensor[T]{ta}, func() *Tensor[T] {
				cs, err := a.Chunk(2, 1)
				if err != nil {
					panic(err)
				}
				return cs[0]
			}
		}},
		{"split0", func() ([]*Tensor[T], []*Tensor[T], func() *Tensor[T]) {
			a, ta := mk(jvpA, 2, 3), mk(jvpTA, 2, 3)
			return []*Tensor[T]{a}, []*Tensor[T]{ta}, func() *Tensor[T] {
				cs, err := a.Split([]int{2, 1}, 1)
				if err != nil {
					panic(err)
				}
				return cs[0]
			}
		}},
		{"amax", func() ([]*Tensor[T], []*Tensor[T], func() *Tensor[T]) {
			a, ta := mk(jvpA, 2, 3), mk(jvpTA, 2, 3)
			return []*Tensor[T]{a}, []*Tensor[T]{ta}, func() *Tensor[T] { return jvpMust(a.Amax([]int{1}, false)) }
		}},
		{"amin", func() ([]*Tensor[T], []*Tensor[T], func() *Tensor[T]) {
			a, ta := mk(jvpA, 2, 3), mk(jvpTA, 2, 3)
			return []*Tensor[T]{a}, []*Tensor[T]{ta}, func() *Tensor[T] { return jvpMust(a.Amin([]int{1}, false)) }
		}},
		{"amax_tie", func() ([]*Tensor[T], []*Tensor[T], func() *Tensor[T]) {
			a, ta := mk(jvpMT, 4), mk(jvpTU, 4)
			return []*Tensor[T]{a}, []*Tensor[T]{ta}, func() *Tensor[T] { return jvpMust(a.Amax([]int{0}, false)) }
		}},
		{"median", func() ([]*Tensor[T], []*Tensor[T], func() *Tensor[T]) {
			u, tu := mk(jvpU, 4), mk(jvpTU, 4)
			return []*Tensor[T]{u}, []*Tensor[T]{tu}, func() *Tensor[T] { return jvpMust(u.Median()) }
		}},
		{"norm1", func() ([]*Tensor[T], []*Tensor[T], func() *Tensor[T]) {
			a, ta := mk(jvpA, 2, 3), mk(jvpTA, 2, 3)
			return []*Tensor[T]{a}, []*Tensor[T]{ta}, func() *Tensor[T] { return jvpMust(a.Norm(1, []int{1}, false)) }
		}},
		{"norm2", func() ([]*Tensor[T], []*Tensor[T], func() *Tensor[T]) {
			a, ta := mk(jvpA, 2, 3), mk(jvpTA, 2, 3)
			return []*Tensor[T]{a}, []*Tensor[T]{ta}, func() *Tensor[T] { return jvpMust(a.Norm(2, []int{1}, false)) }
		}},
		{"norminf", func() ([]*Tensor[T], []*Tensor[T], func() *Tensor[T]) {
			a, ta := mk(jvpA, 2, 3), mk(jvpTA, 2, 3)
			return []*Tensor[T]{a}, []*Tensor[T]{ta}, func() *Tensor[T] {
				return jvpMust(a.Norm(math.Inf(1), []int{1}, false))
			}
		}},
		{"logsumexp", func() ([]*Tensor[T], []*Tensor[T], func() *Tensor[T]) {
			a, ta := mk(jvpA, 2, 3), mk(jvpTA, 2, 3)
			return []*Tensor[T]{a}, []*Tensor[T]{ta}, func() *Tensor[T] { return jvpMust(a.LogSumExp([]int{1}, false)) }
		}},
		{"cumsum", func() ([]*Tensor[T], []*Tensor[T], func() *Tensor[T]) {
			a, ta := mk(jvpA, 2, 3), mk(jvpTA, 2, 3)
			return []*Tensor[T]{a}, []*Tensor[T]{ta}, func() *Tensor[T] { return jvpMust(a.CumSum(1)) }
		}},
		{"prod", func() ([]*Tensor[T], []*Tensor[T], func() *Tensor[T]) {
			x, tx := mk(jvpP1, 4), mk(jvpTP, 4)
			return []*Tensor[T]{x}, []*Tensor[T]{tx}, func() *Tensor[T] { return jvpMust(x.Prod()) }
		}},
		{"prod_zero", func() ([]*Tensor[T], []*Tensor[T], func() *Tensor[T]) {
			x, tx := mk(jvpPZ, 4), mk(jvpTP, 4)
			return []*Tensor[T]{x}, []*Tensor[T]{tx}, func() *Tensor[T] { return jvpMust(x.Prod()) }
		}},
		{"mseloss", func() ([]*Tensor[T], []*Tensor[T], func() *Tensor[T]) {
			a, b := mk(jvpU, 4), mk(jvpV, 4)
			ta, tb := mk(jvpTU, 4), mk(jvpTV, 4)
			return []*Tensor[T]{a, b}, []*Tensor[T]{ta, tb},
				func() *Tensor[T] { return jvpMust(MseLoss(a, b, ReduceMean)) }
		}},
		{"l1loss", func() ([]*Tensor[T], []*Tensor[T], func() *Tensor[T]) {
			a, b := mk(jvpU, 4), mk(jvpV, 4)
			ta, tb := mk(jvpTU, 4), mk(jvpTV, 4)
			return []*Tensor[T]{a, b}, []*Tensor[T]{ta, tb},
				func() *Tensor[T] { return jvpMust(L1Loss(a, b, ReduceMean)) }
		}},
		{"crossentropy", func() ([]*Tensor[T], []*Tensor[T], func() *Tensor[T]) {
			a, ta := mk(jvpA, 2, 3), mk(jvpTA, 2, 3)
			return []*Tensor[T]{a}, []*Tensor[T]{ta},
				func() *Tensor[T] { return jvpMust(CrossEntropyLoss(a, []int64{1, 2}, ReduceMean)) }
		}},
		{"crossentropy_none", func() ([]*Tensor[T], []*Tensor[T], func() *Tensor[T]) {
			a, ta := mk(jvpA, 2, 3), mk(jvpTA, 2, 3)
			return []*Tensor[T]{a}, []*Tensor[T]{ta},
				func() *Tensor[T] { return jvpMust(CrossEntropyLoss(a, []int64{1, 2}, ReduceNone)) }
		}},
		// --- R-next 白名单大宗扩展（与 /tmp/opencode/jvp_pins_r3*.py 逐 case
		// 一致；f16 列 N/A 沿 jvpTorchNA）---
		// 一元补全
		{"pow_tb", func() ([]*Tensor[T], []*Tensor[T], func() *Tensor[T]) {
			x, tx := mk(jvpP1, 4), mk(jvpTP, 4)
			b := mk(jvpPowB, 4)
			return []*Tensor[T]{x}, []*Tensor[T]{tx}, func() *Tensor[T] { return jvpMust(x.Pow(b)) }
		}},
		{"pow_ty", func() ([]*Tensor[T], []*Tensor[T], func() *Tensor[T]) {
			x := mk(jvpP1, 4)
			b, tb := mk(jvpPowB, 4), mk(jvpTPowB, 4)
			return []*Tensor[T]{b}, []*Tensor[T]{tb}, func() *Tensor[T] { return jvpMust(x.Pow(b)) }
		}},
		{"pow_both", func() ([]*Tensor[T], []*Tensor[T], func() *Tensor[T]) {
			x, b := mk(jvpP1, 4), mk(jvpPowB, 4)
			tx, tb := mk(jvpTP, 4), mk(jvpTPowB, 4)
			return []*Tensor[T]{x, b}, []*Tensor[T]{tx, tb}, func() *Tensor[T] { return jvpMust(x.Pow(b)) }
		}},
		{"pow_xx", func() ([]*Tensor[T], []*Tensor[T], func() *Tensor[T]) {
			x := mk(jvpP1, 4)
			tx := mk(jvpTP, 4)
			return []*Tensor[T]{x, x}, []*Tensor[T]{tx, tx}, func() *Tensor[T] { return jvpMust(x.Pow(x)) }
		}},
		{"exp2", func() ([]*Tensor[T], []*Tensor[T], func() *Tensor[T]) {
			u, tu := mk(jvpU, 4), mk(jvpTU, 4)
			return []*Tensor[T]{u}, []*Tensor[T]{tu}, func() *Tensor[T] { return jvpMust(u.Exp2()) }
		}},
		{"log1p", func() ([]*Tensor[T], []*Tensor[T], func() *Tensor[T]) {
			x, tx := mk(jvpP1, 4), mk(jvpTP, 4)
			return []*Tensor[T]{x}, []*Tensor[T]{tx}, func() *Tensor[T] { return jvpMust(x.Log1p()) }
		}},
		{"log2", func() ([]*Tensor[T], []*Tensor[T], func() *Tensor[T]) {
			x, tx := mk(jvpP1, 4), mk(jvpTP, 4)
			return []*Tensor[T]{x}, []*Tensor[T]{tx}, func() *Tensor[T] { return jvpMust(x.Log2()) }
		}},
		{"log10", func() ([]*Tensor[T], []*Tensor[T], func() *Tensor[T]) {
			x, tx := mk(jvpP1, 4), mk(jvpTP, 4)
			return []*Tensor[T]{x}, []*Tensor[T]{tx}, func() *Tensor[T] { return jvpMust(x.Log10()) }
		}},
		{"expm1", func() ([]*Tensor[T], []*Tensor[T], func() *Tensor[T]) {
			u, tu := mk(jvpU, 4), mk(jvpTU, 4)
			return []*Tensor[T]{u}, []*Tensor[T]{tu}, func() *Tensor[T] { return jvpMust(u.Expm1()) }
		}},
		{"erf", func() ([]*Tensor[T], []*Tensor[T], func() *Tensor[T]) {
			u, tu := mk(jvpU, 4), mk(jvpTU, 4)
			return []*Tensor[T]{u}, []*Tensor[T]{tu}, func() *Tensor[T] { return jvpMust(u.Erf()) }
		}},
		{"erfc", func() ([]*Tensor[T], []*Tensor[T], func() *Tensor[T]) {
			u, tu := mk(jvpU, 4), mk(jvpTU, 4)
			return []*Tensor[T]{u}, []*Tensor[T]{tu}, func() *Tensor[T] { return jvpMust(u.Erfc()) }
		}},
		{"logsigmoid", func() ([]*Tensor[T], []*Tensor[T], func() *Tensor[T]) {
			u, tu := mk(jvpU, 4), mk(jvpTU, 4)
			return []*Tensor[T]{u}, []*Tensor[T]{tu}, func() *Tensor[T] { return jvpMust(u.LogSigmoid()) }
		}},
		{"softshrink", func() ([]*Tensor[T], []*Tensor[T], func() *Tensor[T]) {
			u, tu := mk(jvpU, 4), mk(jvpTU, 4)
			return []*Tensor[T]{u}, []*Tensor[T]{tu},
				func() *Tensor[T] { return jvpMust(u.Softshrink(fromFloat64[T](0.5))) }
		}},
		{"tanhshrink", func() ([]*Tensor[T], []*Tensor[T], func() *Tensor[T]) {
			u, tu := mk(jvpU, 4), mk(jvpTU, 4)
			return []*Tensor[T]{u}, []*Tensor[T]{tu}, func() *Tensor[T] { return jvpMust(u.Tanhshrink()) }
		}},
		{"softsign", func() ([]*Tensor[T], []*Tensor[T], func() *Tensor[T]) {
			u, tu := mk(jvpU, 4), mk(jvpTU, 4)
			return []*Tensor[T]{u}, []*Tensor[T]{tu}, func() *Tensor[T] { return jvpMust(u.Softsign()) }
		}},
		{"hardsigmoid", func() ([]*Tensor[T], []*Tensor[T], func() *Tensor[T]) {
			u, tu := mk(jvpU, 4), mk(jvpTU, 4)
			return []*Tensor[T]{u}, []*Tensor[T]{tu}, func() *Tensor[T] { return jvpMust(u.Hardsigmoid()) }
		}},
		{"hardtanh", func() ([]*Tensor[T], []*Tensor[T], func() *Tensor[T]) {
			u, tu := mk(jvpU, 4), mk(jvpTU, 4)
			return []*Tensor[T]{u}, []*Tensor[T]{tu},
				func() *Tensor[T] { return jvpMust(u.Hardtanh(fromFloat64[T](-1.0), fromFloat64[T](1.0))) }
		}},
		{"hardtanh_in", func() ([]*Tensor[T], []*Tensor[T], func() *Tensor[T]) {
			u, tu := mk(jvpU, 4), mk(jvpTU, 4)
			return []*Tensor[T]{u}, []*Tensor[T]{tu},
				func() *Tensor[T] { return jvpMust(u.Hardtanh(fromFloat64[T](-3.0), fromFloat64[T](3.0))) }
		}},
		{"hardswish", func() ([]*Tensor[T], []*Tensor[T], func() *Tensor[T]) {
			u, tu := mk(jvpU, 4), mk(jvpTU, 4)
			return []*Tensor[T]{u}, []*Tensor[T]{tu}, func() *Tensor[T] { return jvpMust(u.Hardswish()) }
		}},
		{"threshold", func() ([]*Tensor[T], []*Tensor[T], func() *Tensor[T]) {
			u, tu := mk(jvpU, 4), mk(jvpTU, 4)
			return []*Tensor[T]{u}, []*Tensor[T]{tu},
				func() *Tensor[T] { return jvpMust(u.Threshold(fromFloat64[T](0.5), fromFloat64[T](-2.0))) }
		}},
		{"relu6", func() ([]*Tensor[T], []*Tensor[T], func() *Tensor[T]) {
			u, tu := mk(jvpU, 4), mk(jvpTU, 4)
			return []*Tensor[T]{u}, []*Tensor[T]{tu}, func() *Tensor[T] { return jvpMust(u.Relu6()) }
		}},
		{"prelu_tx", func() ([]*Tensor[T], []*Tensor[T], func() *Tensor[T]) {
			u, tu := mk(jvpU, 4), mk(jvpTU, 4)
			w := mk([]float64{0.25}, 1)
			return []*Tensor[T]{u}, []*Tensor[T]{tu}, func() *Tensor[T] { return jvpMust(u.PReLU(w)) }
		}},
		{"prelu_tw", func() ([]*Tensor[T], []*Tensor[T], func() *Tensor[T]) {
			u := mk(jvpU, 4)
			w, tw := mk([]float64{0.25}, 1), mk([]float64{0.3}, 1)
			return []*Tensor[T]{w}, []*Tensor[T]{tw}, func() *Tensor[T] { return jvpMust(u.PReLU(w)) }
		}},
		{"prelu_both", func() ([]*Tensor[T], []*Tensor[T], func() *Tensor[T]) {
			u, tu := mk(jvpU, 4), mk(jvpTU, 4)
			w, tw := mk([]float64{0.25}, 1), mk([]float64{0.3}, 1)
			return []*Tensor[T]{u, w}, []*Tensor[T]{tu, tw}, func() *Tensor[T] { return jvpMust(u.PReLU(w)) }
		}},
		{"mish", func() ([]*Tensor[T], []*Tensor[T], func() *Tensor[T]) {
			u, tu := mk(jvpU, 4), mk(jvpTU, 4)
			return []*Tensor[T]{u}, []*Tensor[T]{tu}, func() *Tensor[T] { return jvpMust(u.Mish()) }
		}},
		{"celu", func() ([]*Tensor[T], []*Tensor[T], func() *Tensor[T]) {
			u, tu := mk(jvpU, 4), mk(jvpTU, 4)
			return []*Tensor[T]{u}, []*Tensor[T]{tu},
				func() *Tensor[T] { return jvpMust(u.CELU(fromFloat64[T](1.5))) }
		}},
		{"elu", func() ([]*Tensor[T], []*Tensor[T], func() *Tensor[T]) {
			u, tu := mk(jvpU, 4), mk(jvpTU, 4)
			return []*Tensor[T]{u}, []*Tensor[T]{tu},
				func() *Tensor[T] { return jvpMust(u.ELU(fromFloat64[T](1.5))) }
		}},
		{"selu", func() ([]*Tensor[T], []*Tensor[T], func() *Tensor[T]) {
			u, tu := mk(jvpU, 4), mk(jvpTU, 4)
			return []*Tensor[T]{u}, []*Tensor[T]{tu}, func() *Tensor[T] { return jvpMust(u.Selu()) }
		}},
		{"glu", func() ([]*Tensor[T], []*Tensor[T], func() *Tensor[T]) {
			// 探针形态：1-D 六元（末维偶数半分）；f16 探针内核缺 → jvpTorchNA。
			a, ta := mk(jvpA, 6), mk(jvpTA, 6)
			return []*Tensor[T]{a}, []*Tensor[T]{ta}, func() *Tensor[T] { return jvpMust(a.GLU(-1)) }
		}},
		// 杂项二元/三元
		{"lerp", func() ([]*Tensor[T], []*Tensor[T], func() *Tensor[T]) {
			s, e, w := mk(jvpU, 4), mk(jvpV, 4), mk(jvpLW, 4)
			ts, te, tw := mk(jvpTU, 4), mk(jvpTV, 4), mk(jvpTLW, 4)
			return []*Tensor[T]{s, e, w}, []*Tensor[T]{ts, te, tw},
				func() *Tensor[T] { return jvpMust(Lerp(s, e, w)) }
		}},
		{"lerp_wconst", func() ([]*Tensor[T], []*Tensor[T], func() *Tensor[T]) {
			s, e := mk(jvpU, 4), mk(jvpV, 4)
			w := mk(jvpLW, 4)
			ts, te := mk(jvpTU, 4), mk(jvpTV, 4)
			return []*Tensor[T]{s, e}, []*Tensor[T]{ts, te},
				func() *Tensor[T] { return jvpMust(Lerp(s, e, w)) }
		}},
		{"hypot", func() ([]*Tensor[T], []*Tensor[T], func() *Tensor[T]) {
			a, b := mk(jvpU, 4), mk(jvpV, 4)
			ta, tb := mk(jvpTU, 4), mk(jvpTV, 4)
			return []*Tensor[T]{a, b}, []*Tensor[T]{ta, tb}, func() *Tensor[T] { return jvpMust(Hypot(a, b)) }
		}},
		{"xlogy", func() ([]*Tensor[T], []*Tensor[T], func() *Tensor[T]) {
			x, y := mk(jvpP1, 4), mk(jvpXY, 4)
			tx, ty := mk(jvpTP, 4), mk(jvpTXY, 4)
			return []*Tensor[T]{x, y}, []*Tensor[T]{tx, ty}, func() *Tensor[T] { return jvpMust(x.Xlogy(y)) }
		}},
		{"xlogy_ty", func() ([]*Tensor[T], []*Tensor[T], func() *Tensor[T]) {
			x := mk(jvpP1, 4)
			y, ty := mk(jvpXY, 4), mk(jvpTXY, 4)
			return []*Tensor[T]{y}, []*Tensor[T]{ty}, func() *Tensor[T] { return jvpMust(x.Xlogy(y)) }
		}},
		{"xlog1py", func() ([]*Tensor[T], []*Tensor[T], func() *Tensor[T]) {
			x, y := mk(jvpP1, 4), mk(jvpX1Y, 4)
			tx, ty := mk(jvpTP, 4), mk(jvpTX1Y, 4)
			return []*Tensor[T]{x, y}, []*Tensor[T]{tx, ty}, func() *Tensor[T] { return jvpMust(x.Xlog1py(y)) }
		}},
		{"xlog1py_ty", func() ([]*Tensor[T], []*Tensor[T], func() *Tensor[T]) {
			x := mk(jvpP1, 4)
			y, ty := mk(jvpX1Y, 4), mk(jvpTX1Y, 4)
			return []*Tensor[T]{y}, []*Tensor[T]{ty}, func() *Tensor[T] { return jvpMust(x.Xlog1py(y)) }
		}},
		{"addcdiv", func() ([]*Tensor[T], []*Tensor[T], func() *Tensor[T]) {
			i, t1, t2 := mk(jvpM, 4), mk(jvpU, 4), mk(jvpV, 4)
			ti, t1t, t2t := mk(jvpTINP, 4), mk(jvpTU, 4), mk(jvpTV, 4)
			return []*Tensor[T]{i, t1, t2}, []*Tensor[T]{ti, t1t, t2t},
				func() *Tensor[T] { return jvpMust(AddCDiv(i, t1, t2, fromFloat64[T](2.0))) }
		}},
		{"addcmul", func() ([]*Tensor[T], []*Tensor[T], func() *Tensor[T]) {
			i, t1, t2 := mk(jvpM, 4), mk(jvpU, 4), mk(jvpV, 4)
			ti, t1t, t2t := mk(jvpTINP, 4), mk(jvpTU, 4), mk(jvpTV, 4)
			return []*Tensor[T]{i, t1, t2}, []*Tensor[T]{ti, t1t, t2t},
				func() *Tensor[T] { return jvpMust(AddCMul(i, t1, t2, fromFloat64[T](2.0))) }
		}},
		{"fmod_ta", func() ([]*Tensor[T], []*Tensor[T], func() *Tensor[T]) {
			a, ta := mk(jvpFMA, 4), mk(jvpTFA, 4)
			b := mk(jvpFMB, 4)
			return []*Tensor[T]{a}, []*Tensor[T]{ta}, func() *Tensor[T] { return jvpMust(a.Fmod(b)) }
		}},
		{"fmod_tb", func() ([]*Tensor[T], []*Tensor[T], func() *Tensor[T]) {
			a := mk(jvpFMA, 4)
			b, tb := mk(jvpFMB, 4), mk(jvpTFB, 4)
			return []*Tensor[T]{b}, []*Tensor[T]{tb}, func() *Tensor[T] { return jvpMust(a.Fmod(b)) }
		}},
		{"remainder", func() ([]*Tensor[T], []*Tensor[T], func() *Tensor[T]) {
			a, b := mk(jvpFMA, 4), mk(jvpFMB, 4)
			ta, tb := mk(jvpTFA, 4), mk(jvpTFB, 4)
			return []*Tensor[T]{a, b}, []*Tensor[T]{ta, tb}, func() *Tensor[T] { return jvpMust(a.Remainder(b)) }
		}},
		{"remainder_tb", func() ([]*Tensor[T], []*Tensor[T], func() *Tensor[T]) {
			a := mk(jvpFMA, 4)
			b, tb := mk(jvpFMB, 4), mk(jvpTFB, 4)
			return []*Tensor[T]{b}, []*Tensor[T]{tb}, func() *Tensor[T] { return jvpMust(a.Remainder(b)) }
		}},
		// 索引/散射/嵌入（索引槽 int64 无切线，经闭包捕获）
		{"embedding", func() ([]*Tensor[T], []*Tensor[T], func() *Tensor[T]) {
			w, tw := mk(jvpEW, 4, 3), mk(jvpTEW, 4, 3)
			idx := jvpMust(tensorFrom(jvpEIDX, []int{4}))
			return []*Tensor[T]{w}, []*Tensor[T]{tw}, func() *Tensor[T] { return jvpMust(w.Embedding(idx)) }
		}},
		{"index_select", func() ([]*Tensor[T], []*Tensor[T], func() *Tensor[T]) {
			x, tx := mk(jvpA, 2, 3), mk(jvpTA, 2, 3)
			idx := jvpMust(tensorFrom(jvpIIDX, []int{3}))
			return []*Tensor[T]{x}, []*Tensor[T]{tx}, func() *Tensor[T] { return jvpMust(x.IndexSelect(1, idx)) }
		}},
		{"index_fill", func() ([]*Tensor[T], []*Tensor[T], func() *Tensor[T]) {
			x, tx := mk(jvpA, 2, 3), mk(jvpTA, 2, 3)
			idx := jvpMust(tensorFrom(jvpIFIDX, []int{1}))
			return []*Tensor[T]{x}, []*Tensor[T]{tx},
				func() *Tensor[T] { return jvpMust(IndexFill(x, 1, idx, fromFloat64[T](-5.0))) }
		}},
		{"masked_fill", func() ([]*Tensor[T], []*Tensor[T], func() *Tensor[T]) {
			x, tx := mk(jvpA, 2, 3), mk(jvpTA, 2, 3)
			mask := jvpMust(tensorFrom(jvpMF, []int{2, 3}))
			return []*Tensor[T]{x}, []*Tensor[T]{tx},
				func() *Tensor[T] { return jvpMust(x.MaskedFill(mask, fromFloat64[T](-2.0))) }
		}},
		{"index_add", func() ([]*Tensor[T], []*Tensor[T], func() *Tensor[T]) {
			x, s := mk(jvpA, 2, 3), mk(jvpSRC9, 3, 3)
			tx, ts := mk(jvpTA, 2, 3), mk(jvpTSRC9, 3, 3)
			idx := jvpMust(tensorFrom(jvpSAIDX, []int{3}))
			return []*Tensor[T]{x, s}, []*Tensor[T]{tx, ts},
				func() *Tensor[T] { return jvpMust(IndexAdd(x, 0, idx, s)) }
		}},
		{"index_add_ts", func() ([]*Tensor[T], []*Tensor[T], func() *Tensor[T]) {
			x := mk(jvpA, 2, 3)
			s, ts := mk(jvpSRC9, 3, 3), mk(jvpTSRC9, 3, 3)
			idx := jvpMust(tensorFrom(jvpSAIDX, []int{3}))
			return []*Tensor[T]{s}, []*Tensor[T]{ts},
				func() *Tensor[T] { return jvpMust(IndexAdd(x, 0, idx, s)) }
		}},
		{"scatter_add", func() ([]*Tensor[T], []*Tensor[T], func() *Tensor[T]) {
			x, s := mk(jvpA, 2, 3), mk(jvpSRC9, 3, 3)
			tx, ts := mk(jvpTA, 2, 3), mk(jvpTSRC9, 3, 3)
			idx := jvpMust(tensorFrom(jvpSAIDX, []int{3}))
			return []*Tensor[T]{x, s}, []*Tensor[T]{tx, ts},
				func() *Tensor[T] { return jvpMust(ScatterAdd(x, 0, idx, s)) }
		}},
		{"scatter_add_ts", func() ([]*Tensor[T], []*Tensor[T], func() *Tensor[T]) {
			x := mk(jvpA, 2, 3)
			s, ts := mk(jvpSRC9, 3, 3), mk(jvpTSRC9, 3, 3)
			idx := jvpMust(tensorFrom(jvpSAIDX, []int{3}))
			return []*Tensor[T]{s}, []*Tensor[T]{ts},
				func() *Tensor[T] { return jvpMust(ScatterAdd(x, 0, idx, s)) }
		}},
		{"gather", func() ([]*Tensor[T], []*Tensor[T], func() *Tensor[T]) {
			x, tx := mk(jvpA, 2, 3), mk(jvpTA, 2, 3)
			idx := jvpMust(tensorFrom(jvpGIDX, []int{2, 2}))
			return []*Tensor[T]{x}, []*Tensor[T]{tx}, func() *Tensor[T] { return jvpMust(x.Gather(1, idx)) }
		}},
		// 排序/唯一
		{"sort", func() ([]*Tensor[T], []*Tensor[T], func() *Tensor[T]) {
			x, tx := mk(jvpA, 2, 3), mk(jvpTA, 2, 3)
			return []*Tensor[T]{x}, []*Tensor[T]{tx},
				func() *Tensor[T] { v, _, err := x.Sort(1, false); return jvpMust(v, err) }
		}},
		{"mode", func() ([]*Tensor[T], []*Tensor[T], func() *Tensor[T]) {
			x, tx := mk(jvpMODEX, 4), mk(jvpTMODEX, 4)
			return []*Tensor[T]{x}, []*Tensor[T]{tx},
				func() *Tensor[T] { v, _, err := x.Mode(0); return jvpMust(v, err) }
		}},
		{"mode_dim1", func() ([]*Tensor[T], []*Tensor[T], func() *Tensor[T]) {
			x, tx := mk(jvpA, 2, 3), mk(jvpTA, 2, 3)
			return []*Tensor[T]{x}, []*Tensor[T]{tx},
				func() *Tensor[T] { v, _, err := x.Mode(1); return jvpMust(v, err) }
		}},
		{"kthvalue", func() ([]*Tensor[T], []*Tensor[T], func() *Tensor[T]) {
			x, tx := mk(jvpA, 2, 3), mk(jvpTA, 2, 3)
			return []*Tensor[T]{x}, []*Tensor[T]{tx},
				func() *Tensor[T] { v, _, err := x.KthValue(2, 1); return jvpMust(v, err) }
		}},
		// fold/unfold（线性索引重排）
		{"unfold", func() ([]*Tensor[T], []*Tensor[T], func() *Tensor[T]) {
			x, tx := mk(jvpA, 2, 3), mk(jvpTA, 2, 3)
			return []*Tensor[T]{x}, []*Tensor[T]{tx}, func() *Tensor[T] { return jvpMust(x.Unfold(1, 2, 1)) }
		}},
		{"fold", func() ([]*Tensor[T], []*Tensor[T], func() *Tensor[T]) {
			x, tx := mk(jvpFIN, 1, 8, 4), mk(jvpTFIN, 1, 8, 4)
			return []*Tensor[T]{x}, []*Tensor[T]{tx},
				func() *Tensor[T] {
					return jvpMust(Fold(x, []int{3, 3}, []int{2, 2}, []int{1, 1}, []int{0, 0}, []int{1, 1}))
				}
		}},
		// 池化/上采样（线性池 = 同算子作用于切线；max 系 = argmax gather）
		{"avgpool2d", func() ([]*Tensor[T], []*Tensor[T], func() *Tensor[T]) {
			x, tx := mk(jvpP16, 1, 1, 4, 4), mk(jvpTP16, 1, 1, 4, 4)
			return []*Tensor[T]{x}, []*Tensor[T]{tx},
				func() *Tensor[T] { return jvpMust(x.AvgPool2d([]int{2, 2}, []int{2, 2}, 0, 1, true)) }
		}},
		{"avgpool1d", func() ([]*Tensor[T], []*Tensor[T], func() *Tensor[T]) {
			x, tx := mk(jvpP6, 1, 1, 6), mk(jvpTP6, 1, 1, 6)
			return []*Tensor[T]{x}, []*Tensor[T]{tx},
				func() *Tensor[T] { return jvpMust(x.AvgPool1d([]int{2}, []int{2}, 0, true, false)) }
		}},
		{"avgpool3d", func() ([]*Tensor[T], []*Tensor[T], func() *Tensor[T]) {
			x, tx := mk(jvpP8, 1, 1, 2, 2, 2), mk(jvpTP8, 1, 1, 2, 2, 2)
			return []*Tensor[T]{x}, []*Tensor[T]{tx},
				func() *Tensor[T] { return jvpMust(x.AvgPool3d([]int{2, 2, 2}, []int{2, 2, 2}, 0, 1, true)) }
		}},
		{"maxpool2d", func() ([]*Tensor[T], []*Tensor[T], func() *Tensor[T]) {
			x, tx := mk(jvpP16, 1, 1, 4, 4), mk(jvpTP16, 1, 1, 4, 4)
			return []*Tensor[T]{x}, []*Tensor[T]{tx},
				func() *Tensor[T] { return jvpMust(x.MaxPool2d([]int{2, 2}, []int{2, 2}, 0, 1)) }
		}},
		{"maxpool2d_tie", func() ([]*Tensor[T], []*Tensor[T], func() *Tensor[T]) {
			x := mk([]float64{0.1, 0.9, 0.3, 0.9, 0.4, 0.2, 0.5, 0.7, 0.6, 0.8, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6}, 1, 1, 4, 4)
			tx := mk([]float64{1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16}, 1, 1, 4, 4)
			return []*Tensor[T]{x}, []*Tensor[T]{tx},
				func() *Tensor[T] { return jvpMust(x.MaxPool2d([]int{2, 2}, []int{2, 2}, 0, 1)) }
		}},
		{"maxpool1d", func() ([]*Tensor[T], []*Tensor[T], func() *Tensor[T]) {
			x, tx := mk(jvpP6, 1, 1, 6), mk(jvpTP6, 1, 1, 6)
			return []*Tensor[T]{x}, []*Tensor[T]{tx},
				func() *Tensor[T] { return jvpMust(x.MaxPool1d([]int{2}, []int{2}, 0, 1)) }
		}},
		{"maxpool3d", func() ([]*Tensor[T], []*Tensor[T], func() *Tensor[T]) {
			x, tx := mk(jvpP8, 1, 1, 2, 2, 2), mk(jvpTP8, 1, 1, 2, 2, 2)
			return []*Tensor[T]{x}, []*Tensor[T]{tx},
				func() *Tensor[T] { return jvpMust(x.MaxPool3d([]int{2, 2, 2}, []int{2, 2, 2}, 0, 1)) }
		}},
		{"adaptiveavgpool2d", func() ([]*Tensor[T], []*Tensor[T], func() *Tensor[T]) {
			x, tx := mk(jvpP20, 1, 1, 4, 5), mk(jvpTP20, 1, 1, 4, 5)
			return []*Tensor[T]{x}, []*Tensor[T]{tx},
				func() *Tensor[T] { return jvpMust(x.AdaptiveAvgPool2d(2, 3)) }
		}},
		{"adaptiveavgpool1d", func() ([]*Tensor[T], []*Tensor[T], func() *Tensor[T]) {
			x, tx := mk(jvpP6, 1, 1, 6), mk(jvpTP6, 1, 1, 6)
			return []*Tensor[T]{x}, []*Tensor[T]{tx},
				func() *Tensor[T] { return jvpMust(x.AdaptiveAvgPool1d(4)) }
		}},
		{"adaptiveavgpool3d", func() ([]*Tensor[T], []*Tensor[T], func() *Tensor[T]) {
			x, tx := mk(jvpP64, 1, 1, 4, 4, 4), mk(jvpTP64, 1, 1, 4, 4, 4)
			return []*Tensor[T]{x}, []*Tensor[T]{tx},
				func() *Tensor[T] { return jvpMust(x.AdaptiveAvgPool3d(2, 3, 3)) }
		}},
		{"adaptivemaxpool2d", func() ([]*Tensor[T], []*Tensor[T], func() *Tensor[T]) {
			x, tx := mk(jvpP20, 1, 1, 4, 5), mk(jvpTP20, 1, 1, 4, 5)
			return []*Tensor[T]{x}, []*Tensor[T]{tx},
				func() *Tensor[T] { return jvpMust(x.AdaptiveMaxPool2d(2, 3)) }
		}},
		{"adaptivemaxpool1d", func() ([]*Tensor[T], []*Tensor[T], func() *Tensor[T]) {
			x, tx := mk(jvpP6, 1, 1, 6), mk(jvpTP6, 1, 1, 6)
			return []*Tensor[T]{x}, []*Tensor[T]{tx},
				func() *Tensor[T] { v, _, err := x.AdaptiveMaxPool1dWithIndices(4); return jvpMust(v, err) }
		}},
		{"adaptivemaxpool3d", func() ([]*Tensor[T], []*Tensor[T], func() *Tensor[T]) {
			x, tx := mk(jvpP64, 1, 1, 4, 4, 4), mk(jvpTP64, 1, 1, 4, 4, 4)
			return []*Tensor[T]{x}, []*Tensor[T]{tx},
				func() *Tensor[T] { return jvpMust(x.AdaptiveMaxPool3d(2, 3, 3)) }
		}},
		{"upsample_nearest2d", func() ([]*Tensor[T], []*Tensor[T], func() *Tensor[T]) {
			x, tx := mk(jvpU23v, 1, 1, 2, 3), mk(jvpTX23, 1, 1, 2, 3)
			return []*Tensor[T]{x}, []*Tensor[T]{tx},
				func() *Tensor[T] { return jvpMust(x.UpsampleNearest2d(4, 6)) }
		}},
		{"upsample_nearest3d", func() ([]*Tensor[T], []*Tensor[T], func() *Tensor[T]) {
			x, tx := mk(jvpP8, 1, 1, 2, 2, 2), mk(jvpTP8, 1, 1, 2, 2, 2)
			return []*Tensor[T]{x}, []*Tensor[T]{tx},
				func() *Tensor[T] { return jvpMust(x.UpsampleNearest3d(3, 4, 4)) }
		}},
		{"upsample_nearest_exact3d", func() ([]*Tensor[T], []*Tensor[T], func() *Tensor[T]) {
			x, tx := mk(jvpP8, 1, 1, 2, 2, 2), mk(jvpTP8, 1, 1, 2, 2, 2)
			return []*Tensor[T]{x}, []*Tensor[T]{tx},
				func() *Tensor[T] { return jvpMust(x.UpsampleNearestExact3d(3, 4, 4)) }
		}},
		{"upsample_linear1d", func() ([]*Tensor[T], []*Tensor[T], func() *Tensor[T]) {
			x, tx := mk(jvpU4, 1, 1, 4), mk(jvpTU4, 1, 1, 4)
			return []*Tensor[T]{x}, []*Tensor[T]{tx},
				func() *Tensor[T] { return jvpMust(x.UpsampleLinear1d(7, false)) }
		}},
		{"upsample_linear1d_ac", func() ([]*Tensor[T], []*Tensor[T], func() *Tensor[T]) {
			x, tx := mk(jvpU4, 1, 1, 4), mk(jvpTU4, 1, 1, 4)
			return []*Tensor[T]{x}, []*Tensor[T]{tx},
				func() *Tensor[T] { return jvpMust(x.UpsampleLinear1d(7, true)) }
		}},
		{"upsample_bilinear2d", func() ([]*Tensor[T], []*Tensor[T], func() *Tensor[T]) {
			x, tx := mk(jvpU23v, 1, 1, 2, 3), mk(jvpTX23, 1, 1, 2, 3)
			return []*Tensor[T]{x}, []*Tensor[T]{tx},
				func() *Tensor[T] { return jvpMust(x.UpsampleBilinear2d(4, 5, false)) }
		}},
		{"upsample_trilinear3d", func() ([]*Tensor[T], []*Tensor[T], func() *Tensor[T]) {
			x, tx := mk(jvpP8, 1, 1, 2, 2, 2), mk(jvpTP8, 1, 1, 2, 2, 2)
			return []*Tensor[T]{x}, []*Tensor[T]{tx},
				func() *Tensor[T] { return jvpMust(x.UpsampleTrilinear(3, 4, 5, false)) }
		}},
		{"upsample_bicubic2d", func() ([]*Tensor[T], []*Tensor[T], func() *Tensor[T]) {
			x, tx := mk(jvpU23v, 1, 1, 2, 3), mk(jvpTX23, 1, 1, 2, 3)
			return []*Tensor[T]{x}, []*Tensor[T]{tx},
				func() *Tensor[T] { return jvpMust(x.UpsampleBicubic2d(4, 5, false)) }
		}},
		// conv/pad 家族（T4；探针 /tmp/opencode/probe_conv_jvp2.py——conv 对
		// x/w 双线性、bias 常数：切线 = 同几何重放 + bias 广播；pad 为线性
		// gather。torch.func.jvp 对全部 mode/groups 变体支持，f16 内核缺失
		// 仅 reflect/replicate pad（见 jvpTorchNA））。
		{"conv1d_tx_tb", func() ([]*Tensor[T], []*Tensor[T], func() *Tensor[T]) {
			x, w, b := mk(jvpC1X, 1, 2, 6), mk(jvpC1W, 3, 2, 3), mk(jvpC1B, 3)
			tx, tb := mk(jvpC1TX, 1, 2, 6), mk(jvpC1TB, 3)
			return []*Tensor[T]{x, b}, []*Tensor[T]{tx, tb},
				func() *Tensor[T] { return jvpMust(Conv1d(x, w, b, 1, 0, 1, 1)) }
		}},
		{"conv1d_tx", func() ([]*Tensor[T], []*Tensor[T], func() *Tensor[T]) {
			x, w := mk(jvpC1X, 1, 2, 6), mk(jvpC1W, 3, 2, 3)
			tx := mk(jvpC1TX, 1, 2, 6)
			return []*Tensor[T]{x}, []*Tensor[T]{tx},
				func() *Tensor[T] { return jvpMust(Conv1d(x, w, nil, 2, 1, 1, 1)) }
		}},
		{"conv1d_tw", func() ([]*Tensor[T], []*Tensor[T], func() *Tensor[T]) {
			x, w := mk(jvpC1X, 1, 2, 6), mk(jvpC1W, 3, 2, 3)
			tw := mk(jvpC1TW, 3, 2, 3)
			z := mk(make([]float64, 12), 1, 2, 6)
			return []*Tensor[T]{x, w}, []*Tensor[T]{z, tw},
				func() *Tensor[T] { return jvpMust(Conv1d(x, w, nil, 2, 1, 1, 1)) }
		}},
		{"conv1d_tb", func() ([]*Tensor[T], []*Tensor[T], func() *Tensor[T]) {
			x, w, b := mk(jvpC1X, 1, 2, 6), mk(jvpC1W, 3, 2, 3), mk(jvpC1B, 3)
			tb := mk(jvpC1TB, 3)
			return []*Tensor[T]{b}, []*Tensor[T]{tb},
				func() *Tensor[T] { return jvpMust(Conv1d(x, w, b, 1, 0, 1, 1)) }
		}},
		{"conv1d_tx_tw", func() ([]*Tensor[T], []*Tensor[T], func() *Tensor[T]) {
			x, w := mk(jvpC1X, 1, 2, 6), mk(jvpC1W, 3, 2, 3)
			tx, tw := mk(jvpC1TX, 1, 2, 6), mk(jvpC1TW, 3, 2, 3)
			return []*Tensor[T]{x, w}, []*Tensor[T]{tx, tw},
				func() *Tensor[T] { return jvpMust(Conv1d(x, w, nil, 1, 0, 1, 1)) }
		}},
		{"conv1d_g2_tx_tw", func() ([]*Tensor[T], []*Tensor[T], func() *Tensor[T]) {
			x, w := mk(jvpC1GX, 1, 4, 6), mk(jvpC1GW, 4, 2, 3)
			tx, tw := mk(jvpC1GTX, 1, 4, 6), mk(jvpC1GTW, 4, 2, 3)
			return []*Tensor[T]{x, w}, []*Tensor[T]{tx, tw},
				func() *Tensor[T] { return jvpMust(Conv1d(x, w, nil, 1, 0, 1, 2)) }
		}},
		{"conv1d_g2_tx", func() ([]*Tensor[T], []*Tensor[T], func() *Tensor[T]) {
			x, w := mk(jvpC1GX, 1, 4, 6), mk(jvpC1GW, 4, 2, 3)
			tx := mk(jvpC1GTX, 1, 4, 6)
			return []*Tensor[T]{x}, []*Tensor[T]{tx},
				func() *Tensor[T] { return jvpMust(Conv1d(x, w, nil, 1, 0, 1, 2)) }
		}},
		{"conv2d_tx_tw", func() ([]*Tensor[T], []*Tensor[T], func() *Tensor[T]) {
			x, w := mk(jvpC2X, 1, 2, 4, 5), mk(jvpC2W, 3, 2, 3, 3)
			tx, tw := mk(jvpC2TX, 1, 2, 4, 5), mk(jvpC2TW, 3, 2, 3, 3)
			return []*Tensor[T]{x, w}, []*Tensor[T]{tx, tw},
				func() *Tensor[T] { return jvpMust(Conv2d(x, w, nil, []int{2, 1}, []int{1, 1}, []int{1, 2}, 1)) }
		}},
		{"conv2d_tx", func() ([]*Tensor[T], []*Tensor[T], func() *Tensor[T]) {
			x, w := mk(jvpC2X, 1, 2, 4, 5), mk(jvpC2W, 3, 2, 3, 3)
			tx := mk(jvpC2TX, 1, 2, 4, 5)
			return []*Tensor[T]{x}, []*Tensor[T]{tx},
				func() *Tensor[T] { return jvpMust(Conv2d(x, w, nil, []int{2, 1}, []int{1, 1}, []int{1, 2}, 1)) }
		}},
		{"conv2d_tw", func() ([]*Tensor[T], []*Tensor[T], func() *Tensor[T]) {
			x, w := mk(jvpC2X, 1, 2, 4, 5), mk(jvpC2W, 3, 2, 3, 3)
			tw := mk(jvpC2TW, 3, 2, 3, 3)
			z := mk(make([]float64, 40), 1, 2, 4, 5)
			return []*Tensor[T]{x, w}, []*Tensor[T]{z, tw},
				func() *Tensor[T] { return jvpMust(Conv2d(x, w, nil, []int{2, 1}, []int{1, 1}, []int{1, 2}, 1)) }
		}},
		{"conv2d_same_tx", func() ([]*Tensor[T], []*Tensor[T], func() *Tensor[T]) {
			x, w := mk(jvpC2X, 1, 2, 4, 5), mk(jvpC2W, 3, 2, 3, 3)
			tx := mk(jvpC2TX, 1, 2, 4, 5)
			return []*Tensor[T]{x}, []*Tensor[T]{tx},
				func() *Tensor[T] { return jvpMust(Conv2dPaddingMode(x, w, nil, []int{1, 1}, "same", []int{1, 1}, 1)) }
		}},
		{"conv2d_g2_tx_tw", func() ([]*Tensor[T], []*Tensor[T], func() *Tensor[T]) {
			x, w := mk(jvpC2GX, 1, 4, 2, 2), mk(jvpC2GW, 4, 2, 2, 2)
			tx, tw := mk(jvpC2GTX, 1, 4, 2, 2), mk(jvpC2GTW, 4, 2, 2, 2)
			return []*Tensor[T]{x, w}, []*Tensor[T]{tx, tw},
				func() *Tensor[T] { return jvpMust(Conv2d(x, w, nil, []int{1, 1}, []int{0, 0}, []int{1, 1}, 2)) }
		}},
		{"conv3d_tx_tw", func() ([]*Tensor[T], []*Tensor[T], func() *Tensor[T]) {
			x, w := mk(jvpC3X, 1, 2, 2, 2, 2), mk(jvpC3W, 3, 2, 2, 2, 2)
			tx, tw := mk(jvpC3TX, 1, 2, 2, 2, 2), mk(jvpC3TW, 3, 2, 2, 2, 2)
			return []*Tensor[T]{x, w}, []*Tensor[T]{tx, tw},
				func() *Tensor[T] {
					return jvpMust(Conv3d(x, w, nil, []int{1, 1, 1}, []int{1, 1, 1}, []int{1, 1, 1}, 1))
				}
		}},
		{"conv3d_tx", func() ([]*Tensor[T], []*Tensor[T], func() *Tensor[T]) {
			x, w := mk(jvpC3X, 1, 2, 2, 2, 2), mk(jvpC3W, 3, 2, 2, 2, 2)
			tx := mk(jvpC3TX, 1, 2, 2, 2, 2)
			return []*Tensor[T]{x}, []*Tensor[T]{tx},
				func() *Tensor[T] {
					return jvpMust(Conv3d(x, w, nil, []int{1, 1, 1}, []int{1, 1, 1}, []int{1, 1, 1}, 1))
				}
		}},
		// conv_tbc（time-major 薄壳）jvp：节点对 out 线性，切线 = 同物化
		// 作用于切线；torch 探针 p10/p14（conv1d permute 复合 fwd-AD，
		// conv_tbc 自身无 forward 公式）2026-12 钉值。
		{"convtbc_tx_tw_tb", func() ([]*Tensor[T], []*Tensor[T], func() *Tensor[T]) {
			x := mk([]float64{0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11}, 2, 2, 3)
			w := mk([]float64{1, 0, 0, 1, 1, 1, 1, 0, 1, 1, 0, 1}, 2, 3, 2)
			b := mk([]float64{0.1, 0.2}, 2)
			vx := mk([]float64{1, 2, 3, 4, 1, 2, 3, 4, 1, 2, 3, 4}, 2, 2, 3)
			vw := mk([]float64{0.5, 1, 1, 0.5, 0.5, 0.5, 1, 0.5, 1, 1, 0.5, 1}, 2, 3, 2)
			vb := mk([]float64{1, 2}, 2)
			return []*Tensor[T]{x, w, b}, []*Tensor[T]{vx, vw, vb},
				func() *Tensor[T] { return jvpMust(ConvTBC(x, w, b, 1)) }
		}},
		// _conv_depthwise3d（Conv3d groups=inC 薄壳）：切线经 Conv3d 规则
		// 免费；torch 探针 p10/p14（conv3d g=inC 复合 fwd-AD）钉值。
		{"depthwise3d_tx_tw", func() ([]*Tensor[T], []*Tensor[T], func() *Tensor[T]) {
			x := mk([]float64{
				0, 1, 2, 3, 4, 5, 6, 7,
				8, 9, 10, 11, 12, 13, 14, 15,
				16, 17, 18, 19, 20, 21, 22, 23,
			}, 1, 2, 3, 2, 2)
			w := mk([]float64{1, 2, 3, 4, 5, 6, 7, 8}, 2, 1, 1, 2, 2)
			vx := mk([]float64{
				1, 2, 3, 4, 5, 1, 2, 3,
				4, 5, 1, 2, 3, 4, 5, 1,
				2, 3, 4, 5, 1, 2, 3, 4,
			}, 1, 2, 3, 2, 2)
			vw := mk([]float64{0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5}, 2, 1, 1, 2, 2)
			return []*Tensor[T]{x, w}, []*Tensor[T]{vx, vw},
				func() *Tensor[T] {
					return jvpMust(ConvDepthwise3d(x, w, nil, []int{1, 1, 1}, []int{0, 0, 0}, []int{1, 1, 1}))
				}
		}},
		{"convt1d_tx_tw", func() ([]*Tensor[T], []*Tensor[T], func() *Tensor[T]) {
			x, w := mk(jvpCT1X, 1, 3, 5), mk(jvpCT1W, 3, 4, 3)
			tx, tw := mk(jvpCT1TX, 1, 3, 5), mk(jvpCT1TW, 3, 4, 3)
			return []*Tensor[T]{x, w}, []*Tensor[T]{tx, tw},
				func() *Tensor[T] { return jvpMust(ConvTranspose1d(x, w, nil, 2, 1, 1, 0, 1)) }
		}},
		{"convt1d_tx", func() ([]*Tensor[T], []*Tensor[T], func() *Tensor[T]) {
			x, w := mk(jvpCT1X, 1, 3, 5), mk(jvpCT1W, 3, 4, 3)
			tx := mk(jvpCT1TX, 1, 3, 5)
			return []*Tensor[T]{x}, []*Tensor[T]{tx},
				func() *Tensor[T] { return jvpMust(ConvTranspose1d(x, w, nil, 2, 1, 1, 0, 1)) }
		}},
		{"convt1d_g2_tx_tw", func() ([]*Tensor[T], []*Tensor[T], func() *Tensor[T]) {
			x, w := mk(jvpCT1GX, 1, 4, 3), mk(jvpCT1GW, 4, 3, 2)
			tx, tw := mk(jvpCT1GTX, 1, 4, 3), mk(jvpCT1GTW, 4, 3, 2)
			return []*Tensor[T]{x, w}, []*Tensor[T]{tx, tw},
				func() *Tensor[T] { return jvpMust(ConvTranspose1d(x, w, nil, 1, 0, 1, 0, 2)) }
		}},
		{"convt2d_tx_tw", func() ([]*Tensor[T], []*Tensor[T], func() *Tensor[T]) {
			x, w := mk(jvpCT2X, 1, 3, 4, 4), mk(jvpCT2W, 3, 4, 2, 2)
			tx, tw := mk(jvpCT2TX, 1, 3, 4, 4), mk(jvpCT2TW, 3, 4, 2, 2)
			return []*Tensor[T]{x, w}, []*Tensor[T]{tx, tw},
				func() *Tensor[T] {
					return jvpMust(ConvTranspose2d(x, w, nil, []int{2, 2}, []int{1, 1}, []int{1, 1}, []int{1, 1}, 1))
				}
		}},
		{"convt2d_tx", func() ([]*Tensor[T], []*Tensor[T], func() *Tensor[T]) {
			x, w := mk(jvpCT2X, 1, 3, 4, 4), mk(jvpCT2W, 3, 4, 2, 2)
			tx := mk(jvpCT2TX, 1, 3, 4, 4)
			return []*Tensor[T]{x}, []*Tensor[T]{tx},
				func() *Tensor[T] {
					return jvpMust(ConvTranspose2d(x, w, nil, []int{2, 2}, []int{1, 1}, []int{1, 1}, []int{1, 1}, 1))
				}
		}},
		{"convt2d_g2_tx_tw", func() ([]*Tensor[T], []*Tensor[T], func() *Tensor[T]) {
			x, w := mk(jvpC2GX, 1, 4, 2, 2), mk(jvpCT2GW, 4, 3, 2, 2)
			tx, tw := mk(jvpC2GTX, 1, 4, 2, 2), mk(jvpCT2GTW, 4, 3, 2, 2)
			return []*Tensor[T]{x, w}, []*Tensor[T]{tx, tw},
				func() *Tensor[T] {
					return jvpMust(ConvTranspose2d(x, w, nil, []int{1, 1}, []int{0, 0}, []int{0, 0}, []int{1, 1}, 2))
				}
		}},
		{"convt3d_tx_tw", func() ([]*Tensor[T], []*Tensor[T], func() *Tensor[T]) {
			x, w := mk(jvpCT3X, 1, 2, 2, 2, 2), mk(jvpCT3W, 2, 3, 2, 2, 2)
			tx, tw := mk(jvpCT3TX, 1, 2, 2, 2, 2), mk(jvpCT3TW, 2, 3, 2, 2, 2)
			return []*Tensor[T]{x, w}, []*Tensor[T]{tx, tw},
				func() *Tensor[T] {
					return jvpMust(ConvTranspose3d(x, w, nil, []int{1, 1, 1}, []int{1, 1, 1}, []int{0, 0, 0}, []int{1, 1, 1}, 1))
				}
		}},
		{"pad_reflect_tx", func() ([]*Tensor[T], []*Tensor[T], func() *Tensor[T]) {
			x, tx := mk(jvpPX16, 1, 1, 4, 4), mk(jvpTPX16, 1, 1, 4, 4)
			return []*Tensor[T]{x}, []*Tensor[T]{tx},
				func() *Tensor[T] { return jvpMust(_PadEnum(x, []int{1, 1, 1, 1}, padReflect, zeroTyped[T]())) }
		}},
		{"pad_circular_tx", func() ([]*Tensor[T], []*Tensor[T], func() *Tensor[T]) {
			x, tx := mk(jvpPX16, 1, 1, 4, 4), mk(jvpTPX16, 1, 1, 4, 4)
			return []*Tensor[T]{x}, []*Tensor[T]{tx},
				func() *Tensor[T] { return jvpMust(_PadEnum(x, []int{1, 1, 1, 1}, padCircular, zeroTyped[T]())) }
		}},
		{"pad_replicate_tx", func() ([]*Tensor[T], []*Tensor[T], func() *Tensor[T]) {
			x, tx := mk(jvpPX16, 1, 1, 4, 4), mk(jvpTPX16, 1, 1, 4, 4)
			return []*Tensor[T]{x}, []*Tensor[T]{tx},
				func() *Tensor[T] { return jvpMust(_PadEnum(x, []int{1, 1, 1, 1}, padReplicate, zeroTyped[T]())) }
		}},
		{"pad_constant_tx", func() ([]*Tensor[T], []*Tensor[T], func() *Tensor[T]) {
			x, tx := mk(jvpPX16, 1, 1, 4, 4), mk(jvpTPX16, 1, 1, 4, 4)
			return []*Tensor[T]{x}, []*Tensor[T]{tx},
				func() *Tensor[T] { return jvpMust(_PadEnum(x, []int{1, 1, 1, 1}, padConstant, zeroTyped[T]())) }
		}},
		// --- JVP 第三批小件（探针 /tmp/opencode/jvp_s3_*.py 逐 case 一致；
		// NA 列沿 jvpTorchNA）---
		{"maximum_nan", func() ([]*Tensor[T], []*Tensor[T], func() *Tensor[T]) {
			x, y := mk(jvpNanX, 4), mk(jvpNanY, 4)
			tx, ty := mk(jvpTU, 4), mk(jvpTV, 4)
			return []*Tensor[T]{x, y}, []*Tensor[T]{tx, ty}, func() *Tensor[T] { return jvpMust(x.Maximum(y)) }
		}},
		{"minimum_nan", func() ([]*Tensor[T], []*Tensor[T], func() *Tensor[T]) {
			x, y := mk(jvpNanX, 4), mk(jvpNanY, 4)
			tx, ty := mk(jvpTU, 4), mk(jvpTV, 4)
			return []*Tensor[T]{x, y}, []*Tensor[T]{tx, ty}, func() *Tensor[T] { return jvpMust(x.Minimum(y)) }
		}},
		{"leakyrelu02", func() ([]*Tensor[T], []*Tensor[T], func() *Tensor[T]) {
			x, tx := mk(jvpU, 4), mk(jvpTU, 4)
			return []*Tensor[T]{x}, []*Tensor[T]{tx},
				func() *Tensor[T] { return jvpMust(x.LeakyReLU(fromFloat64[T](0.2))) }
		}},
		{"geluapprox", func() ([]*Tensor[T], []*Tensor[T], func() *Tensor[T]) {
			x, tx := mk(jvpU, 4), mk(jvpTU, 4)
			return []*Tensor[T]{x}, []*Tensor[T]{tx},
				func() *Tensor[T] { return jvpMust(x.GELUApprox("tanh")) }
		}},
		{"cumprod", func() ([]*Tensor[T], []*Tensor[T], func() *Tensor[T]) {
			a, ta := mk(jvpA, 2, 3), mk(jvpTA, 2, 3)
			return []*Tensor[T]{a}, []*Tensor[T]{ta}, func() *Tensor[T] { return jvpMust(a.CumProd(1)) }
		}},
		{"cumprod_dim0", func() ([]*Tensor[T], []*Tensor[T], func() *Tensor[T]) {
			a, ta := mk(jvpA, 2, 3), mk(jvpTA, 2, 3)
			return []*Tensor[T]{a}, []*Tensor[T]{ta}, func() *Tensor[T] { return jvpMust(a.CumProd(0)) }
		}},
		{"cumprod_zero", func() ([]*Tensor[T], []*Tensor[T], func() *Tensor[T]) {
			a, ta := mk(jvpZLane, 2, 3), mk(jvpTA, 2, 3)
			return []*Tensor[T]{a}, []*Tensor[T]{ta}, func() *Tensor[T] { return jvpMust(a.CumProd(1)) }
		}},
		{"cumprod_zero2", func() ([]*Tensor[T], []*Tensor[T], func() *Tensor[T]) {
			a, ta := mk(jvpZL2, 1, 3), mk(jvpTA[:3], 1, 3)
			return []*Tensor[T]{a}, []*Tensor[T]{ta}, func() *Tensor[T] { return jvpMust(a.CumProd(1)) }
		}},
		{"renorm_pass", func() ([]*Tensor[T], []*Tensor[T], func() *Tensor[T]) {
			a, ta := mk(jvpA[:3], 1, 3), mk(jvpTA[:3], 1, 3)
			return []*Tensor[T]{a}, []*Tensor[T]{ta},
				func() *Tensor[T] { return jvpMust(a.Renorm(1, 1, 2.0)) }
		}},
		{"renorm_scale", func() ([]*Tensor[T], []*Tensor[T], func() *Tensor[T]) {
			a, ta := mk(jvpA[:3], 1, 3), mk(jvpTA[:3], 1, 3)
			return []*Tensor[T]{a}, []*Tensor[T]{ta},
				func() *Tensor[T] { return jvpMust(a.Renorm(1, 1, 1.0)) }
		}},
		{"renorm_scale2", func() ([]*Tensor[T], []*Tensor[T], func() *Tensor[T]) {
			a, ta := mk(jvpA, 2, 3), mk(jvpTA, 2, 3)
			return []*Tensor[T]{a}, []*Tensor[T]{ta},
				func() *Tensor[T] { return jvpMust(a.Renorm(2, 1, 1.0)) }
		}},
		{"dist_p2", func() ([]*Tensor[T], []*Tensor[T], func() *Tensor[T]) {
			x, y := mk(jvpA, 2, 3), mk(jvpB, 2, 3)
			tx, ty := mk(jvpTA, 2, 3), mk(jvpTB, 2, 3)
			return []*Tensor[T]{x, y}, []*Tensor[T]{tx, ty},
				func() *Tensor[T] { return jvpMust(x.Dist(y, 2)) }
		}},
		{"bce_logits", func() ([]*Tensor[T], []*Tensor[T], func() *Tensor[T]) {
			x, y := mk(jvpU, 4), mk(jvpV, 4)
			tx, ty := mk(jvpTU, 4), mk(jvpTV, 4)
			return []*Tensor[T]{x, y}, []*Tensor[T]{tx, ty},
				func() *Tensor[T] { return jvpMust(BceWithLogitsLoss(x, y, ReduceMean)) }
		}},
		{"smoothl1", func() ([]*Tensor[T], []*Tensor[T], func() *Tensor[T]) {
			x, y := mk(jvpU, 4), mk(jvpV, 4)
			tx, ty := mk(jvpTU, 4), mk(jvpTV, 4)
			return []*Tensor[T]{x, y}, []*Tensor[T]{tx, ty},
				func() *Tensor[T] { return jvpMust(SmoothL1Loss(x, y, 0.5, ReduceMean)) }
		}},
		{"huber", func() ([]*Tensor[T], []*Tensor[T], func() *Tensor[T]) {
			x, y := mk(jvpU, 4), mk(jvpV, 4)
			tx, ty := mk(jvpTU, 4), mk(jvpTV, 4)
			return []*Tensor[T]{x, y}, []*Tensor[T]{tx, ty},
				func() *Tensor[T] { return jvpMust(HuberLoss(x, y, 0.5, ReduceNone)) }
		}},
		{"kl_div", func() ([]*Tensor[T], []*Tensor[T], func() *Tensor[T]) {
			x, y := mk(jvpKLX, 4), mk(jvpKLY, 4)
			tx, tz := mk(jvpKLTX, 4), mk(jvpOnes, 4)
			tz, zerr := tz.MulS(zeroTyped[T]())
			if zerr != nil {
				panic(zerr)
			}
			return []*Tensor[T]{x, y}, []*Tensor[T]{tx, tz},
				func() *Tensor[T] { return jvpMust(KLDiv(x, y, "mean")) }
		}},
		{"margin_rank", func() ([]*Tensor[T], []*Tensor[T], func() *Tensor[T]) {
			x1, x2, tg := mk(jvpU, 4), mk(jvpV, 4), mk(jvpMRT, 4)
			tx1, tx2 := mk(jvpTU, 4), mk(jvpTV, 4)
			return []*Tensor[T]{x1, x2}, []*Tensor[T]{tx1, tx2},
				func() *Tensor[T] { return jvpMust(MarginRankingLoss(x1, x2, tg, 0.5, ReduceMean)) }
		}},
		{"cosine_emb", func() ([]*Tensor[T], []*Tensor[T], func() *Tensor[T]) {
			a, b, ct := mk(jvpA, 2, 3), mk(jvpB, 2, 3), mk(jvpCT, 2)
			ta, tb := mk(jvpTA, 2, 3), mk(jvpTB, 2, 3)
			return []*Tensor[T]{a, b}, []*Tensor[T]{ta, tb},
				func() *Tensor[T] { return jvpMust(CosineEmbeddingLoss(a, b, ct, 0.5, ReduceMean)) }
		}},
		{"triplet", func() ([]*Tensor[T], []*Tensor[T], func() *Tensor[T]) {
			a, p, n := mk(jvpA, 2, 3), mk(jvpB, 2, 3), mk(jvpNEG6, 2, 3)
			ta, tp, tn := mk(jvpTA, 2, 3), mk(jvpTB, 2, 3), mk(jvpTNEG6, 2, 3)
			return []*Tensor[T]{a, p, n}, []*Tensor[T]{ta, tp, tn},
				func() *Tensor[T] { return jvpMust(TripletMarginLoss(a, p, n, 0.5, 2, false, ReduceMean)) }
		}},
		{"sp_i0", func() ([]*Tensor[T], []*Tensor[T], func() *Tensor[T]) {
			x, tx := mk(jvpU, 4), mk(jvpTU, 4)
			return []*Tensor[T]{x}, []*Tensor[T]{tx}, func() *Tensor[T] { return jvpMust(x.I0()) }
		}},
		{"sp_i0e", func() ([]*Tensor[T], []*Tensor[T], func() *Tensor[T]) {
			x, tx := mk(jvpU, 4), mk(jvpTU, 4)
			return []*Tensor[T]{x}, []*Tensor[T]{tx}, func() *Tensor[T] { return jvpMust(x.I0e()) }
		}},
		{"sp_i1", func() ([]*Tensor[T], []*Tensor[T], func() *Tensor[T]) {
			x, tx := mk(jvpU, 4), mk(jvpTU, 4)
			return []*Tensor[T]{x}, []*Tensor[T]{tx}, func() *Tensor[T] { return jvpMust(x.I1()) }
		}},
		{"sp_i1e", func() ([]*Tensor[T], []*Tensor[T], func() *Tensor[T]) {
			x, tx := mk(jvpU, 4), mk(jvpTU, 4)
			return []*Tensor[T]{x}, []*Tensor[T]{tx}, func() *Tensor[T] { return jvpMust(x.I1e()) }
		}},
		{"sp_digamma", func() ([]*Tensor[T], []*Tensor[T], func() *Tensor[T]) {
			x, tx := mk(jvpU, 4), mk(jvpTU, 4)
			return []*Tensor[T]{x}, []*Tensor[T]{tx}, func() *Tensor[T] { return jvpMust(x.Digamma()) }
		}},
		{"sp_trigamma", func() ([]*Tensor[T], []*Tensor[T], func() *Tensor[T]) {
			x, tx := mk(jvpU, 4), mk(jvpTU, 4)
			return []*Tensor[T]{x}, []*Tensor[T]{tx}, func() *Tensor[T] { return jvpMust(x.Trigamma()) }
		}},
		{"sp_polygamma", func() ([]*Tensor[T], []*Tensor[T], func() *Tensor[T]) {
			x, tx := mk(jvpU, 4), mk(jvpTU, 4)
			return []*Tensor[T]{x}, []*Tensor[T]{tx}, func() *Tensor[T] { return jvpMust(x.Polygamma(1)) }
		}},
		{"sp_polygamma2", func() ([]*Tensor[T], []*Tensor[T], func() *Tensor[T]) {
			x, tx := mk(jvpU, 4), mk(jvpTU, 4)
			return []*Tensor[T]{x}, []*Tensor[T]{tx}, func() *Tensor[T] { return jvpMust(x.Polygamma(2)) }
		}},
		{"sp_ndtri", func() ([]*Tensor[T], []*Tensor[T], func() *Tensor[T]) {
			x, tx := mk(jvpC01, 4), mk(jvpTU, 4)
			return []*Tensor[T]{x}, []*Tensor[T]{tx}, func() *Tensor[T] { return jvpMust(x.Ndtri()) }
		}},
	}
}

// jvpOnes3x3x3 flattens the bilinear weight tangent (all ones).
func jvpOnes3x3x3() []float64 {
	out := make([]float64, 18)
	for i := range out {
		out[i] = 1
	}
	return out
}

func runJvpPinCases[T DType](t *testing.T, tag string, tolFor func(want float64) float64) {
	t.Helper()
	for _, c := range jvpCases[T]() {
		if jvpTorchNA[c.name][tag] {
			continue
		}
		ins, tans, fn := c.build()
		out, tan, err := Jvp[T](fn, ins, tans)
		if err != nil {
			t.Fatalf("%s/%s: %v", tag, c.name, err)
		}
		if out == nil || tan == nil {
			t.Fatalf("%s/%s: nil result", tag, c.name)
		}
		want := jvpPins[c.name][tag]
		if len(want) == 0 {
			t.Fatalf("%s/%s: no %s pin", tag, c.name, tag)
		}
		got := flatFloats(tan)
		if len(got) != len(want) {
			t.Fatalf("%s/%s: tangent numel %d, want %d", tag, c.name, len(got), len(want))
		}
		for i := range got {
			// 特例容差（jvpTol：gotorch 特殊函数内核与 torch 的近似差，
			// 1e-12 钉值纪律仅对多项式/初等内核成立——i1e_pins 1e-6 绝对
			// 先例；值为 {abs 下限, rel·|want| 系数}，取 max）。
			tol := tolFor(want[i])
			if tv, ok := jvpTol[c.name][tag]; ok {
				if r := math.Max(tv.abs, tv.rel*math.Abs(want[i])); r > tol {
					tol = r
				}
			}
			if d := math.Abs(got[i] - want[i]); !(d <= tol) {
				t.Fatalf("%s/%s: tan[%d]=%v want %v (d %v > tol %v)", tag, c.name, i, got[i], want[i], d, tol)
			}
		}
	}
}

// jvpTolCase 是 special 域特例容差（abs/rel 双下限）。
type jvpTolCase struct {
	abs float64
	rel float64
}

// jvpTol 逐 case 特例容差：fnI0/fnI1/fnI1e/digamma/polygammaK/ndtri 内核
// vs torch 的近似差（f64 A&S/渐近内核 ~3e-8 绝对 / ~2e-6 相对，1e-12 钉值
// 纪律不适用；f32/f16 为 torch 自身 half/f32 内核对 f64 的内核噪声
// ~1e-6 相对——gotorch 走 f64 忠实 RNE，探针钉值取 torch 内核原值；
// i1e_pins 1e-6 绝对先例同源）。
var jvpTol = map[string]map[string]jvpTolCase{
	"sp_i0":         {"f64": {abs: 1e-7, rel: 2e-7}},
	"sp_i0e":        {"f64": {abs: 1e-7, rel: 1e-6}},
	"sp_i1":         {"f64": {abs: 1e-7, rel: 1e-6}},
	"sp_i1e":        {"f64": {abs: 1e-7, rel: 1e-5}},
	"sp_digamma":    {"f64": {abs: 1e-8, rel: 1e-9}, "f32": {abs: 5e-5, rel: 1e-6}, "f16": {abs: 0.05, rel: 1e-3}},
	"sp_trigamma":   {"f64": {abs: 1e-7, rel: 1e-6}, "f32": {abs: 5e-4, rel: 1e-6}, "f16": {abs: 1.0, rel: 3e-3}},
	"sp_polygamma":  {"f64": {abs: 1e-7, rel: 1e-6}, "f32": {abs: 5e-4, rel: 1e-6}, "f16": {abs: 1.0, rel: 3e-3}},
	"sp_polygamma2": {"f64": {abs: 1e-6, rel: 1e-6}, "f32": {abs: 1e-2, rel: 1e-6}, "f16": {abs: 20, rel: 4e-3}},
	"sp_ndtri":      {"f64": {abs: 1e-7, rel: 1e-6}},
}

func constTol(tol float64) func(float64) float64 { return func(float64) float64 { return tol } }

// jvpTorchNA：torch 探针自身报错的 case×tag（CPU mse_backward 内核不支持
// Half："mse_backward_cpu_out not implemented for 'Half'"）；gotorch 组合
// 路径（Sub→Mul→reduceLoss）对 half 可用，无钉可比故跳过。大宗扩展段：
// glu/avgpool3d/adaptive_max_pool3d 的 half 探针内核同样缺失（探针
// "not implemented for 'Half'"）——gotorch 规则走 backward 同核公式，无钉
// 可比故跳过。
var jvpTorchNA = map[string]map[string]bool{
	"mseloss":           {"f16": true},
	"glu":               {"f16": true},
	"avgpool3d":         {"f16": true},
	"adaptivemaxpool3d": {"f16": true},
	// conv/pad 段：torch CPU reflect/replicate pad 无 half 内核（探针
	// "not implemented for 'Half'"，_PadEnum half 守卫同型）。
	"pad_reflect_tx":   {"f16": true},
	"pad_replicate_tx": {"f16": true},
	// JVP 第三批小件：smoothl1 half backward 内核缺失（探针
	// "smooth_l1_backward_cpu_out not implemented for 'Half'"）；special 域
	// i0/i0e/i1/i1e/ndtri 的 half jvp 经 i1/i1e/ndtri half 内核（探针
	// "not implemented for 'Half'"）。
	"smoothl1": {"f16": true},
	"sp_i0":    {"f16": true},
	"sp_i0e":   {"f16": true},
	"sp_i1":    {"f16": true},
	"sp_i1e":   {"f16": true},
	"sp_ndtri": {"f16": true},
}

func TestJvpPinsF64(t *testing.T) { runJvpPinCases[float64](t, "f64", constTol(1e-12)) }
func TestJvpPinsF32(t *testing.T) { runJvpPinCases[float32](t, "f32", constTol(5e-6)) }

// f16：5e-3 绝对列 + 2e-3 相对允差——addbmm tan[3] 处真值 -17.15 距 f16
// 判中点仅 0.0016（刀锋 RNE），torch 对偶内核与任何忠实分解都会随机翻转
// 1 ulp（探针：torch 自身 addbmm/addbmm 分解同样给另一侧），双方距真值
// 均 ≤1 ulp。
func TestJvpPinsF16(t *testing.T) {
	runJvpPinCases[Float16](t, "f16", func(w float64) float64 {
		if r := 2e-3 * math.Abs(w); r > 5e-3 {
			return r
		}
		return 5e-3
	})
}

// TestJvpModeHygiene: Jvp 前后引擎状态复原；primal 与模式外计算逐位一致
// （红线：模式关闭零回归）。
func TestJvpModeHygiene(t *testing.T) {
	x := jvpFrom[float64](jvpU, 4)
	tx := jvpFrom[float64](jvpTU, 4)
	direct := jvpMust(jvpMust(x.Sigmoid()).MulS(2))
	out, tan, err := Jvp(func() *Tensor[float64] {
		s, err := x.Sigmoid()
		if err != nil {
			t.Fatal(err)
		}
		return jvpMust(s.MulS(2))
	}, []*Tensor[float64]{x}, []*Tensor[float64]{tx})
	if err != nil {
		t.Fatalf("jvp: %v", err)
	}
	// primal 与模式外计算逐位一致。
	for i, w := range flatFloats(direct) {
		if out.Impl.Data[out.Impl.Offset+i] != w {
			t.Fatalf("primal bits diverge at %d", i)
		}
	}
	// 切线 = 2·σ'·t（torch sigmoid 钉 ×2；复合舍入序差 ≤1ulp）。
	pin := jvpPins["sigmoid"]["f64"]
	for i, w := range flatFloats(tan) {
		if math.Abs(w-2*pin[i]) > 1e-15 {
			t.Fatalf("tangent[%d]=%v, want %v", i, w, 2*pin[i])
		}
	}
	if jvpDepth != 0 || len(jvpTan) != 0 || jvpRuleFloor != 0 {
		t.Fatalf("jvp state leaked: depth %d table %d floor %d", jvpDepth, len(jvpTan), jvpRuleFloor)
	}
	// 模式外重复计算逐位一致（无残留模式）。
	again := jvpMust(jvpMust(x.Sigmoid()).MulS(2))
	for i := range again.Impl.Data {
		if again.Impl.Data[i] != direct.Impl.Data[i] {
			t.Fatalf("mode-off value drift at %d", i)
		}
	}
}

// TestJvpConstantFn: fn 不触及带切线输入 → torch 语义零切线；白名单外算子
// 无切线输入不报错。
func TestJvpConstantFn(t *testing.T) {
	c1, c2 := jvpFrom[float64](jvpU, 4), jvpFrom[float64](jvpV, 4)
	tx := jvpFrom[float64](jvpTU, 4)
	x := jvpFrom[float64](jvpU, 4)
	_, tan, err := Jvp(func() *Tensor[float64] {
		return jvpMust(Cat([]*Tensor[float64]{c1, c2}, 0)) // 切线不入表 → 零切线
	}, []*Tensor[float64]{x}, []*Tensor[float64]{tx})
	if err != nil {
		t.Fatalf("constant fn jvp: %v", err)
	}
	for i, v := range flatFloats(tan) {
		if v != 0 {
			t.Fatalf("constant tangent[%d]=%v, want 0", i, v)
		}
	}
}

// TestJvpErrors: 切线形状必须逐维一致（torch 钉）；白名单外算子收切线干净
// 报错列名。
func TestJvpErrors(t *testing.T) {
	x := jvpFrom[float64](jvpU, 4)
	bad := jvpFrom[float64](jvpTU[:3], 3)
	_, _, err := Jvp(func() *Tensor[float64] { return x }, []*Tensor[float64]{x}, []*Tensor[float64]{bad})
	if !errors.Is(err, ErrTangentShape) {
		t.Fatalf("shape mismatch: want ErrTangentShape, got %v", err)
	}
	tx := jvpFrom[float64](jvpTU, 4)
	c1 := jvpFrom[float64](jvpV, 4)
	cond, cerr := Ones[bool](4)
	if cerr != nil {
		t.Fatal(cerr)
	}
	var opErr error
	_, _, err = Jvp(func() *Tensor[float64] {
		o, e := Where(cond, x, c1)
		opErr = e // 规则错误经算子自身 error 返回浮出（fn 需检查）
		return o
	}, []*Tensor[float64]{x}, []*Tensor[float64]{tx})
	if !errors.Is(opErr, ErrNoJVPRule) || !strings.Contains(opErr.Error(), "Where") {
		t.Fatalf("whitelist-out: want ErrNoJVPRule listing Where, got %v", opErr)
	}
	_ = err
	// 计数不匹配。
	_, _, err = Jvp(func() *Tensor[float64] { return x }, []*Tensor[float64]{x}, nil)
	if !errors.Is(err, ErrShapeMismatch) {
		t.Fatalf("count mismatch: %v", err)
	}
}

// TestJvpWhitelistOut: 大宗扩展的白名单外零容忍——FloorDivide 无 forward-AD
// 规则（torch 探针 "Trying to use forward AD with aten::floor_divide that
// does not support it"）→ 切线抵达即 ErrNoJVPRule 列名。Unique torch 探针
// 同报错，但 gotorch Unique 无 record 节点（图外算子），切线不入表 → torch
// 常数语义零切线（torch 硬报错 vs gotorch 零切线的分歧入 R-next 报告）。
func TestJvpWhitelistOut(t *testing.T) {
	x := jvpFrom[float64](jvpU, 4)
	tx := jvpFrom[float64](jvpTU, 4)
	c := jvpFrom[float64](jvpV, 4)
	var opErr error
	_, _, err := Jvp[float64](func() *Tensor[float64] {
		o, e := x.FloorDivide(c)
		opErr = e
		return o
	}, []*Tensor[float64]{x}, []*Tensor[float64]{tx})
	if !errors.Is(opErr, ErrNoJVPRule) || !strings.Contains(opErr.Error(), "FloorDivide") {
		t.Fatalf("whitelist-out: want ErrNoJVPRule listing FloorDivide, got %v", opErr)
	}
	_ = err
	_, tan, uerr := Jvp[float64](func() *Tensor[float64] {
		o, _, _, e := x.Unique(true, false, false)
		if e != nil {
			t.Fatal(e)
		}
		return o
	}, []*Tensor[float64]{x}, []*Tensor[float64]{tx})
	if uerr != nil {
		t.Fatalf("unique jvp: %v", uerr)
	}
	for i, v := range flatFloats(tan) {
		if v != 0 {
			t.Fatalf("unique tangent[%d]=%v, want 0 (graph-free op)", i, v)
		}
	}
	// special 域 bessel/多项式族：torch.func.jvp 静默零切线（探针
	// jvp_s3_special.py 2026-12：bessel_j0/j1/y0/y1、modified_bessel_k0/k1、
	// scaled k0/k1、spherical_bessel_j0、airy_ai、chebyshev/shifted/hermite/
	// laguerre/legendre 全族切线恒 0——forward AD 无公式），gotorch 不注册
	// 规则（零容忍），切线抵达即 ErrNoJVPRule 列名。
	bj := jvpFrom[float64](jvpP1, 4)
	for name, fn := range map[string]func() (*Tensor[float64], error){
		"BesselJ0":                    func() (*Tensor[float64], error) { return bj.BesselJ0() },
		"ModifiedBesselK0":            func() (*Tensor[float64], error) { return bj.ModifiedBesselK0() },
		"ChebyshevPolynomialT":        func() (*Tensor[float64], error) { return bj.ChebyshevPolynomialT(2) },
		"LegendrePolynomialP":         func() (*Tensor[float64], error) { return bj.LegendrePolynomialP(2) },
		"AiryAi":                      func() (*Tensor[float64], error) { return bj.AiryAi() },
		"ScaledModifiedBesselK0e":     func() (*Tensor[float64], error) { return bj.ScaledModifiedBesselK0e() },
		"ShiftedChebyshevPolynomialU": func() (*Tensor[float64], error) { return bj.ShiftedChebyshevPolynomialU(3) },
	} {
		var sopErr error
		_, _, jerr := Jvp[float64](func() *Tensor[float64] {
			o, e := fn()
			sopErr = e
			return o
		}, []*Tensor[float64]{bj}, []*Tensor[float64]{jvpFrom[float64](jvpTP, 4)})
		if !errors.Is(sopErr, ErrNoJVPRule) || !strings.Contains(sopErr.Error(), name) {
			t.Fatalf("whitelist-out %s: want ErrNoJVPRule listing %s, got %v", name, name, sopErr)
		}
		_ = jerr
	}
}

// TestJvpTangentDifferentiable: 输入可微 → jvp 产物（含切线）带图可反向
// （探针：torch func.jvp 产物 requires_grad=True 且可 backward）。
func TestJvpTangentDifferentiable(t *testing.T) {
	x := jvpFrom[float64](jvpP1, 4)
	v := jvpFrom[float64](jvpTP, 4)
	if err := x.SetRequiresGrad(true); err != nil {
		t.Fatal(err)
	}
	if err := v.SetRequiresGrad(true); err != nil {
		t.Fatal(err)
	}
	out, tan, err := Jvp(func() *Tensor[float64] {
		return jvpMust(jvpMust(x.Sigmoid()).Sum())
	}, []*Tensor[float64]{x}, []*Tensor[float64]{v})
	if err != nil {
		t.Fatalf("jvp: %v", err)
	}
	if out.Impl.GradFn == nil || tan.Impl.GradFn == nil {
		t.Fatalf("outputs not grad-tracking: out %v tan %v", out.Impl.GradFn, tan.Impl.GradFn)
	}
	seed, err := Ones[float64]()
	if err != nil {
		t.Fatal(err)
	}
	if err := tan.Backward(seed); err != nil {
		t.Fatalf("tangent backward: %v", err)
	}
	if v.Impl.Grad == nil {
		t.Fatal("tangent input got no grad")
	}
}

// jvpHvpLoss: Σ sin(p²)·exp(p)（子集算子复合）。
func jvpHvpLoss[T DType](p *Tensor[T]) *Tensor[T] {
	sq, err := p.Square()
	if err != nil {
		panic(err)
	}
	s, err := sq.Sin()
	if err != nil {
		panic(err)
	}
	e, err := p.Exp()
	if err != nil {
		panic(err)
	}
	m, err := s.Mul(e)
	if err != nil {
		panic(err)
	}
	r, err := m.Sum()
	if err != nil {
		panic(err)
	}
	return r
}

// TestJvpHVP: H·v 同一数学两条实现路径对照——A: jvp 作用于梯度函数（引擎在
// jvp 帧内重放 backward 闭包并传播切线）；B: createGraph 双反向。两者与
// torch 探针钉值（双反向）逐值一致。
func TestJvpHVP(t *testing.T) {
	pv := []float64{0.4, -1.1, 0.9, -0.3, 1.6}
	vv := []float64{0.7, 0.2, -0.9, 1.3, -0.5}
	newP := func() *Tensor[float64] {
		p := jvpFrom[float64](pv, 5)
		if err := p.SetRequiresGrad(true); err != nil {
			t.Fatal(err)
		}
		return p
	}

	// 路径 A：jvp(grad_fn, p, v)。
	pa := newP()
	_, hvA, err := Jvp(func() *Tensor[float64] {
		l := jvpHvpLoss(pa)
		g, err := Grad(l, []*Tensor[float64]{pa}, GradOpts[float64]{CreateGraph: true})
		if err != nil {
			t.Fatalf("grad in jvp: %v", err)
		}
		return g[0]
	}, []*Tensor[float64]{pa}, []*Tensor[float64]{jvpFrom[float64](vv, 5)})
	if err != nil {
		t.Fatalf("jvp hvp: %v", err)
	}

	// 路径 B：createGraph 双反向。
	pb := newP()
	l := jvpHvpLoss(pb)
	g, err := Grad(l, []*Tensor[float64]{pb}, GradOpts[float64]{CreateGraph: true})
	if err != nil {
		t.Fatalf("grad: %v", err)
	}
	SetCreateGraph(true)
	if err := g[0].Backward(jvpFrom[float64](vv, 5)); err != nil {
		t.Fatalf("second backward: %v", err)
	}
	SetCreateGraph(false)
	hvB := pb.Grad()
	if hvB == nil {
		t.Fatal("path B produced no grad")
	}

	want := jvpPins["hvp"]["f64"]
	ga, gb := flatFloats(hvA), flatFloats(hvB)
	for i := range want {
		if d := math.Abs(ga[i] - want[i]); d > 1e-12 {
			t.Fatalf("HVP path A[%d]=%v want %v (d %v)", i, ga[i], want[i], d)
		}
		if d := math.Abs(gb[i] - want[i]); d > 1e-12 {
			t.Fatalf("HVP path B[%d]=%v want %v (d %v)", i, gb[i], want[i], d)
		}
		if d := math.Abs(ga[i] - gb[i]); d > 1e-12 {
			t.Fatalf("HVP paths diverge at %d: %v vs %v", i, ga[i], gb[i])
		}
	}
}

// TestJvpNested: jvp(jvp(f,x,v1),v2) 二阶方向导数——内层切线计算的复合对
// 外层层传播（多层侧表语义），与探针钉值一致。
func TestJvpNested(t *testing.T) {
	x := jvpFrom[float64](jvpU, 4)
	ones := jvpFrom[float64](jvpOnes, 4)
	tu := jvpFrom[float64](jvpTU, 4)
	_, tan, err := Jvp(func() *Tensor[float64] {
		o, _, err := Jvp[float64](func() *Tensor[float64] {
			return jvpMust(x.Sin())
		}, []*Tensor[float64]{x}, []*Tensor[float64]{ones})
		if err != nil {
			t.Fatalf("inner jvp: %v", err)
		}
		return o
	}, []*Tensor[float64]{x}, []*Tensor[float64]{tu})
	if err != nil {
		t.Fatalf("outer jvp: %v", err)
	}
	want := jvpPins["nested"]["f64"]
	got := flatFloats(tan)
	for i := range want {
		if d := math.Abs(got[i] - want[i]); d > 1e-12 {
			t.Fatalf("nested[%d]=%v want %v (d %v)", i, got[i], want[i], d)
		}
	}
	if jvpDepth != 0 || len(jvpTan) != 0 {
		t.Fatalf("nested jvp state leaked")
	}
}

// TestJvpSoftmaxRowStructure: softmax 切线行结构（Σ_j t_j = 0 per row——
// p⊙(t−expand(Σp⊙t)) 的行和恒零）与 matmul 批广播形态形状钉。
func TestJvpSoftmaxRowStructure(t *testing.T) {
	a := jvpFrom[float64](jvpA, 2, 3)
	ta := jvpFrom[float64](jvpTA, 2, 3)
	_, tan, err := Jvp(func() *Tensor[float64] { return jvpMust(a.Softmax(1)) },
		[]*Tensor[float64]{a}, []*Tensor[float64]{ta})
	if err != nil {
		t.Fatal(err)
	}
	got := flatFloats(tan)
	for r := range 2 {
		s := got[r*3] + got[r*3+1] + got[r*3+2]
		if math.Abs(s) > 1e-12 {
			t.Fatalf("softmax tangent row %d sums to %v, want 0", r, s)
		}
	}
}

func TestJvpMatmulBroadcastShape(t *testing.T) {
	ab := jvpMust(jvpFrom[float64](jvpA, 2, 3).Reshape(1, 2, 3))
	b3 := jvpMust(Stack([]*Tensor[float64]{jvpFrom[float64](jvpB, 3, 2), jvpFrom[float64](jvpB, 3, 2)}, 0))
	ta := jvpMust(jvpFrom[float64](jvpTA, 2, 3).Reshape(1, 2, 3))
	tb3 := jvpMust(Stack([]*Tensor[float64]{jvpFrom[float64](jvpTB, 3, 2), jvpFrom[float64](jvpTB, 3, 2)}, 0))
	_, tan, err := Jvp(func() *Tensor[float64] { return jvpMust(MatMul(ab, b3)) },
		[]*Tensor[float64]{ab, b3}, []*Tensor[float64]{ta, tb3})
	if err != nil {
		t.Fatal(err)
	}
	if !equalInts(tan.Impl.Sizes, []int{2, 2, 2}) {
		t.Fatalf("broadcast tangent shape %v, want [2 2 2]", tan.Impl.Sizes)
	}
}

// TestJvpActTangentGraphConnected：relu/gelu/leaky 的 jvp 切线带图且可对
// Backward 可微（torch 2.12.1 探针 p5/p14 2026-12：三者切线 grad_fn 非
// nil；relu/leaky d(t)/dx ≡ 0，gelu d(t)/dx = gelu”·v）。
func TestJvpActTangentGraphConnected(t *testing.T) {
	xs := []float64{-2, -1, 0, 1, 2}
	type act struct {
		name string
		fn   func(*Tensor[float64]) (*Tensor[float64], error)
	}
	for _, a := range []act{
		{"relu", func(x *Tensor[float64]) (*Tensor[float64], error) { return x.Relu() }},
		{"gelu", func(x *Tensor[float64]) (*Tensor[float64], error) { return x.GELU() }},
		{"leaky", func(x *Tensor[float64]) (*Tensor[float64], error) { return x.LeakyRelu(0.01) }},
	} {
		x := jvpFrom[float64](xs, 5)
		if err := x.SetRequiresGrad(true); err != nil {
			t.Fatal(err)
		}
		v := jvpFrom[float64]([]float64{1, 1, 1, 1, 1}, 5)
		_, tan, err := Jvp(func() *Tensor[float64] { return jvpMust(a.fn(x)) },
			[]*Tensor[float64]{x}, []*Tensor[float64]{v})
		if err != nil {
			t.Fatalf("%s jvp: %v", a.name, err)
		}
		if tan.Impl.GradFn == nil {
			t.Fatalf("%s: jvp tangent is graph-free (torch pins a graph-connected tangent)", a.name)
		}
		if err := tan.Backward(jvpFrom[float64]([]float64{1, 1, 1, 1, 1}, 5)); err != nil {
			t.Fatalf("%s: backward through tangent: %v", a.name, err)
		}
		got := x.Grad().Impl.Data
		var want []float64
		switch a.name {
		case "gelu": // torch p14：gelu''·v
			want = []float64{-0.10798193302637613, 0.24197072451914337, 0.7978845608028654, 0.24197072451914337, -0.10798193302637613}
		default: // relu/leaky：掩码因子常数（torch 钉 0）
			want = []float64{0, 0, 0, 0, 0}
		}
		for i := range want {
			if math.Abs(got[i]-want[i]) > 1e-15 {
				t.Fatalf("%s: d(tangent)/dx[%d]=%v, want %v", a.name, i, got[i], want[i])
			}
		}
	}
}
