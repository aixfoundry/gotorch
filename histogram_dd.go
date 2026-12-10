package gotorch

import (
	"fmt"
	"math"
	"sort"
)

// histogram_dd.go：histogramdd 族 + 统计 dim 变体第三批（torch 2.12.1 语义）。
// 结构沿用 reduce_stats.go：可微走 record（weight 方向），非可微直算；
// 双形态（方法 + 包级函数）同步。torch CPU 对 histogramdd 的反向
// （derivative for _histogramdd_from_bin_cts is not implemented）未实现，
// weight 梯度按闭式公式实现并用 FD 钉值；x 方向不可微（沿 torch）。

// histddSpec 是一次 histogramdd 调用解析出的 bins/edges 规格。
type histddSpec struct {
	bins  []int       // 每维箱数
	edges [][]float64 // 每维箱边界（len = bins[d]+1）
}

// histddEdgesFor 解析 bins 参数（int 均分 / Tensor 边界 / 混合列表）为
// 每维边界。int 维在给定 range 的 [lo, hi] 上 linspace（无 range 时用该
// 维 min/max，torch 自动 range 语义）；Tensor 维直接取边界值。
func histddEdgesFor[T DType](x *Tensor[T], bins []any, ranges [][]float64) (*histddSpec, error) {
	if len(x.impl.sizes) != 2 {
		return nil, fmt.Errorf("%w: histogramdd input must be [N, D], got %v", ErrShapeMismatch, x.impl.sizes)
	}
	d := x.impl.sizes[1] // [N, D]：D = 列数（bins 条目数）
	if len(bins) != d {
		return nil, fmt.Errorf("%w: histogramdd bins size %d != input D %d", ErrShapeMismatch, len(bins), d)
	}
	// 每维 min/max（自动 range 用）。
	mins := make([]float64, d)
	maxes := make([]float64, d)
	for j := range d {
		mins[j], maxes[j] = math.Inf(1), math.Inf(-1)
	}
	flat := logicalFloats(x)
	for i := range flat {
		j := i % d
		if math.IsNaN(flat[i]) {
			continue
		}
		mins[j] = math.Min(mins[j], flat[i])
		maxes[j] = math.Max(maxes[j], flat[i])
	}
	spec := &histddSpec{bins: make([]int, d), edges: make([][]float64, d)}
	for j, b := range bins {
		switch bb := b.(type) {
		case int:
			if bb <= 0 {
				return nil, fmt.Errorf("gotorch: histogramdd(): bins must be > 0, but got %d for dimension %d", bb, j)
			}
			lo, hi := mins[j], maxes[j]
			if len(ranges) > 0 {
				lo, hi = ranges[j][0], ranges[j][1]
			}
			if hi < lo {
				return nil, fmt.Errorf("%w: histogramdd max must be ≥ min on dim %d", ErrShapeMismatch, j)
			}
			spec.bins[j] = bb
			spec.edges[j] = histddLinspace(lo, hi, bb)
		case *Tensor[float64]:
			e := logicalFloats(bb)
			if len(e) < 2 {
				return nil, fmt.Errorf("gotorch: histogramdd(): bins must be > 0, but got %d for dimension %d", len(e)-1, j)
			}
			for i := 1; i < len(e); i++ {
				if e[i] < e[i-1] {
					return nil, fmt.Errorf("%w: histogramdd edges must be non-decreasing on dim %d", ErrShapeMismatch, j)
				}
			}
			spec.bins[j] = len(e) - 1
			spec.edges[j] = e
		default:
			return nil, fmt.Errorf("%w: histogramdd bins[%d] must be int or *Tensor[float64]", ErrShapeMismatch, j)
		}
	}
	return spec, nil
}

// histddLinspace returns n+1 evenly spaced edges over [lo, hi] (torch
// _histogramdd_bin_edges linspace 语义).
func histddLinspace(lo, hi float64, n int) []float64 {
	e := make([]float64, n+1)
	w := (hi - lo) / float64(n)
	for i := range e {
		e[i] = lo + float64(i)*w
	}
	e[n] = hi
	return e
}

// histddBinOf maps one coordinate value to its bin index with the W34
// Histogram edge convention: interior edges go to the higher bin (value ==
// edge → right of the edge), the last edge is right-closed. Out-of-range
// values return −1 (skipped).
func histddBinOf(x float64, e []float64) int {
	if math.IsNaN(x) || x < e[0] || x > e[len(e)-1] {
		return -1
	}
	// sort.SearchFloat64s(e, nextafter(x)) − 1 = 第一个 >x 的边之前的段。
	i := sort.SearchFloat64s(e, math.Nextafter(x, math.Inf(1))) - 1
	if i < 0 {
		i = 0
	}
	if i >= len(e)-1 {
		i = len(e) - 2
	}
	return i
}

// histogramddForward computes the weighted (default 1) counts over the
// spec's bins and, when density, divides each bin by
// sumWeights·∏_d width_d(bin) (torch 钉值：非均匀箱宽按各维该箱宽乘积).
func histogramddForward[T DType](x *Tensor[T], spec *histddSpec, weight *Tensor[T], density bool) (*Tensor[float64], error) {
	d := len(spec.bins)
	hist := make([]float64, product(spec.bins))
	// 每样本贡献：无 weight 全 1（长度 N），有 weight 按值。
	ws := make([]float64, x.impl.sizes[0])
	for i := range ws {
		ws[i] = 1
	}
	if weight != nil {
		ws = logicalFloats(weight)
		if weight.impl.numel != x.impl.sizes[0] {
			return nil, fmt.Errorf("%w: histogramdd weight numel %d != N %d", ErrShapeMismatch, weight.impl.numel, x.impl.sizes[0])
		}
	}
	sumW := 0.0
	for _, w := range ws {
		sumW += w
	}
	// 逐行落箱。
	idx := make([]int, d)
	flat := logicalFloats(x)
	for i := 0; i+d <= len(flat); i += d {
		ok := true
		width := 1.0
		for j := range d {
			idx[j] = histddBinOf(flat[i+j], spec.edges[j])
			if idx[j] < 0 {
				ok = false
				break
			}
			width *= spec.edges[j][idx[j]+1] - spec.edges[j][idx[j]]
		}
		if !ok {
			continue
		}
		of := 0
		for j := range d {
			of = of*spec.bins[j] + idx[j]
		}
		hist[of] += ws[i/d]
	}
	if density {
		if sumW == 0 {
			// 全零权重 density：torch 无钉值，保底全 NaN。
			for k := range hist {
				hist[k] = math.NaN()
			}
			return tensorFrom(hist, append([]int(nil), spec.bins...))
		}
		for k := range hist {
			// 反推 k 的各维箱宽：density = hist/(sumW·∏_d 该箱宽)（钉值）。
			width := 1.0
			rem := k
			for j := d - 1; j >= 0; j-- {
				b := rem % spec.bins[j]
				rem /= spec.bins[j]
				width *= spec.edges[j][b+1] - spec.edges[j][b]
			}
			hist[k] /= sumW * width
		}
	}
	return tensorFrom(hist, append([]int(nil), spec.bins...))
}

// Histogramdd returns the D-dimensional histogram of x [N, D]
// (aten::histogramdd). bins holds one entry per dim: an int bins count
// (edges evenly spaced over that dim's [min, max], or over ranges[j] when
// provided) or a *Tensor[float64] of explicit edges. weight rescales each
// sample's contribution; density normalizes each bin by
// sum(weights)·∏_d(bin width on dim d) (torch CPU 钉值). Interior edge
// values go to the higher bin; the last edge is right-closed (W34 Histogram
// convention). Differentiable through weight only (torch implements no
// histogramdd backward; the closed-form weight gradient is FD-pinned):
// plain d hist[b]/d w_k = [k's sample in b]; density adds the
// −S_b/(sumW²·∏w) chain. x is non-differentiable (along torch).
func Histogramdd[T DType](x *Tensor[T], bins []any, ranges [][]float64, weight *Tensor[T], density bool) (*Tensor[float64], error) {
	spec, err := histddEdgesFor(x, bins, ranges)
	if err != nil {
		return nil, err
	}
	if weight == nil {
		h, err := histogramddForward(x, spec, nil, density)
		if err != nil {
			return nil, err
		}
		// 无 weight：不可微直算（x 方向沿 torch 不可微）。
		return h, nil
	}
	var specSave *histddSpec
	var sumW float64
	// weight 是 T dtype、输出是 float64：跨 dtype 图沿 fft.go RealSink
	// 先例——float64 节点把梯度按公式写回 weight 叶子 .grad。
	specSave = spec
	sumW = 0
	for _, w := range logicalFloats(weight) {
		sumW += w
	}
	h, err := histogramddForward(x, spec, weight, density)
	if err != nil {
		return nil, err
	}
	if gradMode && requiresGradOf(weight) {
		wd := logicalFloats(weight)
		node := &Node[float64]{Name: "Histogramdd", NextEdges: []Edge[float64]{}}
		node.Apply = func(g *Tensor[float64]) ([]*Tensor[float64], error) {
			gg := g.contiguousInto()
			gf := logicalFloats(gg)
			sp := specSave
			d := len(sp.bins)
			gw := make([]T, weight.impl.numel)
			flat := logicalFloats(x)
			for i := 0; i+d <= len(flat); i += d {
				width := 1.0
				of := 0
				ok := true
				for j := range d {
					b := histddBinOf(flat[i+j], sp.edges[j])
					if b < 0 {
						ok = false
						break
					}
					width *= sp.edges[j][b+1] - sp.edges[j][b]
					of = of*sp.bins[j] + b
				}
				if !ok {
					continue
				}
				grad := gf[of]
				if density {
					// density：L = Σ_b gf[b]·S_b/(sumW·width_b)，
					// dL/dw_i = gf[b_i]/(sumW·width_{b_i}) − T/(sumW²)，
					// T = Σ_b gf[b]·S_b/width_b（FD 钉值 bin00 w1 → 0.03、
					// sum-loss 全 0）。
					tn := 0.0
					for b, g := range gf {
						if g == 0 {
							continue
						}
						tn += g * histBinSum(flat, sp, b, wd) / histBinWidth(sp, b)
					}
					width := histBinWidth(sp, of)
					grad = gf[of]/(sumW*width) - tn/(sumW*sumW)
				}
				gw[i/d] = fromFloat64[T](grad)
			}
			gt, err := tensorFrom(gw, weight.impl.sizes)
			if err != nil {
				return nil, err
			}
			if err := accumInto(weight, gt); err != nil {
				return nil, err
			}
			return nil, nil
		}
		h.impl.gradFn = node
		h.impl.requiresGrad = true
	}
	return h, nil
}

// histBinWidth returns ∏_d the width of bin index b (row-major over dims).
func histBinWidth(sp *histddSpec, b int) float64 {
	width := 1.0
	rem := b
	for j := len(sp.bins) - 1; j >= 0; j-- {
		bi := rem % sp.bins[j]
		rem /= sp.bins[j]
		width *= sp.edges[j][bi+1] - sp.edges[j][bi]
	}
	return width
}

// histBinSum re-accumulates bin of's weight sum for the density backward.
func histBinSum(flat []float64, sp *histddSpec, of int, ws []float64) float64 {
	d := len(sp.bins)
	s := 0.0
	for i := 0; i+d <= len(flat); i += d {
		o2 := 0
		ok := true
		for j := range d {
			b := histddBinOf(flat[i+j], sp.edges[j])
			if b < 0 {
				ok = false
				break
			}
			o2 = o2*sp.bins[j] + b
		}
		if ok && o2 == of {
			s += ws[i/d]
		}
	}
	return s
}

// Histogramdd is the method form of Histogramdd.
func (t *Tensor[T]) Histogramdd(bins []any, ranges [][]float64, weight *Tensor[T], density bool) (*Tensor[float64], error) {
	return Histogramdd(t, bins, ranges, weight, density)
}

// HistogramddBinEdges returns only the per-dim bin edges
// (aten::_histogramdd_bin_edges 薄壳): bins int 均分 / Tensor 边界混合解析，
// 无计数、无梯度。
func HistogramddBinEdges[T DType](x *Tensor[T], bins []any, ranges [][]float64) ([]*Tensor[float64], error) {
	spec, err := histddEdgesFor(x, bins, ranges)
	if err != nil {
		return nil, err
	}
	out := make([]*Tensor[float64], len(spec.edges))
	for j, e := range spec.edges {
		et, err := tensorFrom(append([]float64(nil), e...), []int{len(e)})
		if err != nil {
			return nil, err
		}
		out[j] = et
	}
	return out, nil
}

// HistogramddBinEdges is the method form of HistogramddBinEdges.
func (t *Tensor[T]) HistogramddBinEdges(bins []any, ranges [][]float64) ([]*Tensor[float64], error) {
	return HistogramddBinEdges(t, bins, ranges)
}

// HistogramddFromBinCts rebuilds the histogram from sample coordinates
// (aten::_histogramdd_from_bin_cts 薄壳; torch 钉值探针：该私有算子按
// 逐维 bins/range 对 x 落箱，输出与 torch.histogramdd 逐位一致).
func HistogramddFromBinCts[T DType](x *Tensor[T], bins []any, ranges [][]float64) (*Tensor[float64], error) {
	spec, err := histddEdgesFor(x, bins, ranges)
	if err != nil {
		return nil, err
	}
	return histogramddForward(x, spec, nil, false)
}

// HistogramddFromBinCts is the method form of HistogramddFromBinCts.
func (t *Tensor[T]) HistogramddFromBinCts(bins []any, ranges [][]float64) (*Tensor[float64], error) {
	return HistogramddFromBinCts(t, bins, ranges)
}

// HistogramddFromBinTensors is the explicit-edge thin shell
// (aten::_histogramdd_from_bin_tensors): every bins entry must be an edge
// Tensor; weight/density follow Histogramdd.
func HistogramddFromBinTensors[T DType](x *Tensor[T], bins []*Tensor[float64], weight *Tensor[T], density bool) (*Tensor[float64], error) {
	anyBins := make([]any, len(bins))
	for i, b := range bins {
		anyBins[i] = b
	}
	spec, err := histddEdgesFor(x, anyBins, nil)
	if err != nil {
		return nil, err
	}
	if weight == nil {
		return histogramddForward(x, spec, nil, density)
	}
	return histogramddForward(x, spec, weight, density)
}

// HistogramddFromBinTensors is the method form of HistogramddFromBinTensors.
func (t *Tensor[T]) HistogramddFromBinTensors(bins []*Tensor[float64], weight *Tensor[T], density bool) (*Tensor[float64], error) {
	return HistogramddFromBinTensors(t, bins, weight, density)
}

// ---------- histogram（1-D bins 变体，W34 Histogram 薄壳） ----------

// HistogramBins returns the bin counts and the evenly spaced edges over
// [lo, hi] (aten::histogram with int bins + range; W34 Histogram 薄壳：
// edges 由 linspace 均分生成后走同一内核).
func HistogramBins[T DType](t *Tensor[T], bins int, lo, hi float64) (*Tensor[float64], *Tensor[float64], error) {
	if bins <= 0 {
		return nil, nil, fmt.Errorf("gotorch: histogram(): bins must be > 0, but got %d for dimension 0", bins)
	}
	if len(t.impl.sizes) != 1 {
		return nil, nil, fmt.Errorf("%w: histogram expects 1-D input, got %v", ErrShapeMismatch, t.impl.sizes)
	}
	e := histddLinspace(lo, hi, bins)
	edges, err := tensorFrom(e, []int{len(e)})
	if err != nil {
		return nil, nil, err
	}
	h, ee, err := Histogram(t, edges)
	if err != nil {
		return nil, nil, err
	}
	return h, ee, nil
}

// HistogramBins is the method form of HistogramBins.
func (t *Tensor[T]) HistogramBins(bins int, lo, hi float64) (*Tensor[float64], *Tensor[float64], error) {
	return HistogramBins(t, bins, lo, hi)
}

// HistogramBinsTensor is the explicit-edges thin shell (aten::histogram
// with Tensor bins: bins 张量即箱边界数组，0-dim/单元素边界报 bins≤0).
func HistogramBinsTensor[T DType](t *Tensor[T], bins *Tensor[float64]) (*Tensor[float64], *Tensor[float64], error) {
	return Histogram(t, bins)
}

// HistogramBinsTensor is the method form of HistogramBinsTensor.
func (t *Tensor[T]) HistogramBinsTensor(bins *Tensor[float64]) (*Tensor[float64], *Tensor[float64], error) {
	return HistogramBinsTensor(t, bins)
}
