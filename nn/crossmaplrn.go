package nn

import (
	"fmt"
	"math"

	"github.com/aixfoundry/gotorch"
)

// CrossMapLRN2d kernel: across-channel local response normalization over
// [N,C,H,W] (torch/nn/modules/normalization.py _cross_map_lrn2d, the module
// kernel behind nn.CrossMapLRN2d — distinct from the functional
// local_response_norm recipe in the root lrn.go). Each channel keeps a
// sliding Σx² window over the normalization.py bands
// (prePad=(n−1)/2+1; scale[0]=Σ_{j<prePad}x²; scale[c]=scale[c−1]+sq[c+prePad−1]
// when c<C−prePad+1, −sq[c−prePad] when c>prePad; sizes n≥C saturate),
// then out = x/(k + α/n·scale)^β. Verified against torch 2.12.1 for
// n ∈ {2,…,6}, C=5. Backward is the normalization.py band algebra:
//
//	dx_c = g_c·scale_c^−β − 2αβ/n · x_c · Σ_{j∈band(c)} g_j·out_j/scale_j
//
// with the per-channel sliding band j ∈ [c−(size−1), c] (padded bands clip
// to [0,c]; pinned against torch autograd).
func crossMapLRN2d[T gotorch.DType](x *gotorch.Tensor[T], size int, alpha, beta, k float64) (*gotorch.Tensor[T], error) {
	shape := x.Shape()
	if len(shape) != 4 {
		return nil, fmt.Errorf("nn: crossmaplrn2d expects [N,C,H,W], got %v", shape)
	}
	if size < 1 {
		return nil, fmt.Errorf("nn: crossmaplrn2d size %d", size)
	}
	n, c, plane := shape[0], shape[1], shape[2]*shape[3]
	prePad := (size-1)/2 + 1
	var savedScale []float64
	return gotorch.Custom("nn.CrossMapLRN2d", []*gotorch.Tensor[T]{x},
		func() (*gotorch.Tensor[T], error) {
			in := x.Data()
			num := n * c * plane
			sq := make([]float64, num)
			for i, v := range in {
				f := toF64(v)
				sq[i] = f * f
			}
			// sliding Σx² per (n, plane) following the normalization.py bands
			scale := make([]float64, num)
			for ni := range n {
				base := ni * c * plane
				pre := min(prePad, c)
				for j := range pre {
					for p := range plane {
						scale[base+p] += sq[base+j*plane+p]
					}
				}
				for ch := 1; ch < c; ch++ {
					copy(scale[base+ch*plane:base+(ch+1)*plane], scale[base+(ch-1)*plane:base+ch*plane])
					cur := base + ch*plane
					if ch < c-prePad+1 {
						j := base + (ch+prePad-1)*plane
						for p := range plane {
							scale[cur+p] += sq[j+p]
						}
					}
					if ch > prePad {
						j := base + (ch-prePad)*plane
						for p := range plane {
							scale[cur+p] -= sq[j+p]
						}
					}
				}
			}
			inv := alpha / float64(size)
			out := make([]T, num)
			savedScale = make([]float64, num)
			for i := range out {
				d := k + inv*scale[i]
				savedScale[i] = d
				out[i] = fromF64[T](toF64(in[i]) / math.Pow(d, beta))
			}
			return gotorch.New(out, shape...)
		},
		func(g, _ *gotorch.Tensor[T]) ([]*gotorch.Tensor[T], error) {
			gd, xd := g.Data(), x.Data()
			dx := make([]T, n*c*plane)
			cache := 2 * alpha * beta / float64(size)
			for ni := range n {
				base := ni * c * plane
				// band(c) = [c+invPad−(size−1), c+invPad] clipped to [0,c)
				// — precompute the g·out/scale ratio per (channel, plane)
				for ch := range c {
					// band(c) = torch's telescoped sliding window [c−(size−1), c]
					// (normalization.py padded_ratio accum bands; clip to [0,c])
					lo, hi := ch-(size-1), ch
					acc := make([]float64, plane)
					for j := lo; j <= hi; j++ {
						if j < 0 || j >= c {
							continue
						}
						for p := range plane {
							idx := base + j*plane + p
							dj := savedScale[idx]
							acc[p] += toF64(gd[idx]) * toF64(xd[idx]) / (math.Pow(dj, beta) * dj)
						}
					}
					for p := range plane {
						idx := base + ch*plane + p
						dp := savedScale[idx]
						dx[idx] = fromF64[T](toF64(gd[idx])/math.Pow(dp, beta) - cache*toF64(xd[idx])*acc[p])
					}
				}
			}
			gxt, err := gotorch.New(dx, shape...)
			return []*gotorch.Tensor[T]{gxt}, err
		})
}

// CrossMapLRN2d is the across-channel local response normalization module
// (torch/nn/modules/normalization.py CrossMapLRN2d): b = a /
// (k + α/size·Σ a²)^β over Size consecutive channels, [N,C,H,W] input.
type CrossMapLRN2d[T gotorch.DType] struct {
	Module[T]
	Size  int
	Alpha float64
	Beta  float64
	K     float64
}

// NewCrossMapLRN2d builds the module (torch defaults α=1e-4, β=0.75, k=1
// when the caller passes non-positive values); an explicit size < 1 errors.
func NewCrossMapLRN2d[T gotorch.DType](size int, alpha, beta, k float64) (*CrossMapLRN2d[T], error) {
	if size < 1 {
		return nil, fmt.Errorf("nn: crossmaplrn2d size %d", size)
	}
	if alpha <= 0 {
		alpha = 1e-4
	}
	if beta <= 0 {
		beta = 0.75
	}
	if k <= 0 {
		k = 1
	}
	return &CrossMapLRN2d[T]{Size: size, Alpha: alpha, Beta: beta, K: k}, nil
}

// Forward normalizes x [N,C,H,W] across dim 1.
func (m *CrossMapLRN2d[T]) Forward(x *gotorch.Tensor[T]) (*gotorch.Tensor[T], error) {
	return crossMapLRN2d[T](x, m.Size, m.Alpha, m.Beta, m.K)
}
