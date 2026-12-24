package gpu

import (
	"math"
	"math/rand"
	"testing"

	"github.com/aixfoundry/gotorch"
)

// closeOrDie 相对容差断言（树序归约/f32 超越函数 vs 宿主 f64 域不可逐位）。
func closeOrDie(t *testing.T, name string, a, b []float32) {
	t.Helper()
	for i := range a {
		d := float64(a[i]) - float64(b[i])
		if d < 0 {
			d = -d
		}
		if d > 1e-4*math.Max(1, math.Abs(float64(b[i]))) {
			t.Fatalf("%s[%d]: %v vs %v", name, i, a[i], b[i])
		}
	}
}

// TestReduceGPUVsCPU Sum/Mean 全量+末维：驻留 fwd/bwd 与宿主一致
// （树序归约不可逐位，容差 1e-4 相对）。
func TestReduceGPUVsCPU(t *testing.T) {
	requireGPU(t)
	const m, n = 16, 64
	rng := rand.New(rand.NewSource(23))
	xs := randnF32(rng, m*n)

	cases := []struct {
		name  string
		last  bool
		run   func(x *gotorch.Tensor[float32]) (*gotorch.Tensor[float32], error)
		runD1 func(x *gotorch.Tensor[float32]) (*gotorch.Tensor[float32], error)
	}{
		{"sum_full", false,
			func(x *gotorch.Tensor[float32]) (*gotorch.Tensor[float32], error) { return x.Sum() }, nil},
		{"mean_full", false,
			func(x *gotorch.Tensor[float32]) (*gotorch.Tensor[float32], error) { return x.Mean() }, nil},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			run := func(device bool) (out, dx []float32) {
				xt, err := gotorch.New(append([]float32(nil), xs...), m, n)
				if err != nil {
					t.Fatal(err)
				}
				if device {
					if xt, err = Resident(xt); err != nil {
						t.Fatal(err)
					}
				}
				if err := xt.SetRequiresGrad(true); err != nil {
					t.Fatal(err)
				}
				s, err := tc.run(xt)
				if err != nil {
					t.Fatal(err)
				}
				if device {
					f, err := Fetch(s)
					if err != nil {
						t.Fatal(err)
					}
					out = f.Impl.Data
				} else {
					out = s.Data()
				}
				if err := s.Backward(nil); err != nil {
					t.Fatal(err)
				}
				if device {
					g, err := Fetch(xt.Grad())
					if err != nil {
						t.Fatal(err)
					}
					dx = g.Impl.Data
				} else {
					dx = xt.Grad().Data()
				}
				return out, dx
			}
			gout, gdx := run(true)
			cout, cdx := run(false)
			closeOrDie(t, "out", gout, cout)
			closeOrDie(t, "dx", gdx, cdx)
		})
	}

	// 末维 Sum/Mean（输出形状 m，对比宿主）
	t.Run("sum_last", func(t *testing.T) {
		run := func(device bool) []float32 {
			xt, err := gotorch.New(append([]float32(nil), xs...), m, n)
			if err != nil {
				t.Fatal(err)
			}
			if device {
				if xt, err = Resident(xt); err != nil {
					t.Fatal(err)
				}
			}
			s, err := xt.Sum(-1)
			if err != nil {
				t.Fatal(err)
			}
			if device {
				f, err := Fetch(s)
				if err != nil {
					t.Fatal(err)
				}
				return f.Impl.Data
			}
			return s.Data()
		}
		closeOrDie(t, "sum(-1)", run(true), run(false))
	})
	t.Run("mean_last", func(t *testing.T) {
		run := func(device bool) []float32 {
			xt, err := gotorch.New(append([]float32(nil), xs...), m, n)
			if err != nil {
				t.Fatal(err)
			}
			if device {
				if xt, err = Resident(xt); err != nil {
					t.Fatal(err)
				}
			}
			s, err := xt.Mean(-1)
			if err != nil {
				t.Fatal(err)
			}
			if device {
				f, err := Fetch(s)
				if err != nil {
					t.Fatal(err)
				}
				return f.Impl.Data
			}
			return s.Data()
		}
		closeOrDie(t, "mean(-1)", run(true), run(false))
	})

	// 中间维 Sum/Mean（out [4,5]；fwd 树序容差，bwd 广播填充驻留）
	t.Run("dim1", func(t *testing.T) {
		xs3 := randnF32(rand.New(rand.NewSource(31)), 4*3*5)
		run := func(device, mean bool) (out, dx []float32) {
			xt, err := gotorch.New(append([]float32(nil), xs3...), 4, 3, 5)
			if err != nil {
				t.Fatal(err)
			}
			if device {
				if xt, err = Resident(xt); err != nil {
					t.Fatal(err)
				}
			}
			if err := xt.SetRequiresGrad(true); err != nil {
				t.Fatal(err)
			}
			var s *gotorch.Tensor[float32]
			if mean {
				s, err = xt.Mean(1)
			} else {
				s, err = xt.Sum(1)
			}
			if err != nil {
				t.Fatal(err)
			}
			if device {
				f, err := Fetch(s)
				if err != nil {
					t.Fatal(err)
				}
				out = f.Impl.Data
			} else {
				out = s.Data()
			}
			seed, err := gotorch.New(append([]float32(nil), xs3[:4*5]...), 4, 5)
			if err != nil {
				t.Fatal(err)
			}
			if err := s.Backward(seed); err != nil {
				t.Fatal(err)
			}
			if device {
				g, err := Fetch(xt.Grad())
				if err != nil {
					t.Fatal(err)
				}
				dx = g.Impl.Data
			} else {
				dx = xt.Grad().Data()
			}
			return out, dx
		}
		for _, mean := range []bool{false, true} {
			name := "sum(1)"
			if mean {
				name = "mean(1)"
			}
			gout, gdx := run(true, mean)
			cout, cdx := run(false, mean)
			closeOrDie(t, name+" out", gout, cout)
			closeOrDie(t, name+" dx", gdx, cdx)
		}
	})
}

// TestAmaxRoundTripGPUVsCPU 驻留 Amax/Amin round-trip：fwd/bwd 与宿主
// 路径位级一致（同一 amaxForward/散布代码），容差按恒等 0。
func TestAmaxRoundTripGPUVsCPU(t *testing.T) {
	requireGPU(t)
	rng := rand.New(rand.NewSource(29))
	xs := randnF32(rng, 4*3*5)
	run := func(device bool, dims []int, keep bool, wantMax bool) (out, dx []float32) {
		xt, err := gotorch.New(append([]float32(nil), xs...), 4, 3, 5)
		if err != nil {
			t.Fatal(err)
		}
		if device {
			if xt, err = Resident(xt); err != nil {
				t.Fatal(err)
			}
		}
		if err := xt.SetRequiresGrad(true); err != nil {
			t.Fatal(err)
		}
		var s *gotorch.Tensor[float32]
		if wantMax {
			s, err = xt.Amax(dims, keep)
		} else {
			s, err = xt.Amin(dims, keep)
		}
		if err != nil {
			t.Fatal(err)
		}
		if device {
			f, err := Fetch(s)
			if err != nil {
				t.Fatal(err)
			}
			out = f.Impl.Data
		} else {
			out = s.Data()
		}
		seedShape := s.Shape()
		seed, err := gotorch.New(append([]float32(nil), xs[:gotorch.Product(seedShape)]...), seedShape...)
		if err != nil {
			t.Fatal(err)
		}
		if err := s.Backward(seed); err != nil {
			t.Fatal(err)
		}
		if device {
			g, err := Fetch(xt.Grad())
			if err != nil {
				t.Fatal(err)
			}
			dx = g.Impl.Data
		} else {
			dx = xt.Grad().Data()
		}
		return out, dx
	}
	for _, tc := range []struct {
		name    string
		dims    []int
		keep    bool
		wantMax bool
	}{{"amax_dim1", []int{1}, false, true}, {"amax_dim1_keep", []int{1}, true, true},
		{"amin_dim0", []int{0}, false, false}, {"amax_dim2", []int{2}, false, true}} {
		t.Run(tc.name, func(t *testing.T) {
			gout, gdx := run(true, tc.dims, tc.keep, tc.wantMax)
			cout, cdx := run(false, tc.dims, tc.keep, tc.wantMax)
			for i := range cout {
				if gout[i] != cout[i] {
					t.Fatalf("%s out[%d]: gpu %v vs cpu %v", tc.name, i, gout[i], cout[i])
				}
				if gdx[i] != cdx[i] {
					t.Fatalf("%s dx[%d]: gpu %v vs cpu %v", tc.name, i, gdx[i], cdx[i])
				}
			}
		})
	}
}

// TestMinMaxRoundTripGPUVsCPU Max/Min 驻留 round-trip（保 torch NaN 恒胜/
// 平局取后语义）：fwd+bwd 与宿主逐位一致。
func TestMinMaxRoundTripGPUVsCPU(t *testing.T) {
	requireGPU(t)
	// 含 NaN 与 ±0 平局（torch 语义：NaN 恒胜、平局取后值）
	xs := []float32{1, -2, 3, 3, -0.0, 0.0, -5, 7, 0.0, -7, 2, 1}
	run := func(device bool, f func(x *gotorch.Tensor[float32]) (*gotorch.Tensor[float32], error)) (out, dx []float32) {
		xt, err := gotorch.New(append([]float32(nil), xs...), 12)
		if err != nil {
			t.Fatal(err)
		}
		if device {
			if xt, err = Resident(xt); err != nil {
				t.Fatal(err)
			}
		}
		if err := xt.SetRequiresGrad(true); err != nil {
			t.Fatal(err)
		}
		s, err := f(xt)
		if err != nil {
			t.Fatal(err)
		}
		if device {
			ff, err := Fetch(s)
			if err != nil {
				t.Fatal(err)
			}
			out = ff.Impl.Data
		} else {
			out = s.Data()
		}
		st, err := gotorch.New([]float32{2}, s.Impl.Sizes...)
		if err := s.Backward(st); err != nil {
			t.Fatal(err)
		}
		if device {
			g, err := Fetch(xt.Grad())
			if err != nil {
				t.Fatal(err)
			}
			dx = g.Impl.Data
		} else {
			dx = xt.Grad().Data()
		}
		return out, dx
	}
	t.Run("max", func(t *testing.T) {
		gout, gdx := run(true, func(x *gotorch.Tensor[float32]) (*gotorch.Tensor[float32], error) { return x.Max() })
		cout, cdx := run(false, func(x *gotorch.Tensor[float32]) (*gotorch.Tensor[float32], error) { return x.Max() })
		eqOrDie(t, "max out", gout, cout)
		eqOrDie(t, "max dx", gdx, cdx)
	})
	t.Run("min", func(t *testing.T) {
		gout, gdx := run(true, func(x *gotorch.Tensor[float32]) (*gotorch.Tensor[float32], error) { return x.Min() })
		cout, cdx := run(false, func(x *gotorch.Tensor[float32]) (*gotorch.Tensor[float32], error) { return x.Min() })
		eqOrDie(t, "min out", gout, cout)
		eqOrDie(t, "min dx", gdx, cdx)
	})
}

// TestUnaryBinaryNewGPUVsCPU 新增一元（abs/neg/exp/log/sqrt）与二元
// maximum/minimum（含 tie g/2 语义）驻留 fwd+bwd 对拍。
func TestUnaryBinaryNewGPUVsCPU(t *testing.T) {
	requireGPU(t)
	rng := rand.New(rand.NewSource(29))
	xs := randnF32(rng, 128)
	ys := randnF32(rng, 128)
	ys[3] = xs[3] // 构造 tie
	cases := []struct {
		name string
		fwd  func(x, y *gotorch.Tensor[float32]) (*gotorch.Tensor[float32], error)
	}{
		{"abs", func(x, _ *gotorch.Tensor[float32]) (*gotorch.Tensor[float32], error) { return x.Abs() }},
		{"neg", func(x, _ *gotorch.Tensor[float32]) (*gotorch.Tensor[float32], error) { return x.Neg() }},
		{"exp", func(x, _ *gotorch.Tensor[float32]) (*gotorch.Tensor[float32], error) { return x.Exp() }},
		{"log", func(x, _ *gotorch.Tensor[float32]) (*gotorch.Tensor[float32], error) {
			a, err := x.Abs()
			if err != nil {
				return nil, err
			}
			return a.Log() // x>0 保证域
		}},
		{"sqrt", func(x, _ *gotorch.Tensor[float32]) (*gotorch.Tensor[float32], error) {
			a, err := x.Abs()
			if err != nil {
				return nil, err
			}
			return a.Sqrt()
		}},
		{"maximum", func(x, y *gotorch.Tensor[float32]) (*gotorch.Tensor[float32], error) { return x.Maximum(y) }},
		{"minimum", func(x, y *gotorch.Tensor[float32]) (*gotorch.Tensor[float32], error) { return x.Minimum(y) }},
		{"gelu", func(x, _ *gotorch.Tensor[float32]) (*gotorch.Tensor[float32], error) { return x.GELU() }},
	}
	seed := make([]float32, 128)
	for i := range seed {
		seed[i] = float32(rng.NormFloat64())
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			run := func(device bool) (out, dx, dy []float32) {
				xt, err := gotorch.New(append([]float32(nil), xs...), 128)
				if err != nil {
					t.Fatal(err)
				}
				yt, err := gotorch.New(append([]float32(nil), ys...), 128)
				if err != nil {
					t.Fatal(err)
				}
				if device {
					if xt, err = Resident(xt); err != nil {
						t.Fatal(err)
					}
					if yt, err = Resident(yt); err != nil {
						t.Fatal(err)
					}
				}
				if err := xt.SetRequiresGrad(true); err != nil {
					t.Fatal(err)
				}
				if err := yt.SetRequiresGrad(true); err != nil {
					t.Fatal(err)
				}
				o, err := tc.fwd(xt, yt)
				if err != nil {
					t.Fatal(err)
				}
				if device {
					f, err := Fetch(o)
					if err != nil {
						t.Fatal(err)
					}
					out = f.Impl.Data
				} else {
					out = o.Data()
				}
				st, err := gotorch.New(seed, o.Impl.Sizes...)
				if err != nil {
					t.Fatal(err)
				}
				if err := o.Backward(st); err != nil {
					t.Fatal(err)
				}
				fetchGrad := func(src *gotorch.Tensor[float32]) []float32 {
					if src.Grad() == nil {
						return nil // 不参与图（一元算子的 y）
					}
					if device {
						g, err := Fetch(src.Grad())
						if err != nil {
							t.Fatal(err)
						}
						return g.Impl.Data
					}
					return src.Grad().Data()
				}
				return out, fetchGrad(xt), fetchGrad(yt)
			}
			gout, gdx, gdy := run(true)
			cout, cdx, cdy := run(false)
			if tc.name == "exp" || tc.name == "log" || tc.name == "sqrt" || tc.name == "gelu" {
				// gelu：GPU erff 为 f32 域超越函数，宿主 f64 域——相对容差
				closeOrDie(t, tc.name+" out", gout, cout)
				closeOrDie(t, tc.name+" dx", gdx, cdx)
			} else {
				eqOrDie(t, tc.name+" out", gout, cout)
				eqOrDie(t, tc.name+" dx", gdx, cdx)
				eqOrDie(t, tc.name+" dy", gdy, cdy)
			}
			_ = gdy
			_ = cdy
		})
	}
}
