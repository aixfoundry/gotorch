//go:build !amd64 || noasm || gccgo || safe
// +build !amd64 noasm gccgo safe

package nn

// dotCross4 is the pure-Go fallback of dot_cross_amd64.go: identical scalar
// left-fold order per accumulator lane.
func dotCross4(acc, gp, xr []float32, oc, oc0 int) {
	for p, xv := range xr {
		gb := gp[p*oc:]
		for k := range 4 {
			acc[k] += xv * gb[oc0+k]
		}
	}
}
