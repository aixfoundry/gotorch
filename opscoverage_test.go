package gotorch

import (
	"slices"
	"testing"
	"time"
)

// D1 对拍守护三件套：
//  1. TestOpCoverageWhitelistSync — 矩阵与 jvpRules/doubleGradOK 的交叉同步
//     断言（漏登/死行/幽灵条目全被抓住）；
//  2. TestOpCoverageFDHarness — 矩阵样本逐一过 GradCheck 中心差分对拍，
//     并强制 jvpRules op 名的样本/豁免覆盖率与 ≤10s 红线；
//  3. TestOpCoverageExemptionGuard — 豁免表与白名单一致性（含幽灵豁免注入
//     演示守护有效）。

// jvpDTypes 是 (op,dtype) key 的 dtype 零值全集（registerJVPAll 按此四 dtype
// 各注册一份；缺失即部分注册）。
var jvpDTypes = []any{float64(0), float32(0), Float16{}, BFloat16{}}

// TestOpCoverageWhitelistSync 断言拼装矩阵与两张白名单互为镜像。
func TestOpCoverageWhitelistSync(t *testing.T) {
	m := coverageMatrix()

	// 每个 jvpRules op 名必须在四个 dtype 上都有 key（部分注册 → fail），
	// 且在矩阵有 jvp=true 行（漏登矩阵 → fail）。
	perName := map[string]int{}
	for k := range jvpRules {
		perName[k.name]++
	}
	for name, n := range perName {
		if n != len(jvpDTypes) {
			t.Errorf("jvpRules op %q registered for %d dtypes, want %d (部分注册)", name, n, len(jvpDTypes))
		}
		if row := m[name]; !row.jvp {
			t.Errorf("jvpRules op %q missing jvp=true matrix row (漏登矩阵)", name)
		}
	}

	// doubleGradOK 每项必须有 double=true 行。
	for name := range doubleGradOK {
		if row := m[name]; !row.double {
			t.Errorf("doubleGradOK op %q missing double=true matrix row", name)
		}
	}

	// 反向：矩阵能力行不得指向白名单外（防死行/幽灵行）。
	for name, row := range m {
		if row.jvp {
			if _, ok := perName[name]; !ok {
				t.Errorf("matrix jvp=true row %q has no jvpRules key (死行)", name)
			}
		}
		if row.double {
			if _, ok := doubleGradOK[name]; !ok {
				t.Errorf("matrix double=true row %q not in doubleGradOK (死行)", name)
			}
		}
	}

	// 手工条目卫生：sample 与 excludeReason 互斥且必居其一；宿主 op 必须
	// 在两张白名单的并集内（幽灵条目）。
	for name, e := range opCoverage {
		if (e.sample == nil) == (e.excludeReason == "") {
			t.Errorf("opCoverage entry %q: sample 与 excludeReason 必须互斥且必居其一", name)
		}
		_, hasJVP := perName[name]
		_, hasDouble := doubleGradOK[name]
		if !hasJVP && !hasDouble {
			t.Errorf("opCoverage entry %q: 宿主 op 不在任何白名单（幽灵条目）", name)
		}
	}
}

// TestOpCoverageFDHarness 对矩阵中带样本的 op 逐一跑 GradCheck 中心差分
// 对拍；覆盖率（jvpRules op 名有样本或显式豁免的比例）≥80% 且无「未覆盖
// 又无豁免」的名字，harness 总耗时 ≤10s。
func TestOpCoverageFDHarness(t *testing.T) {
	start := time.Now()
	m := coverageMatrix()

	// jvpRules op 名全集（矩阵 jvp 列）。
	var names []string
	for name, row := range m {
		if row.jvp {
			names = append(names, name)
		}
	}
	slices.Sort(names)

	sampled, exempt := 0, 0
	var uncovered []string
	for _, name := range names {
		row := m[name]
		switch {
		case row.excludeReason != "":
			exempt++
		case row.sample != nil:
			sampled++
			s := row.sample
			t.Run(name, func(t *testing.T) {
				xs := fdLeaves(t, s)
				if err := GradCheck(s.expr, xs, s.opts); err != nil {
					t.Fatalf("%s: FD mismatch: %v", name, err)
				}
			})
		default:
			uncovered = append(uncovered, name)
		}
	}

	elapsed := time.Since(start)
	coverage := 100 * (sampled + exempt) / len(names)
	if len(uncovered) > 0 {
		t.Errorf("jvpRules ops neither sampled nor exempted (漏登矩阵): %v", uncovered)
	}
	if coverage < 80 {
		t.Errorf("coverage %d%% < 80%%", coverage)
	}
	if elapsed > 10*time.Second {
		t.Errorf("FD harness took %v > 10s budget", elapsed)
	}
	t.Logf("FD harness: %d jvpRules ops, %d sampled, %d exempt, coverage %d%%, elapsed %v", len(names), sampled, exempt, coverage, elapsed)
}

// fdLeaves materialises a sample's inputs as fresh requires-grad f64 leaves.
func fdLeaves(t *testing.T, s *fdSample) []*Tensor[float64] {
	t.Helper()
	xs := make([]*Tensor[float64], len(s.in))
	for k, data := range s.in {
		sizes := []int{len(data)}
		if s.sizes != nil && s.sizes[k] != nil {
			sizes = s.sizes[k]
		}
		x, err := New(append([]float64{}, data...), sizes...)
		if err != nil {
			t.Fatalf("sample input %d: %v", k, err)
		}
		if err := x.SetRequiresGrad(true); err != nil {
			t.Fatalf("sample input %d: %v", k, err)
		}
		xs[k] = x
	}
	return xs
}

// TestOpCoverageExemptionGuard 豁免表一致性：注入一个幽灵豁免（宿主不在
// 任何白名单）必须被 TestOpCoverageWhitelistSync 的卫生断言抓住；豁免条目
// 计入覆盖率口径（sample 与 excludeReason 同权）。
func TestOpCoverageExemptionGuard(t *testing.T) {
	saved, had := opCoverage["DefinitelyNotAnOp"]
	delete(opCoverage, "DefinitelyNotAnOp")
	opCoverage["DefinitelyNotAnOp"] = opCoverEntry{excludeReason: "injected phantom"}
	defer func() {
		if had {
			opCoverage["DefinitelyNotAnOp"] = saved
		} else {
			delete(opCoverage, "DefinitelyNotAnOp")
		}
	}()

	m := coverageMatrix()
	row := m["DefinitelyNotAnOp"]
	if row.jvp || row.double {
		t.Fatal("phantom entry acquired capability flags")
	}
	if _, ok := opCoverage["DefinitelyNotAnOp"]; !ok || opCoverage["DefinitelyNotAnOp"].excludeReason == "" {
		t.Fatal("injected exemption missing")
	}
	// 守护断言本体（与 TestOpCoverageWhitelistSync 同款卫生检查的本地复制，
	// 证明注入会被抓住）：
	_, hasJVP := jvpRules[jvpRuleKey{"DefinitelyNotAnOp", any(float64(0))}]
	_, hasDouble := doubleGradOK["DefinitelyNotAnOp"]
	if hasJVP || hasDouble {
		t.Fatal("phantom unexpectedly whitelisted")
	}
	t.Log("phantom exemption entry flagged by the union-whitelist hygiene check")
}
