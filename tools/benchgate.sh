#!/usr/bin/env bash
# tools/benchgate.sh — E1 CI 性能门禁（benchstat 显著性回归检验）。
#
# 用法：
#   tools/benchgate.sh                       # 基线 vs 新跑，回归则非零退出
#   BENCHGATE_WARN=1 tools/benchgate.sh      # 只告警不阻塞（首期 CI 用此模式）
#   BENCHGATE_BASELINE=path tools/benchgate.sh
#   BENCHGATE_OUT=path tools/benchgate.sh    # 保存新结果（默认 /tmp，不入库）
#   BENCHGATE_UPDATE=1 tools/benchgate.sh    # 用本次结果刷新基线（重建基线用）
#
# 生成基线时的环境标签（goos/goarch/pkg/cpu，cpu 行含尾随空格）会作为
# benchstat 的 config 键参与匹配：两个结果文件的这些标签必须逐字节一致
# 才会合并成 A/B 对比表，否则 benchstat 只输出两张独立表、解析不到回归。
# 本脚本两端都用 go test 原生输出，标签天然一致；手工伪造基线时务必
# 原样复制头行（含 cpu 行尾随空格）。
#
# 门禁标准：某项 sec/op 相对基线 >+20% 且 p<0.05（benchstat 判定非噪声）
# 才算回归；仅 >20% 但 benchstat 标 "~"（噪声）不算。
#
# runner 规格要求与本机基线不可跨机比性：基线在固定机型（Ryzen 9 7950X,
# 32 线程, Go 1.27.5, Linux）生成。shared runner 规格不可控、噪声大，跨机
# 比较必然失真——首期 CI 必须 BENCHGATE_WARN=1 告警模式；待固定规格 runner
# 就位后，同规格机型重建基线再切阻塞模式。阈值 20% 即为 shared-runner 噪声
# 余量，勿调低。
#
# 噪声控制：固定 -benchtime=2s -count=6；固定 GOGC/GOMAXPROCS/版本变量；
# 门禁集只含 5 个稳定代表项（总 runtime ≤2min，见 benchgate_test.go）。
set -uo pipefail
cd "$(dirname "$0")/.."

BIN=/tmp/opencode/bin/benchstat
command -v "$BIN" >/dev/null 2>&1 || BIN="$(go env GOPATH)/bin/benchstat"
command -v "$BIN" >/dev/null 2>&1 || BIN="$(command -v benchstat || true)"
if [ -z "${BIN:-}" ]; then
	echo "benchstat not found; run: go install golang.org/x/perf/cmd/benchstat@latest" >&2
	exit 2
fi

BASELINE="${BENCHGATE_BASELINE:-testdata/bench/baseline.txt}"
OUT="${BENCHGATE_OUT:-/tmp/opencode/benchgate/new.txt}"
mkdir -p "$(dirname "$OUT")"

if [ "${BENCHGATE_UPDATE:-0}" = "1" ]; then
	echo "== benchgate: 更新基线 → $BASELINE =="
	timeout 300s go test -run '^$' -bench 'BenchmarkGate' \
		-benchtime=2s -count=6 . ./nn >"$BASELINE.new" || exit 2
	mv "$BASELINE.new" "$BASELINE"
	echo "基线已更新。"
	exit 0
fi

if [ ! -f "$BASELINE" ]; then
	echo "baseline missing: $BASELINE" >&2
	exit 2
fi

echo "== benchgate: 跑门禁集（约 2 分钟）→ $OUT =="
timeout 300s go test -run '^$' -bench 'BenchmarkGate' \
	-benchtime=2s -count=6 . ./nn >"$OUT" || {
	echo "benchmark run failed" >&2
	exit 2
}

echo "== benchstat: $BASELINE vs $OUT =="
CSV="$("$BIN" -format=csv -alpha=0.05 "$BASELINE" "$OUT" 2>/dev/null)" || {
	echo "benchstat failed" >&2
	exit 2
}

# 解析 A/B 列：基线列 2，新列 4，vs base 列 6，P 列 7（含 vs base 行的 n/P）。
FAILED=0
while IFS=, read -r name base _ new _ vs p _; do
	case $name in ,*|geomean) continue ;; esac
	change=${vs#*+}; change=${change#*+}
	case $vs in
	\~*|"") continue ;; # benchstat 判 "~" = 噪声，不放行也不拦截
	*)
		pct=$(printf '%s' "$vs" | sed 's/.*+//; s/%$//')
		pval=$(printf '%s' "$p" | sed 's/^p=//; s/ .*//')
		if awk -v c="$pct" -v p="$pval" 'BEGIN { exit !(c > 20 && p < 0.05) }'; then
			echo "REGRESSION: $name  base=$base  new=$new  change=$vs  $p"
			FAILED=1
		fi
		;;
	esac
done <<EOF
$CSV
EOF

if [ "$FAILED" = 0 ]; then
	echo "benchgate: PASS（无显著回归）"
	exit 0
fi
if [ "${BENCHGATE_WARN:-0}" = "1" ]; then
	echo "benchgate: WARNING 检出回归，但告警模式不阻塞（BENCHGATE_WARN=1）"
	exit 0
fi
echo "benchgate: FAIL 性能回归门禁未通过（>+20% 且 p<0.05）"
exit 1
