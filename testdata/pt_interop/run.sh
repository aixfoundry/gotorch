#!/bin/bash
# pt_interop/run.sh — bidirectional torch.save/torch.load interop acceptance.
# (a) SavePT -> real torch.load   (b) real torch.save -> LoadPT
# Not part of CI (CI has no torch); run manually with the wrapper python.
set -e
ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
PY=/home/pana/.local/share/gotorch-pylibs/gotorch-py3
OUT=${1:-/tmp/opencode/pt_interop}
mkdir -p "$OUT"
cd "$ROOT"
echo "--- (a) Go SavePT -> torch.load ---"
go run testdata/pt_interop/save_dump.go "$OUT"
"$PY" -W ignore testdata/pt_interop/verify_go_saves.py "$OUT/go_expect.json" "$OUT"
echo "--- (b) torch.save -> Go LoadPT ---"
"$PY" -W ignore testdata/pt_interop/save_gen.py "$OUT"
go run testdata/pt_interop/verify_torch_saves.go "$OUT"
echo "--- interop OK ---"
