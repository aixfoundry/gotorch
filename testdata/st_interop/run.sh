#!/bin/bash
# st_interop/run.sh — bidirectional safetensors interop acceptance.
# (a) SaveST -> safetensors.torch.load_file + safe_open
# (b) safetensors.torch.save_file -> LoadST
# Not part of CI (CI has no torch); run manually with the wrapper python.
set -e
ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
PY=/home/pana/.local/share/gotorch-pylibs/gotorch-py3
OUT=${1:-/tmp/opencode/st_interop}
mkdir -p "$OUT"
cd "$ROOT"
echo "--- (a) Go SaveST -> safetensors.torch.load_file ---"
go run testdata/st_interop/st_save_dump.go "$OUT"
"$PY" -W ignore testdata/st_interop/st_verify_go_saves.py "$OUT/go_expect.json" "$OUT"
echo "--- (b) safetensors.torch.save_file -> Go LoadST ---"
"$PY" -W ignore testdata/st_interop/st_save_gen.py "$OUT"
go run testdata/st_interop/st_verify_torch_saves.go "$OUT"
echo "--- interop OK ---"
