#!/usr/bin/env bash
# Layer 3 (end-to-end / system): builds the CLI and runs the full pipeline
# a user would actually run -- build, correctness verify, then a benchmark
# run that produces a real report.json -- and checks the artifact came out
# looking sane. This is what CI's "system" job runs; it's also what to run
# by hand to sanity-check a change before committing.
set -euo pipefail

cd "$(dirname "$0")/.."

echo "== e2e: build =="
swift build

echo "== e2e: verify (GPU-vs-CPU correctness) =="
if [ "${TENSORTRACE_NO_GPU:-0}" = "1" ]; then
  echo "TENSORTRACE_NO_GPU=1 -- skipping GPU verify step (documented CI limitation, see README)"
else
  swift run tensortrace verify
fi

echo "== e2e: bench --quick (full pipeline, small sizes) =="
OUT="$(mktemp -t tensortrace_e2e_report).json"
if [ "${TENSORTRACE_NO_GPU:-0}" = "1" ]; then
  echo "TENSORTRACE_NO_GPU=1 -- skipping GPU bench step (documented CI limitation, see README)"
else
  swift run tensortrace bench --quick --out "$OUT"

  echo "== e2e: validate report shape =="
  python3 - "$OUT" <<'PY'
import json, sys
with open(sys.argv[1]) as f:
    d = json.load(f)
required = ["meta", "matmul", "matmulTileSweep", "softmax", "elementwiseRoofline"]
for key in required:
    assert key in d, f"missing top-level key: {key}"
assert len(d["matmul"]) > 0, "no matmul results"
for m in d["matmul"]:
    assert m["correctness"]["passed"], f"matmul {m['m']}x{m['n']}x{m['k']} failed correctness in e2e run"
for s in d["softmax"]:
    assert s["correctness"]["passed"], f"softmax {s['rows']}x{s['cols']} failed correctness in e2e run"
print(f"report.json shape OK: {len(d['matmul'])} matmul sizes, {len(d['softmax'])} softmax sizes")
PY

  rm -f "$OUT"
fi

echo "== e2e: PASSED =="
