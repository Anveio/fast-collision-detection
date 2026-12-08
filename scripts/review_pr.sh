#!/usr/bin/env bash
# 1-command local PR reviewer on your Apple Silicon machine:
# Compares `main` vs PR #<N> back-to-back and prints a Markdown delta table.
# Usage: bash scripts/review_pr.sh <PR_NUMBER>
set -euo pipefail

if [ $# -lt 1 ]; then
    echo "Usage: bash scripts/review_pr.sh <PR_NUMBER>"
    exit 1
fi

PR_NUM="$1"
cd "$(dirname "$0")/.."

ORIG_BRANCH="$(git rev-parse --abbrev-ref HEAD)"
cleanup() {
    git checkout -q "$ORIG_BRANCH" 2>/dev/null || true
}
trap cleanup EXIT

echo "=== 1) Benchmarking baseline (main) ==="
git checkout -q main
bash scripts/score.sh --json /tmp/fcd_main.json >/dev/null

echo "=== 2) Checking out PR #$PR_NUM ==="
gh pr checkout "$PR_NUM" -f >/dev/null

echo "=== 3) Checking protected oracle files ==="
CHANGED="$(git diff --name-only main...HEAD)"
echo "$CHANGED" | sed 's/^/  changed: /'
if echo "$CHANGED" | grep -qE "Sources/fcd-bench/(Oracle|main)\.swift"; then
    echo "WARNING: PR #$PR_NUM modifies benchmark/oracle files! Inspect carefully."
fi

echo "=== 4) Benchmarking PR #$PR_NUM ==="
bash scripts/score.sh --json /tmp/fcd_pr.json >/dev/null

python3 - <<'PY'
import json

m = json.load(open("/tmp/fcd_main.json"))
p = json.load(open("/tmp/fcd_pr.json"))
m_map = {r["backend"]: r for r in m["summary"]}

print(f"\n### PR Review Delta on `{p['device']}` (`main` -> PR)")
print("| Backend | Main ms | PR ms | Δ ms | Main VT Crit | PR VT Crit | Main EE Crit | PR EE Crit | Status |")
print("|---|---:|---:|---:|---:|---:|---:|---:|---|")
for r in p["summary"]:
    b = r["backend"]
    o = m_map.get(b)
    if not o:
        continue
    dms = r["sum_gpu_ms"] - o["sum_gpu_ms"]
    pct = 100.0 * dms / max(o["sum_gpu_ms"], 1e-6)
    sign = "+" if dms >= 0 else ""
    print(
        f"| `{b}` | {o['sum_gpu_ms']:.3f} | **{r['sum_gpu_ms']:.3f}** | {sign}{dms:.3f} ({sign}{pct:.1f}%) "
        f"| {o['avg_vt_crit']:.1f}% | {r['avg_vt_crit']:.1f}% "
        f"| {o['avg_ee_crit']:.1f}% | {r['avg_ee_crit']:.1f}% | {r['status']} |"
    )
PY
