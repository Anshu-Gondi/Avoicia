#!/usr/bin/env bash
# bench_to_markdown.sh — run criterion benches and emit a markdown summary table.
#
# Usage:
#   scripts/bench_to_markdown.sh [--baseline <name>] [--output <file>] [cargo-bench-args...]
#
# Examples:
#   scripts/bench_to_markdown.sh                      # all default benches
#   scripts/bench_to_markdown.sh --baseline v2        # compare to saved baseline v2
#   scripts/bench_to_markdown.sh -p avoicia-ipc --bench ipc_roundtrip
#   scripts/bench_to_markdown.sh --output /tmp/x.md
#
# Reads target/criterion/**/new/estimates.json (median + confidence interval)
# and prints one markdown row per benchmark.
#
# Note on Criterion's directory layout: a plain `bench_function("foo")` writes
#   <group>/foo/new/estimates.json
# while a `bench_function(BenchmarkId::new("fn", "id"))` writes
#   <group>/fn/id/new/estimates.json
# so the group/bench split walks up from `new/` to the first path component
# under `target/criterion`, and joins everything between it and `new/` as the
# bench name.

set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

OUTPUT=""
BASELINE="base"
BENCH_ARGS=()

while [[ $# -gt 0 ]]; do
  case "$1" in
    --output)   OUTPUT="$2"; shift 2 ;;
    --baseline) BASELINE="$2"; shift 2 ;;
    *)          BENCH_ARGS+=("$1"); shift ;;
  esac
done

# Default benches: intent_chain in avoicia-core and ipc_roundtrip in
# avoicia-ipc. `cargo bench` accepts multiple `-p`/`--bench` pairs.
if [[ ${#BENCH_ARGS[@]} -eq 0 ]]; then
  BENCH_ARGS=(
    -p avoicia-core --bench intent_chain
    -p avoicia-ipc  --bench ipc_roundtrip
  )
fi

echo "running: cargo bench ${BENCH_ARGS[*]}" >&2
cargo bench "${BENCH_ARGS[@]}" -- --save-baseline "${BASELINE}" >/dev/null

echo "reading criterion estimates under target/criterion/**/new/estimates.json" >&2

python3 - "$ROOT" "$BASELINE" <<'PY'
import json, os, sys

root, baseline = sys.argv[1], sys.argv[2]
crit = os.path.join(root, "target", "criterion")
rows = []

for dirpath, _dirnames, filenames in os.walk(crit):
    if os.path.basename(dirpath) != "new":
        continue
    est_path = os.path.join(dirpath, "estimates.json")
    if not os.path.isfile(est_path):
        continue
    with open(est_path) as f:
        new = json.load(f)

    # Path relative to target/criterion, e.g.:
    #   avoicia_ipc/roundtrip/encode/intent_result_100b/new
    #   intent_chain/foo/new
    rel = os.path.relpath(dirpath, crit)
    parts = rel.split(os.sep)
    # Drop the trailing "new".
    if parts and parts[-1] == "new":
        parts = parts[:-1]
    if len(parts) < 2:
        continue

    group = parts[0]
    # Everything between the group and `new/` is the bench name, joined with
    # "/" so BenchmarkId nesting (function/id) stays readable.
    bench = "/".join(parts[1:])

    def median_ns(d):
        m = d.get("median") or d.get("mean")
        return m["point_estimate"] if m else None

    def ci_ns(d):
        m = d.get("median") or d.get("mean")
        if not m:
            return None
        ci = m.get("confidence_interval") or {}
        return (ci.get("lower_bound"), ci.get("upper_bound"))

    med = median_ns(new)
    ci = ci_ns(new)
    if med is None:
        continue

    # The baseline directory sits next to `new/` under the benchmark's own
    # directory: <...>/<baseline>/estimates.json.
    base_path = os.path.join(os.path.dirname(dirpath), baseline, "estimates.json")
    change = None
    if os.path.isfile(base_path):
        with open(base_path) as f:
            base = json.load(f)
        base_med = median_ns(base)
        if base_med and base_med > 0:
            change = (med - base_med) / base_med * 100.0

    rows.append((group, bench, med, ci, change))

# Sort by group then bench for a stable table.
rows.sort(key=lambda r: (r[0], r[1]))

def fmt_ns(ns):
    if ns is None:
        return "—"
    if ns >= 1_000_000:
        return f"{ns/1_000_000:.2f} ms"
    if ns >= 1_000:
        return f"{ns/1_000:.2f} µs"
    return f"{ns:.1f} ns"

def fmt_change(pct):
    if pct is None:
        return "—"
    sign = "+" if pct > 0 else ""
    return f"{sign}{pct:.1f}%"

print()
print("| Group | Bench | Median | Change vs baseline |")
print("|---|---|---|---|")
for group, bench, med, ci, change in rows:
    print(f"| `{group}` | `{bench}` | {fmt_ns(med)} | {fmt_change(change)} |")
print()
PY
