#!/usr/bin/env bash
# drain_readout.sh — run the UI drain readout against the release build and
# emit a markdown row for the UI batch-drain layer of the benchmark table.
#
# Usage:
#   scripts/drain_readout.sh [N_EVENTS] [--trace]
#
# Default N_EVENTS = 10000. Requires target/release/avoicia-ui (built with
# --drain-readout) or target/release/examples/drain_readout. Run
# scripts/build-release.sh first. Exits non-zero if max_drain_ns > 300 us.

set -euo pipefail
[[ "${AVOICIA_DEBUG_SCRIPT:-0}" == "1" ]] && set -x

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

N="${1:-10000}"
TRACE=0
for arg in "$@"; do
  case "$arg" in
    --trace) TRACE=1 ;;
    *) ;;
  esac
done

BIN="$ROOT/target/release/avoicia-ui"
EXAMPLE="$ROOT/target/release/examples/drain_readout"

if [[ -x "$BIN" ]] && "$BIN" --help 2>&1 | grep -q -- '--drain-readout'; then
  RUN=("$BIN" --drain-readout "$N")
elif [[ -x "$EXAMPLE" ]]; then
  RUN=("$EXAMPLE" "$N")
else
  echo "error: neither $BIN (with --drain-readout) nor $EXAMPLE exists." >&2
  echo "       run scripts/build-release.sh, then rebuild with --drain-readout or the example." >&2
  exit 1
fi

# Mirror the release launch env exactly:
#   AVOICIA_MODEL_DIR="$PWD/sherpa_onnx_asr_model"
#   LD_LIBRARY_PATH="$PWD/target/release:${LD_LIBRARY_PATH:-}"
#   PATH="$PWD/target/release:$PATH"
# $ROOT == $PWD after the cd above.
env \
  AVOICIA_MODEL_DIR="${AVOICIA_MODEL_DIR:-$ROOT/sherpa_onnx_asr_model}" \
  LD_LIBRARY_PATH="$ROOT/target/release:${LD_LIBRARY_PATH:-}" \
  PATH="$ROOT/target/release:$PATH" \
  $( [[ "$TRACE" == "1" ]] && echo "AVOICIA_DRAIN_TRACE=1" ) \
  "${RUN[@]}"
