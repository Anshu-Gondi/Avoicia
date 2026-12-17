#!/usr/bin/env bash
set -euo pipefail
[[ "${AVOICIA_DEBUG_SCRIPT:-0}" == "1" ]] && set -x

# ───────────────────────────── Paths ─────────────────────────────

KEYS_DIR="${AVOICIA_KEYS_DIR:-$HOME/avoicia-keys}"
SK_PATH="${AVOICIA_SIGNING_KEY_PATH:-$KEYS_DIR/avoicia_prod_sk.bin}"
PK_PATH="${AVOICIA_VERIFYING_KEY_PATH:-$KEYS_DIR/avoicia_prod_pk.bin}"
TOKEN_OUT="${AVOICIA_LICENSE_TOKEN_PATH:-$KEYS_DIR/release_license.bin}"

# Model directory. All three consumers (avoicia-ui, avoicia-kernel,
# sherpa_onnx_asr_model CLI) resolve this via `AVOICIA_MODEL_DIR` first,
# then fall back to the OS data dir. The build script does not create or
# populate it; it only prints where the runtime will look.
MODEL_DIR="${AVOICIA_MODEL_DIR:-$PWD/sherpa_onnx_asr_model}"

# The kernel and UI binaries. avoicia-ui spawns `avoicia-kernel` by name,
# so the runtime needs the kernel on PATH or in the same directory as the
# UI. The build script verifies both landed; the runtime invocation is the
# caller's responsibility (see the runtime notes printed at the end).
BIN_DIR="$PWD/target/release"

# ───────────────────────────── License ─────────────────────────────

LICENSE_ID="${AVOICIA_LICENSE_ID:-release-auto}"
LICENSE_TIER="${AVOICIA_LICENSE_TIER:-1}"
LICENSE_MAX_DEVICES="${AVOICIA_LICENSE_MAX_DEVICES:-1}"
LICENSE_EXPIRES="${AVOICIA_LICENSE_EXPIRES:-0}"

# Feature set for avoicia-ui. ASR is on by default; set AVOICIA_INCLUDE_ASR=0
# for a build without the Sherpa-ONNX stack.
BASE_FEATURES="native-integrity,embed-verifying-key,embed-license-token"
FEATURES="$BASE_FEATURES"
if [[ "${AVOICIA_INCLUDE_ASR:-1}" == "1" ]]; then
  FEATURES="$FEATURES,asr-sherpa-onnx"
fi
if [[ -n "${AVOICIA_EXTRA_FEATURES:-}" ]]; then
  FEATURES="$FEATURES,${AVOICIA_EXTRA_FEATURES}"
fi

# Generate keys + license token if any of the three artifacts is missing,
# or if a forced re-sign was requested.
if [[ ! -s "$TOKEN_OUT" || ! -f "$SK_PATH" || ! -f "$PK_PATH" || "${AVOICIA_FORCE_RESIGN:-0}" == "1" ]]; then
  if ! command -v zakanto-keygen >/dev/null 2>&1; then
    echo "error: zakanto-keygen not found on PATH; install it first (cargo install --path ../Zakanto)" >&2
    exit 1
  fi
  mkdir -p "$KEYS_DIR"
  if [[ ! -f "$SK_PATH" || ! -f "$PK_PATH" ]]; then
    zakanto-keygen keygen --sk "$SK_PATH" --pk "$PK_PATH"
  fi
  mkdir -p "$(dirname "$TOKEN_OUT")"
  zakanto-keygen sign \
    --sk "$SK_PATH" \
    --out "$TOKEN_OUT" \
    --id "$LICENSE_ID" \
    --tier "$LICENSE_TIER" \
    --max-devices "$LICENSE_MAX_DEVICES" \
    --expires "$LICENSE_EXPIRES"
fi

# ───────────────────────────── Build ─────────────────────────────

# Build the kernel first (no UI feature flags apply to it). The kernel
# links `fipc` on supported desktop targets and `std::os::unix::net` on
# everything else; it does not need the license features.
cargo build --release --locked -p avoicia-kernel

# Build the UI with the license/ASR feature set.
AVOICIA_VERIFYING_KEY_PATH="$PK_PATH" \
AVOICIA_LICENSE_TOKEN_PATH="$TOKEN_OUT" \
  cargo build --release --locked -p avoicia-ui --features "$FEATURES"

# ───────────────────────────── Verify ─────────────────────────────

for bin in avoicia-ui avoicia-kernel; do
  if [[ ! -x "$BIN_DIR/$bin" ]]; then
    echo "error: $BIN_DIR/$bin not found after build" >&2
    exit 1
  fi
done

# libfastipc.so is loaded dynamically by the fipc backend. It lives under
# target/release/build/fipc-sys-*/out/ and is not on the default loader
# path. Copy it next to the binaries so a shipped release directory is
# self-contained, and print the LD_LIBRARY_PATH invocation for local runs.
FIPC_SO="$(find target/release/build -name 'libfastipc.so' -print -quit 2>/dev/null || true)"
if [[ -n "$FIPC_SO" ]]; then
  cp -f "$FIPC_SO" "$BIN_DIR/libfastipc.so"
fi

# ───────────────────────────── Report ─────────────────────────────

echo
echo "Built:"
ls -lh "$BIN_DIR/avoicia-ui" "$BIN_DIR/avoicia-kernel"
[[ -f "$BIN_DIR/libfastipc.so" ]] && ls -lh "$BIN_DIR/libfastipc.so"
echo
echo "Runtime notes:"
echo "  AVOICIA_MODEL_DIR=$MODEL_DIR"
echo "    Default is ./sherpa_onnx_asr_model relative to the working directory."
echo "    Download models via the UI (Models tab) or the CLI:"
echo "      cargo run --release -p sherpa_onnx_asr_model -- list"
echo "      cargo run --release -p sherpa_onnx_asr_model -- zipformer-en-streaming"
echo "    The CLI and the UI both write under \$AVOICIA_MODEL_DIR; the kernel"
echo "    reads from the same path."
echo
echo "  avoicia-ui spawns avoicia-kernel by name; keep them in the same"
echo "  directory or on PATH."
echo "    PATH=\"$BIN_DIR:\$PATH\" $BIN_DIR/avoicia-ui"
echo
echo "  libfastipc.so is required by the fipc backend (desktop targets only)."
echo "    On Linux: LD_LIBRARY_PATH=\"$BIN_DIR:\${LD_LIBRARY_PATH:-}\" $BIN_DIR/avoicia-ui"
echo "    On macOS: DYLD_LIBRARY_PATH=\"$BIN_DIR:\${DYLD_LIBRARY_PATH:-}\" $BIN_DIR/avoicia-ui"

if [[ "${AVOICIA_CLEANUP_KEYGEN:-0}" == "1" ]]; then
  if command -v cargo >/dev/null 2>&1 && cargo uninstall zakanto-keygen 2>/dev/null; then
    true
  fi
  if command -v zakanto-keygen >/dev/null 2>&1; then
    KEYGEN_BIN="$(command -v zakanto-keygen)"
    rm -f "$KEYGEN_BIN"
  fi
fi
