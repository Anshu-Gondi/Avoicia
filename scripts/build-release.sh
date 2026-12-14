#!/usr/bin/env bash
set -euo pipefail

KEYS_DIR="${AVOICIA_KEYS_DIR:-$HOME/avoicia-keys}"
SK_PATH="${AVOICIA_SIGNING_KEY_PATH:-$KEYS_DIR/avoicia_prod_sk.bin}"
PK_PATH="${AVOICIA_VERIFYING_KEY_PATH:-$KEYS_DIR/avoicia_prod_pk.bin}"
TOKEN_OUT="${AVOICIA_LICENSE_TOKEN_PATH:-$KEYS_DIR/release_license.bin}"

LICENSE_ID="${AVOICIA_LICENSE_ID:-release-auto}"
LICENSE_TIER="${AVOICIA_LICENSE_TIER:-1}"
LICENSE_MAX_DEVICES="${AVOICIA_LICENSE_MAX_DEVICES:-1}"
LICENSE_EXPIRES="${AVOICIA_LICENSE_EXPIRES:-0}"

EXTRA_FEATURES="${AVOICIA_EXTRA_FEATURES:-}"
FEATURES="native-integrity,embed-verifying-key,embed-license-token,asr-sherpa-onnx"
if [[ -n "$EXTRA_FEATURES" ]]; then
  FEATURES="${FEATURES},${EXTRA_FEATURES}"
fi

if [[ ! -f "$SK_PATH" || ! -f "$PK_PATH" ]]; then
  mkdir -p "$KEYS_DIR"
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

AVOICIA_VERIFYING_KEY_PATH="$PK_PATH" \
AVOICIA_LICENSE_TOKEN_PATH="$TOKEN_OUT" \
  cargo build --release -p avoicia-ui --features "$FEATURES"
