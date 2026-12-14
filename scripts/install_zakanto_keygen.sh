#!/usr/bin/env bash
set -euo pipefail

ZAKANTO_REPO="https://github.com/Anshu-Gondi/Zakanto.git"
ZAKANTO_TAG="v0.2.1"

if ! command -v cargo >/dev/null 2>&1; then
  echo "error: cargo is not installed or not in PATH" >&2
  exit 1
fi

echo "Installing zakanto-keygen from ${ZAKANTO_REPO} (tag ${ZAKANTO_TAG})..."
cargo install --git "${ZAKANTO_REPO}" --tag "${ZAKANTO_TAG}" --bin zakanto-keygen

echo "Verifying installation..."
zakanto-keygen --help >/dev/null
echo "zakanto-keygen ready: $(command -v zakanto-keygen)"
