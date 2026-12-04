#!/usr/bin/env sh
# Install `memory` (Rust AI memory kernel) on Linux/macOS with Fail-Closed SHA-256 verification.
# Usage: curl -fsSL https://raw.githubusercontent.com/stone1524/memory/main/install.sh | sh
set -eu

REPO="stone1524/memory"
VERSION="${MEMORY_VERSION:-latest}"
INSTALL_DIR="${MEMORY_INSTALL_DIR:-$HOME/.local/bin}"

OS="$(uname -s)"
ARCH="$(uname -m)"

case "${OS}/${ARCH}" in
  Linux/x86_64|Linux/amd64)
    ASSET="memory-x86_64-unknown-linux-gnu"
    ;;
  Darwin/arm64|Darwin/aarch64)
    ASSET="memory-aarch64-apple-darwin"
    ;;
  Darwin/x86_64|Darwin/amd64)
    ASSET="memory-x86_64-apple-darwin"
    ;;
  *)
    echo "[memory] Unsupported platform: ${OS}/${ARCH}" >&2
    exit 1
    ;;
esac

if [ "$VERSION" = "latest" ]; then
  BASE_URL="https://github.com/${REPO}/releases/latest/download"
else
  case "$VERSION" in
    v*) TAG="$VERSION" ;;
    *) TAG="v$VERSION" ;;
  esac
  BASE_URL="https://github.com/${REPO}/releases/download/${TAG}"
fi

TMP_DIR="$(mktemp -d)"
cleanup() { rm -rf "$TMP_DIR"; }
trap cleanup EXIT INT TERM

echo "[memory] Downloading ${ASSET} (${VERSION})..."
curl -fsSL "${BASE_URL}/${ASSET}" -o "${TMP_DIR}/${ASSET}"
curl -fsSL "${BASE_URL}/SHA256SUMS.txt" -o "${TMP_DIR}/SHA256SUMS.txt"

# Fail-Closed SHA-256 verification
EXPECTED="$(awk -v asset="$ASSET" '{name=$NF; sub(/^\*/, "", name); if (name == asset) { print tolower($1); exit }}' "${TMP_DIR}/SHA256SUMS.txt")"
if [ -z "$EXPECTED" ]; then
  echo "[memory] Fail-Closed: SHA256SUMS.txt missing entry for ${ASSET}" >&2
  exit 1
fi

if command -v sha256sum >/dev/null 2>&1; then
  ACTUAL="$(sha256sum "${TMP_DIR}/${ASSET}" | awk '{print tolower($1)}')"
elif command -v shasum >/dev/null 2>&1; then
  ACTUAL="$(shasum -a 256 "${TMP_DIR}/${ASSET}" | awk '{print tolower($1)}')"
else
  echo "[memory] Fail-Closed: neither sha256sum nor shasum found to verify binary" >&2
  exit 1
fi

if [ "$EXPECTED" != "$ACTUAL" ]; then
  echo "[memory] Fail-Closed: SHA-256 mismatch! expected=${EXPECTED} actual=${ACTUAL}" >&2
  exit 1
fi
echo "[memory] SHA-256 verified: ${ACTUAL}"

mkdir -p "$INSTALL_DIR"
TARGET="${INSTALL_DIR}/memory"
if [ -x "$TARGET" ]; then
  "$TARGET" daemon stop >/dev/null 2>&1 || true
fi

chmod 0755 "${TMP_DIR}/${ASSET}"
mv -f "${TMP_DIR}/${ASSET}" "$TARGET"

echo "[memory] Installed $("$TARGET" --version) -> ${TARGET}"

case ":${PATH}:" in
  *":${INSTALL_DIR}:"*) ;;
  *)
    echo ""
    echo "[memory] Add ${INSTALL_DIR} to your PATH:"
    echo "  export PATH=\"${INSTALL_DIR}:\$PATH\""
    ;;
esac

echo ""
echo "Next steps:"
echo "  memory connect --target all --mode auto  # Auto-pick optimal mode per client (hybrid/cli/mcp)"
echo "  memory connect --target all --mode cli   # Force zero-schema CLI mode everywhere"
echo "  memory doctor                            # Verify daemon, vectors & audit chain"
