#!/usr/bin/env bash
# Build a Debian/Ubuntu package: dist/agentic-ai_<version>_<arch>.deb
#
#   python install.py --cpu            # (once) a CPU build keeps the package small; GPU users
#   ./packaging/build_deb.sh           #        can still run `agentic-ai` and it uses their GPU
#                                      #        if a CUDA build is installed later (see README)
#
# Installs to /opt/agentic-ai, adds `agentic-ai` to PATH and an application-menu entry.
# User data (models, index, summaries) lives in ~/.local/share/agentic-ai.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
PY="${PYTHON:-$ROOT/.venv/bin/python}"
VERSION="$(sed -n 's/^version = "\(.*\)"/\1/p' "$ROOT/pyproject.toml")"
ARCH="$(dpkg --print-architecture 2>/dev/null || echo amd64)"
PKG="agentic-ai_${VERSION}_${ARCH}"
STAGE="$ROOT/dist/deb/$PKG"

echo "== Building bundle with PyInstaller ($PY)"
"$PY" "$ROOT/build_exe.py"

echo "== Staging $PKG"
rm -rf "$STAGE"
mkdir -p "$STAGE/DEBIAN" "$STAGE/opt/agentic-ai" "$STAGE/usr/bin" \
         "$STAGE/usr/share/applications" "$STAGE/usr/share/icons/hicolor/scalable/apps"
cp -a "$ROOT/dist/agentic-ai/." "$STAGE/opt/agentic-ai/"
cp "$ROOT/packaging/agentic-ai.svg" "$STAGE/usr/share/icons/hicolor/scalable/apps/agentic-ai.svg"
cp "$ROOT/packaging/agentic-ai.desktop" "$STAGE/usr/share/applications/agentic-ai.desktop"
cat > "$STAGE/usr/bin/agentic-ai" <<'EOF'
#!/bin/sh
exec /opt/agentic-ai/agentic-ai "$@"
EOF
chmod 755 "$STAGE/usr/bin/agentic-ai"

SIZE_KB=$(du -sk "$STAGE/opt" | cut -f1)
cat > "$STAGE/DEBIAN/control" <<EOF
Package: agentic-ai
Version: $VERSION
Section: utils
Priority: optional
Architecture: $ARCH
Installed-Size: $SIZE_KB
Depends: libc6 (>= 2.31), libgomp1
Recommends: ffmpeg, espeak-ng
Maintainer: Agentic AI <noreply@example.com>
Homepage: https://github.com/your-org/agentic-ai
Description: Offline document & video summarizer with local-LLM chat
 Summarize PDFs, Office files, web pages, audio and YouTube videos, then
 chat with everything you indexed, with page-level citations. Runs fully
 offline on local models; detects NVIDIA GPUs automatically.
 .
 After installing run: agentic-ai setup   (downloads the models once)
 then:                 agentic-ai app     (opens the web UI)
EOF
cat > "$STAGE/DEBIAN/postinst" <<'EOF'
#!/bin/sh
set -e
command -v update-desktop-database >/dev/null 2>&1 && update-desktop-database -q || true
command -v gtk-update-icon-cache >/dev/null 2>&1 && gtk-update-icon-cache -q /usr/share/icons/hicolor 2>/dev/null || true
echo "Agentic AI installed. Run 'agentic-ai setup' once to download the models, then 'agentic-ai app'."
EOF
chmod 755 "$STAGE/DEBIAN/postinst"

echo "== Packing"
dpkg-deb --build --root-owner-group "$STAGE" "$ROOT/dist/$PKG.deb"
ls -lh "$ROOT/dist/$PKG.deb"
echo "Install with: sudo apt install ./dist/$PKG.deb"
