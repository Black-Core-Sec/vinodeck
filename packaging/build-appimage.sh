#!/usr/bin/env bash
# Build dist/VinoDeck-<version>-x86_64.AppImage from source.
# Usage: packaging/build-appimage.sh
# Needs: a Python venv with PyInstaller + PySide6-Essentials + requests (see README),
#        curl, and network access on first run to download appimagetool.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
VERSION="$(python3 -c 'import re; print(re.search(r"__version__ = \"([^\"]+)\"", open("src/vinodeck/__init__.py").read()).group(1))')"
ARCH="${ARCH:-x86_64}"
BUILD_DIR="${VINODECK_BUILD_DIR:-${TMPDIR:-/tmp}/vinodeck-build}"
PYINSTALLER="${PYINSTALLER:-pyinstaller}"
APPIMAGETOOL="${APPIMAGETOOL:-${TMPDIR:-/tmp}/appimagetool-${ARCH}.AppImage}"
TOOL_URL="https://github.com/AppImage/appimagetool/releases/download/continuous/appimagetool-${ARCH}.AppImage"

echo "==> Building VinoDeck ${VERSION}"
rm -rf "$BUILD_DIR/dist" "$BUILD_DIR/build" "$BUILD_DIR/VinoDeck.AppDir"
mkdir -p "$BUILD_DIR"
"$PYINSTALLER" --noconfirm --clean --distpath "$BUILD_DIR/dist" \
    --workpath "$BUILD_DIR/build" "$ROOT/packaging/vinodeck.spec"

APPDIR="$BUILD_DIR/VinoDeck.AppDir"
mkdir -p "$APPDIR/usr/bin" "$APPDIR/usr/share/applications" \
         "$APPDIR/usr/share/icons/hicolor/512x512/apps" \
         "$APPDIR/usr/share/icons/hicolor/256x256/apps" \
         "$APPDIR/usr/share/icons/hicolor/128x128/apps" \
         "$APPDIR/usr/share/icons/hicolor/scalable/apps" \
         "$APPDIR/usr/share/metainfo"
cp -a "$BUILD_DIR/dist/vinodeck/." "$APPDIR/usr/bin/"
cp packaging/AppRun "$APPDIR/AppRun"
chmod +x "$APPDIR/AppRun"
cp packaging/vinodeck.desktop "$APPDIR/vinodeck.desktop"
cp packaging/vinodeck.desktop "$APPDIR/usr/share/applications/vinodeck.desktop"
cp assets/vinodeck.png "$APPDIR/vinodeck.png"
cp assets/vinodeck.png "$APPDIR/usr/share/icons/hicolor/512x512/apps/vinodeck.png"
cp assets/vinodeck-256.png "$APPDIR/usr/share/icons/hicolor/256x256/apps/vinodeck.png"
cp assets/vinodeck-128.png "$APPDIR/usr/share/icons/hicolor/128x128/apps/vinodeck.png"
cp assets/vinodeck.svg "$APPDIR/usr/share/icons/hicolor/scalable/apps/vinodeck.svg"
cat > "$APPDIR/usr/share/metainfo/vinodeck.appdata.xml" <<XML
<?xml version="1.0" encoding="UTF-8"?>
<component type="desktop-application">
  <id>vinodeck</id>
  <metadata_license>MIT</metadata_license>
  <project_license>MIT</project_license>
  <name>VinoDeck</name>
  <summary>Desktop cockpit for OpenVINO Model Server in Docker</summary>
  <description>
    <p>VinoDeck turns OpenVINO Model Server in Docker into a local AI server: pull ready OpenVINO models from
       Hugging Face, run them on CPU, Intel GPU or NPU, manage the container and chat with the
       OpenAI-compatible endpoint — all from one dark cockpit. Local AI, docked.</p>
  </description>
  <launchable type="desktop-id">vinodeck.desktop</launchable>
  <releases><release version="${VERSION}" date="2026-12-31"/></releases>
</component>
XML

if [ ! -x "$APPIMAGETOOL" ]; then
    echo "==> Downloading appimagetool"
    curl -fL --retry 3 -o "$APPIMAGETOOL" "$TOOL_URL"
    chmod +x "$APPIMAGETOOL"
fi

mkdir -p "$ROOT/dist"
OUT="$ROOT/dist/VinoDeck-${VERSION}-${ARCH}.AppImage"
rm -f "$OUT"
echo "==> Packaging AppImage"
# --no-appstream avoids requiring appstreamcli / network validation; run with extract-and-run on hosts without FUSE.
APPIMAGE_EXTRACT_AND_RUN=1 ARCH="$ARCH" "$APPIMAGETOOL" --no-appstream "$APPDIR" "$OUT"
chmod +x "$OUT"
(cd "$ROOT/dist" && sha256sum "$(basename "$OUT")" > "$(basename "$OUT").sha256")
echo "==> Done: $OUT"
ls -lh "$OUT"
