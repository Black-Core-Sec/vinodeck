#!/usr/bin/env bash
# Build the converter image locally from the repository root.
# Usage: containers/converter/build.sh [tag]
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$ROOT"
VERSION="$(python3 -c 'import re; print(re.search(r"__version__ = \"([^\"]+)\"", open("src/vinodeck/__init__.py").read()).group(1))')"
IMAGE="${1:-ghcr.io/black-core-sec/vinodeck-converter:${VERSION}}"
DOCKER="${VINODECK_DOCKER:-docker}"

echo "==> Building ${IMAGE}"
"$DOCKER" build -f containers/converter/Dockerfile -t "$IMAGE" .
docker_image_id="$($DOCKER image inspect -f '{{.Id}}' "$IMAGE")"
echo "$IMAGE  $docker_image_id"
