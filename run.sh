#!/usr/bin/env bash
# Run VinoDeck from a source checkout: ./run.sh [--page server|catalog|library|playground|settings]
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
export PYTHONPATH="$HERE/src${PYTHONPATH:+:$PYTHONPATH}"
exec python -m vinodeck "$@"
