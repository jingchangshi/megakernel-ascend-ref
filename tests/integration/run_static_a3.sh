#!/usr/bin/env bash
# Compatibility entry for the existing A3 development workflow.
set -euo pipefail
exec "$(dirname "$0")/run_static.sh" A3
