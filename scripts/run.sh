#!/usr/bin/env bash
# Thin wrapper for the pipeline (from repo root).
set -euo pipefail
cd "$(dirname "$0")/.."
exec python -m liquidity_risk "$@"
