#!/usr/bin/env bash
set -euo pipefail
root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
if [[ $# == 0 || $1 == -h || $1 == --help ]]; then
    echo "Usage: bash scripts/scene.sh DATA [auto|35000] [--preset base|big|city] [OPTIONS]"
    exec "${PYTHON:-python3}" "$root/train.py" --help
fi
data=$1
shift
if [[ $# -gt 0 && $1 != -* ]]; then
    steps=$1
    shift
    set -- --iterations "$steps" "$@"
fi
exec "${PYTHON:-python3}" "$root/train.py" -s "$data" "$@"
