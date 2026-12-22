#!/usr/bin/env bash
set -euo pipefail
if [[ $# == 0 ]]; then set -- --help; fi
exec bash "$(dirname "${BASH_SOURCE[0]}")/scene.sh" "$@" --scene building --preset city
