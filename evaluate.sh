#!/usr/bin/env bash
set -euo pipefail
sgt_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
cd "$sgt_dir"
exec "${PYTHON:-python}" evaluate_stereo.py "$@"
