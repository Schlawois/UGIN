#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "$0")"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
exec "${UGIN_PYTHON:-python3}" -m unittest discover -s tests -v
