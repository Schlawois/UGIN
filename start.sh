#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "$0")"
export UGIN_HOME="${UGIN_HOME:-$PWD/UGINDATA}"  # ein Datenordner (Entscheidung 16)
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
# Desktop-Trainingsknöpfe steuern den modernen Lehrplan, sofern dort initialisiert.
export UGIN_LEARNING_HOME="${UGIN_LEARNING_HOME:-$PWD/UGINDATA/learning}"
runtime_python="${UGIN_RUNTIME_PYTHON:-}"
if [[ -z "$runtime_python" && -f .training-python ]]; then
    IFS= read -r runtime_python < .training-python
fi
runtime_python="${runtime_python:-$PWD/.venv/bin/python}"
[[ -x "$runtime_python" ]] || { echo 'Python-Laufzeit fehlt; install.sh bzw. setup-training.sh ausführen.' >&2; exit 2; }
if [[ -S /run/ugin-brain/api.sock ]]; then
    exec "$runtime_python" -m ugin desktop --socket /run/ugin-brain/api.sock "$@"
fi
exec "$runtime_python" -m ugin demo "$@"
