#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "$0")"
mode="${1:---cpu}"
if [[ "$mode" == "--reuse" ]]; then
  [[ $# == 2 && -x "$2" ]] || { echo 'Aufruf: ./setup-training.sh --reuse /absoluter/pfad/zu/python' >&2; exit 2; }
  # Keep the venv interpreter path: resolving its Python symlink would select
  # the system interpreter and lose the environment's installed packages.
  training_python="$(cd -- "$(dirname -- "$2")" && pwd -P)/$(basename -- "$2")"
elif [[ "$mode" == "--cpu" || "$mode" == "--cuda" ]]; then
  if [[ -e .venv-training && ! -f .venv-training/pyvenv.cfg ]]; then
    echo '.venv-training ist kein erkanntes Python-Environment; vorhandene Daten bleiben erhalten.' >&2
    exit 2
  fi
  python3 -m venv .venv-training
  training_python="$PWD/.venv-training/bin/python"
  "$training_python" -m pip install 'numpy==1.26.4'
  if [[ "$mode" == "--cuda" ]]; then
    "$training_python" -m pip install 'torch==2.6.0' --index-url https://download.pytorch.org/whl/cu124
  else
    "$training_python" -m pip install 'torch==2.6.0' --index-url https://download.pytorch.org/whl/cpu
  fi
else
  echo 'Aufruf: ./setup-training.sh [--cpu | --cuda | --reuse /pfad/zu/python]' >&2
  exit 2
fi
"$training_python" -c 'import torch,numpy; print("Trainingsumgebung:",torch.__version__,"NumPy:",numpy.__version__)'
printf '%s\n' "$training_python" > .training-python
chmod 600 .training-python
echo 'Umgebung eingerichtet. Noch kein Training gestartet. Weiter: ./train.sh init'
