#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "$0")"
if [[ ! -d .venv ]]; then
    python3 -m venv --system-site-packages .venv
fi
if ! .venv/bin/python -c 'import numpy; import tkinter' >/dev/null 2>&1; then
    echo 'Benötigt: python3-venv, python3-tk und NumPy. Unter Mint: sudo apt install python3-venv python3-tk python3-numpy'
    exit 1
fi
.venv/bin/python -c 'import ugin; from ugin.brain import Brain; print("UGIN", ugin.__version__, "· lokale Laufzeit bereit")'
echo 'Lokale Installation fertig. ./start.sh startet die ausdrücklich ungeschützte Entwicklungsdemo.'
echo 'Getrennte Dienstkonten und Sicherheitsgrenzen: docs/INSTALLATION.md und install-system.sh.'
