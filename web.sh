#!/usr/bin/env bash
# UGIN vom iPad/Handy aus: HTTPS-Portal (Passwort + Authenticator-Code, optional
# E-Mail-Code) und das Gateway für USB-Stick-Worker. Standard: nur Heimnetz.
set -euo pipefail
cd -- "$(dirname -- "$0")"
action="${1:-start}"
if [[ $# -gt 0 ]]; then shift; fi
python="${UGIN_TRAINING_PYTHON:-}"
if [[ -z "$python" && -f .training-python ]]; then
  IFS= read -r python < .training-python
fi
[[ -n "$python" && -x "$python" ]] || { echo 'Zuerst ./setup-training.sh ausführen bzw. UGIN_TRAINING_PYTHON setzen.' >&2; exit 2; }
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
export UGIN_HOME="${UGIN_HOME:-$PWD/UGINDATA}"
host="${UGIN_WEB_HOST:-0.0.0.0}"
case "$action" in
  setup) exec "$python" -m ugin.webportal setup ;;
  email-setup) exec "$python" -m ugin.webportal email-setup ;;
  stick) exec "$python" -m ugin.stickbuilder build "$@" ;;
  fetch-runtimes) exec "$python" -m ugin.stickbuilder fetch-runtimes "$@" ;;
  stick-address) exec "$python" -m ugin.stickbuilder add-address "$@" ;;
  stick-refresh) exec "$python" -m ugin.stickbuilder refresh-app "$@" ;;
  sticks) exec "$python" -m ugin.workergateway status ;;
  revoke) exec "$python" -m ugin.workergateway revoke --name "$@" ;;
  start)
    [[ -f "$UGIN_HOME/web/portal.json" ]] || { echo 'Zuerst ./web.sh setup (Passwort + Authenticator).' >&2; exit 2; }
    # Abgeschottet (Entscheidung 16): Netz ja, Schreiben nur in UGINDATA.
    jail=("$python" -m ugin.jail online --)
    "${jail[@]}" "$python" -m ugin.workergateway serve --host "$host" --port "${UGIN_STICK_PORT:-8444}" &
    gateway=$!
    trap 'kill "$gateway" 2>/dev/null' EXIT INT TERM
    "${jail[@]}" "$python" -m ugin.webportal serve --host "$host" --port "${UGIN_WEB_PORT:-8443}" "$@"
    ;;
  help|-h|--help)
    echo 'Aufruf: ./web.sh {setup|email-setup|start|stick|fetch-runtimes|stick-address|stick-refresh|sticks|revoke NAME}'
    echo 'Anleitung: docs/WEB-UND-STICKS-021.md' ;;
  *) echo 'Unbekannter Befehl. Hilfe: ./web.sh --help' >&2; exit 2 ;;
esac
