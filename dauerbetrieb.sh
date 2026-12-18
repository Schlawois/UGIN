#!/usr/bin/env bash
# Dauerbetrieb (Entscheidung 15): Lehrplanrunden und Selbstverbesserung im
# Wechsel, ohne Zeitgrenze, nur lokal. Pause und Stopp jederzeit; Not-Aus:
# ./emergency-stop.sh. Kein Autostart (Entscheidung 16).
set -euo pipefail
cd -- "$(dirname -- "$0")"
action="${1:-status}"
if [[ $# -gt 0 ]]; then shift; fi
case "$action" in
  start|run|pause|resume|stop|status) ;;
  help|-h|--help)
    echo 'Aufruf: ./dauerbetrieb.sh {start|run|pause|resume|stop|status}'
    echo 'start: im Hintergrund starten, dazu das Internetlernen (nur Lesen); run: im Vordergrund (Strg+C beendet)'
    echo 'stop beendet auch das Internetlernen; pausieren im Chat: Internetlernen pausieren'
    echo 'status: kurz auf Deutsch; status --voll: alles'
    exit 0 ;;
  *) echo 'Unbekannter Befehl. Hilfe: ./dauerbetrieb.sh --help' >&2; exit 2 ;;
esac
training_python="${UGIN_TRAINING_PYTHON:-}"
if [[ -z "$training_python" && -f .training-python ]]; then
  IFS= read -r training_python < .training-python
fi
if [[ -z "$training_python" || ! -x "$training_python" ]]; then
  echo 'Zuerst ./setup-training.sh --cpu oder --cuda ausführen bzw. UGIN_TRAINING_PYTHON setzen.' >&2
  exit 2
fi
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
export UGIN_HOME="${UGIN_HOME:-$PWD/UGINDATA}"
# Internetlernen (Entscheidung 14/16): nur der feste Wissenserwerb liest im
# Netz (eigene Abschottung mit Netz, Schreiben nur in UGINDATA, Portal-Geheimnisse
# verborgen), getrennt vom Lernen ohne Netz. Er läuft höchstens einmal, übernimmt,
# wenn der des Desktops endet, und endet mit stop oder Not-Aus.
acquirer=("$training_python" -m ugin.acquirer)
case "$action" in
  start)
    mkdir -p -m 700 "$UGIN_HOME/acquirer"
    setsid "${acquirer[@]}" start </dev/null >>"$UGIN_HOME/acquirer/acquirer.log" 2>&1 & ;;
  stop) "$training_python" -m ugin.jail offline -- "${acquirer[@]}" stop >/dev/null ;;
esac
# Abgeschottet (Entscheidung 16): kein Netz, Schreiben nur in UGINDATA.
exec "$training_python" -m ugin.jail offline -- \
  "$training_python" -m ugin.continuous "$action" --home "$UGIN_HOME/continuous" "$@"
