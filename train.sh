#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "$0")"
action="${1:-status}"
if [[ $# -gt 0 ]]; then shift; fi
case "$action" in
  init|start|run|pause|resume|stop|status|extend|upgrade|grow|chat|experts|verbund|workflow-status|workflow-tick|architecture-accept) ;;
  help|-h|--help)
    echo 'Aufruf: ./train.sh {init|start|run|pause|resume|stop|status|extend|upgrade|grow|chat|experts|verbund|workflow-status|workflow-tick|architecture-accept} [Optionen]'
    echo 'Workflow-Profil: init --workflow /pfad/profil.json; Anleitung: docs/WORKFLOWS-020.md'
    exit 0 ;;
  *) echo 'Unbekannter Befehl. Hilfe: ./train.sh --help' >&2; exit 2 ;;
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
# Abgeschottet (Entscheidung 16): kein Netz, Schreiben nur in UGINDATA.
jail=("$training_python" -m ugin.jail offline --)
case "$action" in
  workflow-status|workflow-tick)
    exec "${jail[@]}" "$training_python" -m ugin.workflowctl "${action#workflow-}" --home "${UGIN_LEARNING_HOME:-$PWD/UGINDATA/learning}" "$@" ;;
  architecture-accept)  # Besitzerentscheidung, schreibt den neuen Zweig auch außerhalb
    exec "$training_python" -m ugin.architectureflow accept "$@" ;;
esac
[[ "$action" == chat ]] && set -- --state "$UGIN_HOME/state" "$@"  # Registrierung und altes Chatmodell
exec "${jail[@]}" "$training_python" -m ugin.learningplan "$action" --home "${UGIN_LEARNING_HOME:-$PWD/UGINDATA/learning}" "$@"
