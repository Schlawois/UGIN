#!/usr/bin/env bash
# Not-Aus.
#  - Produktiv-Installation (als root, systemd-Dienste vorhanden): Dienste stoppen.
#  - Lokaler Betrieb (start.sh, start-portable.sh, train.sh, web.sh, ...):
#    alle Lern-/Steuerwünsche auf "stop" setzen, damit nichts neu startet, und
#    jeden UGIN-Prozess dieses Benutzers beenden, auch eingefrorene (Drosselung,
#    Wärmepause) und solche in Sandboxes oder systemd-Scopes.
set -uo pipefail
cd -- "$(dirname -- "$0")"
if [[ $(id -u) -eq 0 ]] && systemctl cat ugin-brain.service >/dev/null 2>&1; then
    systemctl stop ugin-brain.service ugin-usd.service ugin-suu.service
    echo 'UGIN, USD und SÜU gestoppt. Kein automatischer Neustart konfiguriert.'
fi
# Auch mit sudo: die Prozesse des Besitzers (Portal, Stick-Gateway, Lernen).
uid="${SUDO_UID:-$(stat -c %u .)}"
[[ $(id -u) -eq 0 ]] || uid=$(id -u)
data="${UGIN_HOME:-$PWD/UGINDATA}"
for request in "$data"/*/request.json; do
    # nofollow: auch als root nie über eine untergeschobene Verknüpfung schreiben
    [[ -f "$request" && ! -L "$request" ]] &&
        printf '{"desired":"stop"}\n' | dd of="$request" oflag=nofollow status=none 2>/dev/null
done
# Jeder Prozess, der ein UGIN-Modul ausführt (python -m ugin..., auch innerhalb
# von bwrap oder systemd-run); UGIN_PROCESS_PATTERN nur für Tests.
pattern="${UGIN_PROCESS_PATTERN:--m ugin([. ]|$)}"
mapfile -t pids < <(pgrep -u "$uid" -f -- "$pattern" | grep -vx "$$")
if [[ ${#pids[@]} -eq 0 ]]; then
    echo 'Keine laufenden UGIN-Prozesse gefunden. Alle Wünsche stehen auf Stopp.'
    exit 0
fi
kill -CONT "${pids[@]}" 2>/dev/null   # eingefrorene Prozesse sonst taub für TERM
kill -TERM "${pids[@]}" 2>/dev/null   # Trainer sichern dabei ihren Stand
for _ in 1 2 3 4 5 6 7 8 9 10; do
    mapfile -t pids < <(pgrep -u "$uid" -f -- "$pattern" | grep -vx "$$")
    [[ ${#pids[@]} -eq 0 ]] && break
    sleep 1
done
if [[ ${#pids[@]} -gt 0 ]]; then
    kill -KILL "${pids[@]}" 2>/dev/null
    sleep 1
    mapfile -t pids < <(pgrep -u "$uid" -f -- "$pattern" | grep -vx "$$")
    if [[ ${#pids[@]} -gt 0 ]]; then
        echo "Not-Aus unvollständig: noch laufend: ${pids[*]}" >&2
        exit 1
    fi
fi
if [[ $(id -u) -ne 0 ]] && systemctl is-active --quiet ugin-brain.service 2>/dev/null; then
    echo 'Not-Aus unvollständig: die Systemdienste laufen noch; mit sudo erneut ausführen.' >&2
    exit 1
fi
echo 'Not-Aus: alle UGIN-Prozesse beendet, alle Wünsche stehen auf Stopp.'
