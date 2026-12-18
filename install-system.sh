#!/usr/bin/env bash
# Wird mitgeliefert, aber nicht automatisch ausgeführt. Ändert Host-Konten/Dienste.
set -euo pipefail
cd -- "$(dirname -- "$0")"
[[ $(id -u) -eq 0 ]] || { echo 'Mit sudo und dem Desktop-Benutzernamen starten.'; exit 1; }
owner=${1:?Aufruf: sudo ./install-system.sh DESKTOP_BENUTZER}
[[ $owner =~ ^[a-z_][a-z0-9_-]*$ ]] || { echo 'Ungültiger Benutzername'; exit 1; }
owner_uid=$(id -u "$owner")
[[ $owner_uid -ne 0 ]] || { echo 'Desktop-Benutzer darf nicht root sein.'; exit 1; }
target=/opt/ugin-onebrain-0.19.0
[[ ! -e $target && ! -e /etc/ugin && ! -e /var/lib/ugin-brain && ! -e /var/lib/ugin-usd ]] || { echo 'Vorhandene Installation wird nicht überschrieben. Erst Upgrade/Recovery planen.'; exit 1; }
for account in ugin-brain ugin-usd ugin-suu; do
    if id "$account" >/dev/null 2>&1; then echo "Konto $account existiert bereits; keine stillschweigende Übernahme."; exit 1; fi
done
/usr/bin/python3 -c 'import numpy; import tkinter' || { echo 'Zuerst sudo apt install python3-numpy python3-tk'; exit 1; }
command -v bwrap >/dev/null || { echo 'Zuerst sudo apt install bubblewrap'; exit 1; }
[[ -d /run/systemd/system ]] || { echo 'Aktives systemd erforderlich.'; exit 1; }
echo 'Erstellt drei Systemkonten, zwei Zugriffsgruppen, /opt/ugin-onebrain-0.19.0, /etc/ugin, Dienstdateien und Datenverzeichnisse.'
echo 'Die Systemintegration wurde in der Entwicklungsumgebung nicht ausgeführt. Dienste werden NICHT automatisch für den Boot aktiviert.'
read -r -p 'Diese Host-Änderungen ausführen? Genau INSTALLIEREN eingeben: ' decision
[[ $decision == INSTALLIEREN ]] || exit 1
for grp in ugin-ipc ugin-ui; do getent group "$grp" >/dev/null || groupadd --system "$grp"; done
for account in ugin-brain ugin-usd ugin-suu; do
    useradd --system --user-group --no-create-home --home-dir /nonexistent --shell /usr/sbin/nologin "$account"
done
usermod -aG ugin-ipc ugin-brain
usermod -aG ugin-ipc ugin-usd
usermod -aG ugin-ui ugin-usd
usermod -aG ugin-ipc ugin-suu
usermod -aG ugin-ui "$owner"
usermod -aG ugin-ipc "$owner"
install -d -o root -g root -m 755 "$target" /etc/ugin
cp -R ugin "$target/ugin"
find "$target" -type d -name __pycache__ -prune -exec rm -r -- {} +
cp -R docs "$target/docs"
cp emergency-stop.sh uninstall-system.sh verify-system.sh admin-entry.py "$target/"
chown -R root:root "$target"
chmod -R go-w "$target"
install -m 644 config/core.json config/policy.json /etc/ugin/
install -d -o ugin-brain -g ugin-brain -m 700 /var/lib/ugin-brain
install -d -o ugin-usd -g ugin-usd -m 700 /var/lib/ugin-usd
install -d -o ugin-suu -g ugin-suu -m 700 /var/lib/ugin-suu
brain_uid=$(id -u ugin-brain)
for unit in systemd/*.service; do
    name=$(basename "$unit")
    sed -e "s/@OWNER_UID@/$owner_uid/g" -e "s/@BRAIN_UID@/$brain_uid/g" "$unit" > "/etc/systemd/system/$name"
    chmod 644 "/etc/systemd/system/$name"
done
PYTHONPATH="$target" /usr/bin/python3 - <<'PY'
from pathlib import Path
from ugin.security import build_manifest
files = list(Path('/opt/ugin-onebrain-0.19.0/ugin').glob('*.py'))
files += list(Path('/opt/ugin-onebrain-0.19.0/ugin/textseed').glob('*'))
files += [Path('/opt/ugin-onebrain-0.19.0/admin-entry.py')]
files += [Path('/etc/ugin/core.json'),Path('/etc/ugin/policy.json')]
files += list(Path('/etc/systemd/system').glob('ugin-*.service'))
build_manifest('/etc/ugin', files)
PY
systemctl daemon-reload
systemd-analyze verify /etc/systemd/system/ugin-{suu,usd,brain}.service
systemctl start ugin-suu.service ugin-usd.service ugin-brain.service
echo 'Dienste gestartet, nicht für den Boot aktiviert. Für GUI-Gruppenrechte einmal ab-/anmelden.'
echo 'Jetzt sudo /opt/ugin-onebrain-0.19.0/verify-system.sh ausführen. Fehlende Schutztests bleiben offen.'
