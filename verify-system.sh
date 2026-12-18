#!/usr/bin/env bash
set -euo pipefail
[[ $(id -u) -eq 0 ]] || { echo 'Mit sudo starten.'; exit 1; }
export PYTHONPATH=/opt/ugin-onebrain-0.19.0
cd /opt/ugin-onebrain-0.19.0
for unit in ugin-suu ugin-usd ugin-brain; do
    systemctl is-active --quiet "$unit" || { echo "FEHLER: $unit nicht aktiv"; exit 1; }
done
for file in /etc/ugin/core.json /etc/ugin/policy.json /etc/ugin/integrity.json /opt/ugin-onebrain-0.19.0/ugin/security.py; do
    if runuser -u ugin-brain -- test -w "$file"; then echo "FEHLER: OneBrain kann $file schreiben"; exit 1; fi
done
if runuser -u ugin-brain -- test -r /var/lib/ugin-usd/usd/approval.key; then echo 'FEHLER: Secret lesbar'; exit 1; fi
/usr/bin/python3 - <<'PY'
from ugin.common import rpc
import json
report=rpc('/run/ugin-usd/api.sock','health')
print(json.dumps(report,ensure_ascii=False,indent=2))
if not report['integrity'] or not report['os_boundary']: raise SystemExit('Integrität oder OS-Sicherheitsgrenze nicht bestätigt')
print('Dateirechte und laufende Dienste geprüft. Dies ist kein vollständiges Sicherheitszertifikat.')
PY
echo 'Noch separat prüfen: Netzwerkisolation im OneBrain-Prozess, Signalrechte, Sandbox, GUI, thermische Grenzen und Restore.'
