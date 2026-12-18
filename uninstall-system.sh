#!/usr/bin/env bash
set -euo pipefail
[[ $(id -u) -eq 0 ]] || { echo 'Mit sudo starten.'; exit 1; }
read -r -p 'UGIN-Dienste entfernen, Daten und Konten behalten? ENTFERNEN: ' decision
[[ $decision == ENTFERNEN ]] || exit 1
systemctl stop ugin-brain.service ugin-usd.service ugin-suu.service
systemctl disable ugin-brain.service ugin-usd.service ugin-suu.service || true
rm -f /etc/systemd/system/ugin-brain.service /etc/systemd/system/ugin-usd.service /etc/systemd/system/ugin-suu.service
systemctl daemon-reload
echo 'Dienste entfernt. /opt/ugin-onebrain-0.19.0, /etc/ugin, /var/lib/ugin-* und Dienstkonten bleiben für Sicherung/Prüfung erhalten.'
echo 'Es werden keine persönlichen Daten oder alten UGIN-Versionen gelöscht.'
