# Abschottung im lokalen Betrieb (Entscheidung 16)

UGIN darf deine Dateien und das Internet lesen. Schreiben darf es nur in seinen Datenordner `UGINDATA`. Hochladen und Freigaben laufen nur über den USD-Dialog auf deinem Desktop. Das ist technisch erzwungen; es reicht nicht, dass der Code korrekt ist.

## Wer läuft wo

| Prozess | Abschottung | Netz | Schreiben |
|---|---|---|---|
| Gehirn (Demo, `start.sh` / `start-portable.sh`) | Käfig `offline` | nein | nur `UGINDATA` |
| Lernen: `train.sh`, `dauerbetrieb.sh`, vom Desktop oder Portal gestartete Lernläufe | Käfig `offline` | nein | nur `UGINDATA` |
| Portal und Stick-Gateway (`web.sh start`) | Käfig `online` | ja | nur `UGINDATA` |
| Rechenjobs (Training, Prüfung, Export, Workflows) | zusätzlich Sandbox pro Job | nein | nur der eigene Ordner |
| Von UGIN erzeugter Code (Experimente, Forschungsvorschläge) | strengste Sandbox, Systemaufruf-Filter | nein | nur temporär |
| USD, SÜU, Desktop | ohne Käfig: das sind die Schutzdienste selbst und deine Oberfläche | | |

Den Käfig baut `ugin/jail.py` mit bubblewrap. Das Rechnersystem ist darin schreibgeschützt. `/tmp` und `/dev/shm` sind privat. Der Laufzeitordner deiner Sitzung ist unsichtbar: D-Bus, der systemd-Benutzerdienst und Wayland. Damit kann UGIN keine Dienste, Autostart- oder Cron-Einträge anlegen. Ebenfalls unsichtbar sind der USD-Zustand mit den Schlüsseln, der Freigabe-Socket und für `offline` auch die Portal-Geheimnisse. Fehlt bubblewrap, startet nichts.

## Freigaben

- Der USD hört auf `UGINDATA/state/admin/usd.sock` (Ordner 0700). Diesen Socket benutzt nur dein Desktop-Dialog oder die Admin-Konsole: `.venv/bin/python -m ugin admin --socket "$PWD/UGINDATA/state/admin/usd.sock"`.
- Alle abgeschotteten Prozesse erreichen den USD nur über das Tor `UGINDATA/state/usd.sock`. Es leitet Anträge weiter. Es verweigert jeden Freigabeschritt (`admin.*`) und Recherche-Aufträge, die nur du anlegen darfst.

## Sticks

- Hochgeladene Checkpoints öffnet das Gateway nur in einem abgeschotteten Kindprozess.
- Ein Auftrag gehört fest zu seinem Lauf. Ergebnisse werden kopiert, ohne Verknüpfungen zu folgen.
- Der Klartext-Schlüssel eines Sticks steht nur noch auf dem Stick, auf dem PC liegt nur sein Hash.
- Auf fremden Linux-PCs trainiert der Stick in einer Sandbox. Ist bubblewrap dort installiert, aber gesperrt, rechnet er nicht und sagt das.
- Die Laufzeit-Archive haben feste SHA-256-Prüfsummen.
- Das Portal nimmt nur Geräte aus dem Heimnetz an, keine Tailscale-Geräte. Das Stick-Gateway bleibt für Sticks erreichbar.

## Not-Aus

`./emergency-stop.sh` (auch mit `sudo`):
- setzt alle Wünsche auf Stopp, auch die Stick-Warteschlange (`UGINDATA/sticks/request.json`);
- beendet jeden UGIN-Prozess, auch eingefrorene;
- prüft danach nach und meldet Übriggebliebenes als Fehler.

Erst ein neuer Selbstverbesserungs-Zyklus gibt Sticks wieder Arbeit.

## Bekannte Restpunkte

- **Geschützte Dateien:** Der USD löst Hostnamen schon vor der Freigabe auf, und `/tmp` hat beim Chat-Experiment keine Größengrenze. Beides steckt in `security.py` bzw. `tools.py`. Diese Dateien sind geschützt und bleiben ohne Besitzerentscheidung unverändert.
- **Prüfdaten auf Sticks:** Stick-Aufträge enthalten auch die zurückgehaltenen Prüfdaten. Die endgültige Annahme schützt das nicht auf, denn Bestätigungsläufe trainieren immer lokal.
- **Strg+C und Not-Aus beenden zuerst die Käfig-Hülle:** Lernen verliert dabei den Stand seit dem letzten Checkpoint, höchstens etwa 5 Minuten.
- **Speichergrenze im Käfig:** Die systemd-Speichergrenze pro Job fehlt dort. Es gilt nur die eigene Speicherüberwachung von UGIN.
- **/run im Offline-Käfig:** Lokale Dienste unter `/run` (z. B. die Namensauflösung) sind im Offline-Käfig noch erreichbar; das Netz selbst nicht.
