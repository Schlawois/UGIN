# Installation und Bedienung 0.10.0

## Lokaler Start

Archiv `UGIN-OneBrain-0.10.0.zip` entpacken, in den enthaltenen Ordner `UGIN-OneBrain` wechseln:

```bash
bash install.sh
bash start.sh
```

Voraussetzungen: Python ≥3.10, NumPy, Tk und venv. Für Code- und Sicherheitslabore zusätzlich bubblewrap und util-linux/prlimit. Keine GPU-Unterstützung. Ohne funktionierende OS-Sandbox werden Experimente verweigert. Das Skript installiert keine Systempakete.

Die lokale Demo startet drei Prozesse unter derselben UID. Das prüft Funktionen, schützt aber nicht gegen manipulierten Modellcode. Daten liegen unter `UGINDATA/state` im Projektordner (ein vorhandener alter Zustand unter `~/.local/share/ugin-onebrain-v010` wird weiter benutzt, nie verschoben). `bash start.sh --state /ABSOLUTER/NEUER/PFAD` verwendet einen anderen Ordner. Die Oberfläche zeigt Modell- und Sicherheitsstatus getrennt an.

## Getrennte Systemkonten auf Linux Mint

**Die echte Root-/Mint-Systeminstallation wurde hier nicht ausgeführt.** Vor Installation eigene Daten sichern und ARCHITEKTUR/ABNAHME lesen.

```bash
sudo bash install-system.sh "$USER"
```

Das Skript zeigt Änderungen und verlangt `INSTALLIEREN`. Es erzeugt drei Dienstkonten, zwei Gruppen, `/opt/ugin-onebrain-0.10.0`, `/etc/ugin` und `/var/lib/ugin-*`. Bestehende Installationen/Konten werden nicht übernommen. Dienste starten einmal, ohne Boot-Aktivierung. Für neue Gruppenrechte ab-/anmelden; danach verbindet `bash start.sh` mit den Systemdiensten.

```bash
sudo /opt/ugin-onebrain-0.10.0/verify-system.sh
```

Dieser Prüfer ersetzt keine vollständige Zielhardware-Abnahme. Netzwerkisolation, Sandbox, Signale, Wiederherstellung und Temperaturschutz separat auf dem Zielgerät prüfen. UGIN bekommt keine sudo-Rechte. Keine Änderung an Firewall/SSH-Konfiguration.

## Lernen und Aufgabenakte

`Hilfe` zeigt Chatfunktionen. `Modell: Frage` fordert freie, ungeprüfte Modellantworten an; Rechnungen wie `15 × 27 erklären` verwenden ein separat gekennzeichnetes Werkzeug. `Code: Aufgabe` erzeugt einen ungeprüften neuronalen Entwurf mit Syntaxprüfung.

```bash
.venv/bin/python -m ugin train --cycles 3 --epochs 100
.venv/bin/python -m ugin evaluate
bash test.sh
```

`--epochs` bedeutet hier begrenzte Optimizerupdates pro Kandidat. `--from-zero --state /ABSOLUTER/NEUER/PFAD` verwendet Zufallsgewichte. Sensoren sind im normalen Betrieb echt: Warnung 80 °C, Pause 90 °C (seit 26.10.2026 auf Besitzerwunsch, vorher 85 °C), Fortsetzung unter 75 °C. Keine Garantie, dass jeder PC passende Sensoren bereitstellt. Ctrl+C stoppt kontrolliert.

`Curriculum erweitern` ergänzt anspruchsvollere synthetische Aufgaben. `Architektur: Schicht` merkt eine zusätzliche gemeinsame Schicht beim USD vor. Bei der aktivierten Dauerfreigabe ist kein neuer Code nötig. Nur im widerrufenen Einmalmodus muss der separate Administratordialog abgeschlossen und innerhalb von fünf Minuten das Training erneut gestartet werden. `Strukturantrag verwerfen` löscht einen wartenden Antrag und erlaubt wieder normales Gewichtstraining ohne Strukturänderung. Fachvorschläge brauchen echte freigegebene Lehr-/Prüfdaten; ein Name allein erzeugt kein Wissen. `aufgaben.json` im Datenordner dokumentiert tatsächliche Versuche; Bewertungsmaßstäbe und Split beachten.

## Unabhängiger Einmalcodekanal

Ein Antrag ist erst nach expliziter Ja-Entscheidung und separater Codeeingabe erlaubt. Niemals Codes in den UGIN-Chat schreiben. Im Systembetrieb:

```bash
sudo /usr/bin/python3 -I /opt/ugin-onebrain-0.10.0/admin-entry.py admin --system --socket /run/ugin-usd/api.sock
```

Der Dialog zeigt vollständige Parameter und Wirkung. Nein oder fünf Minuten ohne Abschluss lehnen ab; maximal drei Codeversuche. Optional `--window`, falls der Rechner einen Root-Tk-Dialog zulässt. Kein `xhost +` verwenden. Der Terminaldialog bleibt der primäre Weg.

Entwicklungsdemo ohne unabhängige OS-Rechte:

```bash
.venv/bin/python -m ugin admin --socket "$PWD/UGINDATA/state/admin/usd.sock"
```

## Neue Lehrdaten

Eine JSON-Datei enthält `title` und `examples`. Jedes Beispiel benötigt genau `domain`, `question`, `answer`, `family`, `provenance` als Textfelder. Pro Antrag 2–100 Beispiele, Datei maximal 30 KiB. Jedes neue Fach braucht unterschiedliche Familien für Training und Validation. Die Familie soll verwandte Aufgaben gemeinsam halten; nicht absichtlich zur Verbesserung der Prüfergebnisse umetikettieren. Es erfolgt keine automatische Wahrheitsprüfung falscher Lehrantworten.

```bash
sudo /usr/bin/python3 -I /opt/ugin-onebrain-0.10.0/admin-entry.py admin --system --socket /run/ugin-usd/api.sock --dataset /ABSOLUTER/PFAD/lehrdaten.json
```

Nach Freigabe stoppt laufendes Training; beim nächsten Start werden die Daten neu geladen. Ein Fachadapter wird datenbasiert vorgeschlagen und muss den Kandidatentest bestehen. Widerruf: Antrag `dataset.revoke` mit `id` des Datensatzes. Ein Widerruf entfernt keine bereits gelernten Einflüsse aus alten Gewichten; dafür einen passenden vorherigen Stand wiederherstellen oder neu trainieren.

## Codeexperimente und Wartung

Ein Erweiterungskandidat implementiert `def solve(value): ...`. Erlaubte feste Testaufgaben: `addition`, `multiplication`, `sort`, `logic_and`.

```bash
.venv/bin/python -m ugin experiment --socket /run/ugin-brain/api.sock --source /ABSOLUTER/PFAD/kandidat.py --ticket addition --request-output /ABSOLUTER/PFAD/antrag.json
```

Für ein eigenes veränderliches Modul stattdessen `--module domains` und dessen vollständigen Kandidatencode verwenden. Erlaubt sind nur `app`, `chat`, `textbrain`, `textlearning`, `corpus`, `domains`, `curriculum`, `experience`. Der Quellcode muss vom Administrator geprüft werden; bestandene begrenzte Tests beweisen keine Sicherheit.

```bash
sudo /usr/bin/python3 -I /opt/ugin-onebrain-0.10.0/admin-entry.py admin --system --socket /run/ugin-usd/api.sock --request /ABSOLUTER/PFAD/antrag.json
```

Nach bestätigter Code-/Kern-/Policywartung stoppt der Rootworker alle Dienste, sichert Altdatei/Manifest unter `/var/lib/ugin-admin`, schreibt nur die freigegebene Datei und erneuert den Integritätsanker. **Kein automatischer Neustart.** Nach Prüfung:

```bash
sudo systemctl start ugin-suu.service ugin-usd.service ugin-brain.service
sudo /opt/ugin-onebrain-0.10.0/verify-system.sh
```

Kern-/Policyanträge besitzen `action` (`core.update`/`policy.update`) und `params` mit `manifest` und `expected_version`; neue Version muss genau um eins steigen. Sicherheitsmodule sind von Modell-Selbständerung ausgeschlossen. Erweiterungen bleiben auch nach Installation sandboxgebunden. In der Demo wird kein produktiver Rootworker ausgeführt.

## Recherche, Download und Kontakt

`Recherche: Elektromotor` bzw. `Quelle: https://example.org/ | öffentliche Frage` erzeugt über die Besitzeroberfläche einen unabhängigen Rechercheauftrag. CLI-Recherche braucht zusätzlich `--usd-socket` zum zugehörigen USD. Suchbegriffe und IP werden an öffentliche Anbieter übertragen; keine vertraulichen Daten eingeben. Das Modell darf keine beliebigen anderen Ziel-URLs anhängen. Suchseiten können sich ändern oder blockieren; Quellen werden nicht automatisch trainiert.

`Antrag: {"action":"download","params":{"url":"https://www.python.org/"}}` beantragt einen Quarantänedownload. Upload/Kontakt benötigen sichtbare Inhalte und einen vorher in der Policy erlaubten Host. Eine erfolgreiche Freigabe ist kein allgemeines Hackingrecht. Das Sicherheitslabor ist ausschließlich synthetisch und isoliert; keine Gegenangriffe.

## Internetlernen und Wissensbasis (Entscheidung 14)

Gehirn und Training haben kein Netz (Entscheidung 16). Gelesen wird nur im getrennten Wissenserwerb `python -m ugin.acquirer run`: festes Programm, eigene Abschottung mit Netz, nur Lesen (GET), nie Senden; Programmdownloads bleiben beim USD. `./start.sh` startet ihn mit der Oberfläche und beendet ihn mit ihr, `./dauerbetrieb.sh start` startet ihn im Hintergrund (läuft schon der des Desktops, übernimmt er, sobald dieser endet; Portal-Zugangsdaten sind für ihn unsichtbar), `./dauerbetrieb.sh stop` und `./emergency-stop.sh` beenden ihn. Er läuft höchstens einmal; Pausen, Stopp und das Löschen oder Pausieren eines Lernwunschs wirken nach dem laufenden Seitenabruf; Protokoll: `UGINDATA/acquirer/acquirer.log`. Das Gehirn trägt Wünsche, Quellen und Löschungen nur in die gemeinsame Wissensbasis `UGINDATA/knowledge/facts.sqlite` ein; der Wissenserwerb holt sie dort ab.

Die Befehle gelten im Desktop-Chat und im Webportal gleich. Jeder Eintrag hat eine feste Kennung (W Lernwunsch, Q Listenquelle, F Fakt, S Sichtweise, D Dokument):

- `Lerne: Psychologie | Kognition` legt einen Lernwunsch an (dein Auftrag, ohne Mengenlimit) und merkt das Thema im Lehrplan vor, damit Voraussetzungen wie Statistik eingeschoben werden. Antwort z. B. „Lernwunsch W1 angelegt: Psychologie (Schwerpunkt: Kognition).“ Ein pausierter Wunsch läuft mit demselben Befehl wieder.
- `Lernwünsche` · `Lernwunsch pausieren: W1` · `Lernwunsch löschen: W1`. Ein gelöschtes Thema wählt UGIN auch nicht selbst erneut.
- `Listenquelle hinzufügen: https://www.uni-heidelberg.de | Universität Heidelberg | Universität | Psychologie, Medizin` (Art: Universität, Institut, Fachgesellschaft, Behörde, Sonstige) · `Quellenliste` · `Listenquelle entfernen: Q2`.
- `Gelerntes` bzw. `Gelerntes: Psychologie` zeigt Fakten mit allen Belegen und Sichtweisen. Ein Fakt gilt erst als bestätigt, wenn mindestens zwei unabhängige Listenquellen übereinstimmen: „F1 · Laut Universität A und Universität B (Listenquellen): …“. Andere Seiten liefern nur „Quelle X vertritt: …“, nie eine Tatsache.
- `Gelerntes löschen: F1` · `Sichtweise löschen: S1` · `Dokument löschen: D2`. Gelöschtes wird nicht erneut gelernt; bereits trainierte Gewichte werden dadurch nicht rückgängig gemacht.
- `Widersprüche` zeigt offene Widersprüche („ungeklärt“); sie werden weder als Fakt genannt noch trainiert.
- `Internetlernen` (Zustand, heute gelesene Seiten, Tageslimit) · `Internetlernen pausieren` · `Internetlernen fortsetzen` · `Tageslimit: 200`. Das Tageslimit gilt nur für selbst gewählte Themen; diese stammen ausschließlich aus dem festen Themenverzeichnis (Voraussetzungen deiner Wünsche), nie aus freiem Modelltext.

Freie Antworten nennen passende Einträge der Wissensbasis vor der Modellausgabe und getrennt von ihr. Bestätigte Fakten fließen ab der nächsten Lehrplanrunde in die Trainingsdaten; welche, steht in `knowledge.json` der Runde.

## Stoppen und Wiederherstellen

```bash
sudo /opt/ugin-onebrain-0.10.0/emergency-stop.sh
```

Die Dienste respektieren Stopps und starten nicht eigenmächtig neu. Demo: in UGIN unter „Mehr“ auf „UGIN beenden“ drücken oder Strg+C im Terminal; nur die Seite zu schließen reicht nicht. Vor Sicherung alle Dienste stoppen und Daten, Konfiguration und passenden Code gemeinsam sichern. Schlüssel und Freigabejournal gehören nur in geschützte Administratorbackups. Geordneter App-Abschluss sichert das Gedächtnis; atomare Checkpoints behalten den Vorgänger.

Bei beschädigtem Checkpoint wird pausiert. Wiederherstellung nur aus geprüftem vollständigem Backup bei gestoppten Diensten. Freigabejournale nicht unbedacht zurückrollen: alte offene Anträge verwerfen, Sitzungen/Schlüssel rotieren. Ein universelles automatisches Recoverywerkzeug ist nicht implementiert. Rootwartungsbackups ermöglichen manuelle Rücknahme mit erneutem Integritätsanker, keine unkontrollierte automatische Wiederholung.

Deinstallation: `sudo /opt/ugin-onebrain-0.10.0/uninstall-system.sh`. Nach Bestätigung werden Dienste entfernt, Daten/Code/Konten zur Sicherung behalten. Endgültige Löschung bleibt dem Eigentümer möglich.

## Dauerhafte Strukturfreigabe · 0.10.0

Die mitgelieferte Standardpolicy aktiviert entsprechend deinem Auftrag `allow_autonomous_structure=true`. Ein neuer Zustand unter `UGINDATA/state` verwendet diese Einstellung. Vorhandene Installationen/Konfigurationen werden nicht heimlich umgestellt; das Systeminstallationsskript verweigert weiterhin das Überschreiben einer alten Installation.

Damit braucht `Architektur: Schicht`, `Architektur: Adapter | Fachname` oder `Fach ändern: ...` keinen neuen Einmalcode. Nach Vormerkung Training starten. Neue freigegebene Fachdaten und Plateaus können auch automatisch Kandidaten vorschlagen und testen. `Architektur: Schicht entfernen` prüft das Entfernen der letzten zusätzlichen Schicht. Ein Adapter wird mit `Fach ändern: {"operation":"remove","names":["Fachname"],"target":null}` als Löschkandidat vorgemerkt. Mindestens eine gemeinsame Schicht bleibt erhalten. Nur Modellteile werden entfernt, keine beliebigen Hostdateien.

Zum Widerruf eine Policywartung wie oben beschrieben mit `allow_autonomous_structure=false`, unverändertem Schema und um eins erhöhter Version durchführen. Danach Dienste nach Prüfung neu starten. Im Einmalmodus bleibt der bisherige USD-Dialog mit konkreter Freigabe erhalten. Das Verwerfen eines einzelnen Strukturantrags hebt die globale Dauerfreigabe nicht auf.

In der lokalen Demo ist die Policy nicht gegen Prozesse derselben UID geschützt. Eine unabhängige Sicherheitsgrenze erfordert weiterhin die getrennte Systeminstallation. Die dauerhafte Strukturfreigabe erteilt keine Berechtigung zur Änderung von Kern/SÜU/USD/Selbstschutz, beliebigen Dateien, produktivem Quellcode oder ausgehenden Übertragungen.

## Nutzeraufgaben und Lehrantworten · 0.4

`Übungsaufgabe: Frage` speichert eine Aufgabe und nennt ihre Kennung. `Modell: Frage` und normale ungeprüfte Modellantworten legen innerhalb des Aktenbudgets ebenfalls Aufgaben mit ihren tatsächlichen Antworten an. Rechenwerkzeugantworten werden nicht als neuronale Erfolge verbucht.

`Lernakte` zeigt die letzten priorisierten Aufgaben, `Lernakte prüfen` prüft bis zu vier bekannte Aufgaben mit dem aktuellen Modell. Die Ergebnisse stehen anschließend lokal in `lernakte.json`. Es handelt sich um Übungen, deren Antworten später auch trainiert werden können; sie sind keine unbekannte Abschlussprüfung.

Bei einer unbekannten Frage: `Lehrantwort: KENNUNG | richtige Antwort`. Das ist zuerst ein Vorschlag. `Lehrdaten beantragen` erzeugt einen vollständigen USD-Antrag aus Aufgaben mit Referenz oder Lehrvorschlag. Mindestens zwei Beispiele, höchstens 100, maximal 24 kB und getrennte Trainings-/Validierungsfamilien pro beteiligtem Fach sind nötig. Bei zu wenig geeigneten Familien weitere unterschiedliche Aufgaben ergänzen. Erfundene oder paraphrasierte Varianten dürfen nicht absichtlich verschiedene Familien erhalten, um Prüfungen zu erleichtern.

Im unabhängigen USD-Dialog den vollständigen Antrag einschließlich Antworten prüfen und freigeben. Danach Training neu starten; die App lädt die aktiven Datensätze. Neue Daten erlauben Lernen, beweisen aber noch keine Verbesserung. Falsche Lehrantworten können trotz technischer Freigabe schaden; der Administrator muss ihre Richtigkeit prüfen.

`Aufgabe archivieren: KENNUNG` nimmt sie aus der aktiven Prüfung, ohne die Historie zu löschen. Dieselbe Frage erneut als Übungsaufgabe anlegen reaktiviert sie. `Gedächtnis: Suchbegriff` zeigt passende gespeicherte Notizen samt Quelle und Status. Die Suche erklärt ungeprüfte Inhalte nicht zur Wahrheit.

Der Standardordner ist jetzt `UGINDATA/state`; ein vorhandener Zustand unter `~/.local/share/ugin-onebrain-v010` wird weiter benutzt. Ältere Zustände werden nicht überschrieben. Für bewusste Übernahme eines alten Zustands vorher vollständig sichern und den Pfad ausdrücklich mit `--state` angeben. Neue Aufgaben-/Versuchstabellen werden additiv angelegt; ein automatisches Upgrade einer alten Rootinstallation ist weiterhin nicht enthalten.

Ein kopierbarer Startbefehl, nachdem das ZIP in Downloads gespeichert wurde:

```bash
bash <<'UGIN_START'
set -euo pipefail
archive="$HOME/Downloads/UGIN-OneBrain-0.10.0.zip"
destination="$HOME/UGIN-OneBrain-$(date +%Y%m%d-%H%M%S)"
test -f "$archive"
test ! -e "$destination"
mkdir "$destination"
unzip -q "$archive" -d "$destination"
cd "$destination/UGIN-OneBrain"
bash install.sh
bash start.sh
UGIN_START
```
