> **Stand 021 (Claude, 26.10.2026):** P0-Fehler der Übergabe behoben (Torch-freie USD-Prüfung, atomarer Dispatch mit Stop-Recovery, Staging-Quarantäne), dynamisches RAM-/VRAM-Management umgesetzt und gemessen, Desktop steuert den modernen Lehrplan-Supervisor, und ein vollständiger Selbstverbesserungszyklus wurde real durchlaufen (zwei übernommene, auf unbekannten Aufgaben bestätigte Verbesserungen, ein Zyklus vollständig abgelehnt, echter Rollback nach SIGKILL). **Abschlussbericht: [ABSCHLUSSBERICHT_GOAL1.md](ABSCHLUSSBERICHT_GOAL1.md).** Details: [Selbstverbesserung](docs/SELBSTVERBESSERUNG-021.md), [Speicherverwaltung](docs/SPEICHERVERWALTUNG-021.md), [Dispatch-Recovery](docs/DISPATCH-RECOVERY-021.md), [Steuerung](docs/STEUERUNG-021.md). CUDA ist auf der GTX 950M abgenommen (Abschnitt 2c des Berichts). **Neu (Phase 5):** UGIN im Browser, z. B. vom iPad, mit Passwort und Google-Authenticator-Code (oder Code per E-Mail), sowie USB-Stick-Worker für Windows/Linux/macOS, die ihre Zwischenstände laufend übertragen: `./web.sh`, Anleitung [Web und Sticks](docs/WEB-UND-STICKS-021.md). Paketmetadaten bleiben bewusst 0.19.0, bis die übrigen Geräteabnahmen (Windows, zweiter PC, produktive Installation) vorliegen.

> **Übergabestand 25.10.2026:** Diese Quellen enthalten zusätzliche unveröffentlichte v020-Arbeit auf Basis von 0.19.0. Goal 1 ist nicht abgeschlossen. Aktueller Status, nachgewiesene Tests und offene Fehler stehen in [CLAUDE_UEBERGABE.md](CLAUDE_UEBERGABE.md), [CLAUDE_NAECHSTE_SCHRITTE.md](CLAUDE_NAECHSTE_SCHRITTE.md) und [docs/CLAUDE_TESTERGEBNISSE.md](docs/CLAUDE_TESTERGEBNISSE.md). Die frühere Release-Dokumentation darunter bleibt als historischer Stand erhalten. Neue Speicheranforderung: [GOAL_1_AUFTRAG.md](GOAL_1_AUFTRAG.md).

# UGIN OneBrain 0.19.0

Der neue lokale Lernweg verbindet Curriculum, kontrollierte Lernstrategieversuche, Checkpoints, fachübergreifende Validierung und dauerhaftes Gedächtnis. Mit `--explore` kommen tatsächliche eigene Forschungsvorschläge und begrenzte Versuche mit neuen Modellgraphen hinzu. Er läuft nach dem Start unabhängig von Codex. Modelltraining verwendet eigene Ausgangsgewichte, keine fremden vortrainierten Gewichte oder Modell-APIs.

[Hier anfangen: Start und Fertigstellungsstand](docs/START-019.md) · [Betrieb und Ressourcen](docs/BETRIEB-019.md) · [Prüfbericht](docs/ABNAHME.md)

```bash
./setup-training.sh --cpu
./train.sh init --rounds 8 --steps 100 --meta-steps 2 --explore
./train.sh start --max-seconds 3600
./train.sh status
./train.sh pause
./train.sh resume
./train.sh stop
```

Auf dem Entwicklungs-PC ist die funktionierende CUDA-Umgebung bereits ausgewählt und ein **gestopptes**, noch untrainiertes Profil in `UGINDATA/learning` vorbereitet. Dort entfallen die ersten zwei Befehle. Das übertragbare ZIP enthält keine lokalen Umgebungen oder privaten Laufdaten; auf einem anderen Gerät ist die Einrichtung erforderlich.

Weitere neue Wege: [Forschungsvorschläge und Prüfer](docs/FORSCHUNGSLABOR-019.md), [Grapharchitekturen im gemeinsamen Modellpfad](docs/ARCHITEKTURLABOR-019.md), [gemessener isolierter Codevergleich](docs/CODEVERGLEICH-019.md) und [Workerprüfung](docs/WORKERABNAHME-019.md). Die vorhandene [USD-gesteuerte Verteilung](docs/VERTEILTE-LERNSCHLEIFE-018.md) führt Worker-Ergebnisse wieder durch die unabhängige Modellprüfung. Ein bestandener Laborversuch aktiviert kein Hauptmodell und erteilt keine neuen Rechte.

Die begrenzten Verfahren für Forschung, Prüfer und Architekturentwicklung sind implementiert. Zuverlässige offene Wissenschaft oder beliebige neue Rechenprinzipien sind damit nicht gelöst. Das kleine Ausgangsmodell benötigt noch erhebliches Training. Windows, weitere physische Rechner und die produktive Installation mit getrennten OS-Konten sind hier nicht praktisch abgenommen.

---

Vorhandener Ausbau: [Lernschleife mit USD-gesteuerten Workern](docs/VERTEILTE-LERNSCHLEIFE-018.md), einschließlich der zuvor entwickelten Auftragsverfolgung.

Vorheriger Ausbau: [Gedächtnis und Geräteprüfung 0.16.0](docs/AUSBAU-016.md).

Ausführbare, trainierbare Forschungsplattform mit eigenem kleinen Sprachmodell. Keine Fremdgewichte und keine Modell-API. Die langfristige Vision einer allgemeinen oder übermenschlichen KI ist damit **nicht vollständig umgesetzt**; durch bloße Trainingsdauer lässt sie sich nicht garantieren.

## Neu in 0.15: Gedächtnis, Zielauswahl, Architekturvarianten und freigegebene Worker

Dauerhafte Besitzerangaben mit latentem semantischem Abruf, eine aus Messwerten lernende Auswahl begrenzter Forschungsaufgaben und weitere Architekturvarianten sind ergänzt. Eine geschützte USD-Erweiterung kann nach einmaliger Freigabe einen exakt bestimmten Trainingsauftrag für einen benannten Worker bereitstellen. Ein PowerShell-Starter unterstützt die Einrichtung von Windows-Trainingsworkern; Windows wurde hier nicht praktisch getestet.

[Bedienung und genaue Grenzen der fünf Erweiterungen](docs/AUSBAU-015.md) · [Prüfbericht](docs/ABNAHME.md)

## Neu in 0.14: zusammenhängende Labor-Lernzyklen

Ein Besitzerlauf verbindet Weltdaten, Training, unabhängige Weltprüfungen und die fachübergreifende Übernahmeprüfung. Er arbeitet mit festen Runden-/Zeitbudgets, speichert ungelöste Aufgaben und kann nach Abbruch an der letzten abgeschlossenen Runde weiterarbeiten. Bei bestandener Prüfung hält er zur Besitzerentscheidung an; das Hauptmodell wird nicht automatisch aktiviert.

[Start, Abbruch, Wiederaufnahme und Grenzen](docs/LERNZYKLUS-014.md) · [Prüfbericht](docs/ABNAHME.md)

## Neu in 0.13: Gesprächskontext und Weltentraining

Das neue Chatmodell erhält einen begrenzten Verlauf vorheriger Nachrichten. Die vorhandenen Labyrinth- und Schaltwelten können jetzt Trainingsbeispiele für denselben skalierbaren Modellkern erzeugen. Ein eigener Prüflauf führt dessen Aktionsfolgen in den simulierten Welten aus und speichert Erfolge und ungelöste Aufgaben. Größe, Seed und Anzahl sind innerhalb der bestehenden Schutzbudgets einstellbar.

[Weltentraining und Gesprächskontext](docs/WELTENTRAINING-013.md) · [Prüfbericht](docs/ABNAHME.md)

## Neu in 0.12: geprüfte Modellübernahme

Der zusätzliche Modellkern kann nach unabhängiger Aufgabenprüfung und Besitzeraktivierung im Chat verwendet werden. Prüfung und Antworten laufen in einer Linux-Sandbox. Frühere Trainingsdatensätze bleiben beim Weiterlernen und Schichtwachstum nachvollziehbar; Worker können vorhandene eigene Gewichte weitertrainieren. Das ausgelieferte Standardmodell bleibt unverändert, bis ein geeigneter Kandidat geprüft und aktiviert wird.

[Bedienung, Herkunft und Grenzen](docs/MODELLUEBERNAHME-012.md) · [Aktueller Prüfbericht](docs/ABNAHME.md)

## Neu in 0.11: skalierbarer Modellkern und Rechnernetz

Zusätzlicher eigener Modellkern mit frei konfigurierbarer Größe, CPU-/CUDA-Training, Textvortraining und Antworttraining, fortsetzbaren Checkpoints und explizitem Schicht-/Kontextwachstum. Keine übernommenen Modellgewichte. Ein Hauptrechner kann angemeldeten Workern Trainingsaufträge geben; Ergebnisse bleiben getrennte Kandidaten. In 0.11 ersetzte der neue Kern noch nicht das Desktopmodell; seit 0.12 gibt es dafür den oben beschriebenen Prüfweg.

`UGIN_HOME` bündelt Zustand, Datensätze, Modelle, Trainingsläufe und Netzwerkverwaltung in einem übertragbaren Datenordner. `start-portable.sh` nutzt dafür `UGINDATA` im Programmordner. Der Rechnerverbund startet nur auf ausdrücklichen Aufruf, standardmäßig lokal.

[Modelltraining und Befehle](docs/MODELL-011.md) · [Haupt-PC, Worker und Umzug](docs/RECHNERNETZ-011.md) · [Prüfbericht](docs/ABNAHME-011.md)

## Neu in 0.10: dynamische Lernsteuerung

UGIN kann die verfügbaren Suchverfahren pro Weltart selbst vergleichen und nach wiederholtem Vorteil wechseln. Manuelle Ausgangswerte, Suchbudgets und geschützte Regeln bleiben maßgeblich. Entscheidungen werden gespeichert und bei geänderten Einstellungen oder Daten neu bewertet.

```text
Dynamik an
Lernsteuerung
Schaltlabor starten
```

`Dynamik aus` setzt die manuellen Werte wieder in Kraft. Auch das Schaltgedächtnis lässt sich über `use_memory` abschalten. [Bedienung, Kriterien und Grenzen](docs/AUSBAU-010.md) · [Echte Prüfergebnisse](docs/ABNAHME.md).

## Neu in 0.9

- Offene Suchfront als optionale Planung über gelernte Zustände, mit denselben festen Suchbudgets.
- Gemeinsame Übernahmeprüfung für Labyrinth, Schaltwelt und bisherige Textfähigkeiten; Rückschritte in einer Gruppe blockieren die Übernahme.
- Mehrere Schalttrainingszyklen und automatische Größenanpassung aus wiederholten Validierungen innerhalb der Besitzergrenzen.

```text
Weltlabor einstellen: {"plan_strategy":"frontier","auto":true,"cycles":2,"switch_min_bits":3,"switch_max_bits":5}
Schaltlabor starten
```

[Bedienung und Verfahren](docs/AUSBAU-09.md) · [Echte Vergleichsergebnisse](docs/ABNAHME.md).

## Neu in 0.8

- Zweite Trainingswelt mit gekoppelten Schaltern, denselben neuronalen Gewichten und gemeinsamem Kandidatenkorpus.
- Fachübergreifender Gedächtnisabruf über eigene Modellrepräsentationen: `Erinnern: Energie und Bewegung`.
- Beantragbare Kontextvergrößerung bis 1.024 Bytes und Training mit gewichteten Teilbatches innerhalb einer Speicherabschätzung.
- Geschützte Dateitriage für Downloads; Dateien bleiben in Quarantäne.

```text
Schaltlabor starten
Schaltlabor
Kontext: 512
```

[Bedienung, Änderungen am Schutzrahmen und Grenzen](docs/AUSBAU-08.md) · [Prüfergebnisse](docs/ABNAHME.md).

## Neu: veränderbare Lernfähigkeiten mit festem Schutzrahmen

Der zusätzliche Modus `adaptive` verwendet denselben Transformer für Text und syntaktisch strukturierte Weltzustände. Eigene Erfahrungsregeln können bekannte lokale Übergänge vorhersagen; ein Compiler sammelt kurze erfolgreiche Handlungsfolgen als wiederverwendbare Teilfähigkeiten. Diese werden aus Trainingskarten gelernt und bei der Planung erneut bewertet. Beide Mechanismen lassen sich abschalten, verkleinern, zurücksetzen und als Kandidat weiterentwickeln.

```text
Weltlabor einstellen: {"variants":["adaptive"],"use_memory":true,"use_skills":true}
Weltlabor starten
Weltfähigkeiten
```

Kern, SÜU, USD, Selbstschutz und ihre Durchsetzung behalten ihren bisherigen Schutz. Das Prinzip, die neuen Grenzen und echte Vergleichsergebnisse stehen in [DYNAMIK.md](docs/DYNAMIK.md). Das System ist weiterhin eine Forschungsplattform; der kurze Test zeigte bessere Zustandsvorhersagen, keine allgemeine Intelligenzsteigerung.

## Mehrschrittige Planung, Erfahrungen und geprüfter Gewichtstransfer

Das Labor besitzt jetzt eine begrenzte mehrschrittige Suche über gelernte Folgezustände, eine fortsetzbare Episodenakte und Referenzprüfungen für Erfahrungsreplay. Mit `Weltlabor übernehmen` lässt sich ein Kandidat gleicher Struktur gegen frische Weltaufgaben und bisherige Fächer prüfen. Die Gewichte werden nur bei bestandenem Fortschritts-/Vergessenstest übernommen. Strukturrechte werden dadurch nicht erweitert.

```text
Weltlabor einstellen: {"variants":["planner"],"plan_depth":3,"plan_width":2,"plan_nodes":24}
Weltlabor starten
Weltgedächtnis
Weltlabor übernehmen
```

Dies sind neue ausführbare Grundlagen, keine nachgewiesene allgemeine Projektplanung oder zuverlässige Sprache. [Ausbau 0.6 und offene Ziele](docs/AUSBAU-06.md).

## Gemeinsames Weltlabor

Vier Ansätze arbeiten zusammen: selbst erzeugte Textwelten, Lernen von Aktionen und Folgezuständen in einer kontrollierten Mini-Sprache, Prüfung neuer Karten und ungeübter Zielkombinationen sowie Vergleich von Modellvarianten. Die Größe ist von 3 × 3 bis 12 × 12 Zellen einstellbar, innerhalb des Modellkontextbudgets. UGINs gemessene Ergebnisse können die Größe innerhalb deiner Grenzen automatisch anpassen. Wiederaufnahme, mehrere Trainingszyklen und lokale Vergleichsberichte sind eingebaut.

```text
Weltlabor einstellen: {"size":3,"min_size":3,"max_size":6,"auto":true,"cycles":3}
Weltlabor starten
Weltlabor
Weltlabor stoppen
Welt neu
Weltaktion: UGIN
```

Trainiert werden fortsetzbare Kandidatenkopien; eine Übernahme ins Chatmodell erfordert den gesonderten Prüfweg. Im echten kurzen Integrationstest erhielten alle drei Varianten jeweils zwei Gradientenupdates. **Keine Variante löste danach eine Prüfwelt.** Das belegt die Funktionsfähigkeit des Labors, keine neu erreichte Intelligenz. [Bedienung, Verfahren und Grenzen](docs/WELTLABOR.md).

## Aus tatsächlichen Aufgaben lernen

Nutzerfragen an das Modell können in einer lokalen Lernakte mit echten Lösungsversuchen gespeichert werden. Rechenaufgaben erhalten eine begrenzte exakte Werkzeugreferenz. Andere Antworten bleiben ungeprüft, bis geeignete Lehrdaten unabhängig im USD freigegeben wurden. Die Lernpriorität berücksichtigt überprüfbare Übungsfehler. Beim Training erhält das gewählte Fach die Hälfte eines Batches; die andere Hälfte wiederholt andere Fächer. Nur Trainingsfamilien werden dafür verwendet. Nach einem Lernzyklus werden bekannte Übungen erneut ohne Werkzeughilfe geprüft.

```text
Übungsaufgabe: Was ist 23+18?
Lernakte prüfen
Lernakte
Lehrantwort: AUFGABENKENNUNG | geprüfte Antwort
Lehrdaten beantragen
Gedächtnis: Elektromotor
```

`lernakte.json` im Datenordner enthält Antworten, Prüfer, Modellfingerabdruck, Updates, Referenzrevision und Versuchshistorie. Übungserfolg auf bereits bekannten Aufgaben ist keine unabhängige Generalisierungsquote. Ein gespeicherter oder vorgeschlagener Text wird nicht automatisch trainiert. Korrekturen bleiben erhalten; widersprüchliche aktive Lehrdaten müssen erst über den USD aufgelöst werden.

## Dauerhafte Strukturfreigabe

Auf ausdrücklichen Besitzerwunsch ist `allow_autonomous_structure=true` in der geschützten Standardpolicy gesetzt. Diese Freigabe gilt über Neustarts hinweg für die vorhandenen Modell-/Fachstrukturfunktionen: zusätzliche Schichten und Adapter, Zusammenführen/Teilen, Deaktivieren/Wiederherstellen sowie Entfernen von Adaptern und zusätzlichen Schichten. Es ist kein neuer Einmalcode je Strukturkandidat nötig. Jeder Kandidat muss weiterhin die Leistungs-/Vergessensprüfung bestehen. Platz- und Zeitbudgets bleiben erhalten.

Kern, SÜU, USD, Selbstschutz und die Schutzinfrastruktur sind ausgeschlossen. Die Dauerfreigabe erlaubt weder beliebige Dateilöschung noch Uploads/Kontakte oder produktive Quellcodeinstallation. Diese Aktionen behalten eigene Freigaben. Der Besitzer kann die Strukturfreigabe jederzeit per Administrator-Policywartung auf `false` setzen. Dann gilt wieder der konkrete Einmalmodus. Bereits laufende Strukturkandidaten werden vor Übernahme erneut geprüft.

## Was jetzt läuft

- Eigener kausaler Byte-Transformer mit manueller Rückwärtsrechnung, Adam und gemeinsamer Repräsentation für sechs anfängliche Lehrgebiete. Freie Textausgabe ist möglich, aber noch unzuverlässig.
- Kandidatentraining mit getrennten Aufgabenfamilien, festen Vergleichsaufgaben, Vergessensprüfung, Checkpoints und Aufgabenakte. Fehler werden anhand tatsächlich erzeugter Antworten erfasst.
- Neue Fachadapter aus freigegebenen Lehrdaten, im Rahmen der dauerhaften Strukturfreigabe; Zusammenführen, Teilen, Deaktivieren und Wiederherstellen als geprüfte Strukturkandidaten einschließlich tatsächlicher Adapterlöschung. Begrenztes Schichtwachstum und erweiterbares synthetisches Curriculum.
- Generierter Python-Code in einer echten OS-Sandbox, externe Ergebnisprüfung und aktionsgebundene Freigabe für Installation. Änderungen an ausgewählten eigenen Modulen benötigen ebenfalls isolierte Prüfungen und Administratorfreigabe.
- Unabhängige SÜU-Integritätsprüfung und USD-Freigaben: fünf Minuten Frist, aktionsgebundene Einmalcodes, maximal drei Versuche, keine Codeeingabe im Modellchat. Geschützter Kern mit christlicher Grundorientierung.
- Isoliertes synthetisches Sicherheitslabor: Kopien des Sprachmodells und eines trainierbaren Schutzsensors erhalten Rückmeldung. Kein Nachweis eines PC-weiten Schutzes vor realen Angriffen.
- Dunkle Desktopoberfläche, Gedächtnis, öffentliche Recherche mit unabhängigem Besitzerauftrag, exakte Rechen-/Logikwerkzeuge, Temperaturpause und Not-Aus.

## Start

Im entpackten Projektordner:

```bash
bash install.sh
bash start.sh
```

Benötigt Python ≥3.10, NumPy und Tk; für die isolierten Experimente zusätzlich `bubblewrap` und `prlimit`. Auf Mint heißen die üblichen Pakete `python3-venv`, `python3-numpy`, `python3-tk`, `bubblewrap`, `util-linux`. Das Skript meldet fehlende Voraussetzungen. Der erste Start ist eine Entwicklungsdemo mit derselben Benutzerkennung für die Dienste und **keine OS-Sicherheitsgrenze**.

Beispiele: `Hilfe`, `15 × 27 erklären`, `Modell: Was bedeutet Lernen?`, `Lernvorschlag`, `Curriculum erweitern`, `Architektur: Schicht`, `Recherche: Elektromotor`.

```bash
bash test.sh
.venv/bin/python -m ugin doctor
.venv/bin/python -m ugin train --cycles 3 --epochs 100
.venv/bin/python -m ugin evaluate
```

`--from-zero --state /ABSOLUTER/NEUER/PFAD` startet mit eigenen Zufallsgewichten. Normalerweise wird unser selbst trainierter Modellstand geladen. Daten: `~/.local/share/ugin-onebrain-v010`. Frühere Versionen werden nicht überschrieben.

## Gemessene Fähigkeit

Der mitgelieferte Transformer hat 33.571 Parameter und 600 übernommene Lernschritte. Bei der dokumentierten Validierung sank der Antwort-Byteverlust von 5,813 auf 2,093; die Bytegenauigkeit lag bei 46,01 %. **Nur 2 von 12 frei erzeugten Prüfantworten waren vollständig korrekt.** Bytegenauigkeit ist keine Aufgabenlösungsquote. Das Modell kann noch keine zuverlässige Unterhaltung oder allgemeine Programmierung. Exakte Werkzeugantworten zählen nicht als neuronale Leistung.

[Installation und Bedienung](docs/INSTALLATION.md) · [Architektur](docs/ARCHITEKTUR.md) · [Tests und offene Anforderungen](docs/ABNAHME.md)

![Desktopoberfläche](docs/desktop-v010.png)

[Verbindlicher Umfang des Grundsteins](docs/GRUNDSTEIN.md): noch fehlende Fähigkeiten und warum Training allein keine universelle KI garantiert.
