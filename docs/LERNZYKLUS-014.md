# Begrenzte Lernzyklen – 0.14

`ugin.modelcycle` verbindet Datenerzeugung, Training, Weltprüfung und die bestehende fachübergreifende Übernahmeprüfung zu einem vom Besitzer gestarteten Laborlauf. Das Programm aktiviert kein Modell und verändert keine Freigaben. Es läuft lokal unter Linux/POSIX, ohne Netzwerkdienst.

## Ablauf

Eine Runde erzeugt Labyrinth- und Schaltaufgaben innerhalb der vorhandenen Schutzbudgets. Sie mischt diese mit einem ausdrücklich bereitgestellten Basiskorpus, damit bisherige Sprach-/Fachbeispiele wiederholt werden. Der erste Kandidat startet mit Zufallsgewichten; spätere Runden setzen die Gewichte des letzten vollständig geprüften Laborkandidaten fort, jeweils mit neuem Optimierer. Die frühere Trainingsherkunft bleibt erhalten.

Danach werden neue, nicht in früheren Trainingsdatensätzen enthaltene Weltfamilien geprüft. Jeder Weltbericht enthält Aufgaben, Antworten und ungelöste Fälle. Anschließend prüft die vorhandene isolierte Modellregistrierung den Kandidaten gegen das aktuelle registrierte Hauptmodell beziehungsweise das ausdrücklich angegebene alte Referenzmodell. Die fachübergreifende Auditdatenbank wird nicht als Trainingsmaterial verwendet. Überschneidende Familien führen vor dem Training zum Abbruch.

Besteht ein Kandidat die Übernahmeprüfung, hält der Lauf mit `awaiting_owner` an. Andernfalls kann die nächste Laborrunde beginnen, bis das Rundenbudget erreicht ist. Ein abgelehnter Kandidat darf im Labor weitertrainiert werden; er ersetzt das Hauptmodell nicht. Weltberichte dienen derzeit der Dokumentation, nicht als zusätzliche automatische Hauptmodell-Freigabe.

## Vorbereitung und Start

Ein Basiskorpus und ein separat vorbereiteter fachübergreifender Auditdatensatz sind erforderlich. Die Auditdaten müssen alle bisher geforderten Fachbereiche abdecken und von sämtlichen Trainingsfamilien getrennt bleiben. Sie müssen auch in den Kontext des Referenzmodells passen. Das Demo-Trainingsmaterial allein ist kein geeigneter umfassender Auditdatensatz.

```bash
python -m ugin.modelcycle create \
  --root /pfad/UGIN-Daten/labor-001 \
  --config config/model/smoke.json \
  --source /pfad/basiskorpus.jsonl \
  --audit /pfad/unabhaengige-pruefung.sqlite \
  --baseline ugin/textseed/model.npz \
  --rounds 3 --steps 100 --count 60 \
  --maze-size 3 --switch-size 4 --seconds 600

python -m ugin.modelcycle run \
  --root /pfad/UGIN-Daten/labor-001 \
  --registry config/runtime
```

Die Pfade sind Beispiele. `create` legt einen neuen Ordner an und kopiert Konfiguration, Basiskorpus, Auditdaten und Referenzmodell hinein. Die Eingaben werden mit SHA-256 festgehalten. Änderungen daran erfordern ein neues Experiment. Größere Welten können eine größere Kontextkonfiguration benötigen; überlange Datensätze werden abgelehnt.

`--rounds` erlaubt 1–16 Runden, `--steps` 1–100.000 Updates je Runde, `--count` 30–1.000 Welten je Weltart. `--seconds` begrenzt die Laufzeit jedes Trainings-/Prüf-Unterprozesses, nicht die Gesamtzeit des Experiments. Prüfung und Training haben zusätzlich ihre bisherigen eigenen Grenzen. Es gibt keine Hintergrundautomatik und keine unbegrenzte Rechenleistung.

## Stoppen, Wiederaufnahme und Dateien

Eine Datei namens `STOP` im Laborordner hält den Lauf an; ein laufender Unterprozess wird beendet. Die neue Runde wird dabei nicht als abgeschlossen vermerkt. Nach Entfernen der Datei kann derselbe `run`-Befehl erneut ausgeführt werden. Eine unvollständige Runde beginnt in einem neuen Versuchsordner von vorn. Bereits vollständig abgeschlossene Runden werden nicht wiederholt; ihre Checkpoints und Datensätze werden vor der Fortsetzung anhand ihrer Prüfsummen kontrolliert.

`state.json` zeigt den Status, abgeschlossene Runden, relative Pfade, Prüfsummen und die Kennung des jeweiligen Übernahmeberichts. Die Versuchsordner enthalten Trainingsprotokoll, Datensatz, Checkpoint, beide Weltberichte und Übernahmebericht. Fehlgeschlagene Versuche bleiben zur Diagnose erhalten. Während eines Laufs verhindert `cycle.lock` einen zweiten gleichzeitigen Lauf. Nach einem Rechnerabsturz muss der Besitzer prüfen, dass kein Prozess mehr läuft, bevor er eine zurückgebliebene Sperre entfernt.

Für einen Umzug alle Prozesse stoppen und den gesamten Laborordner kopieren. Die Modellregistrierung und ihre Prüfberichte sind separat zu sichern; der Laborordner enthält keine Kopie ihrer gesamten Verwaltung. Die Dateirechte-/Benutzertrennung einer produktiven Installation muss auf dem Zielrechner gesondert eingerichtet werden.

## Besitzerentscheidung

Bei `awaiting_owner` stehen Review-Kennung und Bericht in `state.json`. Nach Prüfung kann der Besitzer den bestehenden Aktivierungsbefehl verwenden:

```bash
python -m ugin.modeldeploy --registry config/runtime activate --review PRUEFUNGS_ID
```

Die vorhandene Richtlinie und Prüfung bleiben maßgeblich. Der Laborlauf besitzt keine Aktivierungsfunktion. Ein erneut gestarteter Lauf mit `awaiting_owner` trainiert nicht einfach weiter. Für ein neues Experiment wird ein neuer Laborordner erstellt.

## Aussagekraft und verbleibende Arbeiten

Wiederholte Auswahl anhand derselben Auditdatei kann indirekt an diese Aufgaben angepasst werden. Ein bestandener Bericht ist deshalb kein unabhängiger wissenschaftlicher Generalisierungsnachweis. Für eine abschließende Bewertung ist ein weiterer, zuvor nicht zur Entwicklung verwendeter Prüfbestand nötig. Die referenzgestützten Weltbeispiele trainieren Aktionsfolgen; sie sind kein allgemeines autonomes Aufgabenverständnis.

Diese Version schließt die lokale Ablaufsteuerung der bestehenden Komponenten. Sie bietet noch keine gelernte Auswahl eigener Forschungsziele, keine universelle selbstverändernde Architektur, kein vollständiges semantisches Langzeitgedächtnis, keine automatische USD-gesteuerte Netzwerkverteilung und keinen geprüften Windows-/GPU-Gesamtbetrieb. Training allein schließt diese Entwicklungslücken nicht. Die bisherigen Schutzsysteme wurden dafür nicht gelockert.
