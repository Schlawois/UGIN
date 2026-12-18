# Modellübernahme und Weitertraining – 0.12

Der zusätzliche Torch-Modellkern kann nach einer getrennten Prüfung als Chatmodell verwendet werden. Ein Worker-Ergebnis wird weiterhin nicht automatisch aktiviert. Der Besitzer bedient die Modellregistrierung über die Kommandozeile; Modellantworten erhalten dadurch keine zusätzlichen Rechte.

## Prüfweg

Die Prüfung und die spätere Antwortgenerierung laufen unter Linux in einem eigenen `bubblewrap`-Prozess ohne Netzwerk und ohne Zugriff auf das Benutzerverzeichnis. `prlimit` begrenzt Speicher, CPU-Zeit und Dateigröße; zusätzlich gibt es eine Laufzeitgrenze und Abbruchmöglichkeit. Fehlt die Sandbox, wird abgebrochen. Das ist kein Nachweis vollständiger Sicherheit gegen Kernel- oder Bibliothekslücken.

Ein Trainingscheckpoint wird nur im Prüfprozess eingelesen (`torch.load(weights_only=True)`). Für den Chat wird ein separates Paket mit streng geprüften JSON-Metadaten und Float32-NPY-Tensoren erzeugt. Es enthält keinen Optimierer und keinen ausführbaren Modellcode. Das Modell verwendet die fest implementierte Architektur.

Die Prüfung vergleicht den Kandidaten mit dem bisherigen Modell anhand derselben Aufgaben. Voraussetzungen:

- Mindestens zwölf Aufgaben aus mindestens vier Familien, mindestens zwei Aufgaben je Fachbereich.
- Alle bisher geforderten Fachbereiche müssen vertreten sein.
- Keine Abnahme der exakt gelösten Aufgaben in einem Fachbereich; der mittlere Tokenverlust darf dort höchstens um zwei Prozent steigen.
- Insgesamt mindestens eine zusätzliche exakt gelöste Aufgabe und mindestens ein Prozent geringerer Tokenverlust.
- Die ausgewählten Prüffamilien dürfen in keinem der angegebenen bisherigen Trainingsdatensätze vorkommen, einschließlich deren Validierungs- und versiegelter Aufteilungen.

Diese Schwellen sind eine begrenzte Übernahmeregel, kein Intelligenztest. Kleine oder schlecht gewählte Aufgaben können trotz bestandener Prüfung wenig über allgemeine Fähigkeiten aussagen. Familienbezeichnungen und Herkunftsangaben müssen korrekt gepflegt werden. Die Aufzeichnung beweist nicht kryptografisch, welche Daten ein fremder Rechner tatsächlich verarbeitet hat.

## Trainingsherkunft

Neue Trainingsläufe aus Zufallsgewichten zeichnen die SHA-256-Fingerabdrücke ihrer Datensätze auf. Beim Weitertraining aus einem Checkpoint oder Tensorpaket und beim Schichtwachstum bleibt diese Liste erhalten. Unterstützt sind derzeit bis zu 32 unterschiedliche Datensätze. Ein weiterer Datensatz über dieser Grenze wird abgelehnt, nicht stillschweigend vergessen.

Für eine Übernahme müssen der aktuelle Datensatz und alle Vorläufer angegeben werden. Alte Checkpoints ohne vollständige Herkunft können weitertrainiert werden, erhalten dadurch aber keine nachträglich als vollständig erklärte Herkunft. Sie bestehen die neue Übernahmeprüfung nicht. Ein bloßes Umbenennen von Aufgabenfamilien ersetzt keine unabhängigen Prüfaufgaben.

## Besitzerbefehle

Aus dem Projektordner, mit einer Python-Umgebung, in der die Trainingsabhängigkeiten installiert sind:

```bash
python -m ugin.modeldeploy --registry config/runtime assess \
  --candidate /absoluter/pfad/step-000001000.pt \
  --training-data /absoluter/pfad/aktuell.sqlite \
  --prior-training-data /absoluter/pfad/frueher.sqlite \
  --audit-data /absoluter/pfad/unabhaengig.sqlite \
  --baseline ugin/textseed/model.npz
```

`--prior-training-data` kann wiederholt werden; beim allerersten Trainingslauf entfällt es. `--baseline` ist nur für die erste Prüfung erforderlich und muss zum tatsächlich verwendeten alten Modell passen. Bei aktivem neuem Modell verwendet die Registrierung automatisch dieses als Referenz. Die Auditdatei ist eine separat vorbereitete Datenbank im Format aus [MODELL-011.md](MODELL-011.md); geprüft wird ihre Validierungsaufteilung.

```bash
python -m ugin.modeldeploy --registry config/runtime activate --review PRUEFUNGS_ID
python -m ugin.modeldeploy --registry config/runtime status
python -m ugin.modeldeploy --registry config/runtime rollback
python -m ugin.modeldeploy --registry config/runtime disable
```

Aktivierung verlangt eine bestandene, unveränderte Prüfung und die bestehende Besitzerrichtlinie `allow_model_promotion`. Zwischenzeitlich geänderte Referenzmodelle erfordern eine neue Prüfung. Rollback stellt die vorherige aktivierte Version wieder her; Disable schaltet auf den alten Kern zurück. `Modellstatus` zeigt im Chat den verwendeten Kern. Beschädigte aktive Gewichte führen zum Abbruch der Antwort.

Die Produktionskonfiguration verlangt eine rootgeschützte Registrierung und einen getrennten Brain-Benutzer. Der Entwicklungsmodus unter derselben Benutzerkennung bietet diese Dateirechtetrennung nicht. Eine produktive Installation wurde mit dieser Version nicht durchgeführt. Bestehende Schutzregeln werden durch diese Befehle nicht gelockert.

## Weitertraining auf Workern

`ugin.modelnet submit` unterstützt `--initialize-bundle /pfad/modell.npz`. Die Queue verteilt das zur Aufgabe gehörende Tensorpaket über die bestehende authentifizierte Verbindung; der Worker prüft Fingerabdruck und Architektur. Ohne diese Option beginnt ein Auftrag weiterhin mit Zufallsgewichten. Ein Tensorpaket aus einer Prüfung liegt unter `REGISTRY/reviews/PRUEFUNGS_ID/model.npz`.

Auch lokal akzeptiert `ugin.modeltrain train` die Option `--initialize-bundle`. Dies übernimmt Gewichte und Trainingsherkunft, startet aber einen neuen Optimierer und Schrittzähler. Eine exakte Fortsetzung eines unterbrochenen lokalen Laufs verwendet weiterhin `--resume` mit vollständigem Checkpoint. Der Rechnerverbund ist eine Aufgabenverteilung, kein synchrones gemeinsames Gradiententraining.

## Noch offene Integration

Der neue Chatpfad generiert derzeit auf der CPU. Seit 0.13 wird ein begrenzter Gesprächsverlauf berücksichtigt; außerdem gibt es eine Brücke für Weltentrainingsdaten und Ausführungsprüfungen, siehe [Weltentraining](WELTENTRAINING-013.md). GPU-Training bleibt ein gesonderter, hier nicht praktisch geprüfter Pfad. Windows-Sandbox und Windows-Produktionsbetrieb sind nicht umgesetzt. Die bisherigen Weltenlabore, Kontext-/Architekturänderungen und deren Übernahmeverfahren gehören noch zum alten Kern; ihre widersprüchlichen Übernahmen sind bei aktivem neuem Chatmodell gesperrt. Ein vollständiges gemeinsames Lernsystem aus beiden Wegen ist weiterhin Entwicklungsarbeit. Netzwerkaufträge werden ausdrücklich vom Besitzer gestartet, nicht autonom über USD ausgelöst.

Mitgeliefert wird kein neu aktiviertes Modell mit nachgewiesen besserer Leistung. Positive Aktivierungstests verwenden ausdrücklich synthetische Prüfergebnisse zur Prüfung des Mechanismus. Der reale Vergleich mit einem untrainierten Kandidaten wird abgelehnt.
