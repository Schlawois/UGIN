# Startbereite Trainings- und Forschungsgrundlage 0.19

## Auf des Besitzers vorhandenem Linux-PC

```bash
cd ~/UGIN
./train.sh status
./train.sh start --max-seconds 3600
```

`.training-python` wählt die separat eingerichtete CUDA-Umgebung. Das vorbereitete Profil verwendet einen eigenen Transformer mit Breite 64, zwei Schichten und 256 Bytes Kontext. Es erlaubt acht Runden mit je 100 Hauptupdates, zwei Lernratenpiloten mit je zwei Updates und zwei Architekturversuchen mit je zwei Updates pro Runde. Modellvorschläge werden wirklich erzeugt und können ungültig sein. Das Profil ist vorbereitet; kein langer Lauf wurde gestartet. Der gewünschte Anfangszustand ist `stop`.

Ein Aufruf läuft höchstens im angegebenen Zeitfenster. Daten und Checkpoints bleiben erhalten. `pause`, `resume` und `stop` steuern denselben Datenordner. Nach beendetem Supervisor setzt `start` den Lauf fort. Erst ein ausdrückliches `extend --rounds N` erlaubt zusätzliche Runden nach dem Gesamtbudget. [Vollständige Bedienung](BETRIEB-019.md).

## Nach dem Entpacken auf einem anderen Rechner

```bash
./setup-training.sh --cpu
./train.sh init --rounds 8 --steps 100 --meta-steps 2 --explore --device cpu
./train.sh start --max-seconds 3600
```

Für eine unterstützte NVIDIA-Karte kann die Umgebung mit `--cuda` eingerichtet und das neue Profil mit `--device cuda` erstellt werden. Eine vorhandene Umgebung lässt sich mit `--reuse /absoluter/pfad/bin/python` auswählen. Ein Treiber wird nicht automatisch ersetzt. Das ZIP enthält Quellen, eigene kleine Ausgangsgewichte, Konfiguration, Tests und Dokumentation; lokale Umgebungen und private Laufdaten fehlen darin absichtlich.

## Durchgängige Funktionen und genaue Grenzen

| Anforderung | Ausführbare Umsetzung |
| --- | --- |
| Eigenes Modell | Byte-Transformer oder kausaler Modellgraph; gemeinsamer Trainer, Checkpoints mit Optimierer/RNG, Inferenz, Tensorbundle und Registry. |
| Lernen und Transfer | Besitzerbudgetierte Curriculumrunden über sechs Fächer, fehlerabhängiger Schwerpunkt, fachübergreifendes Replay und Leistungsbedingung für Stufenanstieg. Rechnen, boolesche Ketten, formale Sprache und gemeinsame Listenaufgaben; keine allgemeine Sprach- oder Programmierkompetenz. |
| Meta-Lernen | Tatsächliche Lernratenpiloten mit identischen Ausgangsgewichten/Daten/Samplerzuständen; Few-Shot-Vergleich mit Trainingsdemonstrationen auf unbekannten Validierungsfamilien. Negative Ergebnisse werden erhalten. |
| Wissen | Persistente Aufgaben-/Episodenakten, semantischer Abruf und strukturierte Aussagen mit Herkunft, Gültigkeitszeit, Konflikten, Korrekturen und Beziehungen. Keine allgemeine automatische Wahrheitsfindung. |
| Forschung | Tatsächliche Modellgenerierung freier Fachnamen, Hypothesen, Solver und Prüfer; isolierte Ausführung, externe positive/negative Referenzen, dynamische Warteschlange und Forschungsgedächtnis. Ungültige Ausgaben werden nicht durch erfundene Erfolge ersetzt. |
| Architekturentwicklung | Begrenzte neue Graphstrukturen aus GRU, Attention, kausaler Faltung, Projektionen und Verknüpfungen; Validierungsvergleich und Export in den gemeinsamen Modellpfad. Geschlossene Operatorgrammatik, keine Garantie beliebiger Erfindungen. |
| Programmcode | Generierung und isolierte Erweiterungs-/Modulprüfungen; tatsächlicher Laufzeit- und Korrektheitsvergleich. Produktive Installation über unabhängige Freigabe, administrativer Rollback zuvor autorisierter Änderungen. |
| Betrieb | Hintergrundsupervisor, Start/Pause/Fortsetzen/Stopp, Checkpoints, begrenzte Trainerneustarts und Fehlerbehandlung. Optional erzeugbare systemd-User-Unit zur Wiederaufnahme nach Supervisorabsturz. |
| Ressourcen | Hardwareerkennung, ungefähr 50 % CPU, RAM-Budget und Prozessbaumüberwachung; GPU-/VRAM-/Temperaturstatus separat. Optionale Cgroup-Grenzen per systemd; reine Prozessüberwachung garantiert keine beliebig harten Spitzenlimits. |
| Rechnernetz | Authentisierter Queue-/HTTP-/TLS-Weg, USD-Freigabe, Quarantänerückgabe und unabhängige Hauptmodellprüfung. Linux lokal geprüft; Windows und zweiter physischer Rechner benötigen ihre Geräteabnahme. |
| Schutz | Kern, SÜU, USD und Selbstschutz erhalten. Generierter Code bleibt in OS-Sandboxes ohne Netzwerk. Schutz- und Ressourcenmodule gehören nicht zu eigenständig änderbaren Modulen. Portable Entwicklung unter einer Benutzerkennung ersetzt keine getrennten OS-Identitäten. |

`--explore` verbindet lokale Lernrunden mit Forschung und Graphversuchen. Die zuletzt anhand der Validierung ausgewählte Graphstruktur kann als Kandidat des nächsten Vergleichs wiederkehren. Quellen, Daten und Ergebnisse bleiben nachvollziehbar. Die lokalen Lehrplanexperimente und der [USD-verteilte Weltlernzyklus](VERTEILTE-LERNSCHLEIFE-018.md) haben getrennte Besitzerpläne und Budgets. Ein lokaler Auftrag wird nicht automatisch zum Netzwerkauftrag.

## Unabhängige Übernahme und Rücknahme

Lehrplanvalidierung dient zur Lernsteuerung. Die getrennte Registry verlangt eine zusätzliche fachübergreifende Prüfung gegen die Referenz und unbenutzte Familien außerhalb sämtlicher bekannter Trainingsdatensätze. Konfiguration, Schrittzahl, Historie, Integrität, genaue Antworten und Rückschritte werden geprüft. Aktivieren, deaktivieren und zurückrollen bleibt ein ausdrücklicher Besitzerweg. [Modellübernahme](MODELLUEBERNAHME-012.md).

[Codevergleich](CODEVERGLEICH-019.md) erzeugt einen überprüfbaren Messbericht. Administrativer Rollback einer freigegebenen Codeänderung:

```bash
sudo /pfad/zum/python -m ugin.coderollback --request FREIGABEKENNUNG --installation /opt/ugin-onebrain-0.19.0
```

Voraussetzung sind ein administrativ installierter Dienstverbund, vertrauenswürdige Sicherungen und ein passender Python-/Paketpfad. Die Rücknahme stoppt Dienste, prüft Hashes und lässt Dienste zur Kontrolle gestoppt. Später geänderter Code wird nicht überschrieben; Wiederholung wird abgelehnt. Der Ablauf wurde in temporären Testinstallationen geprüft, nicht auf diesem Host installiert.

[Prüfbericht und offene Geräteabnahmen](ABNAHME.md). Die technische Grundlage garantiert keine AGI, Superintelligenz oder erfolgreiche offene Forschung allein durch längeres Training.
