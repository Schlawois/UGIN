# Prüfstand 0.15.0

## Ergebnis und Testumgebung

**285 Tests bestanden, keiner übersprungen**, Laufzeit 169.131 Sekunden. Der abschließende Gesamtlauf steht im [Testprotokoll](reports/v015/all-tests-network.log). Der erste Lauf konnte Netzwerk-/Sandbox-Tests wegen fehlender Berechtigung der Ausführungsumgebung nicht ausführen. Nach erteilter Berechtigung wurde der Gesamtlauf erneut gestartet. Die lokalen Tests veröffentlichen keinen Dienst im Internet.

Zusätzlich dokumentiert sind [gezielte Erweiterungstests](reports/v015/targeted-final.log), die Prüfung des [geschützten Erweiterungsmoduls](reports/v015/protected-extension.log) und der verschärfte [Gedächtnistest mit Schließen und Wiederöffnen der Datenbank](reports/v015/memory-restart.log).

## Was tatsächlich geprüft wird

- Gedächtnis: persistente Speicherung, Abruf, Herkunftsangabe, Löschen und Aktualisierung des Suchindex. Keine Messung allgemeinen Sprachverständnisses oder zuverlässiger Widerspruchserkennung.
- Zielauswahl: Reaktion auf gemessene Erfolge innerhalb eines vorgegebenen Katalogs; unbekannte Ziele können nicht als Ergebnis eingeschleust werden. Die Laborintegration speichert Ziel und Ergebnis. Diese Ablaufprüfung verwendet synthetische Messwerte und belegt keine autonome wissenschaftliche Entdeckung.
- Architektur: Änderung von Breite, Schichten, Köpfen, Erweiterungsfaktor und Kontext; tatsächlicher Forward-Pass mit veränderter Form, Erhalt der Trainingsherkunft und Ablehnung überschrittener Parameterbudgets. Keine Behauptung erhaltener Leistungsfähigkeit.
- USD: Antrag, unabhängige Admin-Sitzung, Anzeige des benannten Empfängers, Einmalcode, Bestätigung, Ausschluss anderer Worker und Ablehnung einer erneuten Codeverwendung. Vor der Bestätigung gibt es keinen Auftrag. Abgelaufene Anträge und geänderte Manifeste/Daten werden abgewiesen.
- Verteilung: Der freigegebene Auftrag wird anschließend über den echten lokalen HTTP-Workerpfad abgeholt, in einem separaten Prozess trainiert und als Quarantäneergebnis zurückgegeben. Der Worker trägt im Test den Namen `windows`, läuft aber tatsächlich **unter Linux**. Das ist kein Windows-Test.

Die SÜU-Gesundheitsantwort wird im gezielten USD-Integrationstest kontrolliert ersetzt, damit der Freigabepfad isoliert geprüft werden kann. Der allgemeine Gesamtlauf enthält zusätzlich die bisherigen getrennten Prozess-/IPC-Tests. Eine produktive Installation mit getrennten Systemkonten wurde in diesem Ausbau nicht durchgeführt.

## Schutzbestand und statische Prüfungen

Die 14 bisherigen Schutzdateien einschließlich `security.py`, Kern und Policy sind unverändert. `DispatchUSD` ergänzt eine eng begrenzte Aktion durch eine eigene Datei und erbt die vorhandenen Freigabemechanismen. Die CLI verwendet diese Erweiterung; das Modell darf sie nicht als Quellcodekandidat ändern. Die Systeminstallation erfasst die zusätzliche Datei im Integritätsmanifest. [Prüfsummenvergleich](reports/v015/protected.json).

Ruff besteht für die geänderten Python-Module und Tests mit E4/E7/E9/F/I. Mypy besteht für die vier neuen Module mit `--check-untyped-defs --ignore-missing-imports --follow-imports=skip`. Bandit meldet in diesen vier Modulen keine Befunde. Diese Werkzeuge ersetzen keine umfassende Sicherheitsprüfung der gesamten Plattform.

## Windows und Grenzen

Vorhanden ist ein PowerShell-Starter zur Einrichtung einer eigenen Python-Workerumgebung und zur begrenzten Arbeit an authentifizierten Aufträgen. In dieser Umgebung standen weder Windows noch PowerShell zur Verfügung. Das Skript, Windows-Dateirechte, Python-/Torch-Installation unter Windows und CUDA auf Windows wurden daher **nicht praktisch abgenommen**. Der Hauptdienstverbund und die Modell-Sandbox bleiben Linux.

Die Erweiterungen entsprechen begrenzten Implementierungen der fünf Arbeitsbereiche. Die Gedächtnissuche verwendet ein begrenztes latentes Textverfahren, die Forschungsziele stammen aus einem Katalog und Architekturvarianten bleiben innerhalb der implementierten Transformer-Familie. Die USD-Freigabe gilt für konkret bereitgestellte Aufgaben; der lokale Lernzyklus verteilt nicht selbstständig jede künftige Runde. Es gibt weiterhin keine Garantie für eine universell selbstverbessernde KI oder Superintelligenz.

[Bedienung aller fünf Erweiterungen](AUSBAU-015.md) · [vorheriger Prüfstand](ABNAHME-v014.md).
