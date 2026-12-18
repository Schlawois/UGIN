# Prüfstand 0.12.0

## Ergebnis

**268 Tests bestanden, keine übersprungenen Tests**, Laufzeit 163,784 Sekunden. [Vollständiges Protokoll](reports/v012/all-tests.log). Zusätzlich bestand der nachträglich verschärfte Worker-Vergleich in 24,162 Sekunden: ein über Loopback verteilter Trainingsschritt aus einem Tensorpaket liefert **bitweise dieselben Gewichte** wie ein lokaler Schritt mit identischen Einstellungen. [Zusatzprüfung](reports/v012/worker-exact.log).

## Neu geprüft

- Tensorpakete bewahren die Modellantworten exakt. Zusätzliche ZIP-Einträge, komprimierte Tensoren und überschrittene Parameterbudgets werden abgewiesen.
- Die Übernahmeregel prüft Fachabdeckung, Fallzahlen, Verluste und exakte Treffer; Rückschritte und unzureichende Vergleiche werden abgewiesen.
- Aktivierung, veraltete Referenzen, Widerruf über Besitzerrichtlinie, Deaktivierung, Rollback und veränderte Gewichte werden geprüft.
- Ein echter App-Chat-Aufruf erreicht das neue Modell in der Linux-Sandbox. Für diesen Integrationstest wird ein **synthetischer positiver Prüfbericht** verwendet; er belegt keinen gemessenen Leistungsgewinn.
- Ein echter isolierter Vergleich eines untrainierten Modells mit dem alten Referenzmodell scheitert an der Übernahmeschwelle. Kein neuer Kandidat wurde im ausgelieferten Zustand aktiviert.
- Prüffamilien aus dem aktuellen Trainingsdatensatz werden abgelehnt. Das gilt auch für frühere Datensätze: fehlende Vorläuferdaten verhindern die Prüfung; ein angegebener Vorläufer mit Prüffamilien verhindert die Übernahme ebenfalls.
- Weitertraining aus einem Tensorpaket und Schichtwachstum erhalten die Herkunft früherer Trainingsdaten. Der neue Datensatz wird ergänzt, ungültige und doppelte Fingerabdrücke werden abgewiesen.
- Fehlende Sandbox und Abbruch führen zu einem Fehler ohne ungeschützten Ersatzlauf. Die Produktionsprüfung weist eine Registrierung unter derselben unprivilegierten Benutzerkennung zurück.

Netzwerkprüfungen laufen lokal über Loopback. TLS prüft die Ablehnung unbekannter Zertifikate; der dazugehörige erwartete SSL-Fehler ist im Testprotokoll sichtbar. Kein öffentlicher Dienst wurde eingerichtet, kein entferntes Gerät angegriffen und keine produktive rootgeschützte Installation vorgenommen.

## Statische Prüfungen und Schutzbestand

Ruff meldet für die Modellmodule und neuen/geänderten Modelltests keine Fehler der ausgewählten Regeln E4/E7/E9/F/I. Auch die geänderten App-, Chat- und CLI-Module bestehen diese Regeln. Mypy meldet für die fünf neuen Module keine Fehler mit `--check-untyped-defs --ignore-missing-imports --follow-imports=skip`; dies ist keine vollständige Typprüfung aller Abhängigkeiten.

Bandit meldet vier Hinweise: Subprocess-Import, Subprocess-Aufruf und zwei Verwendungen von `/tmp`. Die Aufrufe verwenden eine feste Argumentliste ohne Shell; `/tmp` ist hier das temporäre Dateisystem innerhalb der Sandbox. Die Hinweise wurden geprüft und bleiben im [Bericht](reports/v012/bandit.json) sichtbar. Diese Werkzeuge ersetzen keine umfassende Sicherheitsprüfung.

**Alle 14 im Schutzsnapshot festgehaltenen Dateien stimmen weiterhin mit ihren SHA-256-Werten überein.** [Einzelergebnis](reports/v012/protected.json). Das alte ausgelieferte Referenzmodell wurde nicht durch einen Testkandidaten ersetzt.

## Praktische Grenzen

Geprüft wurde Linux mit Python 3.12, PyTorch 2.14.1 CPU und NumPy 1.26.4. Große Architekturkonfigurationen, CUDA und Windows wurden nicht praktisch trainiert oder als Chatlaufzeit abgenommen. Neue Chatgenerierung läuft isoliert auf der CPU; Gesprächsverlauf und alte Weltenlabore sind noch nicht vollständig in diesen Modellpfad integriert. Die Datenherkunft erfasst registrierte Datensätze, beweist aber nicht das tatsächliche Verhalten eines fremden Workers oder korrekte Familienetiketten.

Es handelt sich um eine erweiterte Forschungsplattform. Weder eine perfekte allgemeine KI noch ein garantierter Weg zur Superintelligenz ist damit nachgewiesen oder vollständig umgesetzt. Die ausstehenden Integrationsarbeiten sind in [Bedienung und Grenzen](MODELLUEBERNAHME-012.md) konkret beschrieben. Der vorherige Prüfstand bleibt in [0.11](ABNAHME-v011.md) erhalten.
