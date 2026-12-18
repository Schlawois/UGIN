# Prüfstand 0.13.0

## Ergebnis

**272 Tests bestanden, keine übersprungenen Tests**, Laufzeit 149.253 Sekunden. Der vollständige Regressionstest ist in [all-tests.log](reports/v013/all-tests.log) dokumentiert. Ergänzend bestanden vier gezielte Brückentests nach der letzten Kontextkorrektur sowie der erweiterte tatsächliche App-/Sandbox-Integrationstest. [Brückentests](reports/v013/bridge-final.log), [Chatintegration](reports/v013/chat-integration.log).

Geprüft werden bytegenaue Kontextbudgets mit Umlauten, Erhalt der aktuellen Frage, keine doppelte Übergabe beim Befehl `Modell:`, Ausschluss fremder Rollen, reproduzierbare Weltdaten, Familienaufteilung und unveränderte Referenzregeln. Die Ausführungsprüfung akzeptiert alternative gültige Aktionsfolgen und weist Programmtext, fehlende Ende-Token und überlange Weltbeschreibungen zurück. Ein Referenzfixture löst zwölf Testwelten und zeigt die Funktionsfähigkeit des Prüfers; dies ist ausdrücklich kein neuronaler Leistungsnachweis.

## Echter Trainingsweg

Ein eigener kleiner Torch-Kern mit zwei Schichten, Breite 32 und Kontext 256 wurde aus Zufallsgewichten fünf Schritte mit selbst erzeugten Weltbeispielen trainiert. Der Datensatz enthält 90 Labyrinthe und 90 Schaltwelten; seine Aufteilungen enthalten 103 Trainings-, 45 Validierungs- und 32 versiegelte Beispiele. Der versiegelte Split wurde im Probelauf nicht ausgewertet.

Die Validierung nach fünf Updates ergibt einen mittleren Tokenverlust von 5,302232 auf zwölf Beispielen. Anschließend wurden neue Weltfamilien erzeugt, die in keiner Aufteilung des Trainingsdatensatzes enthalten sind. Das Modell löste **0 von 6 Labyrinthen und 0 von 6 Schaltwelten**. Die Antwort-/Fehlerlisten bleiben erhalten. Dies belegt einen funktionierenden Daten-, Trainings- und Prüfweg, noch keine brauchbare Weltplanung.

[Trainingsprotokoll](reports/v013/world-training.log), [Weltaufgaben und Antworten](reports/v013/world-evaluation.json). Ein zusätzlicher CLI-Aufruf prüfte die Checkpoint-/Datensatzübergabe und erzeugte einen Bericht für zwei weitere Labyrinthe, ebenfalls ohne Erfolg: [CLI-Bericht](reports/v013/cli-evaluation.json).

## Schutz und statische Prüfung

Alle 14 Dateien des Schutzsnapshots stimmen weiterhin mit den bisherigen SHA-256-Fingerabdrücken überein. [Einzelergebnis](reports/v013/protected.json). Kein Testkandidat wurde zum aktiven Hauptmodell gemacht; kein externer Dienst wurde gestartet.

Ruff besteht für die neuen Module, die geänderte Chatintegration und zugehörigen Tests mit E4/E7/E9/F/I. Mypy besteht für die zwei neuen Module mit `--check-untyped-defs --ignore-missing-imports --follow-imports=skip`. Diese Prüfungen sind keine vollständige Sicherheits- oder Typprüfung sämtlicher Abhängigkeiten.

## Grenzen

Die Verarbeitung wurde lokal unter Linux mit Python 3.12, PyTorch 2.14.1 CPU und NumPy 1.26.4 geprüft. Die neue Brücke trainiert Aktionsfolgen mit Referenzlösungen. Sie übernimmt noch nicht die gesamte adaptive Steuerung der alten Weltenlabore und ist kein autonomer Agent, der nach Belieben neue Fähigkeiten entwickelt. Der Gesprächsverlauf ist begrenzter Eingabekontext, keine vollständige semantische Langzeiterinnerung. GPU-/Windows-Gesamtbetrieb und automatische USD-gesteuerte Trainingsverteilung sind weiterhin offen.

Die Forschungsplattform ist damit erweitert, aber die umfassende Vision einer universell lernenden, sich selbst verbessernden KI bleibt unvollständig. Lange Trainingsdauer allein schließt diese Entwicklungslücken nicht. [Bedienung und konkrete Grenzen](WELTENTRAINING-013.md), [vorheriger Prüfstand](ABNAHME-v012.md).
