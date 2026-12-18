# Prüfstand 0.14.0

## Ergebnis

**276 Tests bestanden, keine übersprungenen Tests**, Laufzeit 160.379 Sekunden. Zusätzlich bestehen die zwei danach ergänzten gezielten Tests für Prozessabbruch und Auditüberschneidung. Der vollständige Regressionstest ist im [Gesamtprotokoll](reports/v014/all-tests.log) dokumentiert. Die neue Lernsteuerung wurde zusätzlich mit vier gezielten Tests geprüft, darunter einer echten vollständigen Runde. [Zyklustests](reports/v014/cycle-tests.log). Zwei anschließend ergänzte Tests prüfen tatsächlich gestartete Unterprozesse bei Zeitüberschreitung/STOP und die Ablehnung von Auditüberschneidungen vor dem Training: [Prozesssteuerung](reports/v014/process-stop.log), [Datentrennung](reports/v014/overlap.log).

## Reale Ausführung und Testgrenzen

Eine vollständige Runde erzeugt beide Weltarten, mischt den Basiskorpus ein, trainiert einen kleinen eigenen Kern einen Schritt, prüft je sechs unabhängige Labyrinth- und Schaltaufgaben und führt die bestehende isolierte fachübergreifende Übernahmeprüfung aus. Der reale Kandidat besteht diese Prüfung nicht. Der Lauf endet am Rundenbudget, ohne ein aktives Modell anzulegen.

Die Tests für mehrere Runden, Wiederaufnahme und einen positiven Übernahmebericht verwenden bewusst synthetische Unterprozessergebnisse. Sie prüfen Ablaufzustände und Freigabegrenzen, belegen aber keinen neuronalen Leistungsgewinn. Ein bestandener Bericht hält den Lauf mit `awaiting_owner` an, ohne zu aktivieren. Ein erneuter Aufruf trainiert diesen wartenden Lauf nicht weiter.

Weitere geprüfte Eigenschaften: Übergabe des vorherigen Kandidaten zur Initialisierung, vollständige Weitergabe der früheren Datensätze an die Übernahmeprüfung, Erkennung veränderter abgeschlossener Checkpoints, keine Wiederholung bereits abgeschlossener Runden, Erhalt fehlgeschlagener Versuche und neuer Versuchsordner bei Wiederaufnahme. Die STOP-Datei verhindert einen Start beziehungsweise beendet den laufenden Unterprozess. Die Zeitbegrenzung wurde mit einem tatsächlich gestarteten wartenden Python-Prozess geprüft.

## Schutzbestand und Qualität

Alle 14 Dateien des Schutzsnapshots sind unverändert. [Prüfsummenvergleich](reports/v014/protected.json). Es wurde kein externer Netzwerkdienst gestartet, keine Schutzrichtlinie gelockert und kein Kandidat im ausgelieferten Hauptzustand aktiviert.

Ruff besteht für Modul und zugehörige Tests mit den Regeln E4/E7/E9/F/I. Mypy besteht für das neue Modul mit `--check-untyped-defs --ignore-missing-imports --follow-imports=skip`. Diese Prüfungen sind keine vollständige Sicherheitsanalyse aller Abhängigkeiten. Die lokale Erprobung verwendet Linux, Python 3.12 und die vorhandene CPU-Trainingsumgebung.

## Verbleibende Grenzen

Die Lernsteuerung ist eine vom Besitzer gestartete, begrenzte Ablaufsteuerung. Sie ist kein Nachweis einer selbstständig forschenden KI. Eine Auswahl anhand wiederholt verwendeter Auditaufgaben ersetzt keine abschließende unabhängige Generalisierungsprüfung. Der erste Laborlauf beginnt derzeit aus Zufallsgewichten; Folgerunden übernehmen den letzten vollständig geprüften Laborkandidaten. Die Übernahme in den Hauptzustand bleibt ein gesonderter Besitzerbefehl.

Semantisches Langzeitgedächtnis, gelernte Forschungsziele, vollständige dynamische Architekturentwicklung, autonome USD-gesteuerte Netzwerkverteilung und ein praktisch geprüfter Windows-/GPU-Gesamtbetrieb sind weiterhin offen. [Bedienung und Grenzen](LERNZYKLUS-014.md), [vorheriger Prüfstand](ABNAHME-v013.md).
