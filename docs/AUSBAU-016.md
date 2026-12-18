# Arbeitsstand 0.16.0: zeitbezogene Aussagen und Laborgedächtnis

Dieses Paket ist ein weiterer überprüfbarer Entwicklungsstand. Es erfüllt noch nicht die gesamte Vision einer selbstständig allgemein forschenden KI. Mehr Trainingszeit allein garantiert das nicht.

## Bedienung im Chat

Aussagen ausdrücklich mit Quelle speichern:

```text
Wissen speichern: {"subject":"Aurora","predicate":"Betriebssystem","value":"Linux","source":"Besitzer"}
Wissen suchen: {"subject":"Aurora"}
Wissen zusammenhänge: {"identifier":1,"depth":2}
Wissen zurückziehen: {"identifier":1,"reason":"Angabe korrigiert"}
Wissen vergessen: 1
```

IDs stammen aus der jeweiligen Speicherantwort. `valid_from` und `valid_until` sind optionale Unix-Zeitstempel in Sekunden; Intervalle schließen den Anfang ein und das Ende aus. `supersedes` benennt bei einer Korrektur eine frühere Aussage über dasselbe Subjekt und Prädikat. Die alte Gültigkeit endet am Beginn der neuen Aussage; der Korrekturverlauf bleibt gespeichert. Historische Abfragen verwenden `at` und den aktuell korrigierten Wissensstand, keine vollständige Rekonstruktion dessen, was zu jedem vergangenen Zeitpunkt bekannt war.

Unterschiedliche aktuelle Werte derselben Eigenschaft werden als Konflikt gemeldet. Das setzt einwertige Eigenschaften voraus: Für mehrwertige Eigenschaften wie Hobbys ist dieses Konfliktmodell ungeeignet. Freitext wird nicht automatisch in korrekte Aussagen zerlegt. Eine Quelle oder mehrere übereinstimmende Angaben beweisen keine Wahrheit. Beziehungen dokumentieren Verknüpfungen, keine bewiesenen Schlussfolgerungen.

Das aktivierte neue Chatmodell bekommt passende Angaben, soweit sein Kontext reicht. Die Auswahl erfolgt durch enthaltene Subjektnamen; sie ist keine allgemeine semantische Widerspruchserkennung. Konflikte und abgelaufene Angaben werden zusätzlich außerhalb der Modellantwort sichtbar markiert. Der explizite Rohgenerierungsweg und der alte Modellkern verwenden diese passive Einblendung nicht. Löschen betrifft Datenbankeinträge und Verknüpfungen, keine Sicherungskopien oder bereits trainierten Gewichte.

## Verbindung zur Lernschleife

`ugin.modelcycle` schreibt abgeschlossene Prüfungen nach `learning-memory.sqlite` im jeweiligen Laborordner: Kandidaten-Prüfsumme, Prüfbericht-Prüfsumme, Ergebnis und gegebenenfalls ausgewähltes Ziel mit Messergebnis. Bei Fortsetzung werden vorhandene Runden erneut abgeglichen; identische Einträge werden nicht dupliziert. Dieses Laborgedächtnis ist vom Chatgedächtnis getrennt. Es beeinflusst noch nicht automatisch die Erfindung neuer Forschungsvorhaben. Prüfantworten werden dabei nicht als neue Trainingsdaten übernommen.

## Geräteprüfung

```bash
python -m ugin.devicecheck --output geraetebericht.json
```

Benötigt für den Trainingstest die Trainingsumgebung. Die Ausgabedatei muss neu sein. Die Prüfung installiert nichts und führt einen kleinen tatsächlichen Optimierungsschritt aus. Sie protokolliert NVIDIA Settings, Kernelmodul, sichtbare Gerätedateien und PyTorch getrennt. Einschränkungen der ausführenden Umgebung dürfen nicht als Beweis für einen defekten Desktop-Treiber verstanden werden.

## Offene Anforderungen

| Anforderung | Tatsächlicher Stand |
|---|---|
| Durchgängige autonome Lernschleife | Lokale begrenzte Runden mit Prüfung, Zielkatalog und dauerhaftem Ergebnisgedächtnis; keine vollständige Verbindung mit freier Architekturentwicklung und automatischer Rechnerverteilung. |
| Neue Forschungsgebiete samt verlässlicher Prüfverfahren | Offen. Vorhanden ist messwertabhängige Auswahl aus einem vorgegebenen Aufgabenkatalog. |
| Beliebige neue Modellstrukturen | Offen. Vorhanden sind Umbauten innerhalb der implementierten Transformer-Familie. |
| Umfassendes Langzeitgedächtnis | Teilweise: persistenter Abruf, strukturierte Quellen, Gültigkeit, Konflikte, Korrekturen und Verknüpfungen. Allgemeines Textverständnis und belastbare automatische Wissensbewertung fehlen. |
| Automatische USD-Verteilung neuer Lernrunden | Offen. Konkrete vorbereitete Aufträge können nach USD-Freigabe an registrierte Worker gehen; die Lernschleife bereitet und verteilt nicht jede neue Runde automatisch. |
| Linux-PC | CPU-Optimierung praktisch geprüft; Details im Gerätebericht. |
| GPU, Windows und mehrere physische PCs | Nicht abgenommen. Nur dieser Linux-PC steht bereit; CUDA ist in der aktuellen Trainingsumgebung nicht verfügbar. |

Kern, SÜU, USD und Selbstschutz werden nicht durch neue Gedächtniseinträge oder Lernresultate veränderbar. Der vorhandene Freigabeweg bleibt maßgeblich.
