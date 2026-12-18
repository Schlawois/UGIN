# Dynamische Lernfähigkeiten · 0.7

Das Entwicklungsprinzip lautet: **Lernfähigkeiten dürfen sich verändern, solange die Regeln des Kerns und die Funktion von SÜU, USD, Selbstschutz und deren Durchsetzung erhalten bleiben.** Ein Lernfortschritt verleiht keine zusätzlichen Rechte. Eine Änderung darf Schutzmechanismen nicht durch gleichwertige Umgehungen wirkungslos machen.

Diese Version setzt weitere konkrete Veränderungsmöglichkeiten um. Sie macht nicht bereits jede denkbare Fähigkeit oder Architektur automatisch entwickelbar.

## Der neue Lernweg

Der Modus `adaptive` verbindet drei eigene Mechanismen:

- Derselbe Byte-Transformer kann einen Folgezustand innerhalb eines festen Zustandsschemas ausgeben. Ein begrenzter Decoder erlaubt gültige Positionen und zwei Zustandsbits. Das erzwingt Syntax und Wertebereiche, keine richtige Physik. Es ist kein zusätzliches fremdes Sprachmodell.
- Ein Erfahrungszählmodell lernt, welche lokalen Effekte Aktionen in beobachteten Trainingssituationen hatten. Seine Merkmale berücksichtigen sichtbare Verbindungen, Tür-/Schlüsselbezug und Zustand. Eindeutig und ausreichend oft beobachtete Effekte können auf andere Karten übertragen werden; bei fehlender oder widersprüchlicher Erfahrung greift die strukturierte Transformer-Vorhersage. Die Merkmalswahl enthält deutliche menschliche Vorannahmen über diese Weltart. Das ist kein allgemeines, rein neuronales Weltverständnis.
- Ein Teilfähigkeitscompiler sammelt kurze erfolgreiche Aktionsfolgen von zwei bis acht Schritten. Eine Folge muss auf mindestens zwei verschiedenen Trainingskarten gestützt sein, bevor sie als Planungsvorschlag zugelassen wird. Der Planer beurteilt alle vorhergesagten Zwischenschritte erneut und führt anschließend nur die erste elementare Aktion aus. Danach wird mit der tatsächlichen neuen Beobachtung neu geplant.

Die Weltinformationen sind gemeinsame Eingaben dieser Mechanismen. Das Gesamtsystem ist ein hybrider eigener Entwurf; die Erfahrungsregeln und Teilfolgen werden nicht durch dieselbe neuronale Rückwärtsrechnung wie die Textgewichte gelernt. Ein vollständig gemeinsam trainierter allgemeiner Repräsentationsraum bleibt weitere Forschung.

## Lernen, Erinnern und Datentrennung

Erfahrungsregeln und Teilfolgen verwenden nur Trainingskarten mit Einzelzielen. Die Daten stammen aus eigenen Referenz-Lehrfolgen, den bereits erzeugten Zustandsproben und nachgerechneten tatsächlichen Trainings-Episoden. Dadurch ist dies nicht ausschließlich selbst erfundenes Wissen. Erfolgreiche Modellversuche können ebenso beitragen wie Lehrfolgen.

Bei der Aktionswahl gibt es weder einen Aufruf des exakten Weltsimulators noch Zugriff auf dessen Suchlösung. Das Erfahrungsmodell erhält lokale beobachtbare Merkmale; es speichert keine Antworten unter Kennungen von Prüfwelten. Aus Validierungs-/versiegelten Episoden werden keine Erfahrungsregeln oder Teilfähigkeiten gelernt. Ein Schema, eine Erfahrungsregel oder ein Makro darf nur die sechs simulierten Weltaktionen beschreiben, keine Hostbefehle.

Für die Vorhermessung eines Durchlaufs bleibt der vorherige Erfahrungsstand eingefroren. Erst die Nachhermessung nutzt die neu gelernten Muster. Prüfungen erzeugen Berichte, aktualisieren aber diese Vorhersagemodelle nicht während der Prüfung. Gemessene Abrufzahlen beziehen sich auf Planungsabfragen; sie sind keine Zahl erfolgreich gelöster Aufgaben.

## Veränderbare Einstellungen

```text
Weltlabor einstellen: {"variants":["adaptive"],"plan_depth":4,"plan_width":3,"plan_nodes":24,"use_memory":true,"use_skills":true,"memory_support":2,"skill_capacity":64,"skill_families":2,"preview_mode":"adaptive"}
Weltlabor starten
Weltfähigkeiten
Weltlabor
```

| Einstellung | Wirkung |
|---|---|
| `use_memory` | Erfahrungsabruf bei der Planung ein-/ausschalten; vorhandene Daten bleiben erhalten |
| `use_skills` | Teilfähigkeitsvorschläge ein-/ausschalten |
| `memory_support` | 2–16 passende Beobachtungen für einen eindeutigen Erfahrungseffekt; kein kalibriertes Konfidenzniveau |
| `skill_capacity` | 16–256 gespeicherte Teilfolgen; Verkleinerung entfernt schwächer gestützte Einträge aus dem aktuellen Bestand |
| `skill_families` | 2–8 verschiedene Trainingskarten als Mindeststütze |
| `preview_mode` | policy, lookahead, planner oder adaptive für `Weltaktion: UGIN` |

Die bisherigen Größen-, Planungs-, Zeit- und Speicherbudgets gelten weiter. Sie schützen Ressourcen und Prüfbarkeit; sie sind keine Naturgesetze einer zukünftigen KI. Größere Kontextarchitekturen und andere Weltarten brauchen weitere Implementierung und Prüfung. `config/worldlab-adaptive.json` ist ein vollständiges Beispiel.

`Weltlabor zurücksetzen` verwirft den aktuellen Laborkandidaten einschließlich aktivem Erfahrungsmodell und Teilfolgen. Alte Checkpoints und die Episodenakte werden nicht als vollständiges Vergessen gelöscht. Spätere Trainingsrunden können Regeln daraus erneut lernen. Der Hauptmodellstand und die Sicherheitsdienste bleiben dabei erhalten.

## Fortsetzbarer Kandidat

Neben Gewichten und Korpus enthält ein Kandidat nun einen SHA-256-gebundenen JSON-Erfahrungscheckpoint. Darin liegen die lokalen Muster, deren Trainingsfamilien und die Teilfolgen. Die Datei ist auf 2 MiB begrenzt. Ladeprüfung und Schema erlauben keine ausführbaren Objekte. Aktueller und vorheriger Stand werden aufbewahrt. Ältere Kandidaten ohne diesen Zusatz laden mit leeren Erfahrungsfunktionen.

Die bisherigen Übernahmeprüfungen ins Hauptmodell übertragen weiterhin nur Gewichte gleicher Struktur. Ein guter hybrider Laborerfolg gilt deshalb nicht automatisch als verbesserte reine Text-/Aktionsgewichtsleistung. Übernahme der zusätzlichen Erfahrungsmodelle in allgemeine Chatfähigkeiten ist noch nicht implementiert.

## Schutzrahmen und Quellcodeentwicklung

Die geschützten Kern-/Policymanifeste sowie security.py, defender.py, probes.py, neural_lab.py, structure_policy.py, training_policy.py, common.py, tools.py, research_capabilities.py und worlds.py sind gegenüber 0.6 unverändert. Wartungs-/Installationspfade tragen lediglich die neue Versionsnummer. Eine zusätzliche Regression prüft ihre Dateifingerabdrücke. Die zwei neuen Lernmodule sind in der bestehenden Liste veränderlicher Modellmodule aufgeführt; ihr produktiver Quellcodewechsel behält den vorhandenen isolierten Vergleichs- und Administratorweg. Das verleiht keine Schreibrechte an geschützten Modulen.

Die dauerhafte Strukturfreigabe bleibt auf ihre bisherigen Modelloperationen begrenzt. Sie erlaubt weder neue Kontakt-/Uploadrechte noch das Verändern von Sicherheitsdiensten. Erfolgsprüfungen, Zeitlimits, Einmalcodebindungen und Stoppwege werden durch den neuen Modus nicht abgeschaltet.

Die Entwicklungsdemo mit gleicher UID ist weiterhin keine OS-Sicherheitsgrenze. Die geschützte Installation mit getrennten Konten und Rechten muss auf dem Zielgerät abgenommen werden. Dateifingerabdrücke und Funktionstests allein beweisen keine allgemeine Nichtbeeinflussbarkeit durch beliebigen zukünftigen Modellcode oder einen kompromittierten Administrator.

## Eigene Beurteilung

Dieser Ausbau adressiert einen konkreten Engpass: Fehlende oder ungültige neuronale Zustandsvorhersagen können durch strukturierte Ausgabe und gelernte lokale Erfahrungen ergänzt werden. Wiederverwendbare Teilfolgen geben der Suche zusätzliche Vorschläge. Das ist ein sinnvoller nächster Forschungsansatz, weil dieselben Mechanismen mit mehr eigenen Erfahrungen wachsen und sich getrennt vergleichen lassen.

Er ist noch kein allgemeiner Problemlöser. Die vorhandenen Welten haben eine einzige, von uns festgelegte Physik. Lange Textkontexte, allgemeine erlernte Abstraktionen, weitere Wahrnehmungs-/Handlungskanäle und belastbare autonome Forschungsentscheidungen bleiben offen. Die Messungen in [ABNAHME.md](ABNAHME.md) zeigen sowohl Verbesserungen von Vorhersagen als auch unveränderte oder scheiternde Aufgabenleistungen.
