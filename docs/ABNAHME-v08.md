# Prüfstand 0.8.0

## Ausführbare Erweiterungen

Zweite Weltphysik, gemeinsamer neuronaler Kandidat/Korpus, gelerntes Schaltgedächtnis, fachübergreifender Abruf aus aktiven Trainingsreferenzen, Kontextantrag bis 1.024 Bytes und budgetabhängige gewichtete Teilbatches. Downloads erhalten nach bestehender USD-Freigabe einen begrenzten Dateibefund und bleiben in Quarantäne. [Verfahren und Grenzen](AUSBAU-08.md).

## Echter Lauf über beide Weltarten

Zuerst erhielt eine temporäre Kandidatenkopie ein tatsächliches neuronales Update im adaptiven Labyrinth. Anschließend lernte dieselbe Kopie an vier Schaltwelten, mit zwei weiteren Gradientenupdates und 40 neuen Lehrbeispielen. Die vorhandenen Trainingsfamilien und Labyrinth-Erfahrungsregeln blieben erhalten. Kandidatengewichte, gemeinsamer Korpus und beide Regelgedächtnisse wurden nach einem Neustart geprüft. Das aktive Hauptmodell und der Liefermodellstand wurden nicht überschrieben. Der Temperatursensor wurde ausschließlich in diesem Test auf 45 °C simuliert.

Schalt-Seed: `384921767`. Ganze Kopplungstopologien trennen Training und Prüfung. Transfer und versiegelte Prüfung benutzen fünf statt vier Bits.

| Gruppe | Vorher gelöst | Nachher gelöst | Zustandsvorhersagen nachher |
|---|---:|---:|---:|
| Neue Vier-Bit-Welten | 0/2 | 2/2 | 100% |
| Neue Fünf-Bit-Welten | 0/2 | 2/2 | 100% |
| Versiegelte Fünf-Bit-Welten | nicht vorab geprüft | 0/2 | 100% |

Die Merkmalsdarstellung für Bitregeln und die Planungsheuristik sind von uns vorgegeben. Ein korrekter Zustandsvorhersager reicht sichtbar nicht für jede Lösung: Der begrenzte Planer scheitert an beiden versiegelten Aufgaben. Zwei Prüffälle je Gruppe liefern keine belastbare allgemeine Erfolgsquote. [Vollständiger Bericht](reports/v08/switch-e2e.json).

## Weitere Prüfungen

Alle **224 automatisierten Tests** bestehen, ohne übersprungene Tests. Die erste Ausführung war durch die Laufzeitumgebung bei Unix-Sockets und Sandbox-Isolation blockiert; nach erteilter Laufzeitberechtigung wurde die vollständige Suite erneut ausgeführt. [Testprotokoll](reports/v08/all-tests.log).


Die neuen automatisierten Tests prüfen unter anderem numerische Gleichwertigkeit von Teilbatches, Abbruch vor Teilübernahme, Ressourcen-/Kontextgrenzen, echte eigene Repräsentationen, reine Trainingsquellen beim Abruf, cachewirksame Modelländerungen, Schalttransfer ohne Referenzphysik in der Inferenz und Dateitriage ohne Archivextraktion. Zwei zusätzliche Freigabetests verwenden den echten USD-Antrags-/Einmalcodeweg mit simulierter Netzwerkantwort: Kontextrechte sind einmalig und exakt gebunden; ein Download beginnt erst nach Freigabe und bleibt inklusive Befund in Quarantäne.

Ein echter Brainprozess bestätigte Laborsteuerung, Ablehnung parallelen Trainings und Fortsetzung nach Neustart über Unix-IPC. Der Drei-Prozess-Test mit USD/SÜU bestätigte Sandbox-Ausführung mit unabhängigem Urteil, Einmalcode-Wartungsweg in einer temporären Testinstallation, Datenfreigabe und Adapterlernen. Administrator-/Rootidentität und Testtemperatur waren dabei simuliert; die produktive OS-Installation bleibt offen.

Der Desktop wurde mit echtem Tk/Xvfb gerendert und visuell geprüft. Neue Schaltlabor-Bedienelemente sind sichtbar. Ein weiterer echter Labyrinthlauf mit drei Modellvarianten bestätigte Gradientenupdates, Kandidatenfortsetzung und unveränderte Hauptgewichte.

Ruff E4/E7/E9/F/I und mypy mit check-untyped-defs bestehen für alle 40 Quellmodule. Python-3.10-Syntax und Shellsyntax sind geprüft. Elf Bandit-Hinweise wurden eingeordnet; siehe [statische Einordnung](reports/v08/STATIC-REVIEW.md). Die neue geschützte Hashbasis und der unveränderte Liefermodellhash werden geprüft.

## Verbleibende Grenzen

Freie Sprache bleibt schwach. Die 1.024 Bytes sind ein begrenztes Kontextfenster; die Speicherabschätzung ist keine OS-Garantie. Gedächtnisähnlichkeit ist kein Wahrheitsprüfer. Es gibt zwei vorgegebene Weltarten, keinen universellen Simulator und keine offene Forschungskompetenz. Ein gemeinsamer produktiver Übernahmeprüfer für beide Weltarten fehlt noch. Dateitriage ist kein vollständiger Malware-Schutz und kein trainierter autonomer Defender. Der lokale Entwicklungsmodus mit gleicher UID ersetzt keine auf dem Zielgerät installierte Dienstkontentrennung.

Die Vision „nur lange trainieren, dann kann sie alles“ ist weiterhin nicht erfüllt und kann nicht zugesichert werden. Frühere Messungen bleiben in [Abnahme 0.7](ABNAHME-v07.md) erhalten.
