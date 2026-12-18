# Weltentraining und Gesprächskontext – 0.13

Die vorhandenen geschützten Referenzwelten können jetzt Lehrdaten für den skalierbaren Torch-Kern liefern. Das Modell lernt die Aktionsfolgen als Text; bei einer getrennten Prüfung werden seine erzeugten Aktionen in der simulierten Welt ausgeführt. Dies ist eine Daten- und Prüfbrücke, kein vollständiges autonomes Forschungs- oder Verstärkungslernsystem.

## Lehrdaten erzeugen

Im Projektordner mit installierten Trainingsabhängigkeiten, nach Anlegen eines eigenen Arbeitsordners:

```bash
python -m ugin.modelworld generate --kind maze --size 3 --count 90 --seed 100 --output /pfad/maze.jsonl
python -m ugin.modelworld generate --kind switch --size 4 --count 90 --seed 100 --output /pfad/switch.jsonl
```

Labyrinthe erlauben weiterhin 3–12 Zellen pro Seite, Schaltwelten 3–8 Schalter. Es gelten die vorhandenen Schutzbudgets. `--count` bestimmt die Zahl verschiedener Kartenfamilien, `--seed` macht die Erzeugung reproduzierbar. Sehr kleine Welten können nicht beliebig viele verschiedene Familien liefern; in diesem Fall wird abgebrochen. Eine bestehende Ausgabedatei wird nicht überschrieben.

Die Ausgabe nennt die erforderliche Kontextlänge und die Größen der Aufteilungen. Als Familie zählt die Topologie bzw. Schalterkopplung, nicht bloß die Nummer des Beispiels. Damit bleiben Varianten derselben Familie auf derselben Seite der Trainings-/Prüftrennung. Die Beispiele enthalten vollständige Referenzlösungen aus den bestehenden Suchverfahren. Diese Referenzlösungen sind Lehrmaterial, keine bereits erworbene Fähigkeit des Modells.

Eine Datei lässt sich wie andere Textdaten vorbereiten und trainieren:

```bash
python -m ugin.modeltrain prepare --source /pfad/maze.jsonl --output /pfad/maze.sqlite --context 256
python -m ugin.modeltrain train --data /pfad/maze.sqlite --config /pfad/eigene-config.json --output /pfad/neuer-lauf --steps 100
```

Die Modellkonfiguration muss zum gewünschten Kontext passen. Ist die Weltbeschreibung oder Lösung zu lang, lehnt die Vorbereitung sie ab. Es erfolgt kein stilles Abschneiden. Beide JSONL-Dateien können zusammen mit eigenen Sprach-/Fachbeispielen zu einer neuen Quelldatei zusammengeführt werden. Bestehende Modellgewichte können über die in 0.12 beschriebenen Initialisierungsoptionen weitertrainiert werden; die Herkunftsaufzeichnung bleibt erhalten.

## Tatsächliche Weltleistung prüfen

```bash
python -m ugin.modelworld evaluate \
  --checkpoint /pfad/neuer-lauf/step-000000100.pt \
  --training-data /pfad/maze.sqlite \
  --kind maze --size 3 --count 12 --seed 90000 \
  --split validation --max-steps 128 --output /pfad/weltpruefung.json
```

`--training-data` wird für jeden früheren Datensatz wiederholt. Alle Datensatzfingerabdrücke aus der Trainingsherkunft müssen vorliegen. Die Prüfung verwirft jede Weltfamilie, die in einer dieser Datenbanken vorkommt, auch wenn sie dort zur Validierung oder zum versiegelten Split gehört. Historisch unvollständige Checkpoints bestehen diese Herkunftsprüfung nicht. Der Besitzer bleibt für wahrheitsgemäße Datenherkunft verantwortlich.

Die Modellantwort muss mit einem Ende-Token abgeschlossen sein und ausschließlich zulässige Weltaktionen enthalten. Die Aktionen werden nur in der Spielwelt ausgeführt. Andere Texte oder Code werden nicht ausgeführt. Eine alternative Aktionsfolge zählt als Erfolg, wenn sie das geforderte Ziel tatsächlich erreicht. Die Referenzlösung muss nicht buchstabengetreu reproduziert werden.

Der JSON-Bericht enthält für jede Aufgabe die Familienkennung, Weltbeschreibung, Referenzlösung, Modellantwort und Erfolg. Dadurch bleiben auch ungelöste Aufgaben für spätere Vergleiche erhalten. Sobald man solche Aufgaben wieder zum Trainieren verwendet, sind sie keine unabhängige Leistungsprüfung mehr. Neue Prüfungen benötigen dann andere Familien. `sealed` sollte erst für einen abschließenden, nicht wiederholt zur Entwicklung verwendeten Vergleich genutzt werden.

Der Weltbericht aktiviert kein Modell. Für den Hauptchat gilt weiterhin die fachübergreifende Besitzer-Übernahmeprüfung aus 0.12. Reine Weltaufgaben decken die bisherigen Sprach-/Fachfähigkeiten nicht ab.

## Gesprächsverlauf

Das neue Chatmodell bekommt bis zu zwölf zuletzt gespeicherte Nachrichten innerhalb seines Kontextbudgets. Nur vollständige Nachrichten werden übernommen; die aktuelle Frage bleibt vollständig und erscheint nur einmal, auch beim Befehl `Modell:`. Überlange aktuelle Fragen werden abgelehnt. Frühere Antworten ohne die zugehörige Benutzerfrage werden am linken Rand entfernt. Rollen für Werkzeuge oder Systemanweisungen werden nicht aus dem Verlauf importiert.

Der Verlauf liegt wie bisher im lokalen UGIN-Zustand und ist über dessen Datenordner übertragbar. Er ist Gesprächskontext, keine Gewichtsänderung und kein Beleg, dass das noch kleine Modell ihn sinnvoll nutzen kann. Freie Rohgenerierung verwendet diesen Verlauf nicht. Die Grenzen der Sandbox und Besitzerfreigaben ändern sich dadurch nicht.

## Was noch fehlt

Die alten Weltenlabore behalten ihre eigenen Modell- und Übernahmeverfahren. Die neue Brücke ersetzt noch nicht ihre adaptive Steuerung durch den größeren Modellkern. Seit 0.14 verbindet eine [begrenzte lokale Lernschleife](LERNZYKLUS-014.md) Erzeugung, Training und Prüfungen; sie ist keine autonome Dauerschleife. Es gibt weiterhin keine vollständige autonome Dauerschleife aus Aufgabenerfindung, Training, fachübergreifender Prüfung und Übernahme, keine automatische USD-gesteuerte Verteilung von Trainingsaufträgen und keinen geprüften Windows-/GPU-Gesamtbetrieb. Die neue Kontextübergabe ist kein langjähriges semantisches Gedächtnis. Diese offenen Aufgaben sind Entwicklungsarbeit; längeres Training allein erledigt sie nicht.
