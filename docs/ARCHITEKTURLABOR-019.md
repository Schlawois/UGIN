# Deklaratives Architekturlabor

`ugin.graphmodel` unterstützt gerichtete azyklische Graphen aus linearen Projektionen, kausaler Faltung, GRU, kausaler Attention, SiLU/GELU, RMS-Normierung und Add/Multiply/Concat-Verbindungen. Knoten dürfen nur vorhandene Vorgänger verwenden. Ausgabetensoren, Parameterzahl, Kontext, Batch und Arbeitsgrößen werden vor der Modellallokation geprüft. Unerreichbare Knoten, Zyklen, unbekannte Operationen und eingebetteter Programmcode werden zurückgewiesen.

Damit sind beispielsweise rekurrente, faltungsbasierte und mehrzweigige Sprachmodelle ausführbar, nicht nur breitere oder tiefere Varianten des bisherigen Transformers. Die Bausteinmenge ist endlich; beliebige wissenschaftlich neue Operationen werden dadurch nicht erfunden.

## Ausführbare Untersuchung

Mit der eingerichteten Trainingsumgebung im Projektordner:

```bash
python -m ugin.graphlab propose --output graphen.json --context 256 --width 16 --count 4
python -m ugin.graphlab search --spec graphen.json --data /pfad/daten.sqlite --output /neuer/pfad/struktursuche --steps 10 --seconds 300
```

Die Datendatei verwendet dasselbe Format wie `ugin.modeltrain` und die neue Curriculum-Pipeline. Die Suche trainiert tatsächlich unterschiedliche Modelle von eigenen Zufallsgewichten aus. Ausschließlich der Validierungsfehler bestimmt die Rangfolge. `search-report.json` nennt den ausgewählten Versuch.

Die versiegelte Prüfung wird danach ausdrücklich separat aufgerufen:

```bash
python -m ugin.graphlab review --trial /pfad/struktursuche/trial-000 --data /pfad/daten.sqlite --output /neuer/pfad/graph-pruefung.json
```

Der Prüfpfad vergleicht den trainierten Graphen mit seiner eigenen unveränderten Zufallsinitialisierung. Er verlangt ausreichende Beispiele/Familien, messbar geringeren Fehler und begrenzte fachbezogene Regression. Das ist kein Vergleich mit dem aktiven Hauptmodell. Wiederholte Nutzung derselben versiegelten Fälle macht diese zu bekannten Prüfaufgaben.

## Gemeinsamer Trainings- und Prüfweg

Graphen sind über `ugin.modeltypes` an denselben Modellweg wie der bisherige
Transformer angeschlossen. Ihre Konfiguration besteht aus `kind: "graph"`,
`context` und einer deklarativen `spec`. Die Prüfung lässt ausschließlich
bekannte Bausteine zu; ein Konfigurationswert kann keinen eigenen Python-Code
laden. Der gemeinsame Trainer, das Tensor-Bundle, die Checkpoint-Fortsetzung
und der Hauptmodell-Prüfweg können diese Konfiguration verarbeiten.

Ein abgeschlossener Laborversuch lässt sich in das gemeinsame Bundleformat
exportieren:

```bash
python -m ugin.graphlab export --trial /pfad/struktursuche/trial-000 --output /neuer/pfad/graph-model.npz
```

Die JSON-Ausgabe enthält die zugehörige vollständige `config` sowie
`requires_main_registry_assessment: true` und
`main_model_activated: false`. Für einen anschließenden Trainerlauf wird
diese `config` als eigene JSON-Datei gespeichert und mit demselben Modell
verwendet:

```bash
python -m ugin.modeltrain train --config /pfad/graph-config.json --data /pfad/daten.sqlite --initialize-bundle /pfad/graph-model.npz --output /neuer/pfad/graph-training --steps 100 --device cpu
```

Der gemeinsame Trainer speichert Checkpoints mit Optimierer und
Zufallszuständen. `--resume` mit passenden Daten und Trainingseinstellungen
setzt einen solchen Lauf fort. `--initialize-bundle` übernimmt hingegen
Gewichte und Herkunftsnachweise für einen neuen Lauf mit neuem Optimierer.

Ein Graph-Checkpoint kann anschließend mit `ugin.modeldeploy assess` gegen
unabhängige Auditdaten und den bisherigen Hauptmodellstand geprüft werden.
Für die Prüfung sind sämtliche bisherigen Trainingsdatensätze anzugeben.
Die gleichen Anforderungen an Herkunft, neue Aufgabenfamilien,
Qualitätsgewinn und fachliche Regression gelten auch für Graphen. Eine
Übernahme erfolgt erst über den gesonderten Registry-Schritt `activate`
und die dafür geltende Besitzerfreigabe. Der Modell-Laufzeitpfad kann den
freigegebenen Graphen danach in seiner Sandbox verwenden.

Auch die Konfiguration von `ugin.learningplan` und der Dienst
`ugin.trainservice` verwenden diese gemeinsame Modellwahl. Ein eigener
Graph kann daher mit `./train.sh init --config /pfad/graph-config.json`
für den lokalen Lehrplan gewählt werden; dessen Kontext muss mindestens
192 Bytes betragen. Das ersetzt keine unabhängige Hauptmodellprüfung.

## Zustand und Grenzen

- Die Laborarchive `.ugraph` und die gemeinsamen Tensor-Bundles enthalten streng geprüfte JSON-Metadaten und endliche Float32-Tensoren, keinen ausführbaren Modellcode. Die Checkpoints des Trainers verwenden das gesonderte PyTorch-Format und werden über `weights_only=True` geladen.
- Das Architekturlabor aktiviert selbst kein Modell und vergibt keine Rechte. Sein eigener Vergleich gegen Zufallsgewichte und die Hauptmodell-Registryprüfung sind unterschiedliche Prüfungen.
- Die Architekturvorschläge der eingebauten Suche entstehen durch begrenzte, reproduzierbare Strukturvariation. Sie sind keine nachgewiesene eigenständige wissenschaftliche Erfindung.
- Zeitbudgets werden zwischen Operationen geprüft. Der deklarative Graph führt keinen freien Quellcode aus. Für Ressourcenbegrenzung kann der feste Suchweg über `python -m ugin.resourcechild --operation graph-search ...` gestartet werden. Die Besitzersuche darf keine Schutzdateien oder Ressourcengrenzen verändern.
- Die Laborarchive `.ugraph` speichern keinen vollständigen Adam-Zustand für die exakte Fortsetzung des ursprünglichen Laborversuchs. Im gemeinsamen Haupttrainer und Trainingsdienst steht die Optimiererfortsetzung auch für Graphmodelle bereit.
- Eine neue, bisher unbekannte Rechenoperation muss weiterhin ausdrücklich implementiert und geprüft werden. Die Architekturwahl setzt die festgelegten Ressourcen- und Schutzgrenzen nicht außer Kraft.

`tests/test_graphlab019.py` prüft echte Updates, mehrere Modellfamilien,
Kausalität, Gradienten, Archivintegrität und die Trennung der Datensplits.
`tests/test_graph_pipeline019.py` prüft zusätzlich den gemeinsamen Trainer
mit Fortsetzung, Bundle-Wiederladen und den echten Registry-/Laufzeitweg
an kleinen synthetischen Prüfaufgaben. Maßgeblich für bestandene Prüfungen
ist der aktuelle Gesamttestbericht; solche kleinen Fälle belegen keine
allgemeine Überlegenheit der gefundenen Architektur.
