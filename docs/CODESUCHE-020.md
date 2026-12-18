# Begrenzte selbst erzeugte Programme, v020

`ugin.code_search` erzeugt Programmquelltext selbst aus einer geschlossenen
Ausdrucksgrammatik, führt die Varianten aus und wählt den schnellsten Kandidaten,
der sämtliche offengelegten Trainingsbeispiele richtig beantwortet. Der Gewinner
wird nicht als fertige Lösung vorgegeben. Das ist **begrenzte symbolische
Programmsynthese** (`origin: bounded_program_synthesis`), keine Behauptung, das
neuronale Modell habe den Algorithmus erfunden. Ein fehlgeschlagener neuronaler
Vorschlag bleibt fehlgeschlagen, auch wenn eine getrennt konfigurierte symbolische
Suche anschließend ein Ergebnis erzielt.

## Ablauf und Grenzen

1. Die vom Eigentümer bestimmte Baseline wird als AST gelesen. Der Bericht enthält
   Schleifen, Operatoren, Funktionsaufrufe und ausdrücklich ungeprüfte
   Verbesserungshypothesen, etwa die mögliche Ablösung wiederholter Python-Schritte.
2. Die Grammatik erzeugt zwölf AST-Ausdrücke: `sum`, `len`, `min`, `max`, `sorted`,
   `all`, `any` sowie Addition, Subtraktion, Multiplikation, Ganzzahldivision und
   Rest zweier Listenelemente. Jeder Ausdruck hat höchstens 32 AST-Knoten. Es gibt
   keine dynamischen Imports, freie Hostbefehle oder Berechtigungserweiterungen.
3. Baseline und Kandidaten laufen ausschließlich in der vorhandenen OS-Sandbox
   mit leerem Paketverzeichnis. Nur Eingaben gelangen in den Kindprozess;
   erwartete Antworten und Dateipfade verbleiben außerhalb. CPU-, Speicher-,
   Prozess-, Dateigrößen- und Zeitgrenzen gelten unverändert.
4. Die übergeordnete Anwendung prüft exakte JSON-Antworten und misst echte
   verstrichene Zeit einschließlich Sandboxstart. Ein Kandidat braucht 3, 5 oder 7
   erfolgreiche Wiederholungen. Fehler und falsche Antworten bleiben erhalten.
   Unter vollständig korrekten Kandidaten entscheidet die gemessene Medianzeit;
   nur bei exakt gleichen Zeiten entscheidet der Quelltexthash.
5. `GoalPolicy` verteilt die begrenzten Versuche auf Grammatikfamilien. Sie erhält
   die tatsächlichen Anzahlen richtiger Trainingsantworten, optional auch aus
   einem vorherigen Suchlauf. Sie ersetzt weder die Messung noch die abschließende
   Wahl nach vollständiger Korrektheit und Laufzeit.
6. Erst nach der Auswahl werden Quelle, Prüffunktion und Hypothese als neuer,
   **ungeprüfter** ResearchLab-Vorschlag gespeichert. Die Prüffunktion verwendet
   denselben Ausdruck wie der Solver; sie ist deshalb keine unabhängige Bestätigung.
   ResearchLab muss beide mit externen positiven und negativen Referenzen prüfen.

Das Training benötigt 6–32 unterschiedliche JSON-Eingaben aus mindestens drei
Eigentümerfamilien. Die aktuelle Grammatik verarbeitet nichtleere Listen mit
höchstens 32 Elementen. Die Suche nimmt **keinen Parameter für die spätere
Referenzdatei** entgegen und liest sie nicht. Der Eigentümer muss die beiden
Datensätze tatsächlich unabhängig bereitstellen; die API kann die Herkunft von
Labels nicht beweisen. Das Trainingsformat entspricht `codecompare`: `provenance`
und `cases`, jeweils `family`, `input`, `expected`, optional `wrong`.

Die Ausführungszeit ist auf 5–120 Sekunden und 1–24 Kandidaten begrenzt; die aktuelle
Grammatik liefert insgesamt zwölf. Nach Ablauf beginnt kein neuer Versuch. Ein
bereits laufender Sandboxversuch kann noch bis zur vorhandenen Sandboxzeitgrenze
laufen. Ein fehlgeschlagener oder nur teilweise geprüfter Kandidat kann nicht
gewinnen. Für jeden neuen Lauf ist ein neues Ausgabeverzeichnis erforderlich.
Es gibt keine automatische Wiederholung eines abgebrochenen Suchverzeichnisses.

## API und Anschluss an die Lernschleife

```python
from ugin.code_search import search
from ugin.researchlab import ResearchLab
from ugin.codeflow import prepare, advance

result = search(
    baseline="/private/owner/baseline.py",
    training="/private/owner/disclosed-training.json",
    output="/private/ugin/search-001",
    research_root="/private/ugin/research",
    max_candidates=16,
    repetitions=3,
    seconds=90,
    prior=None,  # optional: Verzeichnis eines vorherigen, belegten Suchlaufs
)

if result["status"] == "selected_training_correct":
    lab = ResearchLab("/private/ugin/research")
    review = lab.evaluate(result["proposal_id"], "/private/owner/final-reference.json")
    if review["status"] == "supported_on_reference":
        prepare(
            "/private/ugin/flow-001", lab.root, result["proposal_id"],
            "/private/owner/baseline.py", "/private/owner/final-reference.json",
            "addition",  # explizites, zum Eigentümerprofil passendes USD-Ticket
        )
        state = advance("/private/ugin/flow-001", "/run/ugin/usd.sock")
```

Die entsprechende CLI lautet:

```sh
python -m ugin.code_search --baseline BASELINE.py --training TRAINING.json \
  --output NEUER_SUCHORDNER --research-root FORSCHUNGSORDNER
```

`selected_training_correct` bedeutet ausschließlich, dass eine auf diesen
Trainingsfällen richtige Variante gewählt wurde. `baseline_rejected`,
`no_correct_candidate` und `execution_failed` sind ausdrücklich erfolglose
Ergebnisse. Eine neue Variante kann auf unbekannten Fällen falsch oder langsamer
sein. `training_timing` dokumentiert Messungen, liefert aber noch keine
Freigabe. Der unabhängige `codecompare`-Vergleich auf der finalen Referenz verwendet
abwechselnde Baseline-/Kandidatenläufe; `codeflow` verlangt standardmäßig dessen
belegten Geschwindigkeitsgewinn. Anschließend prüft der bestehende USD den exakt
gleichen Quelltext noch einmal an frischen Zufallseingaben seines Testtickets.

## Nachweise und Berechtigungen

Der Suchordner enthält Baseline- und Trainingskopie, jede tatsächlich erzeugte
Kandidatendatei, `report.json` mit allen Versuchen und `selection.json` mit dem
eingefrorenen Auswahlstand. SHA-256-Werte binden Quelle, Trainingsdaten und
Auswahl. Der ResearchLab-Ursprungsdatensatz enthält den Auswahlhash und
`kind: bounded_program_synthesis`; die ursprüngliche Herkunft wird nicht durch
einen neuronalen Herkunftsvermerk ersetzt. `codeflow` übernimmt die unveränderte
Proposal-Datei und bindet ihren Hash zusammen mit Vergleich, USD-Experiment und
Installationsantrag. Änderungen an Eingaben, Quellen oder Auswahlbelegen werden
beim erneuten Lesen abgelehnt.

Die Synthese erteilt keine Freigaben und installiert nichts. Ein erfolgreicher
USD-Frischtest erzeugt höchstens einen Installationsantrag. Eigentümerbestätigung
und separater administrativer Anwendungsschritt bleiben notwendig. Auch danach
läuft diese Erweiterung ausschließlich über die bestehende Extension-Sandbox.
Die geschützten Sicherheitsdateien werden nicht verändert.

`tests/test_code_search020.py` prüft die tatsächliche Synthese gegen eine
Baseline, die Integeraddition durch einzelne Inkremente berechnet. Die Auswahl
erfolgt auf kleinen, auch negativen Trainingswerten. Erst anschließend werden
neue positive Referenzen mit 600.000–950.000 Inkrementen für den echten
Laufzeitvergleich benutzt. Zwei weitere USD-Experimente prüfen insgesamt 32 neue
zufällige Eingaben, zusätzlich zum USD-Experiment im Codeflow. Der Integrationstest
bestätigt den Antrag ausdrücklich als Testadministrator, wendet die signierte
Freigabe nur auf einen temporären Installationsordner an und führt die erzeugte
Erweiterung erneut in der Sandbox aus. Die simulierte Dienstgesundheit ersetzt
keine produktive SÜU-Abnahme; die tatsächliche Berechnung, Referenzprüfung,
Freigabesignatur, temporäre Anwendung und Sandboxausführung werden ausgeführt.

Weitere Tests prüfen falsche Baselines, ein Problem außerhalb der Grammatik,
fehlende Hostdateizugriffe, veränderte Herkunftsbelege, Budgetgrenzen und die
Verweigerung des Überschreibens vorhandener Suchordner. Daraus folgt ein
funktionsfähiger, begrenzter Verbesserungspfad; keine allgemeine Architekturforschung
oder garantierte Superintelligenz.

Ein zusätzlich ausgeführter Lauf ist im Arbeitsordner
`work/v020/generated-source-proof/` gesichert. Die Suche prüfte zwölf erzeugte
Quellen und wählte anhand ihrer Messungen `x[0] + x[1]`. Auf den erst anschließend
verwendeten Referenzen betrug die Medianzeit der Inkrement-Baseline 0,316026 s,
die der ausgewählten Quelle 0,065353 s, einschließlich Sandboxstart. Der gemessene
Faktor war 4,8357; alle Kandidatenläufe waren schneller als sämtliche
Baseline-Läufe. `summary.json`, `search/selection.json`,
`flow/comparison/report.json`, `flow/experiment.json` und `flow/state.json`
dokumentieren den tatsächlichen Weg bis zur getrennten administrativen Anwendung
im Testordner (`applied`). Das sind Messungen dieses einen Laufs auf diesem
Rechner, keine Zusage derselben Beschleunigung auf anderen Aufgaben oder Geräten.
