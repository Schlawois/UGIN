# Messbarer Vergleich generierter Algorithmen

`ugin.codecompare` vergleicht zwei Python-Implementierungen von `solve(input)`
mit denselben, separat bereitgestellten Referenzfällen. Die Kandidatendatei kann
beispielsweise den `solver` eines Vorschlags aus `ugin.researchlab` enthalten.
Die Referenzimplementierung legt der Besitzer fest. Der Vergleich verändert
keine Quelldatei, kein Hauptmodell und keine Berechtigung.

## Aufruf

Aus dem Projekt mit installierten Grundabhängigkeiten:

```bash
python -m ugin.codecompare \
  --baseline /home/benutzer/UGIN-Labor/referenz.py \
  --candidate /home/benutzer/UGIN-Labor/kandidat.py \
  --suite /home/benutzer/UGIN-Labor/private-referenzfaelle.json \
  --output /home/benutzer/UGIN-Labor/vergleich-001 \
  --repetitions 3 \
  --iterations 1
```

Der Ausgabeordner muss neu sein. Quellen, Referenzfälle und Ausgabe müssen
außerhalb der in der Sandbox sichtbaren Laufzeitordner `/usr`, `/lib` und
`/lib64` liegen. Die Dateien werden als getrennte, schreibgeschützte Kopien im
Ausgabeordner festgehalten; ihre SHA-256-Prüfsummen stehen im Bericht.

Eine Quelldatei muss genau eine Funktion `solve(input)` mit einem Argument ohne
Standardwert definieren. Es werden maximal 8.000 UTF-8-Bytes pro Quelle
angenommen. Die Funktion bekommt einen JSON-Wert und gibt einen JSON-Wert zurück.

## Externe Referenzfälle

Die Referenz ist eine JSON-Datei mit `provenance` und `cases`. Jeder Fall enthält
`family`, `input` und `expected`. Das zusätzliche Feld `wrong` aus einer
ResearchLab-Suite ist kompatibel, wird für diesen Vergleich aber nicht genutzt.
Es sind 6 bis 32 unterschiedliche Eingaben aus mindestens drei Familien nötig.
Ein- und Ausgabewerte dürfen jeweils maximal 512 JSON-Bytes benötigen.

Beispiel für die Summe aller ganzen Zahlen von null bis ausschließlich `input`:

```json
{
  "provenance": "Unabhängig berechnete Referenzfälle des Besitzers",
  "cases": [
    {"family": "leer", "input": 0, "expected": 0},
    {"family": "leer", "input": 1, "expected": 0},
    {"family": "klein", "input": 2, "expected": 1},
    {"family": "klein", "input": 3, "expected": 3},
    {"family": "groesser", "input": 10, "expected": 45},
    {"family": "groesser", "input": 100, "expected": 4950}
  ]
}
```

Nur die Eingaben gelangen in die ausgeführten Skripte. Die Datei mit den
Referenzantworten und der Projektordner werden nicht eingebunden. Die
Ergebnisse werden außerhalb der Sandbox mit den Referenzantworten verglichen.
Die JSON-Darstellung wird exakt verglichen, sodass beispielsweise `true`, `1`
und `1.0` verschiedene Antworten sind. Quellenangaben und unabhängige Wahrheit
der bereitgestellten Antworten müssen vom Besitzer beurteilt werden.

## Laufzeit und Freigabekriterium

Pro Quelle erfolgen 3, 5, 7 oder 9 unabhängige Sandbox-Aufrufe. Die Reihenfolge
wechselt zwischen Referenz/Kandidat und Kandidat/Referenz. `--iterations`
wiederholt den Eingabensatz 1 bis 32 Mal innerhalb jedes Aufrufs; alle Antworten
werden geprüft. Zu große wiederholte Ausgaben werden vorab abgewiesen.

Die Zeit wird vom Elternprozess gemessen. Generierter Code liefert keine
vertrauenswürdige eigene Uhr oder Laufzeitangabe. Damit misst der Bericht die
gesamte isolierte Ausführung einschließlich Sandboxstart und Python-Start.
Er misst weder ausschließlich die Funktionslaufzeit noch eine von
Systemauslastung unabhängige Eigenschaft des Algorithmus.

`passed: true` erfordert zugleich:

1. Beide Implementierungen beantworten jeden ausgeführten Referenzfall richtig.
2. Die Quelltexte unterscheiden sich.
3. Das Verhältnis Referenzmedian/Kandidatenmedian beträgt mindestens 1,10.
4. Jeder gemessene Kandidatenlauf ist schneller als jeder Referenzlauf.

Ein korrekter Kandidat ohne entsprechend gemessenen Gewinn erhält
`correct_without_measured_gain`. Falsche Referenz- bzw. Kandidatenantworten
führen zu `reference_rejected` bzw. `candidate_rejected`. Fehlende
Sandbox-Unterstützung, Fehler, ungültige Ausgaben oder veränderte Eingaben
führen zu `execution_failed`.

Die Kriterien reduzieren irreführende Schlussfolgerungen aus Schwankungen,
beweisen aber keine allgemeine Beschleunigung. Für sehr kurze Algorithmen kann
der Sandboxstart die Messung bestimmen. Testfälle dürfen später nicht als
weiterhin geheim gelten, wenn ihr Inhalt zur Kandidatenentwicklung verwendet
wurde; dann ist für eine neue belastbare Prüfung eine neue Referenz nötig.

## Isolation und Verwendung des Berichts

Die Ausführung verwendet die bestehende verpflichtende OS-Sandbox und
`processsandbox`: keine Netzwerkverbindung, kein Zugriff auf das Benutzerprofil
oder Referenzdateien, ein leerer eingebundener Paketordner, keine neuen
Kindprozesse. Die vorhandenen Limits betragen pro Aufruf zwei CPU-Sekunden,
fünf Sekunden Wandzeit, 192 MiB Adressraum, 32 Dateideskriptoren und 4 MiB pro
Ausgabedatei. Die Prozesssperre ist für Linux x86-64 geprüft. Ohne diese
Unterstützung erfolgt keine Ausführung auf dem Host als Ersatz.

`report.json` enthält Quell- und Referenzprüfsummen, alle gemessenen Zeiten,
Medianwerte, fehlerhafte Fallnummern, Antwortprüfsummen und den Entscheidungstext.
Der Besitzer kann diesen Bericht anschließend bei einer gesonderten
Codeprüfung verwenden. Auch `passed: true` installiert keinen Code und
verleiht UGIN keine Änderungs-, Netzwerk- oder USD-Rechte. Bestehende
Kern-, SÜU-, USD- und Selbstschutzgrenzen gelten unverändert.
