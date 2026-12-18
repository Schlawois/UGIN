# Forschungsvorschläge und unabhängige Referenzbewertung

`ugin.researchlab` nimmt freie Fachbezeichnungen und Hypothesen an. Der Vorschlag enthält zusätzlich Python-Funktionen `solve(value)` und `verify(value, answer)`. Diese werden ausschließlich in der vorhandenen OS-Sandbox ohne Netzwerk und ohne Projektdateien ausgeführt. Das Paketverzeichnis wird dafür durch einen leeren Ordner ersetzt; Referenzen unter den eingebundenen Systemlaufzeitpfaden werden abgelehnt.

Die bewertende Elterninstanz behält die erwarteten Antworten. Der Solver bekommt nur Eingaben. Der vorgeschlagene Prüfer bekommt zufällig gemischte richtige und ausdrücklich falsche Antwortvorschläge, jedoch keine Richtig/Falsch-Markierungen. Immer akzeptierende und immer ablehnende Prüfer fallen dadurch auf. Endliche Werte, Ausgabeform und explizite boolesche Prüfentscheidungen werden kontrolliert.

## Vorschläge einreichen oder vom Modell erzeugen

```bash
python -m ugin.researchlab --root /pfad/forschung submit --proposal vorschlag.json
python -m ugin.researchlab --root /pfad/forschung generate --bundle /pfad/eigenes-modell.npz --topic 'Eine begrenzte berechenbare Forschungsfrage'
```

Ein importierter Vorschlag hat die Felder `field`, `hypothesis`, `solver`, `verifier`. Der Modellweg verwendet tatsächlich das angegebene eigene Tensor-Bundle in der Modell-Sandbox. Er ersetzt ungültige Ausgaben nicht durch vorgefertigten Erfolgscode. Der echte Testaufruf mit dem bisher nur wenige Schritte trainierten Modell erzeugte ungültigen Code und wurde als `invalid_generation` gespeichert. Die Existenz des Weges ist kein Nachweis zuverlässiger autonomer Forschung.

## Gegenprüfen

Die Referenzdatei enthält `provenance` und 6–32 `cases`, verteilt auf mindestens drei Familien. Jeder Fall besitzt `family`, `input`, `expected` und eine Liste `wrong` mit 1–3 negativen Antworten. Diese Referenz muss unabhängig bereitgestellt und inhaltlich geprüft werden. Ein Herkunftstext beweist ihre Richtigkeit nicht.

```bash
python -m ugin.researchlab --root /pfad/forschung evaluate --proposal-id KENNUNG --reference referenz.json
python -m ugin.researchlab --root /pfad/forschung run-pending --reference referenz.json --budget 2
```

Die Warteschlange nimmt dynamische Vorschläge auf und verwendet bisherige Messwerte bei ihrer begrenzten Auswahl. Sie wiederholt denselben Referenzsatz nicht automatisch für denselben Vorschlag. Berichte und eine strukturierte Beobachtung bleiben im Laborgedächtnis gespeichert. Manuelle Wiederholungsprüfungen sind möglich, liefern aber keinen frischen unabhängigen Nachweis.

`supported_on_reference` bedeutet ausschließlich, dass Solver und vorgeschlagener Prüfer diesen konkreten Referenzsatz erfüllen. Es bedeutet weder allgemeine Wahrheit noch die Bestätigung der gesamten natürlichsprachlichen Hypothese. Ein Kandidat kann korrelierte Fehler oder ungetestete Schwächen enthalten. Das Labor vergibt keine Netzwerk-, Änderungs- oder Installationsrechte und übernimmt keinen Code in den Hostprozess.


Die zusätzliche irreversible Prozesssperre in `processsandbox` verhindert auf
Linux x86-64 das Erzeugen neuer Threads und Prozesse durch die reinen
Codekandidaten. Ohne unterstützte Architektur erfolgt keine Ausführung als
Ersatz im Host. Die ursprünglichen Kern-/USD-/SÜU-Dateien wurden dafür nicht
verändert. Der integrierte Aufruf aus dem lokalen Lehrplan steht unter
[Betrieb](BETRIEB-019.md).
